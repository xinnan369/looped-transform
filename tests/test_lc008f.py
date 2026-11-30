import json
import os
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.grouped_validation import grouped_validation
from loopcrowd.inference import decode
from loopcrowd.lcsr_diagnostic import LCPRLedger
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.training import fit
from scripts.archive_lc008f import archive, coordinate_rows
from scripts.run_lc007d import read_json
from scripts.run_lc008f import CONFIG, SCREEN, authorize, resource_plan


CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def no_optimizer(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *a, **k: pytest.fail("unexpected optimizer update"))


def models():
    config = read_config(CONFIG)
    torch.manual_seed(42)
    base = make_model({k: v for k, v in config.items() if k != "lcpr"}, False).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    new = make_model(config, False).eval()
    assert torch.equal(rng, torch.get_rng_state())
    return base, new


@pytest.mark.parametrize("bf16", [False, True])
def test_initial_paths_same_logits_native_stage2_state_and_no_extra_reads(bf16):
    base, candidate = models()
    before, after = base.state_dict(), candidate.state_dict()
    assert len(before) == 93 and sum(p.numel() for p in candidate.parameters()) == 1599706
    torch.testing.assert_close(before, {k: after[k] for k in before}, atol=0, rtol=0)
    assert not candidate.coordinate_update.weight.any() and not candidate.coordinate_update.bias.any()
    x = torch.randn(1, 3, 32, 32)
    trace = []
    hooks = [getattr(candidate, name).register_forward_hook(lambda *args, tag=name: trace.append(tag))
             for name in ("fuse", "point_logits", "point_offsets", "coordinate_update")]
    with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        legacy = base.forward_depth_stages(x, diagnostic=True)
        variants = (
            (lambda: {"final": candidate(x)}, (3, 1, 1, 2)),
            (lambda: candidate.forward_depth_stages(x), (3, 2, 1, 2)),
            (lambda: candidate.forward_depth_stages(x, diagnostic=True), (4, 4, 2, 2)),
            (lambda: candidate.forward_depth_stages(x, diagnostic=True, native_geometry=True), (4, 4, 4, 2)),
        )
        stages = []
        for invoke, counts in variants:
            trace.clear()
            result = invoke()
            assert tuple(trace.count(name) for name in ("fuse", "point_logits", "point_offsets", "coordinate_update")) == counts
            stages.append(result)
            for stage in result:
                torch.testing.assert_close(result[stage]["logits"], legacy[stage]["logits"], atol=0, rtol=0)
            assert result["final"]["offsets"].dtype == torch.float32
        stage2 = stages[-1]["early"]["offsets"]
        torch.testing.assert_close(stage2.to(legacy["early"]["offsets"].dtype), legacy["early"]["offsets"], atol=0, rtol=0)
        for run in stages:
            torch.testing.assert_close(run["final"]["offsets"], stage2, atol=0, rtol=0)
        for stage in ("stage3", "final"):
            torch.testing.assert_close(stages[-1][stage]["native_offsets"], legacy[stage]["offsets"], atol=0, rtol=0)
            assert not torch.equal(stages[-1][stage]["offsets"].to(legacy[stage]["offsets"].dtype), legacy[stage]["offsets"])
        a = candidate(x)["offsets"]
        candidate(-x)
        torch.testing.assert_close(candidate(x)["offsets"], a, atol=0, rtol=0)
    for hook in hooks:
        hook.remove()


def test_fp32_coordinate_residual_composition_gradients_and_bounds():
    _, model = models()
    features = torch.zeros(1, 192, 1, 1)
    with torch.no_grad():
        model.point_offsets.weight.zero_()
        model.point_offsets.bias.copy_(torch.tensor([0., 1., -1., 0.]))
        model.coordinate_update.bias.copy_(torch.tensor([.5, -.5, 1., -1.]))
        for i in range(4):
            model.coordinate_update.weight[i, 192+i, 0, 0] = .25
    h2, u2 = model._coordinate_step(features, None)
    h3, u3 = model._coordinate_step(features, h2)
    h4, u4 = model._coordinate_step(features, h3)
    bias = model.coordinate_update.bias.reshape(1, 4, 1, 1)
    torch.testing.assert_close(h3, h2 + bias + .25 * h2.sigmoid())
    torch.testing.assert_close(h4, h3 + bias + .25 * h3.sigmoid())
    torch.testing.assert_close(h4.sigmoid().reshape(1,2,2,1,1), u4)
    assert (u3.flatten()[[0,2]] > u2.flatten()[[0,2]]).all()
    assert (u4.flatten()[[1,3]] < u3.flatten()[[1,3]]).all()
    g2, g3, g_updater = torch.autograd.grad(u4.sum(), (h2, h3, model.coordinate_update.weight), retain_graph=True)
    assert g2.abs().min() > 0 and g3.abs().min() > 0 and g_updater[:,192:].abs().min() > 0
    # Verify the original offset head also receives the late-coordinate gradient.
    head, = torch.autograd.grad(u4.sum(), model.point_offsets.bias)
    assert head.abs().min() > 0
    extremes = torch.tensor([-1e30, 1e30, -100., 100.]).reshape(1,4,1,1)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        state, offsets = model._coordinate_step(features, extremes)
    assert state.dtype == offsets.dtype == torch.float32 and torch.isfinite(offsets).all()
    assert offsets.min() == 0 and offsets.max() == 1
    with pytest.raises(ValueError, match="nonfinite"):
        model._coordinate_step(features, extremes.fill_(float("inf")))
    cells, ids = decode(dict(logits=torch.ones(1,2,1,1), offsets=u2.detach()), .05, with_ids=True)
    np.testing.assert_allclose(cells[:, :2], u2.detach().reshape(2,2).numpy()*4)
    np.testing.assert_array_equal(ids, [[0,0,0],[0,0,1]])


@pytest.mark.parametrize("enable", [False, True])
def test_resume_rejects_objective_change(tmp_path, enable):
    cfg = read_config(CONFIG) | {"pretrained": False}
    base = {k: v for k, v in cfg.items() if k != "lcpr"}
    new, old = (cfg, base) if enable else (base, cfg)
    manifest = tmp_path/"synthetic.jsonl"
    Image.new("RGB", (8,8)).save(tmp_path/"tile.png")
    write_manifest(manifest, [Record(k, "fixture", k, "tile.png", 8, 8, []) for k in ("train", "val")])
    torch.save(dict(config=old, data_sha256=file_sha(manifest), git_commit=provenance(new, CPU, manifest)["git_commit"]), tmp_path/"last.pt")
    with pytest.raises(ValueError, match="resume requires matching"):
        fit(new, manifest, tmp_path, CPU, resume=True)


def test_default_off_and_exclusions(tmp_path):
    config = read_config(CONFIG)
    path = tmp_path/"config.json"
    path.write_text(json.dumps(config | {"lcpr": False}), encoding="utf-8")
    assert read_config(path) == {k: v for k,v in config.items() if k != "lcpr"}
    for fields in ({"lcsr": True}, {"qacs": True}, {"dqs": True}, {"slots": 3}):
        path.write_text(json.dumps(config | fields), encoding="utf-8")
        with pytest.raises(ValueError):
            read_config(path)


@pytest.mark.parametrize("empty", [False, True])
def test_same_forward_tiled_native_union_and_ledger(tmp_path, empty):
    _, model = models()
    with torch.no_grad():
        model.point_logits.weight.zero_()
        model.point_logits.bias.fill_(-20. if empty else .5)
    config = read_config(CONFIG) | {"tile_size": 32, "tile_overlap": 8, "precision": "fp32"}
    Image.new("RGB", (58,21)).save(tmp_path/"tile.png")
    record = Record("a", "synthetic", "val", "tile.png", 58, 21, [] if empty else [[2., 2.], [10., 3.]])
    ledger = LCPRLedger(tmp_path/"ledger", [record], dict(git_commit="a", config_sha256="b", data={"sha256":"c"}), 7200)
    options = dict(staged=True, boundaries=(2.,100.), check=lambda:None)
    calls = []
    handle = model.fuse.register_forward_hook(lambda *args: calls.append(1))
    before = grouped_validation(model, [record], tmp_path, config, CPU, **options)
    expected = len(calls)
    calls.clear()
    after = grouped_validation(model, [record], tmp_path, config, CPU, lcpr_ledger=ledger, **options)
    handle.remove()
    assert before == after and len(calls) == expected == 4 * ledger.items[0]["tiles"]
    ckpt = tmp_path/"checkpoint"
    ckpt.write_bytes(b"fixture")
    ledger.seal(ckpt, 40, 7200, ledger.validate())
    assert read_json(ledger.directory/"progress.json")["status"] == "complete"
    with np.load(ledger.directory/"00.npz", allow_pickle=False) as handle:
        data = dict(handle)
    for stage in ("stage3", "final"):
        rows, _ = coordinate_rows(data, stage, data["points"], {})
        assert len(rows) == 20
        assert bool(len(data[f"{stage}_pair_p"])) != empty
        if not empty:
            assert (~data[f"{stage}_pair_visible"][:,0]).any()  # Padded tile cells excluded.
    if not empty:
        data["final_pair_xy"][0,1] = np.nan
        data["final_pair_visible"][0,1] = False
        data["final_pair_owned"][0,1] = False
        rows, _ = coordinate_rows(data, "final", data["points"], {})
        assert rows[0]["unavailable_native"] == 1
    (ledger.directory/"00.npz").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="changed"):
        ledger.seal(ckpt, 40, 7200, read_json(ledger.directory/"progress.json")["image_index"])


def test_approval_and_final_stop_on_incomplete_archive(tmp_path):
    plan = read_json(SCREEN)
    approved = {k: plan[k] for k in ("issue", "recipe_file_sha256", "recipe_sha256", "manifest_sha256", "weight_sha256", "initial_sha256")} | dict(
        code_commit="head", source_tree="tree", reviewed_commit="head", technical_review="https://github.com/xinnan369/looped-transform/pull/56#pullrequestreview-123",
        owner_message_ref="fixture", approved_at="fixture", approval_scope=plan["scope"], config_sha256="plan",
        freeze_manifest_sha256="freeze", limits=plan["limits_if_approved"])
    authorize(approved, plan, "plan", "head", "tree", "freeze")
    for change in ({"issue":53}, {"reviewed_commit":"older"}, {"technical_review":"fixture"}, {"freeze_manifest_sha256":"other"},
                   {"owner_direct_launch":"直接推进DQS单组训练"}):
        with pytest.raises(ValueError):
            authorize(approved | change, plan, "plan", "head", "tree", "freeze")
    root, output = tmp_path/"root", tmp_path/"archive"
    root.mkdir()
    (root/"runner.log").write_text("failed before initialization", encoding="utf-8")
    assert not archive(root, tmp_path/"unused", output)
    result = read_json(output/"evidence.json")
    assert result["scientific_stop"] == "INCOMPLETE" and result["next_execution"] == "STOP" and result["max_additional_attempts"] == 0
    assert "runner.log" in result["available_run_evidence"]


def test_resource_projection_includes_fusion_and_needs_guard():
    archived = {key: {"dense_flops": value} for key, value in (
        ("deploy512_final", 41144025088), ("val512_four_reads", 84743815168), ("train768_two_reads", 124690366464))}
    result = resource_plan(archived, 831, 889)
    assert result["paths"]["final_only"]["extra_fusion_mac"] > result["paths"]["midpoint_final"]["two_updater_mac"]
    assert result["paths"]["four_stage"]["lcpr_fusion_reads"] == 4
    assert 889 < result["projected_seconds_with_25pct_reserve"] < 1800


@pytest.mark.skipif(os.name == "nt", reason="POSIX shell and timeout semantics")
def test_lf_wrapper_dummy_exit_and_hard_timeout(tmp_path):
    script = Path("scripts/run_lc008f.sh")
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash", "-n", str(script)], check=True)
    auth = tmp_path/"auth.json"
    auth.write_text("{}\n", encoding="utf-8")
    dummy = tmp_path/"python"
    dummy.write_text("#!/bin/sh\nexit 23\n", encoding="utf-8")
    dummy.chmod(0o700)
    root = tmp_path/"exit"
    env = os.environ | {"PATH": f"{tmp_path}:{os.environ['PATH']}"}
    result = subprocess.run(["bash", str(script), str(auth), "unused", str(root)], env=env)
    assert result.returncode == 23 and (root/"exit_status.txt").read_text().strip() == "23"
    root = tmp_path/"timeout"
    result = subprocess.run(["bash", "scripts/lc008b2_timed_attempt.sh", str(root), str(auth), ".1", ".1", "sleep", "5"])
    assert result.returncode == 124 and (root/"exit_status.txt").read_text().strip() == "124"
    assert (root/"exit_time.txt").is_file()
