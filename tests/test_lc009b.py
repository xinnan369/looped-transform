import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch
from torch.nn import functional as F

from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.hqr import rank_loss
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.prs import PRS_LOSS_FIELDS, sort_loss
from loopcrowd.targets import dqs_targets
from loopcrowd.training import fit, supervised_point_loss
from scripts.archive_lc008f import historical_tables
from scripts.archive_lc009b import close_out, extra_references, matched_tp_rows, prs_decision, prs_evidence
from scripts.run_lc007d import read_json
from scripts.run_lc009b import CONFIG, SCREEN, authorize
from test_lc009a import batch_target


@pytest.fixture(autouse=True)
def cpu_without_updates(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *a, **k: pytest.fail("unexpected optimizer step"))


def reference(z, q):
    gap = q[:, None] - q
    selected = gap > 0
    weights = gap[selected]
    high, low = selected.nonzero(as_tuple=True)
    z = z.float()
    return (F.softplus(z[low]-z[high]) * weights).sum() / weights.sum()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("size", [11, 263])
def test_blocked_formula_value_gradient_precision_and_permutation(dtype, size):
    q = ((torch.arange(size) % 11).float()/10).requires_grad_()
    scores = torch.linspace(-1000., 1000., size, dtype=dtype).requires_grad_()
    diagnostics = {}
    loss = sort_loss(scores, q, diagnostics)
    grad, qgrad = torch.autograd.grad(loss, (scores, q), allow_unused=True)
    brute = reference(scores, q.detach())
    brute_grad, = torch.autograd.grad(brute, scores)
    assert qgrad is None and torch.isfinite(loss) and loss.dtype == torch.float32
    torch.testing.assert_close(loss, brute, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(grad, brute_grad, rtol=.008 if dtype == torch.bfloat16 else 1e-5, atol=2e-8)
    order = torch.randperm(size, generator=torch.Generator().manual_seed(42))
    torch.testing.assert_close(sort_loss(scores[order], q[order]), loss, rtol=1e-6, atol=1e-6)
    gap = (q[:, None]-q).detach()
    assert diagnostics["prs_eligible_pairs"] == (gap > 0).sum()
    torch.testing.assert_close(diagnostics["prs_pair_weight"], gap[gap > 0].sum())
    assert sum(diagnostics[f"prs_tier_{i}"] for i in range(11)) == size


@pytest.mark.parametrize("count", [0, 1, 7])
def test_empty_single_and_equal_quality_have_connected_zero(count):
    logits = torch.ones(count, requires_grad=True)
    diagnostics = {}
    loss = sort_loss(logits, torch.ones(count), diagnostics)
    grad, = torch.autograd.grad(loss, logits)
    assert loss.item() == 0 and not grad.any()
    assert diagnostics["prs_eligible_pairs"] == 0 and diagnostics["prs_pair_weight"] == 0
    assert diagnostics["prs_tier_10"] == count


def test_tied_logits_get_promotion_demotion_and_exact_weight():
    z = torch.zeros(2, requires_grad=True)
    diag = {}
    loss = sort_loss(z, torch.tensor([.1, .2]), diag)
    g, = torch.autograd.grad(loss, z)
    assert loss.item() == pytest.approx(np.log(2))
    assert diag["prs_tied_fraction"] == 1 and diag["prs_pair_weight"] == pytest.approx(.1)
    torch.testing.assert_close(g, torch.tensor([.5, -.5]), rtol=0, atol=0)


def test_strict_quality_tiers_including_endpoints():
    target = batch_target([[2., 2.]])
    target["dqs_spacing"][:] = 20.
    positive = target["labels"].bool()
    for index in range(11):
        for side in (-1e-7, 0., 1e-7):
            target["dqs_gt_xy"][0, 0, 0, 0, 0] = 2 + index + side
            q = dqs_targets(target["offsets"], target, positive)[positive]
            expected = min(10, 10-index+int(side < 0))
            stats = {}
            sort_loss(torch.ones(1), q, stats)
            assert stats[f"prs_tier_{expected}"] == 1


def test_cross_crop_exact_reuse_with_padding_overflow_and_detachment(monkeypatch):
    first = batch_target([[1., 1.], [2., 1.], [3., 1.]])
    second = batch_target([[1., 1.]])
    assert first["overflow"] == 1
    target = {key:torch.cat((first[key], second[key])) for key in first}
    target["labels"][:, 0, 0, -1] = 1  # Deliberate invalid padded label.
    shape = target["labels"].shape
    z = torch.zeros(shape, requires_grad=True)
    early_logits = z.detach().clone().requires_grad_()
    offsets = target["offsets"].clone()
    offsets[1, 0, 0, 0, 0] += .5
    offsets.requires_grad_()
    early, final = {"logits":early_logits}, {"logits":z, "offsets":offsets, "hqr_residual":torch.zeros(1)}
    baseline_stats = {}
    baseline = rank_loss(early, final, target, baseline_stats)
    calls = []

    def count_targets(*args):
        calls.append(args[2])
        return dqs_targets(*args)

    monkeypatch.setattr("loopcrowd.hqr.dqs_targets", count_targets)
    stats = {}
    rank, sorting = rank_loss(early, final, target, stats, prs=True)
    assert len(calls) == 1 and stats["prs_positive_slots"] == 3
    assert baseline == rank and all(stats[key] == value for key, value in baseline_stats.items())
    old_g, = torch.autograd.grad(baseline, z)
    rank_g, = torch.autograd.grad(rank, z, retain_graph=True)
    assert torch.equal(old_g, rank_g)
    sort_g, early_g, offset_g = torch.autograd.grad(sorting, (z, early_logits, offsets), allow_unused=True)
    assert early_g is None and offset_g is None and not sort_g[~calls[0]].any()
    assert stats["prs_eligible_pairs"] == 2
    assert (sort_g[0][calls[0][0]] < 0).all() and (sort_g[1][calls[0][1]] > 0).all()


def test_model_state_readouts_and_supervision_parity(monkeypatch):
    cfg = read_config(CONFIG)
    base = {k:v for k,v in cfg.items() if k != "prs"}
    torch.manual_seed(42)
    model0 = make_model(base, False).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    model = make_model(cfg, False).eval()
    assert torch.equal(rng, torch.get_rng_state()) and len(model.state_dict()) == 95
    torch.testing.assert_close(model.state_dict(), model0.state_dict(), rtol=0, atol=0)
    image = torch.zeros((2, 3, 16, 16))
    with torch.inference_mode():
        torch.testing.assert_close(model(image), model0(image), rtol=0, atol=0)
        torch.testing.assert_close(model.forward_depth_stages(image, diagnostic=True),
                                   model0.forward_depth_stages(image, diagnostic=True), rtol=0, atol=0)
    targets = [batch_target([[1., 1.]]) for _ in range(2)]
    target = {k:torch.cat([t[k] for t in targets]) for k in targets[0]}
    target["dqs_gt_xy"][1, 0, 0, 0, 0] += 3
    image = torch.zeros((2, 3, 12, 20))
    old, new = {}, {}
    value0 = supervised_point_loss(model0, image, target, base, old)
    calls = []
    forward = model.forward_depth_stages

    def forward_once(images, **flags):
        calls.append(flags)
        return forward(images, **flags)

    monkeypatch.setattr(model, "forward_depth_stages", forward_once)
    value = supervised_point_loss(model, image, target, cfg, new)
    assert calls == [{"hqr_stats": True}]
    assert set(PRS_LOSS_FIELDS) <= new.keys()
    torch.testing.assert_close(value, value0 + .02*new["prs_sort_loss"], rtol=1e-6, atol=1e-6)
    assert all(torch.equal(value, new[key]) for key, value in old.items())


def test_config_requires_hqr_and_discards_explicit_off(tmp_path):
    raw = read_json(CONFIG)
    cfg = tmp_path/"recipe.json"
    cfg.write_text(json.dumps(raw | {"prs":False}))
    assert "prs" not in read_config(cfg)
    for changed in ({"hqr":False}, {"prs":1}):
        cfg.write_text(json.dumps(raw | changed))
        with pytest.raises(ValueError, match="PRS requires HQR"):
            read_config(cfg)


@pytest.mark.parametrize("enabled", [True, False])
def test_resume_rejects_both_prs_hqr_directions(tmp_path, enabled):
    cfg = read_config(CONFIG) | {"pretrained":False}
    off = {k:v for k,v in cfg.items() if k != "prs"}
    use, save = (cfg, off) if enabled else (off, cfg)
    manifest = tmp_path/"fixture.jsonl"
    Image.new("RGB", (8, 8)).save(tmp_path/"tile.png")
    write_manifest(manifest, [Record(k, "fixture", k, "tile.png", 8, 8, []) for k in ("train", "val")])
    cpu = torch.device("cpu")
    torch.save(dict(config=save, data_sha256=file_sha(manifest), git_commit=provenance(use,cpu,manifest)["git_commit"]),
               tmp_path/"last.pt")
    with pytest.raises(ValueError, match="resume requires matching"):
        fit(use, manifest, tmp_path, cpu, resume=True)


def test_gates_losses_and_missing_archive(tmp_path):
    plan = read_json(SCREEN)
    extra, _ = extra_references()
    tables = historical_tables() | extra
    hqr = tables["HQR"]
    training = [dict(row, prs_total_final_loss=row["hqr_total_final_loss"]) for row in hqr["training"]]
    decision = prs_decision(training, hqr["metrics"], tables, plan["decision"])
    assert decision["checks"]["mae"] and decision["checks"]["rmse"]
    assert not decision["checks"]["nap"] and not decision["checks"]["fp"] and not decision["checks"]["fn"]
    assert not decision["checks"]["cv_below_u"] and not decision["checks"]["stability"]
    assert decision["decision"] == "fail"
    assert decision["next_execution"] == "STOP"
    assert decision["hqr_total_final_objective"] == decision["prs_total_final_objective"]
    assert decision["original_final_objective"] != decision["prs_total_final_objective"]
    result = tmp_path/"archive"
    assert not close_out(tmp_path, tmp_path/"unused", result)
    saved = read_json(result/"evidence.json")
    assert saved["next_execution"] == "STOP" and saved["max_additional_attempts"] == 0


def test_telemetry_archive_checks_hqr_objective_and_pair_counts():
    rec = dict.fromkeys(PRS_LOSS_FIELDS, 0.)
    rec.update(prs_sort_loss=.5, prs_positive_slots=2, prs_eligible_pairs=1, prs_tied_fraction=1,
               prs_pair_weight=.1, prs_tier_0=1, prs_tier_1=1, prs_total_final_loss=.51,
               hqr_total_final_loss=.50, hqr_positive_slots=2)
    rows = [{}]
    prs_evidence([rec], rows)
    assert rows[0]["prs_total_final_loss"] == .51
    with pytest.raises(ValueError, match="loss decomposition"):
        prs_evidence([rec | {"prs_total_final_loss":.52}], [{}])


def test_raw_match_diagnostics_use_assigned_gt_and_frozen_cutoff():
    data = dict(points=np.array([[0., 0.], [10., 0.]]),
                final_xy_score=np.array([[1., 0., .30], [.5, 0., .25], [10., 1., .9]]),
                final_owned=np.array([True, True, False]))
    rows = list(matched_tp_rows(data, {"model":"fixture"}))
    assert len(rows) == 100
    at_10 = [r for r in rows if r["delta"] == .10]
    assert sum(r["tp"] for r in at_10) == 1
    at_15 = [r for r in rows if r["delta"] == .15]
    assert sum(r["tp"] for r in at_15) == 2 and sum(r["owned_tp"] for r in at_15) == 1
    assert sum(r["owned_above_cutoff"] for r in at_15) == 0


def test_authorization_distinguishes_prs_from_parent():
    plan = read_json(SCREEN)
    owner = {key:plan[key] for key in ("issue", "recipe_file_sha256", "recipe_sha256",
                                      "manifest_sha256", "weight_sha256", "initial_sha256")}
    owner.update(owner_message_ref="fixture", approved_at="fixture", approval_scope=plan["scope"],
                 limits=plan["limits_if_approved"], config_sha256="plan", source_tree="tree", code_commit="head",
                 reviewed_commit="head", freeze_manifest_sha256="freeze",
                 technical_review="https://github.com/xinnan369/looped-transform/pull/58#pullrequestreview-123")
    with pytest.raises(ValueError, match="parent HQR review"):
        authorize(owner, plan, "plan", "head", "tree", "freeze")
    owner["technical_review"] = owner["technical_review"].replace("/58#", "/60#")
    authorize(owner, plan, "plan", "head", "tree", "freeze")
    with pytest.raises(ValueError, match="same|exact|scope"):
        authorize(owner, plan, "plan", "new_head", "tree", "freeze")


@pytest.mark.skipif(sys.platform=="win32" or shutil.which("timeout") is None, reason="uses GNU timeout on WSL")
def test_lf_wrapper_dummy_exit(tmp_path):
    script = Path("scripts/run_lc009b.sh")
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash", "-n", str(script)], check=True)
    dummy = tmp_path/"python"
    dummy.write_text("#!/bin/sh\nexit 23\n")
    dummy.chmod(0o700)
    auth = tmp_path/"auth.json"
    auth.write_text("{}")
    output = tmp_path/"result"
    run = subprocess.run(["bash", str(script), str(auth), "unused", str(output)],
                         env=os.environ | {"PATH":f"{tmp_path}:{os.environ['PATH']}"}, timeout=5)
    assert run.returncode == 23 and (output/"exit_status.txt").read_text().strip() == "23"
