import json
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.experiment import file_sha, make_model, read_config
from loopcrowd.grouped_validation import grouped_validation
from loopcrowd.inference import autocast, score_union
from loopcrowd.lcsr_diagnostic import LCSRLedger, capture_due, views_from_union
from loopcrowd.manifest import Record, write_manifest
from loopcrowd import training
from scripts.archive_lc008b2 import archive, pool_diagnostics, same_geometry
from scripts.run_lc008b2 import SCREEN, authorize, claim_attempt, git, require_clean_checkout, verify_source
from scripts.run_lc007d import read_json

CONFIG = Path("configs/lc008b1_lcsr.json")
CPU = torch.device("cpu")


def test_forward_only_stage3_preserves_bf16_cast_cache_and_train_gradient():
    torch.set_num_threads(2)
    cfg = read_config(CONFIG)
    torch.manual_seed(42)
    baseline = make_model({k: v for k, v in cfg.items() if k != "lcsr"}, initialize=False)
    torch.manual_seed(42)
    model = make_model(cfg, initialize=False)
    seen = []
    hook = model.point_logits.register_forward_hook(
        lambda _, args, output: seen.append((torch.is_grad_enabled(), output.dtype, output.requires_grad)))
    x = torch.rand(2, 3, 24, 41)
    for net in (baseline, model):
        with autocast(CPU, "bf16"):
            prediction = net(x)
            loss = prediction["logits"].float().square().mean() + prediction["offsets"].float().mean()
        loss.backward()
    hook.remove()
    assert seen == [(False, torch.bfloat16, False), (True, torch.bfloat16, True)]
    for name, param in baseline.named_parameters():
        torch.testing.assert_close(param.grad, dict(model.named_parameters())[name].grad, rtol=0, atol=0)
    assert torch.count_nonzero(model.point_logits.weight.grad)
    assert torch.count_nonzero(model.loop_norm_layers()[2][0].weight.grad)


def test_union_threshold_crossings_flags_exact_equality_and_original_ties():
    old = torch.tensor([.04, .08, .20, .35, .40, .40, .02, .80, .9, .02, .02, .7]).reshape(1, 1, 3, 4)
    new = torch.tensor([.08, .04, .35, .20, .40, .40, .02, .75, .9, .02, .02, .7]).reshape(1, 1, 3, 4)
    offsets = torch.full((1, 1, 2, 3, 4), .5)
    tile = dict(tile_id=0, image_xyxy=[0, 0, 15, 9], ownership_xyxy=[4, 0, 15, 9])
    pair, ids, valid, owned = score_union({"logits": old.logit()}, {"logits": new.logit(), "offsets": offsets},
                                         tile, .05, 4)
    (a, ac, ax), (b, bc, bx) = tuple(views_from_union(pair, ids, valid, owned, .05, .30))
    assert (a & ~b).sum() == (b & ~a).sum() == 1
    assert (ac & ~bc).sum() == (bc & ~ac).sum() == 1
    assert len(ax) == len(bx) == 2 and np.array_equal(ax, bx)
    assert np.any(valid & ~owned)
    assert len(pair) == 9
    exact = np.array([[0., 0., float(np.float32(.05)), .31], [0., 0., .30, .40]])
    ea, eb = views_from_union(exact, ids[:2], np.ones(2, bool), np.ones(2, bool), .05, .30)
    assert ea[0].tolist() == [False, True] and not ea[1].any()
    assert eb[0].all() and eb[1].all()
    packed = dict(pair_xy_scores=pair, pair_ids=ids, pair_in_frame=valid, pair_owned=owned)
    for stage, mask, excluded, col in (("native_final", a, ax, 2), ("final", b, bx, 3)):
        packed.update({f"{stage}_xy_score": pair[mask][:, [0, 1, col]], f"{stage}_ids": ids[mask],
                       f"{stage}_owned": owned[mask], f"{stage}_out_of_frame_ids": excluded})
    result = same_geometry(np.array([[2., 2.], [6., 6.]]), packed)
    for scope in result.values():
        metrics = pool_diagnostics([{"geometry": scope}])
        assert metrics["membership"]["entered"] == metrics["membership"]["exited"] == 1
        np.testing.assert_allclose(np.asarray(metrics["fixed_common_delta"]) + metrics["membership_order_residual"],
                                   metrics["full_delta"], rtol=0, atol=1e-12)
    ranked_ties = result["raw"]["common_native"].scores
    assert np.count_nonzero(ranked_ties == np.float32(.40)) == 2


def test_grouped_same_forward_reuses_reads_and_does_not_change_metrics(tmp_path):
    torch.set_num_threads(2)
    cfg = read_config(CONFIG) | {"pretrained": False, "tile_size": 32, "tile_overlap": 8, "precision": "fp32"}
    model = make_model(cfg, initialize=False).eval()
    with torch.no_grad():
        model.point_logits.bias.fill_(0.5)
        model.score_refiner.output.bias.fill_(.25)
    image = Image.new("RGB", (58, 21))
    image.save(tmp_path / "frame.png")
    record = Record("v", "fixture", "val", "frame.png", 58, 21, [[3., 3.]])
    ledger = LCSRLedger(tmp_path / "ledger", [record], dict(git_commit="code", config_sha256="config",
                                                          data={"sha256": "manifest"}), 7200)
    calls = []
    hooks = [part.register_forward_hook(lambda module, args, value: calls.append(module))
             for part in (model.blocks[0], model.fuse, model.point_offsets)]
    args = (model, [record], tmp_path, cfg, CPU)
    kwargs = dict(staged=True, boundaries=(2., 100.), check=lambda: None)
    normal = grouped_validation(*args, **kwargs)
    baseline_calls = tuple(calls)
    calls.clear()
    captured = grouped_validation(*args, **kwargs, lcsr_ledger=ledger)
    assert normal == captured and tuple(calls) == baseline_calls
    for hook in hooks:
        hook.remove()
    assert len(ledger.items) == 1 and ledger.items[0]["tiles"] > 1
    assert len(calls) == ledger.items[0]["tiles"] * 12
    index = ledger.validate()
    assert read_json(ledger.directory / "progress.json")["status"] == "awaiting_checkpoint"
    ckpt = tmp_path / "last.pt"
    ckpt.write_bytes(b"serialized synthetic checkpoint")
    ledger.seal(ckpt, 40, 7200, index)
    assert read_json(ledger.directory / "progress.json")["checkpoint"]["sha256"] == file_sha(ckpt)
    with np.load(ledger.directory / "00.npz", allow_pickle=False) as raw:
        result = same_geometry(raw["points"], raw)
        assert np.any(~raw["pair_in_frame"])
        assert result["raw"]["membership"]["common"] > 0
    (ledger.directory / "00.npz").write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="changed"):
        ledger.seal(ckpt, 40, 7200, index)


@pytest.mark.parametrize("mode", ["lcsr", "qacs", "dqs", "lcpr", "hqr"])
def test_fit_routes_capture_only_to_e40_ema_without_any_optimizer_step(tmp_path, monkeypatch, mode):
    torch.set_num_threads(2)
    path = {"lcsr": CONFIG, "qacs": Path("configs/lc008c_qacs.json"), "dqs": Path("configs/lc008e_dqs.json"),
            "lcpr": Path("configs/lc008f_lcpr.json"), "hqr": Path("configs/lc009a_hqr.json")}[mode]
    cfg = read_config(path) | {"pretrained": False, "tile_size": 16, "tile_overlap": 4, "precision": "fp32"}
    Image.new("RGB", (16, 16)).save(tmp_path / "frame.png")
    records = [Record(split, "fixture", split, "frame.png", 16, 16, [[1., 1.]]) for split in ("train", "val")]
    manifest = tmp_path / "manifest.jsonl"
    write_manifest(manifest, records)
    reached = []
    grouped = training.grouped_validation
    epoch = 0

    def fake_epoch(model, optimizer, scaler, loader, config, device, schedule, *, ema, guard, loop_counts=None):
        nonlocal epoch
        assert loop_counts is None
        epoch += 1
        schedule.global_step += 180
        ema.step = schedule.global_step  # Metadata only. No parameter update.
        return {"global_step": schedule.global_step}

    def fake_group(*args, **kwargs):
        capture = kwargs.get(f"{mode}_ledger")
        reached.append((epoch, capture is not None, kwargs.get("dqs_metrics", False)))
        if capture is not None:
            return grouped(*args, **kwargs)
        return {stage: {"count": {"mae": 1.0}} for stage in ("early", "final")}, []

    def checkpoint(path, state):
        path.write_text(json.dumps({"epoch": state["history"][-1]["epoch"],
                                    "step": state["ema"]["step"]}), encoding="utf-8")

    def prohibit(*args, **kwargs):
        pytest.fail("no synthetic optimizer step is authorized")

    monkeypatch.setattr(training, "_epoch", fake_epoch)
    monkeypatch.setattr(training, "grouped_validation", fake_group)
    monkeypatch.setattr(training, "checkpoint", checkpoint)
    monkeypatch.setattr(torch.optim.AdamW, "step", prohibit)
    run = tmp_path / "run"
    options = {f"capture_{mode}": True}
    training.fit(cfg, manifest, run, CPU, **options)
    assert len(reached) == 80 and [i for i, x in enumerate(reached) if x[1]] == [79]
    assert [i for i, x in enumerate(reached) if x[2]] == (list(range(71, 80, 2)) if mode == "dqs" else [])
    final = read_json(run / "history.json")
    history_key = f"{mode}_ledger_index"
    assert all(history_key not in row for row in final[:-1])
    ledger = read_json(run / f"{mode}_e40_ema" / "progress.json")
    assert ledger["image_index"] == final[-1][history_key] and ledger["status"] == "complete"
    assert ledger["checkpoint"]["sha256"] == file_sha(run / "last.pt")
    assert capture_due(True, 40, "ema") and not capture_due(False, 40, "ema")
    with pytest.raises(ValueError, match="fresh fixed E40"):
        training.fit(cfg, manifest, run, CPU, resume=True, **options)


def test_closed_ledger_and_launch_authorization_guards(tmp_path):
    record = Record("v", "fixture", "val", "frame.png", 16, 16, [])
    meta = dict(git_commit="code", config_sha256="config", data={"sha256": "manifest"})
    ledger = LCSRLedger(tmp_path / "ledger", [record], meta, 7200)
    with pytest.raises(ValueError, match="incomplete"):
        ledger.validate()
    with pytest.raises(ValueError, match="7200"):
        LCSRLedger(tmp_path / "wrong", [record], meta, 7199)
    plan = read_json(SCREEN)
    fields = ("recipe_file_sha256", "recipe_sha256", "manifest_sha256", "weight_sha256", "initial_sha256")
    owner = {key: plan[key] for key in fields} | dict(
        code_commit="reviewed", reviewed_commit="reviewed", source_tree="tree", independent_review="synthetic comment",
        owner_message_ref="synthetic test", approved_at="synthetic", issue=47, approval_scope=plan["scope"],
        config_sha256="plan", limits=plan["limits_if_approved"], freeze_manifest_sha256="freeze")
    authorize(owner, plan, "plan", "reviewed", "tree", "freeze")
    with pytest.raises(ValueError, match="exact recipe"):
        authorize(owner | {"reviewed_commit": "stale"}, plan, "plan", "reviewed", "tree", "freeze")
    direct = {key: value for key, value in owner.items() if key not in ("reviewed_commit", "independent_review")}
    direct.update(owner_direct_launch="直接启动训练", direct_launch_commit="reviewed")
    authorize(direct, plan, "plan", "reviewed", "tree", "freeze")
    with pytest.raises(ValueError, match="exact recipe"):
        authorize(direct | {"direct_launch_commit": "stale"}, plan, "plan", "reviewed", "tree", "freeze")
    marker = tmp_path / "state" / "attempt.json"
    claim_attempt(marker, owner, tmp_path / "first")
    with pytest.raises(FileExistsError):
        claim_attempt(marker, owner, tmp_path / "new-output-does-not-rearm")


def test_archive_early_wrapper_failure_retains_partial_evidence(tmp_path):
    root = tmp_path / "run-root"
    root.mkdir()
    (root / "exit_status.txt").write_text("1\n", encoding="utf-8")
    (root / "launch_time.txt").write_text("synthetic time\n", encoding="utf-8")
    (root / "exit_time.txt").write_text("synthetic time\n", encoding="utf-8")
    out = tmp_path / "archive"
    assert not archive(root, out, tmp_path / "unneeded-reference")
    result = read_json(out / "evidence.json")
    assert result["status"].startswith("BLOCKED")
    assert result["available_run_evidence"]["exit_status.txt"]["sha256"] == file_sha(root / "exit_status.txt")
    assert not (out / "decision.json").exists()


def test_untracked_module_blocks_source_verification_and_final_check(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    git("init", "-q")
    entry = Path("scripts/entry.py")
    entry.parent.mkdir()
    entry.write_text("value = 1\n", encoding="utf-8")
    git("add", "--", str(entry))
    git("-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-qm", "fixture")
    revision = git("rev-parse", "HEAD")
    plan = {"parent": revision}
    freeze = {"source_commit": revision, "source_tree": git("rev-parse", "HEAD^{tree}"),
              "files": {entry.as_posix(): file_sha(entry)}}
    verify_source(plan, freeze, revision)
    shadow = Path("scripts/shadow.py")
    shadow.write_text("value = 2\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no untracked files"):
        require_clean_checkout()
    with pytest.raises(ValueError, match="no untracked files"):
        verify_source(plan, freeze, revision)


@pytest.mark.skipif(sys.platform == "win32" or shutil.which("timeout") is None, reason="GNU timeout is tested on WSL")
@pytest.mark.parametrize(("command", "expected"), [("exit 0", 0), ("exit 19", 19), ("sleep 5", 124), (None, 1)])
def test_lf_sh_wrapper_status_success_failure_timeout_and_early_failure(tmp_path, command, expected):
    for name in ("scripts/run_lc008b2.sh", "scripts/run_lc008c.sh", "scripts/lc008b2_timed_attempt.sh"):
        assert b"\r" not in Path(name).read_bytes()
        subprocess.run(["bash", "-n", name], check=True)
    auth = tmp_path / "auth.json"
    if command is not None:
        auth.write_text("{}", encoding="utf-8")
    output = tmp_path / "run"
    result = subprocess.run(["bash", "scripts/lc008b2_timed_attempt.sh", str(output), str(auth),
                             ".1", "1", "bash", "-c", command or "exit 0"], timeout=5)
    assert result.returncode == expected
    assert (output / "exit_status.txt").read_bytes() == str(expected).encode() + b"\n"
