import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.crops import crop_points
from loopcrowd.data import TrainingCrops, training_spacings
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.grouped_validation import DQS_FUSED_METRIC, grouped_validation
from loopcrowd.inference import decode, fused_dqs_candidates
from loopcrowd.lcsr_diagnostic import DQSLedger
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches, point_nap, point_spacing
from loopcrowd.targets import dqs_quality_loss, dqs_targets, point_targets
from loopcrowd.training import fit, optimizer_for, supervised_point_loss
from scripts.archive_lc008e import archive, epoch_evidence, fusion_groups, fusion_rows
from scripts.run_lc007d import read_json
from scripts.run_lc008e import CONFIG, DIRECT_INSTRUCTION, DIRECT_TECHNICAL_HEAD, DIRECT_TECHNICAL_REVIEW, SCREEN, authorize


CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def no_optimizer_step(monkeypatch):
    torch.set_num_threads(2)
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *args, **kwargs: pytest.fail("unexpected optimizer step"))


def batched(points, spacings, **kwargs):
    return {k: v.unsqueeze(0) for k, v in point_targets(points, 8, 8, spacings=spacings, **kwargs).items()}


def test_exact_dqs_deltas_from_native_stride_and_strict_evaluator():
    target = batched([[2., 2.]], [20.])
    positive = target["labels"].bool()
    offsets = target["offsets"].clone().requires_grad_()
    for index, delta in enumerate(NAP_THRESHOLDS, 1):
        geometry = target["dqs_gt_xy"].clone()
        geometry[0, 0, 0, 0, 0] += index
        labels = dqs_targets(offsets, target | {"dqs_gt_xy": geometry}, positive)
        assert labels[positive].item() == pytest.approx((10 - index) / 10)
        assert not labels.requires_grad and not labels[~positive].any()
        for side, epsilon in ((-1, -1e-7), (1, 1e-7)):
            geometry[0, 0, 0, 0, 0] = 2 + index + epsilon
            labels = dqs_targets(offsets, target | {"dqs_gt_xy": geometry}, positive)
            expected = (11 - index if side < 0 else 10 - index) / 10
            assert labels[positive].item() == pytest.approx(expected), delta
    # An eighth-cell error is half a native pixel, not a ratio of half a tile.
    local = batched([[5.5, 5.]], [2.])
    shifted = local["offsets"].clone()
    shifted[0, 0, 0, 1, 1] += .125
    assert dqs_targets(shifted, local, local["labels"].bool())[0, 0, 1, 1].item() == pytest.approx(.5)


def test_spacing_keeps_original_crop_identity_duplicates_and_overflow(tmp_path, monkeypatch):
    points = [[7.5, 1.], [1., 1.], [8.5, 1.], [8.5, 1.], [9., 1.], [15., 1.]]
    rec = Record("a", "synthetic", "train", "synthetic.png", 16, 8, points)
    Image.new("RGB", (16, 8)).save(tmp_path / rec.image_path)
    config = read_config(CONFIG) | {"train_crop_size": 8}
    monkeypatch.setattr(TrainingCrops, "origin", lambda *args: (8, 0))
    tile, dqs = TrainingCrops([rec], tmp_path, config, 1)[0]
    other, base = TrainingCrops([rec], tmp_path, config | {"dqs": False}, 1)[0]
    torch.testing.assert_close(tile, other, atol=0, rtol=0)
    torch.testing.assert_close({k: dqs[k] for k in base}, base, atol=0, rtol=0)
    cropped, ids = crop_points(np.array(points), 8, 0, 8, return_indices=True)
    assert ids.tolist() == [2, 3, 4, 5] and dqs["overflow"] == 1
    full, = training_spacings([rec])
    assert dqs["dqs_spacing"][0, 0, 0] == pytest.approx(.5)
    assert dqs["dqs_spacing"][1, 0, 0] == full[3]
    assert dqs["dqs_spacing"][0, 0, 1] == full[5]
    assert dqs["dqs_gt_xy"][0, :, 0, 0].tolist() == [.5, 1.]
    assert dqs["dqs_spacing"][0, 0, 0] != point_spacing(cropped)[0]
    # A reflected coordinate still carries the original point's spacing through re-sorting.
    flipped = cropped.copy()
    flipped[:, 0] = 7.75 - flipped[:, 0]
    reflected = point_targets(flipped, 8, 8, spacings=full[ids])
    assert reflected["dqs_gt_xy"][0, :, 0, 0].tolist() == [.75, 1.]
    assert reflected["dqs_spacing"][0, 0, 0] == full[5]
    with pytest.raises(ValueError, match="training records"):
        training_spacings([Record("v", "synthetic", "val", "fixture", 1, 1, [])])
    np.testing.assert_array_equal(point_spacing(np.array([[1., 1.]])), [1.])
    np.testing.assert_array_equal(point_spacing(np.array([[1., 1.], [2., 1.]])), [1., 1.])
    np.testing.assert_array_equal(point_spacing(np.array([[1., 1.], [1., 1.]])), [1e-12, 1e-12])
    np.testing.assert_array_equal(point_spacing(np.array([[1., 1.], [1., 1.], [3., 1.]])), [1., 1., 2.])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("mode", ["mixed", "no_positive", "no_negative", "no_valid"])
def test_balanced_quality_loss_gradients_and_padding(dtype, mode):
    kwargs = dict(valid_width=1, valid_height=1) if mode == "no_negative" else dict(valid_width=4)
    if mode == "no_valid":
        kwargs = dict(valid_width=0)
    points = {"mixed": [[1., 1.]], "no_negative": [[.25, .25], [.5, .5]]}.get(mode, [])
    target = batched(points, [1.] * len(points), **kwargs)
    mask = target["valid"].expand_as(target["labels"])
    pos = mask & target["labels"].bool()
    neg = mask & ~pos
    q = torch.where(pos, -1000., 1000.).to(dtype)
    q[~mask] = float("nan")
    q.requires_grad_()
    pred = {"quality_logits": q, "offsets": target["offsets"].to(dtype).clone().requires_grad_()}
    stats = {}
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        loss = dqs_quality_loss(pred, target, stats)
    score, coordinates = torch.autograd.grad(loss, (q, pred["offsets"]), allow_unused=True)
    assert coordinates is None and loss.dtype == torch.float32 and torch.isfinite(loss)
    assert torch.isfinite(score).all() and not score[~mask].any()
    assert torch.all(score[pos] < 0) and torch.all(score[neg] > 0)
    assert float(score[pos].sum()) == pytest.approx(-1. if pos.any() else 0., abs=.004)
    assert float(score[neg].sum()) == pytest.approx(.1 if neg.any() else 0., abs=.002)
    assert loss.item() == 1000 * bool(pos.any()) + 100 * bool(neg.any())
    assert (stats["dqs_positive_loss"] == 1000) == bool(pos.any())


def test_same_rng_states_base_gradients_and_decoder_read_count(tmp_path):
    config = read_config(CONFIG)
    baseline = {k: v for k, v in config.items() if k != "dqs"}
    torch.manual_seed(42)
    old = make_model(baseline, initialize=False).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    model = make_model(config, initialize=False).eval()
    assert torch.equal(rng, torch.get_rng_state())
    original, new = old.state_dict(), model.state_dict()
    torch.testing.assert_close(original, {k: new[k] for k in original}, atol=0, rtol=0)
    assert set(new) - set(original) == {"quality_head.weight", "quality_head.bias"}
    assert sum(p.numel() for p in model.parameters()) == 1599304
    assert not model.quality_head.weight.any() and not model.quality_head.bias.any()
    frames = torch.rand(1, 3, 8, 8)
    reads, quality = [], []
    hooks = [model.fuse.register_forward_hook(lambda *args: reads.append(1)),
             model.quality_head.register_forward_hook(lambda *args: quality.append(1))]
    with torch.no_grad():
        for diagnostic, count in ((None, 1), (False, 2), (True, 4)):
            for q in (False, True):
                reads.clear()
                quality.clear()
                got = {"final": model(frames, quality=q)} if diagnostic is None else model.forward_depth_stages(frames, diagnostic=diagnostic, quality=q)
                want = {"final": old(frames)} if diagnostic is None else old.forward_depth_stages(frames, diagnostic=diagnostic)
                assert len(reads) == count and len(quality) == int(q)
                if q:
                    assert torch.all(got["final"].pop("quality_logits").sigmoid() == .5)
                torch.testing.assert_close(got, want, atol=0, rtol=0)
    for hook in hooks:
        hook.remove()
    target = batched([[1., 1.]], [1.])
    old_stats, base_stats = {}, {}
    old_loss = supervised_point_loss(old, frames, target, baseline, old_stats)
    base_loss = supervised_point_loss(model, frames, target, baseline, base_stats)
    torch.testing.assert_close(old_stats, base_stats, atol=0, rtol=0)
    old_loss.backward()
    base_loss.backward()
    torch.testing.assert_close([p.grad for p in old.parameters()],
                               [p.grad for k, p in model.named_parameters() if k in original], atol=0, rtol=0)
    model.zero_grad(set_to_none=True)
    stats = {}
    dqs = supervised_point_loss(model, frames, target, config, stats)
    dqs.backward()
    assert model.quality_head.weight.grad.abs().sum() > 0
    assert stats["final_loss"] == old_stats["final_loss"] and stats["early_loss"] == old_stats["early_loss"]
    torch.testing.assert_close(dqs.detach(), base_loss.detach() + .10 * stats["dqs_quality_loss"])
    with torch.no_grad():
        model.quality_head.weight[0, 0, 0, 0] = .01
    prediction = model.forward_depth_stages(frames, quality=True)["final"]
    loss = dqs_quality_loss(prediction, target)
    shared, coordinate = torch.autograd.grad(loss, (model.fuse[0].weight, model.point_offsets.weight), allow_unused=True)
    assert shared.abs().sum() > 0 and coordinate is None
    optimizer, ema = optimizer_for(model, config), ParameterEMA(model, .99)
    ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    assert len(ids) == len(set(ids)) == len(ema.shadow) and not optimizer.state and ema.step == 0
    named = dict(model.named_buffers())
    with ema.use_shadow():
        assert all(dict(model.named_buffers())[k] is v for k, v in named.items())
    path = tmp_path / "off.json"
    path.write_text(json.dumps(baseline | {"dqs": False}), encoding="utf-8")
    assert read_config(path) == baseline
    for mode in ("qacs", "lcsr"):
        path.write_text(json.dumps(config | {mode: True}), encoding="utf-8")
        with pytest.raises(ValueError, match="without LCSR or QACS"):
            read_config(path)


@pytest.mark.parametrize("enable", [False, True])
def test_resume_cannot_change_dqs_objective(enable, tmp_path):
    config = read_config(CONFIG) | {"pretrained": False}
    base = {k: v for k, v in config.items() if k != "dqs"}
    current, saved = (config, base) if enable else (base, config)
    Image.new("RGB", (8, 8)).save(tmp_path / "fixture.png")
    manifest = tmp_path / "fixture.jsonl"
    write_manifest(manifest, [Record(split, "test", split, "fixture.png", 8, 8, [[4., 4.]]) for split in ("train", "val")])
    torch.save(dict(config=saved, data_sha256=file_sha(manifest), git_commit=provenance(current, CPU, manifest)["git_commit"]),
               tmp_path / "last.pt")
    with pytest.raises(ValueError, match="resume requires matching"):
        fit(current, manifest, tmp_path, CPU, resume=True)


def test_fused_false_positive_ordering_origins_floor_and_ties():
    p = torch.tensor([[[[.9, .06, .05, .049, .9]]]], dtype=torch.float32)
    q = torch.tensor([[[[.01, .9, .99, .99, .01]]]], dtype=torch.float32)
    prediction = dict(logits=torch.logit(p), offsets=torch.zeros(1, 1, 2, 1, 5), quality_logits=torch.logit(q))
    base, ids, quality = decode(prediction, .05, with_quality=True)
    assert ids[:, 1].tolist() == [0, 1, 4]
    fuse = fused_dqs_candidates(base, quality)
    assert (fuse[:, 2] < .05).sum() == 2 and len(fuse) == len(base)
    gt = np.array([[4., 0.]])
    original, _ = image_matches(gt, base, NAP_THRESHOLDS)
    reordered, _ = image_matches(gt, fuse, NAP_THRESHOLDS)
    assert original.tolist() == [0, 2, 1] and reordered.tolist() == [1, 0, 2]
    identity, _ = image_matches(gt, fused_dqs_candidates(base, np.full(len(base), .5)), NAP_THRESHOLDS)
    np.testing.assert_array_equal(identity, original)
    rows, _ = fusion_rows(dict(points=gt, final_xy_score=base, final_quality=quality, final_fused_score=fuse[:, 2]), {})
    assert rows[-1]["p_fp_n"] == 2 and rows[-1]["p_tp_promoted"] == 1
    # The same low-p/high-q promotion hurts when that candidate is background.
    background = np.array([[0., 0.]])
    false_positive, _ = fusion_rows(dict(points=background, final_xy_score=base, final_quality=quality,
                                         final_fused_score=fuse[:, 2]), {})
    assert false_positive[-1]["p_fp_promoted"] == 1 and false_positive[-1]["p_tp_promoted"] == 0
    assert point_nap([(background, fuse)])["nap"] < point_nap([(background, base)])["nap"]
    with pytest.raises(ValueError, match="do not reconstruct"):
        fusion_rows(dict(points=gt, final_xy_score=base, final_quality=quality, final_fused_score=base[:, 2]), {})


def test_scheduled_grouped_capture_seals_q_without_new_forward(tmp_path):
    config = read_config(CONFIG) | {"pretrained": False, "tile_size": 32, "tile_overlap": 8, "precision": "fp32"}
    model = make_model(config, initialize=False).eval()
    with torch.no_grad():
        model.point_logits.bias.fill_(.5)
    tile = Image.new("RGB", (58, 21))
    tile.save(tmp_path / "tile.png")
    record = Record("val0", "fixture", "val", "tile.png", 58, 21, [[2., 2.], [10., 3.]])
    ledger = DQSLedger(tmp_path / "ledger", [record], dict(git_commit="fixture", config_sha256="a", data={"sha256": "b"}), 7200)
    options = dict(staged=True, boundaries=(2., 100.), check=lambda: None)
    hits = []
    hook = model.fuse.register_forward_hook(lambda *args: hits.append(1))
    original, rows = grouped_validation(model, [record], tmp_path, config, CPU, **options)
    reads = len(hits)
    hits.clear()
    archived, new_rows = grouped_validation(model, [record], tmp_path, config, CPU, dqs_metrics=True, dqs_ledger=ledger, **options)
    hook.remove()
    assert len(hits) == reads == ledger.items[0]["tiles"] * 4
    assert rows == new_rows
    final = archived["final"]
    assert final.pop(DQS_FUSED_METRIC) == final["nap_local_v1"]
    for bucket in final["density_groups"].values():
        if DQS_FUSED_METRIC in bucket:
            assert bucket.pop(DQS_FUSED_METRIC) == bucket["nap_local_v1"]
    assert archived == original
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"fixture")
    ledger.seal(checkpoint, 40, 7200, ledger.validate())
    assert read_json(ledger.directory / "progress.json")["status"] == "complete"
    with np.load(ledger.directory / "00.npz", allow_pickle=False) as data:
        assert np.all(data["final_quality"] == .5)
        rows, _ = fusion_rows(data, {})
        assert all(row["p_tp"] == row["s_tp"] and row["p_fp_rank_gain_sum"] == 0 for row in rows)


def test_late_evidence_separates_binary_and_total_drift():
    scores = {"nap": .2, "ap_by_delta": {str(k): .2 for k in NAP_THRESHOLDS}}
    final = {"nap_local_v1": scores, DQS_FUSED_METRIC: scores}
    history = [dict(epoch=36, final_loss=.25, dqs_quality_loss=.4, dqs_positive_loss=.3, dqs_negative_loss=1.,
                    dqs_total_final_loss=.29, ema_validation={"final": final | {"density_groups": {
                        group: final for group in ("low", "mid", "high")}}})]
    training = [{"final_loss": .25}]
    assert len(epoch_evidence(history, training, {"analysis_epochs": [36]})) == 44
    assert training[0]["final_loss"] == .25 and training[0]["dqs_total_final_loss"] == .29


def test_fusion_archive_and_incomplete_run_evidence(tmp_path):
    gt = np.array([[4., 0.]])
    base = np.array([[0., 0., .9], [4., 0., .06]])
    q = np.array([.01, .9], dtype=np.float32)
    fused = fused_dqs_candidates(base, q)
    per_image, images = [], []
    data = dict(points=gt, final_xy_score=base, final_quality=q, final_fused_score=fused[:, 2])
    for group in ("low", "mid", "high"):
        label = dict(density_group=group)
        rows, rank = fusion_rows(data, label)
        per_image.extend(rows)
        images.append((label, rank))
    def result(n):
        return {"nap_local_v1": point_nap([(gt, base)] * n), DQS_FUSED_METRIC: point_nap([(gt, fused)] * n)}
    reference = result(3) | {"density_groups": {group: result(1) for group in ("low", "mid", "high")}}
    summary, draws = fusion_groups(images, per_image, reference)
    assert len(summary) == len(draws) == 44
    assert all(row["q025"] > 0 and row["q975"] >= row["q025"] for row in draws)
    root, output = tmp_path / "partial", tmp_path / "archive"
    root.mkdir()
    (root / "runner.log").write_text("guard rejected attempt\n", encoding="utf-8")
    assert not archive(root, tmp_path / "unused", output)
    evidence = read_json(output / "evidence.json")
    assert evidence["status"].startswith("BLOCKED") and "runner.log" in evidence["available_run_evidence"]


def test_approval_exact_scope_and_launcher_shell(tmp_path):
    import os
    import subprocess

    plan = read_json(SCREEN)
    owner = {k: plan[k] for k in ("issue", "recipe_file_sha256", "recipe_sha256", "manifest_sha256", "weight_sha256", "initial_sha256")} | dict(
        code_commit="head", source_tree="tree", reviewed_commit="head", independent_review="fixture", owner_message_ref="fixture",
        approved_at="fixture", approval_scope=plan["scope"], limits=plan["limits_if_approved"], config_sha256="plan", freeze_manifest_sha256="freeze")
    authorize(owner, plan, "plan", "head", "tree", "freeze")
    for changes in ({"owner_direct_launch": "直接启动训练"}, {"reviewed_commit": "earlier"}, {"independent_review": ""}, {"issue": 49}):
        with pytest.raises(ValueError):
            authorize(owner | changes, plan, "plan", "head", "tree", "freeze")
    direct = {k: v for k, v in owner.items() if k not in ("reviewed_commit", "independent_review")}
    direct.update(owner_direct_launch=DIRECT_INSTRUCTION, direct_launch_commit="head",
                  technical_reviewed_commit=DIRECT_TECHNICAL_HEAD, technical_review=DIRECT_TECHNICAL_REVIEW)
    authorize(direct, plan, "plan", "head", "tree", "freeze")
    for changes in ({"direct_launch_commit": "earlier"}, {"technical_reviewed_commit": "earlier"},
                    {"technical_review": "unrelated"}, {"reviewed_commit": "head"}, {"freeze_manifest_sha256": "other"}):
        with pytest.raises(ValueError):
            authorize(direct | changes, plan, "plan", "head", "tree", "freeze")
    if os.name == "nt":
        return  # The POSIX launcher is independently exercised in WSL.
    script = Path("scripts/run_lc008e.sh")
    assert b"\r" not in script.read_bytes()
    subprocess.run(["bash", "-n", str(script)], check=True)
    fixture = tmp_path / "python"
    fixture.write_text("#!/bin/sh\nexit 23\n", encoding="utf-8")
    fixture.chmod(0o700)
    auth = tmp_path / "owner.json"
    auth.write_text(json.dumps(owner), encoding="utf-8")
    output = tmp_path / "run"
    env = os.environ | {"PATH": str(tmp_path) + os.pathsep + os.environ["PATH"]}
    result = subprocess.run(["bash", str(script), str(auth), "unused", str(output)], env=env)
    assert result.returncode == 23 and (output / "exit_status.txt").read_text().strip() == "23"
    assert (output / "exit_time.txt").is_file()
