import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, provenance, read_config
from loopcrowd.grouped_validation import grouped_validation
from loopcrowd.lcsr_diagnostic import QACSLedger
from loopcrowd.manifest import Record, write_manifest
from loopcrowd.targets import point_loss, point_quality, point_targets
from loopcrowd.training import fit, optimizer_for, supervised_point_loss
from scripts.archive_lc008c import paired_effects, per_image
from scripts.run_lc007d import read_json
from scripts.run_lc008c import CONFIG, DIRECT_INSTRUCTION, SCREEN, authorize

CPU = torch.device("cpu")


def test_quality_geometry_continuity_monotonicity_and_detach():
    offsets = torch.tensor([[[[[0.0, .5, .5, .75, 1.]], [[0.0, 0., .5, .75, 1.]]]]], requires_grad=True)
    target = torch.zeros_like(offsets, requires_grad=True)
    positive = torch.tensor([[[[True, True, True, True, False]]]])
    result = point_quality(offsets, target, positive)
    expected = torch.tensor([1.0, .5 + .5 * math.exp(-.5), .5 + .5 * math.exp(-1),
                             .5 + .5 * math.exp(-2.25), 0.0])
    torch.testing.assert_close(result.flatten(), expected, atol=1e-7, rtol=0)
    assert not result.requires_grad and torch.isfinite(result).all()


def synthetic_target(points=((1., 1.), (2., 1.), (3., 1.))):
    target = point_targets(points, 8, 8, valid_width=4)
    return {name: tensor.unsqueeze(0) for name, tensor in target.items()}


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_perfect_quality_full_loss_and_gradient_are_original(dtype):
    target = synthetic_target()
    assert target["overflow"].item() == 1 and target["labels"].sum().item() == 2
    z = torch.tensor([-80., 80., -5., -2., 0., 2., 5., 7.]).reshape(1, 2, 2, 2).to(dtype)
    predictions = [dict(logits=z.clone().requires_grad_(),
                        offsets=target["offsets"].to(dtype).clone().requires_grad_()) for _ in range(2)]
    outputs = []
    for enabled, prediction in zip((False, True), predictions, strict=True):
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
            loss = point_loss(prediction, target, quality_aware=enabled)
        outputs.append((loss, torch.autograd.grad(loss, tuple(prediction.values()))))
    torch.testing.assert_close(outputs[0], outputs[1], atol=0, rtol=0)
    assert torch.isfinite(outputs[1][0])


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_empty_positive_negatives_and_padding_match_binary(dtype):
    target = synthetic_target(())
    x = torch.tensor([80., 80., -80., -80., 0., 80., -8., -80.]).reshape(1, 2, 2, 2).to(dtype)
    logits = [x.clone().requires_grad_() for _ in range(2)]
    scores = []
    for enabled, z in zip((False, True), logits, strict=True):
        prediction = dict(logits=z, offsets=torch.zeros_like(target["offsets"]))
        loss = point_loss(prediction, target, quality_aware=enabled)
        score_grad, = torch.autograd.grad(loss, z)
        assert torch.isfinite(score_grad).all() and not score_grad[..., 1].any()
        scores.append((loss, score_grad))
    torch.testing.assert_close(scores[0], scores[1], atol=0, rtol=0)


def test_quality_classification_does_not_leak_to_offsets_and_gradient_signs():
    target = synthetic_target()
    logits = torch.zeros_like(target["labels"])
    logits[0, 1, 0, 0] = 3.0
    z = logits.requires_grad_()
    xy = (target["offsets"] + .5).clamp(0, 1).requires_grad_()
    pred = {"logits": z, "offsets": xy}
    before, = torch.autograd.grad(point_loss(pred, target), xy)
    score, after = torch.autograd.grad(point_loss(pred, target, quality_aware=True), (z, xy))
    torch.testing.assert_close(before, after, atol=0, rtol=0)
    assert score[0, 0, 0, 0] < 0 < score[0, 1, 0, 0]
    assert not score[..., 1].any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_soft_quality_is_finite_on_extreme_logits(dtype):
    target = synthetic_target()
    z = torch.full_like(target["labels"], -10000, dtype=dtype)
    z[0, 1, 0, 0] = 10000
    z.requires_grad_()
    xy = torch.zeros_like(target["offsets"], dtype=dtype).requires_grad_()
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        loss = point_loss({"logits": z, "offsets": xy}, target, quality_aware=True)
    score, regression = torch.autograd.grad(loss, (z, xy))
    assert loss.dtype == torch.float32
    assert torch.isfinite(loss) and torch.isfinite(score).all() and torch.isfinite(regression).all()
    assert score[0, 0, 0, 0] < 0 < score[0, 1, 0, 0]


def test_only_final_classification_is_routed_to_quality():
    config = read_config(CONFIG)
    target = synthetic_target()
    early = dict(logits=torch.zeros_like(target["labels"]), offsets=target["offsets"])
    final = dict(logits=torch.zeros_like(target["labels"]), offsets=(target["offsets"] + .4).clamp(0, 1))

    class Model:
        def forward_depth_stages(self, _):
            return dict(early=early, final=final)

    old, new = {}, {}
    supervised_point_loss(Model(), None, target, config | {"qacs": False}, old)
    result = supervised_point_loss(Model(), None, target, config, new)
    torch.testing.assert_close(new["early_loss"], point_loss(early, target), atol=0, rtol=0)
    assert all(value == old[key] for key, value in new.items() if key.startswith("early") or key == "offset_loss")
    assert old["classification_loss"] != new["classification_loss"]
    torch.testing.assert_close(result, point_loss(final, target, quality_aware=True) + .25 * point_loss(early, target))


def test_opt_in_preserves_forward_parameters_state_and_rng(tmp_path):
    torch.set_num_threads(2)
    config = read_config(CONFIG)
    legacy = {key: val for key, val in config.items() if key != "qacs"}
    torch.manual_seed(42)
    old = make_model(legacy, initialize=False).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    model = make_model(config, initialize=False).eval()
    assert torch.equal(rng, torch.get_rng_state())
    model.load_state_dict(old.state_dict(), strict=True)
    torch.testing.assert_close(model.state_dict(), old.state_dict(), atol=0, rtol=0)
    assert model.score_refiner is None and sum(p.numel() for p in model.parameters()) == 1598918
    frames = torch.zeros(1, 3, 21, 39)
    hits = []
    monitor = model.fuse.register_forward_hook(lambda module, args, result: hits.append(module))
    with torch.no_grad():
        for mode, expect in ((None, 1), (False, 2), (True, 4)):
            hits.clear()
            got = model(frames) if mode is None else model.forward_depth_stages(frames, diagnostic=mode)
            previous = old(frames) if mode is None else old.forward_depth_stages(frames, diagnostic=mode)
            assert len(hits) == expect
            torch.testing.assert_close(got, previous, atol=0, rtol=0)
    monitor.remove()
    named = dict(model.named_parameters())
    ema = ParameterEMA(model, config["ema_decay"])
    optim = optimizer_for(model, config)
    assert not optim.state and not ema.step
    assert ema.shadow.keys() == named.keys() and all(p.dtype == torch.float32 for p in ema.shadow.values())
    assert {id(p) for group in optim.param_groups for p in group["params"]} == {id(p) for p in named.values()}
    candidate = tmp_path / "off.json"
    candidate.write_text(json.dumps(legacy | {"qacs": False}), encoding="utf-8")
    assert read_config(candidate) == legacy
    candidate.write_text(json.dumps(config | {"lcsr": True}), encoding="utf-8")
    with pytest.raises(ValueError, match="without LCSR"):
        read_config(candidate)


@pytest.mark.parametrize("enabled", [False, True])
def test_resume_refuses_loss_change_even_with_matching_tensors(tmp_path, monkeypatch, enabled):
    config = read_config(CONFIG) | {"pretrained": False}
    old = {k: v for k, v in config.items() if k != "qacs"}
    current, saved = (config, old) if enabled else (old, config)
    Image.new("RGB", (32, 32)).save(tmp_path / "fixture.png")
    records = [Record(split, "fixture", split, "fixture.png", 32, 32, [[4., 4.]]) for split in ("train", "val")]
    manifest = tmp_path / "synthetic.jsonl"
    write_manifest(manifest, records)
    torch.save({"config": saved, "data_sha256": file_sha(manifest),
                "git_commit": provenance(current, CPU, manifest)["git_commit"]}, tmp_path / "last.pt")
    monkeypatch.setattr(torch.optim.AdamW, "step", lambda *args, **kwargs: pytest.fail("unexpected optimizer step"))
    with pytest.raises(ValueError, match="resume requires matching"):
        fit(current, manifest, tmp_path, CPU, resume=True)


def test_same_forward_four_readouts_and_offline_synthetic_attribution(tmp_path):
    torch.set_num_threads(2)
    config = read_config(CONFIG) | {"pretrained": False, "tile_size": 32, "tile_overlap": 8, "precision": "fp32"}
    model = make_model(config, initialize=False).eval()
    with torch.no_grad():
        model.point_logits.bias.fill_(.5)
    tile = Image.new("RGB", (58, 21))
    tile.save(tmp_path / "tile.png")
    record = Record("val0", "fixture", "val", "tile.png", 58, 21, [[2., 2.], [10., 3.]])
    run = dict(git_commit="fixture", config_sha256="hash", data={"sha256": "manifest"})
    ledger = QACSLedger(tmp_path / "ledger", [record], run, 7200)
    check = dict(staged=True, boundaries=(2., 100.), check=lambda: None)
    hits = []
    hook = model.blocks[0].register_forward_hook(lambda mod, args, result: hits.append(mod))
    before = grouped_validation(model, [record], tmp_path, config, CPU, **check)
    n = len(hits)
    hits.clear()
    result = grouped_validation(model, [record], tmp_path, config, CPU, **check, qacs_ledger=ledger)
    hook.remove()
    assert before == result and len(hits) == n == ledger.items[0]["tiles"] * 4
    checked = ledger.validate()
    checkpoint = tmp_path / "dummy.pt"
    checkpoint.write_bytes(b"fixture")
    ledger.seal(checkpoint, 40, 7200, checked)
    with np.load(ledger.directory / "00.npz", allow_pickle=False) as data:
        assert not any(k.startswith(("pair_", "native_final")) for k in data.files)
        reductions, _, _, matched = per_image(data)
        assert reductions["final", "raw"].ranked.gt == 2
        observations = paired_effects({"QACS": [matched, matched], "fixture": [matched, matched]}, draws=8)
        diff = observations["comparison"]["raw"]["QACS minus fixture"]["score"]["nAP"]
        assert all(value == 0 for value in diff.values())


def test_qacs_rejects_prior_direct_launch_authorization():
    plan = read_json(SCREEN)
    fields = ("recipe_file_sha256", "recipe_sha256", "manifest_sha256", "weight_sha256", "initial_sha256")
    owner = {key: plan[key] for key in fields} | dict(
        code_commit="head", source_tree="tree", reviewed_commit="head", independent_review="synthetic review",
        issue=49, owner_message_ref="test only", approved_at="test only", approval_scope=plan["scope"],
        limits=plan["limits_if_approved"], config_sha256="plan", freeze_manifest_sha256="freeze")
    authorize(owner, plan, "plan", "head", "tree", "freeze")
    with pytest.raises(ValueError, match="own scoped review"):
        authorize(owner | {"owner_direct_launch": "直接启动训练"}, plan, "plan", "head", "tree", "freeze")
    direct = {key: value for key, value in owner.items() if key not in ("reviewed_commit", "independent_review")}
    direct.update(owner_direct_launch=DIRECT_INSTRUCTION, direct_launch_commit="head")
    authorize(direct, plan, "plan", "head", "tree", "freeze")
    with pytest.raises(ValueError, match="exact recipe"):
        authorize(direct | {"direct_launch_commit": "older"}, plan, "plan", "head", "tree", "freeze")
