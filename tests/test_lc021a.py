import json
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn

from loopcrowd.calibration import json_digest
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, seed_all, state_sha, write_json
from loopcrowd.manifest import Record
from loopcrowd.scheduling import UpdateSchedule
from loopcrowd.training import _epoch, fit, gpu_scaler, optimizer_for, supervised_point_loss
from scripts.eval_lc021a import trained_models
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc014a import Guard
from scripts.run_lc021a import ARMS, PARAMETERS, configs, full_records
from test_lc009e import fixture


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_factorial_native_forward_objective_and_common_gradient_parity(arm, precision):
    config = configs()[arm]
    legacy = {key: v for key, v in config.items() if key != "full_shb_train_only"}
    if arm in ("B", "C", "D"):
        legacy.pop("continuous_time")
    seed_all(42)
    a = make_model(legacy, initialize=False).eval()
    seed_all(42)
    b = make_model(config, initialize=False).eval()
    common = a.state_dict()
    torch.testing.assert_close(common, {k: b.state_dict()[k] for k in common}, atol=0, rtol=0)
    shift = []
    listeners = [block.register_forward_pre_hook(lambda module, args: shift.append(args[1])) for block in b.blocks]
    x = torch.linspace(-1, 1, 3 * 64**2).reshape(1, 3, 64, 64)
    target = fixture([(6.25, 6.)], [12.], size=64, valid=(32, 32))
    for model in (a, b):
        with torch.no_grad():
            model.point_logits.weight.mul_(.01)
            model.point_logits.bias.fill_(2.)
            model.point_offsets.weight.zero_()
            model.point_offsets.bias.zero_()
    left, right = {}, {}
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        torch.testing.assert_close(a.forward_depth_stages(x, diagnostic=True),
                                   b.forward_depth_stages(x, diagnostic=True), atol=0, rtol=0)
        a_loss = supervised_point_loss(a, x, target, legacy, left)
        b_loss = supervised_point_loss(b, x, target, config, right)
    for listener in listeners:
        listener.remove()
    assert shift == ([0, 0, 0, 0] if arm in ("B", "D") else [0, 4, 0, 4]) * 2
    torch.testing.assert_close(a_loss, b_loss, atol=0, rtol=0)
    torch.testing.assert_close(left, {k: right[k] for k in left}, atol=0, rtol=0)
    a_loss.backward()
    b_loss.backward()
    observed = dict(b.named_parameters())
    for k, p in a.named_parameters():
        torch.testing.assert_close(p.grad, observed[k].grad, atol=0, rtol=0)
    assert len({p.data_ptr() for p in observed.values()}) == len(observed)
    assert sum(p.numel() for p in observed.values()) == PARAMETERS[arm]
    assert (b.coordinate_update is not None) == ("hqr_rank_loss" in right) == (arm in ("A", "B"))
    assert (right.get("qp_selected", 0) > 0) == (arm != "U")
    if arm != "U":
        assert b.time_gates.mlp[-1].weight.grad.abs().sum() > 0
        assert all(norm.weight.grad is not None and norm.bias.grad is not None for pair in b.loop_norm_layers() for norm in pair)


def test_timed_hqr_off_update_and_nonfinite_guard():
    config = configs()["C"] | {"precision": "fp32"}
    model = make_model(config, initialize=False)
    optimizer = optimizer_for(model, config)
    device = torch.device("cpu")
    scaler = gpu_scaler(device, "fp32")
    schedule = UpdateSchedule(optimizer, config, 8000)
    ema = ParameterEMA(model, .99)
    guard = Guard(8000)
    x = torch.zeros(1, 3, 64, 64)

    def batch():
        return fixture([(6.25, 6.)], [12.], size=64, valid=(32, 32)) | {
            "crop_identity": torch.tensor([[0, 0, 0, 64]]), "valid_pixels": torch.tensor([1024])}

    record = _epoch(model, optimizer, scaler, [(x, batch())], config, device, schedule, ema=ema, guard=guard, loop_counts=[4])
    assert ema.step == schedule.global_step == guard.updates == 1
    depth = record["continuous_time"]["per_depth"][4]
    assert "hqr_rank_loss" not in depth and "qp_selected" in depth and np.isfinite(record["full_shb_updates"]).all()
    with pytest.raises(ValueError, match="nonfinite"):
        _epoch(model, optimizer, scaler, [(x.fill_(float("nan")), batch())], config, device, schedule,
               ema=ema, guard=guard, loop_counts=[4])
    assert ema.step == schedule.global_step == guard.updates == 1

    class Skipped:
        value = 1.

        def get_scale(self):
            return self.value

        @staticmethod
        def scale(loss):
            return loss

        def unscale_(self, optimizer):
            pass

        def step(self, optimizer):
            pass

        def update(self):
            self.value = .5

    with pytest.raises(ValueError, match="requires every optimizer update"):
        _epoch(model, optimizer, Skipped(), [(x.zero_(), batch())], config, device, schedule, ema=ema,
               guard=guard, loop_counts=[4])
    assert ema.step == schedule.global_step == guard.updates == 1


@pytest.mark.parametrize("dataset,images,batch_size,epochs,last_size", [
    ("shanghaitech_b", 400, 2, 40, 2), ("shanghaitech_a", 299, 2, 40, 1), ("shanghaitech_a", 299, 8, 80, 3),
])
def test_train_only_path_never_evaluates_or_selects_best(tmp_path, monkeypatch, dataset, images, batch_size, epochs, last_size):
    import loopcrowd.training as trainer
    config = configs()["U"] | {"pretrained": False, "batch_size": batch_size, "epochs": epochs}
    dummy = tmp_path / "manifest.jsonl"
    dummy.write_text("test fixture", encoding="utf-8")
    rows = [Record(f"train/{i}", dataset, "train", f"unused{i}", 8, 8, []) for i in range(images)]
    monkeypatch.setattr(trainer, "read_manifest", lambda *args, **kwargs: rows)
    monkeypatch.setattr(trainer, "make_model", lambda *args, **kwargs: nn.Linear(1, 1))
    for method in ("grouped_validation", "evaluate", "evaluate_outputs"):
        monkeypatch.setattr(trainer, method, lambda *args, **kwargs: pytest.fail("accuracy evaluation called"))
    batches = list(torch.utils.data.DataLoader(range(images), batch_size=batch_size))
    assert len(batches[-1]) == last_size and sum(map(len, batches)) == images
    steps = len(batches)
    updates = epochs * steps
    sample = (.0002,) * steps

    def epoch(*args, ema, guard, loop_counts, **kwargs):
        schedule = args[-1]
        schedule.global_step += steps
        ema.step += steps
        return {"optimizer_updates": steps, "global_step": schedule.global_step, "crop_order_sha256": "crop",
                "learning_rates": list(sample), "amp_skipped_updates": 0}

    monkeypatch.setattr(trainer, "_epoch", epoch)
    expected = {"manifest_sha256": file_sha(dummy), "trajectory": [("crop", json_digest(list(sample)))] * epochs,
                "density_tertiles": [84., 181.]}
    output = tmp_path / "out"
    options = {"guard": Guard(updates), "expected": expected, "train_only": True, "train_only_dataset": dataset}
    info = fit(config, dummy, output, torch.device("cpu"), **options)
    assert info["global_step"] == updates and info["validation_sweeps"] == 0 and info["best_epoch"] == 0
    assert info["data"]["validation_images"] == 0 and info["data"]["training_images"] == images
    assert not (output / "images").exists() and not (output / "best.pt").exists()
    assert all(row["ema_step"] == i * steps and "validation" not in row
               for i, row in enumerate(json.loads((output / "history.json").read_text()), 1))
    with pytest.raises(ValueError, match="frozen fresh train-only"):
        fit(config, dummy, output, torch.device("cpu"), resume=True, **options)
    rows.append(Record("val/leak", dataset, "val", "unused-extra", 8, 8, []))
    with pytest.raises(ValueError, match="no validation"):
        fit(config, dummy, tmp_path / "leak", torch.device("cpu"), **options)


def test_full_manifest_split_conversion_and_path_leakage():
    train = Record("train/z", "shanghaitech_b", "train", "img-z", 12, 12, [])
    val = Record("train/a", "shanghaitech_b", "val", "img-a", 12, 12, [])
    test = Record("test/t", "shanghaitech_b", "test", "img-t", 12, 12, [])
    converted = full_records([train, val, test])
    assert converted[0] == test and [r.split for r in converted] == ["test", "train", "train"]
    assert [r.image_id for r in converted] == ["test/t", "train/a", "train/z"]
    repeated = Record("test/copy", "shanghaitech_b", "test", "img-z", 12, 12, [])
    with pytest.raises(ValueError, match="overlapping"):
        full_records([train, val, repeated])
    with pytest.raises(ValueError, match="duplicate"):
        full_records([train, train, test])


def test_train_only_checkpoint_strict_ema_and_live_bn(tmp_path):
    config = configs()["C"]
    model = make_model(config, initialize=False)
    ema = ParameterEMA(model, .99)
    model.p2[1].running_mean.fill_(.25)
    ema.shadow["time_gates.mlp.2.bias"].fill_(.125)
    ema.step = 8000
    endpoint = {"epoch": 40, "ema_step": 8000}
    path = tmp_path / "last.pt"
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "global_step": 8000, "data_sha256": "fixture",
                "git_commit": "fixture", "config": config,
                "history": [{"epoch": i, "ema_step": i*200} for i in range(1, 41)]}, path)
    meta = {"path": str(path), "sha256": file_sha(path), "bytes": path.stat().st_size,
            "config_sha256": json_digest(config), **endpoint}
    reloaded, validation = reconstruct(meta, config, "fixture", "fixture", endpoint, require_validation=False)
    assert validation is None and torch.all(reloaded.p2[1].running_mean == .25)
    assert torch.all(reloaded.time_gates.mlp[-1].bias == .125)
    assert state_sha(reloaded) != state_sha(model)
    with pytest.raises(ValueError, match="provenance"):
        reconstruct(meta, config, "other-manifest", "fixture", endpoint, require_validation=False)


def test_old_guard_and_partial_official_refusal(tmp_path, monkeypatch):
    import scripts.eval_lc021a as evaluation
    config = {k: v for k, v in configs()["C"].items() if k != "full_shb_train_only"}
    with pytest.raises(ValueError, match="original shifted HQR"):
        make_model(config, initialize=False)
    with pytest.raises(ValueError, match="registered"):
        make_model(configs()["A"] | {"independent_final_block": True}, initialize=False)
    (tmp_path / "train.exit").write_text("1")
    destination = tmp_path / "review"
    (tmp_path / "training").mkdir()
    (destination / "training").mkdir(parents=True)
    write_json(destination / "training/evidence.json", {"status": "PARTIAL / STOP"})
    for name in ("binding.json", "sealed.json", "progress.json"):
        write_json(tmp_path / "training" / name, {})
    monkeypatch.setattr(evaluation, "DEST", destination)
    with pytest.raises(ValueError, match="published endpoint"):
        next(trained_models(tmp_path, {}))
    with pytest.raises(ValueError, match="published endpoint"):
        next(trained_models(tmp_path, {}, destination=destination, arms=("B", "U"), train_images=299))
