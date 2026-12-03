import json
from pathlib import Path

from PIL import Image
import pytest
import torch

from loopcrowd.data import TrainingCrops
from loopcrowd.experiment import make_model, read_config, state_sha
from loopcrowd.grouped_validation import grouped_validation
from loopcrowd.lcsr_diagnostic import SHBFactorialLedger
from loopcrowd.manifest import Record
from loopcrowd.qp_lcu import QP_FIELDS, qp_loss, selection
from loopcrowd.training import fit, supervised_point_loss
from test_lc009e import single


def recipe(arm):
    return read_config(Path("configs/lc009e_qp_lcu.json") if arm == "A" else Path(f"configs/lc016a_{arm.lower()}.json"))


def test_factorial_only_changes_two_intended_fields_and_rng():
    a = recipe("A")
    without_hqr = {key: value for key, value in a.items() if key != "hqr"}
    assert recipe("B") == a | {"variant": "shared_4"}
    assert recipe("C") == without_hqr
    assert recipe("D") == without_hqr | {"variant": "shared_4"}
    models, rng = {}, []
    for arm in "ABCD":
        torch.manual_seed(42)
        models[arm] = make_model(recipe(arm), initialize=False)
        rng.append(torch.get_rng_state())
    assert all(torch.equal(rng[0], state) for state in rng[1:])
    for x, y in (("A", "B"), ("C", "D")):
        assert state_sha(models[x]) == state_sha(models[y])
    a, d = (models[arm].state_dict() for arm in "AD")
    assert a.keys() - d.keys() == {"coordinate_update.weight", "coordinate_update.bias"}
    torch.testing.assert_close({key: a[key] for key in d}, d, atol=0, rtol=0)


@pytest.mark.parametrize("arm", list("ABCD"))
def test_actual_shift_norms_head_and_loss_gradients(arm):
    config = recipe(arm)
    model = make_model(config, initialize=False)
    x = torch.randn(2, 3, 64, 64)
    shifts = []
    hook = model.blocks[0].register_forward_pre_hook(lambda module, args, kwargs: shifts.append(
        kwargs.get("shift", args[1] if len(args) > 1 else 0)), with_kwargs=True)
    model.eval()
    with torch.inference_mode():
        torch.testing.assert_close(model(x), model.forward_depth_stages(x, diagnostic=True)["final"], atol=0, rtol=0)
    hook.remove()
    assert shifts[:4] == ([0, 4, 0, 4] if arm in "AC" else [0, 0, 0, 0])
    assert (model.coordinate_update is not None, model.hqr) == (arm in "AB", arm in "AB")
    states = model.train().forward_depth_stages(x)
    objective = sum(value.square().mean() for stage in states.values() for value in stage.values())
    objective.backward()
    norms = model.loop_norm_layers()
    assert len({pair[0].weight.data_ptr() for pair in norms}) == 4
    for pair in norms:
        for norm in pair:
            assert all(p.grad is not None and torch.isfinite(p.grad).all() and torch.count_nonzero(p.grad)
                       for p in norm.parameters())


@pytest.mark.parametrize("arm", list("ABCD"))
def test_nonzero_qp_active_without_hqr_and_detaches_positive_and_offsets(arm):
    config = recipe(arm)
    target, final = single()
    only = qp_loss(final, target)
    grad, offset = torch.autograd.grad(only, tuple(final.values()), allow_unused=True)
    assert only.item() > 0 and offset is None
    assert grad.nonzero().tolist() == [[0, 0, 1, 1]]
    inputs = final | ({"hqr_residual": torch.zeros(1)} if arm in "AB" else {})

    class SameForward:
        def forward_depth_stages(self, images, **flags):
            assert bool(flags.get("hqr_stats")) == (arm in "AB")
            return {"early": final, "final": inputs}

    diagnostics = {}
    total = supervised_point_loss(SameForward(), None, target, config, diagnostics)
    control = supervised_point_loss(SameForward(), None, target, config | {"qp_lcu": False}, {})
    assert torch.isfinite(total) and diagnostics["qp_selected"] == 1
    assert set(QP_FIELDS) <= diagnostics.keys()
    assert ("hqr_total_final_loss" in diagnostics) == (arm in "AB")
    torch.testing.assert_close(total, control + .02 * only)
    assert selection(final, target)[3].sum() == 1


def test_hqr_off_keeps_target_and_sample_geometry(tmp_path):
    source = tmp_path / "img.png"
    Image.new("RGB", (43, 41), (32, 123, 80)).save(source)
    record = Record("train/1", "shanghaitech_b", "train", str(source), 43, 41, [[1.1, 2.2], [4, 5], [12, 14]])
    samples = [TrainingCrops([record], tmp_path, recipe(arm) | {"train_crop_size": 32}, 5)[0] for arm in "ABCD"]
    for sample in samples[1:]:
        torch.testing.assert_close(samples[0], sample, atol=0, rtol=0)
    assert int(samples[-1][1]["qp_anchor_ids"].ge(0).sum()) > 0


def test_qpr_legacy_and_capture_guards(tmp_path):
    path = tmp_path / "test.json"
    for recipe_ in (recipe("C") | {"qpr": True}, recipe("B") | {"qpr": True}):
        path.write_text(json.dumps(recipe_))
        with pytest.raises(ValueError, match="QPR requires"):
            read_config(path)
    with pytest.raises(ValueError, match="fresh B, C or D"):
        fit(recipe("A"), tmp_path / "manifest", tmp_path / "output", torch.device("cpu"),
            capture_shb_factorial=True)


@pytest.mark.parametrize("arm", ["B", "D"])
def test_synthetic_native_capture_seals_against_reloaded_state(tmp_path, arm):
    source = tmp_path / "img.png"
    Image.new("RGB", (43, 41), (32, 123, 80)).save(source)
    record = Record("train/1", "shanghaitech_b", "val", str(source), 43, 41, [[11., 13.]])
    config = recipe(arm) | {"tile_size": 64, "tile_overlap": 16, "precision": "fp32"}
    model = make_model(config, initialize=False).eval()
    checkpoint = tmp_path / "last.pt"
    torch.save(model.state_dict(), checkpoint)
    restored = make_model(config, initialize=False).eval()
    restored.load_state_dict(torch.load(checkpoint, weights_only=True, map_location="cpu"), strict=True)
    assert state_sha(restored) == state_sha(model)
    ledger = SHBFactorialLedger(tmp_path / "ledger", [record],
                                {"git_commit": "fixture", "config_sha256": "fixture", "data": {"sha256": "fixture"}}, 7200)
    metrics, _ = grouped_validation(restored, [record], tmp_path, config, torch.device("cpu"),
                                    staged=True, boundaries=(100., 1000.), check=lambda: None,
                                    shb_factorial_ledger=ledger)
    ledger.seal(checkpoint, 40, 7200, ledger.validate())
    seal = json.loads((ledger.directory / "progress.json").read_text())
    assert seal["status"] == "complete" and seal["ordered_image_ids"] == [record.image_id]
    assert metrics["final"]["expected_heads"] == 1
