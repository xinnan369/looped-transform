import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.density_regression import density_loss, gaussian_target, integrate_tiles
from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.inference import predict_image, tile_axis
from loopcrowd.training import gpu_scaler, optimizer_for, supervised_point_loss, train_step
from scripts.run_lc021a import configs
from scripts.run_lc026a import TRUNK, recipe
from test_lc009e import fixture


def b_config():
    return configs()["B"] | {"qpc": True, "epochs": 80, "batch_size": 8}


def test_gaussian_all_labels_including_slot_overflow_and_boundary():
    labels = [[0., 0.], [.1, .2], [.1, .2], [4.999, 8.999]]
    target = gaussian_target(labels, 16, 5, 9)
    assert target.shape == (1, 4, 4) and target.dtype == np.float32
    assert target.sum(dtype=np.float64) == pytest.approx(4.)
    np.testing.assert_array_equal(target, gaussian_target(labels, 16, 5, 9))
    assert not target[:, :, 2:].any() and not target[:, 3, :].any()
    assert not gaussian_target([], 16, 1, 1).any()
    assert gaussian_target([[.9, .9]], 16, 1, 1)[0, 0, 0] == 1.
    with pytest.raises(ValueError, match="real crop"):
        gaussian_target([[5., 1.]], 16, 5, 9)


def test_loss_and_gradients_with_padding_and_empty_batch_members():
    density = torch.tensor([[[[3., 9.]]], [[[.5, 9.]]], [[[2., 9.]]]], requires_grad=True)
    target = {"gaussian_density": torch.tensor([[[[1., 0.]]], [[[0., 0.]]], [[[2., 0.]]]]),
              "heads": torch.tensor([1, 0, 2]), "valid": torch.tensor([[[[True, False]]]]).expand(3, -1, -1, -1)}
    diagnostics = {}
    loss = density_loss(density, target, "final", diagnostics)
    assert loss.item() == pytest.approx((4. + .15 + .25 + .0125) / 3)
    loss.backward()
    torch.testing.assert_close(density.grad[:, 0, 0, 0], torch.tensor([4.1, 1.05, 0.]) / 3)
    assert density.grad[:, 0, 0, 1].count_nonzero() == 0
    assert diagnostics["density_final_target_mass_error"] == 0


@pytest.mark.parametrize("w,h", [(1, 3), (27, 13), (1001, 517)])
def test_fractional_overlap_and_game_conserve_native_area(w, h):
    boxes, windows, maps = [], [], []
    for y, y0, y1 in tile_axis(h, 512, 128):
        for x, x0, x1 in tile_axis(w, 512, 128):
            tw, th = min(512, w-x), min(512, h-y)
            boxes.append([x, y, x+tw, y+th])
            windows.append([x0, y0, x1, y1])
            ax = np.arange(0, tw, 4)
            ay = np.arange(0, th, 4)
            m = np.full((128, 128), 1000.)
            m[:len(ay), :len(ax)] = np.minimum(4, th-ay)[:, None] * np.minimum(4, tw-ax)
            maps.append(m)
    for side in (1, 2, 4, 8):
        np.testing.assert_allclose(integrate_tiles(maps, boxes, windows, w, h, side),
                                   np.full((side, side), w*h/side**2), atol=1e-9)


@pytest.mark.parametrize("arm", ("D", "J"))
@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_batch_three_heads_trunk_and_loss_path(arm, precision):
    baseline_config = b_config()
    config = recipe(arm, baseline_config) | {"precision": precision}
    seed_all(42)
    base = make_model(baseline_config, initialize=False).eval()
    seed_all(42)
    model = make_model(config, initialize=False).eval()
    assert state_sha(base, prefixes=TRUNK) == state_sha(model, prefixes=TRUNK)
    assert model.density.weight.count_nonzero() == 0 and sum(p.numel() for p in model.density.parameters()) == 193
    if arm == "D":
        assert not hasattr(model, "point_logits") and not hasattr(model, "point_offsets") and model.coordinate_update is None
    image = torch.zeros(3, 3, 64, 64)
    target = fixture([(4., 4.), (7., 7.)], [12., 12.], size=64, valid=(32, 32))
    target = {key: value.repeat(3, *([1] * (value.ndim - 1))) for key, value in target.items()}
    target["gaussian_density"] = torch.from_numpy(gaussian_target([[4., 4.], [7., 7.]], 64, 32, 32))[None].repeat(3,1,1,1)
    calls, heads = [], []
    hooks = [model.blocks[0].register_forward_hook(lambda *args: calls.append(1)),
             model.density.register_forward_hook(lambda *args: heads.append(1))]
    with torch.autocast("cpu", enabled=precision == "bf16", dtype=torch.bfloat16):
        output = model.forward_depth_stages(image)
        assert len(calls) == 4 and len(heads) == 2
        for h in hooks:
            h.remove()
        for key, out in output.items():
            assert out["density"].dtype == torch.float32 and (out["density"] >= 0).all()
        diagnostics = {}
        actual = supervised_point_loss(model, image, target, config, diagnostics, loop_count=4)
        if arm == "J":
            for key, baseline in base.forward_depth_stages(image).items():
                torch.testing.assert_close({k: output[key][k] for k in baseline}, baseline, atol=0, rtol=0)
            old = supervised_point_loss(base, image, target, baseline_config, loop_count=4)
            extra = density_loss(output["final"]["density"], target, "final") + .25 * density_loss(
                output["early"]["density"], target, "early")
            torch.testing.assert_close(actual, old + extra)
    device = torch.device("cpu")
    trained = train_step(model, optimizer_for(model, config), gpu_scaler(device, precision), image, target, config, device,
                         {}, require_finite=True, loop_count=4)
    assert torch.isfinite(trained) and model.density.weight.grad is not None


def test_same_traversal_preserves_native_point_arrays():
    config = b_config() | {"tile_size": 64, "tile_overlap": 16, "precision": "bf16"}
    seed_all(42)
    base = make_model(config, initialize=False).eval()
    seed_all(42)
    joint = make_model(recipe("J", config), initialize=False).eval()
    image = Image.fromarray(np.zeros((79, 103, 3), dtype=np.uint8))
    device = torch.device("cpu")
    old = predict_image(base, image, config, device, export_identity=True)
    maps, calls = [], []
    hook = joint.blocks[0].register_forward_hook(lambda *args: calls.append(1))
    new = predict_image(joint, image, recipe("J", config), device, export_identity=True,
                        density_observer=lambda tile, mass: maps.append(mass))
    hook.remove()
    assert len(maps) == len(old.tiles) and len(calls) == 4 * len(maps)
    for k in ("candidates", "owned", "candidate_ids", "tile_ids"):
        np.testing.assert_array_equal(getattr(old, k), getattr(new, k))
