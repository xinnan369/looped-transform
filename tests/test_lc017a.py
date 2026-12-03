import math
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, make_model, read_config
from loopcrowd.inference import predict_image, predict_image_depth
from loopcrowd.model.continuous_time import active_anchors, anchor_weights, interval_encoding, time_norms
from loopcrowd.qp_lcu import qp_loss
from loopcrowd.training import supervised_point_loss, train_step
from scripts.lc017a_schedule import schedules
from scripts.run_lc007h_e40 import reconstruct
from test_lc009e import fixture


BASE = Path("configs/lc009e_qp_lcu.json")


def model_pair():
    base = read_config(BASE)
    timed = base | {"continuous_time": True}
    torch.manual_seed(42)
    a = make_model(base, initialize=False)
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    b = make_model(timed, initialize=False)
    assert torch.equal(rng, torch.get_rng_state())
    torch.testing.assert_close(a.state_dict(), {k: b.state_dict()[k] for k in a.state_dict()}, atol=0, rtol=0)
    return a, b, base, timed


def test_sampler_independent_and_reproducible():
    old_np, old_torch = np.random.get_state(), torch.get_rng_state()
    results = schedules()
    assert results == schedules()
    assert results["F"] == [4] * 7200
    assert len(results["V"]) == 7200 and set(results["V"]) == {2, 3, 4}
    assert abs(sum(results["V"]) / 7200 - 3.375) < .04
    assert torch.equal(old_torch, torch.get_rng_state())
    for left, right in zip(old_np, np.random.get_state(), strict=True):
        np.testing.assert_array_equal(left, right)


def test_endpoints_branch_identity_and_affine_interpolation():
    _, model, _, _ = model_pair()
    assert interval_encoding(0, 4)[:4] == [0., 1., 1., math.cos(math.pi / 2)]
    assert interval_encoding(1, 2)[:4] == pytest.approx([0., -1., 0., 1.])
    assert [anchor_weights(i, 4)[0] for i in range(4)] == [(0,), (1,), (2,), (3,)]
    assert [active_anchors(k) for k in (2, 3, 4)] == [(1, 3), (0, 1, 2, 3), (0, 1, 2, 3)]
    assert torch.equal(model.time_gates(3), torch.ones(3, 3, 192))
    anchors = model.loop_norm_layers()
    with torch.no_grad():
        anchors[0][0].bias.fill_(0.)
        anchors[1][0].bias.fill_(3.)
    blend, _ = time_norms(anchors, 0, 3)
    torch.testing.assert_close(blend(torch.zeros(1, 192)), torch.ones(1, 192))
    assert torch.all(anchors[1][0].bias == 3)


@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_identity_k4_matches_legacy_forward_loss_and_gradients(precision):
    a, b, base, timed = model_pair()
    x = torch.linspace(-1, 1, 3 * 64**2).reshape(1, 3, 64, 64)
    target = fixture([(6., 6.)], [12.], size=64, valid=(32, 32))
    a.eval()
    b.eval()
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        torch.testing.assert_close(a.forward_depth_stages(x, diagnostic=True),
                                   b.forward_depth_stages(x, diagnostic=True, loop_count=4), atol=0, rtol=0)
        left = supervised_point_loss(a, x, target, base)
        right = supervised_point_loss(b, x, target, timed, loop_count=4)
    torch.testing.assert_close(left, right, atol=0, rtol=0)
    left.backward()
    right.backward()
    actual = dict(b.named_parameters())
    for name, p in a.named_parameters():
        torch.testing.assert_close(p.grad, actual[name].grad, atol=0, rtol=0)
    assert b.time_gates.mlp[-1].weight.grad.abs().sum() > 0


@pytest.mark.parametrize("depth", [2, 3, 4])
def test_depth_paths_preserve_native_inference_and_train_objectives(depth):
    _, model, _, config = model_pair()
    model.eval()
    x = torch.linspace(-1, 1, 3 * 64**2).reshape(1, 3, 64, 64)
    target = fixture([(6.25, 6.)], [12.], size=64, valid=(32, 32))
    with torch.no_grad():
        model.point_logits.weight.mul_(.01)
        model.point_logits.bias.fill_(2.)
        model.point_offsets.weight.zero_()
        model.point_offsets.bias.zero_()
    stages = model.forward_depth_stages(x, diagnostic=True, loop_count=depth)
    assert len(stages) == depth
    assert list(stages)[depth // 2 - 1] == "early" and list(stages)[-1] == "final"
    torch.testing.assert_close(stages["final"], model(x, loop_count=depth), atol=0, rtol=0)
    dz, do = torch.autograd.grad(qp_loss(stages["final"], target),
        list(stages["final"].values()), allow_unused=True)
    assert do is None and dz.count_nonzero() == 1 and not dz[target["labels"].bool()].any()
    diagnostics = {}
    loss = supervised_point_loss(model, x, target, config, diagnostics, loop_count=depth)
    assert (diagnostics["qp_selected"].item(), diagnostics["qp_unique_gt"].item()) == (1, 1)
    assert diagnostics["hqr_rank_loss"] > 0 and diagnostics["hqr_selected_background"] == 1
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    for i, pair in enumerate(model.loop_norm_layers()):
        for norm in pair:
            assert (norm.weight.grad is not None) == (i in active_anchors(depth))
            assert (norm.bias.grad is not None) == (i in active_anchors(depth))
    assert model.coordinate_update.weight.grad.abs().sum() > 0
    image = Image.new("RGB", (64, 64), (25, 65, 105))
    cfg = config | {"tile_size": 64, "tile_overlap": 16, "precision": "fp32"}
    args = (model, image, cfg, torch.device("cpu"))
    final = predict_image(*args, loop_count=depth, export_identity=True)
    all_stages, _ = predict_image_depth(*args, loop_count=depth, export_identity=True)
    np.testing.assert_array_equal(final.candidates, all_stages["final"].candidates)
    np.testing.assert_array_equal(final.candidate_ids, all_stages["final"].candidate_ids)
    np.testing.assert_array_equal(final.owned, all_stages["final"].owned)


def test_rejects_unbound_modes_and_nonfinite_optimizer_step():
    a, b, base, config = model_pair()
    x = torch.zeros((1, 3, 64, 64))
    for depth in (0, 1, 5, 2., True):
        with pytest.raises(ValueError):
            b(x, loop_count=depth)
    with pytest.raises(ValueError, match="continuous time"):
        make_model(config | {"qpr": True}, initialize=False)
    with pytest.raises(ValueError, match="loop_norm"):
        a(x, loop_count=3)
    target = fixture([(6., 6.)], [12.], size=64, valid=(32, 32))
    optimizer = torch.optim.AdamW(b.parameters())
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    with pytest.raises(ValueError, match="nonfinite"):
        train_step(b, optimizer, scaler, x.fill_(float("nan")), target, config | {"precision": "fp32"},
                   torch.device("cpu"), {}, require_finite=True, loop_count=2)
    assert not optimizer.state


def test_checkpoint_reconstruction_retains_ema_parameters_and_live_buffers(tmp_path):
    _, model, _, config = model_pair()
    checkpoint = tmp_path / "last.pt"
    shadow = {k: v.detach().clone() for k, v in model.named_parameters()}
    shadow["time_gates.mlp.2.bias"].fill_(.125)
    model.p2[1].running_mean.fill_(.25)
    history = [{"epoch": i, "ema_step": i * 180, "ema_validation": {"epoch": i}} for i in range(1, 41)]
    torch.save({"ema": {"step": 7200, "decay": .99, "shadow": shadow}, "global_step": 7200, "history": history,
                "data_sha256": "manifest", "git_commit": "execution", "config": config,
                "model": model.state_dict()}, checkpoint)
    endpoint = {"epoch": 40, "ema_step": 7200}
    saved, metrics = reconstruct({"path": str(checkpoint), "sha256": file_sha(checkpoint),
        "bytes": checkpoint.stat().st_size, "config_sha256": json_digest(config), **endpoint},
        config, "manifest", "execution", endpoint)
    assert metrics == {"epoch": 40} and not saved.training
    assert torch.all(saved.p2[1].running_mean == .25)
    assert torch.all(saved.time_gates(3) == 1.125)
