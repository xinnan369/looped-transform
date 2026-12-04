import math

import pytest
import torch

from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.qpc import WEIGHT, qpc_loss
from loopcrowd.training import supervised_point_loss
from scripts.run_lc021a import configs
from test_lc009e import fixture


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_qpc_batch_three_exact_strict_tiers_and_final_gradients(dtype):
    labels = torch.zeros(3, 2, 1, 2)
    labels[0, :, 0, 0] = 1  # Two assigned slots in the same cell.
    labels[0, 0, 0, 1] = 1  # Padding is excluded even with a synthetic label.
    labels[2, 0, 0, 0] = 1  # This valid positive has zero quality.
    valid = torch.tensor([[[[True, False]]], [[[True, False]]], [[[True, False]]]])
    spacing = torch.full_like(labels, 4., dtype=torch.float64)
    gt = torch.zeros(3, 2, 2, 1, 2, dtype=torch.float64)
    offsets = torch.zeros_like(gt, dtype=dtype)
    offsets[0, 1, 0, 0, 0] = .25  # Exactly δ=.25 gets zero credit at that tier.
    offsets[2, 0, 0, 0, 0] = .50  # Exactly δ=.50 misses all tiers.
    offsets.requires_grad_()
    logits = torch.zeros_like(labels, dtype=dtype, requires_grad=True)
    early = logits.detach().clone().requires_grad_()
    diagnostics = {}
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        loss = qpc_loss({"logits": logits, "offsets": offsets},
                        {"labels": labels, "valid": valid, "dqs_spacing": spacing, "dqs_gt_xy": gt}, diagnostics)
    assert loss.dtype == torch.float32 and loss.item() == pytest.approx((1.5 * math.log(2) / 2) / 3)
    assert diagnostics["qpc_crop_denominator"].tolist() == [2., 1., 1.]
    assert diagnostics["qpc_count_q0"] == diagnostics["qpc_count_q5"] == diagnostics["qpc_count_q10"] == 1
    assert diagnostics["qpc_positive_slots"] == 3 and diagnostics["qpc_crops"] == 3
    assert diagnostics["qpc_score_sum_q5"] == .5
    grad, dx, dz = torch.autograd.grad(loss, (logits, offsets, early), allow_unused=True)
    expected = torch.zeros_like(grad)
    expected[0, :, 0, 0] = torch.tensor([-.5 / 2 / 3, -.25 / 2 / 3], dtype=dtype)
    torch.testing.assert_close(grad, expected, atol=0, rtol=0)
    assert dx is None and dz is None


def test_qpc_empty_crop_has_connected_zero_and_no_offset_path():
    logits = torch.ones(1, 2, 1, 1, requires_grad=True)
    offsets = torch.zeros(1, 2, 2, 1, 1, requires_grad=True)
    target = {"labels": torch.zeros_like(logits), "valid": torch.ones(1, 1, 1, 1, dtype=torch.bool),
              "dqs_gt_xy": torch.zeros_like(offsets, dtype=torch.float64),
              "dqs_spacing": torch.ones_like(logits, dtype=torch.float64)}
    loss = qpc_loss({"logits": logits, "offsets": offsets}, target)
    loss.backward()
    assert loss == 0 and logits.grad.count_nonzero() == 0 and offsets.grad is None


@pytest.mark.parametrize("bf16", (False, True))
def test_only_qpc_term_added_and_architecture_unchanged(bf16):
    config = configs()["B"] | {"epochs": 80, "batch_size": 8}
    seed_all(42)
    previous = make_model(config, initialize=False).eval()
    seed_all(42)
    model = make_model(config | {"qpc": True}, initialize=False).eval()
    assert state_sha(previous) == state_sha(model)
    with torch.no_grad():
        for item in (previous, model):
            item.point_logits.weight.zero_()
            item.point_logits.bias.zero_()
            item.point_offsets.weight.zero_()
            item.point_offsets.bias.fill_(0.)
    target = fixture([(4., 4.)], [12.], size=64)
    x = torch.zeros(1, 3, 64, 64)
    existing, added = {}, {}
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
        base = supervised_point_loss(previous, x, target, config, existing, loop_count=4)
        actual = supervised_point_loss(model, x, target, config | {"qpc": True}, added, loop_count=4)
    torch.testing.assert_close(existing, {k: added[k] for k in existing}, atol=0, rtol=0)
    assert added["qpc_loss"] > 0
    torch.testing.assert_close(actual, base + WEIGHT * added["qpc_loss"])
    actual.backward()
    assert torch.isfinite(actual) and all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
