import math

import pytest
import torch

from loopcrowd.density_regression import BACKGROUND, BACKGROUND_FIELDS, density_loss, empty_count_residual
from loopcrowd.experiment import make_model
from loopcrowd.training import supervised_point_loss
from scripts.run_lc015b import read
from scripts.run_lc034a import PREV, gradient_proof


def test_count_derivative_matches_finite_difference():
    rows = gradient_proof()
    assert rows[0]["BD-RB_autograd"] == 0.
    for row in rows[1:]:
        value = row["predicted_mass"]
        step = max(value * 1e-5, 1e-6)
        def f(p):
            r = 2 * (math.sqrt(1 + p) - 1)
            return .5 * r*r if r < 1 else r-.5
        assert (f(value+step)-f(value-step))/(2*step) == pytest.approx(row["BD-RB_autograd"], rel=4e-6)
    logit = torch.tensor(-1000., requires_grad=True)
    loss = empty_count_residual(torch.nn.functional.softplus(logit))
    assert torch.autograd.grad(loss, logit)[0] == 0.


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_mixed_crops_preserve_positive_objective_and_mask(dtype):
    truth = torch.tensor([0., 1., 58., 500., 5000.])
    values = torch.tensor([2., .32, 1., 625., 3750.], dtype=dtype)
    pred = torch.stack((values, torch.full_like(values, 7.)), dim=-1).reshape(5, 1, 1, 2).requires_grad_()
    target_mass = torch.stack((truth, torch.ones_like(truth)), dim=-1).reshape_as(pred).requires_grad_()
    valid = torch.tensor([True, False]).reshape(1, 1, 1, 2).expand_as(pred)
    target = {"valid": valid, "gaussian_density": target_mass, "heads": truth}
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        old = density_loss(pred, target, "final", log_count=True)
        new = density_loss(pred, target, "final", log_count=True, empty_sqrt=True)
    old_grad, = torch.autograd.grad(old, pred)
    new_grad, truth_grad = torch.autograd.grad(new, (pred, target_mass), allow_unused=True)
    assert torch.equal(old_grad[1:], new_grad[1:])
    assert not new_grad[~valid].any() and truth_grad is None
    assert new_grad[0, 0, 0, 0] > old_grad[0, 0, 0, 0] > 0
    empty = values[0].float()
    h = torch.nn.functional.smooth_l1_loss
    assert (new-old).item() == pytest.approx(.1 * (h(empty_count_residual(empty), torch.zeros_like(empty)) -
                                          h(torch.log1p(empty), torch.zeros_like(empty))).item()/5, abs=2e-5)
    old_positive, new_positive = [density_loss(pred[1:], {k: v[1:] for k,v in target.items()}, "final",
                                   log_count=True, empty_sqrt=use) for use in (False, True)]
    assert torch.equal(old_positive, new_positive)


def test_same_forward_separates_empty_and_positive_telemetry():
    cfg = read(PREV / "freeze.json")["plans"]["BD-R"]["config"] | {"density_background": BACKGROUND, "pretrained": False}
    model = make_model(cfg, initialize=True)
    valid = torch.ones(2, 1, 16, 16, dtype=torch.bool)
    mass = torch.zeros_like(valid, dtype=torch.float32)
    mass[1, 0, 2, 3] = 58
    diag = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = supervised_point_loss(model, torch.zeros(2, 3, 64, 64),
                                     {"valid": valid, "gaussian_density": mass, "heads": torch.tensor([0, 58])},
                                     cfg, diag, loop_count=4)
    assert torch.isfinite(loss) and all(torch.isfinite(diag[k]) for k in BACKGROUND_FIELDS)
    assert diag["early_empty_count_loss_sum"] > 0 and diag["final_1_58_count_loss_sum"] > 0
