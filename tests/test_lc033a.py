import math

import pytest
import torch

from loopcrowd.density_regression import RECOVERY, RECOVERY_FIELDS, density_loss, gaussian_target
from loopcrowd.experiment import make_model
from loopcrowd.training import supervised_point_loss
from scripts.run_lc033a import PREV
from scripts.run_lc015b import read


@pytest.mark.parametrize("n,mass", [(0, 3.), (1, 1.), (58, .32), (500, 650.), (5000, 4999.)])
def test_fp32_log_count_and_gradient_reference(n, mass):
    p = torch.tensor([[[[mass, 27.]]]], requires_grad=True)
    q = torch.tensor([[[[float(n), 99.]]]], requires_grad=True)
    target = {"valid": torch.tensor([[[[True, False]]]]), "gaussian_density": q, "heads": torch.tensor([n])}
    loss = density_loss(p, target, "final", log_count=True)
    g, label_gradient = torch.autograd.grad(loss, (p, q), allow_unused=True)
    delta = math.log1p(mass) - math.log1p(n)
    huber = .5 * delta**2 if abs(delta) < 1 else abs(delta) - .5
    gradient = 2 * (mass - n) / max(1, n) + .1 * max(-1., min(1., delta)) / (mass + 1)
    assert loss.item() == pytest.approx((mass - n)**2 / max(1, n) + .1 * huber, abs=1e-6, rel=1e-5)
    assert g[0, 0, 0, 0] == pytest.approx(gradient, abs=1e-5)
    assert g[0, 0, 0, 1] == 0 and label_gradient is None


def test_bf16_same_forward_telemetry_and_no_gradient_through_padding():
    cfg = read(PREV / "freeze.json")["plans"]["BD"]["config"]
    cfg |= {"density_recovery": RECOVERY, "density_initial_bias": -6.4, "pretrained": False}
    model = make_model(cfg, initialize=True)
    valid = torch.zeros(2, 1, 16, 16, dtype=torch.bool)
    valid[:, :, :15, :13] = True
    masses = [gaussian_target(points, 64, 52, 60) for points in ([], [(4., 7.)] * 58)]
    target = {"valid": valid, "gaussian_density": torch.tensor(masses), "heads": torch.tensor([0, 58])}
    diagnostics = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        loss = supervised_point_loss(model, torch.zeros(2, 3, 64, 64), target, cfg, diagnostics, loop_count=4)
    grads, = torch.autograd.grad(loss, (model.density.bias,))
    assert torch.isfinite(grads).all()
    assert all(torch.isfinite(diagnostics[field]).all() for field in RECOVERY_FIELDS[2:])
    assert diagnostics["final_empty_crops"] == diagnostics["early_1_58_crops"] == 1
    assert diagnostics["final_1_58_true_mass"] == pytest.approx(58.)


def test_low_mass_count_direction():
    expected = torch.tensor(58.)
    scores = []
    for use_log in (False, True):
        logit = torch.tensor(-6.684, requires_grad=True)
        mass = torch.nn.functional.softplus(logit) * 256
        delta = torch.log1p(mass) - torch.log1p(expected) if use_log else (mass - expected) / expected
        count = torch.nn.functional.smooth_l1_loss(delta, torch.zeros_like(delta))
        grad, = torch.autograd.grad(count, logit)
        scores.append(grad.item())
    assert scores[1] < scores[0] < 0
