import math
import pytest
import torch

from loopcrowd.density_regression import RECOVERY, RECOVERY_FIELDS
from loopcrowd.experiment import density_regression_mode, make_model, seed_all
from loopcrowd.training import supervised_point_loss
from scripts.eval_lc028a import deploy, POINT_KEYS
from scripts.run_lc015b import read
from scripts.run_lc033a import PREV, FREEZE
from test_lc009e import fixture
from loopcrowd.density_regression import gaussian_target, density_loss

OLD = read(PREV / "freeze.json")["plans"]
BJ = OLD["BJ"]["config"]
PRIOR = read(FREEZE)["prior"]
CFG = BJ | {"density_recovery": RECOVERY, "density_initial_bias": PRIOR["initial_bias"]}


def test_prior_and_scope():
    assert math.log1p(math.exp(CFG["density_initial_bias"])) == pytest.approx(PRIOR["heads"]/PRIOR["cells"])
    for change in ({"seed": 43}, {"density_initial_bias": -6.}, {"lc040a_progressive_aux_v1": True}):
        with pytest.raises(ValueError):
            density_regression_mode(CFG | change)
    seed_all(42)
    model = make_model(CFG, initialize=False)
    seed_all(42)
    legacy = make_model(BJ, initialize=False)
    assert all(torch.equal(t, legacy.state_dict()[k]) for k, t in model.state_dict().items())
    single = deploy(model, OLD["BD"]["config"])
    assert model.state_dict().keys() - single.state_dict().keys() == POINT_KEYS
    assert sum(p.numel() for p in single.parameters()) == 1637505


@pytest.mark.parametrize("points", [[], [(5., 5.), (10., 10.)]])
def test_objective(points):
    seed_all(42)
    model = make_model(CFG, initialize=False).eval()
    with torch.no_grad():
        model.density.bias.fill_(CFG["density_initial_bias"])
    assert not model.density.weight.count_nonzero()
    x = torch.randn(1, 3, 64, 64)
    y = fixture(points, [12.] * len(points), size=64, valid=(32, 32))
    y["gaussian_density"] = torch.from_numpy(gaussian_target(points, 64, 32, 32))[None]
    diag = {}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        actual = supervised_point_loss(model, x, y, CFG, diag, loop_count=4)
        legacy = supervised_point_loss(model, x, y, BJ, {}, loop_count=4)
        pred = model.forward_depth_stages(x, loop_count=4, hqr_stats=True)
        expected = legacy
        for stage, weight in (("final", 1.), ("early", .25)):
            p = pred[stage]["density"]
            expected = expected + weight * (density_loss(p, y, stage, log_count=True) - density_loss(p, y, stage))
    torch.testing.assert_close(actual, expected)
    assert all(torch.isfinite(diag[k]).all() for k in RECOVERY_FIELDS[2:])
    actual.backward()
    assert model.density.weight.grad.norm() > 0
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
