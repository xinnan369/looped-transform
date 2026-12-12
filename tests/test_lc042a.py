import math

import pytest
import torch

from loopcrowd.density_regression import BACKGROUND_FIELDS, RECOVERY_FIELDS, gaussian_target
from loopcrowd.experiment import ABLATION, ablation_arm, make_model, seed_all
from loopcrowd.training import supervised_point_loss
from test_lc009e import fixture
from test_lc041a import BJ, CFG


@pytest.mark.parametrize("arm,reference", [("BJ-I", BJ), ("BJ-L", CFG)])
@pytest.mark.parametrize("bf16", [False, True])
@pytest.mark.parametrize("points", [[], [(4., 4.), (9., 9.)]])
def test_factor(arm, reference, bf16, points):
    cfg = BJ | {ABLATION: arm}
    seed_all(42)
    model = make_model(cfg, initialize=False).eval()
    x = torch.randn(1, 3, 64, 64)
    y = fixture(points, [12.]*len(points), size=64, valid=(32, 32))
    y["gaussian_density"] = torch.from_numpy(gaussian_target(points, 64, 32, 32))[None]
    with torch.no_grad():
        model.density.weight.fill_(.002)
        model.density.bias.fill_(-3.)
    def run(config):
        diag = {}
        model.zero_grad(set_to_none=True)
        with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
            loss = supervised_point_loss(model, x, y, config, diag, loop_count=4)
        loss.backward()
        return loss.detach(), [p.grad for p in model.parameters()], diag
    actual, grads, d = run(cfg)
    expected, ref, control = run(reference)
    assert torch.equal(actual, expected)
    for a, b in zip(grads, ref, strict=True):
        assert (a is None and b is None) or (torch.equal(a, b) and torch.isfinite(a).all())
    assert all(torch.isfinite(d[k]) for k in BACKGROUND_FIELDS + RECOVERY_FIELDS[2:])
    total = d["point_objective"]
    for stage, w in (("early", .25), ("final", 1.)):
        prefix = "density_" + stage + "_"
        p, t = float(d[prefix+"predicted_mass"]), float(d[prefix+"target_mass"])
        assert t == pytest.approx(len(points))
        rel, log = (p-t)/max(t, 1.), math.log1p(p)-math.log1p(t)
        assert abs(rel-log) > 1e-4
        z = abs(rel if arm == "BJ-I" else log)
        assert float(d[prefix+"count"]) == pytest.approx(.5*z*z if z < 1 else z-.5, abs=1e-6)
        total = total + w*(d[prefix+"map"] + .1*d[prefix+"count"])
    torch.testing.assert_close(total, actual)
    for key in ("hqr_rank_loss", "qp_loss", "qpc_loss", "early_loss", "final_loss"):
        assert torch.equal(d[key], control[key])


def test_scope():
    assert ablation_arm(BJ) is ablation_arm(CFG) is None
    for extra in ({ABLATION: "BJ-R"}, {"seed": 43}, CFG, {"lc040a_progressive_aux_v1": True}):
        with pytest.raises(ValueError):
            ablation_arm(BJ | {ABLATION: "BJ-I"} | extra)
