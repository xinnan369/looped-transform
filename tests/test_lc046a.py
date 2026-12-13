import json
import math
from pathlib import Path

import pytest
import torch

from loopcrowd.density_regression import density_loss, gaussian_target
from loopcrowd.experiment import UJ_PROGRESSIVE, make_model, read_config, seed_all, state_sha
from loopcrowd.hqr import rank_loss
from loopcrowd.qp_lcu import qp_loss
from loopcrowd.qpc import qpc_loss
from loopcrowd.targets import point_loss
from loopcrowd.training import auxiliary_weight, supervised_point_loss
from test_lc009e import fixture

UJ = json.loads(Path("reports/LC-030A/SHB/freeze.json").read_text())["plans"]["UJ"]["config"]
PLAN = UJ | {UJ_PROGRESSIVE: "shanghaitech_b"}


def test_schedule():
    values = [auxiliary_weight(e) for e in range(1, 81)]
    assert values[:40] == [1.] * 40 and values[69:] == [.1] * 11
    assert all(a > b for a, b in zip(values[39:69], values[40:70]))
    for e in (41, 55, 69):
        assert values[e-1] == pytest.approx(.55 + .45 * math.cos(math.pi*(e-40)/30))
    for bad in (True, False, None, 0, 81, -1, 1., "55"):
        with pytest.raises(ValueError):
            auxiliary_weight(bad)


def test_scope(tmp_path):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(PLAN))
    assert read_config(path) == PLAN
    from loopcrowd.training import fit
    with pytest.raises(ValueError, match="bound train-only"):
        fit(PLAN, None, None, None, train_only=True, train_only_dataset="shanghaitech_a")
    for change in ({UJ_PROGRESSIVE: 1}, {UJ_PROGRESSIVE: False}, {"lc040a_progressive_aux_v1": True}, {"epochs": 79}, {"seed": 43},
                   {"variant": "shared_4"}, {"qpc": False}, {"lr": .001}, {"density_recovery": "invalid"}):
        path.write_text(json.dumps(PLAN | change))
        with pytest.raises(ValueError):
            read_config(path)


@pytest.mark.parametrize("bf16", [False, True])
def test_complete_objective_and_gradient(bf16):
    seed_all(42)
    old = make_model(UJ, initialize=False).eval()
    rng = torch.get_rng_state()
    seed_all(42)
    model = make_model(PLAN, initialize=False).eval()
    assert torch.equal(rng, torch.get_rng_state()) and state_sha(model) == state_sha(old)
    with torch.no_grad():
        model.density.weight.fill_(.002)
        old.load_state_dict(model.state_dict(), strict=True)
    image = torch.randn(1, 3, 64, 64)
    points = [(4., 4.), (7., 7.)]
    target = fixture(points, [12., 12.], size=64, valid=(32, 32))
    target["gaussian_density"] = torch.from_numpy(gaussian_target(points, 64, 32, 32))[None]
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        legacy = supervised_point_loss(old, image, target, UJ, {}, loop_count=4)
        prefix = supervised_point_loss(model, image, target, PLAN, {}, epoch=40, loop_count=4)
    assert torch.equal(legacy, prefix)
    legacy.backward()
    prefix.backward()
    for a, b in zip(old.parameters(), model.parameters(), strict=True):
        assert (a.grad is None and b.grad is None) or torch.equal(a.grad, b.grad)
    model.zero_grad(set_to_none=True)
    diag = {}
    calls = []
    hooks = [b.register_forward_hook(lambda *_: calls.append(1)) for b in model.blocks]
    before = torch.get_rng_state()
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        actual = supervised_point_loss(model, image, target, PLAN, diag, epoch=55, loop_count=4)
    for hook in hooks:
        hook.remove()
    assert len(calls) == 4 and torch.equal(before, torch.get_rng_state())
    with torch.autocast("cpu", enabled=bf16, dtype=torch.bfloat16):
        out = model.forward_depth_stages(image, loop_count=4, hqr_stats=True)
        early, final = out["early"], out["final"]
        point = point_loss(final, target, 0) + .05 * rank_loss(early, final, target)
        point = point + .02 * qp_loss(final, target) + .05 * qpc_loss(final, target) + .25 * point_loss(early, target, 0)
        density = density_loss(final["density"], target, "final") + .25 * density_loss(early["density"], target, "early")
        expected = .55 * point + density
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(diag["auxiliary_terms"][1:4], torch.stack([point, .55*point, density]))
    params = tuple(model.parameters())
    independent = torch.autograd.grad(density, model.density.weight, retain_graph=True)[0]
    reference = torch.autograd.grad(expected, params, allow_unused=True)
    actual.backward()
    for p, grad in zip(params, reference, strict=True):
        if grad is None:
            assert p.grad is None
        else:
            assert torch.isfinite(p.grad).all()
            torch.testing.assert_close(p.grad, grad)
    assert independent.count_nonzero() and torch.equal(independent, model.density.weight.grad)
