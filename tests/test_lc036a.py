from io import BytesIO

import pytest
import torch
from torch import nn

from loopcrowd.density_regression import BACKGROUND_FIELDS
from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.model.mdc import GN_FIELDS, MDC64_GN, PATH_FIELDS
from loopcrowd.training import supervised_point_loss
from scripts.run_lc015b import read
from scripts.run_lc036a import MDC, PRIMARY


@pytest.mark.parametrize("dtype", (torch.float32, torch.bfloat16))
def test_groupnorm_matches_reference_and_has_no_batch_dependence(dtype):
    torch.manual_seed(42)
    layer = nn.GroupNorm(8, 64)
    x = torch.randn(3, 64, 9, 13)
    x[0].fill_(.000001)
    x[1, :, -2:, -3:] = 0.
    x = x.to(dtype)
    z = x.float().reshape(3, 8, -1)
    mu = z.mean(-1, keepdim=True)
    variance = ((z-mu)**2).mean(-1, keepdim=True)
    expected = ((z-mu)/torch.sqrt(variance+1e-5)).reshape_as(x).to(dtype)
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=dtype == torch.bfloat16):
        y = layer.train()(x)
        assert torch.equal(y, layer.eval()(x))
        assert torch.equal(y[1:2], layer(torch.cat((x[1:2], x[:1]*100)))[:1])
    torch.testing.assert_close(y, expected, rtol=5e-3 if dtype == torch.bfloat16 else 1e-5, atol=2e-5)


@pytest.mark.parametrize("bf16", (False, True))
def test_gn_model_same_init_switch_only_seven_normalizations(bf16):
    base = read(MDC / "freeze.json")["plans"][PRIMARY]["config"] | {"pretrained": False}
    gn = base | {"density_mdc": MDC64_GN}
    seed_all(42)
    bn_model = make_model(base, initialize=True).eval()
    rng = torch.random.get_rng_state()
    seed_all(42)
    model = make_model(gn, initialize=True).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    before, after = bn_model.state_dict(), model.state_dict()
    assert len(before.keys()-after.keys()) == 21 and all(k.startswith("density_mdc.") for k in before.keys()-after.keys())
    assert all(torch.equal(v, before[k]) for k,v in after.items())
    assert sum(p.numel() for p in model.parameters() if p.requires_grad) == 2216193
    assert len([l for l in model.density_mdc.modules() if isinstance(l, nn.GroupNorm)]) == 7
    x = torch.randn(2, 3, 64, 72)
    def amp():
        return torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16)
    with torch.inference_mode(), amp():
        result = model(x)["density"]
        assert torch.equal(result, bn_model(x)["density"])
    assert result.shape == (2, 1, 16, 18)
    valid = torch.ones_like(result, dtype=torch.bool)
    valid[:, :, -3:, -3:] = False
    target = {"valid": valid, "gaussian_density": torch.zeros(result.shape), "heads": torch.zeros(2)}
    model.train()
    for changed in (False, True):
        model.zero_grad(set_to_none=True)
        if changed:
            with torch.no_grad():
                model.density.weight.fill_(.002)
        diagnostics = {}
        with amp():
            loss = supervised_point_loss(model, x, target, gn, diagnostics, loop_count=4)
        assert torch.isfinite(loss)
        loss.backward()
        grad = [l.weight.grad for l in model.density_mdc.modules() if isinstance(l, nn.Conv2d)]
        assert all(torch.isfinite(g).all() and bool(torch.count_nonzero(g)) == changed for g in grad)
        assert all(torch.isfinite(diagnostics[k]) for k in BACKGROUND_FIELDS + GN_FIELDS if not k.endswith("_gradient_l2"))
        assert not any(k.startswith("mdc_bn") for k in diagnostics)
    data = BytesIO()
    model.eval()
    torch.save(model.state_dict(), data)
    data.seek(0)
    loaded = make_model(gn, initialize=False).eval()
    loaded.load_state_dict(torch.load(data, weights_only=True), strict=True)
    stamp = state_sha(loaded)
    with torch.inference_mode(), amp():
        assert torch.equal(loaded(x)["density"], model(x)["density"])
    assert state_sha(loaded) == state_sha(model) == stamp
    assert len(PATH_FIELDS) == 12
