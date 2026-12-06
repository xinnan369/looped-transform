from io import BytesIO

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.model.mdc import MDC64, MDC64Features, PATHS, TELEMETRY_FIELDS
from loopcrowd.training import supervised_point_loss
from scripts.run_lc015b import read
from scripts.run_lc035a import RECOVERY


def test_full_input_branches_impulse_and_independent_conv_reference():
    head = MDC64Features().eval()
    data = torch.zeros(1, 192, 17, 23)
    data[:, 191, 8, 11] = 1
    shortcut = head.shortcut
    assert isinstance(shortcut[1], nn.BatchNorm2d) and isinstance(shortcut[2], nn.ReLU)
    assert shortcut[0].kernel_size == shortcut[0].stride == (1, 1)
    with torch.no_grad():
        shortcut[0].weight.zero_()
        for i, (kernel, dilation) in enumerate(((1, 1), (3, 2), (5, 3))):
            a, bn1, relu1, b, bn2, relu2 = head.branches[i]
            for conv in (a, b):
                assert conv.stride == (1, 1) and conv.groups == 1 and conv.bias is None
                conv.weight.zero_()
            for bn, relu in ((bn1, relu1), (bn2, relu2)):
                assert bn.affine and bn.track_running_stats and bn.eps == 1e-5 and bn.momentum == .1
                assert isinstance(relu, nn.ReLU)
            assert a.in_channels == 192 and a.out_channels == b.in_channels == b.out_channels == 64
            assert a.kernel_size == (kernel, kernel) and b.kernel_size == (3, 3)
            a.weight[0, 191, kernel//2, kernel//2] = 1
            b.weight[0, 0, 1, 2] = 1
            expected = F.conv2d(F.conv2d(data, a.weight, padding=kernel//2), b.weight,
                                padding=dilation, dilation=dilation) / (1 + 1e-5)
            actual = head(data)[:, i*64:(i+1)*64]
            torch.testing.assert_close(actual, expected)
            nonzero = torch.nonzero(actual[0, 0])
            assert nonzero.tolist() == [[8, 11 - dilation]]
        assert head(data).shape == data.shape


@pytest.mark.parametrize("bf16", (False, True))
def test_shared_mdc_updates_bn_and_branches_retain_gradients(bf16):
    cfg = read(RECOVERY / "freeze.json")["plans"]["BD-R"]["config"] | {"pretrained": False}
    seed_all(42)
    baseline = make_model(cfg, initialize=True).eval()
    rng = torch.random.get_rng_state()
    seed_all(42)
    recipe = cfg | {"density_mdc": MDC64}
    model = make_model(recipe, initialize=True).eval()
    assert torch.equal(rng, torch.random.get_rng_state())
    assert all(torch.equal(value, model.state_dict()[k]) for k, value in baseline.state_dict().items())
    assert sum(p.numel() for p in model.parameters()) == 2216193
    images = torch.randn(2, 3, 64, 72)
    def amp():
        return torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16)
    with torch.inference_mode(), amp():
        out = model(images)["density"]
        assert torch.equal(out, baseline(images)["density"])
    assert out.shape == (2, 1, 16, 18)
    assert out.dtype == torch.float32
    model.train()
    valid = torch.ones_like(out, dtype=torch.bool)
    valid[:, :, -2:, -3:] = False
    target = {"valid": valid, "gaussian_density": torch.zeros_like(out), "heads": torch.zeros(2)}
    norms = [m for m in model.density_mdc.modules() if isinstance(m, nn.BatchNorm2d)]
    for step in (0, 1):
        model.zero_grad(set_to_none=True)
        if step == 1:
            with torch.no_grad():
                model.density.weight.fill_(.002)
        diag = {}
        with amp():
            loss = supervised_point_loss(model, images, target, recipe, diag, loop_count=4)
        assert torch.isfinite(loss)
        loss.backward()
        grads = [layer.weight.grad for layer in model.density_mdc.modules() if isinstance(layer, nn.Conv2d)]
        assert all(torch.isfinite(g).all() and bool(torch.count_nonzero(g)) == bool(step) for g in grads)
        assert torch.count_nonzero(model.density.weight.grad) > 0
        assert all(torch.isfinite(diag[f"mdc_{s}_{p}_activation_l2"]) for s in ("early", "final") for p in PATHS)
        assert all(int(layer.num_batches_tracked) == 2*(step+1) for layer in norms)
        assert any(torch.count_nonzero(layer.running_mean) > 0 for layer in norms)
    model.eval()
    payload = BytesIO()
    torch.save(model.state_dict(), payload)
    payload.seek(0)
    reloaded = make_model(recipe, initialize=False).eval()
    reloaded.load_state_dict(torch.load(payload, weights_only=True), strict=True)
    sealed = state_sha(reloaded)
    with torch.inference_mode(), amp():
        assert torch.equal(model(images)["density"], reloaded(images)["density"])
    assert state_sha(reloaded) == sealed == state_sha(model)
    assert len(TELEMETRY_FIELDS) == 33


def test_mdc_invalid_combinations():
    cfg = read(RECOVERY / "freeze.json")["plans"]["BD-R"]["config"] | {"pretrained": False, "density_mdc": MDC64}
    for override in ({"density_recovery": None}, {"density_background": "lc034a_empty_sqrt_v1"}, {"variant": "unshared_4"}):
        with pytest.raises(ValueError):
            make_model(cfg | override, initialize=False)
