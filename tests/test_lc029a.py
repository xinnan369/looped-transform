import numpy as np
import pytest
import torch

from loopcrowd.density_regression import gaussian_target
from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.model import SPATIAL_SCHEDULES, spatial_residual
from loopcrowd.training import gpu_scaler, optimizer_for, train_step
from scripts.profile import forward_costs
from scripts.run_lc026a import recipe
from test_lc026a import b_config


@pytest.mark.parametrize("dilation", (1, 2, 3))
def test_depthwise_impulse_padding_has_no_wrap(dilation):
    z = torch.zeros(1, 11, 13, 192)
    z[0, 0, 0, 7] = 1
    z[0, 5, 6, 2] = 2
    kernel = torch.ones(192, 1, 3, 3)
    out = spatial_residual(z, kernel, dilation)
    assert out.shape == z.shape
    assert out[..., 7].sum() == 4 and out[..., 2].sum() == 18 and out.sum() == 22
    assert out[0, 0, dilation, 7] == 1 and out[0, dilation, 0, 7] == 1
    assert out[0, -1, -1, 7] == 0


@pytest.mark.parametrize("mode,batch,dtype", [("fixed", 8, "fp32"), ("progressive", 3, "bf16"),
                                             ("fixed", 3, "bf16"), ("progressive", 8, "fp32")])
def test_zero_initialization_trace_and_trainability(mode, batch, dtype):
    config = recipe("D", b_config()) | {"precision": dtype}
    change = config | {"spatial_schedule": mode}
    seed_all(42)
    base = make_model(config, initialize=False).eval()
    seed_all(42)
    model = make_model(change, initialize=False).eval()
    assert set(model.state_dict()) == set(base.state_dict()) | {"spatial_kernel"}
    torch.testing.assert_close(base.state_dict(), {k: model.state_dict()[k] for k in base.state_dict()}, atol=0, rtol=0)
    assert sum(p.numel() for p in model.parameters()) == 1639233
    assert [name for name, _ in model.named_parameters() if name.startswith("spatial_")] == ["spatial_kernel"]
    assert not hasattr(model, "point_logits")
    x = torch.randn(batch, 3, 64, 64)
    calls, decodes, trace = [], [], []
    hooks = [model.blocks[0].register_forward_hook(lambda *args: calls.append(1)),
             model.fuse.register_forward_hook(lambda *args: decodes.append(1))]
    with torch.autocast("cpu", enabled=dtype == "bf16", dtype=torch.bfloat16):
        a = base.forward_depth_stages(x)
        b = model.forward_depth_stages(x, spatial_trace=lambda i,d,r,s: trace.append((i,d,r.count_nonzero().item(),s.shape)))
    for hook in hooks:
        hook.remove()
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert len(calls) == 4 and len(decodes) == 2 and [k[1] for k in trace] == list(SPATIAL_SCHEDULES[mode])
    assert all(k[2] == 0 and k[3] == (batch, 8, 8, 192) for k in trace)
    assert forward_costs(model, x[:1])["dense_flops"] - forward_costs(base, x[:1])["dense_flops"] == 2*8*8*192*9*4

    target = {"valid": torch.ones(batch, 1, 16, 16, dtype=torch.bool), "heads": torch.full((batch,), 2),
              "gaussian_density": torch.from_numpy(np.stack([gaussian_target([[2.,2.],[15.,17.]],64,64,64)]*batch))}
    cpu = torch.device("cpu")
    optimizer = optimizer_for(model, change)
    for step in range(2):
        before = model.spatial_kernel.detach().clone()
        diagnostics = {}
        train_step(model, optimizer, gpu_scaler(cpu, dtype), x, target, change, cpu,
                   diagnostics, require_finite=True, loop_count=4)
        assert diagnostics["spatial_residual_rms"].shape == diagnostics["spatial_state_rms"].shape == (4,)
        if step == 0:
            assert torch.equal(before, model.spatial_kernel)
        else:
            assert diagnostics["spatial_grad_l2"] > 0 and not torch.equal(before, model.spatial_kernel)


def test_guard_rejects_point_or_unregistered_use_and_modes_share_initial_state():
    with pytest.raises(ValueError, match="pure shared density"):
        make_model(b_config() | {"spatial_schedule": "fixed"}, initialize=False)
    config = recipe("D", b_config())
    with pytest.raises(ValueError, match="pure shared density"):
        make_model(config | {"spatial_schedule": "adaptive"}, initialize=False)
    hashes = []
    for mode in SPATIAL_SCHEDULES:
        seed_all(42)
        model = make_model(config | {"spatial_schedule": mode}, initialize=False).eval()
        hashes.append(state_sha(model))
        with pytest.raises(ValueError, match="all four calls"):
            model(torch.zeros(1, 3, 64, 64), loop_count=3)
    assert len(set(hashes)) == 1
