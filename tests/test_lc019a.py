from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, read_config
from loopcrowd.inference import predict_image_depth
from loopcrowd.training import supervised_point_loss, train_step
from scripts.run_lc007h_e40 import reconstruct
from test_lc009e import fixture


def models():
    f = read_config(Path("configs/lc009e_qp_lcu.json")) | {"continuous_time": True}
    s = f | {"independent_final_block": True}
    torch.manual_seed(42)
    control = make_model(f, initialize=False).eval()
    rng = torch.get_rng_state()
    torch.manual_seed(42)
    hybrid = make_model(s, initialize=False).eval()
    assert torch.equal(rng, torch.get_rng_state())
    return control, hybrid, f, s


def inputs():
    x = torch.linspace(-1, 1, 3 * 64**2).reshape(1, 3, 64, 64)
    target = fixture([(6.25, 6.)], [12.], size=64, valid=(32, 32))
    return x, target


@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_initial_common_state_prediction_loss_and_native_parity(precision):
    a, b, conf_a, conf_b = models()
    torch.testing.assert_close(a.state_dict(), {k: b.state_dict()[k] for k in a.state_dict()}, atol=0, rtol=0)
    assert set(b.final_block.state_dict()) == {k for k in b.blocks[0].state_dict() if not k.startswith(("norm1.", "norm2."))}
    for k, v in b.final_block.named_parameters():
        common = dict(b.blocks[0].named_parameters())[k]
        assert common.data_ptr() != v.data_ptr()
        torch.testing.assert_close(common, v, atol=0, rtol=0)
    named = dict(b.named_parameters())
    assert len({p.data_ptr() for p in named.values()}) == len(named)
    assert sum(p.numel() for p in b.parameters()) - sum(p.numel() for p in a.parameters()) == 444096
    x, target = inputs()
    for model in (a, b):
        with torch.no_grad():
            model.point_logits.weight.mul_(.01)
            model.point_logits.bias.fill_(2.)
            model.point_offsets.weight.zero_()
            model.point_offsets.bias.zero_()
    diag_a, diag_b = {}, {}
    with torch.autocast(device_type="cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        opts = {"diagnostic": True, "native_geometry": True, "ordinary_final": True}
        torch.testing.assert_close(a.forward_depth_stages(x, **opts), b.forward_depth_stages(x, **opts), atol=0, rtol=0)
        left = supervised_point_loss(a, x, target, conf_a, diag_a)
        right = supervised_point_loss(b, x, target, conf_b, diag_b)
        torch.testing.assert_close(left, right, atol=0, rtol=0)
        torch.testing.assert_close(diag_a, diag_b, atol=0, rtol=0)
        assert diag_b["qp_selected"] == 1 and diag_b["hqr_rank_loss"] > 0
    image = Image.fromarray(np.random.default_rng(42).integers(0, 256, (81, 101, 3), np.uint8))
    options = dict(tile_size=64, tile_overlap=16, precision=precision)
    for lhs, rhs in zip(*(predict_image_depth(model, image, config | options, torch.device("cpu"),
                                               export_identity=True)[0].values()
                          for model, config in ((a, conf_a), (b, conf_b))), strict=True):
        for field in ("candidates", "candidate_ids", "owned"):
            np.testing.assert_array_equal(getattr(lhs, field), getattr(rhs, field))


def test_routing_vjp_and_independent_update():
    _, model, _, config = models()
    x, target = inputs()
    calls = []

    def trace(block, args, kwargs, output):
        trace_item = {"block": block, "args": args, "kwargs": kwargs}
        calls.append(trace_item)

        def remember(grad):
            trace_item["output_grad"] = grad.detach()
        output.register_hook(remember)

    hooks = [block.register_forward_hook(trace, with_kwargs=True) for block in (model.blocks[0], model.final_block)]
    loss = supervised_point_loss(model, x, target, config)
    loss.backward()
    for hook in hooks:
        hook.remove()
    assert [r["block"] for r in calls] == [model.blocks[0]] * 3 + [model.final_block]
    assert [r["args"][1] for r in calls] == [0, 4, 0, 4]
    assert [r["kwargs"]["norms"] for r in calls] == list(model.loop_norm_layers())
    assert model.loop_norm_layers()[3][0].weight.grad.abs().sum() > 0
    assert model.time_gates.mlp[-1].weight.grad.abs().sum() > 0
    weights = [model.blocks[0].attn.in_proj_weight, model.final_block.attn.in_proj_weight]
    conditional = []
    for i, record in enumerate(calls):
        tokens, shift = record["args"]
        block = record["block"]
        opts = record["kwargs"] | {"channel_scales": record["kwargs"]["channel_scales"].detach()}
        realized = block(tokens.detach(), shift, **opts)
        contribution, = torch.autograd.grad(realized, weights[i == 3], record["output_grad"])
        assert contribution.abs().sum() > 0
        conditional.append(contribution)
    torch.testing.assert_close(sum(conditional[:3]), weights[0].grad, rtol=3e-5, atol=1e-8)
    torch.testing.assert_close(conditional[-1], weights[-1].grad, rtol=0, atol=0)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    old = weights[1].detach().clone()
    train_step(model, optimizer, scaler, x, target, config | {"precision": "fp32"}, torch.device("cpu"), {},
               require_finite=True, loop_count=4)
    assert not torch.equal(old, weights[1]) and not torch.equal(weights[0], weights[1])


def test_checkpoint_ema_owns_final_weights_and_live_bn(tmp_path):
    _, model, _, config = models()
    ema = ParameterEMA(model, .99)
    assert ema.shadow.keys() == dict(model.named_parameters()).keys()
    with torch.no_grad():
        model.p2[1].running_mean.fill_(.25)
        model.final_block.ffn[0].bias.fill_(.5)
        ema.update(updated=True)
    saved = tmp_path / "last.pt"
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "global_step": 1,
                "config": config, "git_commit": "commit", "data_sha256": "manifest",
                "history": [{"epoch": 1, "ema_step": 1, "ema_validation": {}}]}, saved)
    end = {"epoch": 1, "ema_step": 1}
    loaded, _ = reconstruct({"path": str(saved), "bytes": saved.stat().st_size, "sha256": file_sha(saved),
        "config_sha256": json_digest(config), **end}, config, "manifest", "commit", end)
    torch.testing.assert_close(loaded.final_block.ffn[0].bias, ema.shadow["final_block.ffn.0.bias"], atol=0, rtol=0)
    assert torch.all(loaded.p2[1].running_mean == .25)
    assert loaded.final_block.ffn[0].bias.data_ptr() != loaded.blocks[0].ffn[0].bias.data_ptr()


def test_guarded_configs_and_nonfinite_update():
    _, model, base, config = models()
    with pytest.raises(ValueError, match=r"S3\+U1"):
        make_model(base | {"continuous_time": False, "independent_final_block": True}, initialize=False)
    with pytest.raises(ValueError, match=r"S3\+U1"):
        make_model(config | {"independent_final_block": 1}, initialize=False)
    with pytest.raises(ValueError, match="four calls"):
        model(torch.zeros(1, 3, 64, 64), loop_count=3)
    x, target = inputs()
    optimizer = torch.optim.AdamW(model.parameters())
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    with pytest.raises(ValueError, match="nonfinite"):
        train_step(model, optimizer, scaler, x.fill_(float("nan")), target, config | {"precision": "fp32"},
                   torch.device("cpu"), {}, require_finite=True, loop_count=4)
    assert not optimizer.state
