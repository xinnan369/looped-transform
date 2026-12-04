import numpy as np
import pytest
import torch

from loopcrowd.density_regression import gaussian_target
from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.training import gpu_scaler, optimizer_for, train_step
from scripts.eval_lc027a import score
from scripts.profile import forward_costs
from scripts.run_lc026a import recipe
from test_lc026a import b_config


@pytest.mark.parametrize("precision", ("fp32", "bf16"))
def test_unshared_uses_same_layers_and_norms_except_block_weights(precision):
    config = recipe("D", b_config()) | {"precision": precision}
    unshared = config | {"variant": "unshared_4"}
    seed_all(42)
    shared = make_model(config, initialize=False).eval()
    rng = torch.get_rng_state()
    seed_all(42)
    independent = make_model(unshared, initialize=False).eval()
    assert torch.equal(rng, torch.get_rng_state())
    assert len(independent.blocks) == 4 and len({id(b) for b in independent.blocks}) == 4
    assert len({state_sha(b, prefixes=("attn.", "ffn.")) for b in independent.blocks}) == 4
    assert not independent.shifted and not hasattr(independent, "point_logits") and not hasattr(independent, "point_offsets")
    assert all(not hasattr(block, "norm1") for block in independent.blocks[1:])
    state = independent.state_dict()
    torch.testing.assert_close(shared.state_dict(), {k: state[k] for k in shared.state_dict()}, atol=0, rtol=0)
    ids = [p.data_ptr() for p in independent.parameters()]
    assert len(ids) == len(set(ids))
    for block in independent.blocks[1:]:
        for field in ("attn", "ffn"):
            getattr(block, field).load_state_dict(getattr(shared.blocks[0], field).state_dict())
    features = {}
    seen = []
    torch.manual_seed(8)
    images = torch.randn(3, 3, 64, 64)
    for model in (shared, independent):
        torch.nn.init.constant_(model.density.weight, .002)

    def observe(module, args, output):
        seen.append((module, args[0].shape, args[1]))
        features.setdefault(module, []).append(output.detach())

    hooks = [b.register_forward_hook(observe) for b in (shared.blocks[0], *independent.blocks)]
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        b = shared.forward_depth_stages(images)
        u = independent.forward_depth_stages(images)
    for hook in hooks:
        hook.remove()
    assert len(seen) == 8 and all(shift == 0 for _, _, shift in seen)
    assert [item[0] for item in seen[4:]] == list(independent.blocks)
    for i, block in enumerate(independent.blocks):
        torch.testing.assert_close(features[shared.blocks[0]][i], features[block][0], atol=0, rtol=0)
    torch.testing.assert_close(b, u, atol=0, rtol=0)
    assert forward_costs(shared, images[:1]) == forward_costs(independent, images[:1])
    target = {"valid": torch.ones(3, 1, 16, 16, dtype=torch.bool), "heads": torch.tensor([2, 2, 2]),
              "gaussian_density": torch.from_numpy(gaussian_target([[1., 1.], [2., 2.]], 64, 64, 64))[None].repeat(3,1,1,1)}
    device = torch.device("cpu")
    loss = train_step(independent, optimizer_for(independent, unshared), gpu_scaler(device, precision),
                      images, target, unshared, device, {}, require_finite=True, loop_count=4)
    assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in independent.parameters())


def test_paired_score_includes_signed_bias_and_clean_game():
    rows = [{"image_id": str(i), "group": g, "width": 512, "height": 512, "official_gt": 12, "gt": 11,
             "tiles": 1, "predicted": 10., "mass_error": 0., **{f"game{k}": 1. for k in range(4)}}
            for i, g in enumerate(("low", "mid", "high"))]
    new = [r | {"predicted": 12., "game1": 2.} for r in rows]
    summary, paired, images = score(rows, new, real=3)
    assert len(summary) == 8 and len(paired) == 28 and len(images) == 6
    overall = {r["metric"]: r["u_minus_b"] for r in paired if r["group"] == "all"}
    assert overall == {"mae": -2., "rmse": -2., "bias": 2., "game0": 0., "game1": 1., "game2": 0., "game3": 0.}
    assert np.isclose(summary[0]["global_mse_contribution"], 4.)
    with pytest.raises(ValueError, match="correspondence"):
        score(rows, new[::-1], real=3)
