import json

import pytest
import torch

from loopcrowd.density_regression import gaussian_target
from loopcrowd.experiment import make_model, read_config, seed_all, state_sha
from loopcrowd.training import gpu_scaler, optimizer_for, supervised_point_loss, train_step
from scripts.eval_lc028a import deploy, parity
from scripts.eval_lc030a import statistics
from scripts.run_lc026a import recipe
from scripts.run_lc030a import block_hashes
from test_lc009e import fixture
from test_lc026a import b_config


@pytest.mark.parametrize("precision,batch", (("fp32", 8), ("bf16", 3)))
def test_unshared_dual_norm_graph_loss_gradients_and_strict_export(precision, batch):
    base_config = b_config() | {"precision": precision, "pretrained": False}
    bcfg = recipe("J", base_config)
    ucfg = bcfg | {"variant": "unshared_4"}
    udcfg = recipe("D", base_config) | {"variant": "unshared_4"}
    seed_all(42)
    base = make_model(bcfg, initialize=False).eval()
    seed_all(42)
    unshared = make_model(ucfg, initialize=False).eval()
    seed_all(42)
    density = make_model(udcfg, initialize=False).eval()
    cores = block_hashes(unshared)
    assert len(set(cores)) == 4 and cores == block_hashes(density)
    assert not hasattr(density, "point_logits") and all(not hasattr(b, "norm1") for b in unshared.blocks[1:])
    assert len({p.data_ptr() for p in unshared.parameters()}) == len(list(unshared.parameters()))
    torch.testing.assert_close(base.state_dict(), {k: unshared.state_dict()[k] for k in base.state_dict()}, atol=0, rtol=0)
    for block in unshared.blocks[1:]:
        for name in ("attn", "ffn"):
            getattr(block, name).load_state_dict(getattr(base.blocks[0], name).state_dict())
    x = torch.randn(batch, 3, 64, 64)
    points = [(4., 4.), (4.4, 4.5), (4.8, 4.9)]
    target = fixture(points, [8.]*3, size=64, valid=(57, 61))
    target = {k: v.repeat(batch, *([1] * (v.ndim - 1))) for k, v in target.items()}
    mass = torch.from_numpy(gaussian_target(points, 64, 57, 61))[None]
    target["gaussian_density"] = mass.repeat(batch, 1, 1, 1)
    left, right = {}, {}
    with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
        old = supervised_point_loss(base, x, target, bcfg, left, loop_count=4)
        new = supervised_point_loss(unshared, x, target, ucfg, right, loop_count=4)
    torch.testing.assert_close(old, new, atol=0, rtol=0)
    torch.testing.assert_close(left, right, atol=0, rtol=0)
    cpu = torch.device("cpu")
    diagnostics = {}
    loss = train_step(unshared, optimizer_for(unshared, ucfg), gpu_scaler(cpu, precision), x, target, ucfg, cpu,
                      diagnostics, require_finite=True, loop_count=4)
    assert torch.isfinite(loss) and (diagnostics["density_block_grad_l2"] > 0).all()
    assert all(x != y for x, y in zip(block_hashes(unshared), cores, strict=True))
    state = state_sha(unshared)
    single = deploy(unshared, udcfg)
    assert sum(p.numel() for p in single.parameters()) == 2969793
    assert all(r.get("max_abs", 0) == r.get("max_relative", 0) == 0 for r in parity(unshared, single, udcfg))
    assert state_sha(unshared) == state


def test_unshared_dual_requires_explicit_registered_scope(tmp_path):
    path = tmp_path / "config.json"
    recipe_j = recipe("J", b_config()) | {"variant": "unshared_4"}
    path.write_text(json.dumps(recipe_j))
    assert read_config(path)["density_regression"] == "dual"
    for opts in ({"density_regression": None}, {"qpc": False}, {"variant": "shifted_unshared_4"}):
        with pytest.raises(ValueError):
            make_model(recipe_j | opts, initialize=False)


def test_factorial_interaction_recomputes_nonlinear_metric():
    groups = ("low", "mid", "high")
    data = {}
    for arm, errors in {"BD": (0, 0, 9), "UD": (0, 6, 0), "BJ": (5, 0, 0), "UJ": (0, 0, 4)}.items():
        data[arm] = [{"image_id": str(i), "group": group, "width": 32, "height": 32, "tiles": 1,
                      "official_gt": 10, "gt": 10, "predicted": 10+e, **{f"game{k}": e for k in range(4)}}
                     for i, (group, e) in enumerate(zip(groups, errors, strict=True))]
    stats, pairs, images = statistics(data, 3)
    row = next(r for r in pairs if (r["contrast"], r["metric"], r["group"]) == ("interaction", "rmse", "all"))
    assert row["difference"] == pytest.approx((5 - 9 - 4 + 6) / (3**.5))
    assert len(stats) == 16 and len(images) == 12 and row["draws"] == 2000
