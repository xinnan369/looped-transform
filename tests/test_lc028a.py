import pytest
import torch

from loopcrowd.experiment import make_model, seed_all, state_sha
from loopcrowd.manifest import Record
from loopcrowd.training import fit
from scripts.eval_lc028a import POINT_KEYS, deploy, parity, statistics
from scripts.run_lc014a import Guard
from scripts.run_lc026a import recipe
from test_lc026a import b_config


def test_strict_deployment_retains_live_buffers_and_trained_density():
    config = b_config()
    d, j = (recipe(arm, config) for arm in ("D", "J"))
    seed_all(42)
    joint = make_model(j, initialize=False).eval()
    with torch.no_grad():
        joint.p2[1].running_mean.add_(.25)
        joint.p2[1].running_var.fill_(.8)
        joint.p2[1].num_batches_tracked.fill_(17)
        joint.density.weight.normal_(mean=.002, std=.001)
        joint.density.bias.fill_(-.5)
    before = state_sha(joint)
    exported = deploy(joint, d)
    assert set(joint.state_dict()) - set(exported.state_dict()) == POINT_KEYS
    assert exported.p2[1].num_batches_tracked.item() == 17
    assert not hasattr(exported, "point_logits") and not hasattr(exported, "point_offsets")
    proof = parity(joint, exported, d)
    assert len(proof) == 8 and all(x.get("max_abs", 0) == x.get("max_relative", 0) == 0 for x in proof)
    assert state_sha(joint) == before
    with pytest.raises(ValueError, match="remove exactly"):
        deploy(exported, d)


@pytest.mark.parametrize("arm", ("D", "J"))
def test_shb_density_train_only_reaches_exact_membership_check(arm, tmp_path, monkeypatch):
    import loopcrowd.training as trainer
    from loopcrowd.experiment import file_sha

    config = recipe(arm, b_config())
    manifest = tmp_path / "manifest.jsonl"
    manifest.write_text("test manifest")
    rows = [Record(f"train/{i}", "shanghaitech_b", "train", f"unused{i}", 8, 8, []) for i in range(399)]
    monkeypatch.setattr(trainer, "read_manifest", lambda *args, **kwargs: rows)
    with pytest.raises(ValueError, match="exactly 400 shanghaitech_b records and no validation"):
        fit(config, manifest, tmp_path / "out", torch.device("cpu"), guard=Guard(4000),
            expected={"manifest_sha256": file_sha(manifest)}, loop_schedule=[4]*4000,
            train_only=True, train_only_dataset="shanghaitech_b")
    with pytest.raises(ValueError, match="train-only recipe"):
        fit(config, manifest, tmp_path / "out", torch.device("cpu"))


def test_paired_statistics_have_bias_and_clean_game():
    base = [{"image_id": str(i), "group": g, "width": 512, "height": 512, "official_gt": 12, "gt": 11,
             "tiles": 1, "predicted": 10., "mass_error": 0., **{f"game{k}": 1. for k in range(4)}}
            for i, g in enumerate(("low", "mid", "high"))]
    new = [r | {"predicted": 11., "game0": 0.} for r in base]
    rows, differences, images = statistics({"D": base, "J": new})
    assert len(rows) == 8 and len(differences) == 28 and len(images) == 6
    overall = {r["metric"]: r["j_minus_d"] for r in differences if r["group"] == "all"}
    assert overall == {"mae": -1., "rmse": -1., "bias": 1., "GAME0": -1., "GAME1": 0., "GAME2": 0., "GAME3": 0.}
