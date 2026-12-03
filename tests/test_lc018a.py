from pathlib import Path

import numpy as np
import pytest
import torch

from loopcrowd.experiment import make_model, read_config
from loopcrowd.inference import tile_axis
from scripts.archive_lc018a import geometry_hits, point_record, transitions
from scripts.lc018a_trajectory import TileTrajectory, gram_matrix, measures, token_masks
from scripts.run_lc018a import synthetic


def test_orthogonal_identical_scaling_reversed_and_zero():
    x = torch.zeros((1, 1, 1, 192))
    x[..., 0] = 1.
    y = torch.zeros_like(x)
    y[..., 1] = 1.
    mask = torch.ones((1, 1), dtype=torch.bool)
    g = gram_matrix([x, 2 * x, y, -x, x], mask).numpy()
    rows = measures(g, 192)
    assert [r["cos_final"] for r in rows] == [1., 1., 0., -1., 1.]
    assert [r["residual_to_final"] for r in rows] == pytest.approx([0., 1., 2**.5, 2., 0.])
    assert rows[1]["rel_previous"] == 1. and rows[1]["rel_current"] == .5
    assert rows[1]["cos_consecutive"] == 1. and rows[2]["cos_consecutive"] == 0.
    assert rows[4]["cos_consecutive"] == -1.
    assert rows[1]["update_rms"] == pytest.approx(1 / 192**.5)
    assert rows[2]["cos_updates"] == pytest.approx(-2 / 5**.5)
    zero = measures(gram_matrix([x * 0.] * 5, mask).numpy(), 192)
    assert all(r["cos_final"] is None and r["zero_state_norm"] for r in zero)
    identical = measures(gram_matrix([x] * 5, mask).numpy(), 192)
    assert all(r["cos_final"] == 1. for r in identical)
    assert identical[4]["zero_update_norm"] and identical[4]["cos_updates"] is None


@pytest.mark.parametrize("width,height", [(123, 77), (8, 15), (64, 64), (65, 65), (128, 96)])
def test_ownership_masks_match_explicit_half_open_coordinates(width, height):
    owners = set()
    for top, y0, y1 in tile_axis(height, 64, 16):
        for left, x0, x1 in tile_axis(width, 64, 16):
            tile = dict(image_xyxy=[left, top, min(width, left+64), min(height, top+64)],
                        ownership_xyxy=[x0, y0, x1, y1])
            masks = token_masks(tile, (8, 8), torch.device("cpu"))
            for r in range(8):
                for c in range(8):
                    x, y = (left + .5 + 8*c, top + .5 + 8*r)
                    valid = x < width and y < height
                    owned = valid and x0 <= x < x1 and y0 <= y < y1
                    assert masks["valid"][r, c].item() == valid
                    assert masks["owned"][r, c].item() == owned
                    if owned:
                        assert (x, y) not in owners
                        owners.add((x, y))


@pytest.mark.parametrize("arm", ["F", "A", "U"])
def test_ordinary_observer_matches_legacy_decoder_and_preserves_model(arm):
    config = read_config(Path("configs/lc009e_qp_lcu.json"))
    if arm == "F":
        config |= {"continuous_time": True}
    if arm == "U":
        config = {k: v for k, v in config.items() if k not in ("hqr", "qp_lcu", "loop_norm")}
        config["variant"] = "shifted_unshared_4"
    model = make_model(config, initialize=False).eval()
    with torch.no_grad():
        model.point_logits.bias.fill_(.5)
        if model.hqr:
            model.coordinate_update.bias.fill_(.5)
    assert synthetic(model, config, arm, "fp32")["exact_point_parity"]


def test_trace_detects_bad_stage_order_and_nonfinite_state():
    capture = type("Capture", (), {"timed": False, "tiles": []})()
    t = TileTrajectory(capture, dict(image_xyxy=[0, 0, 8, 8], ownership_xyxy=[0, 0, 8, 8]))
    x = torch.zeros(1, 1, 1, 192)
    with pytest.raises(ValueError, match="trace order"):
        t.block(1, x, x, x, x)
    t.states = [x + float("nan")] * 5
    outputs = dict.fromkeys(("stage1", "early", "stage3", "final"))
    with pytest.raises(ValueError, match="nonfinite"):
        t.finish(outputs, .05, 4)


def test_match_buckets_and_identity_score_vs_geometry():
    gt = np.array([[4., 4.], [14., 4.]])
    spacing = np.full(2, 10.)
    xy = np.array([[4., 4.], [5., 4.], [14., 9.], [28., 28.]])
    assert geometry_hits(gt, xy, spacing, .50)[0].tolist() == [True, True, False, False]
    ids = np.array([[0, 0, 0, k] for k in range(4)])
    pool = np.column_stack((xy, [.9, .8, .7, .6], np.zeros((4, 3))))
    saved = {"k4_native": pool, "k4_ids": ids, "k4_valid": np.ones(4, bool), "k4_owned": np.ones(4, bool)}
    before = point_record(saved, "k4", gt, {"width": 32, "height": 32}, spacing)
    assert [before[0][k] for k in ("tp", "duplicate_fp", "near_localization_fp", "background_fp", "fn")] == [1, 1, 1, 1, 1]
    after_pool = pool.copy()
    after_pool[1, 2] = .20
    saved["k4_native"], saved["k4_owned"] = after_pool, np.array([True, True, False, True])
    after = point_record(saved, "k4", gt, {"width": 32, "height": 32}, spacing)
    change = transitions(before, after)
    assert change["stable"] == 2 and change["lost_crossed_count_cutoff"] == change["lost_outside_ownership"] == 1
