from types import SimpleNamespace

import numpy as np
import pytest

from scripts.archive_lc008a2 import effects, native_arrays, validate_ids
from scripts.lc008a2_metrics import (bootstrap_ap, common_pool, evaluate, memberships, pool_matches, pooled,
                                     transition)
from scripts.run_lc008a import STAGES


def test_exact_bootstrap_agrees_with_reference_for_repeated_images_and_score_ties():
    p = np.array([[0., 0.]])
    a = pool_matches(p, np.array([[2., 2., .8], [0., 0., .8]]))[0]
    b = pool_matches(p, np.array([[0., 0., .8], [0., 0., .8]]))[0]
    cases = [a, b]
    draws = np.array([[0, 1], [1, 0], [1, 1], [0, 0]])
    fast = bootstrap_ap(cases, draws)
    brute = np.stack([pooled([cases[i] for i in draw]) for draw in draws])
    np.testing.assert_allclose(fast, brute, atol=1e-12, rtol=0)
    assert fast[0, 0] < fast[1, 0]
    np.testing.assert_array_equal(fast, bootstrap_ap(cases, draws))


def test_factorial_uses_all_four_combinations_on_identical_pool():
    points = np.array([[0., 0.]])
    a = np.array([[0., 0., .9], [2., 2., .8]])
    b = np.array([[2., 2., .8], [0., 0., .9]])
    result = common_pool(points, a, b, np.array([0, 1]), np.array([0, 1]))
    vals = {k: pooled([r]) for k, r in result.items()}
    assert {k: v[-1] for k, v in vals.items()} == dict(EE=1., LE=.5, EL=.5, LL=1.)
    e = effects(vals | dict(before=vals["EE"], after=vals["LL"]))
    assert (e["interaction"] == 1).all()
    assert not e["membership_residual"].any()


def test_distinguishes_duplicate_tiles_and_ownership_count_threshold_entries():
    points = np.array([[0., 0.]])
    first = np.array([[0., 0., .9], [0., 0., .30], [0., 0., .8], [1., 1., .2]])
    second = np.array([[0., 0., .9], [0., 0., .40], [0., 0., .8], [1., 1., .2]])
    ids = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [1, 0, 0, 0], [0, 1, 1, 0]])
    own = np.array([True, True, False, True])
    derived = evaluate(points, first, ids, own).rows[-1]
    assert derived["original_duplicate_same_tile"] == 1
    assert derived["original_duplicate_cross_tile"] == 1
    assert derived["oracle_tp"] == derived["original_tp"] == 1
    keys = np.arange(len(first))
    a, b, _, _, moves = memberships((first, keys, own), (second, keys, own),
                                     np.array([]), np.array([]), True)
    np.testing.assert_array_equal(a, [0])
    np.testing.assert_array_equal(b, [0, 1])
    assert moves["entered_count_score_only"] == 1
    assert moves["entered_raw_floor"] == 0


def test_geometry_bound_and_transition_distinguish_gt_linkage_from_candidate_identity():
    points = np.array([[0., 0.], [2., 0.]])
    a = np.array([[0., 0., .9], [2., 0., .8], [8., 8., .7]])
    b = np.array([[2., 0., .9], [8., 8., .8], [0., 0., .7]])
    ids = np.array([[0, 0, 0, 0], [0, 0, 0, 1], [0, 1, 0, 0]])
    own = np.array([True, True, True])
    first, last = evaluate(points, a, ids, own), evaluate(points, b, ids, own)
    r = list(transition(points, a, b, first, last, np.arange(3), np.arange(3), {}))[-1]
    assert r["gt_retained"] == 2
    assert r["tp_tp_switch_gt"] == r["tp_fp"] == r["fp_tp"] == 1
    assert r["tp_tp_same_gt"] == r["gt_net"] == 0


def test_missing_or_duplicate_ids_cannot_be_recovered_from_scores():
    points = np.array([[0.5, 0.5]])
    region = np.array([[0, 0, 8, 8]])
    sample = dict(points=points, tile_bounds=region, ownership_bounds=region)
    for stage in STAGES:
        sample[f"{stage}_xy_score"] = np.array([[.5, .5, .9]])
        sample[f"{stage}_owned"] = np.array([True])
        sample[f"{stage}_ids"] = np.array([[0, 0, 0, 0]])
        sample[f"{stage}_out_of_frame_ids"] = np.empty((0, 4), dtype=int)
    record = SimpleNamespace(image_width=8, image_height=8, image_id="fixture", points=points)
    native_arrays(sample, record)
    del sample["final_ids"]
    with pytest.raises(ValueError, match="final_ids"):
        native_arrays(sample, record)
    with pytest.raises(ValueError, match="duplicate"):
        validate_ids(np.zeros((2, 4), dtype=int), 1)


def test_oracle_separates_geometric_coverage_from_greedy_assignment():
    points = np.array([[10., 0.], [12., 0.], [30., 0.], [50., 0.]])
    candidates = np.array([[10.5, 0., .9], [1., 0., .8]])
    ids = np.array([[0, 0, 2, 0], [1, 0, 0, 0]])
    result = evaluate(points, candidates, ids, np.array([True, False])).rows[-1]
    assert result["original_tp"] == 1
    assert result["original_duplicate_cross_tile"] == 1
    assert result["oracle_tp"] == 2
    assert result["oracle_duplicate_cross_tile"] == 0
