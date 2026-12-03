import numpy as np
import pytest

from scripts.lc020a_inputs import NativeImage, array_digest, checked_pool
from scripts.run_lc020a import (BASE_INDEX, GRID, apply_frozen, fit_internal, matches, objective, owned_counts,
                               raw_rank, winner)


@pytest.mark.parametrize("dtype", (np.float32, np.float64))
def test_native_precision_strict_equal_and_ownership(dtype):
    equal = dtype(.30)
    scores = np.asarray([np.nextafter(equal, dtype(0)), equal, np.nextafter(equal, dtype(1)), .95], dtype=dtype)
    np.testing.assert_array_equal(owned_counts(scores, np.array([True, True, True, False]), [.30]), [1])
    np.testing.assert_array_equal(owned_counts(scores, np.zeros(4, dtype=bool), [.30]), [0])
    assert scores.dtype == dtype
    with pytest.raises(ValueError, match="below the archived floor"):
        owned_counts(scores, np.ones(4, dtype=bool), [.01])
    with pytest.raises(ValueError, match="raw-score pool"):
        owned_counts(np.array([.01, .30]), np.array([True, True]), [.30])


def test_tie_rules_and_zero_baseline():
    cost = np.ones(51)
    assert GRID[winner(cost)] == 30
    cost[19] = cost[21] = 0.
    assert GRID[winner(cost)] == 29
    errors = np.ones((3, 51))
    errors[:, BASE_INDEX] = 0.
    with pytest.raises(ValueError, match="zero baseline"):
        objective(errors)


def image(name, *, candidates=None):
    points = np.asarray([[6., 6.], [16., 6.]])
    scores = np.asarray(candidates if candidates is not None else [[6., 6., .8], [6.2, 6., .70], [16., 6., .20],
                     [6.1, 6., .99]], dtype=np.float64)
    return NativeImage(name, "low", 32, 32, points, points, scores, np.array([True, True, True, False]),
                       np.array([[0, 1, 1, 0], [0, 1, 2, 0], [0, 1, 3, 0], [0, 1, 4, 0]]),
                       np.array([[0, 0, 32, 32]]), {})


def test_count_changes_rank_coordinates_and_ap_are_identical():
    r = image("test/fixture")
    pool = array_digest(r.candidates, r.owned, r.ids, r.tiles)
    fixed = matches(r, .30)
    assert (fixed["predicted"], fixed["tp"], fixed["fp"], fixed["fn"], fixed["duplicate_fp"]) == (2, 1, 1, 1, 1)
    results, proof = apply_frozen({"F4": [r]}, {("F4", "original"): [fixed]}, {"F4": [raw_rank(r)]},
                                  {"F4": {"tau": .10}}, "official")
    new = results["F4", "calibrated"][0]
    assert (new["predicted"], new["tp"], new["fp"], new["fn"]) == (3, 2, 1, 0)
    assert proof["F4"]["exact_ap_match"]
    assert proof["F4"]["before_sha256"] == proof["F4"]["after_sha256"] == [pool]
    np.testing.assert_array_equal(r.candidates[:, 2], [.8, .70, .20, .99])


def test_selection_only_depends_on_internal_cleans_and_loo_uses_fold():
    rows = [image(f"train/{j}", candidates=[[6., 6., .8], [6.2, 6., .70], [16., 6., .42], [6.1, 6., .99]])
            for j in range(4)]
    picked, curve, loo = fit_internal(rows)
    assert picked["tau"] == .42 and picked["objective"] == 0. and len(curve) == 51
    assert all(r["tau"] == .42 and r["cleaned_error"] == 0 for r in loo)
    # Original annotation policy and the external archive are not selection inputs.
    variant = [NativeImage(**(vars(r) | {"raw_gt": np.vstack((r.raw_gt, [-1., -1.]))})) for r in rows]
    assert fit_internal(variant) == (picked, curve, loo)


def test_archived_order_validates_tile_flags_and_preserves_score_ties():
    geometry = {"width": 32, "height": 32}
    r = image("test/fixture")
    good = np.ones(len(r.owned), dtype=bool)
    checked_pool(geometry, r.candidates, good, r.ids, r.tiles)
    with pytest.raises(ValueError, match="order or uniqueness"):
        checked_pool(geometry, r.candidates[::-1], good, r.ids[::-1], r.tiles)
    with pytest.raises(AssertionError):
        checked_pool(geometry, r.candidates, r.owned, r.ids, r.tiles)
    tie = image("test/tie", candidates=[[6., 6., .8], [6.1, 6., .8], [16., 6., .20], [6.1, 6., .8]])
    assert raw_rank(tie).matched[-1].tolist() == [True, False, False, True]
