import numpy as np
import pytest

from loopcrowd.metrics import count_metrics
from scripts.eval_lc010a_game import count_view, game_errors, grid_counts


def test_native_grid_assigns_xy_and_exact_boundaries():
    points = np.array([[0, 0], [4.999, 2.999], [5, 0], [0, 3], [5, 3], [10, 6]])
    np.testing.assert_array_equal(grid_counts(points, (10, 6), 1), [2, 1, 1, 2])
    np.testing.assert_array_equal(grid_counts(np.array([[7, 5]]), (7, 5), 3)[-1:], [1])


@pytest.mark.parametrize("point", [[-0.01, 0], [10.01, 6], [0, 6.01], [np.nan, 0]])
def test_invalid_coordinates_raise(point):
    with pytest.raises(ValueError, match="invalid native coordinates"):
        grid_counts(np.array([point]), (10, 6), 2)


def test_game0_reproduces_project_mae():
    gt = np.array([[1, 1], [2, 2]])
    pred = np.array([[1, 1]])
    empty = np.empty((0, 2))
    scores = [game_errors(gt, pred, (10, 6))[0], game_errors(empty, gt, (10, 6))[0]]
    assert np.mean(scores) == count_metrics([len(pred), len(gt)], [len(gt), len(empty)])["mae"]


def test_correct_count_can_hide_spatial_misallocation():
    gt = np.array([[1, 1], [1, 1]])
    pred = np.array([[1, 1], [9, 5]])
    assert game_errors(gt, pred, (10, 6)) == [0, 2, 2, 2]


def test_count_view_applies_strict_cutoff_and_ownership():
    candidates = np.array([[1, 1, .30], [2, 2, .31], [3, 3, .90], [4, 4, .29]])
    np.testing.assert_array_equal(count_view(candidates, np.array([True, True, False, True]), .30),
                                  candidates[1:2])
