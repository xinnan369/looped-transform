import numpy as np

from scripts.archive_lc037a import paired
from scripts.eval_lc037a import owned_diff
from scripts.lc037a_registry import select_examples


def test_owned_cell_weight_and_zero_difference():
    diff = np.ones((1, 128, 128), dtype=np.float32)
    shapes = [([0, 0, 5, 5], [0, 0, 1, 2])]
    assert owned_diff(diff, shapes) == .125
    assert owned_diff(diff*0, shapes) == 0.


def test_qualitative_selection_uses_fixed_gt_counts_and_id():
    rows = [(str(i), None, 64, 64, truth, None) for i, truth in enumerate([0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9])]
    assert select_examples(rows) == select_examples(rows[::-1]) == {"low": "3", "mid": "6", "high": "9", "empty": "0"}


def test_paired_seed_and_recomputed_rmse():
    y = np.array([0., 10., 90.])
    mid, final = y+np.array([3, 0, 4]), y+np.array([0, 0, 2])
    rows = paired(mid, final, y)
    assert rows == paired(mid, final, y)
    assert np.isclose(rows[0]["delta_final_minus_mid"], -5/3)
    assert np.isclose(rows[1]["delta_final_minus_mid"], (2-5)/np.sqrt(3))
