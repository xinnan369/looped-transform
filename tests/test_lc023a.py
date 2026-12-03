import numpy as np
import pytest

from scripts.diagnose_lc023a import grouped, owned_matching, score_bins, verify_epoch


def test_exact_score_boundaries_and_stable_owned_prefix():
    scores = np.array([.05, .10, .20, .31, np.nextafter(.31, 1), .40, .60, .80, 1])
    assert score_bins(scores).tolist() == [0, 0, 1, 2, 3, 3, 4, 5, 6]
    points = np.array([[0., 0.], [20., 0.], [40., 0.]])
    candidates = np.array([[0., 0., .31], [0., 0., .7], [1., 0., .7],
                           [20., 0., .31], [200., 0., .1]])
    ranked, matches, high, (dup, near, background) = owned_matching(points, candidates)
    assert ranked[:, 0].tolist() == [0, 1, 0, 20, 200]
    assert high.tolist() == [True, True, False, False, False]
    assert matches.tolist() == [0, -1, -1, 1, -1]
    assert dup.tolist() == [False, True, True, False, False]
    assert not near.any() and background[-1]


def test_training_epoch_rejects_skipped_updates():
    row = dict(epoch=1, global_step=150, ema_step=150, optimizer_updates=150, amp_skipped_updates=1, crops=299)
    with pytest.raises(ValueError, match="update or exposure differs"):
        verify_epoch("B", row, {}, [], None, 1)


def test_paired_groups_use_same_image_order():
    common = {"group": "mid", "width": 640, "height": 480, "size_bin": "<512",
              "tile_count": 2, "tile_bin": "multiple", "cleaned_gt": 10}
    rows = [dict(common, arm="B", image_id="test/a"), dict(common, arm="U", image_id="test/b")]
    with pytest.raises(ValueError, match="unpaired image strata"):
        grouped(rows)
