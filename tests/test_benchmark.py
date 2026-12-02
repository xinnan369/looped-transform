import numpy as np
import pytest

from loopcrowd.benchmark import aggregate, density_grid, image_metrics


def test_native_points_same_count_different_locations():
    row = image_metrics([[0, 0], [3.5, 2.5]], 7, 5, predictions=[[0, 0], [3.499, 2.499]])
    assert [row[f"game{i}"] for i in range(4)] == [0, 2, 2, 2]
    with pytest.raises(ValueError, match="outside"):
        image_metrics([], 7, 5, predictions=[[7, 1]])


def test_density_integrates_fractional_pixels_without_changing_total():
    density = np.ones((5, 7))
    for side in (1, 2, 4, 8):
        np.testing.assert_allclose(density_grid(density, 7, 5, side), 35 / side**2)
    row = image_metrics([[1, 1]], 7, 5, density=density)
    assert aggregate([row])["game0"] == 34


def test_original_count_is_preserved_when_spatial_score_is_undefined():
    row = image_metrics([[1, 1], [-1, 0]], 7, 5, predictions=[[1, 1]], allow_ungriddable_gt=True)
    assert row["invalid_gt"] == 1
    result = aggregate([row])
    assert result["game0"] == result["mae"] == result["rmse"] == 1
    assert result["game1"] is result["game2"] is result["game3"] is None
