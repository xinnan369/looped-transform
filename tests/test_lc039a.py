import numpy as np
import pytest

from scripts.eval_lc032a import calculate as legacy, layout as old_layout
from scripts.eval_lc039a import SIZES, calculate, layout


@pytest.mark.parametrize("size", SIZES)
@pytest.mark.parametrize("w,h", [(73, 91), (1025, 771), (1541, 1031)])
def test_fractional_ownership(size, w, h):
    shape = layout(w, h, size)
    maps = np.zeros((len(shape), size // 4, size // 4), dtype=np.float32)
    points = np.array([[w-1, h-1]])
    assert calculate(w, h, size, maps, points)["predicted"] == 0
    for mass, ((x, y, right, bottom), _) in zip(maps, shape, strict=True):
        widths = np.clip(right - x - 4 * np.arange(size // 4), 0, 4)
        heights = np.clip(bottom - y - 4 * np.arange(size // 4), 0, 4)
        mass[:] = heights[:, None] * widths
    result = calculate(w, h, size, maps, points)
    assert result["predicted"] == pytest.approx(w*h)
    assert result["mass_error"] < 1e-8
    if size == 512:
        assert shape == old_layout(w, h)
        boxes, windows = zip(*shape, strict=True)
        reference = legacy({"id": "test", "width": w, "height": h, "original_gt": 1}, maps, boxes, windows, points)
        assert all(reference[k] == v for k, v in result.items())


@pytest.mark.parametrize("size", SIZES)
def test_boundary_mass_and_invalid_values(size):
    w, h = size + 8, size
    maps = np.zeros((2, size // 4, size // 4), dtype=np.float32)
    middle = w // 2
    for mass, (box, _) in zip(maps, layout(w, h, size), strict=True):
        mass[0, (middle - box[0]) // 4] = 1
    points = np.array([[middle, 0]])
    assert calculate(w, h, size, maps, points)["predicted"] == 1
    maps[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        calculate(w, h, size, maps, points)
