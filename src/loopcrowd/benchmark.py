"""Native-resolution SHB benchmark metrics for points and density mass."""

import numpy as np

from .metrics import count_metrics


def in_frame(points, width, height):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not np.isfinite(points).all():
        raise ValueError("nonfinite coordinates")
    return ((points >= 0) & (points < [width, height])).all(axis=1)


def point_grid(points, width, height, side):
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    if not in_frame(points, width, height).all():
        raise ValueError("point outside half-open native image")
    x, y = (np.searchsorted(np.arange(1, side) * size / side, axis, side="right")
            for axis, size in zip(points.T, (width, height), strict=True))
    return np.bincount(y * side + x, minlength=side**2).reshape(side, side)


def density_grid(density, width, height, side):
    density = np.asarray(density, dtype=np.float64)
    if density.shape != (height, width) or not np.isfinite(density).all() or (density < 0).any():
        raise ValueError("expected a finite nonnegative native-resolution density map")

    def weights(size):
        edges = np.linspace(0, size, side + 1)
        pixels = np.arange(size)
        return np.maximum(0, np.minimum(edges[1:, None], pixels + 1)
                          - np.maximum(edges[:-1, None], pixels))

    return weights(height) @ density @ weights(width).T


def image_metrics(points, width, height, *, predictions=None, density=None, allow_ungriddable_gt=False):
    if (predictions is None) == (density is None):
        raise ValueError("supply one native prediction representation")
    valid_gt = in_frame(points, width, height)
    if not valid_gt.all() and not allow_ungriddable_gt:
        raise ValueError("invalid coordinates in cleaned GT")
    if predictions is None:
        predicted = float(np.sum(density, dtype=np.float64))
        grids = [density_grid(density, width, height, 2**level) for level in range(1, 4)]
    else:
        predicted = len(predictions)
        grids = [point_grid(predictions, width, height, 2**level) for level in range(1, 4)]
    gt = len(points)
    spatial = [float(np.abs(grid - point_grid(points, width, height, 2**level)).sum())
               if valid_gt.all() else None for level, grid in enumerate(grids, 1)]
    return {"gt": gt, "predicted": predicted, "invalid_gt": int((~valid_gt).sum()),
            **dict(zip(("game0", "game1", "game2", "game3"), [abs(gt - predicted), *spatial], strict=True))}


def aggregate(rows):
    if not rows:
        raise ValueError("empty benchmark cohort")
    result = count_metrics([row["predicted"] for row in rows], [row["gt"] for row in rows])
    for key in ("game0", "game1", "game2", "game3"):
        values = [row[key] for row in rows]
        result[key] = None if None in values else float(np.mean(values))
    if not np.isclose(result["game0"], result["mae"], atol=1e-12, rtol=0):
        raise ValueError("GAME(0) differs from MAE")
    return {"images": len(rows), **result}
