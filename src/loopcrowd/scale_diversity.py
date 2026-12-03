"""Fixed, training-only isotropic field-of-view diversity."""

import hashlib
import json

import numpy as np


POLICY = "native_fov_640_768_960_v1"
SIDES = (640, 768, 960)
SIZE = 768


def draw_side(seed, epoch, record):
    key = json.dumps([POLICY, seed, epoch, record.dataset, record.image_id],
                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    draw = int.from_bytes(hashlib.sha256(key).digest()[:8], "big")
    return SIDES[3 * draw // 2**64]


def pixel_count(native, side):
    """Number of output centers strictly inside the valid native crop."""
    return (2 * SIZE * native + side - 1) // (2 * side)


def axis_weights(native, side):
    positions = (np.arange(pixel_count(native, side)) + .5) * (side / SIZE) - .5
    radius = max(1., side / SIZE)
    indices = np.floor(positions).astype(np.int64)[:, None] + np.arange(-1, 3)
    weights = np.maximum(0, 1 - np.abs(indices - positions[:, None]) / radius)
    weights = (weights / weights.sum(axis=1, keepdims=True)).astype(np.float32)
    return indices.clip(0, native - 1), weights


def scaled_rgb(pixels, side):
    """Separable bilinear sampling, with a widened triangle on downsampling."""
    if side == SIZE:
        return pixels
    h, w = pixels.shape[:2]
    x, wx = axis_weights(w, side)
    y, wy = axis_weights(h, side)
    horizontal = sum(pixels[:, x[:, i], :] * wx[None, :, i, None] for i in range(4))
    return sum(horizontal[y[:, i], :, :] * wy[:, i, None, None] for i in range(4))


def scale_exposure(rows):
    """Rows are L, native W/H, valid output W/H, GT, overflow, train density index."""
    items = np.asarray(rows, dtype="<i8").reshape(-1, 8)
    stats = {}
    for side in SIDES:
        group_stats = {}
        for index, group in enumerate(("low", "mid", "high", "all")):
            selected = items[(items[:, 0] == side) & ((items[:, 7] == index) if group != "all" else True)]
            group_stats[group] = {"crops": len(selected),
                "native_pixels": int((selected[:, 1] * selected[:, 2]).sum()),
                "valid_pixels": int((selected[:, 3] * selected[:, 4]).sum()),
                "sampled_gt": int(selected[:, 5].sum()), "overflow": int(selected[:, 6].sum())}
        stats[str(side)] = group_stats
    return {"scale_draw_sha256": hashlib.sha256(items.tobytes()).hexdigest(), "scale_exposure": stats}
