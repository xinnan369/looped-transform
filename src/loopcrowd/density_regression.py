"""Mass-conserving stride-four training targets and ownership-aware integration."""

import numpy as np
import torch
from torch.nn import functional as F

from .benchmark import in_frame


STRIDE = 4
SIGMA = 2
RADIUS = 3 * SIGMA
COMPONENTS = ("map", "count", "bias", "target_mass", "predicted_mass", "target_mass_error")
FIELDS = tuple(f"density_{stage}_{k}" for stage in ("early", "final") for k in COMPONENTS)


def gaussian_target(points, size, width, height):
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if not (0 < width <= size and 0 < height <= size and in_frame(points, width, height).all()):
        raise ValueError("density targets require cleaned points inside the real crop")
    side = (size + STRIDE - 1) // STRIDE
    valid_x, valid_y = ((length + STRIDE - 1) // STRIDE for length in (width, height))
    target = np.zeros((side, side), dtype=np.float64)
    axis = np.arange(-RADIUS, RADIUS + 1)
    oy, ox = (a.ravel() for a in np.meshgrid(axis, axis, indexing="ij"))
    for start in range(0, len(points), 1024):
        x, y = points[start:start + 1024].T[:, :, None] / STRIDE
        col, row = np.floor(x).astype(int) + ox, np.floor(y).astype(int) + oy
        dx = (col + np.minimum(col + 1, width / STRIDE)) / 2 - x
        dy = (row + np.minimum(row + 1, height / STRIDE)) / 2 - y
        r2 = dx**2 + dy**2
        mask = (col >= 0) & (col < valid_x) & (row >= 0) & (row < valid_y) & (r2 <= RADIUS**2)
        weights = np.where(mask, np.exp(-r2 / (2 * SIGMA**2)), 0.)
        support = weights.sum(axis=1, keepdims=True)
        if (support <= 0).any():
            raise ValueError("a head has empty density support")
        np.add.at(target, (row[mask], col[mask]), (weights / support)[mask])
    if not np.isclose(target.sum(), len(points), atol=1e-9, rtol=1e-12):
        raise ValueError("target density mass differs from cleaned labels")
    return target[None].astype(np.float32)


RECOVERY = "lc033a_log1p_v1"
BACKGROUND = "lc034a_empty_sqrt_v1"
RECOVERY_GROUPS = ("empty", "1_58", "59_500", "over_500")
BACKGROUND_FIELDS = tuple(f"{stage}_{group}_{name}" for stage in ("early", "final")
                          for group in RECOVERY_GROUPS for name in ("count_loss_sum", "absolute_error_sum"))
RECOVERY_FIELDS = ("head_bias_gradient", "head_weight_gradient_l2") + tuple(
    f"{stage}_{field}" for stage in ("early", "final") for field in (
        "logit_p05", "logit_p50", "logit_p95", "near_zero_fraction",
        *(f"{group}_{name}" for group in ("empty", "1_58", "59_500", "over_500")
          for name in ("crops", "true_mass", "predicted_mass")),
    )
)


def empty_count_residual(mass):
    return 2 * mass / (torch.sqrt(1 + mass) + 1)


HYBRID_FIELDS = tuple(f"{stage}_{group}_abs_count_slope_sum" for stage in ("early", "final")
                      for group in ("empty", "positive"))


def density_loss(prediction, target, stage, diagnostics=None, *, log_count=False, logits=None, empty_sqrt=False,
                 crop_errors=False, empty_linear=False, empty_alpha=None):
    if empty_alpha is not None:
        if not log_count or empty_sqrt or empty_linear or not 0 <= empty_alpha <= 1:
            raise ValueError("invalid BJ-LS residual schedule")
        empty_linear = empty_alpha == 1
    if empty_linear and (not log_count or empty_sqrt):
        raise ValueError("BJ-LH requires log counts with a linear empty residual")
    valid = target["valid"]
    pred = prediction.float()
    truth = target["gaussian_density"].float()
    if log_count:
        truth = truth.detach()
    observed = (pred * valid).flatten(1).sum(1)
    expected = (truth * valid).flatten(1).sum(1)
    normalizer = expected.clamp_min(1.)
    spatial = ((pred - truth).square() * valid).flatten(1).sum(1) / normalizer
    delta = observed - expected
    count_delta = torch.log1p(observed) - torch.log1p(expected) if log_count else delta / normalizer
    if empty_linear:
        count_delta = torch.where(expected == 0, observed, count_delta)
    elif empty_alpha is not None and empty_alpha > 0:
        mixed = (1 - empty_alpha) * torch.log1p(observed) + empty_alpha * observed
        count_delta = torch.where(expected == 0, mixed, count_delta)
    if empty_sqrt:
        count_delta = torch.where(expected == 0, empty_count_residual(observed), count_delta)
    count = F.smooth_l1_loss(count_delta, torch.zeros_like(delta), reduction="none", beta=1.)
    if diagnostics is not None:
        with torch.no_grad():
            error = (expected - target["heads"]).abs()
            # A failed mass check becomes nonfinite and is rejected by the guarded optimizer.
            error = torch.where(error <= 1e-4 + 2e-7 * target["heads"], error, torch.inf)
            if empty_sqrt or empty_linear or empty_alpha is not None:
                error = torch.where((expected == 0) == (target["heads"] == 0), error, torch.inf)
            if empty_linear or empty_alpha is not None:
                # Absolute d SmoothL1(r)/dP before batch and objective weights.
                if empty_linear:
                    slope = count_delta.abs().clamp_max(1) / torch.where(expected == 0, 1., 1. + observed)
                else:
                    slope = count_delta.abs().clamp_max(1) * torch.where(
                        expected == 0, (1-empty_alpha)/(1+observed)+empty_alpha, 1/(1+observed))
                for name, mask in (("empty", expected == 0), ("positive", expected > 0)):
                    diagnostics[f"{stage}_{name}_abs_count_slope_sum"] = (slope * mask).sum()
            values = (spatial.mean(), count.mean(), delta.mean(), expected.mean(), observed.mean(), error.max())
            diagnostics.update({f"density_{stage}_{k}": v.detach() for k, v in zip(COMPONENTS, values, strict=True)})
            if logits is not None:
                sample = logits[:, :, ::16, ::16].float()[valid[:, :, ::16, ::16]]
                quantiles = torch.quantile(sample, sample.new_tensor([.05, .5, .95]))
                for name, value in zip(("p05", "p50", "p95"), quantiles, strict=True):
                    diagnostics[f"{stage}_logit_{name}"] = value
                diagnostics[f"{stage}_near_zero_fraction"] = ((pred < 1e-6) & valid).sum() / valid.sum()
                heads = target["heads"]
                for group, mask in (("empty", heads == 0), ("1_58", (heads > 0) & (heads <= 58)),
                                    ("59_500", (heads > 58) & (heads <= 500)), ("over_500", heads > 500)):
                    diagnostics[f"{stage}_{group}_crops"] = mask.sum()
                    diagnostics[f"{stage}_{group}_true_mass"] = (expected * mask).sum()
                    diagnostics[f"{stage}_{group}_predicted_mass"] = (observed * mask).sum()
                    if empty_sqrt or crop_errors:
                        diagnostics[f"{stage}_{group}_count_loss_sum"] = (count * mask).sum()
                        diagnostics[f"{stage}_{group}_absolute_error_sum"] = (delta.abs() * mask).sum()
    return (spatial + .1 * count).mean()


def integrate_tiles(maps, bounds, ownership, width, height, side):
    """Integrate uniform cell mass over its ownership and global GAME regions."""
    grid = np.zeros((side, side), dtype=np.float64)

    def weights(start, stop, lo, hi, count, extent):
        cell_start = start + STRIDE * np.arange(count)
        cell_stop = np.minimum(stop, cell_start + STRIDE)
        edges = np.linspace(0, extent, side + 1)
        left = np.maximum(np.maximum(edges[:-1, None], cell_start), lo)
        right = np.minimum(np.minimum(edges[1:, None], cell_stop), hi)
        return np.maximum(0, right - left) / (cell_stop - cell_start)

    for mass, box, own in zip(maps, bounds, ownership, strict=True):
        x0, y0, x1, y1 = box
        ox0, oy0, ox1, oy1 = own
        if not (0 <= x0 <= ox0 < ox1 <= x1 <= width and 0 <= y0 <= oy0 < oy1 <= y1 <= height):
            raise ValueError("density ownership lies outside the valid tile")
        ny, nx = ((int(length) + STRIDE - 1) // STRIDE for length in (y1 - y0, x1 - x0))
        mass = np.asarray(mass, dtype=np.float64)
        if mass.ndim != 2 or mass.shape[0] < ny or mass.shape[1] < nx or not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError("density tile maps must be finite nonnegative stride-four grids")
        wx = weights(x0, x1, ox0, ox1, nx, width)
        wy = weights(y0, y1, oy0, oy1, ny, height)
        grid += wy @ mass[:ny, :nx] @ wx.T
    return grid
