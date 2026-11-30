"""Fixed-pool CPU retention and per-candidate attribution for LC-008D."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

from loopcrowd.metrics import NAP_THRESHOLDS, point_spacing
from scripts.archive_lc008a import BINS, COUNT, FLOOR, strict_edges
from scripts.archive_lc008b2 import TIERS
from scripts.lc008a2_metrics import encode, memberships, moments, pool_matches, transition
from scripts.lc008a_geometry import feasible_matches


PARTS = ("raw_deficit", "ownership_deficit", "cutoff_deficit", "greedy_deficit")
SPACING_BINS = ("0-8", "8-16", "16-32", "32+", "undefined")


def check_ids(ids, tiles):
    if (ids.ndim != 2 or ids.shape[1] != 4 or ids.dtype.kind not in "iu"
            or (ids < 0).any() or (ids >= [tiles, 128, 128, 2]).any()
            or len(np.unique(encode(ids))) != len(ids)):
        raise ValueError("invalid or repeated native tile/cell/slot ID")
    if not np.array_equal(np.lexsort((ids[:, 2], ids[:, 1], ids[:, 3], ids[:, 0])), np.arange(len(ids))):
        raise ValueError("native candidate row order differs")


def check_stage(data, stage, array, ids, owned):
    tiles, bounds = data["tile_bounds"], data["ownership_bounds"]
    outside = data[f"{stage}_out_of_frame_ids"]
    check_ids(ids, len(tiles))
    check_ids(outside, len(tiles))
    if (array.shape != (len(ids), 3) or owned.shape != (len(ids),) or owned.dtype != bool
            or not np.isfinite(array).all() or (array[:, 2] <= FLOOR).any() or (array[:, 2] > 1).any()
            or np.intersect1d(encode(ids), encode(outside)).size):
        raise ValueError("invalid in-frame candidate, score, ownership, or outside-ID data")
    xy = array[:, :2]
    # Decoded offsets can move a candidate outside its source tile. Frame and ownership are separate.
    if (np.any(xy < 0) or np.any(xy >= tiles[:, 2:].max(axis=0))
            or not np.array_equal(((xy >= bounds[ids[:, 0], :2]) & (xy < bounds[ids[:, 0], 2:])).all(axis=1), owned)):
        raise ValueError("candidate frame or ownership differs from the saved coordinates")


def nested_oracle(points, array, owned, raw, counted):
    rows, heads, distances = strict_edges(points, np.asarray(array[:, :2], dtype=float), point_spacing(points))
    count_mask = owned & (array[:, 2] > COUNT)
    _, _, mid_matches = pool_matches(points, array[owned])
    for index, delta in enumerate(NAP_THRESHOLDS):
        eligible = distances < delta
        mid = eligible & owned[rows]
        mid_max = feasible_matches(len(array), len(points), rows[mid], heads[mid])
        r, c = raw.rows[index], counted.rows[index]
        raw_max, count_max = r["oracle_tp"], c["oracle_tp"]
        mid_tp = int((mid_matches[index] >= 0).sum())
        parts = len(points)-raw_max, raw_max-mid_max, mid_max-count_max, count_max-c["original_tp"]
        if (min(parts) < 0 or sum(parts) != len(points) - c["original_tp"]
                or not 0 <= mid_tp <= mid_max <= min(len(points), int(owned.sum()))
                or not r["original_tp"] <= raw_max <= min(len(points), len(array))
                or count_max > int(count_mask.sum())):
            raise ValueError("nested matching failed bounds or FN telescoping")
        yield dict(zip(PARTS, parts, strict=True)) | dict(
            gt=len(points), raw_candidates=len(array), owned05_candidates=int(owned.sum()),
            owned30_candidates=int(count_mask.sum()), raw_max=raw_max, owned05_max=mid_max,
            owned30_max=count_max, raw_tp=r["original_tp"], owned05_tp=mid_tp,
            owned30_tp=c["original_tp"], owned30_fn=sum(parts), combined_geometry=parts[0]+parts[1])


def spacing_bins(points):
    if len(points) < 2:
        return np.full(len(points), 4, dtype=int)
    distance = cKDTree(points).query(points, k=2)[0][:, 1]
    return np.searchsorted((8, 16, 32), distance, side="right")


def spacing_rows(points, xy, metric):
    bins = spacing_bins(points)
    gt = np.bincount(bins, minlength=5)
    rows, heads, distances = strict_edges(points, np.asarray(xy, dtype=float), point_spacing(points))
    order = np.lexsort((heads, distances, rows))
    rows, heads, distances = rows[order], heads[order], distances[order]
    unique, first = np.unique(rows, return_index=True)
    for tier, match in enumerate(metric.assignments):
        tp = np.bincount(bins[match[match >= 0]], minlength=5)
        duplicate = (match[unique] < 0) & (distances[first] < NAP_THRESHOLDS[tier])
        dup = np.bincount(bins[heads[first[duplicate]]], minlength=5)
        stats = metric.rows[tier]
        if tp.sum() != stats["original_tp"] or dup.sum() != sum(stats[f"original_duplicate_{k}_tile"] for k in ("same", "cross")):
            raise ValueError("GT spacing strata do not reconcile with original matches")
        for i, name in enumerate(SPACING_BINS):
            yield dict(delta=TIERS[tier], spacing=name, gt=int(gt[i]), tp=int(tp[i]), fn=int(gt[i]-tp[i]),
                       duplicate_fp=int(dup[i]))


def eligible_distances(points, array):
    rows, _, distances = strict_edges(points, np.asarray(array[:, :2], dtype=float), point_spacing(points))
    nearest = np.full(len(array), np.inf)
    np.minimum.at(nearest, rows, distances)
    return nearest


def crossing(before, after, owned_before, owned_after):
    return np.select(((before > COUNT) & (after <= COUNT), (before <= COUNT) & (after > COUNT)),
                     ("down", "up"), default="none"), np.asarray(owned_before) != np.asarray(owned_after)


def candidate_detail(points, left, right, a, b, ma, mb, tier, nearest_left, nearest_right, present):
    """Keep raw common IDs and score-crossing/assignment evidence for each shared pair."""
    before, after = left[0][a], right[0][b]
    owned_a, owned_b = left[2][a], right[2][b]
    score_cross, own_cross = crossing(before[:, 2], after[:, 2], owned_a, owned_b)
    ga, gb = ma[tier, a], mb[tier, b]
    spacing = point_spacing(points)
    old, new = ga >= 0, gb >= 0
    present_a, present_b = present[0][a], present[1][b]
    fp_a, fp_b = present_a & ~old, present_b & ~new
    same = old & (ga == gb)
    still_eligible = np.full(len(a), np.nan)
    prior_distance = still_eligible.copy()
    prior_distance[old] = np.linalg.norm(before[old, :2] - points[ga[old]], axis=1) / spacing[ga[old]]
    still_eligible[old] = np.linalg.norm(after[old, :2] - points[ga[old]], axis=1) / spacing[ga[old]]
    after_targets = np.unique(mb[tier, mb[tier] >= 0])
    lost = old & ~np.isin(ga, after_targets)
    legitimate = lost & (score_cross == "down") & owned_a & owned_b & (still_eligible < NAP_THRESHOLDS[tier])
    shift = after[:, 2].astype(float) - before[:, 2]
    summary = dict(shared_ids=len(a), same_gt=int(same.sum()), changed_gt=int((old & new & ~same).sum()),
                   tp_fp=int((old & fp_b).sum()), fp_tp=int((fp_a & new).sum()), fp_fp=int((fp_a & fp_b).sum()),
                   tp_absent=int((old & ~present_b).sum()), absent_tp=int((~present_a & new).sum()),
                   before_tp_n=int(old.sum()), before_fp_n=int(fp_a.sum()),
                   before_tp_score_delta=float(shift[old].sum()), before_fp_score_delta=float(shift[fp_a].sum()),
                   down_before_tp=int(((score_cross == "down") & owned_a & owned_b & old).sum()),
                   down_before_fp=int(((score_cross == "down") & owned_a & owned_b & fp_a).sum()),
                   up_after_tp=int(((score_cross == "up") & owned_a & owned_b & new).sum()),
                   up_after_fp=int(((score_cross == "up") & owned_a & owned_b & fp_b).sum()),
                   legitimate_lost=int(legitimate.sum()), pair_distance_delta_sum=float((still_eligible[same]-prior_distance[same]).sum()))
    details = (before, after, ga, gb, score_cross, own_cross, lost, legitimate, prior_distance,
               still_eligible, nearest_left[a], nearest_right[b], present_a, present_b)
    return summary, details


def match_on_raw(metric, mask):
    assigned = np.full((len(NAP_THRESHOLDS), len(mask)), -1, dtype=int)
    assigned[:, mask] = metric.assignments
    return assigned


def score_profile(points, array, metric, tier, nearest):
    stats = Counter()
    assignment = metric.assignments[tier]
    for name, mask in (("tp", assignment >= 0), ("fp", assignment < 0)):
        scores = np.asarray(array[mask, 2], dtype=float)
        stats.update({f"{name}_score_bin{i}": int(count) for i, count in enumerate(
            np.bincount(np.searchsorted(np.asarray(BINS, dtype=array.dtype), scores, side="left").clip(1, 4)-1, minlength=4))})
        stats.update({f"{name}_score_sum": float(scores.sum()), f"{name}_score_n": len(scores)})
    hits = assignment >= 0
    target = assignment[hits]
    assigned = np.linalg.norm(array[hits, :2] - points[target], axis=1) / point_spacing(points)[target]
    for label, scores, distances in (("assigned", array[hits, 2], assigned),
                                      ("nearest", array[:, 2], np.where(nearest < NAP_THRESHOLDS[tier], nearest, np.inf))):
        stats.update({f"{label}_{key}": value for key, value in moments(scores.astype(float), distances).items()})
    return stats


def late_transition(points, data, before, after, left, right, owned_pool, stages=("stage3", "final")):
    args = [(array, encode(ids), owned) for array, ids, owned in (before, after)]
    outside = [encode(data[f"{stage}_out_of_frame_ids"]) for stage in stages]
    ia, ib, a, b, counts = memberships(*args, *outside, owned_pool)
    rows = list(transition(points, before[0][ia], after[0][ib], left, right, a, b, counts))
    return rows, ia[a], ib[b]
