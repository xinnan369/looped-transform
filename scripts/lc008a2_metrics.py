"""Fixed-pool evaluation and exact pooled AP resampling for LC-008A2."""

from collections import Counter
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching

from loopcrowd.metrics import NAP_THRESHOLDS, image_matches, point_spacing, pooled_point_nap
from scripts.archive_lc008a import BINS, strict_edges

DELTAS = np.asarray(NAP_THRESHOLDS)
KINDS = ("tp", "background", "duplicate_same_tile", "duplicate_cross_tile")
COMBINATIONS = ("EE", "LE", "EL", "LL")


@dataclass
class Ranked:
    scores: np.ndarray
    matched: np.ndarray
    gt: int


@dataclass
class Evaluation:
    ranked: Ranked
    positions: np.ndarray
    assignments: np.ndarray
    rows: list


def encode(ids):
    tile, row, col, slot = ids.T
    return ((tile * 128 + row) * 128 + col) * 2 + slot


def pool_matches(points, predictions):
    rank, matches = image_matches(points, predictions, NAP_THRESHOLDS)
    return Ranked(predictions[rank, 2], matches >= 0, len(points)), rank, matches


def fp_kind(assignment, rows, heads, distances, tiles, gt):
    """Original and oracle use identical, deterministic duplicate classification."""
    assigned = np.flatnonzero(assignment >= 0)
    inverse = np.full(gt, -1, dtype=int)
    inverse[assignment[assigned]] = assigned
    labels = np.ones(len(assignment), dtype=np.int8)
    labels[assigned] = 0
    fp_edges = (assignment[rows] < 0)
    if (fp_edges & (inverse[heads] < 0)).any():
        raise ValueError("maximal assignment left an eligible candidate and GT free")
    candidates, targets, ratios = rows[fp_edges], heads[fp_edges], distances[fp_edges]
    order = np.lexsort((targets, ratios, candidates))
    dedup, first = np.unique(candidates[order], return_index=True)
    matched_tiles = tiles[inverse[targets[order[first]]]]
    labels[dedup] = np.where(tiles[dedup] == matched_tiles, 2, 3)
    return labels


def moments(score, distance):
    valid = np.isfinite(distance)
    x, y = score[valid], distance[valid]
    return dict(n=len(x), x=float(x.sum()), y=float(y.sum()), xx=float(x @ x), yy=float(y @ y),
                xy=float(x @ y))


def moment_summary(data, name):
    n, x, y, xx, yy, xy = (data[f"{name}_{key}"] for key in ("n", "x", "y", "xx", "yy", "xy"))
    vx, vy = n * xx - x * x, n * yy - y * y
    return {f"{name}_n": n, f"{name}_mean_distance": y / n if n else None,
            f"{name}_pearson": float(np.clip((n * xy - x * y) / np.sqrt(vx * vy), -1, 1))
            if n > 1 and vx > 1e-14 and vy > 1e-14 else None}


def evaluate(points, predictions, ids, owned):
    ranked, rank, assignments = pool_matches(points, predictions)
    assignment = np.empty_like(assignments)
    assignment[:, rank] = assignments
    positions = np.argsort(rank)
    spacing = point_spacing(points)
    rows, heads, distances = strict_edges(points, predictions[:, :2], spacing)
    scores = predictions[:, 2]
    bins = np.searchsorted(BINS, scores, side="left") - 1
    metrics = []
    for delta, observed in zip(DELTAS, assignment, strict=True):
        take = distances < delta
        r, h, dist = rows[take], heads[take], distances[take]
        graph = csr_matrix((np.ones(len(r), dtype=np.int8), (r, h)), shape=(len(scores), len(points)))
        oracle = maximum_bipartite_matching(graph, perm_type="column")
        if (oracle >= 0).sum() < (observed >= 0).sum():
            raise ValueError("maximum cardinality below original matching")
        stats = dict(gt=len(points), candidates=len(scores), nonowned_candidates=int((~owned).sum()))
        for mode, assigned in (("original", observed), ("oracle", oracle)):
            labels = fp_kind(assigned, r, h, dist, ids[:, 0], len(points))
            counts = np.bincount(labels, minlength=4)
            stats.update({f"{mode}_{kind}": int(count) for kind, count in zip(KINDS, counts, strict=True)})
            across = np.bincount(labels + 4 * (bins + 4 * owned.astype(np.int8)), minlength=32)
            for ownership in (0, 1):
                for b in range(4):
                    for label, kind in enumerate(KINDS):
                        stats[f"{mode}_own{ownership}_bin{b}_{kind}"] = int(across[label + 4 * (b + 4 * ownership)])
        nearest = np.full(len(scores), np.inf)
        np.minimum.at(nearest, r, dist)
        matched = observed >= 0
        target = observed[matched]
        assigned_dist = np.linalg.norm(predictions[matched, :2] - points[target], axis=1) / spacing[target]
        for name, values in (("nearest", moments(scores, nearest)),
                             ("assigned", moments(scores[matched], assigned_dist))):
            stats.update({f"{name}_{key}": value for key, value in values.items()})
        metrics.append(stats)
    return Evaluation(ranked, positions, assignment, metrics)


def common_pool(points, before, after, a, b):
    """Keep the earlier native row order independently of score ties."""
    result = {}
    for name in COMBINATIONS:
        xy = before[a, :2] if name[0] == "E" else after[b, :2]
        scores = before[a, 2] if name[1] == "E" else after[b, 2]
        result[name] = pool_matches(points, np.column_stack((xy, scores)))[0]
    return result


def memberships(before, after, outside_before, outside_after, owned_pool):
    """Categorize endpoint-only IDs and identify the stable pool intersection."""
    ca, ka, oa = before
    cb, kb, ob = after
    pa = oa & (ca[:, 2] > .30) if owned_pool else np.ones(len(ka), dtype=bool)
    pb = ob & (cb[:, 2] > .30) if owned_pool else np.ones(len(kb), dtype=bool)
    ra, rb = np.flatnonzero(pa), np.flatnonzero(pb)
    _, a, b = np.intersect1d(ka[ra], kb[rb], assume_unique=True, return_indices=True)
    order = np.argsort(a)
    a, b = a[order], b[order]
    report = {"before_candidates": len(ra), "after_candidates": len(rb), "common_candidates": len(a)}
    for direction, own_idx, missing_index, old_keys, other_keys, other_xy, other_own, outside in (
        ("entered", rb, b, kb, ka, ca, oa, outside_before),
        ("exited", ra, a, ka, kb, cb, ob, outside_after),
    ):
        exclusive = old_keys[np.delete(own_idx, missing_index)]
        _, e, other = np.intersect1d(exclusive, other_keys, assume_unique=True, return_indices=True)
        unavailable = np.delete(exclusive, e)
        frame = np.isin(unavailable, outside)
        score_before = other_xy[other, 2] <= .30
        ownership_before = ~other_own[other]
        report.update({f"{direction}_{key}": value for key, value in {
            "total": len(exclusive), "raw_floor": int((~frame).sum()), "frame_boundary": int(frame.sum()),
            "count_score_only": int((score_before & ~ownership_before).sum()),
            "ownership_only": int((~score_before & ownership_before).sum()),
            "count_score_and_ownership": int((score_before & ownership_before).sum()),
        }.items()})
        classified = sum(value for key, value in report.items() if key.startswith(direction) and not key.endswith("_total"))
        if classified != len(exclusive):
            raise ValueError("unclassified threshold or ownership change")
    return ra, rb, a, b, report


def transition(points, before, after, left, right, a, b, membership):
    spacing = point_spacing(points)
    for index, (match_a, match_b) in enumerate(zip(left.assignments, right.assignments, strict=True)):
        hits_a = match_a >= 0
        hits_b = match_b >= 0
        ga, gb = match_a[a], match_b[b]
        retained = np.intersect1d(match_a[hits_a], match_b[hits_b], assume_unique=True)
        same = (ga == gb) & (ga >= 0)
        ga_matched, gb_matched = ga >= 0, gb >= 0
        target = ga[same]
        ca, cb = before[a[same]], after[b[same]]
        earlier_distance = np.linalg.norm(ca[:, :2] - points[target], axis=1) / spacing[target]
        later_distance = np.linalg.norm(cb[:, :2] - points[target], axis=1) / spacing[target]
        change = later_distance - earlier_distance
        tp_switch = int((ga_matched & gb_matched & ~same).sum())
        recovered, lost = int(hits_b.sum()) - len(retained), int(hits_a.sum()) - len(retained)
        values = dict(membership, gt=len(points), gt_retained=len(retained), gt_recovered=recovered,
                      gt_lost=lost, gt_still_missed=len(points) - len(retained) - recovered - lost,
                      gt_net=recovered - lost, tp_tp_same_gt=int(same.sum()), tp_tp_switch_gt=tp_switch,
                      tp_fp=int((ga_matched & ~gb_matched).sum()), fp_tp=int((~ga_matched & gb_matched).sum()),
                      fp_fp=int((~ga_matched & ~gb_matched).sum()),
                      entered_tp=int(hits_b.sum() - gb_matched.sum()),
                      exited_tp=int(hits_a.sum() - ga_matched.sum()),
                      pair_distance_better=int((change < 0).sum()), pair_distance_worse=int((change > 0).sum()),
                      pair_distance_delta_sum=float(change.sum()), pair_score_delta_sum=float((cb[:, 2] - ca[:, 2]).sum()),
                      pair_rank_delta_sum=int((right.positions[b[same]] - left.positions[a[same]]).sum()))
        for mode in ("original", "oracle"):
            for kind in KINDS:
                key = f"{mode}_{kind}"
                values[f"delta_{key}"] = right.rows[index][key] - left.rows[index][key]
        yield values


def pooled(ranked):
    values = pooled_point_nap([r.scores for r in ranked], [r.matched for r in ranked], sum(r.gt for r in ranked))
    return np.asarray(list(values["ap_by_delta"].values()) + [values["nap"]], dtype=float)


def bootstrap_ap(ranked, samples):
    """Compute exact tie-aware pooled AP using only global ranks of TPs."""
    unique = np.unique(np.concatenate([r.scores for r in ranked]))
    n_bins = len(unique)
    occurrences, true_positive = [], []
    for row in ranked:
        bins = n_bins - 1 - np.searchsorted(unique, row.scores)
        counts = np.bincount(bins, minlength=n_bins)
        starts = np.cumsum(counts) - counts
        local = np.arange(1, len(bins) + 1) - starts[bins]
        true_positive.append([(bins[used], local[used]) for used in row.matched])
        occurrences.append(counts)
    occurrences = np.asarray(occurrences)
    heads = np.asarray([r.gt for r in ranked])
    result = np.zeros((len(samples), len(DELTAS) + 1))
    for draw, sample in enumerate(samples):
        counts = occurrences[sample]
        distinct_gt = int(heads[sample].sum())
        if not distinct_gt:
            result[draw] = np.nan
            continue
        prefix = np.cumsum(counts, axis=0) - counts
        totals = counts.sum(axis=0)
        higher = np.cumsum(totals) - totals
        starts = prefix + higher
        ranks_by_delta = [[] for _ in DELTAS]
        for position, image in enumerate(sample):
            for tier, (bins, local) in enumerate(true_positive[image]):
                ranks_by_delta[tier].append(starts[position, bins] + local)
        for tier, groups in enumerate(ranks_by_delta):
            if groups:
                tp_ranks = np.sort(np.concatenate(groups))
                precisions = np.arange(1, len(tp_ranks) + 1) / tp_ranks
                result[draw, tier] = np.maximum.accumulate(precisions[::-1]).sum() / distinct_gt
        result[draw, -1] = result[draw, :-1].mean()
    return result
