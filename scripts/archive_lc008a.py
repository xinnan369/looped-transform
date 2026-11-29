"""Analyze completed LC-008A exports without loading a model or opening CUDA."""

import argparse
from collections import Counter
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.metrics import NAP_THRESHOLDS, count_metrics, image_matches, point_spacing, pooled_point_nap
from scripts.lc008a_geometry import cell_capacity, feasible_matches
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import CASES, COUNT, FLOOR, SCREEN, STAGES

DELTA = .50
BINS = (.05, .30, .50, .75, 1.)
POOLS = ("raw", "owned")
GROUPS = ("all", "low", "mid", "high")


def select_pool(candidates, owned, pool):
    if pool == "raw":
        return np.ones(len(candidates), dtype=bool)
    if pool == "owned":
        return owned & (candidates[:, 2] > COUNT)
    raise ValueError(f"unknown candidate pool {pool}")


def strict_edges(points, xy, normalizers):
    """Construct the original matcher eligibility graph at the fixed final delta."""
    rows, heads, distances = [], [], []
    for head, candidates in enumerate(cKDTree(xy).query_ball_point(points, DELTA * normalizers)):
        ratios = np.linalg.norm(points[head] - xy[candidates], axis=1) / normalizers[head]
        inside = ratios < DELTA
        rows.extend(np.asarray(candidates, dtype=int)[inside])
        heads.extend(np.full(int(inside.sum()), head, dtype=int))
        distances.extend(ratios[inside])
    return np.asarray(rows, dtype=int), np.asarray(heads, dtype=int), np.asarray(distances)


def seam_mask(xy, boxes):
    """Mark positions within four native pixels of an interior ownership edge."""
    seam = np.zeros(len(xy), dtype=bool)
    right, bottom = boxes[:, 2:].max(axis=0)
    x, y = xy.T
    for left, top, r, b in boxes:
        for edge in (left, r):
            if 0 < edge < right:
                seam |= (np.abs(x - edge) <= 4) & (y >= top) & (y < b)
        for edge in (top, b):
            if 0 < edge < bottom:
                seam |= (np.abs(y - edge) <= 4) & (x >= left) & (x < r)
    return seam


def attribute(points, candidates, ids, owned, boxes, ownership, pool):
    selected = np.flatnonzero(select_pool(candidates, owned, pool))
    order, gt = image_matches(points, candidates[selected], NAP_THRESHOLDS)
    ranked = selected[order]
    xy, scores = candidates[ranked, :2], candidates[ranked, 2]
    keys = ids[ranked]
    last = gt[-1]
    hits = last >= 0
    by_gt = {int(head): rank for rank, head in enumerate(last) if head >= 0}
    normalizers = point_spacing(points)
    rows, heads, distances = strict_edges(points, xy, normalizers)
    nearest = np.full(len(ranked), np.inf)
    np.minimum.at(nearest, rows, distances)
    fp = np.full(len(ranked), "background", dtype="<U24")
    fp[hits] = "tp"
    fp[(~hits) & np.isfinite(nearest)] = "unassigned"
    # Choose the closest eligible matched GT. Equal distances use original GT row ID.
    linked = {}
    for row, head, distance in zip(rows, heads, distances, strict=True):
        if not hits[row] and head in by_gt:
            pair = (distance, head)
            if row not in linked or pair < linked[row]:
                linked[row] = pair
    for row, (_, head) in linked.items():
        fp[row] = "duplicate_same_tile" if keys[row, 0] == keys[by_gt[head], 0] else "duplicate_cross_tile"
    if np.any(fp == "unassigned"):
        raise ValueError("greedy matching left an eligible GT free")
    assigned_xy = points[last[hits]]
    assigned_distance = np.linalg.norm(xy[hits] - assigned_xy, axis=1) / normalizers[last[hits]]
    hit_keys = keys[hits]
    ideal_xy_cell = np.floor((assigned_xy - boxes[hit_keys[:, 0], :2]) / 4).astype(int)
    cross_cell = int((ideal_xy_cell != hit_keys[:, [2, 1]]).any(axis=1).sum())
    seam = seam_mask(xy, ownership)
    # Float32 decode followed by float64 promotion preserves the actual score bit pattern.
    bins = np.searchsorted(BINS, scores, side="left") - 1
    if np.any((bins < 0) | (bins >= len(BINS) - 1)):
        raise ValueError("candidate outside frozen score bins")
    composition = Counter((int(bucket), str(label), bool(own), bool(edge))
                          for bucket, label, own, edge in zip(bins, fp, owned[ranked], seam, strict=True))
    best = feasible_matches(len(ranked), len(points), rows, heads)
    rank_distance = np.where(np.isfinite(nearest), nearest, np.nan)
    return dict(scores=scores, gt_ids=gt, by_gt=by_gt, keys=keys, ranked=ranked,
                nearest_distance=rank_distance, assigned_distance=assigned_distance,
                counts=dict(candidates=len(ranked), gt=len(points), tp=int(hits.sum()), fp=int((~hits).sum()),
                            fn=len(points) - int(hits.sum()), cross_cell_tp=cross_cell,
                            eligible_gt=len(set(heads)), oracle_tp=best,
                            ambiguous_candidates=int((np.bincount(rows, minlength=len(ranked)) > 1).sum()),
                            competing_gt=int((np.bincount(heads, minlength=len(points)) > 1).sum())),
                composition=composition)


def transitions(before, after, raw_before, raw_after, outside_before, outside_after):
    a, b = ({tuple(row) for row in x["keys"]} for x in (before, after))
    left, right = ({gt: tuple(x["keys"][rank]) for gt, rank in x["by_gt"].items()} for x in (before, after))
    common = left.keys() & right.keys()
    born, died = raw_after - raw_before, raw_before - raw_after
    return dict(raw_birth=len(born), raw_death=len(died),
                raw_birth_from_out_of_frame=len(born & outside_before),
                raw_death_to_out_of_frame=len(died & outside_after),
                raw_birth_at_score_floor=len(born - outside_before),
                raw_death_at_score_floor=len(died - outside_after),
                pool_entries_from_existing_raw=len((b - a) & raw_before),
                pool_exits_to_existing_raw=len((a - b) & raw_after),
                pool_birth=len((b - a) - raw_before), pool_death=len((a - b) - raw_after),
                pool_survival=len(a & b),
                gt_recovered=sorted(right.keys() - left.keys()), gt_lost=sorted(left.keys() - right.keys()),
                gt_unmatched_both=sorted(set(range(before["counts"]["gt"])) - left.keys() - right.keys()),
                gt_same_id=sorted(gt for gt in common if left[gt] == right[gt]),
                gt_switched_id=sorted(gt for gt in common if left[gt] != right[gt]),
                before_gt_candidate=[[gt, *map(int, left[gt])] for gt in sorted(left)],
                after_gt_candidate=[[gt, *map(int, right[gt])] for gt in sorted(right)])


def pearson(x, y):
    good = np.isfinite(y)
    a, b = x[good], y[good]
    value = float(np.corrcoef(a, b)[0, 1]) if len(a) > 1 and np.ptp(a) and np.ptp(b) else None
    return dict(n=len(a), missing=int((~good).sum()), mean_distance=float(b.mean()) if len(b) else None,
                pearson=value)


def pool_stats(stats):
    scores = [row["scores"] for row in stats]
    assigned = [row["gt_ids"] >= 0 for row in stats]
    counts = Counter()
    comp = Counter()
    for row in stats:
        counts.update(row["counts"])
        comp.update(row["composition"])
    total_gt = counts["gt"]
    result = pooled_point_nap(scores, assigned, total_gt)
    order = np.argsort(-np.concatenate(scores), kind="stable")
    hits = np.concatenate(assigned, axis=1)[:, order]
    att_scores = np.concatenate(scores)[order]
    cumulative = np.cumsum(hits, axis=1)
    precision = cumulative / np.arange(1, len(order) + 1)
    recall = cumulative / total_gt if total_gt else np.zeros_like(precision)
    geometry_bound = counts["oracle_tp"] / total_gt if total_gt else None
    summary = result | dict(counts=dict(counts), precision_delta_50=counts["tp"] / counts["candidates"]
                             if counts["candidates"] else None,
                             recall_delta_50=counts["tp"] / total_gt if total_gt else None,
                             oracle_recall_and_ideal_ap_upper_bound_delta_50=geometry_bound,
                             fp_composition=[dict(bin=[BINS[bin_], BINS[bin_ + 1]], label=label, owned=own,
                                                  seam=seam, n=n)
                                             for (bin_, label, own, seam), n in sorted(comp.items())],
                             nearest_eligible_distance=pearson(np.concatenate(scores),
                                                               np.concatenate([r["nearest_distance"] for r in stats])),
                             assigned_distance=pearson(
                                 np.concatenate([r["scores"][r["gt_ids"][-1] >= 0] for r in stats]),
                                 np.concatenate([r["assigned_distance"] for r in stats])))
    return summary, dict(scores=att_scores, cumulative_tp=cumulative, precision=precision, recall=recall)


def bootstrap(cases, *, draws=2000, seed=42):
    order = tuple(cases)
    sizes = {len(case) for case in cases.values()}
    if len(sizes) != 1 or 0 in sizes:
        raise ValueError("bootstrap requires aligned nonempty image clusters")
    n = sizes.pop()
    cluster_draws = np.random.default_rng(seed).integers(n, size=(draws, n))
    results = np.empty((len(order), draws, 2))
    for j, case in enumerate(order):
        rows = cases[case]
        scores = [raw["scores"] for raw, _ in rows]
        matches = [raw["gt_ids"] >= 0 for raw, _ in rows]
        gt = np.asarray([raw["counts"]["gt"] for raw, _ in rows])
        errors = np.asarray([abs(owned["counts"]["candidates"] - raw["counts"]["gt"]) for raw, owned in rows])
        for i, sample in enumerate(cluster_draws):
            # Array positions namespace repeat image instances and preserve between-image score ties.
            ap = pooled_point_nap([scores[k] for k in sample], [matches[k] for k in sample], int(gt[sample].sum()))
            results[j, i] = errors[sample].mean(), ap["nap"]
    pairs = {}
    for a, b in combinations(range(len(order)), 2):
        delta = results[b] - results[a]
        pairs[f"{order[b]} minus {order[a]}"] = {
            metric: dict(zip(("q025", "median", "q975"), np.quantile(delta[:, col], (.025, .5, .975)).tolist()))
            for col, metric in enumerate(("mae", "raw_nap"))
        }
    return dict(seed=seed, draws=draws, image_instances_per_draw=n, paired_intervals=pairs), cluster_draws


def image_inputs(path, file):
    if Path(file["path"]).name != file["path"]:
        raise ValueError("invalid raw artifact path")
    artifact = path / file["path"]
    require_file(artifact, file["sha256"], file["bytes"])
    with np.load(artifact, allow_pickle=False) as data:
        return {key: data[key] for key in data.files}


def analyze_case(case, root, parity, output):
    details, gt_changes, records = [], [], []
    summaries = {stage: {} for stage in STAGES}
    for file in parity["files"]:
        data = image_inputs(root, file)
        points, boxes, own_boxes = (data[key] for key in ("points", "tile_bounds", "ownership_bounds"))
        label = dict(image_id=file["image_id"], density_group=file["density_group"])
        image = dict(label, capacity=cell_capacity(points, boxes, own_boxes), stages={})
        detail = {}
        for stage in STAGES:
            candidates, ids, owned = (data[f"{stage}_{key}"] for key in ("xy_score", "ids", "owned"))
            if (not np.isfinite(candidates).all() or len(np.unique(ids, axis=0)) != len(ids)
                    or np.any(candidates[:, 2] <= FLOOR) or owned.dtype != bool):
                raise ValueError("invalid retained candidate data")
            detail[stage] = {pool: attribute(points, candidates, ids, owned, boxes, own_boxes, pool) for pool in POOLS}
            image["stages"][stage] = {
                pool: item["counts"] | pooled_point_nap([item["scores"]], [item["gt_ids"] >= 0], len(points))
                | dict(fp_composition=[
                    [bucket, reason, own, seam, count]
                    for (bucket, reason, own, seam), count in sorted(item["composition"].items())])
                for pool, item in detail[stage].items()
            }
        for a, b in zip(STAGES, STAGES[1:]):
            raw_before = {tuple(row) for row in detail[a]["raw"]["keys"]}
            raw_after = {tuple(row) for row in detail[b]["raw"]["keys"]}
            outside_before = {tuple(row) for row in data[f"{a}_out_of_frame_ids"]}
            outside_after = {tuple(row) for row in data[f"{b}_out_of_frame_ids"]}
            for pool in POOLS:
                gt_changes.append(dict(label, before=a, after=b, pool=pool,
                                       **transitions(detail[a][pool], detail[b][pool], raw_before, raw_after,
                                                     outside_before, outside_after)))
        details.append((label, detail))
        records.append(image)
    for stage in STAGES:
        for group in GROUPS:
            chosen = [d[stage] for label, d in details if group == "all" or label["density_group"] == group]
            group_info = summaries[stage][group] = {}
            for pool in POOLS:
                group_info[pool], curves = pool_stats([image[pool] for image in chosen])
                np.savez_compressed(output / f"{case}-{stage}-{group}-{pool}-pr.npz", **curves)
            archived = parity["metrics"][stage][group]
            actual = group_info["raw"]
            if (not np.isclose(actual["nap"], archived["local_nap"], rtol=0, atol=1e-12)
                    or any(not np.isclose(ap, archived["ap_by_delta"][delta], rtol=0, atol=1e-12)
                           for delta, ap in actual["ap_by_delta"].items())):
                raise ValueError(f"CPU AP parity failed for {case}/{stage}/{group}")
            for pool in POOLS:
                selected = [image[pool]["counts"] for image in chosen]
                group_info[pool]["fixed_pool_counts"] = count_metrics([s["candidates"] for s in selected],
                                                                      [s["gt"] for s in selected])
            owned = group_info["owned"]
            if (owned["fixed_pool_counts"]["mae"] != archived["mae"]
                    or not np.isclose(owned["fixed_pool_counts"]["rmse"], archived["rmse"], rtol=0, atol=1e-12)
                    or any(owned["counts"][key] != archived[key] for key in ("gt", "tp", "fp", "fn"))
                    or owned["counts"]["candidates"] != archived["predicted"]):
                raise ValueError(f"CPU count parity failed for {case}/{stage}/{group}")
    write_json(output / f"{case}-per-image.json", records)
    write_json(output / f"{case}-transitions.json", gt_changes)
    totals = []
    for before, after in zip(STAGES, STAGES[1:]):
        for pool in POOLS:
            for group in GROUPS:
                aggregate = Counter()
                for item in gt_changes:
                    if (item["before"], item["after"], item["pool"]) != (before, after, pool):
                        continue
                    if group != "all" and item["density_group"] != group:
                        continue
                    aggregate.update({key: len(value) if isinstance(value, list) else value
                                      for key, value in item.items() if key.startswith(("raw_", "pool_", "gt_"))})
                totals.append(dict(before=before, after=after, pool=pool, density_group=group, **aggregate))
    write_json(output / f"{case}-transition-totals.json", totals)
    return summaries, records, [(d["final"]["raw"], d["final"]["owned"]) for _, d in details]


def analyze(source, output, inventory):
    progress = read_json(source / "progress.json")
    if (progress["status"] != "completed" or set(progress["completed"]) != set(CASES)
            or progress["config_sha256"] != file_sha(SCREEN)
            or progress["charged_seconds"] > 180 or progress["successful_updates"] != 0
            or progress["external_download_bytes"] != 0):
        raise ValueError("source lacks a completed and in-scope replay")
    frozen = read_json(inventory)
    if frozen["config_sha256"] != progress["config_sha256"] or frozen["status"] != "cpu_verified":
        raise ValueError("inventory is incompatible with this replay")
    results, final, paired_images = {}, {}, {}
    reference_pairs = None
    output.mkdir()
    for case in CASES:
        case_dir = source / case
        parity_path = case_dir / "parity.json"
        require_file(parity_path, progress["completed"][case])
        parity = read_json(parity_path)
        meta = frozen["cases"][case]
        if (parity["case"] != case or parity["parity"] != "pass"
                or parity["checkpoint_sha256"] != meta["sha256"]
                or parity["model_state_sha256"] != meta["model_state_sha256"]
                or [row["image_id"] for row in parity["files"]] != frozen["ordered_val_ids"]):
            raise ValueError(f"invalid or out-of-order E40 source for {case}")
        pairs = [(row["image_id"], row["density_group"]) for row in parity["files"]]
        if reference_pairs is not None and pairs != reference_pairs:
            raise ValueError("paired image or density order differs")
        reference_pairs = pairs
        results[case], rows, final[case] = analyze_case(case, case_dir, parity, output)
        paired_images[case] = [r["stages"]["final"] for r in rows]
    uncertainty, samples = bootstrap(final)
    np.save(output / "paired-bootstrap-samples.npy", samples, allow_pickle=False)
    write_json(output / "summary.json", results)
    write_json(output / "paired-bootstrap.json", uncertainty)
    write_json(output / "paired-images.json", [
        dict(image_id=image, density_group=group, models={case: paired_images[case][i] for case in CASES})
        for i, (image, group) in enumerate(reference_pairs)])
    write_json(output / "index.json", dict(source_progress_sha256=file_sha(source / "progress.json"),
                                           files={p.name: dict(sha256=file_sha(p), bytes=p.stat().st_size)
                                                  for p in sorted(output.iterdir())}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--inventory", type=Path, default=Path("reports/LC-008A/checkpoint_inventory.json"))
    args = parser.parse_args()
    analyze(args.source, args.output, args.inventory)


if __name__ == "__main__":
    main()
