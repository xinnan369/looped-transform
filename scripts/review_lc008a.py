"""Derive the two LC-008A review follow-ups from the fixed replay only."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.metrics import point_spacing
from scripts.archive_lc008a import GROUPS, POOLS, image_inputs, select_pool, strict_edges
from scripts.lc008a_geometry import feasible_matches
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import CASES, STAGES


def same_cell(points, candidates, ids, boxes, region, spacing):
    rows, heads, _ = strict_edges(points, candidates[:, :2], spacing)
    tile_ids = ids[rows, 0]
    targets = points[heads]
    bounds = region[tile_ids]
    in_region = ((targets >= bounds[:, :2]) & (targets < bounds[:, 2:])).all(axis=1)
    offsets = targets - boxes[tile_ids, :2]
    in_cell = (np.floor(offsets / 4) == ids[rows][:, [2, 1]]).all(axis=1)
    # Distinguish ideal sigmoid interiors from tolerance-based cross-cell edges.
    feasible = in_region & in_cell & ((offsets % 4) != 0).all(axis=1)
    local_rows, local_heads = rows[feasible], heads[feasible]
    gt_degree = np.bincount(local_heads, minlength=len(points))
    candidate_degree = np.bincount(local_rows, minlength=len(candidates))
    head_tiles, tile_degrees = np.unique(np.column_stack((local_heads, tile_ids[feasible])),
                                        axis=0, return_counts=True)
    gt_tile_count = np.bincount(head_tiles[:, 0], minlength=len(points))
    return dict(gt=len(points), candidates=len(candidates), tolerance_edges=len(rows),
                strict_same_cell_edges=len(local_rows), gt_eligible=int((gt_degree > 0).sum()),
                gt_with_multiple_slots=int((gt_degree > 1).sum()),
                gt_with_two_slots_in_one_tile=len(np.unique(head_tiles[tile_degrees > 1, 0])),
                gt_with_slots_in_multiple_tiles=int((gt_tile_count > 1).sum()),
                slots_with_multiple_gt=int((candidate_degree > 1).sum()),
                upper_bound_tp=feasible_matches(len(candidates), len(points), local_rows, local_heads))


def persistence(before, after):
    def keys(ids):
        tile, row, col, slot = ids.T
        return (((tile * 128 + row) * 128 + col) * 2 + slot)

    before_xy, before_ids = before
    after_xy, after_ids = after
    _, a, b = np.intersect1d(keys(before_ids), keys(after_ids), assume_unique=True, return_indices=True)
    changed = after_xy[b] - before_xy[a]
    return np.column_stack((changed, np.linalg.norm(changed[:, :2], axis=1)))


def stats(changes):
    if not len(changes):
        return dict(survivors=0)
    columns = ("delta_x_px", "delta_y_px", "delta_score", "displacement_px")
    quantiles = np.quantile(changes, (0, .05, .25, .5, .75, .95, 1), axis=0)
    return dict(survivors=len(changes), positive_score=int((changes[:, 2] > 0).sum()),
                negative_score=int((changes[:, 2] < 0).sum()), zero_displacement=int((changes[:, 3] == 0).sum()),
                distributions={name: dict(mean=float(changes[:, i].mean()),
                                          quantiles=quantiles[:, i].tolist())
                               for i, name in enumerate(columns)})


def analyze_case(case, source, parity):
    per_image = []
    pooled_cells, pooled_changes = defaultdict(Counter), defaultdict(list)
    for spec in parity["files"]:
        sample = image_inputs(source / case, spec)
        points = sample["points"]
        boxes, ownership = sample["tile_bounds"], sample["ownership_bounds"]
        spacing = point_spacing(points)
        group = spec["density_group"]
        detail = dict(image_id=spec["image_id"], density_group=group, competition={}, persistence={})
        previous = {}
        for stage in STAGES:
            candidates, ids, owned = (sample[f"{stage}_{key}"] for key in ("xy_score", "ids", "owned"))
            detail["competition"][stage] = {}
            for pool in POOLS:
                selected = select_pool(candidates, owned, pool)
                current = (candidates[selected], ids[selected])
                region = ownership if pool == "owned" else boxes
                counts = same_cell(points, *current, boxes, region, spacing)
                detail["competition"][stage][pool] = counts
                for g in ("all", group):
                    pooled_cells[stage, pool, g].update(counts)
                if pool in previous:
                    before, old = previous[pool]
                    change = persistence(old, current)
                    key = f"{before}_to_{stage}"
                    detail["persistence"].setdefault(key, {})[pool] = stats(change)
                    for g in ("all", group):
                        pooled_changes[key, pool, g].append(change)
                previous[pool] = stage, current
        per_image.append(detail)
    return dict(competition=[
        dict(stage=stage, pool=pool, group=group, **pooled_cells[stage, pool, group])
        for stage in STAGES for pool in POOLS for group in GROUPS],
        persistence=[
            dict(before=before, after=after, pool=pool, group=group,
                 **stats(np.concatenate(pooled_changes[f"{before}_to_{after}", pool, group])))
            for before, after in zip(STAGES, STAGES[1:]) for pool in POOLS for group in GROUPS],
        per_image=per_image)


def pack_curves(source, output):
    """Preserve each PR curve exactly with ranked scores and per-rank TP bits."""
    index = read_json(source / "index.json")
    summary = read_json(source / "summary.json")
    packed = {}
    for case in CASES:
        for stage in STAGES:
            for group in GROUPS:
                for pool in POOLS:
                    name = f"{case}-{stage}-{group}-{pool}"
                    filename = f"{name}-pr.npz"
                    meta = index["files"][filename]
                    require_file(source / filename, meta["sha256"], meta["bytes"])
                    gt = summary[case][stage][group][pool]["counts"]["gt"]
                    with np.load(source / filename, allow_pickle=False) as curve:
                        scores = curve["scores"].astype(np.float32)
                        if not np.array_equal(scores, curve["scores"]):
                            raise ValueError(f"score conversion would change {name}")
                        tp = curve["cumulative_tp"]
                        events = np.diff(tp, axis=1, prepend=0)
                        if not np.all((events == 0) | (events == 1)):
                            raise ValueError(f"invalid TP events for {name}")
                        bits = np.packbits(events, axis=1)
                        restored = np.cumsum(np.unpackbits(bits, axis=1, count=len(scores)), axis=1)
                        if (not np.array_equal(restored, tp)
                                or not np.array_equal(restored / np.arange(1, len(scores) + 1), curve["precision"])
                                or not np.array_equal(restored / gt, curve["recall"])):
                            raise ValueError(f"packed curve does not round-trip for {name}")
                    packed[f"{name}_scores"] = scores
                    packed[f"{name}_tp_bits"] = bits
                    packed[f"{name}_gt"] = np.asarray(gt)
    with output.open("xb") as stream:
        np.savez_compressed(stream, **packed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--analysis", type=Path)
    parser.add_argument("--pr-output", type=Path)
    args = parser.parse_args()
    if (args.analysis is None) != (args.pr_output is None):
        parser.error("--analysis and --pr-output must be supplied together")
    progress_path = args.source / "progress.json"
    progress = read_json(progress_path)
    if progress["status"] != "completed" or set(progress["completed"]) != set(CASES):
        raise ValueError("all three replay cases must have passed parity")
    models = {}
    for case in CASES:
        path = args.source / case / "parity.json"
        require_file(path, progress["completed"][case])
        parity = read_json(path)
        if parity["parity"] != "pass" or parity["case"] != case:
            raise ValueError(f"invalid replay evidence for {case}")
        models[case] = analyze_case(case, args.source, parity)
    write_json(args.output, dict(source_progress_sha256=file_sha(progress_path),
                                quantile_probabilities=[0, .05, .25, .5, .75, .95, 1], models=models))
    if args.analysis is not None:
        pack_curves(args.analysis, args.pr_output)


if __name__ == "__main__":
    main()
