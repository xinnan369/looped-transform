"""Compare sealed LC-009B final raw AP against the retained native ledgers."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

import numpy as np

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.metrics import point_spacing
from scripts.archive_lc008a import image_inputs, strict_edges
from scripts.archive_lc008b2 import TIERS, stage_arrays
from scripts.archive_lc008d import draw_indices, intervals
from scripts.lc008a2_metrics import DELTAS, KINDS, bootstrap_ap, fp_kind, pooled, pool_matches
from scripts.run_lc007a import write_csv
from scripts.run_lc008c import historical_candidate_files


GROUPS = ("all", "low", "mid", "high")


def classify(points, prediction, ids, order, matches):
    rows, heads, distances = strict_edges(points, prediction[:, :2], point_spacing(points))
    assignments = np.empty_like(matches)
    assignments[:, order] = matches
    for delta, assigned in zip(DELTAS, assignments, strict=True):
        keep = distances < delta
        labels = fp_kind(assigned, rows[keep], heads[keep], distances[keep], ids[:,0], len(points))
        counts = dict(zip(KINDS, map(int, np.bincount(labels, minlength=4)), strict=True))
        yield float(delta), counts | dict(candidates=len(prediction), gt=len(points), fn=len(points)-counts["tp"])


def reduce_ledger(path, files, labels, samples, ground_truth, *, candidate=False):
    ranks = []
    counts = defaultdict(Counter)
    for item in files:
        image = item["image_id"]
        data = image_inputs(path, item)
        label = labels[image]
        points = data["points"]
        if item["density_group"] != label["density_group"] or len(points) != label["gt"]:
            raise ValueError(f"reference image stratum or GT count differs for {image}")
        if candidate:
            ground_truth[image] = points
        elif not np.array_equal(points, ground_truth[image]):
            raise ValueError(f"ground truth differs for {image}")
        prediction, ids, owned = stage_arrays(data, "final")
        raw_rank, raw_order, raw_assigned = pool_matches(points, prediction)
        ranks.append((label["density_group"], raw_rank))
        active = owned & (prediction[:,2] > .30)
        _, owned_order, owned_assigned = pool_matches(points, prediction[active])
        for pool, values, positions, order, assigned in (
            ("raw", prediction, ids, raw_order, raw_assigned),
            ("owned", prediction[active], ids[active], owned_order, owned_assigned),
        ):
            for delta, fields in classify(points, values, positions, order, assigned):
                for group in ("all", label["density_group"]):
                    counts[group, pool, delta].update(fields)
    result = {}
    for group in GROUPS:
        subset = [rank for label, rank in ranks if group in ("all", label)]
        full = bootstrap_ap(subset, samples[group])
        if not np.allclose(full[0], pooled(subset), rtol=0, atol=1e-12):
            raise ValueError(f"bootstrap AP parity failed for {group}")
        result[group] = full
    return result, counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("plan", "ledger", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_bytes())
    index = args.ledger / "images.jsonl"
    seal = json.loads((args.ledger/"progress.json").read_bytes())
    if (seal["status"], seal["collected_images"], seal["ema_step"]) != ("complete", 40, 7200):
        raise ValueError("sealed PRS E40 ledger required")
    if seal["image_index"] != {"sha256":file_sha(index), "bytes":index.stat().st_size}:
        raise ValueError("PRS image index differs from its seal")
    files = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    order = [entry["image_id"] for entry in files]
    if order != seal["ordered_image_ids"] or len(set(order)) != 40 or sum(entry["gt"] for entry in files) != 4295:
        raise ValueError("sealed PRS validation cohort differs")
    labels = {entry["image_id"]:entry for entry in files}
    sizes = {group:sum(group in ("all", entry["density_group"]) for entry in files) for group in GROUPS}
    samples = {group:draw_indices(sizes[group]) for group in GROUPS}
    ground_truth = {}
    candidate, counts = reduce_ledger(args.ledger, files, labels, samples, ground_truth, candidate=True)
    args.output.mkdir()
    rows, missing = [], {}
    count_tables = {"HQR-PRS": counts}
    for name, spec in plan["references"].items():
        try:
            directory, historical = historical_candidate_files(spec, order)
            reference, count_tables[name] = reduce_ledger(directory, historical, labels, samples, ground_truth)
        except (OSError, ValueError, KeyError) as error:
            missing[name] = f"{type(error).__name__}: {error}"
            continue
        for group in GROUPS:
            a, b = candidate[group], reference[group]
            for delta, x, y, delta_ci in zip(TIERS, a[0], b[0], intervals(a-b), strict=True):
                rows.append(dict(reference=name, density_group=group, images=sizes[group], delta=delta,
                                 prs_ap=float(x), reference_ap=float(y)) | delta_ci)
        print(f"Final raw AP comparisons completed for {name}", flush=True)
    write_csv(args.output/"e40_final_ap_comparisons.csv", rows)
    write_csv(args.output/"e40_final_fp_comparisons.csv", [
        dict(model=model, density_group=group, pool=pool, delta=delta) | dict(fields)
        for model, table in count_tables.items() for (group, pool, delta), fields in table.items()
    ])
    write_json(args.output/"e40_final_ap_comparisons_metadata.json",
               dict(seed=2000, draws=2000, unit="paired validation image cluster",
                    prs_index_sha256=seal["image_index"]["sha256"], unavailable=missing))


if __name__ == "__main__":
    main()
