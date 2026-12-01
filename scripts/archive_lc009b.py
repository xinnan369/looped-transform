"""Archive the HQR-PRS attempt and apply its frozen joint gate."""

import argparse
from collections import Counter, defaultdict
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean

import numpy as np

from loopcrowd.metrics import NAP_THRESHOLDS, image_matches, point_spacing
from loopcrowd.prs import PRS_LOSS_FIELDS, SORT_WEIGHT, TIERS
from scripts.archive_lc008a import image_inputs
from scripts.archive_lc008f import native_diagnostic
from scripts.archive_lc009a import archive, hqr_decision
from scripts.run_lc007a import write_csv
from scripts.run_lc008a import read_csv
from scripts.run_lc008c import historical_candidate_files
from scripts.run_lc009b import ARM, CASE, FREEZE, SCREEN, authorize, hqr_record


def objective_drift(rows, field, rules):
    losses = {int(row["epoch"]): float(row[field]) for row in rows}
    before, after = (mean(losses[e] for e in rules[key]) for key in ("loss_reference_epochs", "analysis_epochs"))
    return dict(reference=before, late=after, relative_change=(after-before)/before if before else None)


def prs_decision(training, metrics, historical, rules):
    result = hqr_decision(training, metrics, historical, rules)
    reference = result["controls"]["HQR"]
    if any(not isclose(reference[key], rules[f"hqr_{key}_max"], rel_tol=0, abs_tol=1e-12)
           for key in ("mae", "rmse")):
        raise ValueError("frozen HQR counting endpoints differ")
    candidate = result["candidate"]
    result["checks"].update(mae=candidate["mae"] <= rules["hqr_mae_max"],
                            rmse=candidate["rmse"] <= rules["hqr_rmse_max"])
    result["decision"] = "pass" if all(result["checks"].values()) else "fail"
    result["hqr_total_final_objective"] = result.pop("total_final_objective")
    result["prs_total_final_objective"] = objective_drift(training, "prs_total_final_loss", rules)
    result["original_final_objective"] = objective_drift(training, "final_loss", rules)
    return result


def prs_evidence(history, rows):
    for recorded, row in zip(history, rows, strict=True):
        parts = {key: recorded[key] for key in PRS_LOSS_FIELDS}
        positive = parts["prs_positive_slots"]
        pairs, weight = parts["prs_eligible_pairs"], parts["prs_pair_weight"]
        fractions = [parts[f"prs_{label}_fraction"] for label in ("ordered", "inverted", "tied")]
        if (not all(isfinite(v) for v in parts.values())
                or not isclose(recorded["hqr_total_final_loss"] + SORT_WEIGHT*parts["prs_sort_loss"],
                               parts["prs_total_final_loss"], rel_tol=1e-5, abs_tol=1e-6)
                or not isclose(positive, sum(parts[f"prs_tier_{tier}"] for tier in range(TIERS)), abs_tol=.001)
                or not isclose(positive, recorded["hqr_positive_slots"], abs_tol=.001)
                or parts["prs_sort_loss"] < 0 or pairs < 0 or not .1*pairs-.01 <= weight <= pairs+.01
                or (pairs == 0 and (weight != 0 or parts["prs_sort_loss"] != 0 or any(fractions)))
                or not all(0 <= value <= 1.00001 for value in fractions) or sum(fractions) > 1.00001):
            raise ValueError("PRS training statistics or loss decomposition differ")
        row.update(parts)


def matched_tp_rows(data, label):
    points = data["points"]
    predictions = data["final_xy_score"]
    owned = data["final_owned"]
    spacing = point_spacing(points)
    rank, matches = image_matches(points, predictions, NAP_THRESHOLDS)
    for delta, assigned in zip(NAP_THRESHOLDS, matches, strict=True):
        hit = assigned >= 0
        xy = predictions[rank[hit], :2]
        distance = np.linalg.norm(xy - points[assigned[hit]], axis=1) / spacing[assigned[hit]]
        scores = predictions[rank[hit], 2]
        owned_hit = owned[rank[hit]]
        bins = np.searchsorted(NAP_THRESHOLDS, distance, side="right")
        for tier in range(len(NAP_THRESHOLDS)):
            mask = bins == tier
            x, y = scores[mask], distance[mask]
            yield label | dict(delta=delta, distance_upper=NAP_THRESHOLDS[tier], tp=len(x),
                               score_sum=float(x.sum()), distance_sum=float(y.sum()),
                               score_square_sum=float(x @ x), distance_square_sum=float(y @ y),
                               score_distance_sum=float(x @ y), owned_tp=int(owned_hit[mask].sum()),
                               owned_above_cutoff=int((owned_hit[mask] & (x > .30)).sum()))


def summarize_matched_tp(rows):
    stats = defaultdict(Counter)
    for row in rows:
        numeric = {key: value for key, value in row.items() if key not in (
            "model", "image_id", "density_group", "delta", "distance_upper")}
        for group in ("all", row["density_group"]):
            stats[row["model"], group, row["delta"], row["distance_upper"]].update(numeric)
    for (model, group, delta, distance_upper), totals in stats.items():
        n, x, y = (totals[key] for key in ("tp", "score_sum", "distance_sum"))
        vx = n*totals["score_square_sum"] - x*x
        vy = n*totals["distance_square_sum"] - y*y
        correlation = ((n*totals["score_distance_sum"] - x*y) / sqrt(vx*vy)
                       if vx > 1e-14 and vy > 1e-14 else None)
        yield dict(model=model, density_group=group, delta=delta, distance_upper=distance_upper,
                   **totals, mean_score=x/n if n else None, mean_distance=y/n if n else None,
                   score_distance_pearson=correlation,
                   owned_above_cutoff_fraction=totals["owned_above_cutoff"]/totals["owned_tp"]
                   if totals["owned_tp"] else None)


def diagnostic(path, files, history, official, plan, manifest, output, **options):
    missing = native_diagnostic(path, files, history, official, plan, manifest, output,
                                per_image_metrics=True, **options)
    sources = {options["candidate"]: (path, files)}
    order = [row["image_id"] for row in files]
    for name, spec in plan["references"].items():
        if name not in missing:
            sources[name] = historical_candidate_files(spec, order)
    groups = {row["image_id"]: row["density_group"] for row in files}
    rows = []
    for name, (directory, items) in sources.items():
        for item in items:
            image = item["image_id"]
            rows.extend(matched_tp_rows(image_inputs(directory, item),
                                       dict(model=name, image_id=image, density_group=groups[image])))
    write_csv(output / "e40_final_raw_matched_tp_by_distance.csv", rows)
    write_csv(output / "e40_final_raw_matched_tp_groups.csv", list(summarize_matched_tp(rows)))
    return missing


def extra_references():
    tables = {"HQR": {name: read_csv(hqr_record(f"{name}.csv")) for name in ("training", "metrics")}}
    return tables, (hqr_record("e40_nested_oracle.csv"),)


def close_out(root, manifest, output):
    return archive(root, manifest, output, plan_path=SCREEN, freeze_path=FREEZE, arm=ARM, case_label=CASE,
                   bind_owner=authorize, decide=prs_decision, add_telemetry=prs_evidence,
                   extra_references=extra_references, diagnostic=diagnostic, candidate="HQR-PRS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run-root", "manifest", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if not close_out(args.run_root, args.manifest, args.output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
