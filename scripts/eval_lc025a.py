"""Verify one QPC sweep and compare it with archived B80/U80 predictions."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import image_matches, point_spacing
from scripts.archive_lc014a import save_gzip, table
from scripts.archive_lc015b import ledger, measured
from scripts.archive_lc018a import geometry_hits
from scripts.eval_lc021a import subtypes
from scripts.eval_lc022a import evaluate, freeze_eval, verified_official
from scripts.eval_lc024a import METRICS, historical
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc025a import ARMS, B80_ROOT, BASE, CAP, DEST, EPOCHS, FREEZE, MIN_GIB, SOURCE, UPDATES


NAME = "B80+QPC"
CONTRASTS = {f"{NAME}-{ref}": {NAME: 1, ref: -1} for ref in ("B80", "U80")}
BINS = (.05, .10, .20, .31, .40, .60, .80, 1.)
PRIMARY = ("official_mae", "official_rmse", "local_nap")


def confidence(target, datasets, paths, cohort):
    image_rows, bin_rows = [], []
    for arm, folder in paths.items():
        rows, _ = datasets[arm]
        for i, (row, (record, _)) in enumerate(zip(rows, cohort, strict=True), 1):
            with np.load(folder / f"{i:03}.npz", allow_pickle=False) as archive:
                owned = archive["final_xy_score"][archive["final_owned"]]
            gt = np.asarray(record.points).reshape(-1, 2)
            order, gt_match = image_matches(gt, owned, (.50,))
            ranked = owned[order]
            matched = gt_match[0] >= 0
            high = ranked[:, 2] > .31
            need(int((matched & high).sum()) == row["local_tp"], "auxiliary score pass changed fixed-rule TP")
            low = ranked[~high]
            extra = int((matched & ~high).sum())
            fp = ~matched[~high]
            scale = point_spacing(gt)
            half, _ = geometry_hits(gt, low[:, :2], scale, .50)
            one, _ = geometry_hits(gt, low[:, :2], scale, 1.)
            image_rows.append({"arm": arm, "image_id": row["image_id"], "group": row["group"],
                               "owned": len(ranked), "fixed_tp": row["local_tp"], "extra_distinct_gt": extra,
                               "remaining_gt": row["local_fn"] - extra,
                               "low_duplicate_fp": int((fp & half).sum()),
                               "low_near_fp": int((fp & ~half & one).sum()),
                               "low_background_fp": int((fp & ~one).sum())})
            bins = np.searchsorted(BINS[1:], ranked[:, 2], side="left")
            for idx, (lo, hi) in enumerate(zip(BINS[:-1], BINS[1:], strict=True)):
                selected = bins == idx
                bin_rows.append({"arm": arm, "image_id": row["image_id"], "group": row["group"], "lo_open": lo,
                                 "hi_closed": hi, "candidates": int(selected.sum()), "assigned": int((selected & matched).sum())})
    table(target / "confidence_per_image.csv", image_rows)
    table(target / "confidence_bins.csv", bin_rows)
    names = ("owned", "fixed_tp", "extra_distinct_gt", "remaining_gt", "low_duplicate_fp", "low_near_fp", "low_background_fp")
    tables = [{"arm": arm, "group": group, **{k: sum(row[k] for row in image_rows
               if row["arm"] == arm and group in ("all", row["group"])) for k in names}}
              for arm in paths for group in ("all", "low", "mid", "high")]
    table(target / "confidence_summary.csv", tables)
    return [r for r in tables if r["group"] == "all"]


def generate_report(target, rows, models, scores):
    with (target / "paired_bootstrap.csv").open() as stream:
        pairs = {(r["contrast"], r["metric"]): r for r in csv.DictReader(stream) if r["group"] == "all"}
    decisions = {}
    lines = ["# LC-025A · F4-B with training-only QPC", "", "**COMPLETE / READY_FOR_REVIEW**.", "",
             "One fresh B+QPC model completed E80 with 3,040 updates and 23,920 crop exposures. Its architecture, initialization,",
             "data, learning rate, optimizer and inference path followed B80. The added final-only loss weight was .05.",
             "Evaluation used the 182 previously observed official SHA images with >.31 owned count and >.05 raw floor.",
             "B80 and U80 metrics were recomputed from archived predictions with zero additional forwards.", "",
             "| Model | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP | Bias |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, row in rows.items():
        lines.append(f"| {arm} | " + " | ".join(f"{row[key]:.6f}" for key in METRICS) + " |")
    lines.extend(["", "| Model | Predicted | Under / Over / Exact images | TP / FP / FN | Params | Final FLOPs | Midpoint + final FLOPs |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm, row in rows.items():
        counts = " / ".join(str(row[k]) for k in ("undercount_images", "overcount_images", "exact_count_images"))
        matched = " / ".join(str(row[k]) for k in ("local_tp", "local_fp", "local_fn"))
        model = models[arm]
        lines.append(f"| {arm} | {row['predicted_heads']:,} | {counts} | {matched} | {model['parameters']:,} | "
                     f"{model['dense_final_only']:,} | {model['dense_midpoint_final']:,} |")
    lines.extend(["", "FLOPs denote one 512-pixel tile at the specified nominal dense scope.",
                  "", "| Contrast | Δ MAE [95% CI] | Δ RMSE [95% CI] | Δ nAP [95% CI] | Δ bias [95% CI] |",
                  "|---|---:|---:|---:|---:|"])
    for name, effect in CONTRASTS.items():
        _, ref = effect
        improved = {key: (rows[NAME][key] > rows[ref][key] if key == "local_nap" else rows[NAME][key] < rows[ref][key])
                    for key in PRIMARY}
        decisions[ref] = improved | {"joint_gate_pass": all(improved.values())}
        cells = []
        for metric in (*PRIMARY, "official_bias"):
            r = pairs[name, metric]
            cells.append(f"{float(r['estimate']):+.6f} [{float(r['q025']):+.6f}, {float(r['q975']):+.6f}]")
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    lines.append("")
    for ref, gate in decisions.items():
        lines.append(f"- Versus {ref}, the joint point-estimate gate {'passed' if gate['joint_gate_pass'] else 'failed'}.")
    lines.extend(["", "Intervals resample paired images 2,000 times at seed 2000, with pooled AP recomputed each draw.",
                  "Intervals are nominal and conditional on one seed. QPC remains experimental.",
                  "", "| Arm | Raw owned | Extra distinct GT | Remaining GT | Low-score duplicate / near / background FP |",
                  "|---|---:|---:|---:|---:|"])
    for row in scores:
        fp = " / ".join(f"{row[k]:,}" for k in ("low_duplicate_fp", "low_near_fp", "low_background_fp"))
        lines.append(f"| {row['arm']} | {row['owned']:,} | {row['extra_distinct_gt']:,} | {row['remaining_gt']:,} | {fp} |")
    lines.extend(["", "The descriptive auxiliary pass matches archived owned candidates in stable descending score order",
                  "at δ=.50. Candidates at or below .31 follow the fixed prefix and can only add assignments.",
                  "Bins are lower-open and upper-closed. Raw-pool coverage does not measure deployable recall.",
                  "", "[Training](training.md) · [Evaluation freeze](evaluation_freeze.json) · [Metrics](results/official_metrics.csv) · "
                  "[Density and FP](results/official_density_decomposition.csv) · [Paired bootstrap](results/paired_bootstrap.csv) · "
                  "[Confidence bins](results/confidence_bins.csv) · [Evidence](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decisions


def archive(source, run):
    target, src = DEST / "results", run / "official"
    target.mkdir()
    for name in ("eval.exit", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, target / name)
    save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "scope.json"):
        if (src / name).is_file():
            copyfile(src / name, target / name)
    actual = len(list((src / "B/B").glob("*.npz")))
    success = (run / "eval.exit").read_text().strip() == "0"
    rows, decisions = {}, {}
    if success:
        eval_path = DEST / "evaluation_freeze.json"
        frozen = read(eval_path)
        binding, scope = read(src / "binding.json"), read(src / "scope.json")
        training = read(run / "training/progress.json")
        need(binding["freeze"] == evidence_ref(eval_path)
             and binding["order"] == scope["ordered_models"] == list(ARMS)
             and actual == scope["model_images"] == frozen["max_model_images"] == 182
             and scope["gpu_seconds"] + training["gpu_budget_seconds_used"] <= CAP
             and (frozen["models"]["B"]["epoch"], frozen["models"]["B"]["ema_step"]) == (EPOCHS, UPDATES),
             "QPC official scope or E80 seal differs")
        cohort, _ = verified_official(source, read(FREEZE))
        proof = read(src / "B/execution.json")
        need(proof["commit"] == binding["commit"] and proof["ordered_models"] == list(ARMS)
             and proof["training_updates"] == proof["downloads"] == 0, "QPC evaluator provenance differs")
        recovered = {"B": ledger("B", src / "B/B", target / "B", cohort, frozen["models"],
                                 reused=False, count_cutoff=.31, expected_images=182)}
        copyfile(src / "B/execution.json", target / "B/execution.json")
        subtypes(target, recovered, cohort)
        old, old_models = historical(cohort, target, prior_root=B80_ROOT, epoch=EPOCHS, base=BASE)
        data = {NAME: recovered["B"]} | old
        models = {NAME: frozen["models"]["B"]} | old_models
        rows = measured(data, models, target, arms=tuple(data), contrasts=CONTRASTS, write_internal=False, count_details=True)
        with (B80_ROOT / "results/official_metrics.csv").open() as stream:
            expected = {r["model"]: r for r in csv.DictReader(stream) if r["group"] == "all"}
        for arm in old:
            np.testing.assert_allclose([rows[arm][key] for key in PRIMARY],
                                       [float(expected[arm][key]) for key in PRIMARY], atol=1e-12, rtol=0)
        scores = confidence(target, data, {NAME: target / "B/native", "B80": B80_ROOT / "results/B/native",
                                          "U80": B80_ROOT / "results/U/native"}, cohort)
        decisions = generate_report(target, rows, models, scores)
    else:
        if src.is_dir():
            copytree(src, target / "partial_official")
        (DEST / "results.md").write_text("# LC-025A official SHA evaluation\n\n**BLOCKED**. See [the saved log](results/eval.log.gz).\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED",
        "new_sweeps": {"B": actual}, "point_estimates": rows, "decisions": decisions,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        need(read(DEST / "training/evidence.json")["qpc_updates_archived"] == UPDATES, "E80 QPC update ledger incomplete")
        freeze_eval(args.source, args.run, destination=DEST, issue=105, arms=ARMS)
    elif args.phase == "gpu":
        evaluate(args.source, args.run, destination=DEST, arms=ARMS, min_gib=MIN_GIB)
    else:
        archive(args.source, args.run)
