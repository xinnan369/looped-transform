"""Run one post-seal public validation sweep and archive matched comparisons."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.analysis_lc036a import ARM, MDC, PRIMARY, bootstrap, controls, measures
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc032a import labels, verify_predictions
from scripts.eval_lc033a import infer
from scripts.run_lc015b import read
from scripts.run_lc033a import read_csv
from scripts.run_lc036a import CAP, DEST, FREEZE


def training_ratios():
    rows = []
    for row in read_csv(DEST / "training/recovery_epochs.csv"):
        groups = ("empty", "1_58", "59_500", "over_500")
        observed = sum(float(row[f"final_{g}_predicted_mass"]) for g in groups)
        truth = sum(float(row[f"final_{g}_true_mass"]) for g in groups)
        high = float(row["final_over_500_true_mass"])
        high_pred = float(row["final_over_500_predicted_mass"])
        rows.append({"epoch": int(row["epoch"]), "mass_ratio": observed/truth,
                     "high_crop_ratio": high_pred/high if high else None, "total_target": truth,
                     "total_prediction": observed, "signed_bias_mass": observed-truth,
                     "empty_false_positive_mass": float(row["final_empty_predicted_mass"])})
    if rows:
        table(DEST / "mass_trajectory.csv", rows)
    return {r["epoch"]: r for r in rows}


def gate_rows(frozen, results, motion):
    m = results[ARM]
    high, overall = m["high"], m["all"]
    values = {"high_mae": high["mae"], "high_rmse": high["rmse"], "mid_high_mae": m["501–5000"]["mae"],
              "extreme_mae": m[">5000"]["mae"], "high_mass_distance": abs(1-high["mass_ratio"]),
              "low_mae": m["low"]["mae"], "empty_mean": m["0"]["zero_mean_pred"], "mae": overall["mae"],
              "rmse": overall["rmse"], "e40_ratio": motion[40]["mass_ratio"], "e80_ratio": motion[80]["mass_ratio"]}
    output = []
    for family, bound in (("practical", frozen["thresholds"]), ("replacement", frozen["stronger"]), ("stretch", frozen["stretch"])):
        for key, limit in bound.items():
            actual = high["mass_ratio"] if key.startswith("high_ratio_") else values[key]
            if key in ("e40_ratio", "e80_ratio", "high_ratio_min"):
                operator, passed = ">=", actual >= limit
            elif family == "practical" and key not in ("low_mae", "empty_mean"):
                operator, passed = "<", actual < limit
            else:
                operator, passed = "<=", actual <= limit
            output.append({"family": family, "criterion": key, "observed": actual, "operator": operator,
                           "threshold": limit, "pass": passed})
    return output


def archive(run):
    official = run / "official"
    target = DEST / "inference"
    target.mkdir()
    for stamp in ("started_at", "ended_at", "exit"):
        name = f"eval.{stamp}"
        if (run / name).is_file():
            shutil.copyfile(run / name, target / name)
    if (run / "eval.log").is_file():
        save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "per_image.csv", "native_index.jsonl", "resources.json", "scope.json"):
        if (official / name).is_file():
            shutil.copyfile(official / name, target / name)
    train_ok = (run / "train.exit").read_text().strip() == "0"
    eval_ok = (run / "eval.exit").is_file() and (run / "eval.exit").read_text().strip() == "0"
    status = "READY_FOR_REVIEW" if train_ok and eval_ok else "BLOCKED"
    lines = [f"# LC-036A · {status}", ""]
    motion = training_ratios() if (DEST / "training/recovery_epochs.csv").is_file() else {}
    if status == "READY_FOR_REVIEW":
        frozen = read(FREEZE)
        scope, binding = read(official / "scope.json"), read(official / "binding.json")
        assert binding["freeze"] == evidence_ref(FREEZE)
        assert scope["val_images"] == 500 and scope["combined_seconds"] < CAP
        assert scope["optimizer_updates"] == scope["hidden_test_images"] == scope["downloads"] == 0
        asset = Path("reports/LC-032A/assets.json")
        assert evidence_ref(asset) == frozen["assets"]
        records = read(asset)["records"]["val"]
        current = verify_predictions(official, records, labels(records))
        models = {ARM: current, **controls(frozen, [(r["id"], r["original_gt"]) for r in current])}
        results = {arm: measures(rows) for arm, rows in models.items()}
        table(DEST / "validation.csv", [{"arm": arm, "group": group, **m}
              for arm, groups in results.items() for group, m in groups.items()])
        table(DEST / "paired_bootstrap.csv", bootstrap(models))
        for name, subset in (("empty_predictions", lambda n: n == 0), ("extreme_errors", lambda n: n > 5000)):
            by_arm = {a: {r["id"]: r["predicted"] for r in rr} for a, rr in models.items()}
            table(DEST / f"{name}.csv", [{"id": r["id"], "original_gt": r["original_gt"],
                  **{f"{a}_prediction": y[r["id"]] for a,y in by_arm.items()},
                  **{f"{a}_signed_error": y[r["id"]]-r["original_gt"] for a,y in by_arm.items()}}
                  for r in current if subset(r["original_gt"])])
        empty = []
        for arm, rows in models.items():
            counts = np.array([r["predicted"] for r in rows if r["original_gt"] == 0])
            empty.append({"arm": arm, "n": len(counts), "mean": counts.mean(), "median": np.median(counts),
                          "p90": np.quantile(counts, .9), "max": counts.max(), "total": counts.sum()})
        table(DEST / "empty_summary.csv", empty)
        gates = gate_rows(frozen, results, motion)
        table(DEST / "gates.csv", gates)
        passed = all(r["pass"] for r in gates if r["family"] == "practical")
        lines += [f"All predeclared practical criteria passed: **{'yes' if passed else 'no'}**.",
                  f"Combined time {scope['combined_seconds']:.1f} seconds.", "",
                  "| Gate | Criterion | Result | Threshold | Pass |",
                  "| --- | --- | ---: | ---: | --- |"]
        for row in gates:
            lines.append(f"| {row['family']} | {row['criterion']} | {row['observed']:.4f} | "
                         f"{row['operator']} {row['threshold']:.4f} | {row['pass']} |")
        lines += ["", "| Arm | High90 MAE | High90 RMSE | High90 count ratio | Low410 MAE | Overall MAE | Overall RMSE |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for arm, m in results.items():
            numbers = [m["high"]["mae"], m["high"]["rmse"], m["high"]["mass_ratio"], m["low"]["mae"],
                       m["all"]["mae"], m["all"]["rmse"]]
            lines.append("| " + " | ".join([arm, *(f"{v:.4f}" for v in numbers)]) + " |")
        resource = []
        for arm, root in ((ARM, DEST), (PRIMARY, MDC)):
            s = read(root / "training/sealed.json")[arm]
            v = read(root / "inference/resources.json")
            resource.append({"arm": arm, "parameters": s["parameters"], "train_seconds": s["seconds"],
                             "train_peak_allocated_bytes": s["peak_allocated_bytes"], "train_peak_reserved_bytes": s["peak_reserved_bytes"],
                             "val_seconds": v["seconds"], "val_median_ms": v["median_ms"], "val_p95_ms": v["p95_ms"],
                             "val_peak_allocated_bytes": v["peak_allocated_bytes"], "val_peak_reserved_bytes": v["peak_reserved_bytes"]})
        table(DEST / "resources.csv", resource)
        lines += ["", "One seed and previously observed development data. Nominal bootstrap intervals are descriptive across multiple outcomes, "
                  "especially the stratum of five extreme-count images. Normalization statistics include padded features and the evaluator preserves target masks. "
                  "Measured resource and runtime differences are descriptive.", "",
                  "[All metrics](validation.csv) · [Paired intervals](paired_bootstrap.csv) · [Empty scenes](empty_predictions.csv) · "
                  "[Extreme counts](extreme_errors.csv) · [Timing and memory](resources.csv) · [Training trajectory](mass_trajectory.csv)"]
    else:
        fail = run / ("eval.log" if train_ok else "train.log")
        if fail.is_file():
            lines += fail.read_text(errors="replace").splitlines()[-1:]
        lines += ["", "Partial artifacts were preserved. No automatic retry."]
    lines += ["", "[Training evidence](training.md) · [Diagnosis](diagnosis.md) · [LC-035A correction](lc035a_archival_correction.md)"]
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(DEST / "evidence.json", {"status": status, "run": str(run), "files": {
        p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
        if p.is_file() and p != DEST / "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "infer":
        infer(args.run, freeze_path=FREEZE, arm=ARM, cap=CAP)
    else:
        archive(args.run)
