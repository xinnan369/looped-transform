"""Archive the one BD-RB development pass against sealed predictions."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc032a import GROUPS, aggregate, labels, verify_predictions
from scripts.eval_lc033a import infer
from scripts.run_lc015b import read
from scripts.run_lc033a import CAP, read_csv
from scripts.run_lc034a import ARM, DEST, FREEZE, PREV


BASELINE = "BD-R"
EARLIER = Path("reports/LC-032A")


def controls(frozen, ids):
    result = {}
    registered = [
        ("control_archive", PREV, {BASELINE: "inference/per_image.csv"}),
        ("secondary_archive", EARLIER, {a: f"inference/{a}/val/per_image.csv" for a in ("BD", "BJ", "UJ")}),
    ]
    if "background_archive" in frozen:
        registered.append(("background_archive", Path("reports/LC-034A"), {"BD-RB": "inference/per_image.csv"}))
    for name, root, files in registered:
        assert evidence_ref(root / "evidence.json") == frozen[name]
        refs = read(root / "evidence.json")["files"]
        for arm, path in files.items():
            if arm == "UJ" and path not in refs:
                continue
            assert evidence_ref(root / path) == refs[path]
            rows = read_csv(root / path)
            for row in rows:
                for key in ("original_gt", "cleaned_gt"):
                    row[key] = int(row[key])
                for key in ("predicted", "game0", "game1", "game2", "game3"):
                    row[key] = float(row[key])
            assert [(r["id"], r["original_gt"]) for r in rows] == ids
            result[arm] = rows
    return result


def paired(current, baseline, *, arm=ARM):
    assert [(r["id"], r["original_gt"]) for r in current] == [(r["id"], r["original_gt"]) for r in baseline]
    truth = np.array([r["original_gt"] for r in current])
    pred = np.array([[r["predicted"] for r in rows] for rows in (current, baseline)])
    rows = []
    for cohort, cond, functions in (
        ("all", np.ones(len(truth), dtype=bool), {"MAE": lambda x: abs(x).mean(-1), "RMSE": lambda x: (x**2).mean(-1)**.5}),
        ("empty", truth == 0, {"mean_prediction": lambda x: x.mean(-1)}),
        ("positive", truth > 0, {"MAE": lambda x: abs(x).mean(-1)}),
    ):
        errors = (pred - truth)[:, cond]
        n = errors.shape[1]
        idx = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
        for metric, statistic in functions.items():
            values = statistic(errors[:, idx])
            delta = values[0] - values[1]
            lo, hi = np.quantile(delta[1:], [.025, .975])
            rows.append({"contrast": f"{arm} minus BD-R", "cohort": cohort, "metric": metric, "n": n, "draws": 2000,
                         "seed": 2000, "delta": float(delta[0]), "ci95_low": float(lo), "ci95_high": float(hi)})
    return rows


def ratios(destination=DEST):
    rows = read_csv(destination / "training/recovery_epochs.csv")
    assert len(rows) == 80 and [int(r["epoch"]) for r in rows] == list(range(1, 81))
    baseline = {}
    for r in read_csv(PREV / "mass_trajectory.csv"):
        if r["arm"] == BASELINE:
            baseline[int(r["epoch"])] = float(r["mass_ratio"])
    out = []
    for row in rows:
        epoch = int(row["epoch"])
        empty = float(row["final_empty_predicted_mass"])
        pos = sum(float(row[f"final_{g}_predicted_mass"]) for g in ("1_58", "59_500", "over_500"))
        truth = sum(float(row[f"final_{g}_true_mass"]) for g in ("1_58", "59_500", "over_500"))
        assert truth > 0 and float(row["final_empty_true_mass"]) == 0
        out.append({"epoch": epoch, "mass_ratio": (empty + pos)/truth, "positive_ratio": pos/truth,
                    "empty_false_positive_mass": empty, "count_bias": empty + pos - truth,
                    "BD-R_mass_ratio": baseline.get(epoch)})
    table(destination / "mass_trajectory.csv", out)
    return {r["epoch"]: r for r in out}


def archive(run, *, destination=DEST, arm=ARM, freeze_path=FREEZE, cap=CAP):
    dest = destination / "inference"
    dest.mkdir()
    source = run / "official"
    for stamp in ("started_at", "ended_at", "exit"):
        name = f"eval.{stamp}"
        if (run / name).is_file():
            shutil.copyfile(run / name, dest / name)
    if (run / "eval.log").is_file():
        save_gzip(run / "eval.log", dest / "eval.log.gz")
    for name in ("binding.json", "per_image.csv", "native_index.jsonl", "resources.json", "scope.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, dest / name)
    train_ok = (run / "train.exit").read_text().strip() == "0"
    eval_ok = (run / "eval.exit").is_file() and (run / "eval.exit").read_text().strip() == "0"
    status = "READY_FOR_REVIEW" if train_ok and eval_ok else "BLOCKED"
    lines = [f"# {destination.name} · {status}", ""]
    if status == "READY_FOR_REVIEW":
        frozen = read(freeze_path)
        assert read(source / "binding.json")["freeze"] == evidence_ref(freeze_path)
        scope = read(source / "scope.json")
        assert scope["val_images"] == 500 and scope["combined_seconds"] < cap
        assert scope["hidden_test_images"] == scope["optimizer_updates"] == scope["downloads"] == 0
        asset = EARLIER / "assets.json"
        assert evidence_ref(asset) == frozen["assets"]
        records = read(asset)["records"]["val"]
        current = verify_predictions(source, records, labels(records))
        models = {arm: current, **controls(frozen, [(r["id"], r["original_gt"]) for r in current])}
        results, summaries, empties = {}, [], []
        for label, rows in models.items():
            positives = [r for r in rows if r["original_gt"] > 0]
            empty = [r for r in rows if r["original_gt"] == 0]
            assert len(empty) == 35 and len(positives) == 465
            groups = {"all": rows, "positive": positives} | {g: [r for r in rows if r["group"] == g] for g in GROUPS}
            all_metrics = {g: aggregate(items, len(rows)) for g, items in groups.items()}
            results[label] = all_metrics
            summaries.extend({"arm": label, "group": g, **metric} for g, metric in all_metrics.items())
            pred = [r["predicted"] for r in empty]
            empties.append({"arm": label, "n": len(empty), "mean": float(np.mean(pred)), "median": float(np.median(pred)),
                           "p90": float(np.quantile(pred, .9)), "max": max(pred), "total": sum(pred),
                           "rmse": all_metrics["0"]["rmse"],
                           "id3348": next(r["predicted"] for r in empty if r["id"] == "3348")})
        table(destination / "validation.csv", summaries)
        table(destination / "empty_summary.csv", empties)
        table(destination / "empty_images.csv", [{"id": r["id"], **{a: next(p["predicted"] for p in rr if p["id"] == r["id"])
              for a, rr in models.items()}} for r in current if r["original_gt"] == 0])
        table(destination / "paired_bootstrap.csv", paired(current, models[BASELINE], arm=arm))
        motion = ratios(destination)
        chosen = results[arm]
        criteria = {"e40_mass_ratio": motion[40]["mass_ratio"], "e80_mass_ratio": motion[80]["mass_ratio"],
                    "empty_mean": chosen["0"]["zero_mean_pred"], "mae": chosen["all"]["mae"],
                    "rmse": chosen["all"]["rmse"], "positive_mae": chosen["positive"]["mae"]}
        strict = frozen.get("strict_gates", [])
        gates = []
        for k, v in criteria.items():
            limit = frozen["thresholds"][k]
            lower = k.endswith("mass_ratio")
            passed = v >= limit if lower else v < limit if k in strict else v <= limit
            gates.append({"criterion": k, "observed": v, "threshold": limit,
                          "operator": ">=" if lower else "<" if k in strict else "<=", "pass": passed})
        table(destination / "gates.csv", gates)
        lines += [f"Practical recovery criteria met: **{'yes' if all(g['pass'] for g in gates) else 'no'}**.",
                  f"Combined training and public-validation time {scope['combined_seconds']:.1f} s.", "",
                  "| Criterion | Value | Limit | Pass |", "| --- | ---: | ---: | --- |"]
        for g in gates:
            lines.append(f"| {g['criterion']} | {g['observed']:.4f} | {g['operator']} {g['threshold']:.4f} | {g['pass']} |")
        lines += ["", "| Arm | MAE | RMSE | GAME(3) | Empty mean | Positive MAE | >5000 MAE | >5000 SSE share |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for label, m in results.items():
            values = [m["all"]["mae"], m["all"]["rmse"], m["all"]["game3"], m["0"]["zero_mean_pred"],
                      m["positive"]["mae"], m[">5000"]["mae"], m[">5000"]["sse"]/m["all"]["sse"]]
            lines.append("| " + " | ".join([label, *(f"{v:.4f}" for v in values)]) + " |")
        if "stretch" in frozen:
            applied = {"mae": criteria["mae"], "empty_mean": criteria["empty_mean"], "dense_mae": chosen[">5000"]["mae"]}
            stretch = frozen["stretch"]
            lines += ["", "Stretch criteria were separate from the practical gate.", "",
                      "| Stretch criterion | Value | Limit | Pass |", "| --- | ---: | ---: | --- |"]
            for key, value in applied.items():
                passed = value < stretch[key] if key == "dense_mae" else value <= stretch[key]
                op = "<" if key == "dense_mae" else "<="
                lines.append(f"| {key} | {value:.4f} | {op} {stretch[key]:.4f} | {passed} |")
        if "architecture" in frozen:
            resources = []
            for label, root in ((arm, destination), (BASELINE, PREV)):
                seal = read(root / "training/sealed.json")[label]
                val = read(root / "inference/resources.json")
                resources.append({"arm": label, "parameters": seal["parameters"], "final512_flops": seal["dense_final_only"],
                                  "train_seconds": seal["seconds"], "train_peak_allocated_bytes": seal["peak_allocated_bytes"],
                                  "train_peak_reserved_bytes": seal["peak_reserved_bytes"],
                                  "val_seconds": val["seconds"], "val_median_ms": val["median_ms"],
                                  "val_p95_ms": val["p95_ms"], "val_peak_allocated_bytes": val["peak_allocated_bytes"],
                                  "val_peak_reserved_bytes": val["peak_reserved_bytes"]})
            table(destination / "resources.csv", resources)
            lines += ["", "[Observed resources](resources.csv) compare live training and validation with archived BD-R. "
                      "Timing comparisons are descriptive. [Nominal operator accounting](architecture.json) uses two FLOPs per MAC."]
        lines += ["", "The test is one seed on the previously observed public development cohort. "
                  + frozen.get("comparison_limitation", "The square-root residual was fixed before training."),
                  "", "[All validation metrics](validation.csv) · [Empty scene summary](empty_summary.csv) · [35 empty predictions](empty_images.csv) · [Paired intervals](paired_bootstrap.csv)",
                  "", "[Training mass and overshoot](mass_trajectory.csv) · [Per-epoch crop telemetry](training/recovery_epochs.csv)"]
    else:
        bad = run / ("eval.log" if train_ok else "train.log")
        if bad.is_file():
            lines.extend(bad.read_text(errors="replace").splitlines()[-1:])
        lines += ["", "Partial evidence was preserved. No automatic retry."]
    lines += ["", "[Training](training.md) · [CPU diagnosis](diagnosis.md) · [Inference](inference/)"]
    (destination / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(destination / "evidence.json", {"status": status, "run": str(run), "files": {
        p.relative_to(destination).as_posix(): evidence_ref(p) for p in sorted(destination.rglob("*"))
        if p.is_file() and p != destination / "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "infer":
        infer(args.run, freeze_path=FREEZE, arm=ARM)
    else:
        archive(args.run)
