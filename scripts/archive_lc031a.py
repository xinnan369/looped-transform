"""Verify native maps and archive paired external evaluation statistics."""

import argparse
import csv
import json
from pathlib import Path
import shutil

import numpy as np

from scripts.archive_lc014a import save_gzip, table
from scripts.run_lc031a import ARMS, CAP, DATA, DEST, FREEZE, GROUPS, evidence_ref, metrics, need, read, verified_data, write_json


CONTRASTS = (
    ("BD-UD", [1, -1, 0, 0], 1),
    ("BJ-UJ", [0, 0, 1, -1], 3),
    ("BJ-BD", [-1, 0, 1, 0], 0),
    ("UJ-UD", [0, -1, 0, 1], 1),
    ("interaction", [-1, 1, 1, -1], None),
)


def aggregate(rows, population):
    out = dict.fromkeys(("n", "mae", "rmse", "mse", "bias", "sse", "sse_per_cohort_image", "pred_total",
                        "original_gt", "cleaned_gt", "nae_n", "nae", "zero_n", "zero_mean_pred",
                        "zero_mae", "zero_fp_mass", "game0", "game1", "game2", "game3"))
    out["n"] = len(rows)
    if not rows:
        return out
    pred = np.array([r["predicted"] for r in rows])
    truth = np.array([r["original_gt"] for r in rows])
    error = pred - truth
    positive, zero = truth > 0, truth == 0
    mse = float((error**2).mean())
    sse = float((error**2).sum())
    out.update(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(mse)), mse=mse, bias=float(error.mean()),
               sse=sse, sse_per_cohort_image=sse / population, pred_total=float(pred.sum()),
               original_gt=int(truth.sum()), cleaned_gt=sum(r["cleaned_gt"] for r in rows),
               nae_n=int(positive.sum()), nae=float((np.abs(error[positive]) / truth[positive]).mean()) if positive.any() else None,
               zero_n=int(zero.sum()), zero_mean_pred=float(pred[zero].mean()) if zero.any() else None,
               zero_mae=float(np.abs(error[zero]).mean()) if zero.any() else None, zero_fp_mass=float(pred[zero].sum()))
    out.update({f"game{k}": float(np.mean([r[f"game{k}"] for r in rows])) for k in range(4)})
    return out


def bootstrap(by_arm):
    keys = [(r["id"], r["original_gt"]) for r in by_arm["BD"]]
    n = len(keys)
    need(n and len({k for k, _ in keys}) == n and all([(r["id"], r["original_gt"]) for r in by_arm[a]] == keys for a in ARMS),
         "paired cohort ID/order/count differs")
    indices = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
    error = np.array([[r["predicted"] - r["original_gt"] for r in by_arm[a]] for a in ARMS])[:, indices]
    rows = []
    for metric, values in (("mae", np.abs(error).mean(axis=-1)), ("rmse", (error**2).mean(axis=-1)**.5)):
        for name, weights, denominator in CONTRASTS:
            delta = np.asarray(weights) @ values
            low, high = np.quantile(delta[1:], [.025, .975])
            reference = values[denominator, 0] if denominator is not None else 0
            rows.append({"contrast": name, "metric": metric, "n": n, "draws": 2000, "seed": 2000,
                         "delta": float(delta[0]), "relative_pct": float(100 * delta[0] / reference) if reference else None,
                         "ci95_low": float(low), "ci95_high": float(high)})
    return rows


def recompute(outputs, frozen):
    binding, scope = read(outputs / "binding.json"), read(outputs / "scope.json")
    need(binding["freeze"] == evidence_ref(FREEZE) and binding["order"] == scope["ordered_models"] == list(ARMS)
         and binding["max_model_images"] == scope["model_images"] == 2000
         and binding["downloads"] == binding["optimizer_updates"] == scope["optimizer_updates"] == 0
         and 0 < scope["gpu_seconds"] < CAP, "inference scope or frozen binding differs")
    need(frozen["tests"] == evidence_ref(DEST / "tests.txt"), "CPU test log differs")
    records, _, cleaned = verified_data(DATA, frozen)
    by_arm = {}
    for arm in ARMS:
        case = outputs / arm
        refs = [json.loads(line) for line in (case / "native_index.jsonl").read_text().splitlines()]
        with (case / "per_image.csv").open(newline="", encoding="utf-8") as stream:
            expected = list(csv.DictReader(stream))
        resource = read(case / "resources.json")
        need(len(refs) == len(expected) == resource["model_images"] == len(records) == 500
             and resource["tiles"] == sum(r["tiles"] for r in records)
             and resource["state_before"] == resource["state_after"] == frozen["models"][arm]["deployed_state_sha256"],
             f"{arm}: coverage, resources or state seals differ")
        scores = []
        for i, (row, ref, old) in enumerate(zip(records, refs, expected, strict=True), 1):
            filename = f"{i:03}.npz"
            file = case / filename
            need(ref == {"id": row["id"], "file": filename, "tiles": row["tiles"], **evidence_ref(file)},
                 f"{arm}/{row['id']}: native NPZ hash or identity differs")
            with np.load(file, allow_pickle=False) as raw:
                score = metrics(row, cleaned[row["id"]], raw["maps"], raw["tile_bounds"], raw["ownership"])
            need(all(str(v) == old[k] for k, v in score.items()) and float(old["batch1_ms"]) > 0,
                 f"{arm}/{row['id']}: CPU recomputation differs")
            scores.append(score)
        by_arm[arm] = scores
    return by_arm, records, scope


def report_results(outputs, frozen):
    by_arm, records, scope = recompute(outputs, frozen)
    result, pairs = [], []
    cohorts = {"all500": by_arm}
    overlaps = sum(bool(r["sha_exact_overlap"]) for r in records)
    if overlaps:
        cohorts["exact_source_disjoint"] = {a: [r for r in rr if not r["exact_sha_overlap"]] for a, rr in by_arm.items()}
    for cohort, arms in cohorts.items():
        for arm, rows in arms.items():
            for group in ("all", *GROUPS):
                selected = rows if group == "all" else [r for r in rows if r["group"] == group]
                result.append({"cohort": cohort, "arm": arm, "group": group, **aggregate(selected, len(rows))})
        if arms["BD"]:
            pairs.extend({"cohort": cohort, **r} for r in bootstrap(arms))
    table(DEST / "metrics.csv", result)
    table(DEST / "paired_bootstrap.csv", pairs)
    lines = [
        "# LC-031A · COMPLETE / READY_FOR_REVIEW", "",
        "SHA-trained E80 density deployments on the official NWPU-Crowd public validation split.",
        "All 500 validation images were scored once per arm at native size. One source seed and one target cohort.",
        "The exact-byte overlap audit cannot rule out near-duplicates. NWPU hidden-test metrics and nAP are unavailable.",
        "", f"Original GT {sum(r['original_gt'] for r in records):,}, cleaned GT {sum(r['cleaned_gt'] for r in records):,}. "
        f"Exact SHA train/test matches {overlaps}. GPU scope {scope['gpu_seconds']:.2f} s, zero optimizer updates, zero downloads.", "",
        "## Counts and GAME", "",
        "| Arm | MAE | RMSE | MSE | Bias | GAME(0) | GAME(1) | GAME(2) | GAME(3) | NAE (positive n) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in result:
        if r["cohort"] == "all500" and r["group"] == "all":
            vals = " | ".join(f"{r[k]:.4f}" for k in ("mae", "rmse", "mse", "bias", "game0", "game1", "game2", "game3"))
            lines.append(f"| {r['arm']} | {vals} | {r['nae']:.4f} ({r['nae_n']}) |")
    lines.extend(["", "## Paired contrasts", "", "| Contrast | Metric | Difference | Relative % | Nominal 95% CI |",
                  "| --- | --- | ---: | ---: | --- |"])
    for r in pairs:
        if r["cohort"] == "all500":
            rel = f"{r['relative_pct']:.2f}" if r["relative_pct"] is not None else "—"
            lines.append(f"| {r['contrast']} | {r['metric'].upper()} | {r['delta']:.4f} | {rel} | "
                         f"[{r['ci95_low']:.4f}, {r['ci95_high']:.4f}] |")
    lines.extend(["", "An interval crossing zero leaves the sign uncertain in this cohort.", "",
                  "The [metrics CSV](metrics.csv) includes zero-person statistics, density strata and any exact-byte-disjoint sensitivity. "
                  "The [paired CSV](paired_bootstrap.csv) uses 2,000 shared image draws (seed 2000).",
                  "The [inference archive](inference/) contains per-image counts, geometry checks, resources and native array hashes. "
                  "Raw native maps remain in the local WSL run directory."])
    return lines


def archive(run):
    outputs = run / "official"
    dest = DEST / "inference"
    dest.mkdir()
    for name in ("eval.started_at", "eval.ended_at", "eval.exit"):
        shutil.copyfile(run / name, dest / name)
    save_gzip(run / "eval.log", dest / "eval.log.gz")
    for name in ("binding.json", "scope.json"):
        if (outputs / name).is_file():
            shutil.copyfile(outputs / name, dest / name)
    for arm in ARMS:
        case = outputs / arm
        if case.is_dir():
            (dest / arm).mkdir()
            for name in ("native_index.jsonl", "resources.json", "per_image.csv"):
                if (case / name).is_file():
                    shutil.copyfile(case / name, dest / arm / name)
    code = int((run / "eval.exit").read_text().strip())
    if code:
        tail = (run / "eval.log").read_text(errors="replace").splitlines()[-1:]
        lines = ["# LC-031A · BLOCKED", "", f"Frozen NWPU inference exited {code}.", "", *tail, "",
                 "Partial hash indexes and execution logs are available in [inference](inference/)."]
    else:
        lines = report_results(outputs, read(FREEZE))
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(DEST / "evidence.json", {"status": "BLOCKED" if code else "READY_FOR_REVIEW", "run": str(run),
                                       "files": {p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
                                                 if p.is_file() and p.name != "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    archive(parser.parse_args().run)
