"""Audit paired predictions and publish the pre-registered tile comparisons."""
import argparse
import csv
import shutil
import traceback
from pathlib import Path

import numpy as np

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc032a import GROUPS, aggregate
from scripts.eval_lc039a import DATASETS, DEST, EXPECTED, FREEZE, SIZES, WARMUP
from scripts.run_lc015b import read

METRICS = ("mae", "rmse", "bias", "nae", "game0", "game1", "game2", "game3")


def rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def percent(value, base):
    return 100 * (value - base) / base if base else None


def paired(a, b):
    assert [r["id"] for r in a] == [r["id"] for r in b]
    gt = np.array([r["original_gt"] for r in a])
    indices = np.random.default_rng(2000).integers(len(a), size=(2000, len(a)))
    draws = []
    for arm in (a, b):
        error = np.array([r["predicted"] for r in arm]) - gt
        relative = np.divide(abs(error), gt, out=np.zeros_like(error), where=gt > 0)
        sampled = error[indices]
        values = {"mae": abs(sampled).mean(1), "rmse": np.sqrt((sampled**2).mean(1)),
                  "bias": sampled.mean(1), "nae": relative[indices].sum(1) / (gt[indices] > 0).sum(1)}
        for k in range(4):
            values[f"game{k}"] = np.array([r[f"game{k}"] for r in arm])[indices].mean(1)
        draws.append(values)
    return {key: np.quantile(draws[1][key] - draws[0][key], [.025, .975]) for key in METRICS}


def groups(ds, a, b):
    pairs = list(zip(a, b, strict=True))
    for group in GROUPS:
        yield "count", group, [(x, y) for x, y in pairs if x["group"] == group]
    if ds != "NWPU":
        for group in ("low", "mid", "high"):
            yield "density", group, [(x, y) for x, y in pairs if x["density_group"] == group]
    else:
        yield "sensitivity", "excluding >5000", [(x, y) for x, y in pairs if x["original_gt"] <= 5000]
    for label, flags in (("neither", (False, False)), ("larger only", (False, True)), ("both", (True, True))):
        yield "padding", label, [(x, y) for x, y in pairs if (x["padding"] > 0, y["padding"] > 0) == flags]


def analyze():
    prior = read(FREEZE)
    cells = {(ds, size): [] for ds in DATASETS for size in SIZES}
    raw = rows(DEST / "per_image.csv")
    sequence = [(ds, size, r[0]) for size in SIZES for ds in DATASETS for r in prior["cohort"][ds]]
    assert [(r["dataset"], int(r["size"]), r["id"]) for r in raw] == sequence and len(raw) == 2994
    for r in raw:
        for key in ("original_gt", "cleaned_gt", "width", "height", "tiles", "size"):
            r[key] = int(r[key])
        for key in ("predicted", "archived", "padding", "mass_error", "game0", "game1", "game2", "game3"):
            r[key] = float(r[key])
            assert np.isfinite(r[key])
        assert r["mass_error"] <= 1e-9 + 1e-12 * r["predicted"]
        cells[r["dataset"], r["size"]].append(r)
    resources = rows(DEST / "resources.csv")
    assert len(resources) == 9 and sum(int(r["tiles"]) for r in resources) == 52797
    assert all(r["state_before"] == r["state_after"] and int(r["warmup"]) == WARMUP for r in resources)
    metrics, bootstrap, strata, primary = [], [], [], []
    lines = ["# LC-039A · Native tile comparison", "", "**READY_FOR_REVIEW**", "",
             "All cohorts are development observations. Negative paired MAE changes indicate improvement.", "",
             "| Domain | Tile | MAE | RMSE | Bias | ΔMAE | Relative | 95% paired interval | Improved images |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    notes = []
    for ds in DATASETS:
        a = cells[ds, 512]
        n = len(a)
        baseline = aggregate(a, n)
        proof = read(DEST / f"{ds}_parity.json")
        assert proof["max_abs"] <= 1e-4 and max(abs(r["predicted"] - r["archived"]) for r in a) <= 1e-4
        notes.append(f"- {ds} 512 replay. Maximum absolute difference {proof['max_abs']:.9g}, "
                     f"bitwise agreement {proof['bitwise_rate']:.3%}, ΔMAE {proof['mae_delta']:.9g}, "
                     f"ΔRMSE {proof['rmse_delta']:.9g}.")
        for size in SIZES:
            b = cells[ds, size]
            assert [sum(r["tiles"] for r in b), sum(r["padding"] > 0 for r in b)] == EXPECTED[ds][SIZES.index(size)]
            for r, old in zip(b, prior["cohort"][ds], strict=True):
                assert [r[k] for k in ("width", "height", "original_gt", "cleaned_gt")] == old[2:]
            scores = aggregate(b, n)
            metrics.append({"dataset": ds, "size": size, **scores})
            line = f"| {ds} | {size} | {scores['mae']:.4f} | {scores['rmse']:.4f} | {scores['bias']:+.4f} |"
            if size == 512:
                lines.append(line + " — | — | — | — |")
                continue
            ci = paired(a, b)
            improved = np.mean([abs(y["predicted"] - y["original_gt"]) < abs(x["predicted"] - x["original_gt"])
                                for x, y in zip(a, b, strict=True)])
            for key, (lo, hi) in ci.items():
                bootstrap.append({"dataset": ds, "size": size, "metric": key, "baseline": baseline[key],
                    "value": scores[key], "delta": scores[key] - baseline[key], "percent": percent(scores[key], baseline[key]),
                    "ci025": lo, "ci975": hi, "fraction_lower_absolute_error": improved, "draws": 2000, "seed": 2000})
            change = percent(scores["mae"], baseline["mae"])
            if size == 768:
                primary.append((change, percent(scores["rmse"], baseline["rmse"])))
            lines.append(line + f" {scores['mae'] - baseline['mae']:+.4f} | {change:+.2f}% | "
                         f"[{ci['mae'][0]:+.4f}, {ci['mae'][1]:+.4f}] | {improved:.1%} |")
            for category, label, pairs in groups(ds, a, b):
                row = {"dataset": ds, "size": size, "stratum": category, "group": label, "n": len(pairs)}
                for prefix, idx in (("baseline", 0), ("larger", 1)):
                    result = aggregate([p[idx] for p in pairs], n)
                    row.update({f"{prefix}_{k}": result[k] for k in METRICS})
                    row[f"{prefix}_absolute_error_sum"] = result["mae"] * len(pairs) if pairs else None
                    row[f"{prefix}_mae_contribution"] = row[f"{prefix}_absolute_error_sum"] / n if pairs else None
                row["delta_mae"] = row["larger_mae"] - row["baseline_mae"] if pairs else None
                strata.append(row)
                if ds == "SHB" and label == "high":
                    assert len(pairs) == 107
                    notes.append(f"- SHB high (107), {size} vs 512. MAE {row['larger_mae']:.3f} vs {row['baseline_mae']:.3f}.")
                if ds == "NWPU" and label in ("0", ">5000", "excluding >5000"):
                    assert len(pairs) == {"0": 35, ">5000": 5, "excluding >5000": 495}[label]
                    field = "mae_contribution" if label == ">5000" else "mae"
                    description = {"0": "empty-scene mean prediction", ">5000": "extreme cases’ contribution to overall MAE",
                                   "excluding >5000": "MAE excluding the five extreme cases"}[label]
                    notes.append(f"- NWPU {description} ({len(pairs)}), {size} vs 512. "
                                 f"{row['larger_'+field]:.3f} vs {row['baseline_'+field]:.3f}.")
    passed = sum(m <= -2 for m, r in primary) >= 2 and all(m <= 1 and r <= 3 for m, r in primary)
    lines += ["", "## Decision", "", "768 meets the descriptive threshold for future cross-seed confirmation." if passed
              else "768 misses the registered threshold. Retain the 512 primary protocol.",
              "1024 remains exploratory. The paper results stay fixed. Intervals describe image sampling conditional on seed 42.",
              "", "## Replay and subsets", "", *notes, "", "## Resource trade-offs", "",
              "| Domain | Tile | Padded images | Processed MP | Median ms | P95 ms | Peak reserved GiB |",
              "|---|---:|---:|---:|---:|---:|---:|"]
    for r in resources:
        lines.append(f"| {r['dataset']} | {r['size']} | {r['padded_images']} | {int(r['pixels'])/1e6:.1f} | "
                     f"{float(r['median_ms']):.1f} | {float(r['p95_ms']):.1f} | {int(r['peak_reserved'])/2**30:.2f} |")
    lines += ["", "SHB has no padding at 512 or 768. All SHB images require padding at 1024. "
              "Context, overlap and padding can change together. This design cannot isolate a GroupNorm effect.",
              "", "[All metrics](metrics.csv) · [Paired intervals](paired_bootstrap.csv) · [Strata](strata.csv) · [Protocol](protocol.md)"]
    for name, data in (("metrics", metrics), ("paired_bootstrap", bootstrap), ("strata", strata)):
        table(DEST / f"{name}.csv", data)
    return "\n".join(lines)


def archive(run):
    for path in run.iterdir():
        if path.is_file() and path.suffix in (".csv", ".json", ".log", ".exit", ".started_at", ".ended_at"):
            shutil.copyfile(path, DEST / path.name)
    status = "BLOCKED"
    try:
        if (run / "eval.exit").read_text().strip() != "0":
            raise RuntimeError((run / "eval.log").read_text()[-2500:] or "Worker terminated, see eval.exit")
        report = analyze()
        status = "READY_FOR_REVIEW"
    except Exception:
        report = "# LC-039A · BLOCKED\n\n```text\n" + traceback.format_exc().rstrip() + "\n```"
    (DEST / "results.md").write_text(report + "\n", encoding="utf-8")
    write_json(DEST / "evidence.json", {"status": status, "files": {
        p.name: evidence_ref(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name != "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path, required=True)
    archive(parser.parse_args().run)
