"""Create compact non-dataset outputs and paired analysis from the completed sweep."""

import argparse
from pathlib import Path
import shutil

import numpy as np

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc032a import GROUPS, aggregate
from scripts.lc037a_registry import CAP, DATASETS, DEST, FREEZE
from scripts.run_lc015b import read
from scripts.run_lc033a import read_csv


def paired(mid, final, truth, seed=2000):
    n = len(truth)
    indices = np.vstack((np.arange(n), np.random.default_rng(seed).integers(n, size=(2000, n))))
    empirical = np.array([mid-truth, final-truth])[:, indices]
    result = []
    for name, stats in (("mae", abs(empirical).mean(-1)), ("rmse", (empirical**2).mean(-1)**.5)):
        delta = stats[1]-stats[0]
        lo, hi = np.quantile(delta[1:], [.025,.975])
        result.append({"metric": name, "delta_final_minus_mid": float(delta[0]), "ci95_low": float(lo), "ci95_high": float(hi),
                       "n": n, "draws": 2000, "seed": seed})
    return result


def measures(rows, frozen):
    result, contrast = [], []
    for ds, records in rows.items():
        expected = frozen["cohort"][ds]
        assert len(records) == len(expected) and len({r["id"] for r in records}) == len(records)
        assert [(r["id"], int(r["original_gt"])) for r in records] == [(e[0], e[4]) for e in expected]
        for group in ("all", *GROUPS):
            rr = records if group == "all" else [r for r in records if r["group"] == group]
            stages = ("mid", "final", "full") if ds == "SHA" else ("mid", "final")
            for stage in stages:
                values = [{"original_gt": int(r["original_gt"]), "cleaned_gt": int(r["cleaned_gt"]),
                           "predicted": float(r[f"{stage}_predicted"]),
                           **{f"game{k}": float(r[f"{stage}_game{k}"]) for k in range(4)}} for r in rr]
                result.append({"dataset": ds, "cohort": group, "readout": stage, **aggregate(values, len(records))})
            if not rr:
                continue
            target = np.array([int(r["original_gt"]) for r in rr])
            mid, final = (np.array([float(r[f"{s}_predicted"]) for r in rr]) for s in ("mid", "final"))
            improved = float(np.mean(abs(final-target) < abs(mid-target)))
            contrast.extend({"dataset": ds, "cohort": group, "fraction_images_improved": improved, **item}
                            for item in paired(mid, final, target))
    return result, contrast


def archive(run):
    destination = DEST / "inference"
    destination.mkdir()
    src = run / "official"
    frozen = read(FREEZE)
    for name in ("eval.started_at", "eval.ended_at", "eval.exit"):
        shutil.copyfile(run / name, destination / name)
    save_gzip(run / "eval.log", destination / "eval.log.gz")
    for p in sorted(src.glob("*")):
        if p.is_file() and p.suffix in (".csv", ".json"):
            shutil.copyfile(p, destination / p.name)
    status = "READY_FOR_REVIEW" if (run / "eval.exit").read_text().strip() == "0" else "BLOCKED"
    report = [f"# LC-037A · {status}", ""]
    if status == "READY_FOR_REVIEW":
        binding, scope = read(src / "binding.json"), read(src / "scope.json")
        assert binding["freeze"] == evidence_ref(FREEZE)
        assert scope["real_model_images"] == 1180 and scope["synthetic_profile_forwards"] == 2160
        assert scope["optimizer_updates"] == scope["hidden_test_images"] == scope["downloads"] == 0 and scope["gpu_seconds"] < CAP
        assert binding["sha_export"] == evidence_ref(src / "SHA-BJ-density.deploy.pt")
        rows = {ds: read_csv(src / f"{ds}.csv") for ds in DATASETS}
        stats, uncertainty = measures(rows, frozen)
        table(DEST / "iteration_metrics.csv", stats)
        table(DEST / "paired_bootstrap.csv", uncertainty)
        sha = rows["SHA"]
        exact = all(r["real_map_bitwise_equal"] == "True" for r in sha)
        max_map = max(float(r["map_max_abs"]) for r in sha)
        max_owned = max(float(r["owned_cell_max_abs"]) for r in sha)
        max_count = max(abs(float(r["pruned_full_count_delta"])) for r in sha)
        assert max_map <= frozen["map_max_abs"] and max_count <= frozen["count_max_abs"]
        drift = max(abs(float(r["full_archive_delta"])) for r in sha)
        report += ["## SHA-182 pruning parity", "",
                   f"Real density map bitwise equality across all images: **{exact}**. Max map error {max_map:.8g}, "
                   f"owned-cell error {max_owned:.8g}, and count error {max_count:.8g}. The frozen tolerances passed.",
                   f"Max full-dual count drift versus its historical scores was {drift:.8g}. Historical scores remain the source for the paper tables.",
                   "", "## Fixed K4 readouts", "",
                   "| Dataset | N | Midpoint MAE | Final MAE | Midpoint RMSE | Final RMSE | Images improved |",
                   "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for ds in DATASETS:
            m, f = (next(r for r in stats if (r["dataset"], r["cohort"], r["readout"]) == (ds, "all", stage))
                    for stage in ("mid", "final"))
            delta = next(r for r in uncertainty if r["dataset"] == ds and r["cohort"] == "all")
            report.append(f"| {ds} | {m['n']} | {m['mae']:.4f} | {f['mae']:.4f} | {m['rmse']:.4f} | {f['rmse']:.4f} | "
                          f"{delta['fraction_images_improved']:.1%} |")
        drift_rows = [{"dataset": ds, "max_abs_final_count_drift": max(abs(float(r["final_archive_delta"])) for r in rr),
                       "mean_abs_final_count_drift": float(np.mean([abs(float(r["final_archive_delta"])) for r in rr]))}
                      for ds, rr in rows.items()]
        table(DEST / "historical_drift.csv", drift_rows)
        report += ["", "The midpoint is a readout after two iterations of the trained K4 schedule. "
                   "The same fixed-K4 forward returns both maps, so this comparison does not measure early-exit latency or a separately trained K2 model.",
                   "", "## Synthetic batch-one 512×512 timing", ""]
        repeats, timing = read_csv(src / "profile_repeats.csv"), read_csv(src / "profile_measurements.csv")
        assert len(repeats) == 18 and len(timing) == 1800
        summaries = []
        for name in sorted({r["model"] for r in repeats}):
            for precision in ("bf16", "fp32"):
                selected = [r for r in repeats if r["model"] == name and r["precision"] == precision]
                times = [float(r["milliseconds"]) for r in timing if r["model"] == name and r["precision"] == precision]
                assert len(selected) == 3 and len(times) == 300
                summary = {k: selected[0][k] for k in ("model", "precision", "parameters", "trainable_parameters",
                           "parameter_bytes_fp32", "nominal_dense_flops")}
                summary |= {"median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
                            "repeat_median_min_ms": min(float(r["median_ms"]) for r in selected),
                            "repeat_median_max_ms": max(float(r["median_ms"]) for r in selected),
                            **{k: max(int(r[k]) for r in selected) for k in ("peak_allocated_bytes", "peak_reserved_bytes")}}
                summaries.append(summary)
        table(DEST / "profile_summary.csv", summaries)
        report += ["Each model and precision has three interleaved repeats with 20 warm-up and 100 timed forwards per repeat. "
                   "CUDA events measure the model forward. Native-image timing is a distinct workload. "
                   "Nominal dense FLOPs count two per MAC for conv, linear and attention, with normalization, gates, elementwise ops and memory traffic excluded.",
                   "", "| Model | Precision | Median ms | P95 ms | Repeat median range ms |",
                   "| --- | --- | ---: | ---: | --- |"]
        for r in summaries:
            report.append(f"| {r['model']} | {r['precision']} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} | "
                          f"{r['repeat_median_min_ms']:.3f}–{r['repeat_median_max_ms']:.3f} |")
        fig_index = [entry for ds in DATASETS for entry in read(src / f"{ds}_figures.json")]
        assert len(fig_index) == sum(len(d) for d in frozen["figures"].values())
        assert all(evidence_ref(Path(r["local_path"])) == {k:r[k] for k in ("sha256","bytes")} for r in fig_index)
        table(DEST / "figure_index.csv", fig_index)
        report += ["", f"Charged device time {scope['gpu_seconds']:.1f} seconds. "
                   "All selected figures were generated from their single staged sweep and remain local.",
                   "", "[Full readout metrics](iteration_metrics.csv) · [Paired intervals](paired_bootstrap.csv) · "
                   "[Archived-score drift](historical_drift.csv) · [Resource table](profile_summary.csv) · [Local figure index](figure_index.csv)"]
    else:
        excerpt = (run / "eval.log").read_text(errors="replace").splitlines()[-1:]
        report += excerpt + ["", "Partial evidence preserved. No alternate model or retry was run."]
    report += ["", "[Archived paper tables](paper_tables.md) · [Limitations](limitations.md) · [Next-stage priorities](next_stage_plan.md)"]
    (DEST / "results.md").write_text("\n".join(report) + "\n", encoding="utf-8", newline="\n")
    write_json(DEST / "evidence.json", {"status": status, "run": str(run), "files": {
        p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
        if p.is_file() and p != DEST / "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    archive(parser.parse_args().run)
