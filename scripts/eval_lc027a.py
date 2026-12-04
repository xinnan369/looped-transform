"""Compare one U-Density official sweep with the sealed B-Density archive."""

import argparse
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc022a import verified_official
from scripts.eval_lc026a import density_ledger, freeze_eval, gpu
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc027a import ARMS, CAP, DEST, FREEZE, PRIOR, SOURCE, UPDATES, baseline


EVAL = DEST / "evaluation_freeze.json"
METRICS = ("mae", "rmse", "bias", "game0", "game1", "game2", "game3")


def score(reference, new, real):
    paired, summaries, image_rows = [], [], []
    static = ("image_id", "group", "width", "height", "official_gt", "gt", "tiles")
    need(len(reference) == len(new) and
         [tuple(r[k] for k in static) for r in reference] == [tuple(r[k] for k in static) for r in new],
         "B and U official image correspondence differs")
    for arm, rows in (("B", reference), ("U", new)):
        for r in rows:
            image_rows.append({"arm": arm, **r, "signed_error": r["predicted"] - r["official_gt"],
                               "abs_error": abs(r["predicted"] - r["official_gt"]),
                               "cleaned_signed_error": r["predicted"] - r["gt"]})
    for group in ("all", "low", "mid", "high"):
        n = sum(group in ("all", r["group"]) for r in new)
        need(n > 0, "missing density stratum")
        resamples = np.random.default_rng(2000).integers(n, size=(2000, n))
        arm_draws = {}
        for arm, rows in (("B", reference), ("U", new)):
            cohort = [r for r in rows if group in ("all", r["group"])]
            pred, gt, clean = (np.asarray([r[k] for r in cohort]) for k in ("predicted", "official_gt", "gt"))
            error, cleaned = pred - gt, pred - clean
            game = np.array([[r[f"game{level}"] for level in range(4)] for r in cohort])
            need(np.allclose(game[:, 0], np.abs(cleaned), rtol=0, atol=1e-10), "GAME0 differs from clean count error")
            def metric_draws(e, g):
                return np.column_stack((np.abs(e).mean(-1), np.sqrt((e**2).mean(-1)), e.mean(-1), g.mean(-2)))

            full = metric_draws(error[None], game[None])[0]
            arm_draws[arm] = full, metric_draws(error[resamples], game[resamples])
            sse = float((error**2).sum())
            summaries.append({"arm": arm, "group": group, "images": len(cohort),
                "predicted_total": float(pred.sum()), "original_gt": int(gt.sum()), "clean_gt": int(clean.sum()),
                "mse": sse / len(cohort), "sse": sse, "global_mse_contribution": sse / real,
                "clean_mae": float(np.abs(cleaned).mean()), "clean_rmse": float(np.sqrt((cleaned**2).mean())),
                "clean_bias": float(cleaned.mean()), **dict(zip(METRICS, map(float, full), strict=True))})
        difference = arm_draws["U"][0] - arm_draws["B"][0]
        lower, upper = np.quantile(arm_draws["U"][1] - arm_draws["B"][1], (.025, .975), axis=0)
        paired.extend({"group": group, "images": n, "metric": key, "u_minus_b": float(v), "ci025": float(lo),
                       "ci975": float(hi), "draws": 2000, "seed": 2000}
                      for key, v, lo, hi in zip(METRICS, difference, lower, upper, strict=True))
    return summaries, paired, image_rows


def conservation(root, rows):
    output = []
    for i, row in enumerate(rows, 1):
        with np.load(root / f"{i:03}.npz", allow_pickle=False) as stored:
            tiles = list(zip(stored["maps"], stored["tile_bounds"], stored["ownership"], strict=True))
        owned_sum = sum(float(integrate_tiles([m], [b], [o], row["width"], row["height"], 1).sum())
                        for m, b, o in tiles)
        diff = abs(owned_sum - row["predicted"])
        need(diff <= 1e-9 + 1e-12 * row["predicted"], "owned tile mass differs from stitched count")
        output.append({"image_id": row["image_id"], "tiles": len(tiles), "owned_tile_mass_sum": owned_sum,
                       "stitched_mass": row["predicted"], "owned_stitched_error": diff,
                       "max_game_partition_mass_error": row["mass_error"]})
    return output


def report(summary, paired, models, resources):
    lines = ["# LC-027A · Matched B-Density and U-Density", "", "**COMPLETE / READY_FOR_REVIEW**.", "",
             "One U-Density E80 model scored 182 official SHA images once. B-Density uses its reviewed archival predictions.",
             "Both models use the same cleaned density targets, training schedule, step-specific LoopNorms, time gates and",
             "ownership evaluator. U adds three independently parameterized attention/FFN sets.", "",
             "| Arm | Original MAE | RMSE | MSE | Bias | Pred. total | GT total | GAME0 | GAME1 | GAME2 | GAME3 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        if r["group"] == "all":
            keys = ("mae", "rmse", "mse", "bias", "predicted_total", "original_gt", "game0", "game1", "game2", "game3")
            lines.append(f"| {r['arm']} | " + " | ".join(f"{r[k]:.6f}" for k in keys) + " |")
    lines.extend(["", "| U minus B | Difference | Nominal 95% CI |", "|---|---:|---:|"])
    for r in paired:
        if r["group"] == "all":
            lines.append(f"| {r['metric']} | {r['u_minus_b']:+.6f} | [{r['ci025']:+.6f}, {r['ci975']:+.6f}] |")
    lines.extend(["", "| Arm | Parameters | Final FLOPs/tile | Median ms/image | P95 ms/image | Peak eval reserved bytes |",
                  "|---|---:|---:|---:|---:|---:|"])
    for arm, model in models.items():
        res = resources[arm]
        lines.append(f"| {arm} | {model['parameters']:,} | {model['dense_final_only']:,} | "
                     f"{res['ms_median']:.2f} | {res['ms_p95']:.2f} | {res['peak_reserved_bytes']:,} |")
    all_pairs = {r["metric"]: r for r in paired if r["group"] == "all"}
    delta_mae, delta_rmse = (all_pairs[name]["u_minus_b"] for name in ("mae", "rmse"))
    if all(all_pairs[name]["ci975"] < 0 for name in ("mae", "rmse")):
        interpretation = "U improved both count metrics on this cohort, with both paired intervals below zero. Review that gain against its larger parameter count before changing the primary model."
    elif all(all_pairs[name]["ci025"] > 0 for name in ("mae", "rmse")):
        interpretation = "B had lower count error on both metrics, with both paired intervals above zero for U minus B. B also uses fewer parameters."
    else:
        interpretation = "The paired count intervals do not establish a joint advantage. Retain the current B-Density primary pending owner review."
    lines.extend(["", f"U minus B changes MAE by {delta_mae:+.2f} and RMSE by {delta_rmse:+.2f}. {interpretation}",
                  "Nominal dense FLOPs describe equal 512-tile operator scopes. Timing includes loading and native inference but",
                  "excludes archive writing. The two sweeps happened in separate runs. Confidence intervals resample paired",
                  "images 2,000 times at seed 2000 and are conditional on one seed and a previously observed benchmark.",
                  "", "[Metrics by density](results/metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · "
                  "[Per-image predictions](results/per_image.csv) · [Mass conservation](results/mass_conservation.csv) · "
                  "[Training](training.md) · [Evidence inventory](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def archive(run, source):
    root, src = DEST / "results", run / "official"
    root.mkdir()
    for name in ("eval.exit", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, root / name)
    save_gzip(run / "eval.log", root / "eval.log.gz")
    for name in ("binding.json", "scope.json"):
        if (src / name).is_file():
            copyfile(src / name, root / name)
    success = (run / "eval.exit").read_text().strip() == "0"
    summary = []
    if success:
        frozen, official = read(FREEZE), read(EVAL)
        binding, scope = read(src / "binding.json"), read(src / "scope.json")
        need(binding["freeze"] == evidence_ref(EVAL) and scope["model_images"] == binding["max_model_images"] == 182
             and scope["ordered_models"] == binding["order"] == list(ARMS)
             and scope["gpu_seconds"] + read(run / "training/progress.json")["gpu_budget_seconds_used"] <= CAP
             and official["models"]["UD"]["ema_step"] == UPDATES and baseline() == frozen["baseline"],
             "U-Density evaluation scope or baseline binding differs")
        cohort, assets = verified_official(source, frozen)
        need(assets == official["test_assets"], "frozen evaluation assets differ")
        control_source = PRIOR / "results/D/density"
        u_source = src / "UD/density"
        control = density_ledger(control_source, None, cohort, frozen)
        new = density_ledger(u_source, root / "density", cohort, frozen)
        summary, paired, images = score(control, new, len(cohort))
        prior = read(PRIOR / "results/evidence.json")["point_estimates"]["D-density"]
        b = summary[0]
        need(all(np.isclose(b[key], prior[old], atol=1e-12, rtol=0)
                 for key, old in (("mae", "original_mae"), ("rmse", "original_rmse"), ("bias", "bias"))),
             "archived B-Density metric parity failed")
        for name, rows in (("metrics.csv", summary), ("paired_bootstrap.csv", paired), ("per_image.csv", images),
                           ("mass_conservation.csv", conservation(u_source, new))):
            table(root / name, rows)
        resources = {"B": read(PRIOR / "results/D/resources.json"), "U": read(src / "UD/resources.json")}
        for arm, info in resources.items():
            info["native_images_per_second"] = info["images"] / info["seconds"]
        write_json(root / "resources.json", resources)
        models = {"B": read(PRIOR / "evaluation_freeze.json")["models"]["D"], "U": official["models"]["UD"]}
        report(summary, paired, models, resources)
    else:
        if src.exists():
            copytree(src, root / "partial_official")
        (DEST / "results.md").write_text("# LC-027A\n\n**BLOCKED**. See [evaluation log](results/eval.log.gz).\n")
    write_json(root / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED",
        "grouped_metrics": summary, "files": {p.relative_to(root).as_posix(): evidence_ref(p)
                                              for p in sorted(root.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        need(baseline() == read(FREEZE)["baseline"], "baseline changed before official freeze")
        freeze_eval(args.run, args.source, destination=DEST, arms=ARMS, issue=109)
    elif args.phase == "gpu":
        gpu(args.run, args.source, destination=DEST, arms=ARMS)
    else:
        archive(args.run, args.source)
