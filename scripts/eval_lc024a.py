"""Archive one E80 official sweep per arm and pair with stored E40 outputs."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip
from scripts.archive_lc015b import ledger, measured
from scripts.eval_lc021a import subtypes
from scripts.eval_lc022a import evaluate, freeze_eval, verified_official
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc022a import ARMS, DEST as PRIOR, SOURCE
from scripts.run_lc024a import BASE, DEST, EPOCHS, FREEZE, UPDATES


METRICS = ("official_mae", "official_rmse", "official_mse", "cleaned_mae", "cleaned_rmse",
           "game0", "game1", "game2", "game3", "local_nap", "official_bias")
CONTRASTS = {"B80-U80": {"B80": 1, "U80": -1}, "B80-B40": {"B80": 1, "B40": -1},
             "U80-U40": {"U80": 1, "U40": -1}}


def report(target, rows, models):
    with (target / "paired_bootstrap.csv").open() as stream:
        pairs = {(r["contrast"], r["metric"]): r for r in csv.DictReader(stream) if r["group"] == "all"}
    decisions = {}
    for key, weights in CONTRASTS.items():
        a, b = weights
        counts = all(rows[a][m] < rows[b][m] for m in METRICS[:2])
        ap = rows[a]["local_nap"] > rows[b]["local_nap"]
        decisions[key] = {"both_count_errors_lower": counts, "nap_higher": ap, "all_three_improved": counts and ap}
    lines = [
        "# LC-024A · ShanghaiTech A E80 / batch 8", "", "**COMPLETE / READY_FOR_REVIEW**.", "",
        "The same 299 training images were used for B and U. Each arm completed 23,920 crop exposures",
        "and 3,040 optimizer updates over 80 epochs. At batch 8, each epoch ended with one batch of three.",
        "Compared with E40/batch 2, this doubles exposures and reduces optimizer updates by 49.33%.",
        "Both knobs changed together. The comparison screens a jointly changed recipe on the previously observed SHA benchmark.",
        "", "Each sealed E80 EMA + live BN model scored the same 182 official images once. Both E40 rows",
        "come from the reviewed LC-022A coordinate archives. Original GT totals 78,970 and cleaned GT totals 78,862.",
        "Strict count >.31 and raw >.05 carry over from LC-022A. GAME is computed on cleaned GT.",
        "", "| Arm | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP | Signed bias |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, row in rows.items():
        lines.append(f"| {arm} | " + " | ".join(f"{row[m]:.6f}" for m in METRICS) + " |")
    lines.extend(["", "| Arm | Predicted | Under / Over / Exact images | TP / FP / FN | Params | Final FLOPs | Midpoint + final FLOPs |",
                  "|---|---:|---:|---:|---:|---:|---:|"])
    for arm, row in rows.items():
        def counts(keys):
            return " / ".join(f"{row[k]:,}" for k in keys)

        numbers = counts(("undercount_images", "overcount_images", "exact_count_images"))
        labels = counts(("local_tp", "local_fp", "local_fn"))
        model = models[arm]
        lines.append(f"| {arm} | {row['predicted_heads']:,} | {numbers} | {labels} | {model['parameters']:,} | "
                     f"{model['dense_final_only']:,} | {model['dense_midpoint_final']:,} |")
    lines.extend(["", "FLOPs are nominal dense counts per 512-pixel tile. Counts above are the full 182-image totals.",
                  "", "| Paired contrast | Δ MAE [95% CI] | Δ RMSE [95% CI] | Δ local nAP [95% CI] | Δ bias [95% CI] |",
                  "|---|---:|---:|---:|---:|"])
    for contrast in CONTRASTS:
        cells = []
        for metric in ("official_mae", "official_rmse", "local_nap", "official_bias"):
            row = pairs[contrast, metric]
            cells.append(f"{float(row['estimate']):+.6f} [{float(row['q025']):+.6f}, {float(row['q975']):+.6f}]")
        lines.append(f"| {contrast} | " + " | ".join(cells) + " |")
    lines.append("")
    for comparison, d in decisions.items():
        lower, ap, all_three = ("yes" if value else "no" for value in d.values())
        lines.append(f"- {comparison} point estimates. Both count errors lower **{lower}**, higher nAP **{ap}**, "
                     f"all three improved **{all_three}**.")
    lines.extend(["", "Paired image bootstrap uses 2,000 resamples with seed 2000 and recomputes pooled AP on each draw.",
                  "Intervals are nominal and conditional on one training seed. B remains the selected architecture.",
                  "", "[Training](training.md) · [CPU/train freeze](freeze.json) · [Official freeze](evaluation_freeze.json) · "
                  "[Metrics by density](results/official_metrics.csv) · [FP and SSE decomposition](results/official_density_decomposition.csv) · "
                  "[Paired intervals](results/paired_bootstrap.csv) · [Inventory](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decisions


def historical(cohort, target, *, prior_root=PRIOR, epoch=40, base=BASE):
    root = prior_root / "results"
    inventory = read(root / "evidence.json")
    need(inventory["status"] == "COMPLETE / READY_FOR_REVIEW", f"E{epoch} evidence incomplete")
    needed = {f"{arm}/{name}" for arm in ARMS for name in (
        "predictions.jsonl", "official_per_image.csv", "cleaned_per_image.csv")}
    needed.update(f"{a}/native/{n:03}.npz" for a in ARMS for n in range(1, 183))
    needed.add("official_metrics.csv")
    for name in sorted(needed):
        need(evidence_ref(root / name) == inventory["files"][name], f"E{epoch} bytes differ: {name}")
    prior = read(prior_root / "evaluation_freeze.json")
    models = {f"{a}{epoch}": prior["models"][a] for a in ARMS}
    data = {f"{a}{epoch}": ledger(f"{a}{epoch}", root / a, None, cohort, models, native=root / a / "native", reused=True,
                            count_cutoff=.31, expected_images=182) for a in ARMS}
    write_json(target / "historical_sources.json", {"reviewed_commit": base, f"new_e{epoch}_forwards": 0,
        "inventory": evidence_ref(root / "evidence.json"), "evaluation_freeze": evidence_ref(prior_root / "evaluation_freeze.json"),
        "official_metrics": evidence_ref(root / "official_metrics.csv")})
    return data, models


def archive(source, run):
    target = DEST / "results"
    target.mkdir()
    src = run / "official"
    for name in ("eval.exit", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, target / name)
    save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "scope.json"):
        if (src / name).is_file():
            copyfile(src / name, target / name)
    success = (run / "eval.exit").read_text().strip() == "0"
    actual = {arm: len(list((src / arm / arm).glob("*.npz"))) for arm in ARMS}
    rows, decisions = {}, {}
    if success:
        frozen = read(DEST / "evaluation_freeze.json")
        binding, scope = read(src / "binding.json"), read(src / "scope.json")
        need(binding["freeze"] == evidence_ref(DEST / "evaluation_freeze.json")
             and binding["order"] == scope["ordered_models"] == list(ARMS)
             and scope["model_images"] == sum(actual.values()) == 364 and actual == dict.fromkeys(ARMS, 182)
             and scope["gpu_seconds"] <= frozen["remaining_gpu_seconds"]
             and all((frozen["models"][a]["epoch"], frozen["models"][a]["ema_step"]) == (EPOCHS, UPDATES) for a in ARMS),
             "E80 evaluation scope differs")
        cohort, _ = verified_official(source, read(FREEZE))
        recovered = {}
        for arm in ARMS:
            outer = src / arm
            provenance = read(outer / "execution.json")
            need(provenance["commit"] == binding["commit"] and provenance["ordered_models"] == [arm]
                 and provenance["training_updates"] == provenance["downloads"] == 0, f"{arm}: evaluator provenance differs")
            recovered[arm] = ledger(arm, outer / arm, target / arm, cohort, frozen["models"],
                                    reused=False, count_cutoff=.31, expected_images=182)
            copyfile(outer / "execution.json", target / arm / "execution.json")
        subtypes(target, recovered, cohort)
        old, old_models = historical(cohort, target)
        data = {f"{a}80": recovered[a] for a in ARMS} | old
        models = {f"{a}80": frozen["models"][a] for a in ARMS} | old_models
        rows = measured(data, models, target, arms=tuple(data), contrasts=CONTRASTS, write_internal=False, count_details=True)
        with (PRIOR / "results/official_metrics.csv").open() as stream:
            expected = {r["model"]: r for r in csv.DictReader(stream) if r["group"] == "all"}
        for arm in ARMS:
            np.testing.assert_allclose([rows[f"{arm}40"][m] for m in ("official_mae", "official_rmse", "local_nap")],
                                       [float(expected[arm][m]) for m in ("official_mae", "official_rmse", "local_nap")],
                                       rtol=0, atol=1e-12)
        decisions = report(target, rows, models)
    else:
        if src.is_dir():
            copytree(src, target / "partial_official")
        (DEST / "results.md").write_text("# LC-024A SHA official evaluation\n\n**BLOCKED**. See [the saved log](results/eval.log.gz).\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED",
        "new_sweeps": actual, "point_estimates": rows, "decisions": decisions,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze_eval(args.source, args.run, destination=DEST, issue=102)
    elif args.phase == "gpu":
        evaluate(args.source, args.run, destination=DEST)
    else:
        archive(args.source, args.run)
