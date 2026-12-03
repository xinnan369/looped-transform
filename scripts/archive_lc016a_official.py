"""Recompute the fixed SHB official contrasts and archive all native evidence."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.archive_lc015b import ledger, measured
from scripts.archive_lc016a import ALL as FACTORIAL, CONTRASTS
from scripts.prepare_lc014a import need
from scripts.run_lc016a_official import ARMS, DEST, HISTORICAL, PRIOR, TRAIN, official_cohort, read


ALL = (*FACTORIAL, "U")
EFFECTS = {key: {arm: weight for arm, weight in zip(FACTORIAL, weights, strict=True) if weight}
           for key, weights in CONTRASTS.items()} | {f"{arm}-U": {arm: 1, "U": -1} for arm in FACTORIAL}
COMMON = {"cleaned_mae": "mae", "cleaned_rmse": "rmse", "game0": "game0", "game1": "game1",
          "game2": "game2", "game3": "game3", "local_nap": "local_nap"}
TOP = ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse", "game0", "game1", "game2", "game3", "local_nap")


def csv_rows(path):
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def compare_development(target, current):
    dev = {row["arm"]: row for row in csv_rows(TRAIN / "results/e40_metrics.csv") if row["group"] == "all"}
    u = next(row for row in csv_rows(PRIOR / "results/internal_e40_e36_40.csv") if row["model"] == "U")
    dev["U"] = {"mae": u["e40_mae"], "rmse": u["e40_rmse"], "local_nap": u["e40_local_nap"],
                "game0": u["e40_mae"]}
    comparison = []
    for arm in ALL:
        for metric, key in COMMON.items():
            value = float(dev[arm][key]) if key in dev[arm] else None
            comparison.append({"model": arm, "metric": metric, "development": value,
                "official_cleaned": current[arm][metric],
                "official_minus_dev": current[arm][metric] - value if value is not None else None})
    table(target / "development_vs_official.csv", comparison)
    previous = {(row["contrast"], row["metric"]): row for row in csv_rows(TRAIN / "results/paired_bootstrap.csv")
                if row["group"] == "all"}
    contrasts = []
    for row in csv_rows(target / "paired_bootstrap.csv"):
        effect, metric = row["contrast"], row["metric"]
        if row["group"] != "all" or metric not in COMMON:
            continue
        key = COMMON[metric]
        terms = EFFECTS[effect]
        point = sum(weight * float(dev[arm][key]) for arm, weight in terms.items()) if all(
            key in dev[arm] for arm in terms) else None
        earlier = previous.get((effect, key), {})
        if earlier:
            np.testing.assert_allclose(float(earlier["estimate"]), point, rtol=0, atol=1e-12)
        contrasts.append({"contrast": effect, "metric": metric, "development": point,
            "development_q025": earlier.get("q025"), "development_q975": earlier.get("q975"),
            "official_cleaned": row["estimate"], "official_q025": row["q025"], "official_q975": row["q975"],
            "official_minus_dev": float(row["estimate"]) - point if point is not None else None})
    table(target / "development_vs_official_contrasts.csv", contrasts)
    return dev


def report(target, rows, dev, binding, resources):
    rank = lambda a: (rows[a]["official_mae"], rows[a]["official_rmse"], -rows[a]["local_nap"])
    frontier = [a for a in FACTORIAL if not any(
        all(x <= y for x, y in zip(rank(b), rank(a), strict=True)) and rank(b) != rank(a) for b in FACTORIAL)]
    eligible = [a for a in ARMS if rank(a)[0] < rank("A")[0] and rank(a)[1] < rank("A")[1]
                and rank(a)[2] <= rank("A")[2]]
    choice = min(eligible or frontier, key=lambda a: (*rank(a), rows[a]["parameters"]))
    prior = read(PRIOR / "results/evidence.json")["results"]
    paired = {(r["contrast"], r["metric"]): r for r in csv_rows(target / "paired_bootstrap.csv") if r["group"] == "all"}
    lines = [
        "# LC-016A · SHB official test",
        "",
        "**COMPLETE / READY_FOR_REVIEW**. B, C and D each scored 316 images once in serial. "
        "A and U use 632 sealed predictions from PRs #84 and #75. The 948 new model-image evaluations added zero updates and downloads.",
        "",
        f"Evaluation commit `{binding['revision']}`. Exit status 0. The five rows use identical image IDs and order. "
        "The original policy counts 39,208 GT points, and the cleaned policy removes 87 out-of-bounds points. "
        "Raw GAME(1–3) are unavailable because out-of-bounds labels cannot be assigned to grid cells. "
        "Raw GAME(0) equals original MAE. Both policies use the same owned count candidates at score > 0.30. "
        "Local nAP pools raw native candidates at score > 0.05 and uses cleaned GT following the existing project evaluator.",
        "",
        "| Arm | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) | Local nAP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ALL:
        lines.append(f"| {arm} | " + " | ".join(f"{rows[arm][key]:.6f}" for key in TOP) + " |")
    lines.extend(["", "## Factorial effects and uncertainty", "",
        "| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |",
        "|---|---:|---:|---:|"])
    for effect in EFFECTS:
        cells = []
        for metric in ("official_mae", "official_rmse", "local_nap"):
            r = paired[effect, metric]
            cells.append(f"{float(r['estimate']):.5f} [{float(r['q025']):.5f}, {float(r['q975']):.5f}]")
        lines.append(f"| {effect} | " + " | ".join(cells) + " |")
    lines.extend(["", "Errors favor lower values. Local nAP favors higher values. "
        "The analysis resamples paired image IDs 2,000 times with seed 2000, recomputing pooled AP for every draw. "
        "Marginal removals average over the other factor and all factorial contrasts hold LoopNorm and QP-LCU fixed. "
        "Intervals that span zero leave the direction unresolved. These intervals quantify image sampling variation for one trained seed.",
        "", "## Development and official evaluation", "",
        "| Arm | Dev MAE / RMSE / nAP | Official cleaned MAE / RMSE / nAP | Params | Dense FLOPs final / four readouts at 512 |",
        "|---|---:|---:|---:|---:|"])
    for arm in ALL:
        r = rows[arm]
        d = " / ".join(f"{float(dev[arm][k]):.6f}" for k in ("mae", "rmse", "local_nap"))
        o = " / ".join(f"{r[k]:.6f}" for k in ("cleaned_mae", "cleaned_rmse", "local_nap"))
        lines.append(f"| {arm} | {d} | {o} | {r['parameters']:,} | "
                     f"{r['nominal_dense_final_only_flops_512']:,} / {r['nominal_dense_four_readout_flops_512']:,} |")
    lines.extend(["", "The development and cleaned official columns compare different cohorts. "
        "The contrast CSV pairs models within each cohort. For development comparisons against U, it reports available point estimates "
        "from the historical metrics. A blank field marks an unavailable historical development metric or interval.",
        "", "## Prior official screening context", "",
        "| Arm | Original MAE | Original RMSE | Local nAP |",
        "|---|---:|---:|---:|"])
    for arm in ("M0", "M1", "M2", "M3"):
        r = prior[arm]
        lines.append(f"| {arm} | {r['official_mae']:.6f} | {r['official_rmse']:.6f} | {r['local_nap']:.6f} |")
    r, baseline, u = rows[choice], rows["A"], rows["U"]
    lines.extend(["", "## Candidate for later SHA review", "",
        f"Propose **{choice}** with fixed comparator U768. A/B/C/D official point-estimate Pareto frontier is "
        f"{', '.join(frontier)}. Arms improving both A count errors with nondecreasing nAP are "
        f"{', '.join(eligible) or 'none'}. The screening rule prioritizes that subset, then lowest original MAE, "
        "RMSE and higher nAP, using the Pareto frontier when the subset is empty.",
        "",
        f"{choice} minus A gives original MAE {r['official_mae']-baseline['official_mae']:+.5f}, "
        f"RMSE {r['official_rmse']-baseline['official_rmse']:+.5f}, and nAP {r['local_nap']-baseline['local_nap']:+.5f}. "
        f"Against U768 the differences are {r['official_mae']-u['official_mae']:+.5f}, "
        f"{r['official_rmse']-u['official_rmse']:+.5f}, and {r['local_nap']-u['local_nap']:+.5f}. "
        "These are single-seed estimates from a previously exposed architecture-screening benchmark, "
        "so candidate selection can capitalize on observed SHB differences. SHB was resealed after this batch. "
        "SHA official 182 remains sealed pending a separate fixed protocol.",
        "", "## Reproduction evidence", "",
        "[Freeze and ordered hashes](freeze.json) · [Execution binding](results/binding.json) · "
        "[Hash inventory](results/evidence.json) · [GPU log](results/execution.log.gz) · "
        "[Density, bias and TP/FP/FN](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · "
        "[Dev vs official rows](results/development_vs_official.csv) · "
        "[Dev vs official contrasts](results/development_vs_official_contrasts.csv)", "",
        f"New GPU sweeps including native export took {', '.join(f'{a} {resources[a]:.1f} s' for a in ARMS)}. "
        "These describe this session only."])
    (DEST / "results.md").write_text("\n".join(lines) + "\n")
    return {"candidate": choice, "pareto": frontier, "improved_over_A": eligible}


def archive(run, manifest):
    source = run / "results"
    target = DEST / "results"
    target.mkdir()
    for name in ("exit.status", "started_at.txt", "ended_at.txt"):
        copyfile(run / name, target / name)
    save_gzip(run / "execution.log", target / "execution.log.gz")
    for name in ("binding.json", "execution.json"):
        if (source / name).is_file():
            copyfile(source / name, target / name)
    success = (run / "exit.status").read_text().strip() == "0"
    result, decision = {}, {}
    actual = {a: len(list((source / a).glob("*.npz"))) for a in ARMS}
    if success:
        frozen = read(DEST / "freeze.json")
        binding = read(source / "binding.json")
        execution = read(source / "execution.json")
        need(binding["freeze_sha256"] == file_sha(DEST / "freeze.json")
             and execution["commit"] == binding["revision"]
             and execution["ordered_models"] == binding["new_order"] == list(ARMS)
             and execution["training_updates"] == execution["downloads"] == 0
             and actual == dict.fromkeys(ARMS, 316), "official evaluation scope differs")
        cohort = official_cohort(manifest)
        models = frozen["models"]
        data = {}
        resources = {}
        for arm in ALL:
            reused = arm in HISTORICAL
            folder = Path(models[arm]["archive"]) if reused else source / arm
            data[arm] = ledger(arm, folder, target / arm, cohort, models,
                               native=folder / "native" if reused else None, reused=reused)
            if reused:
                need(file_sha(folder / "predictions.jsonl") == models[arm]["index_sha256"],
                     f"{arm}: archived history changed")
            else:
                resources[arm] = read(folder / "resources.json")["sweep_wall_seconds_including_exports"]
        result = measured(data, models, target, arms=ALL, contrasts=EFFECTS)
        prior = read(PRIOR / "results/evidence.json")["results"]
        for arm, label in HISTORICAL.items():
            np.testing.assert_allclose([result[arm][k] for k in TOP], [prior[label][k] for k in TOP], rtol=0, atol=1e-12)
        decision = report(target, result, compare_development(target, result), binding, resources)
    else:
        for arm in ARMS:
            if (source / arm).is_dir():
                copytree(source / arm, target / arm)
        (DEST / "results.md").write_text("# LC-016A · SHB official test\n\n**PARTIAL / STOP**\n\n"
            f"Native exports after the failed attempt: {actual}. See the archived execution log.\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "PARTIAL / STOP",
        "run_root": str(run), "new_native_exports": actual, "new_native_total": sum(actual.values()),
        "result": result, "decision": decision,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    args = parser.parse_args()
    archive(args.run, args.manifest)
