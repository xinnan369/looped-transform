"""Verify all five sealed train-only endpoints and evaluate official SHB once."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile, copytree
from time import perf_counter

import numpy as np
import torch

from loopcrowd.experiment import state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from scripts.archive_lc014a import save_gzip, table
from scripts.archive_lc015b import GROUPS, ledger, measured
from scripts.archive_lc016a import CONTRASTS
from scripts.eval_lc012a_loopcrowd import evaluate_models, test_records
from scripts.eval_lc019a import FP_TYPES, fp_breakdown
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc018a import synthetic
from scripts.run_lc021a import (ARMS, AUDIT, BUDGET_SECONDS, CUTOFF, DERIVED, DEST, FREEZE, asset_row,
                               check_binding, check_headroom, rejection_index, seal_checkpoint)


EVAL_FREEZE = DEST / "evaluation_freeze.json"
EFFECTS = {name: {arm: x for arm, x in zip(ARMS[:4], weights, strict=True) if x}
           for name, weights in CONTRASTS.items()} | {f"{arm}-U": {arm: 1, "U": -1} for arm in ARMS[:4]}
PRIMARY = ("official_mae", "official_rmse", "local_nap")


def verified_official(source, frozen):
    need(evidence_ref(source) == frozen["historical_manifest"], "historical official source manifest changed")
    cohort = test_records(source)
    test = read_manifest(DERIVED, splits=("test",))
    need(test == [row for row, _ in cohort] and len(test) == 316, "derived test rows differ from reviewed official cohort")
    audit = read(AUDIT)
    rejected = rejection_index(audit)
    assets = [asset_row(r, audit, rejected) for r, _ in cohort]
    need(assets == frozen["assets"]["test"], "official image or annotation files differ from original freeze")
    return cohort, assets


def trained_models(run, frozen, *, destination=None, arms=ARMS, train_images=400):
    destination = DEST if destination is None else destination
    output = run / "training"
    archive = read(destination / "training/evidence.json")
    bound = read(output / "binding.json")
    sealed = read(output / "sealed.json")
    progress = read(output / "progress.json")
    need((run / "train.exit").read_text().strip() == "0" and archive["status"] == "COMPLETE" and archive["run"] == str(run)
         and archive["updates_archived"] == frozen.get("max_updates", len(arms) * 40 * ((train_images + 1) // 2))
         and list(sealed) == list(arms)
         and bound["freeze"] == evidence_ref(destination / "freeze.json") and progress["status"] == "completed"
         and archive["files"]["sealed.json"] == evidence_ref(output / "sealed.json") ==
         evidence_ref(destination / "training/sealed.json"), "official evaluation requires all published endpoint seals")
    for arm in arms:
        model, facts = seal_checkpoint(output / arm, frozen, arm, bound["commit"], train_images=train_images)
        need(all(sealed[arm][key] == value for key, value in facts.items()), f"{arm}: archived endpoint seal differs")
        yield arm, model, facts


def freeze_eval(source, run):
    frozen = read(FREEZE)
    revision = check_binding(frozen)
    training = read(run / "training/progress.json")
    remaining = BUDGET_SECONDS - training["gpu_budget_seconds_used"]
    need(not EVAL_FREEZE.exists() and remaining > 0, "missing evaluation budget or existing freeze")
    _, assets = verified_official(source, frozen)
    models = {}
    for arm, model, facts in trained_models(run, frozen):
        proof = [synthetic(model, frozen["plans"][arm]["config"], "U" if arm == "U" else "F", precision)
                 for precision in ("fp32", "bf16")]
        models[arm] = facts | {"synthetic": proof}
    need(list(models) == list(ARMS), "checkpoint registry is incomplete")
    write_json(EVAL_FREEZE, {"issue": 97, "training_archive_commit": revision, "training_freeze": evidence_ref(FREEZE),
        "training_evidence": evidence_ref(DEST / "training/evidence.json"), "source_manifest": evidence_ref(source),
        "derived_manifest": frozen["derived_manifest"], "models": models, "order": list(ARMS), "test_assets": assets,
        "raw_gt": 39208, "cleaned_gt": 39121, "oob": 87, "count_strict": CUTOFF, "raw_strict": .05,
        "density_tertiles": frozen["density_tertiles"], "tile": 512, "overlap": 128, "precision": "bf16",
        "remaining_gpu_seconds": remaining, "max_model_images": 1580,
        "bootstrap": {"draws": 2000, "seed": 2000}, "no_internal_evaluation": True, "sha_official": "sealed"})
    print("All five E40/8000 EMA checkpoints and 316 ordered test images frozen.", flush=True)


def evaluate(source, run):
    training = read(FREEZE)
    revision = check_binding(training)
    frozen = read(EVAL_FREEZE)
    git("merge-base", "--is-ancestor", frozen["training_archive_commit"], revision)
    need(frozen["training_freeze"] == evidence_ref(FREEZE)
         and frozen["training_evidence"] == evidence_ref(DEST / "training/evidence.json")
         and frozen["order"] == list(ARMS) and frozen["max_model_images"] == 1580
         and frozen["count_strict"] == CUTOFF, "official evaluation freeze differs")
    cohort, assets = verified_official(source, training)
    need(assets == frozen["test_assets"], "pre-evaluation official cohort changed")
    models = {}
    for arm, model, facts in trained_models(run, training):
        need(all(frozen["models"][arm][k] == v for k, v in facts.items()), f"{arm}: evaluation checkpoint differs")
        models[arm] = model, training["plans"][arm]["config"]
    need(list(models) == list(ARMS), "evaluation cannot proceed without all five bound models")
    check_headroom()
    start = perf_counter()
    remaining = frozen["remaining_gpu_seconds"]
    need(0 < remaining <= BUDGET_SECONDS, "invalid GPU time budget")

    def check():
        need(perf_counter() - start < remaining, "reached the shared training/evaluation GPU time cap")

    output = run / "official"
    output.mkdir()
    write_json(output / "binding.json", {"commit": revision, "freeze": evidence_ref(EVAL_FREEZE), "order": list(ARMS),
        "max_model_images": 1580, "training_updates": 0, "downloads": 0, "count_strict": CUTOFF})
    for arm, pair in models.items():
        check()
        torch.cuda.empty_cache()
        check_headroom(allow_self=True)
        one = output / arm
        one.mkdir()
        evaluate_models(one, source, revision, {arm: pair}, cohort, check=check,
                        density_boundaries=frozen["density_tertiles"])
        need(state_sha(pair[0]) == frozen["models"][arm]["model_state_sha256"], f"{arm}: evaluation mutated state")
    check()
    write_json(output / "scope.json", {"model_images": 1580, "ordered_models": list(models),
                                      "gpu_seconds": perf_counter() - start, "training_updates": 0})


def subtypes(target, data, cohort):
    per_image, groups = [], []
    for arm, (rows, _) in data.items():
        for i, (row, (record, _)) in enumerate(zip(rows, cohort, strict=True), 1):
            with np.load(target / arm / "native" / f"{i:03}.npz", allow_pickle=False) as arrays:
                xy, own = arrays["final_xy_score"], arrays["final_owned"]
                detected = xy[own & (xy[:, 2] > CUTOFF)]
                fp = fp_breakdown(np.asarray(record.points).reshape(-1, 2), detected)
            err = row["predicted"] - row["official_gt"]
            need(sum(fp.values()) == row["local_fp"] and
                 row["local_fp"] - row["local_fn"] == row["predicted"] - row["gt"], "FP/count decomposition mismatch")
            per_image.append({"arm": arm, "image_id": row["image_id"], "group": row["group"],
                "official_signed_error": err, "official_sq_error": err**2,
                "tp": row["local_tp"], "fp": row["local_fp"], "fn": row["local_fn"], **fp})
        for group in GROUPS:
            selected = [r for r in per_image if r["arm"] == arm and group in ("all", r["group"])]
            err = np.asarray([r["official_signed_error"] for r in selected], dtype=float)
            sse = int(np.square(err).sum())
            groups.append({"arm": arm, "group": group, "images": len(err), "mse": sse / len(err),
                "bias": float(err.mean()), "bias_sq": float(err.mean()**2), "error_variance": float(err.var()),
                f"mse_contribution_to_all_{len(cohort)}": sse / len(cohort), "sse": sse,
                **{k: sum(row[k] for row in selected) for k in ("tp", "fp", "fn", *FP_TYPES)}})
    table(target / "official_fp_per_image.csv", per_image)
    table(target / "official_density_decomposition.csv", groups)
    return groups


def report(target, rows, groups, binding, scope):
    vector = {arm: (rows[arm]["official_mae"], rows[arm]["official_rmse"], -rows[arm]["local_nap"]) for arm in ARMS}
    frontier = [arm for arm in ARMS if not any(all(x <= y for x, y in zip(scores, vector[arm], strict=True))
                and scores != vector[arm] for other, scores in vector.items() if other != arm)]
    beats = [arm for arm in ARMS[:4] if all(x < y for x, y in zip(vector[arm], vector["U"], strict=True))]
    with (target / "paired_bootstrap.csv").open() as f:
        paired = {(r["contrast"], r["metric"]): r for r in csv.DictReader(f) if r["group"] == "all"}
    lines = ["# LC-021A · Full-train SHB official evaluation", "",
        "**COMPLETE / READY_FOR_REVIEW**. A, B, C, D and U each trained on the same 400 official SHB training images "
        "for 8,000 updates with zero validation sweeps. The fixed E40 EMA plus live BN checkpoints then each scored the same "
        "316 official images once. The count threshold >.31 was transferred prospectively from LC-020A and the raw AP floor "
        "stayed >.05. These screening results do not confirm unseen-dataset generalization.", "",
        f"Official evaluator commit `{binding['commit']}`. {scope['model_images']:,} model-image traversals.", "",
        "| Model | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    metrics = ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse", "game0", "game1", "game2", "game3", "local_nap")
    for arm, row in rows.items():
        lines.append(f"| {arm} | " + " | ".join(f"{row[k]:.6f}" for k in metrics) + " |")
    lines.extend(["", f"Three-metric point-estimate Pareto frontier: **{', '.join(frontier)}**. Shared configurations "
        f"with lower MAE and RMSE and higher nAP than U: **{', '.join(beats) or 'none'}**.",
        "", "| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |",
        "|---|---:|---:|---:|"])
    for effect in EFFECTS:
        intervals = [paired[effect, m] for m in PRIMARY]
        lines.append(f"| {effect} | " + " | ".join(f"{float(r['estimate']):+.6f} [{float(r['q025']):+.6f}, "
                     f"{float(r['q975']):+.6f}]" for r in intervals) + " |")
    frozen = read(EVAL_FREEZE)
    lines.extend(["", "| Model | Parameters | Final-only FLOPs, 512 tile | Midpoint/final FLOPs | Four-readout FLOPs |",
                  "|---|---:|---:|---:|---:|"])
    for arm, row in rows.items():
        lines.append(f"| {arm} | {row['parameters']:,} | {row['nominal_dense_final_only_flops_512']:,} | "
                     f"{frozen['models'][arm]['dense_midpoint_final']:,} | {row['nominal_dense_four_readout_flops_512']:,} |")
    lines.extend(["", "| Model | High-density global MSE contribution | TP | FP | FN | Duplicate FP | Near-localization FP | Background FP |",
                  "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
    for row in groups:
        if row["group"] == "high":
            lines.append(f"| {row['arm']} | {row['mse_contribution_to_all_316']:.6f} | " +
                         " | ".join(str(row[k]) for k in ("tp", "fp", "fn", *FP_TYPES)) + " |")
    lines.extend(["", "Original counts use 39,208 labels. Cleaned metrics and GAME exclude the 87 audited out-of-frame points. "
        "Original spatial GAME(1–3) are unavailable on images with out-of-frame GT. Local nAP pools the raw candidate order "
        "and uses cleaned GT. The bootstrap resamples paired images 2,000 times with seed 2000, recalculating pooled AP for "
        "each draw. Confidence intervals are nominal, with no multiple-comparison adjustment and one training seed.",
        "", "A–D form the matched 2×2 factorial. U also differs in time-gating, LoopNorm, HQR and QP-LCU. The older 360-train "
        "experiments have different data exposure. FLOPs describe the stated readout scope, without a speed claim. "
        "The 182-image SHA official set remains sealed. Architecture selection is reserved for owner review.",
        "", "[Training archive](training/evidence.json) · [Evaluation freeze](evaluation_freeze.json) · "
        "[Grouped metrics](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · "
        "[FP and MSE decomposition](results/official_density_decomposition.csv) · [Native inventory](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"pareto": frontier, "shared_beating_u_all_three": beats}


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
    rows, decision = {}, {}
    actual = {arm: len(list((src / arm / arm).glob("*.npz"))) for arm in ARMS}
    if success:
        frozen = read(EVAL_FREEZE)
        binding, scope = read(src / "binding.json"), read(src / "scope.json")
        need(binding["freeze"] == evidence_ref(EVAL_FREEZE) and binding["order"] == scope["ordered_models"] == list(ARMS)
             and scope["model_images"] == sum(actual.values()) == 1580 and actual == dict.fromkeys(ARMS, 316)
             and scope["gpu_seconds"] <= frozen["remaining_gpu_seconds"], "actual GPU evaluation scope differs")
        cohort, _ = verified_official(source, read(FREEZE))
        recovered = {}
        for arm in ARMS:
            outer = src / arm
            provenance = read(outer / "execution.json")
            need(provenance["commit"] == binding["commit"] and provenance["ordered_models"] == [arm]
                 and provenance["training_updates"] == provenance["downloads"] == 0, f"{arm}: evaluator provenance differs")
            recovered[arm] = ledger(arm, outer / arm, target / arm, cohort, frozen["models"],
                                    reused=False, count_cutoff=CUTOFF)
            copyfile(outer / "execution.json", target / arm / "execution.json")
        groups = subtypes(target, recovered, cohort)
        rows = measured(recovered, frozen["models"], target, arms=ARMS, contrasts=EFFECTS, write_internal=False)
        decision = report(target, rows, groups, binding, scope)
    else:
        if src.is_dir():
            copytree(src, target / "partial_official")
        (DEST / "results.md").write_text("# LC-021A official SHB evaluation\n\n**PARTIAL / STOP**. See the saved evaluation log.\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "PARTIAL / STOP",
        "new_sweeps": actual, "point_estimates": rows, "decision": decision,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "gpu", "archive"))
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(2)
    {"freeze": freeze_eval, "gpu": evaluate, "archive": archive}[a.phase](a.source, a.run)
