"""Verify both sealed train-only endpoints and evaluate official SHA once."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile, copytree
from time import perf_counter

import torch

from loopcrowd.experiment import state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from scripts.archive_lc014a import save_gzip
from scripts.archive_lc015b import ledger, measured
from scripts.eval_lc012a_loopcrowd import _shanghai_points, evaluate_models
from scripts.eval_lc019a import FP_TYPES
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc018a import synthetic
from scripts.eval_lc021a import subtypes, trained_models
from scripts.run_lc021a import BUDGET_SECONDS, CUTOFF, check_binding, check_headroom
from scripts.run_lc022a import ARMS, DERIVED, DEST, FREEZE, local_metadata


EVAL_FREEZE = DEST / "evaluation_freeze.json"
EFFECTS = {"B-U": {"B": 1, "U": -1}}
EXPECTED_GT = (78970, 78862)
IMAGES = 182


def verified_official(source, frozen):
    need(evidence_ref(source) == frozen["historical_manifest"], "historical official source manifest changed")
    records = read_manifest(DERIVED, splits=("test",))
    need(len(records) == IMAGES and records == read_manifest(source, splits=("test",)),
         "official order or membership changed")
    assets = local_metadata(records, source)
    need(assets == frozen["assets"]["test"], "official assets differ from the training freeze")
    cohort = []
    for record in records:
        image = Path(record.image_path)
        annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        cohort.append((record, _shanghai_points(annotation)))
    totals = (sum(len(points) for _, points in cohort), sum(len(record.points) for record, _ in cohort))
    need(totals == EXPECTED_GT,
         "original and cleaned official GT totals differ")
    return cohort, assets


def freeze_eval(source, run, *, destination=DEST, issue=99, arms=ARMS):
    train_freeze, eval_freeze = destination / "freeze.json", destination / "evaluation_freeze.json"
    frozen = read(train_freeze)
    revision = check_binding(frozen, derived=DERIVED)
    training = read(run / "training/progress.json")
    cap = frozen["gpu_seconds_cap_including_evaluation"]
    remaining = cap - training["gpu_budget_seconds_used"]
    need(not eval_freeze.exists() and remaining > 0, "missing evaluation budget or existing freeze")
    _, assets = verified_official(source, frozen)
    models = {}
    for arm, model, facts in trained_models(run, frozen, destination=destination, arms=arms, train_images=299):
        proof = [synthetic(model, frozen["plans"][arm]["config"], "U" if arm == "U" else "F", precision)
                 for precision in ("fp32", "bf16")]
        models[arm] = facts | {"synthetic": proof}
    need(list(models) == list(arms), "checkpoint registry is incomplete")
    write_json(eval_freeze, {"issue": issue, "training_archive_commit": revision, "training_freeze": evidence_ref(train_freeze),
        "training_evidence": evidence_ref(destination / "training/evidence.json"), "source_manifest": evidence_ref(source),
        "derived_manifest": frozen["derived_manifest"], "models": models, "order": list(arms), "test_assets": assets,
        "raw_gt": 78970, "cleaned_gt": 78862, "oob": 108, "count_strict": CUTOFF, "raw_strict": .05,
        "density_tertiles": frozen["density_tertiles"], "tile": 512, "overlap": 128, "precision": "bf16",
        "remaining_gpu_seconds": remaining, "max_model_images": IMAGES * len(arms),
        "bootstrap": {"draws": 2000, "seed": 2000}, "no_internal_evaluation": True, "sha_official": "182 authorized official images"})
    print(f"{len(models)} E{models['B']['epoch']}/{models['B']['ema_step']} EMA endpoints and 182 test images frozen.", flush=True)


def evaluate(source, run, *, destination=DEST, arms=ARMS, min_gib=8):
    train_freeze, eval_freeze = destination / "freeze.json", destination / "evaluation_freeze.json"
    training = read(train_freeze)
    revision = check_binding(training, derived=DERIVED)
    frozen = read(eval_freeze)
    scope_images = IMAGES * len(arms)
    git("merge-base", "--is-ancestor", frozen["training_archive_commit"], revision)
    need(frozen["training_freeze"] == evidence_ref(train_freeze)
         and frozen["training_evidence"] == evidence_ref(destination / "training/evidence.json")
         and frozen["order"] == list(arms) and frozen["max_model_images"] == scope_images
         and frozen["count_strict"] == CUTOFF, "official evaluation freeze differs")
    cohort, assets = verified_official(source, training)
    need(assets == frozen["test_assets"], "pre-evaluation official cohort changed")
    models = {}
    for arm, model, facts in trained_models(run, training, destination=destination, arms=arms, train_images=299):
        need(all(frozen["models"][arm][k] == v for k, v in facts.items()), f"{arm}: evaluation checkpoint differs")
        models[arm] = model, training["plans"][arm]["config"]
    need(list(models) == list(arms), "evaluation requires every bound model")
    check_headroom(min_gib=min_gib)
    start = perf_counter()
    remaining = frozen["remaining_gpu_seconds"]
    need(0 < remaining <= training["gpu_seconds_cap_including_evaluation"] <= BUDGET_SECONDS, "invalid GPU time budget")

    def check():
        need(perf_counter() - start < remaining, "reached the shared training/evaluation GPU time cap")

    output = run / "official"
    output.mkdir()
    write_json(output / "binding.json", {"commit": revision, "freeze": evidence_ref(eval_freeze), "order": list(arms),
        "max_model_images": scope_images, "training_updates": 0, "downloads": 0, "count_strict": CUTOFF})
    for arm, pair in models.items():
        check()
        torch.cuda.empty_cache()
        check_headroom(allow_self=True, min_gib=min_gib)
        one = output / arm
        one.mkdir()
        evaluate_models(one, source, revision, {arm: pair}, cohort, check=check,
                        density_boundaries=frozen["density_tertiles"], expected_images=IMAGES, expected_gt=EXPECTED_GT)
        need(state_sha(pair[0]) == frozen["models"][arm]["model_state_sha256"], f"{arm}: evaluation mutated state")
    check()
    write_json(output / "scope.json", {"model_images": scope_images, "ordered_models": list(models),
                                      "gpu_seconds": perf_counter() - start, "training_updates": 0})


def report(target, rows, groups, binding, scope):
    with (target / "paired_bootstrap.csv").open() as f:
        paired = {r["metric"]: r for r in csv.DictReader(f) if r["group"] == "all"}
    metrics = ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse", "game0", "game1", "game2", "game3", "local_nap")
    lines = ["# LC-022A · F4-B versus U4 on official SHA", "", "**COMPLETE / READY_FOR_REVIEW**.", "",
        "Both models trained from the cached ImageNet initialization on the same 299 retained SHA training images.",
        "The approved exclusion removed train/IMG_121. The official 182-image test set retained test/IMG_98.",
        "Each model completed 6,000 updates with zero validation sweeps. Each fixed E40 EMA + live BN endpoint",
        "scored the official images once. This is independent SHA training. Prior work audited official labels and ran",
        "internal SHA pilots. See the exposure audit for the scope of available historical evidence.", "",
        f"Evaluator revision `{binding['commit']}`. Recorded {scope['model_images']} model-image traversals.", "",
        "| Model | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm, row in rows.items():
        values = [row[k] for k in metrics]
        values.insert(2, row["official_rmse"] ** 2)
        lines.append(f"| {arm} | " + " | ".join(f"{v:.6f}" for v in values) + " |")
    count_better = all(rows["B"][key] < rows["U"][key] for key in metrics[:2])
    ap_better = rows["B"]["local_nap"] > rows["U"]["local_nap"]
    lines.extend(["", f"B has lower original MAE and RMSE at the point estimate **{'yes' if count_better else 'no'}**.",
        f"B has higher pooled local nAP at the point estimate **{'yes' if ap_better else 'no'}**.",
        "", "| B minus U | Difference | Nominal 95% CI |", "|---|---:|---:|"])
    for key in ("official_mae", "official_rmse", "local_nap"):
        row = paired[key]
        lines.append(f"| {key} | {float(row['estimate']):+.6f} | [{float(row['q025']):+.6f}, {float(row['q975']):+.6f}] |")
    frozen = read(EVAL_FREEZE)
    lines.extend(["", "| Model | Parameters | Final-only FLOPs, 512 tile | Midpoint/final FLOPs |",
        "|---|---:|---:|---:|"])
    for arm, model in frozen["models"].items():
        lines.append(f"| {arm} | {model['parameters']:,} | {model['dense_final_only']:,} | {model['dense_midpoint_final']:,} |")
    lines.extend(["", "| Model | High-density SSE / 182 | TP | FP | FN | Duplicate FP | Near-localization FP | Background FP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|"])
    for row in groups:
        if row["group"] == "high":
            values = " | ".join(str(row[k]) for k in ("tp", "fp", "fn", *FP_TYPES))
            lines.append(f"| {row['arm']} | {row['mse_contribution_to_all_182']:.6f} | {values} |")
    lines.extend(["", "Original counts use 78,970 labels. Clean metrics and GAME use 78,862 labels, omitting 108",
        "out-of-frame annotations. Original spatial GAME is undefined for those annotations. Pooled local nAP",
        "uses cleaned GT and the raw candidate order. Count >.31 and raw >.05 were fixed before evaluation.",
        "The paired bootstrap uses 2,000 resamples with seed 2000 and recomputes pooled AP per draw.",
        "Intervals quantify paired image sampling under a single training seed. B and U differ in several architectural choices.",
        "", "For historical SHB context only, B and U scored 16.667722/25.704935/.352932 and 17.142405/28.787689/.357209",
        "respectively on original MAE/RMSE and local nAP.", "",
        "[Training archive](training/evidence.json) · [Exposure audit](data_audit.json) · [Evaluation freeze](evaluation_freeze.json)",
        "[Grouped metrics](results/official_metrics.csv) · [Paired intervals](results/paired_bootstrap.csv) · "
        "[FP and MSE decomposition](results/official_density_decomposition.csv) · [Native inventory](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {"B_lower_both_original_count_errors": count_better, "B_higher_local_nap": ap_better,
            "B_improves_all_three": count_better and ap_better}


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
             and scope["model_images"] == sum(actual.values()) == 364 and actual == dict.fromkeys(ARMS, IMAGES)
             and scope["gpu_seconds"] <= frozen["remaining_gpu_seconds"], "actual GPU evaluation scope differs")
        cohort, _ = verified_official(source, read(FREEZE))
        recovered = {}
        for arm in ARMS:
            outer = src / arm
            provenance = read(outer / "execution.json")
            need(provenance["commit"] == binding["commit"] and provenance["ordered_models"] == [arm]
                 and provenance["training_updates"] == provenance["downloads"] == 0, f"{arm}: evaluator provenance differs")
            recovered[arm] = ledger(arm, outer / arm, target / arm, cohort, frozen["models"],
                                    reused=False, count_cutoff=CUTOFF, expected_images=IMAGES)
            copyfile(outer / "execution.json", target / arm / "execution.json")
        groups = subtypes(target, recovered, cohort)
        rows = measured(recovered, frozen["models"], target, arms=ARMS, contrasts=EFFECTS, write_internal=False)
        decision = report(target, rows, groups, binding, scope)
    else:
        if src.is_dir():
            copytree(src, target / "partial_official")
        (DEST / "results.md").write_text("# LC-022A official SHA evaluation\n\n**PARTIAL / STOP**. See the saved evaluation log.\n")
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
