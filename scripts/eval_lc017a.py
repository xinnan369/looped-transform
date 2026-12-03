"""Freeze, score and archive the one-time LC-017A SHB official batch."""

import argparse
import csv
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip
from scripts.archive_lc015b import ledger, measured
from scripts.eval_lc012a_loopcrowd import evaluate_models
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git, historical, official_cohort
from scripts.run_lc017a import BASE, DEST, gpu_gate, parity, verify_training


TRAIN_FREEZE = DEST / "freeze.json"
EVAL = Path("reports/LC-017A-official")
EVAL_FREEZE = EVAL / "freeze.json"
NEW = {"F4": 4, "V4": 4, "V2": 2, "V3": 3}
ALL = (*NEW, "A", "U")
PRIOR = Path("reports/LC-016A-official/results")
EFFECTS = {f"{left}-{right}": {left: 1, right: -1} for left, right in
           (("V4", "F4"), ("F4", "A"), ("F4", "U"), ("V4", "A"), ("V4", "U"), ("V2", "V4"), ("V3", "V4"))}
METRICS = ("official_mae", "official_rmse", "local_nap")


def prior_cohort(manifest):
    cohort = official_cohort(manifest)
    earlier = read(PRIOR.parent / "freeze.json")
    need(earlier["image_sha256"] == read(Path("reports/LC-015B/freeze.json"))["test_image_sha256"]
         and [(r.image_id, len(o), len(r.points)) for r, o in cohort] ==
             [(r["id"], r["official_gt"], r["cleaned_gt"]) for r in earlier["images"]],
         "official cohort changed since reviewed PR #87")
    return cohort, earlier


def load_training(run):
    sealed = read(DEST / "training/evidence.json")
    need(sealed["status"] == "COMPLETE" and sealed["run"] == str(run), "training archive incomplete")
    models, facts = {}, {}
    for arm, model, config, info in verify_training(run, TRAIN_FREEZE):
        need(info == sealed["models"][arm], f"{arm}: training archive binding changed")
        parity(model)
        models[arm] = model, config
        facts[arm] = info
    return models, facts


def verified_reuse(cohort):
    # The original LC-015B archives contain the sealed prediction bytes.
    history = historical(cohort)
    previous = read(PRIOR / "evidence.json")
    for arm in ("A", "U"):
        folder = PRIOR / arm
        binding = read(folder / "source.json")
        need(binding["checkpoint"]["checkpoint_sha256"] == history[arm]["checkpoint_sha256"]
             and binding["checkpoint"]["model_state_sha256"] == history[arm]["model_state_sha256"]
             and file_sha(folder / "predictions.jsonl") == history[arm]["index_sha256"],
             f"{arm}: historical checkpoint or prediction bytes differ between PRs #84 and #87")
        old_refs = {name.split("/")[-1]: ref for name, ref in previous["files"].items()
                    if name.startswith(f"{arm}/native/")}
        current = Path(history[arm]["archive"]) / "native"
        need(len(old_refs) == 316 and all(evidence_ref(current / name) == ref for name, ref in old_refs.items()),
             f"{arm}: sealed native outputs changed since PR #87")
    return history


def freeze(manifest, run):
    head = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, head)
    need(not git("status", "--porcelain"), "evaluation freeze requires clean completed training archive")
    cohort, earlier = prior_cohort(manifest)
    _, training = load_training(run)
    registry = verified_reuse(cohort)
    costs = read(TRAIN_FREEZE)["flops_per_native_512"]
    for label, depth in NEW.items():
        c = costs[str(depth)]
        registry[label] = training[label[0]] | {"depth": depth, "all_stage_readout_count": depth,
            "dense_final_only": c["final_only"]["dense_flops"], "dense_four_readout": c["all_stage_readouts"]["dense_flops"],
            "forward_costs": c}
    EVAL.mkdir()
    write_json(EVAL_FREEZE, {"task": "LC-017A SHB official evaluation only", "issue": 88,
        "training_archive_head": head, "reviewed_base": BASE, "train_run": str(run),
        "training_freeze_sha256": file_sha(TRAIN_FREEZE), "torch": torch.__version__,
        "manifest": evidence_ref(manifest), "image_sha256": earlier["image_sha256"], "images": earlier["images"],
        "original_gt": 39208, "cleaned_gt": 39121, "oob": 87, "max_new_images": 1264,
        "new_order": list(NEW), "loop_counts": NEW, "tile": 512, "overlap": 128, "precision": "bf16",
        "strict_count_score": .30, "strict_candidate_floor": .05, "bootstrap": {"draws": 2000, "seed": 2000},
        "historical": ["A", "U"], "downloads": 0, "optimizer_updates": 0, "sha_official": "sealed",
        "models": registry})


def evaluate(manifest, run):
    current = git("rev-parse", "HEAD")
    frozen = read(EVAL_FREEZE)
    git("merge-base", "--is-ancestor", frozen["training_archive_head"], current)
    need(not git("status", "--porcelain") and frozen["train_run"] == str(run) and frozen["new_order"] == list(NEW)
         and frozen["loop_counts"] == NEW and frozen["training_freeze_sha256"] == file_sha(TRAIN_FREEZE)
         and torch.__version__ == frozen["torch"], "evaluation binding changed")
    cohort, earlier = prior_cohort(manifest)
    need(frozen["images"] == earlier["images"] and frozen["image_sha256"] == earlier["image_sha256"]
         and frozen["manifest"] == evidence_ref(manifest), "frozen official test cohort differs")
    models, info = load_training(run)
    for label in NEW:
        need(all(frozen["models"][label][k] == v for k, v in info[label[0]].items()),
             f"{label}: cannot reproduce the frozen checkpoint")
    gpu_gate()
    output = run / "official"
    output.mkdir()
    write_json(output / "binding.json", {"revision": current, "freeze_sha256": file_sha(EVAL_FREEZE),
        "new_order": list(NEW), "loop_counts": NEW, "max_new_images": 1264, "downloads": 0, "optimizer_updates": 0})
    evaluate_models(output, manifest, current, {name: models[name[0]] for name in NEW}, cohort, loop_counts=NEW)


def report(target, result, resources):
    with (target / "paired_bootstrap.csv").open() as stream:
        rows = {(r["contrast"], r["metric"]): r for r in csv.DictReader(stream) if r["group"] == "all"}
    fixed, variable, u = (result[key] for key in ("F4", "V4", "U"))
    joint = (variable["official_mae"] < fixed["official_mae"] and variable["official_rmse"] < fixed["official_rmse"]
             and variable["local_nap"] >= fixed["local_nap"])
    beats_u = [name for name in ("F4", "V4") if result[name]["official_mae"] < u["official_mae"]
               and result[name]["official_rmse"] < u["official_rmse"] and result[name]["local_nap"] > u["local_nap"]]
    lines = ["# LC-017A · SHB official evaluation", "", "**COMPLETE / READY_FOR_REVIEW**. "
        "F4, V4, V2 and V3 each use one official sweep of the same 316 images. A and U reuse 632 historical predictions.",
        "", f"Primary V4/F4 joint point-estimate gate: **{'PASS' if joint else 'NO JOINT WIN'}**. "
        f"F4/V4 beating historical U on all three primary metrics: {', '.join(beats_u) or 'none'}.", "",
        "| Arm | Original MAE | Original RMSE | Cleaned MAE | Cleaned RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Local nAP |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    point_keys = ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse",
                  "game0", "game1", "game2", "game3", "local_nap")
    for arm in ALL:
        lines.append(f"| {arm} | " + " | ".join(f"{result[arm][m]:.6f}" for m in point_keys) + " |")
    lines.extend(["", "Original counts use 39,208 GT. Cleaned counts and GAME remove 87 OOB points. "
        "Original GAME(1–3) are unavailable. Local nAP is the project's pooled raw-pool AP on cleaned GT.",
        "", "| Contrast | Original MAE Δ [95% CI] | Original RMSE Δ [95% CI] | Local nAP Δ [95% CI] |",
        "|---|---:|---:|---:|"])
    for contrast in EFFECTS:
        estimates = [rows[contrast, m] for m in METRICS]
        lines.append(f"| {contrast} | " + " | ".join(f"{float(r['estimate']):+.5f} "
            f"[{float(r['q025']):+.5f}, {float(r['q975']):+.5f}]" for r in estimates) + " |")
    lines.extend(["", "| Model | Params | Nominal final-only FLOPs 512 | Nominal FLOPs all-stage readouts | New sweep seconds |",
        "|---|---:|---:|---:|---:|"])
    for arm in ALL:
        r = result[arm]
        time = f"{resources[arm]:.2f}" if arm in resources else "historical"
        lines.append(f"| {arm} | {r['parameters']:,} | {r['nominal_dense_final_only_flops_512']:,} | "
                     f"{r['nominal_dense_all_readout_flops_512']:,} | {time} |")
    lines.extend(["", "Each all-stage diagnostic decodes each executed call (2 for V2, 3 for V3, 4 for the other rows). "
        "Final-only HQR also decodes midpoint geometry. Sweep times describe this session.",
        "", "F and V match updates and crop exposure, with different realized training FLOPs. "
        "V2 and V3 are fixed secondary comparisons. Intervals use 2,000 paired image resamples, seed 2000, "
        "with pooled AP recomputed for each draw. SHB has already been used for architecture screening. "
        "These intervals quantify image-sampling variation for one training seed. SHA remains sealed.",
        "", "[Density, bias, TP/FP/FN and metrics](results/official_metrics.csv) · "
        "[Paired intervals](results/paired_bootstrap.csv) · [Freeze](freeze.json) · [Native SHA-256 inventory](results/evidence.json)"])
    (EVAL / "results.md").write_text("\n".join(lines) + "\n")
    return {"primary_joint_win": joint, "primary_arms_beating_u_all_three": beats_u}


def archive(manifest, run):
    source = run / "official"
    target = EVAL / "results"
    target.mkdir()
    for name in ("eval.exit.status", "eval.started_at.txt", "eval.ended_at.txt"):
        copyfile(run / name, target / name)
    save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "execution.json"):
        if (source / name).is_file():
            copyfile(source / name, target / name)
    counts = {arm: len(list((source / arm).glob("*.npz"))) for arm in NEW}
    success = (run / "eval.exit.status").read_text().strip() == "0"
    result, decision = {}, {}
    if success:
        binding = read(source / "binding.json")
        execution = read(source / "execution.json")
        need(binding["freeze_sha256"] == file_sha(EVAL_FREEZE) and counts == dict.fromkeys(NEW, 316)
             and execution["ordered_models"] == list(NEW) and execution["loop_counts"] == NEW
             and execution["commit"] == binding["revision"]
             and execution["training_updates"] == execution["downloads"] == 0, "official execution scope differs")
        cohort, _ = prior_cohort(manifest)
        registry = read(EVAL_FREEZE)["models"]
        data, resources = {}, {}
        for arm in ALL:
            reuse = arm in ("A", "U")
            directory = Path(registry[arm]["archive"]) if reuse else source / arm
            data[arm] = ledger(arm, directory, target / arm, cohort, registry,
                               native=directory / "native" if reuse else None, reused=reuse)
            if not reuse:
                resources[arm] = read(directory / "resources.json")["sweep_wall_seconds_including_exports"]
        result = measured(data, registry, target, arms=ALL, contrasts=EFFECTS,
                          write_internal=False, all_readout_column=True)
        prior = read(PRIOR / "evidence.json")["result"]
        for arm in ("A", "U"):
            np.testing.assert_allclose([result[arm][m] for m in METRICS], [prior[arm][m] for m in METRICS], atol=1e-12, rtol=0)
        decision = report(target, result, resources)
    else:
        for arm in NEW:
            if (source / arm).is_dir():
                copytree(source / arm, target / arm)
        (EVAL / "results.md").write_text("# LC-017A · SHB official evaluation\n\n**PARTIAL / STOP**. "
                                         f"Exports: {counts}. [Execution log](results/eval.log.gz)\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "PARTIAL / STOP",
        "counts": counts, "new_native_total": sum(counts.values()), "result": result, "decision": decision,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    {"freeze": freeze, "gpu": evaluate, "archive": archive}[args.phase](args.manifest, args.run)
