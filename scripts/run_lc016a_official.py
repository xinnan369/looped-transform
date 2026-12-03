"""Freeze and execute the one authorized LC-016A official SHB sweep."""

import argparse
import csv
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.eval_lc012a_loopcrowd import test_records, evaluate_models
from scripts.prepare_lc014a import need
from scripts.run_lc015b import (ALL as PRIOR_ARMS, HISTORICAL as PRIOR_CHECKPOINTS, MANIFEST,
                               fixture_metrics, load_case, observed_trajectory, read)
from scripts.run_lc016a import ARMS


TRAIN = Path("reports/LC-016A")
PRIOR = Path("reports/LC-015B")
DEST = Path("reports/LC-016A-official")
TRAIN_HEAD = "d1b97d72e49176bc766705fc83fd1fda5287a8af"
PRIOR_HEAD = "4aa387ce126805ebcb04e3ced0567aca30fde205"
HISTORICAL = {"A": "M4", "U": "U"}


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def training_models(run):
    trained = TRAIN / "results"
    freeze = read(TRAIN / "freeze.json")
    binding = read(trained / "binding.json")
    archive = read(trained / "evidence.json")
    need((run / "exit.status").read_text().strip() == "0" and archive["status"] == "COMPLETE / READY_FOR_REVIEW"
         and archive["binding"] == binding == read(run / "results/binding.json")
         and binding["official_test_used"] is False and binding["freeze_sha256"] == file_sha(TRAIN / "freeze.json")
         and binding["order"] == list(ARMS) and read(trained / "progress.json")["status"] == "completed",
         "PR #86 training archive or execution binding differs")
    for arm in ARMS:
        case = run / "results" / arm
        ref = read(trained / arm / "checkpoint_hashes.json")["last.pt"]
        history = read(case / "history.json")
        final = history[-1]
        native = trained / arm / "native"
        seal = read(native / "progress.json")
        need(ref == evidence_ref(case / "last.pt") == seal["checkpoint"]
             and seal["code_commit"] == binding["revision"]
             and seal["manifest_sha256"] == MANIFEST
             and (seal["status"], seal["policy"], seal["epoch"], seal["ema_step"]) == ("complete", "ema", 40, 7200)
             and seal["image_index"] == final["factorial_native_ledger_index"] == evidence_ref(native / "images.jsonl"),
             f"{arm}: E40 development checkpoint or native seal differs")
        for path in native.iterdir():
            need(evidence_ref(path) == archive["files"][path.relative_to(trained).as_posix()]
                 == evidence_ref(case / "shb_e40_ema" / path.name), f"{path}: development archive differs")
        model, config, facts = load_case(case, ref["sha256"])
        plan = freeze["plans"][arm]
        need(facts["config_sha256"] == plan["config_sha256"] == seal["config_sha256"]
             and facts["training_commit"] == binding["revision"] and facts["initial_sha256"] == plan["initial_sha256"]
             and read(case / "run_manifest.json")["execution"] == "completed"
             and all(epoch["amp_skipped_updates"] == 0 for epoch in history)
             and (config["tile_size"], config["tile_overlap"], config["count_threshold"],
                  config["localization_min_score"], config["precision"]) == (512, 128, .30, .05, "bf16"),
             f"{arm}: frozen configuration differs")
        costs = fixture_metrics(model, config)
        need(all(plan[key] == value for key, value in costs.items()), f"{arm}: frozen model costs differ")
        yield arm, model, config, facts | costs | {"checkpoint_bytes": ref["bytes"], "epoch": 40,
            "ema_step": 7200, "parameter_policy": "FP32 EMA with live BN buffers",
            "internal_e36_40": observed_trajectory(case, freeze["exposure"]),
            "development_index": seal["image_index"]}


def official_cohort(manifest):
    cohort = test_records(manifest)
    expected = read(PRIOR / "freeze.json")
    ids = [record.image_id for record, _ in cohort]
    need(ids == expected["official_test_order"] and len(set(ids)) == 316
         and file_sha(manifest) == expected["manifest_sha256"]
         and all(file_sha(Path(record.image_path)) == expected["test_image_sha256"][record.image_id]
                 for record, _ in cohort), "official cohort or image SHA-256 differs from PR #84")
    return cohort


def historical(cohort):
    root = PRIOR / "results"
    evidence = read(root / "evidence.json")
    registry = read(root / "official_binding.json")["models"]
    need(evidence["status"] == "COMPLETE / READY_FOR_REVIEW" and set(registry) == set(PRIOR_ARMS)
         and evidence_ref(root / "official_binding.json") == evidence["files"]["official_binding.json"],
         "PR #84 official binding differs")
    for label in PRIOR_ARMS:
        source = root / label
        names = ("predictions.jsonl", "official_per_image.csv", "cleaned_per_image.csv",
                 "official_metrics.json", "cleaned_metrics.json", "source.json")
        for name in names:
            need(evidence_ref(source / name) == evidence["files"][f"{label}/{name}"],
                 f"{label}/{name}: prior official evidence differs")
        items = [json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()]
        for policy, total in (("official", 39208), ("cleaned", 39121)):
            with (source / f"{policy}_per_image.csv").open() as stream:
                rows = list(csv.DictReader(stream))
            need([row["image_id"] for row in rows] == [r.image_id for r, _ in cohort]
                 and sum(int(row["gt"]) for row in rows) == total, f"{label}: {policy} cohort differs")
        for i, (entry, (record, original)) in enumerate(zip(items, cohort, strict=True), 1):
            name = f"{i:03}.npz"
            need(entry["file"] == name and entry["image_id"] == record.image_id, f"{label}: order differs")
            if label not in HISTORICAL.values():
                continue
            path = source / "native" / name
            need(evidence_ref(path) == evidence["files"][f"{label}/native/{name}"]
                 == {key: entry[key] for key in ("bytes", "sha256")}, f"{path}: sealed prediction differs")
            with np.load(path, allow_pickle=False) as payload:
                xy, own = payload["final_xy_score"], payload["final_owned"]
                need(xy.shape == (len(own), 3) and own.dtype == np.bool_
                     and np.isfinite(xy).all() and (xy[:, 2] > .05).all()
                     and np.array_equal(payload["original_gt"], original)
                     and np.array_equal(payload["cleaned_gt"], record.points)
                     and len(payload["final_ids"]) == len(xy)
                     and tuple(payload["tile_bounds"][:, 2:].max(axis=0)) == (record.image_width, record.image_height),
                     f"{path}: incompatible native schema")
    need(all(registry[label]["checkpoint_sha256"] == PRIOR_CHECKPOINTS[label][2]
             for label in HISTORICAL.values()), "historical A/U checkpoint identity differs")
    return {arm: registry[label] | {"archive": str(root / label),
            "index_sha256": file_sha(root / label / "predictions.jsonl"), "images": 316}
            for arm, label in HISTORICAL.items()}


def preflight(manifest, train_run):
    revision = git("rev-parse", "HEAD")
    need(not git("status", "--porcelain"), "evaluation checkout is dirty")
    git("merge-base", "--is-ancestor", PRIOR_HEAD, TRAIN_HEAD)
    git("merge-base", "--is-ancestor", TRAIN_HEAD, revision)
    need(not git("diff", TRAIN_HEAD, "--", str(TRAIN), str(PRIOR), "src", "scripts/eval_lc012a_loopcrowd.py"),
         "historical evidence or evaluator changed")
    cohort = official_cohort(manifest)
    models = historical(cohort)
    for arm, _, _, facts in training_models(train_run):
        models[arm] = facts
        print(f"{arm}: verified E40/7200, development ledger, exact synthetic parity and costs", flush=True)
    write_json(DEST / "freeze.json", {
        "task": "LC-016A SHB official evaluation only", "issue": 85, "implementation_commit": revision,
        "training_archive_head": TRAIN_HEAD, "prior_reviewed_head": PRIOR_HEAD,
        "manifest_sha256": MANIFEST, "training_run": str(train_run), "torch": torch.__version__,
        "image_sha256": read(PRIOR / "freeze.json")["test_image_sha256"],
        "images": [{"id": r.image_id, "width": r.image_width, "height": r.image_height,
                    "official_gt": len(o), "cleaned_gt": len(r.points)} for r, o in cohort],
        "original_gt": 39208, "cleaned_gt": 39121, "oob": 87, "new_order": list(ARMS), "max_new_images": 948,
        "bootstrap": {"draws": 2000, "seed": 2000}, "tile": 512, "overlap": 128,
        "strict_count_score": .30, "strict_candidate_floor": .05, "precision": "bf16",
        "downloads": 0, "optimizer_updates": 0, "sha_official": "sealed", "models": models})


def execute(manifest, train_run, output):
    revision = git("rev-parse", "HEAD")
    frozen = read(DEST / "freeze.json")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision)
    need(not git("status", "--porcelain") and str(train_run) == frozen["training_run"]
         and torch.__version__ == frozen["torch"] and frozen["new_order"] == list(ARMS),
         "frozen evaluation checkout or runtime differs")
    cohort = official_cohort(manifest)
    models = {}
    for arm, model, config, facts in training_models(train_run):
        need(facts == frozen["models"][arm], f"{arm}: execution differs from CPU freeze")
        models[arm] = model, config
    smi = "/usr/lib/wsl/lib/nvidia-smi"
    busy = subprocess.check_output([smi, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    need(not busy and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
         and torch.cuda.mem_get_info()[0] >= 8 * 2**30 and "3090" in torch.cuda.get_device_name(0),
         f"GPU idle/BF16/headroom gate failed, compute PIDs: {busy}")
    output.mkdir()
    write_json(output / "binding.json", {"revision": revision, "freeze_sha256": file_sha(DEST / "freeze.json"),
               "new_order": list(models), "max_new_images": 948, "downloads": 0, "optimizer_updates": 0})
    evaluate_models(output, manifest, revision, models, cohort)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cpu", "gpu"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--train-run", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "cpu":
        preflight(args.manifest, args.train_run)
    elif args.output is None:
        parser.error("GPU phase requires --output")
    else:
        execute(args.manifest, args.train_run, args.output)
