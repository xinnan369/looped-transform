"""Freeze and train the authorized SHA 299/182 comparison."""

import argparse
from pathlib import Path

import numpy as np
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest, write_manifest
from scripts.audit_lc022a_overlap import audit
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc018a import synthetic
from scripts.run_lc021a import (BUDGET_SECONDS, archive, asset_row, check_binding, full_records, rejection_index,
                               run_arms, weight_binding)


BASE = "9a03afbaa03e2b71e03ac0c07d7a905017df6eec"
DEST = Path("reports/LC-022A")
FREEZE = DEST / "freeze.json"
DERIVED = DEST / "sha_train299.jsonl"
ARMS = ("B", "U")
EXCLUDED = "train/IMG_121"
KEPT = "test/IMG_98"
SOURCE = Path.home() / "loopcrowd-lc002/shanghaitech_a.jsonl"
SHB = Path("reports/LC-021A/freeze.json")


def reduced(records):
    cohort = full_records(records)
    need(sum(r.image_id == EXCLUDED and r.split == "train" for r in cohort) == 1
         and sum(r.image_id == KEPT and r.split == "test" for r in cohort) == 1,
         "authorized duplicate IDs or membership differ")
    return [r for r in cohort if r.image_id != EXCLUDED]


def local_metadata(records, source):
    rejects = read(source.with_name("shanghaitech_a_rejections.json"))
    info = {"coordinate_base": 0, "out_of_bounds_log": rejects, "annotation_sha256": {}}
    for record in records:
        image = Path(record.image_path)
        annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        info["annotation_sha256"][record.image_id] = evidence_ref(annotation)["sha256"]
    rejected = rejection_index(info)
    return [asset_row(r, info, rejected) for r in records]


def plans():
    prior = read(SHB)["plans"]
    result = {}
    for arm in ARMS:
        plan = prior[arm]
        config = plan["config"]
        seed_all(42)
        model = make_model(config, initialize=True).eval()
        params = list(model.parameters())
        need(state_sha(model) == plan["initial_sha256"] and json_digest(config) == plan["config_sha256"]
             and sum(p.numel() for p in params) == plan["parameters"]
             and len({p.data_ptr() for p in params}) == len(params)
             and state_sha(model, prefixes=("p2.", "p3.", "project.", "fuse.", "point_")) ==
             plan["common_backbone_decoder_sha256"], f"{arm}: exact #98 frozen configuration or initialization changed")
        result[arm] = plan | {"synthetic": [synthetic(model, config, "F" if arm == "B" else "U", dtype)
                                           for dtype in ("fp32", "bf16")]}
        need(state_sha(model) == plan["initial_sha256"], "synthetic probe changed initialization")
    need(result["B"]["common_backbone_decoder_sha256"] == result["U"]["common_backbone_decoder_sha256"],
         "common initial weights differ")
    return result


def freeze(source, tests):
    commit = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, commit)
    need(not git("status", "--porcelain") and not FREEZE.exists() and not DERIVED.exists(), "freeze requires clean checkout")
    current = audit(source)
    previous = read(DEST / "data_audit.json")
    need(current == previous and len(current["content_collisions"]) == 1, "reviewed overlap audit changed")
    collision = current["content_collisions"][0]
    need(collision["cross_requested_split"] and {row["id"] for row in collision["records"]} == {EXCLUDED, KEPT},
         "detected overlap differs from the authorized exclusion")
    historical = read_manifest(source)
    complete = reduced(historical)
    train, test = ([r for r in complete if r.split == split] for split in ("train", "test"))
    need((len(train), len(test)) == (299, 182) and test == [r for r in historical if r.split == "test"],
         "unexpected post-exclusion membership or test order")
    metadata = {"train": local_metadata(train, source), "test": local_metadata(test, source)}
    need(len({r["image_sha256"] for rows in metadata.values() for r in rows}) == 481, "retained image content overlaps")
    totals = {key: [sum(r[name] for r in rows) for name in ("original_gt", "cleaned_gt", "oob")]
              for key, rows in metadata.items()}
    need(totals == {"train": [162551, 162257, 294], "test": [78970, 78862, 108]}, "post-exclusion GT totals differ")
    model_plans = plans()
    trajectory = list(exposure(train, source.parent, model_plans["B"]["config"], expected_steps=150, expected_warmup=300))
    need(len(trajectory) == 40 and trajectory ==
         list(exposure(train, source.parent, model_plans["U"]["config"], expected_steps=150, expected_warmup=300)),
         "B/U exposure or LR trace differs")
    boundaries = np.quantile([density(r) for r in train], (1 / 3, 2 / 3)).tolist()
    need({density_bin(density(r), boundaries) for r in test} == {"low", "mid", "high"},
         "official density strata must all be represented")
    write_manifest(DERIVED, complete)
    need(read_manifest(DERIVED) == complete, "derived manifest changed on roundtrip")
    write_json(FREEZE, {"issue": 99, "base": BASE, "implementation_commit": commit, "torch": torch.__version__,
        "authorization": {"selection": "1", "excluded_training_id": EXCLUDED, "retained_official_id": KEPT},
        "audit": evidence_ref(DEST / "data_audit.json"), "historical_manifest": evidence_ref(source),
        "derived_manifest": evidence_ref(DERIVED), "tests": evidence_ref(tests), "weights": weight_binding(),
        "plans": model_plans, "order": list(ARMS), "train_exposure": trajectory, "assets": metadata,
        "train_images": 299, "validation_images": 0, "official_images": 182, "gt_totals": totals,
        "batch_size": 2, "final_batch_size": 1, "steps_per_epoch": 150, "updates_per_arm": 6000,
        "max_updates": 12000, "warmup_updates": 300, "gpu_seconds_cap_including_evaluation": BUDGET_SECONDS,
        "density_tertiles": boundaries, "density_ties": "ties enter the higher stratum",
        "training_density_counts": {g: sum(density_bin(density(r), boundaries) == g for r in train)
                                    for g in ("low", "mid", "high")},
        "capacity": {"train_images_requiring_768_padding": sum(min(r.image_width, r.image_height) < 768 for r in train),
                       "total_sampled_heads": sum(e["sampled_gt"] for e in trajectory),
                       "total_overflow_heads": sum(e["overflow_gt"] for e in trajectory),
                       "total_padding_pixels": sum(e["padding_pixels"] for e in trajectory)},
        "count_strict": .31, "raw_floor": .05, "validation_sweeps": 0, "downloads": 0})
    print("Frozen clean SHA 299/0/182; 150 batches per epoch, last batch has one image.", flush=True)


def train(run, source):
    frozen = read(FREEZE)
    revision = check_binding(frozen, derived=DERIVED)
    need(frozen["order"] == list(ARMS) and frozen["max_updates"] == 12000 and frozen["validation_sweeps"] == 0
         and evidence_ref(source) == frozen["historical_manifest"], "SHA training freeze changed")
    data = read_manifest(DERIVED, splits=("train",))
    need(local_metadata(data, source) == frozen["assets"]["train"]
         and all(r.image_id != EXCLUDED for r in data), "SHA training assets changed")
    run_arms(run, frozen, revision, derived=DERIVED, arms=ARMS, train_images=299, dataset="shanghaitech_a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--tests", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.source, args.tests)
    elif args.phase == "train":
        train(args.run, args.source)
    else:
        archive(args.run, destination=DEST, arms=ARMS, train_images=299)
