"""Freeze and train the single SHA F4-B + QPC arm."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.qpc import FIELDS, TIERS, WEIGHT
from scripts.archive_lc014a import table
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc018a import synthetic
from scripts.run_lc021a import check_binding, run_arms
from scripts.run_lc022a import DERIVED, DEST as SHA_ORIGIN, SOURCE
from scripts.run_lc024a import (DEST as B80_ROOT, EPOCHS, IMAGES, MIN_GIB, STEPS, UPDATES, WARMUP, archive_training,
                               assets)


BASE = "9952c2fcb78cbfcbe18a3e67859135f280fe1362"
DEST = Path("reports/LC-025A")
FREEZE = DEST / "freeze.json"
ARMS = ("B",)
CAP = 5400


def memory_preflight():
    command = "/usr/lib/wsl/lib/nvidia-smi"
    gpu = subprocess.check_output([command, "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
                                  text=True).strip().splitlines()
    busy = subprocess.check_output([command, "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    need(len(gpu) == 1 and "RTX 3090" in gpu[0] and not busy, "RTX 3090 is unavailable or has an active compute job")
    free = int(gpu[0].rsplit(",", 1)[1]) * 2**20
    prior = read(B80_ROOT / "training/sealed.json")["B"]["peak_reserved_bytes"]
    need(free >= MIN_GIB * 2**30 and prior + 2**30 < MIN_GIB * 2**30, "insufficient estimated headroom for QPC")
    return {"B80_peak_reserved_bytes": prior, "free_bytes": free, "min_gib": MIN_GIB,
            "estimate": "unchanged model plus a conservative 1 GiB for loss and diagnostics"}


def freeze(source, tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not FREEZE.exists() and not git("status", "--porcelain"), "freeze needs a clean worktree")
    original = read(SHA_ORIGIN / "freeze.json")
    prior = read(B80_ROOT / "freeze.json")
    need(prior["prior_freeze"] == evidence_ref(SHA_ORIGIN / "freeze.json")
         and prior["derived_manifest"] == original["derived_manifest"], "historical dataset bindings differ")
    train = assets(source, prior)
    baseline = prior["plans"]["B"]
    config = baseline["config"] | {"qpc": True}
    seed_all(42)
    model = make_model(config, initialize=True).eval()
    seed_all(42)
    baseline_model = make_model(baseline["config"], initialize=True).eval()
    initial = state_sha(model)
    params = sum(p.numel() for p in model.parameters())
    tile = torch.zeros(1, 3, 512, 512)
    need(initial == baseline["initial_sha256"] == state_sha(baseline_model)
         and model.state_dict().keys() == baseline_model.state_dict().keys() and params == 1639258
         and forward_costs(model, tile) == baseline["final_only"]
         and baseline["final_only"]["dense_flops"] == 54942023680
         and forward_costs(model, tile, depth_midpoint=True) == baseline["training_midpoint_final"]
         and baseline["training_midpoint_final"]["dense_flops"] == 54954606592, "QPC changed the model or initialization")
    proof = [synthetic(model, config, "F", p) for p in ("fp32", "bf16")]
    need(state_sha(model) == initial, "synthetic checks changed initial state")
    trajectory = list(exposure(train, source.parent, config, expected_steps=STEPS, expected_warmup=WARMUP))
    need(len(trajectory) == EPOCHS and trajectory == prior["train_exposure"], "QPC exposure or learning rates differ from B80")
    write_json(FREEZE, prior | {"issue": 105, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
        "b80_freeze": evidence_ref(B80_ROOT / "freeze.json"), "tests": evidence_ref(tests), "order": list(ARMS),
        "plans": {"B": baseline | {"config": config, "config_sha256": json_digest(config), "synthetic": proof}},
        "qpc_weight": WEIGHT, "qpc_update_fields": FIELDS, "max_updates": UPDATES,
        "gpu_seconds_cap_including_evaluation": CAP, "memory_preflight": memory_preflight()})
    print("QPC frozen: one B arm, exact 80/38 B80 trajectory, identical model tensors and FLOPs", flush=True)


def train(run, source):
    frozen = read(FREEZE)
    revision = check_binding(frozen, derived=DERIVED)
    prior = read(B80_ROOT / "freeze.json")
    need(frozen["b80_freeze"] == evidence_ref(B80_ROOT / "freeze.json")
         and frozen["max_updates"] == UPDATES and frozen["qpc_weight"] == WEIGHT and frozen["order"] == list(ARMS)
         and frozen["gpu_seconds_cap_including_evaluation"] == CAP
         and frozen["plans"]["B"]["config"] == prior["plans"]["B"]["config"] | {"qpc": True}
         and frozen["train_exposure"] == prior["train_exposure"], "QPC training freeze differs")
    assets(source, prior)
    run_arms(run, frozen, revision, derived=DERIVED, arms=ARMS, train_images=IMAGES, dataset="shanghaitech_a",
             min_gib=MIN_GIB, freeze_path=FREEZE, budget_seconds=CAP)


def archive(run):
    archive_training(run, destination=DEST, arms=ARMS)
    target = DEST / "training"
    history = target / "B/history.json.gz"
    if not history.is_file():
        return
    updates, crops, epochs = [], [], []
    for row in json.loads(gzip.decompress(history.read_bytes())):
        e = row["epoch"]
        end = len(updates)
        need(len(row["qpc_updates"]) == len(row["qpc_crop_terms"]) == STEPS, "incomplete QPC update ledger")
        for batch, (values, terms) in enumerate(zip(row["qpc_updates"], row["qpc_crop_terms"], strict=True), 1):
            entry = dict(zip(FIELDS, values, strict=True))
            crop_count = 3 if batch == STEPS else 8
            a = np.asarray(terms)
            need(np.isfinite(values).all() and np.isfinite(a).all() and a.shape == (crop_count, 2)
                 and entry["qpc_crops"] == crop_count and (a[:, 1] >= 1).all()
                 and entry["qpc_positive_slots"] == sum(entry[f"qpc_count_q{i}"] for i in range(TIERS))
                 and np.isclose(entry["qpc_loss"], (a[:, 0] / a[:, 1]).mean(), rtol=1e-6)
                 and np.isclose(entry["qpc_numerator"], a[:, 0].sum(), rtol=1e-6), "QPC loss, histogram or crop ledger differs")
            step = (e - 1) * STEPS + batch
            updates.append({"epoch": e, "batch": batch, "update": step, **entry})
            crops.extend({"update": step, "crop": i, "numerator": n, "denominator": d} for i, (n, d) in enumerate(terms, 1))
        observed = updates[end:]
        summary = {k: sum(r[k] for r in observed) for k in FIELDS}
        epochs.append({"epoch": e, "weighted_qpc_loss_mean": WEIGHT * summary["qpc_loss"] / STEPS,
                       "raw_qpc_loss_mean": summary["qpc_loss"] / STEPS,
                       "weighted_direct_logit_grad_l1_mean": summary["qpc_logit_grad_l1"] / STEPS,
                       **{k: summary[k] for k in ("qpc_crops", "qpc_numerator", "qpc_positive_slots")},
                       **{f"positives_q{i}": int(summary[f"qpc_count_q{i}"]) for i in range(TIERS)},
                       **{f"score_mean_q{i}": summary[f"qpc_score_sum_q{i}"] / summary[f"qpc_count_q{i}"]
                          if summary[f"qpc_count_q{i}"] else None for i in range(TIERS)}})
    evidence = read(target / "evidence.json")
    if evidence["status"] == "COMPLETE":
        need(len(updates) == UPDATES and len(crops) == 23920 and len(epochs) == EPOCHS, "QPC archive coverage differs")
    for name, rows in (("qpc_updates.csv", updates), ("qpc_crop_terms.csv", crops), ("qpc_epochs.csv", epochs)):
        if rows:
            table(target / name, rows)
            evidence["files"][name] = evidence_ref(target / name)
    evidence["qpc_updates_archived"] = len(updates)
    write_json(target / "evidence.json", evidence)
    with (DEST / "training.md").open("a", encoding="utf-8") as stream:
        stream.write("\n[QPC updates](training/qpc_updates.csv) · [Per-crop objective terms](training/qpc_crop_terms.csv) · "
                     "[Epoch quality histograms and scores](training/qpc_epochs.csv)\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.source, args.tests)
    elif args.phase == "train":
        train(args.run, args.source)
    else:
        archive(args.run)
