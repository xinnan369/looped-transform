"""Freeze and execute the two registered F4-B density arms."""

import argparse
import gzip
import json
from pathlib import Path

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.density_regression import FIELDS
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import BUDGET_SECONDS, archive, check_binding, run_arms
from scripts.run_lc022a import DERIVED, SOURCE
from scripts.run_lc024a import BATCH, EPOCHS, IMAGES, MIN_GIB, STEPS, UPDATES, WARMUP, assets
from scripts.run_lc025a import BASE as CONTROL_COMMIT, DEST as QPC_ROOT, memory_preflight


BASE = "d885910a602eccbb80a141e47bcb5c0f2d6a3649"
DEST = Path("reports/LC-026A")
FREEZE = DEST / "freeze.json"
ARMS = ("D", "J")
TRUNK = ("p2.", "p3.", "project.", "fuse.", "blocks.", "loop_norms.", "time_gates.")


def recipe(arm, prior):
    if arm == "J":
        return prior | {"density_regression": "dual"}
    return {k: v for k, v in prior.items() if k not in ("hqr", "qp_lcu", "qpc")} | {"density_regression": "density"}


def plans(prior):
    seed_all(42)
    base = make_model(prior["config"], initialize=True).eval()
    initial = state_sha(base)
    need(initial == prior["initial_sha256"], "reviewed QPC initial state changed")
    trunk = state_sha(base, prefixes=TRUNK)
    baseline = base.state_dict()
    result = {}
    head = None
    for arm in ARMS:
        config = recipe(arm, prior["config"])
        seed_all(42)
        model = make_model(config, initialize=True).eval()
        params = sum(p.numel() for p in model.parameters())
        snapshot = model.state_dict()
        expected_keys = {k for k in baseline if arm == "J" or k.startswith(TRUNK)}
        need(state_sha(model, prefixes=TRUNK) == trunk and
             set(snapshot) == expected_keys | {"density.weight", "density.bias"}
             and all(torch.equal(snapshot[k], baseline[k]) for k in expected_keys)
             and sum(p.numel() for p in model.density.parameters()) == 193
             and model.density.weight.count_nonzero() == 0
             and torch.equal(model.density.bias, model.density.bias.new_tensor([-4.59511985])),
             f"{arm}: trunk or head initialization changed")
        digest = state_sha(model, prefixes=("density.",))
        need(head is None or digest == head, "D and J density heads differ")
        head = digest
        x = torch.zeros(1, 3, 512, 512)
        before = state_sha(model)
        result[arm] = {"config": config, "config_sha256": json_digest(config), "initial_sha256": before,
                       "trunk_sha256": trunk, "density_sha256": digest, "parameters": params,
                       "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
                       "final_only": forward_costs(model, x), "training_midpoint_final": forward_costs(model, x, depth_midpoint=True),
                       "all_four_readouts": forward_costs(model, x, depth_staged=True)}
        need(state_sha(model) == before, "synthetic cost probe mutated state")
    return result


def freeze(source, tests):
    commit = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, commit)
    need(not FREEZE.exists() and not git("status", "--porcelain"), "freeze requires a clean worktree")
    prior = read(QPC_ROOT / "freeze.json")
    data = assets(source, prior)
    model_plans = plans(prior["plans"]["B"])
    for arm in ARMS:
        trace = list(exposure(data, source.parent, model_plans[arm]["config"], expected_steps=STEPS, expected_warmup=WARMUP))
        need(trace == prior["train_exposure"] and len(trace) == EPOCHS, f"{arm}: B80 crop or LR trajectory differs")
    memory = memory_preflight()
    memory["qpc_peak_reserved_bytes"] = read(QPC_ROOT / "training/sealed.json")["B"]["peak_reserved_bytes"]
    need(memory["qpc_peak_reserved_bytes"] + 2**30 < MIN_GIB * 2**30, "insufficient estimated density headroom")
    write_json(FREEZE, prior | {"issue": 107, "base": BASE, "implementation_commit": commit, "torch": torch.__version__,
        "qpc_freeze": evidence_ref(QPC_ROOT / "freeze.json"), "controls_commit": CONTROL_COMMIT,
        "tests": evidence_ref(tests), "order": list(ARMS), "plans": model_plans, "max_updates": UPDATES * 2,
        "density_fields": FIELDS, "density_loss": {"sigma_cells": 2, "radius_cells": 6, "stride": 4,
            "count_weight": .1, "midpoint_weight": .25, "dual_density_weight": 1.},
        "memory_preflight": memory, "gpu_seconds_cap_including_evaluation": BUDGET_SECONDS})
    print("Frozen D and J on the complete 80-epoch QPC crop/LR trace with identical trunk and density initialization.", flush=True)


def train(run, source):
    frozen = read(FREEZE)
    revision = check_binding(frozen, derived=DERIVED)
    prior = read(QPC_ROOT / "freeze.json")
    need(frozen["qpc_freeze"] == evidence_ref(QPC_ROOT / "freeze.json") and frozen["max_updates"] == UPDATES * 2
         and frozen["order"] == list(ARMS) and frozen["train_exposure"] == prior["train_exposure"]
         and all(frozen["plans"][a]["config"] == recipe(a, prior["plans"]["B"]["config"]) for a in ARMS),
         "D/J training freeze differs")
    assets(source, prior)
    run_arms(run, frozen, revision, derived=DERIVED, arms=ARMS, train_images=IMAGES, dataset="shanghaitech_a",
             min_gib=MIN_GIB, freeze_path=FREEZE)


def archive_training(run, *, destination=DEST, train_images=IMAGES, arms=ARMS):
    archive(run, destination=destination, arms=arms, train_images=train_images, batch_size=BATCH, epochs=EPOCHS)
    root = destination / "training"
    steps = (train_images + BATCH - 1) // BATCH
    evidence = read(root / "evidence.json")
    updates, epochs = [], []
    for arm in arms:
        file = root / arm / "history.json.gz"
        if not file.is_file():
            continue
        for row in json.loads(gzip.decompress(file.read_bytes())):
            values = np.asarray(row["density_updates"])
            need(values.shape == (steps, len(FIELDS)) and np.isfinite(values).all(),
                 f"{arm}: missing or nonfinite density update evidence")
            e = row["epoch"]
            updates.extend({"arm": arm, "epoch": e, "batch": i, "update": (e - 1)*steps + i,
                            **dict(zip(FIELDS, v, strict=True))} for i, v in enumerate(values, 1))
            epochs.append({"arm": arm, "epoch": e, "crops": row["crops"], "updates": row["optimizer_updates"],
                           "loss": row["loss"], "point_early": row["early_loss"] if arm == "J" else None,
                           "point_final": row["final_loss"] if arm == "J" else None,
                           "point_classification": row["classification_loss"] if arm == "J" else None,
                           "point_offset": row["offset_loss"] if arm == "J" else None,
                           "point_hqr": row.get("hqr_rank_loss"), "point_qp_lcu": row.get("qp_loss"),
                           "point_qpc_mean": float(np.mean(np.asarray(row["qpc_updates"])[:, 0])) if arm == "J" else None,
                           "grad_l2": row["gradient_l2"]["mean"],
                           "crop_sha": row["crop_order_sha256"], "image_sha": row["image_order_sha256"],
                           "learning_rates_sha256": json_digest(row["learning_rates"]),
                           "valid_pixels": row["valid_crop_pixels"], "padding_pixels": train_images * 768**2 - row["valid_crop_pixels"],
                           "sampled_gt": row["sampled_gt"], "overflow": row["overflow_gt"],
                           "peak_allocated_bytes": row["peak_train_allocated_bytes"],
                           "peak_reserved_bytes": row["peak_train_reserved_bytes"], "seconds": row["train_seconds"],
                           **{k: float(v) for k, v in zip(FIELDS, values.mean(0), strict=True)}})
    if evidence["status"] == "COMPLETE":
        need(len(epochs) == EPOCHS * len(arms) and len(updates) == EPOCHS * len(arms) * steps, "density archive coverage differs")
    else:
        evidence["status"] = "BLOCKED"
    for name, rows in (("density_updates.csv", updates), ("epochs.csv", epochs)):
        if rows:
            table(root / name, rows)
            evidence["files"][name] = evidence_ref(root / name)
    evidence["density_updates_archived"] = len(updates)
    write_json(root / "evidence.json", evidence)
    if rows:
        with (destination / "training.md").open("a", encoding="utf-8") as stream:
            stream.write("\n[Density updates](training/density_updates.csv) · [Epoch metrics and resources](training/epochs.csv)\n")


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
        archive_training(args.run)
