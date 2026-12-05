"""Freeze and launch the registered NWPU E80 factorial."""

import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from scripts.nwpu_lc032a import DATASET, ROOT, SPLIT_SIZES, need, splits
from scripts.prepare_lc007i import exposure
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, run_arms, weight_binding
from scripts.run_lc026a import archive_training
from scripts.run_lc030a import block_hashes


BASE = "cc769b97e7a8b818fb9275050b5b6ce563a5160b"
ZERO_SHOT = "cf4c46758208e71ff7763e52680c71d11cac0b7f"
ARMS = ("BD", "UD", "BJ", "UJ")
CAP = 43200
UPDATES = 31120
DEST = Path("reports/LC-032A")
FREEZE = DEST / "freeze.json"
TRAIN_IMAGES = SPLIT_SIZES["train"]
SOURCES = ("scripts/nwpu_lc032a.py", "scripts/run_lc032a.py", "scripts/eval_lc032a.py",
           "src/loopcrowd/manifest.py", "src/loopcrowd/training.py", "src/loopcrowd/data.py",
           "src/loopcrowd/inference.py", "src/loopcrowd/density_regression.py", "src/loopcrowd/qp_lcu.py",
           "src/loopcrowd/model/__init__.py")
INITIAL = dict(zip(ARMS, (
    "e11017868316226784fc1be3fa947be6f3ea6a433aaf9f5a7209ba4297361321",
    "2bf1988d25fe8b04d8c5704fbdabeed5e3261ad0404ac783b9e07ba2f57b7931",
    "f4bbba159c08f028ce4d599ea5c307c972d8ea9b884c2b2c1ddcd40650c6e031",
    "4d4fd2831a62b0542acfc44cc73313481d2fba270aa642021fa7177c43fd3809",
), strict=True))


def plans():
    sha = read(Path("reports/LC-026A/freeze.json"))["plans"]
    sha_unshared = read(Path("reports/LC-030A/SHA/freeze.json"))["plans"]
    shb_unshared = read(Path("reports/LC-030A/SHB/freeze.json"))["plans"]
    registered = {"BD": sha["D"], "UD": shb_unshared["UD"], "BJ": sha["J"], "UJ": sha_unshared["UJ"]}
    states, cores = {}, {}
    for arm, expected in registered.items():
        cfg = expected["config"]
        seed_all(42)
        model = make_model(cfg, initialize=True).eval()
        params = sum(p.numel() for p in model.parameters())
        need((state_sha(model), params, json_digest(cfg)) ==
             (INITIAL[arm], expected["parameters"], expected["config_sha256"]), f"{arm}: frozen initialization differs")
        need((cfg["batch_size"], cfg["epochs"], cfg["workers"], cfg["train_crop_size"], cfg["precision"]) ==
             (8, 80, 4, 768, "bf16"), f"{arm}: NWPU horizon differs")
        states[arm], cores[arm] = model.state_dict(), block_hashes(model)
        if arm.startswith("U"):
            need(cores[arm] == expected["block_core_sha256"] and len(set(cores[arm])) == 4
                 and all(not hasattr(block, "norm1") for block in model.blocks[1:]), f"{arm}: independent cores differ")
    for shared, independent in (("BD", "UD"), ("BJ", "UJ")):
        need(cores[shared] == cores[independent][:1]
             and all(torch.equal(v, states[independent][k]) for k, v in states[shared].items()),
             f"{shared}/{independent}: common initialization differs")
    return registered


def freeze(inputs, tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not git("status", "--porcelain") and not FREEZE.exists(), "freeze requires a clean checkout")
    ledger = read(inputs / "assets.json")
    old = Path("../lc031a-worktree")
    need(git("-C", str(old), "rev-parse", "HEAD") == ZERO_SHOT
         and read(old / "reports/LC-031A/evidence.json")["status"] == "READY_FOR_REVIEW", "LC-031A has not completed")
    zero_shot = read(old / "reports/LC-031A/freeze.json")
    for row, prior in zip(ledger["records"]["val"], zero_shot["records"], strict=True):
        need((row["id"], row["image"], row["annotation"], row["original_gt"], row["cleaned_gt"]) ==
             (prior["id"], prior["image_file"], prior["json"], prior["original_gt"], prior["cleaned_gt"]),
             f"{row['id']}: LC-031A validation provenance differs")
    manifest = inputs / "train.jsonl"
    records = read_manifest(manifest, preserve_order=True)
    need(evidence_ref(manifest) == ledger["train_manifest"] and not ledger["cross_split_duplicates"]
         and [r.image_id for r in records] == splits(ROOT)["train"]
         and all(r.split == "train" and r.dataset == DATASET for r in records), "train-only order or input differs")
    recipes = plans()
    train_exposure = list(exposure(records, manifest.parent, recipes["BD"]["config"],
                                   expected_steps=389, expected_warmup=1556))
    need(len(train_exposure) == 80, "incomplete exposure freeze")
    write_json(FREEZE, {"issue": 118, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
                       "tests": evidence_ref(tests), "weights": weight_binding(),
                       "inputs": str(inputs), "assets": evidence_ref(inputs / "assets.json"), "derived_manifest": evidence_ref(manifest),
                       "plans": recipes, "order": list(ARMS), "train_exposure": train_exposure,
                       "density_tertiles": np.quantile([len(r.points) for r in records], [1/3, 2/3]).tolist(),
                       "sources": {name: evidence_ref(Path(name)) for name in SOURCES}, "total_updates": 4 * UPDATES,
                       "cap_seconds": CAP, "val_model_images": 2000, "test_model_images": 6000})
    print("Frozen four matched recipes, 80 crop/LR trajectories and 5109 NWPU assets.", flush=True)


def bound(frozen, splits_to_hash):
    inputs = Path(frozen["inputs"])
    manifest = inputs / "train.jsonl"
    commit = check_binding(frozen, derived=manifest)
    need(evidence_ref(inputs / "assets.json") == frozen["assets"]
         and all(evidence_ref(Path(n)) == ref for n, ref in frozen["sources"].items()), "source or ledger differs")
    ledger = read(inputs / "assets.json")
    for split in splits_to_hash:
        need(evidence_ref(ROOT / f"{split}.txt") == ledger["splits"][split], f"{split}: split bytes differ")
        for row in ledger["records"][split]:
            need(evidence_ref(ROOT / row["path"]) == row["image"], f"{row['path']}: native image differs")
    return manifest, commit, ledger


def train(run):
    frozen = read(FREEZE)
    manifest, revision, _ = bound(frozen, ("train",))
    (run / "budget.start").write_text(str(perf_counter()) + "\n")
    run_arms(run, frozen, revision, derived=manifest, arms=ARMS, train_images=TRAIN_IMAGES,
             dataset=DATASET, min_gib=12, freeze_path=FREEZE, budget_seconds=CAP)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--run", type=Path)
    parser.add_argument("--inputs", type=Path)
    parser.add_argument("--tests", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.inputs, args.tests)
    elif args.phase == "train":
        train(args.run)
    else:
        archive_training(args.run, destination=DEST, train_images=TRAIN_IMAGES, arms=ARMS)
