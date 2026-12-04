"""Freeze and train the registered SHB density and point-auxiliary arms."""

import argparse
import hashlib
import inspect
from pathlib import Path

import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.training import supervised_point_loss
from scripts.eval_lc021a import verified_official
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import (BUDGET_SECONDS, DERIVED, DEST as SHB, check_binding, derive_data, run_arms, weight_binding)
from scripts.run_lc025a import memory_preflight
from scripts.run_lc026a import ARMS, DEST as SHA, MIN_GIB, archive_training, plans


BASE = "bb60a6c38f1d4e5a34cc055570af40cb48f3d044"
SHB_BASE = "9a03afbaa03e2b71e03ac0c07d7a905017df6eec"
DEST = Path("reports/LC-028A")
FREEZE = DEST / "freeze.json"
SOURCE = Path.home() / "loopcrowd-lc002/shanghaitech_b.jsonl"
TRAIN, TEST, STEPS, UPDATES = 400, 316, 50, 4000
MANIFEST = {"sha256": "9bb2424eb75fa758d999c2b3fa8f51aa362f7435662320b8051a53094f487c2d", "bytes": 3740762}
FIXED = ("src/loopcrowd/density_regression.py", "src/loopcrowd/data.py", "src/loopcrowd/targets.py",
         "src/loopcrowd/qpc.py", "src/loopcrowd/hqr.py", "src/loopcrowd/qp_lcu.py", "src/loopcrowd/inference.py")


def sources():
    need(not git("diff", "--name-only", BASE, "--", *FIXED, str(SHA), str(SHB)), "reviewed recipes, evaluator inputs or results changed")
    current = inspect.getsource(supervised_point_loss).strip()
    old = git("show", f"{BASE}:src/loopcrowd/training.py").split("def supervised_point_loss", 1)[1].split("\ndef train_step", 1)[0]
    need(current == ("def supervised_point_loss" + old).strip(), "reviewed supervised point and density losses changed")
    return {path: evidence_ref(Path(path)) for path in (*FIXED, "scripts/eval_lc026a.py", "scripts/eval_lc028a.py")} | {
        "supervised_point_loss_sha256": hashlib.sha256(current.encode()).hexdigest()}


def assets(source, prior):
    need(evidence_ref(DERIVED) == MANIFEST == prior["derived_manifest"]
         and evidence_ref(source) == prior["historical_manifest"] and weight_binding() == prior["weights"],
         "reviewed SHB manifest or local pretrained weights differ")
    derived, meta, _ = derive_data(source)
    test, _ = verified_official(source, prior)
    need(derived == read_manifest(DERIVED) and meta == prior["assets"] and len(test) == TEST,
         "SHB reviewed membership or original/cleaned labels differ")
    train_hashes = {r["image_sha256"] for r in meta["train"]}
    test_hashes = {r["image_sha256"] for r in meta["test"]}
    need(not (train_hashes & test_hashes), "SHB train/test image content overlaps")
    train = [r for r in derived if r.split == "train"]
    need(len(train) == TRAIN and len(derived) == TRAIN + TEST, "unexpected validation split")
    return train, test


def freeze(source, tests):
    revision = git("rev-parse", "HEAD")
    for ancestor in (BASE, SHB_BASE):
        git("merge-base", "--is-ancestor", ancestor, revision)
    need(not FREEZE.exists() and not git("status", "--porcelain"), "freeze requires a clean checkout")
    binding = sources()
    shb, sha = read(SHB / "freeze.json"), read(SHA / "freeze.json")
    train, test = assets(source, shb)
    qpc = read(Path("reports/LC-025A/freeze.json"))["plans"]["B"]
    model_plans = plans(qpc)
    for arm in ARMS:
        need(model_plans[arm] == sha["plans"][arm], f"{arm}: init, recipe or graph differs from #108")
    trajectories = [list(exposure(train, source.parent, model_plans[arm]["config"], expected_steps=STEPS, expected_warmup=200))
                    for arm in ARMS]
    need(len(trajectories[0]) == 80 and trajectories[0] == trajectories[1], "SHB D/J exposure differs")
    boundaries = shb["density_tertiles"]
    need({density_bin(density(r), boundaries) for r, _ in test} == {"low", "mid", "high"}, "empty official SHB density stratum")
    memory = memory_preflight()
    sha_peaks = {k: v["peak_reserved_bytes"] for k, v in read(SHA / "training/sealed.json").items()}
    need(max(sha_peaks.values()) + 2**30 < MIN_GIB * 2**30, "insufficient estimated E80/B8 headroom")
    memory["sha_peaks_reserved_bytes"] = sha_peaks
    write_json(FREEZE, shb | {"issue": 111, "base": BASE, "shb_data_base": SHB_BASE, "implementation_commit": revision,
        "torch": torch.__version__, "tests": evidence_ref(tests), "fixed_sources": binding,
        "shb_prior": evidence_ref(SHB / "freeze.json"), "sha_prior": evidence_ref(SHA / "freeze.json"), "plans": model_plans,
        "epochs": 80, "order": list(ARMS), "train_exposure": trajectories[0], "steps_per_epoch": STEPS,
        "warmup_updates": 200, "updates_per_arm": UPDATES, "max_updates": 8000, "batch_size": 8, "final_batch_size": 8,
        "images_seen_per_arm": 32000, "train_images": TRAIN, "official_images": TEST, "validation_sweeps": 0,
        "memory_preflight": memory, "gpu_seconds_cap_including_evaluation": BUDGET_SECONDS})
    print("SHB frozen: 400/316, 80×50 updates per arm, 200 warmup updates, same D/J trace.", flush=True)


def train(run, source):
    frozen = read(FREEZE)
    commit = check_binding(frozen, derived=DERIVED)
    prior = read(SHB / "freeze.json")
    sha = read(SHA / "freeze.json")
    need(frozen["plans"] == sha["plans"] and frozen["fixed_sources"] == sources()
         and frozen["shb_prior"] == evidence_ref(SHB / "freeze.json") and frozen["max_updates"] == 8000,
         "SHB frozen configs or evidence differ")
    assets(source, prior)
    run_arms(run, frozen, commit, derived=DERIVED, arms=ARMS, train_images=TRAIN,
             dataset="shanghaitech_b", min_gib=MIN_GIB, freeze_path=FREEZE)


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
        archive_training(args.run, destination=DEST, train_images=TRAIN)
