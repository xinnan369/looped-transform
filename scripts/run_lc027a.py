"""Freeze and train the matched unshared density control."""

import argparse
from pathlib import Path

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.model import UNSHARED_DENSITY_SEEDS
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, run_arms
from scripts.run_lc025a import memory_preflight
from scripts.run_lc026a import (DEST as PRIOR, DERIVED, EPOCHS, IMAGES, MIN_GIB, SOURCE, STEPS, UPDATES, WARMUP,
                               archive_training, assets)


BASE = "bb60a6c38f1d4e5a34cc055570af40cb48f3d044"
DEST = Path("reports/LC-027A")
FREEZE = DEST / "freeze.json"
ARMS = ("UD",)
CAP = 5400
UNCHANGED = ("src/loopcrowd/density_regression.py", "src/loopcrowd/data.py", "src/loopcrowd/inference.py")


def baseline():
    need(not git("diff", "--name-only", BASE, "--", str(PRIOR), *UNCHANGED), "reviewed density files changed")
    root = PRIOR / "results"
    evidence = read(root / "evidence.json")
    need(evidence["status"] == "COMPLETE / READY_FOR_REVIEW", "B-Density archive is incomplete")
    names = {name for name in evidence["files"] if name.startswith("D/")}
    need(len([n for n in names if n.endswith(".npz")]) == 182, "B-Density archive lacks 182 native predictions")
    for name in sorted(names):
        need(evidence_ref(root / name) == evidence["files"][name], f"reviewed native evidence differs: {name}")
    training = read(PRIOR / "training/sealed.json")["D"]
    official = read(PRIOR / "evaluation_freeze.json")["models"]["D"]
    need(all(training[k] == v for k, v in official.items()), "reviewed B-Density checkpoint binding differs")
    path = Path(training["checkpoint_path"])
    need(path.is_file() and evidence_ref(path) == training["checkpoint"], f"reviewed local checkpoint unavailable or differs: {path}")
    return {"freeze": evidence_ref(PRIOR / "freeze.json"), "evaluation_freeze": evidence_ref(PRIOR / "evaluation_freeze.json"),
            "inventory": evidence_ref(root / "evidence.json"), "training_seal": evidence_ref(PRIOR / "training/sealed.json"),
            "checkpoint": training["checkpoint"], "model_state_sha256": training["model_state_sha256"],
            "config_sha256": training["config_sha256"]}


def make_plan(prior):
    seed_all(42)
    shared = make_model(prior["config"], initialize=True).eval()
    rng = torch.get_rng_state()
    need(state_sha(shared) == prior["initial_sha256"], "reconstructed B-Density initial state differs")
    config = prior["config"] | {"variant": "unshared_4"}
    seed_all(42)
    model = make_model(config, initialize=True).eval()
    common = shared.state_dict()
    state = model.state_dict()
    need(len(model.blocks) == 4 and len({id(b) for b in model.blocks}) == 4
         and all(torch.equal(value, state[k]) for k, value in common.items())
         and torch.equal(rng, torch.get_rng_state()), "common state or shared RNG stream differs")
    seeds = [42, *UNSHARED_DENSITY_SEEDS]
    blocks = [state_sha(b, prefixes=("attn.", "ffn.")) for b in model.blocks]
    params = sum(p.numel() for p in model.parameters())
    need(len(set(blocks)) == 4 and all(not hasattr(b, "norm1") for b in model.blocks[1:])
         and not hasattr(model, "point_logits") and not hasattr(model, "point_offsets")
         and params == prior["parameters"] + 3 * sum(
             p.numel() for k, p in model.blocks[0].named_parameters() if k.startswith(("attn.", "ffn."))),
         "unexpected aliases or redundant parameters")
    tile = torch.zeros(1, 3, 512, 512)
    cost = forward_costs(model, tile)
    mid = forward_costs(model, tile, depth_midpoint=True)
    need(cost == prior["final_only"] and mid == prior["training_midpoint_final"], "nominal density forward FLOPs differ")
    return {"config": config, "config_sha256": json_digest(config), "initial_sha256": state_sha(model),
            "common_state_sha256": state_sha(shared), "shared_first_block_sha256": state_sha(model.blocks[0]),
            "block_core_sha256": blocks, "seed_streams": seeds,
            "parameters": params, "trainable_parameters": sum(p.numel() for p in model.parameters() if p.requires_grad),
            "final_only": cost, "training_midpoint_final": mid,
            "all_four_readouts": forward_costs(model, tile, depth_staged=True)}


def freeze(source, tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not FREEZE.exists() and not git("status", "--porcelain"), "freeze requires a clean checkout")
    prior = read(PRIOR / "freeze.json")
    bound = baseline()
    train = assets(source, prior)
    plan = make_plan(prior["plans"]["D"])
    trace = list(exposure(train, source.parent, plan["config"], expected_steps=STEPS, expected_warmup=WARMUP))
    need(len(trace) == EPOCHS and trace == prior["train_exposure"], "U-Density exposure differs from B-Density")
    memory = memory_preflight()
    memory["shared_peak_reserved_bytes"] = read(PRIOR / "training/sealed.json")["D"]["peak_reserved_bytes"]
    memory["additional_parameters"] = plan["parameters"] - prior["plans"]["D"]["parameters"]
    need(memory["shared_peak_reserved_bytes"] + 2**30 + 24 * memory["additional_parameters"] < MIN_GIB * 2**30,
         "insufficient estimated unshared density headroom")
    write_json(FREEZE, prior | {"issue": 109, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
        "baseline": bound, "tests": evidence_ref(tests), "order": list(ARMS), "plans": {"UD": plan},
        "max_updates": UPDATES, "memory_preflight": memory, "gpu_seconds_cap_including_evaluation": CAP,
        "fixed_source": {name: evidence_ref(Path(name)) for name in (*UNCHANGED, "scripts/eval_lc026a.py")}})
    print(f"U-Density frozen with {plan['parameters']:,} parameters, four distinct blocks and the exact B-Density trace.", flush=True)


def train(run, source):
    frozen = read(FREEZE)
    revision = check_binding(frozen, derived=DERIVED)
    prior = read(PRIOR / "freeze.json")
    need(frozen["baseline"] == baseline() and frozen["train_exposure"] == prior["train_exposure"]
         and frozen["plans"]["UD"]["config"] == prior["plans"]["D"]["config"] | {"variant": "unshared_4"}
         and frozen["order"] == list(ARMS) and frozen["max_updates"] == UPDATES
         and frozen["gpu_seconds_cap_including_evaluation"] == CAP
         and all(evidence_ref(Path(name)) == ref for name, ref in frozen["fixed_source"].items()),
         "U-Density training freeze differs")
    assets(source, prior)
    run_arms(run, frozen, revision, derived=DERIVED, arms=ARMS, train_images=IMAGES, dataset="shanghaitech_a",
             min_gib=MIN_GIB, freeze_path=FREEZE, budget_seconds=CAP)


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
        archive_training(args.run, destination=DEST, arms=ARMS)
