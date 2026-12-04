"""Freeze and train the three missing arms of the density factorial."""

import argparse
import gzip
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.model import UNSHARED_DENSITY_SEEDS
from loopcrowd.training import UNSHARED_POINT_FIELDS
from scripts.archive_lc014a import table
from scripts.eval_lc021a import verified_official as verified_shb
from scripts.eval_lc022a import verified_official as verified_sha
from scripts.eval_lc026a import density_ledger
from scripts.eval_lc028a import deploy, parity
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, run_arms
from scripts.run_lc022a import DERIVED as SHA_MANIFEST, SOURCE as SHA_SOURCE
from scripts.run_lc024a import assets as sha_assets
from scripts.run_lc025a import memory_preflight
from scripts.run_lc026a import DEST as SHA_PRIOR, MIN_GIB, archive_training
from scripts.run_lc028a import DERIVED as SHB_MANIFEST, DEST as SHB_PRIOR, SOURCE as SHB_SOURCE, assets as shb_assets


BASE = "429bd416a03d6be272607b0b9f28d7c25b409620"
SHA_BASE = "bb60a6c38f1d4e5a34cc055570af40cb48f3d044"
UD_HEAD = "025809ec311d7fb4cd8c1227f63ed088115eaa14"
UD_ROOT = Path("../lc027a-worktree")
UD_ARTIFACTS = UD_ROOT / "reports/LC-027A"
DEST = Path("reports/LC-030A")
CAP = 16200
LOCKED = ("src/loopcrowd/density_regression.py", "src/loopcrowd/data.py", "src/loopcrowd/targets.py",
          "src/loopcrowd/hqr.py", "src/loopcrowd/qp_lcu.py", "src/loopcrowd/qpc.py", "src/loopcrowd/inference.py")
SOURCES = (*LOCKED, "src/loopcrowd/training.py", "src/loopcrowd/model/__init__.py", "src/loopcrowd/experiment.py",
           "scripts/run_lc030a.py", "scripts/eval_lc030a.py", "scripts/eval_lc026a.py", "scripts/eval_lc028a.py")


@dataclass(frozen=True)
class Dataset:
    tag: str
    name: str
    source: Path
    derived: Path
    prior: Path
    train_images: int
    test_images: int
    arms: tuple

    @property
    def destination(self):
        return DEST / self.tag

    @property
    def steps(self):
        return (self.train_images + 7) // 8

    @property
    def verify(self):
        return verified_sha if self.tag == "SHA" else verified_shb


DATASETS = (
    Dataset("SHA", "shanghaitech_a", SHA_SOURCE, SHA_MANIFEST, SHA_PRIOR, 299, 182, ("UJ",)),
    Dataset("SHB", "shanghaitech_b", SHB_SOURCE, SHB_MANIFEST, SHB_PRIOR, 400, 316, ("UJ", "UD")),
)
BY_TAG = {ds.tag: ds for ds in DATASETS}


def controls(ds, cohort, frozen):
    prior_root = ds.prior
    index = {"BD": (prior_root, "D"), "BJ": (prior_root, "J")}
    if ds.tag == "SHA":
        need(git("-C", str(UD_ROOT), "rev-parse", "HEAD") == UD_HEAD
             and not git("-C", str(UD_ROOT), "diff", "--name-only", UD_HEAD, "--", "reports/LC-027A"),
             "SHA UD worktree no longer matches the registered pending-review archive")
        index["UD"] = (UD_ARTIFACTS, None)
    data, provenance, resources = {}, {}, {}
    for label, (old, arm) in index.items():
        root = old / "results"
        evidence = read(root / "evidence.json")
        need(evidence["status"] == "COMPLETE / READY_FOR_REVIEW", f"{label}: archived control incomplete")
        prefix = "density" if arm is None else f"{arm}/density" if ds.tag == "SHA" else arm
        path = root / prefix
        for file in sorted(path.iterdir()):
            need(evidence_ref(file) == evidence["files"][file.relative_to(root).as_posix()],
                 f"{ds.tag}/{label}: archive differs at {file}")
        rows = density_ledger(path, None, cohort, frozen)
        need(len(rows) == ds.test_images, "archived cohort incomplete")
        raw = np.asarray([r["predicted"] - r["official_gt"] for r in rows])
        mae, rmse = float(np.abs(raw).mean()), float(np.sqrt((raw**2).mean()))
        archive_eval = read(old / "evaluation_freeze.json")
        archive_train = read(old / "freeze.json")
        archive_seal = read(old / "training/sealed.json")["UD" if arm is None else arm]
        model = archive_eval["models"]["UD" if arm is None else arm]
        need(all(archive_seal[k] == v for k, v in model.items()) and model["epoch"] == 80
             and model["ema_step"] == 80 * ds.steps and archive_train["derived_manifest"] == frozen["derived_manifest"]
             and archive_train["train_exposure"] == frozen["train_exposure"]
             and archive_eval["test_assets"] == frozen["assets"]["test"], "archived seal, data or schedule differs")
        if arm is None:
            historic = next(r for r in evidence["grouped_metrics"] if r["group"] == "all" and r["arm"] == "U")
            timing = read(root / "resources.json")["U"]
        elif ds.tag == "SHA":
            historic = evidence["point_estimates"][f"{arm}-density"]
            timing = read(root / arm / "resources.json")
        else:
            historic = next(r for r in evidence["metrics"] if r["group"] == "all" and r["arm"] == arm)
            timing = read(root / "resources.json")[arm]
        need(np.allclose([mae, rmse], [historic.get("mae", historic.get("original_mae")),
                                       historic.get("rmse", historic.get("original_rmse"))], rtol=0, atol=1e-12),
             f"{ds.tag}/{label}: archived MAE or RMSE differs")
        data[label] = rows
        provenance[label] = {"commit": UD_HEAD if arm is None else SHA_BASE if ds.tag == "SHA" else BASE,
            "freeze": evidence_ref(old / "freeze.json"), "evaluation": evidence_ref(old / "evaluation_freeze.json"),
            "inventory": evidence_ref(root / "evidence.json"), "checkpoint": model["checkpoint"],
            "state_sha256": model["model_state_sha256"], "config_sha256": model["config_sha256"], "mae": mae, "rmse": rmse}
        resources[label] = timing | {"trained_parameters": model["parameters"],
            "scored_parameters": archive_eval.get("deployment", {}).get(arm, model)["parameters"],
            "nominal_final_tile_flops": archive_eval.get("deployment", {}).get(arm, model)["dense_final_only"]}
    return data, provenance, resources


def dataset_assets(ds, prior):
    return sha_assets(ds.source, prior) if ds.tag == "SHA" else shb_assets(ds.source, prior)[0]


def block_hashes(model):
    return [state_sha(block, prefixes=("attn.", "ffn.")) for block in model.blocks]


def make_plans(prior, old_ud):
    result = {}
    for arm, shared_arm in (("UJ", "J"), ("UD", "D")):
        registered = prior["plans"][shared_arm]
        seed_all(42)
        shared = make_model(registered["config"], initialize=True).eval()
        rng = torch.get_rng_state()
        cfg = registered["config"] | {"variant": "unshared_4"}
        seed_all(42)
        model = make_model(cfg, initialize=True).eval()
        initial = state_sha(model)
        common = shared.state_dict()
        cores = block_hashes(model)
        addresses = [p.data_ptr() for p in model.parameters()]
        params = sum(p.numel() for p in model.parameters())
        need(state_sha(shared) == registered["initial_sha256"] and torch.equal(rng, torch.get_rng_state())
             and all(torch.equal(v, model.state_dict()[k]) for k, v in common.items())
             and len(set(cores)) == 4 and cores == old_ud["block_core_sha256"] and len(set(addresses)) == len(addresses)
             and state_sha(model.blocks[0]) == old_ud["shared_first_block_sha256"]
             and all(not hasattr(b, "norm1") for b in model.blocks[1:])
             and params == (2971739 if arm == "UJ" else 2969793)
             and (arm == "UJ" or initial == old_ud["initial_sha256"]), "matched unshared initialization differs")
        image = torch.zeros(1, 3, 512, 512)
        final = forward_costs(model, image)
        mid = forward_costs(model, image, depth_midpoint=True)
        need(final == registered["final_only"] and mid == registered["training_midpoint_final"],
             "corresponding shared and unshared nominal graph costs differ")
        result[arm] = {"config": cfg, "config_sha256": json_digest(cfg), "initial_sha256": initial,
                       "shared_initial_sha256": registered["initial_sha256"], "block_core_sha256": cores,
                       "seed_streams": [42, *UNSHARED_DENSITY_SEEDS], "parameters": params,
                       "final_only": final, "training_midpoint_final": mid,
                       "all_four_readouts": forward_costs(model, image, depth_staged=True)}
    return result


def optional_sha_parity(prior):
    from scripts.run_lc007h_e40 import reconstruct

    seal = read(SHA_PRIOR / "evaluation_freeze.json")["models"]["J"]
    path = Path(seal["checkpoint_path"])
    if not path.is_file():
        return {"available": False, "official_replay": 0}
    endpoint = {"epoch": 80, "ema_step": 3040}
    config = prior["plans"]["J"]["config"]
    model, _ = reconstruct({"path": str(path), "config_sha256": seal["config_sha256"],
                            **seal["checkpoint"], **endpoint}, config, prior["derived_manifest"]["sha256"],
                           seal["training_commit"], endpoint, require_validation=False)
    need(state_sha(model) == seal["model_state_sha256"], "archived SHA BJ state differs")
    density = deploy(model, prior["plans"]["D"]["config"])
    return {"available": True, "official_replay": 0, "source_checkpoint": seal["checkpoint"],
            "synthetic_parity": parity(model, density, prior["plans"]["D"]["config"])}


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not git("status", "--porcelain") and not (DEST / "freeze.json").exists(), "freeze requires a clean worktree")
    need(not git("diff", "--name-only", BASE, "--", *LOCKED, str(SHA_PRIOR), str(SHB_PRIOR)), "reviewed data or targets changed")
    locked_ud = read(UD_ARTIFACTS / "freeze.json")["plans"]["UD"]
    need(locked_ud["initial_sha256"] == "2bf1988d25fe8b04d8c5704fbdabeed5e3261ad0404ac783b9e07ba2f57b7931",
         "registered UD initial hash differs")
    prepared = {}
    prior_sha = read(SHA_PRIOR / "freeze.json")
    common = make_plans(prior_sha, locked_ud)
    for ds in DATASETS:
        prior = read(ds.prior / "freeze.json")
        train = dataset_assets(ds, prior)
        cohort, meta = ds.verify(ds.source, prior)
        _, bound, _ = controls(ds, cohort, prior)
        need(meta == prior["assets"]["test"] and len(train) == ds.train_images
             and all(common[a]["config"] == prior["plans"][s]["config"] | {"variant": "unshared_4"}
                     for a, s in (("UJ", "J"), ("UD", "D"))), "corresponding recipe or assets differ")
        trace = list(exposure(train, ds.source.parent, common["UJ"]["config"],
                              expected_steps=ds.steps, expected_warmup=4*ds.steps))
        need(trace == prior["train_exposure"] and len(trace) == 80, "archived crop/LR trace differs")
        prepared[ds.tag] = prior | {"issue": 115, "base": BASE, "implementation_commit": revision,
            "torch": torch.__version__, "tests": evidence_ref(tests), "plans": {a: common[a] for a in ds.arms},
            "deployment_config": common["UD"]["config"], "order": list(ds.arms), "controls": bound,
            "max_updates": 80 * ds.steps * len(ds.arms), "gpu_seconds_cap_including_evaluation": CAP}
    memory = memory_preflight()
    peaks = [facts["peak_reserved_bytes"] for ds in DATASETS for facts in read(ds.prior / "training/sealed.json").values()]
    need(max(peaks) + 2**30 + 24 * (2971739 - 1639451) < MIN_GIB * 2**30, "estimated GPU capacity insufficient")
    extra = optional_sha_parity(prior_sha)
    for ds in DATASETS:
        ds.destination.mkdir()
        write_json(ds.destination / "freeze.json", prepared[ds.tag])
    write_json(DEST / "freeze.json", {"issue": 115, "base": BASE, "tests": evidence_ref(tests),
        "datasets": {d.tag: evidence_ref(d.destination / "freeze.json") for d in DATASETS},
        "sources": {p: evidence_ref(Path(p)) for p in SOURCES}, "memory": memory,
        "order": ["SHA UJ", "SHB UJ", "SHB UD"], "total_updates": 11040, "eval_images": 814, "gpu_cap": CAP,
        "prior_sha_joint_deployment": extra, "sha_ud_review_pending": True})
    print("Frozen all three missing controls, with exact common and independent block initializations and archived cohorts.", flush=True)


def train(run, ds):
    top = read(DEST / "freeze.json")
    path = ds.destination / "freeze.json"
    f = read(path)
    revision = check_binding(f, derived=ds.derived)
    need(evidence_ref(path) == top["datasets"][ds.tag] and all(evidence_ref(Path(p)) == ref for p, ref in top["sources"].items()),
         "frozen protocols differ")
    current = dataset_assets(ds, read(ds.prior / "freeze.json"))
    need(len(current) == ds.train_images, "train cohort changed")
    used = 0. if ds.tag == "SHA" else read(run.parent / "SHA/training/progress.json")["gpu_budget_seconds_used"]
    need(0 <= used < CAP, "combined GPU budget exhausted")
    run_arms(run, f, revision, arms=ds.arms, derived=ds.derived, train_images=ds.train_images,
             dataset=ds.name, min_gib=MIN_GIB, freeze_path=path, budget_seconds=CAP-used)


def inventory(status):
    target = DEST / "evidence.json"
    write_json(target, {"status": status, "files": {p.relative_to(DEST).as_posix(): evidence_ref(p)
                                           for p in sorted(DEST.rglob("*")) if p.is_file() and p != target}})


def archive(run):
    epochs, total = 0, 0
    for ds in DATASETS:
        case = run / ds.tag
        if not (case / "train.exit").exists():
            continue
        archive_training(case, destination=ds.destination, train_images=ds.train_images, arms=ds.arms)
        root = ds.destination / "training"
        blocks, points = [], []
        for arm in ds.arms:
            history = root / arm / "history.json.gz"
            if not history.exists():
                continue
            for row in json.loads(gzip.decompress(history.read_bytes())):
                epochs += 1
                step = (row["epoch"] - 1) * ds.steps
                arrays = np.asarray(row["density_block_updates"])
                need(arrays.shape == (ds.steps, 4) and np.isfinite(arrays).all(), "independent gradient evidence differs")
                blocks.extend({"arm": arm, "update": step + i, **{f"block{k}_gradient_l2": v for k, v in enumerate(values, 1)}}
                              for i, values in enumerate(arrays, 1))
                if arm == "UJ":
                    p = np.asarray(row["unshared_point_updates"])
                    need(p.shape == (ds.steps, len(UNSHARED_POINT_FIELDS)) and np.isfinite(p).all(), "point update evidence differs")
                    points.extend({"arm": arm, "update": step+i, **dict(zip(UNSHARED_POINT_FIELDS, v, strict=True))}
                                  for i, v in enumerate(p, 1))
        total += len(blocks)
        if blocks:
            table(root / "independent_block_updates.csv", blocks)
        if points:
            table(root / "point_updates.csv", points)
    for name in ("train.exit", "train.log", "train.started_at", "train.ended_at"):
        (DEST / name).write_bytes((run / name).read_bytes())
    done = (run / "train.exit").read_text().strip() == "0"
    need(not done or (epochs, total) == (240, 11040), "training archive coverage differs")
    status = "TRAINING COMPLETE" if done else "BLOCKED"
    (DEST / "training.md").write_text(f"# LC-030A training\n\n**{status}**. {epochs} epochs and {total:,} updates archived.\n\n"
        "[SHA](SHA/training.md) · [SHB](SHB/training.md)\n", encoding="utf-8")
    inventory(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--dataset", choices=BY_TAG)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.tests)
    elif args.phase == "train":
        train(args.run, BY_TAG[args.dataset])
    else:
        archive(args.run)
