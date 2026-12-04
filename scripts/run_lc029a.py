"""Freeze the two paired density screens and run their shared GPU budget in order."""

import argparse
from contextlib import redirect_stderr, redirect_stdout
from dataclasses import dataclass
from datetime import datetime
import gzip
import json
from pathlib import Path
import traceback

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.model import SPATIAL_SCHEDULES
from scripts.archive_lc014a import table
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
DEST = Path("reports/LC-029A")
ARMS = ("F", "P")
MODES = dict(zip(ARMS, ("fixed", "progressive"), strict=True))
CAP = 21600
FIELDS = ("kernel_grad_l2", *(f"residual_rms_call{k}" for k in range(1, 5)), *(f"state_rms_call{k}" for k in range(1, 5)))
FIXED = ("src/loopcrowd/density_regression.py", "src/loopcrowd/data.py", "src/loopcrowd/inference.py")
SOURCE_FILES = (*FIXED, "src/loopcrowd/training.py", "src/loopcrowd/model/__init__.py",
                "scripts/eval_lc026a.py", "scripts/eval_lc029a.py", "scripts/run_lc029a.py")


@dataclass(frozen=True)
class Dataset:
    tag: str
    name: str
    source: Path
    derived: Path
    prior: Path
    train_images: int
    test_images: int

    @property
    def destination(self):
        return DEST / self.tag

    @property
    def steps(self):
        return (self.train_images + 7) // 8


DATASETS = (
    Dataset("SHA", "shanghaitech_a", SHA_SOURCE, SHA_MANIFEST, SHA_PRIOR, 299, 182),
    Dataset("SHB", "shanghaitech_b", SHB_SOURCE, SHB_MANIFEST, SHB_PRIOR, 400, 316),
)


def baseline(ds):
    root = ds.prior / "results"
    evidence = read(root / "evidence.json")
    folder = "D/density/" if ds.tag == "SHA" else "D/"
    need(evidence["status"] == "COMPLETE / READY_FOR_REVIEW", f"{ds.tag}: baseline incomplete")
    native = {name: ref for name, ref in evidence["files"].items() if name.startswith(folder)}
    need(sum(n.endswith(".npz") for n in native) == ds.test_images, f"{ds.tag}: baseline native files incomplete")
    for name, ref in native.items():
        need(evidence_ref(root / name) == ref, f"{ds.tag}: baseline evidence differs at {name}")
    return {"freeze": evidence_ref(ds.prior / "freeze.json"), "evaluation_freeze": evidence_ref(ds.prior / "evaluation_freeze.json"),
            "inventory": evidence_ref(root / "evidence.json"), "training_seals": evidence_ref(ds.prior / "training/sealed.json")}


def data(ds, prior):
    need(evidence_ref(ds.derived) == prior["derived_manifest"], f"{ds.tag} derived manifest differs")
    if ds.tag == "SHA":
        return sha_assets(ds.source, prior)
    train, _ = shb_assets(ds.source, prior)
    return train


def make_plans(prior):
    seed_all(42)
    base = make_model(prior["config"], initialize=True).eval()
    shared = base.state_dict()
    need(state_sha(base) == prior["initial_sha256"], "archived D initial state differs")
    rng = torch.get_rng_state()
    x = torch.zeros(1, 3, 512, 512)
    result = {}
    for arm, mode in MODES.items():
        seed_all(42)
        cfg = prior["config"] | {"spatial_schedule": mode}
        model = make_model(cfg, initialize=True).eval()
        state = model.state_dict()
        need(torch.equal(rng, torch.get_rng_state()) and set(state) == set(shared) | {"spatial_kernel"}
             and all(torch.equal(state[k], v) for k, v in shared.items())
             and model.spatial_kernel.count_nonzero() == 0 and model.spatial_dilations == SPATIAL_SCHEDULES[mode],
             f"{arm}: baseline tensors or shared kernel differ")
        params = sum(p.numel() for p in model.parameters())
        final = forward_costs(model, x)
        need(params == 1639233 and final["dense_flops"] - prior["final_only"]["dense_flops"] == 56623104,
             "spatial parameters or actual functional FLOP scope differs")
        result[arm] = {"config": cfg, "config_sha256": json_digest(cfg), "baseline_initial_sha256": prior["initial_sha256"],
                       "initial_sha256": state_sha(model), "parameters": params, "dilations": model.spatial_dilations,
                       "final_only": final, "training_midpoint_final": forward_costs(model, x, depth_midpoint=True),
                       "all_four_readouts": forward_costs(model, x, depth_staged=True)}
    need(result["F"]["initial_sha256"] == result["P"]["initial_sha256"] and
         result["F"]["final_only"] == result["P"]["final_only"], "F/P initial state or cost differs")
    return result


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not git("status", "--porcelain") and not (DEST / "freeze.json").exists(), "freeze requires a clean tree")
    need(not git("diff", "--name-only", BASE, "--", *FIXED, *(str(ds.prior) for ds in DATASETS)),
         "reviewed density target, inference or baseline changed")
    prepared = {}
    memory = memory_preflight()
    for ds in DATASETS:
        prior = read(ds.prior / "freeze.json")
        bound = baseline(ds)
        records = data(ds, prior)
        plans = make_plans(prior["plans"]["D"])
        schedule = list(exposure(records, ds.source.parent, plans["F"]["config"],
                                 expected_steps=ds.steps, expected_warmup=ds.steps*4))
        need(schedule == prior["train_exposure"] and len(schedule) == 80, f"{ds.tag}: B crop/LR trace differs")
        peak = read(ds.prior / "training/sealed.json")["D"]["peak_reserved_bytes"]
        need(peak + 2**30 < MIN_GIB * 2**30, f"{ds.tag}: estimated spatial residual memory exceeds headroom")
        prepared[ds.tag] = prior | {"issue": 113, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
            "plans": plans, "order": list(ARMS), "baseline": bound, "tests": evidence_ref(tests),
            "max_updates": 2 * 80 * ds.steps, "train_exposure": schedule, "gpu_seconds_cap_including_evaluation": CAP,
            "archive_train_peak_reserved_bytes": peak}
    for ds in DATASETS:
        ds.destination.mkdir()
        write_json(ds.destination / "freeze.json", prepared[ds.tag])
    write_json(DEST / "freeze.json", {"issue": 113, "base": BASE, "implementation_commit": revision,
        "tests": evidence_ref(tests), "sources": {name: evidence_ref(Path(name)) for name in SOURCE_FILES},
        "datasets": {ds.tag: evidence_ref(ds.destination / "freeze.json") for ds in DATASETS},
        "order": ["SHA F", "SHA P", "SHB F", "SHB P"], "max_updates": 14080, "max_model_images": 996,
        "gpu_seconds_cap": CAP, "memory": memory})
    print("SHA F/P and SHB F/P frozen. Zero-initialized shared kernels and all historical crop/LR hashes verified.", flush=True)


def phase(folder, name, action):
    folder.mkdir(exist_ok=True)
    now = lambda: datetime.now().astimezone().isoformat(timespec="seconds")
    with (folder / f"{name}.started_at").open("x") as marker:
        marker.write(now() + "\n")
    code = 1
    try:
        with (folder / f"{name}.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
            try:
                action()
                code = 0
            except BaseException:
                traceback.print_exc()
                raise
    finally:
        (folder / f"{name}.exit").write_text(f"{code}\n")
        (folder / f"{name}.ended_at").write_text(now() + "\n")


def train(run):
    top = read(DEST / "freeze.json")
    need(all(evidence_ref(Path(name)) == ref for name, ref in top["sources"].items()), "frozen source differs")
    spent = 0.
    for ds in DATASETS:
        place = ds.destination / "freeze.json"
        frozen, prior = read(place), read(ds.prior / "freeze.json")
        revision = check_binding(frozen, derived=ds.derived)
        need(evidence_ref(place) == top["datasets"][ds.tag] and baseline(ds) == frozen["baseline"]
             and frozen["train_exposure"] == prior["train_exposure"] and spent < CAP, "frozen dataset binding differs")
        data(ds, prior)
        case = run / ds.tag
        print(f"Starting {ds.tag} F then P", flush=True)
        phase(case, "train", lambda: run_arms(case, frozen, revision, arms=ARMS, derived=ds.derived,
              train_images=ds.train_images, dataset=ds.name, min_gib=MIN_GIB, freeze_path=place, budget_seconds=CAP-spent))
        spent += read(case / "training/progress.json")["gpu_budget_seconds_used"]
    write_json(run / "training_budget.json", {"gpu_seconds_used": spent, "gpu_seconds_cap": CAP, "updates": 14080})


def inventory(status):
    target = DEST / "evidence.json"
    write_json(target, {"status": status, "files": {p.relative_to(DEST).as_posix(): evidence_ref(p)
                                           for p in sorted(DEST.rglob("*")) if p.is_file() and p != target}})


def archive(run):
    total, epochs = 0, []
    for ds in DATASETS:
        case = run / ds.tag
        if not (case / "train.exit").is_file():
            continue
        archive_training(case, destination=ds.destination, train_images=ds.train_images, arms=ARMS)
        path = ds.destination / "training"
        updates = []
        for arm in ARMS:
            history = path / arm / "history.json.gz"
            if not history.exists():
                continue
            for epoch in json.loads(gzip.decompress(history.read_bytes())):
                values = np.asarray(epoch["spatial_updates"])
                number = epoch["epoch"]
                need(values.shape == (ds.steps, len(FIELDS)) and np.isfinite(values).all(),
                     f"{ds.tag}/{arm}: spatial update trace differs")
                updates.extend({"dataset": ds.tag, "arm": arm, "epoch": number, "batch": batch,
                                "update": (number - 1) * ds.steps + batch, **dict(zip(FIELDS, row, strict=True))}
                               for batch, row in enumerate(values, 1))
                epochs.append({"dataset": ds.tag, "arm": arm, "epoch": number,
                               **dict(zip(FIELDS, values.mean(0), strict=True))})
        if updates:
            table(path / "spatial_updates.csv", updates)
        total += len(updates)
    if epochs:
        table(DEST / "spatial_epochs.csv", epochs)
    for name in ("train.exit", "train.started_at", "train.ended_at", "train.log"):
        (DEST / name).write_bytes((run / name).read_bytes())
    complete = (run / "train.exit").read_text().strip() == "0"
    need(not complete or (len(epochs) == 320 and total == 14080), "spatial archive coverage differs")
    status = "TRAINING COMPLETE" if complete else "BLOCKED"
    if complete:
        (DEST / "training_budget.json").write_bytes((run / "training_budget.json").read_bytes())
    (DEST / "training.md").write_text(f"# LC-029A training\n\n**{status}**. {len(epochs)} epochs and {total} "
        "spatial update rows archived.\n\n[Trace](spatial_epochs.csv) · [SHA](SHA/training.md) · [SHB](SHB/training.md)\n")
    inventory(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.tests)
    elif args.phase == "train":
        train(args.run)
    else:
        archive(args.run)
