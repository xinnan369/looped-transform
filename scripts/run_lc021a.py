"""Freeze SHB train400 and execute five train-only factorial arms."""

import argparse
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from shutil import copyfile
import os
import subprocess
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from loopcrowd.benchmark import in_frame
from loopcrowd.calibration import json_digest
from loopcrowd.datasets import _shanghai_points
from loopcrowd.experiment import file_sha, make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest, write_manifest
from loopcrowd.model import pretrained_path
from loopcrowd.scheduling import UpdateSchedule
from loopcrowd.training import FULL_SHB_UPDATE_FIELDS, fit
from scripts.archive_lc014a import save_gzip, table
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc014a import Guard
from scripts.run_lc015b import EXPOSURE, MANIFEST, WEIGHT, read
from scripts.run_lc016a_official import git
from scripts.run_lc018a import BOUNDARIES, synthetic


BASE = "4252e1d0503f9f7765627ebfc7c10d5a72632a5e"
DEST = Path("reports/LC-021A")
FREEZE = DEST / "freeze.json"
DERIVED = DEST / "shb_train400.jsonl"
AUDIT = Path("reports/LC-012A/data_audit.json")
ARMS = ("A", "B", "C", "D", "U")
PARAMETERS = dict(zip(ARMS, (1639258, 1639258, 1638470, 1638470, 2931206), strict=True))
UPDATES = 8000
UPDATES_PER_EPOCH = 200
BUDGET_SECONDS = 3 * 3600
CUTOFF = .31
F_INITIAL = "45833b1e16bc61485cd47c1f7de2f9530b03655c609edcac09dbab9ec5006696"


def full_records(records):
    need(len({r.image_id for r in records}) == len(records)
         and len({Path(r.image_path).resolve() for r in records}) == len(records), "duplicate ID or overlapping image path")
    return [replace(r, split="train") if r.split == "val" else r for r in sorted(records, key=lambda x: x.image_id)]


def asset_row(record, audit, rejected, *, shape=True):
    path = Path(record.image_path)
    annotation = path.parent.parent / "ground_truth" / f"GT_{path.stem}.mat"
    binds = {"image_sha256": file_sha(path), "annotation_sha256": file_sha(annotation)}
    need(binds["annotation_sha256"] == audit["annotation_sha256"][record.image_id], f"{record.image_id}: annotation SHA differs")
    if shape:
        with Image.open(path) as image:
            need(image.size == (record.image_width, record.image_height), f"{record.image_id}: native image dimensions differ")
    original = _shanghai_points(annotation) - audit["coordinate_base"]
    valid = in_frame(original, record.image_width, record.image_height)
    np.testing.assert_array_equal(original[valid], np.asarray(record.points).reshape(-1, 2))
    removals = rejected.get(record.image_id, [])
    need(np.flatnonzero(~valid).tolist() == [row["point_index"] for row in removals], f"{record.image_id}: OOB indices differ")
    np.testing.assert_array_equal(original[~valid], np.asarray([row["point_xy"] for row in removals]).reshape(-1, 2))
    return {"id": record.image_id, "width": record.image_width, "height": record.image_height,
            "original_gt": len(original), "cleaned_gt": int(valid.sum()), "oob": len(removals), **binds}


def rejection_index(audit):
    rejected = defaultdict(list)
    for row in audit["out_of_bounds_log"]:
        rejected[row["image_id"]].append(row)
    return {image_id: sorted(rows, key=lambda r: r["point_index"]) for image_id, rows in rejected.items()}


def derive_data(source):
    need(file_sha(source) == MANIFEST, "historical manifest SHA differs")
    audit = read(AUDIT)
    original = read_manifest(source)
    rejected = rejection_index(audit)
    reviewed = read(Path("reports/LC-016A/freeze.json"))["dev_assets"]
    official = read(Path("reports/LC-019A/evaluation_freeze.json"))["ordered_shb_official"]
    expected_images = reviewed | {row["id"]: row for row in official}
    need(audit["manifest_sha256"] == MANIFEST and all(
         [r.image_id for r in original if r.split == split] == audit["ordered_image_ids"][split]
         for split in ("train", "val", "test")), "audited split or ordered IDs differ")
    need([sum(r.split == split for r in original) for split in ("train", "val", "test")] == [360, 40, 316],
         "historical splits differ")
    derived = full_records(original)
    assets = {"train": [], "test": []}
    for r in derived:
        row = asset_row(r, audit, rejected)
        need(all(row[k] == expected_images[r.image_id][k] for k in ("image_sha256", "annotation_sha256")),
             f"{r.image_id}: image or annotation changed since the reviewed freeze")
        assets[r.split].append(row)
    for split, totals in (("train", (400, 49280, 49151, 129)), ("test", (316, 39208, 39121, 87))):
        rows = assets[split]
        need((len(rows), *(sum(r[key] for r in rows) for key in ("original_gt", "cleaned_gt", "oob"))) == totals,
             f"{split}: label policy totals differ")
    need([r for r in derived if r.split == "test"] == [r for r in original if r.split == "test"], "derived test rows changed")
    return derived, assets, rejected


def configs():
    base = read(Path("reports/LC-017A/freeze.json"))["config"] | {
        "full_shb_train_only": True, "count_threshold": CUTOFF}
    a = base.copy()
    b = base | {"variant": "shared_4"}
    c, d = ({k: v for k, v in cfg.items() if k != "hqr"} for cfg in (a, b))
    u = {k: v for k, v in base.items() if k not in ("hqr", "loop_norm", "qp_lcu", "continuous_time")}
    u["variant"] = "shifted_unshared_4"
    return dict(zip(ARMS, (a, b, c, d, u), strict=True))


def plan_models():
    plans, states = {}, {}
    tile = torch.zeros(1, 3, 512, 512)
    for arm, config in configs().items():
        seed_all(42)
        model = make_model(config, initialize=True).eval()
        named = list(model.parameters())
        count = sum(p.numel() for p in named)
        need(count == PARAMETERS[arm] and len({p.data_ptr() for p in named}) == len(named), f"{arm}: parameters differ")
        plans[arm] = {"config": config, "config_sha256": json_digest(config), "initial_sha256": state_sha(model),
            "common_backbone_decoder_sha256": state_sha(model, prefixes=("p2.", "p3.", "project.", "fuse.", "point_")),
            "first_block_sha256": state_sha(model, prefixes=("blocks.0.",)), "parameters": count,
            "rng_sha256": json_digest(torch.get_rng_state().tolist()),
            "final_only": forward_costs(model, tile), "training_midpoint_final": forward_costs(model, tile, depth_midpoint=True),
            "all_four_readouts": forward_costs(model, tile, depth_staged=True)}
        if arm != "U":
            plans[arm]["timegate_sha256"] = state_sha(model.time_gates)
        synthetic(model, config, "F" if arm != "U" else "U", "bf16")
        need(state_sha(model) == plans[arm]["initial_sha256"], f"{arm}: synthetic forward changed initial state")
        states[arm] = model.state_dict()
    need(len({p["common_backbone_decoder_sha256"] for p in plans.values()}) ==
         len({p["first_block_sha256"] for p in plans.values()}) == 1, "common backbone, decoder or first block differs")
    need(len({plans[a]["rng_sha256"] for a in ARMS[:4]}) == len({plans[a]["timegate_sha256"] for a in ARMS[:4]}) == 1,
         "common factorial RNG or TimeGates differ")
    need(plans["A"]["initial_sha256"] == plans["B"]["initial_sha256"] == F_INITIAL
         and plans["C"]["initial_sha256"] == plans["D"]["initial_sha256"], "shift-only initial states differ")
    need(states["A"].keys() - states["C"].keys() == {"coordinate_update.weight", "coordinate_update.bias"},
         "HQR removal changed unrelated state keys")
    torch.testing.assert_close({k: states["A"][k] for k in states["C"]}, states["C"], atol=0, rtol=0)
    return plans


def weight_binding():
    observed = evidence_ref(pretrained_path())
    need(observed == {"sha256": WEIGHT, "bytes": 46830571}, "existing cached ImageNet R18 bytes differ")
    prior = read(Path("reports/LC-019A/freeze.json"))
    need(prior["cached_r18"] == observed and prior["cached_r18_source"]["requested"] == "IMAGENET1K_V1"
         and prior["cached_r18_source"]["sha256"] == WEIGHT and prior["cached_r18_source"]["cache_path"] == str(pretrained_path()),
         "cache provenance differs")
    return observed | {"historical_source": prior["cached_r18_source"]}


def preflight(source, tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not FREEZE.exists() and not DERIVED.exists() and not git("status", "--porcelain"), "preflight requires a fresh clean checkout")
    weight = weight_binding()
    records, assets, rejected = derive_data(source)
    train = [r for r in records if r.split == "train"]
    plans = plan_models()
    trajectory = list(exposure(train, source.parent, plans["A"]["config"], expected_steps=200, expected_warmup=400))
    need(len(trajectory) == 40 and all(list(exposure(train, source.parent, plans[arm]["config"],
         expected_steps=200, expected_warmup=400)) == trajectory for arm in ARMS[1:]), "full-train exposure differs among arms")
    write_manifest(DERIVED, records)
    need(read_manifest(DERIVED) == records, "derived manifest roundtrip changed records")
    write_json(FREEZE, {"issue": 97, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
        "tests": evidence_ref(tests), "historical_manifest": evidence_ref(source), "derived_manifest": evidence_ref(DERIVED),
        "historical_dataset_audit": evidence_ref(AUDIT), "weights": weight,
        "assets": assets, "out_of_bounds": rejected, "plans": plans, "train_exposure": trajectory,
        "order": list(ARMS), "updates_per_arm": UPDATES, "warmup_updates": 400, "epochs": 40, "validation_sweeps": 0,
        "max_updates": 5 * UPDATES, "gpu_seconds_cap_including_evaluation": BUDGET_SECONDS, "count_strict": CUTOFF,
        "raw_strict": .05, "density_tertiles": list(BOUNDARIES),
        "density_source": "frozen historical SHB training-only 360-image LC-007B/LC-012A bins",
        "exact_resume": "disabled for the one-attempt experiment", "official_test_scored": False, "sha_official": "sealed"})
    print("SHB manifest frozen: train400, val0, test316; five matching 40×200 optimizer trajectories.", flush=True)


def check_binding(frozen, *, derived=DERIVED):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision)
    need(not git("status", "--porcelain") and torch.__version__ == frozen["torch"]
         and evidence_ref(derived) == frozen["derived_manifest"] and weight_binding() == frozen["weights"],
         "execution checkout, derived manifest or cache binding differs")
    return revision


def check_headroom(*, allow_self=False, min_gib=8):
    rows = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"],
                                   text=True).splitlines()
    active = {r.strip() for r in rows if r.strip()}
    if allow_self:
        active.discard(str(os.getpid()))
    need(not active and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
         and "3090" in torch.cuda.get_device_name(0) and torch.cuda.mem_get_info()[0] >= min_gib * 2**30,
         f"RTX3090 idle BF16/headroom gate failed, other compute PIDs {sorted(active)}")
    return torch.cuda.mem_get_info()[0]


class DeadlineGuard(Guard):
    def __init__(self, deadline, *, updates=UPDATES):
        super().__init__(updates)
        self.deadline = deadline

    def check(self, operation=None):
        super().check(operation)
        need(perf_counter() < self.deadline, "reached the frozen training GPU deadline")


def seal_checkpoint(folder, frozen, arm, revision, *, train_images=400):
    plan = frozen["plans"][arm]
    config = plan["config"]
    batch, epochs = config["batch_size"], config["epochs"]
    batch_updates = (train_images + batch - 1) // batch
    updates = epochs * batch_updates
    warmup = UpdateSchedule(None, config, updates).warmup_updates
    manifest_path = folder / "run_manifest.json"
    history_path = folder / "history.json"
    native = read(manifest_path)
    history = read(history_path)
    index = read(folder / "checkpoint_index.json")
    reference = evidence_ref(folder / "last.pt")
    need((native["execution"], native["completed_epochs"], native["global_step"], native["validation_sweeps"],
          native["official_forwards"], native["warmup_updates"], native["updates_per_epoch"], native["best_epoch"])
         == ("completed", epochs, updates, 0, 0, warmup, batch_updates, 0)
         and native["train_only"] is True and native["data"]["validation_images"] == 0
         and native["data"]["training_images"] == train_images
         and native["data"]["sha256"] == frozen["derived_manifest"]["sha256"]
         and native["config"] == plan["config"] and native["config_sha256"] == plan["config_sha256"]
         and native["initial_state_sha256"] == plan["initial_sha256"]
         and native["git_commit"] == revision and native["checkpoints"]["last.pt"]["sha256"] == reference["sha256"]
         and len(history) == len(index) == epochs and not (folder / "best.pt").exists() and not (folder / "images").exists(),
         f"{arm}: incomplete or mismatched train-only checkpoint")
    exposure_rows = plan.get("train_exposure", frozen["train_exposure"])
    for e, (item, expected, ledger) in enumerate(zip(history, exposure_rows, index, strict=True), 1):
        samples = np.asarray(item["full_shb_updates"])
        need((item["epoch"], item["optimizer_updates"], item["global_step"], item["ema_step"], item["amp_skipped_updates"])
             == (e, batch_updates, e*batch_updates, e*batch_updates, 0)
             and (ledger["epoch"], ledger["step"]) == (e, e*batch_updates)
             and not any(k in item for k in ("validation", "early_validation", "ema_validation", "depth_live_validation"))
             and all(item[key] == expected[key] for key in EXPOSURE)
             and json_digest(item["learning_rates"]) == expected["learning_rates_sha256"]
             and samples.shape == (batch_updates, len(FULL_SHB_UPDATE_FIELDS)) and np.isfinite(samples).all(),
             f"{arm}: invalid E{e} audited exposure or update trace")
        if arm != "U":
            time = item["continuous_time"]
            need(time["depths"] == [4] * batch_updates and time["sha256"] == json_digest(time["depths"])
                 and ("hqr_rank_loss" in time["per_depth"]["4"]) == bool(config.get("hqr")),
                 f"{arm}: K4 or HQR diagnostics differ")
    need(index[-1]["sha256"] == reference["sha256"], f"{arm}: checkpoint index digest differs")
    endpoint = {"epoch": epochs, "ema_step": updates}
    model, _ = reconstruct({"path": str(folder / "last.pt"), "config_sha256": plan["config_sha256"], **reference, **endpoint},
                           plan["config"], frozen["derived_manifest"]["sha256"], revision, endpoint, require_validation=False)
    need(all(torch.isfinite(v).all() for v in model.buffers()), f"{arm}: nonfinite live buffers")
    return model, {"checkpoint": reference, **endpoint, "checkpoint_path": str(folder / "last.pt"),
        "config_sha256": plan["config_sha256"], "model_state_sha256": state_sha(model), "training_commit": revision,
        "run_manifest": evidence_ref(manifest_path), "history": evidence_ref(history_path), "parameters": plan["parameters"],
        "dense_final_only": plan["final_only"]["dense_flops"], "dense_four_readout": plan["all_four_readouts"]["dense_flops"],
        "dense_midpoint_final": plan["training_midpoint_final"]["dense_flops"],
        "peak_allocated_bytes": max(r["peak_train_allocated_bytes"] for r in history),
        "peak_reserved_bytes": max(r["peak_train_reserved_bytes"] for r in history)}


def train(run):
    frozen = read(FREEZE)
    revision = check_binding(frozen)
    need(frozen["order"] == list(ARMS) and frozen["max_updates"] == 40000 and frozen["count_strict"] == CUTOFF,
         "frozen run scope differs")
    audit = read(AUDIT)
    train_records = read_manifest(DERIVED, splits=("train",))
    rejected = rejection_index(audit)
    need([asset_row(r, audit, rejected) for r in train_records] == frozen["assets"]["train"],
         "train400 files no longer match their frozen bytes")
    for arm, config in configs().items():
        need(frozen["plans"][arm]["config"] == config, f"{arm}: frozen recipe changed")
    run_arms(run, frozen, revision)


def run_arms(run, frozen, revision, *, derived=DERIVED, arms=ARMS, train_images=400,
             dataset="shanghaitech_b", min_gib=8, freeze_path=None, budget_seconds=BUDGET_SECONDS,
             shared_deadline=None):
    config = frozen["plans"][arms[0]]["config"]
    batch, epochs = config["batch_size"], config["epochs"]
    updates = epochs * ((train_images + batch - 1) // batch)
    need(all((frozen["plans"][arm]["config"]["batch_size"], frozen["plans"][arm]["config"]["epochs"]) ==
             (batch, epochs) for arm in arms), "train-only arm horizons differ")
    headroom = check_headroom(allow_self=shared_deadline is not None, min_gib=min_gib)
    budget = perf_counter()
    deadline = budget + budget_seconds if shared_deadline is None else shared_deadline
    budget_seconds = deadline - budget
    need(budget_seconds > 0, "training GPU deadline has already expired")
    output = run / "training"
    output.mkdir()
    freeze_path = freeze_path or derived.parent / "freeze.json"
    write_json(output / "binding.json", {"commit": revision, "freeze": evidence_ref(freeze_path), "order": list(arms),
        "initial_free_bytes": headroom, "gpu": torch.cuda.get_device_name(0), "max_updates": len(arms) * updates,
        "validation_sweeps": 0, "official_forwards": 0, "downloads": 0, "budget_seconds": budget_seconds})
    sealed = {}
    for arm in arms:
        guard = DeadlineGuard(deadline, updates=updates)
        guard.check()
        torch.cuda.empty_cache()
        headroom = check_headroom(allow_self=True, min_gib=min_gib)
        plan = frozen["plans"][arm]
        exposure_rows = plan.get("train_exposure", frozen["train_exposure"])
        expected = {"manifest_sha256": frozen["derived_manifest"]["sha256"], "initial_sha256": plan["initial_sha256"],
            "density_tertiles": frozen["density_tertiles"],
            "trajectory": [(r["crop_order_sha256"], r["learning_rates_sha256"]) for r in exposure_rows],
            "crop_exposure": [{k: row[k] for k in EXPOSURE if k != "crop_order_sha256"} for row in exposure_rows]}
        begin = perf_counter()
        write_json(output / "progress.json", {"arm": arm, "completed": list(sealed), "status": "running"})
        print(f"{freeze_path.parent.name} {arm} started, {train_images} training images and {updates:,} updates", flush=True)
        if "uj_prefix" in plan:
            expected["uj_prefix"] = plan["uj_prefix"]
        if "bj_l_prefix" in plan:
            expected["bj_l_prefix"] = plan["bj_l_prefix"]
        result = fit(plan["config"], derived, output / arm, torch.device("cuda:0"), guard=guard, expected=expected,
                     train_only=True, train_only_dataset=dataset, loop_schedule=[4] * updates if arm != "U" else None)
        guard.check()
        need((result["execution"], result["global_step"], guard.updates) == ("completed", updates, updates),
             f"{arm}: incomplete train-only execution")
        _, facts = seal_checkpoint(output / arm, frozen, arm, revision, train_images=train_images)
        sealed[arm] = facts | {"seconds": perf_counter() - begin, "free_bytes_before_arm": headroom}
        write_json(output / "sealed.json", sealed)
    used = perf_counter() - budget
    need(used < budget_seconds and list(sealed) == list(arms), "cannot close incomplete or over-budget training")
    write_json(output / "progress.json", {"status": "completed", "completed": list(sealed), "gpu_budget_seconds_used": used})


def archive(run, *, destination=DEST, arms=ARMS, train_images=400, batch_size=2, epochs=40):
    folder = run / "training"
    target = destination / "training"
    steps = (train_images + batch_size - 1) // batch_size
    target.mkdir()
    for name in ("train.exit", "train.started_at", "train.ended_at"):
        copyfile(run / name, target / name)
    save_gzip(run / "train.log", target / "train.log.gz")
    for name in ("binding.json", "sealed.json", "progress.json"):
        if (folder / name).is_file():
            copyfile(folder / name, target / name)
    success = (run / "train.exit").read_text().strip() == "0"
    rows = []
    for arm in arms:
        source = folder / arm
        if not source.is_dir():
            continue
        out = target / arm
        out.mkdir()
        for name in ("run_manifest.json", "checkpoint_index.json", "history.json", "mismatched_epoch.json"):
            if (source / name).is_file():
                save_gzip(source / name, out / f"{name}.gz")
        refs = {p.name: evidence_ref(p) for p in sorted(source.glob("*.pt"))}
        write_json(out / "local_checkpoints.json", refs)
        if (source / "history.json").is_file():
            for h in read(source / "history.json"):
                for batch, (rate, values) in enumerate(zip(h["learning_rates"], h["full_shb_updates"], strict=True), 1):
                    rows.append({"arm": arm, "epoch": h["epoch"], "batch": batch,
                        "update": (h["epoch"] - 1) * steps + batch, "learning_rate": rate,
                        **dict(zip(FULL_SHB_UPDATE_FIELDS, values, strict=True))})
    if rows:
        table(target / "updates.csv", rows)
    if success:
        sealed = read(folder / "sealed.json")
        status = read(folder / "progress.json")
        need(len(rows) == len(arms) * epochs * steps and list(sealed) == list(arms)
             and read(folder / "progress.json")["status"] == "completed", "cannot publish incomplete training")
        lines = [f"# {destination.name} · Train-only execution", "",
            f"**COMPLETE**. All {len(arms)} endpoints completed at E{epochs} EMA step {epochs * steps} with zero validation sweeps.",
            "", f"Training used {status['gpu_budget_seconds_used']:.1f} seconds of the shared "
                f"{read(folder / 'binding.json')['budget_seconds']:,} second GPU cap.",
            "", "| Arm | Updates | Checkpoint SHA-256 | Peak reserved bytes |", "|---|---:|---|---:|"]
        for arm, info in sealed.items():
            lines.append(f"| {arm} | {info['ema_step']} | {info['checkpoint']['sha256']} | {info['peak_reserved_bytes']:,} |")
        lines.extend(["", "[Training hashes and logs](training/evidence.json) · [Per-update records](training/updates.csv) · "
                      "[Frozen data and schedules](freeze.json)"])
        (destination / "training.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        (destination / "training.md").write_text(f"# {destination.name} · Train-only execution\n\n"
            "**PARTIAL / STOP**. [Saved local checkpoint hashes and logs](training/evidence.json)\n", encoding="utf-8")
    write_json(target / "evidence.json", {"status": "COMPLETE" if success else "PARTIAL / STOP", "run": str(run),
        "updates_archived": len(rows), "validation_sweeps": 0, "official_forwards": 0,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "train", "archive"))
    p.add_argument("--source", type=Path)
    p.add_argument("--tests", type=Path)
    p.add_argument("--run", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.phase == "freeze":
        preflight(a.source, a.tests)
    elif a.phase == "train":
        train(a.run)
    else:
        archive(a.run)
