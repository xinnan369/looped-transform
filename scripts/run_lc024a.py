"""Freeze and run the E80/batch-8 SHA comparison on the original cohort."""

import argparse
import gzip
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.scheduling import UpdateSchedule
from scripts.archive_lc014a import table
from scripts.eval_lc022a import verified_official
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc018a import synthetic
from scripts.run_lc021a import BUDGET_SECONDS, archive, check_binding, run_arms, weight_binding
from scripts.run_lc022a import ARMS, DERIVED, DEST as PRIOR, SOURCE, local_metadata


BASE = "02d3dc5a5e1cc4b993eab4545cb98f4a03929632"
DEST = Path("reports/LC-024A")
FREEZE = DEST / "freeze.json"
IMAGES, EPOCHS, BATCH, STEPS, WARMUP = 299, 80, 8, 38, 152
UPDATES = EPOCHS * STEPS
MIN_GIB = 12
MANIFEST_SHA = "2164e89204b8d76d724ff87921d342a1b1ce0a1b6d5633ea00a9e76c7c122d3b"


def assets(source, prior):
    need(evidence_ref(DERIVED) == prior["derived_manifest"] and prior["derived_manifest"]["sha256"] == MANIFEST_SHA
         and evidence_ref(source) == prior["historical_manifest"] and weight_binding() == prior["weights"],
         "original SHA manifest or pretrained weights differ")
    train = read_manifest(DERIVED, splits=("train",))
    cohort, test_meta = verified_official(source, prior)
    train_meta = local_metadata(train, source)
    rows = train_meta + test_meta
    need(len(train) == IMAGES and len(cohort) == 182 and len(read_manifest(DERIVED)) == 481
         and len({r["image_sha256"] for r in rows}) == 481 and len({r["id"] for r in rows}) == 481
         and train_meta == prior["assets"]["train"] and "train/IMG_121" not in {r["id"] for r in train_meta}
         and "test/IMG_98" in {r["id"] for r in test_meta}, "exact approved cohort differs")
    totals = [[sum(r[k] for r in s) for k in ("original_gt", "cleaned_gt", "oob")] for s in (train_meta, test_meta)]
    need(totals == [[162551, 162257, 294], [78970, 78862, 108]], "SHA original or cleaned GT count differs")
    return train


def plans(prior):
    result = {}
    for arm in ARMS:
        old = prior["plans"][arm]
        config = old["config"] | {"epochs": EPOCHS, "batch_size": BATCH}
        seed_all(42)
        model = make_model(config, initialize=True).eval()
        initial = state_sha(model)
        params = list(model.parameters())
        tile = torch.zeros(1, 3, 512, 512)
        need(initial == old["initial_sha256"] and
             state_sha(model, prefixes=("p2.", "p3.", "project.", "fuse.", "point_")) == old["common_backbone_decoder_sha256"]
             and state_sha(model, prefixes=("blocks.0.",)) == old["first_block_sha256"]
             and sum(p.numel() for p in params) == old["parameters"] and len({p.data_ptr() for p in params}) == len(params)
             and forward_costs(model, tile) == old["final_only"]
             and forward_costs(model, tile, depth_midpoint=True) == old["training_midpoint_final"],
             f"{arm}: #100 architecture, weights or compute scope changed")
        proof = [synthetic(model, config, "F" if arm == "B" else "U", p) for p in ("fp32", "bf16")]
        need(state_sha(model) == initial, "CPU probe changed initialized state")
        result[arm] = old | {"config": config, "config_sha256": json_digest(config), "synthetic": proof}
    return result


def memory_preflight():
    previous = read(PRIOR / "training/sealed.json")
    inspected = subprocess.check_output(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-gpu=name,memory.free", "--format=csv,noheader,nounits"],
        text=True).strip().splitlines()
    active = subprocess.check_output(
        ["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True).strip()
    need(len(inspected) == 1 and "RTX 3090" in inspected[0] and not active, "RTX 3090 preflight sees an active compute job")
    free = int(inspected[0].rsplit(",", 1)[1]) * 2**20
    prior_peak = {arm: previous[arm]["peak_reserved_bytes"] for arm in ARMS}
    estimate = {arm: prior_peak[arm] * 4 + 2**30 for arm in ARMS}
    need(free >= MIN_GIB * 2**30 and max(estimate.values()) < MIN_GIB * 2**30,
         "batch-8 preflight found insufficient estimated memory headroom")
    return {"prior_peak_reserved_bytes": prior_peak, "heuristic_bytes": estimate, "free_bytes_at_preflight": free,
            "minimum_free_gib": MIN_GIB, "method": "4 times peak E40/batch2 reservation plus 1 GiB; no GPU probe forward"}


def freeze(source, tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not git("status", "--porcelain") and not FREEZE.exists(), "freeze requires a clean worktree")
    prior = read(PRIOR / "freeze.json")
    train = assets(source, prior)
    models = plans(prior)
    trajectory = list(exposure(train, source.parent, models["B"]["config"], expected_steps=STEPS, expected_warmup=WARMUP))
    need(len(trajectory) == EPOCHS and trajectory ==
         list(exposure(train, source.parent, models["U"]["config"], expected_steps=STEPS, expected_warmup=WARMUP)),
         "B and U crop or LR schedules differ")
    schedule = UpdateSchedule(SimpleNamespace(param_groups=[]), models["B"]["config"], UPDATES)
    rates = []
    for _ in range(UPDATES):
        rates.append(schedule.apply())
        schedule.global_step += 1
    need(schedule.warmup_updates == WARMUP and (rates[0], rates[151], rates[152], rates[-1]) ==
         (2e-5, 2e-4, 2e-4, 2e-5), "schedule endpoints differ")
    for idx, row in enumerate(trajectory):
        need(json_digest(rates[idx * STEPS:(idx + 1) * STEPS]) == row["learning_rates_sha256"], "LR replay differs")
    first_40 = {key: sum(new[key] == old[key] for new, old in zip(trajectory[:40], prior["train_exposure"], strict=True))
                for key in ("image_order_sha256", "crop_order_sha256")}
    write_json(FREEZE, prior | {"issue": 102, "base": BASE, "implementation_commit": revision, "torch": torch.__version__,
        "prior_freeze": evidence_ref(PRIOR / "freeze.json"), "tests": evidence_ref(tests), "plans": models,
        "train_exposure": trajectory, "epochs": EPOCHS, "batch_size": BATCH, "final_batch_size": IMAGES % BATCH,
        "steps_per_epoch": STEPS, "updates_per_arm": UPDATES, "max_updates": 2 * UPDATES, "warmup_updates": WARMUP,
        "images_seen_per_arm": IMAGES * EPOCHS, "first_40_matching_epochs": first_40, "learning_rates_sha256": json_digest(rates),
        "capacity": {"train_images_requiring_768_padding": prior["capacity"]["train_images_requiring_768_padding"],
                     **{key: sum(row[column] for row in trajectory) for key, column in (
                         ("total_sampled_heads", "sampled_gt"), ("total_overflow_heads", "overflow_gt"),
                         ("total_padding_pixels", "padding_pixels"))}},
        "memory_preflight": memory_preflight(), "gpu_seconds_cap_including_evaluation": BUDGET_SECONDS})
    print(f"Frozen 80 × 38 updates per arm, 152 warmup, 23,920 crops, matching first 40 epochs {first_40}", flush=True)


def train(run, source):
    frozen = read(FREEZE)
    revision = check_binding(frozen, derived=DERIVED)
    prior = read(PRIOR / "freeze.json")
    need(evidence_ref(PRIOR / "freeze.json") == frozen["prior_freeze"] and frozen["max_updates"] == 6080
         and frozen["validation_sweeps"] == 0 and frozen["order"] == list(ARMS)
         and all(frozen["plans"][a]["config"] == prior["plans"][a]["config"] | {"epochs": EPOCHS, "batch_size": BATCH}
                 for a in ARMS), "E80 configuration differs")
    assets(source, prior)
    run_arms(run, frozen, revision, derived=DERIVED, arms=ARMS, train_images=IMAGES, dataset="shanghaitech_a",
             min_gib=MIN_GIB, freeze_path=FREEZE)


def archive_training(run, *, destination=DEST, arms=ARMS):
    archive(run, destination=destination, arms=arms, train_images=IMAGES, batch_size=BATCH, epochs=EPOCHS)
    target = destination / "training"
    rows = []
    for arm in arms:
        history = target / arm / "history.json.gz"
        if history.is_file():
            for h in json.loads(gzip.decompress(history.read_bytes())):
                rows.append({"arm": arm, "epoch": h["epoch"], "crops": h["crops"], "ema_step": h["ema_step"],
                             "loss": h["loss"], "early_loss": h["early_loss"], "final_loss": h["final_loss"],
                             "gradient_l2_mean": h["gradient_l2"]["mean"], "start_lr": h["learning_rates"][0],
                             "end_lr": h["learning_rates"][-1], "valid_crop_pixels": h["valid_crop_pixels"],
                             "padding_pixels": h["crops"] * 768**2 - h["valid_crop_pixels"],
                             "sampled_gt": h["sampled_gt"], "overflow_gt": h["overflow_gt"],
                             "crop_order_sha256": h["crop_order_sha256"], "image_order_sha256": h["image_order_sha256"],
                             "seconds": h["train_seconds"], "peak_allocated_bytes": h["peak_train_allocated_bytes"],
                             "peak_reserved_bytes": h["peak_train_reserved_bytes"]})
    if rows:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        table(target / "epochs.csv", rows)
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.3), layout="constrained")
        for arm in arms:
            selected = [r for r in rows if r["arm"] == arm]
            for ax, key, label in zip(axes, ("final_loss", "gradient_l2_mean"), ("Final point loss", "Mean gradient L2"), strict=True):
                ax.plot([r["epoch"] for r in selected], [r[key] for r in selected], label=arm)
                ax.set(xlabel="Epoch", ylabel=label)
                ax.grid(alpha=.2)
        for ax in axes:
            ax.legend()
        fig.savefig(target / "curves.png", dpi=150)
        plt.close(fig)
        with (destination / "training.md").open("a", encoding="utf-8") as stream:
            stream.write("\n[Epoch and resource records](training/epochs.csv) · [Training curves](training/curves.png)\n")
    evidence = read(target / "evidence.json")
    if evidence["status"] != "COMPLETE":
        evidence["status"] = "BLOCKED"
        report = destination / "training.md"
        report.write_text(report.read_text().replace("PARTIAL / STOP", "BLOCKED"), encoding="utf-8")
    for name in ("epochs.csv", "curves.png"):
        if (target / name).is_file():
            evidence["files"][name] = evidence_ref(target / name)
    write_json(target / "evidence.json", evidence)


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
