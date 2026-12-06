"""Prepare, execute and archive the single registered LC-038A replication."""
import argparse
import csv
import itertools
import json
import math
import statistics
import traceback
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.calibration import json_digest
from loopcrowd.data import load_rgb
from loopcrowd.experiment import make_model, seed_all, state_sha, write_json
from loopcrowd.inference import predict_image
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.training import optimizer_for
from scripts.archive_lc014a import table
from scripts.audit_lc038a_cohort import BASE, DEST, gather
from scripts.eval_lc026a import mass_rows
from scripts.eval_lc028a import deploy, parity
from scripts.eval_lc032a import aggregate
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, check_headroom, run_arms, seal_checkpoint, weight_binding
from scripts.run_lc025a import memory_preflight
from scripts.run_lc026a import archive_training
from scripts.run_lc030a import DATASETS, LOCKED, block_hashes, dataset_assets


ARMS = ("BJ43", "UJ43", "BJ44", "UJ44")
CAP = 14400
METRICS = ("mae", "rmse", "nae", "bias", "game0", "game1", "game2", "game3")
GROUPS = ("all", "0", "1–100", "101–500", "501–5000", ">5000")
BLOCKED = "5ff3c4edc806dae9542285d2b2a8ecb44ac61e55"


def init(config):
    seed_all(config["seed"])
    model = make_model(config, initialize=True).eval()
    return model, torch.get_rng_state()


def verify_pair(prior, historical, seed):
    shared = prior["plans"]["J"]
    configs = {
        arm: shared["config"] | {"variant": variant, "seed": seed, "density_seed_replication": True}
        for arm, variant in (("BJ", "shared_4"), ("UJ", "unshared_4"))
    }
    a, arng = init(configs["BJ"])
    b, brng = init(configs["UJ"])
    need(torch.equal(arng, brng) and all(torch.equal(v, b.state_dict()[k]) for k, v in a.state_dict().items())
         and state_sha(a.blocks[0]) == state_sha(b.blocks[0]), "matched common initialization differs")
    if seed == 42:
        for arm, model, rng in (("BJ", a, arng), ("UJ", b, brng)):
            legacy, legacy_rng = init(historical["plans"][arm]["config"] if arm == "UJ" else shared["config"])
            expected = historical["plans"][arm] if arm == "UJ" else shared
            need(state_sha(model) == state_sha(legacy) == expected["initial_sha256"] and torch.equal(rng, legacy_rng),
                 f"{arm} archived seed42 initialization differs")
    plans = {}
    for arm, model, rng, count, pruned in (("BJ", a, arng, 1639451, 1637505), ("UJ", b, brng, 2971739, 2969793)):
        config = configs[arm]
        optimizer = optimizer_for(model, config)
        params = list(model.parameters())
        identities = [id(p) for group in optimizer.param_groups for p in group["params"]]
        cores = block_hashes(model)
        need(sum(p.numel() for p in params if p.requires_grad) == count
             and set(identities) == {id(p) for p in params if p.requires_grad}
             and len(set(identities)) == len(identities)
             and len({p.untyped_storage().data_ptr() for p in params}) == len(params)
             and len(cores) == len(set(cores)) == (1 if arm == "BJ" else 4),
             f"{arm} parameter, storage or optimizer identity mismatch")
        deployment = prior["plans"]["D"]["config"] | {"variant": config["variant"], "seed": seed}
        single = deploy(model, deployment)
        image = torch.zeros(1, 3, 512, 512)
        cost = forward_costs(single, image)["dense_flops"]
        need(sum(p.numel() for p in single.parameters()) == pruned and cost == 40364195840,
             "pruned size or nominal cost differs")
        plans[arm] = {
            "config": config, "config_sha256": json_digest(config), "initial_sha256": state_sha(model),
            "block_core_sha256": cores, "rng_sha256": json_digest(rng.tolist()), "parameters": count,
            "seed_streams": [seed] + ([seed * 1000 + i for i in (2, 3, 4)] if arm == "UJ" else []),
            "deployment_config": deployment, "deployment_parameters": pruned,
            "synthetic_parity": parity(model, single, deployment),
            "final_only": forward_costs(model, image),
            "training_midpoint_final": forward_costs(model, image, depth_midpoint=True),
            "all_four_readouts": forward_costs(model, image, depth_staged=True),
        }
    return plans


def trajectory(records, ds, config):
    # These fields only control target construction. Exposure uses crop origin and sampler order.
    controls = config | {"hqr": False, "qp_lcu": False}
    need(not config.get("photometric"), "unexpected archived photometric augmentation")
    return list(exposure(records, ds.derived.parent, controls, expected_steps=ds.steps, expected_warmup=4 * ds.steps))


def freeze(tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BLOCKED, revision)
    need(not git("status", "--porcelain") and not git("diff", "--name-only", BASE, "--", *LOCKED),
         "checkout or locked implementation differs")
    audit, _ = gather()
    cached = weight_binding()
    memory = memory_preflight()
    need(memory["free_bytes"] >= 12 * 2**30, "requires at least 12 GiB free on the RTX 3090")
    records = {}
    for ds in DATASETS:
        print(f"{ds.tag} CPU preflight", flush=True)
        prior = read(ds.prior / "freeze.json")
        historical = read(ds.destination / "freeze.json")
        train = dataset_assets(ds, prior)
        cohort, assets = ds.verify(ds.source, prior)
        need(len(train) == ds.train_images and len(cohort) == ds.test_images and assets == prior["assets"]["test"],
             f"{ds.tag} cohort differs")
        need(trajectory(train, ds, prior["plans"]["J"]["config"]) == prior["train_exposure"],
             "legacy epoch trajectory differs")
        legacy = verify_pair(prior, historical, 42)
        plans, seen = {}, set(legacy["UJ"]["block_core_sha256"][1:])
        for seed in (43, 44):
            pair = verify_pair(prior, historical, seed)
            extra = set(pair["UJ"]["block_core_sha256"][1:])
            need(len(extra) == 3 and not seen.intersection(extra), "extra core fingerprints reused")
            seen.update(extra)
            for arm, plan in pair.items():
                plan["train_exposure"] = trajectory(train, ds, plan["config"])
                plans[f"{arm}{seed}"] = plan
            need(plans[f"BJ{seed}"]["train_exposure"] == plans[f"UJ{seed}"]["train_exposure"],
                 "paired image/crop/LR binding differs")
        records[ds.tag] = prior | {"plans": plans, "order": list(ARMS), "weights": cached,
            "implementation_commit": revision, "torch": torch.__version__, "legacy_initialization": legacy,
            "archived_per_image": evidence_ref(ds.destination / "results/per_image.csv"),
            "source_manifest": evidence_ref(ds.source), "train_cohort": ds.train_images, "test_cohort": ds.test_images}
        print(f"{ds.tag} paired initialization, synthetic FP32/BF16 parity, assets and 80-epoch trajectories verified", flush=True)
    write_json(DEST / "freeze.json", {"status": "FROZEN", "implementation_commit": revision,
        "reviewed_base": BASE, "previous_blocked_audit": BLOCKED,
        "corrected_issue": "https://github.com/xinnan369/looped-transform/issues/131#issuecomment-7458579893",
        "read_only_cohort_audit": audit, "tests": evidence_ref(tests), "memory": memory, "datasets": records,
        "order": [f"{ds.tag}/{arm}" for ds in DATASETS for arm in ARMS], "updates": 28160,
        "crop_exposures": 223680, "model_images": 1992, "gpu_cap_seconds": CAP, "min_free_gib": 12,
        "downloads": 0, "analysis": {"metrics": METRICS, "count_strata": GROUPS, "sd_ddof": 1,
        "delta": "BJ minus UJ", "relative": "100 * (BJ - UJ) / UJ where UJ != 0",
        "decision": "Report mean MAE and RMSE direction and paired sign counts separately by dataset. Descriptive only."}})
    print("Full CPU preflight PASS", flush=True)


def register():
    (DEST / "protocol.md").write_text(
        "# LC-038A · Registered three-seed replication\n\n"
        "[Issue #131 correction](https://github.com/xinnan369/looped-transform/issues/131#issuecomment-7458579893) "
        "authorizes the exact archived SHA299 cohort. SHA retains all 182 official test images and excludes "
        "train/IMG_121, the duplicate of test/IMG_98. SHB uses 400 training images and 316 test images. "
        f"The original blocked audit is preserved at {BLOCKED}.\n\n"
        "The worker executes SHA then SHB. Within each dataset it runs seeds 43 then 44, with BJ then UJ "
        "at each seed. The eight independent runs end at E80 and use 28,160 updates and 223,680 crops. "
        "The worker seals all eight endpoints before the 1,992 official model-image evaluations. "
        "The single GPU attempt has a shared 14,400-second cap and requires 12 GiB free.\n\n"
        "The freeze records configurations, cohort and source fingerprints, optimizer identities, initial fingerprints, "
        "seed streams, paired exposure trajectories, and the fixed evaluation and reporting protocol. "
        "Seed 42 uses only the original official per-image archive.\n", encoding="utf-8")
    for name in ("results.md", "paper_tables.md", "training.md"):
        (DEST / name).write_text("# LC-038A · " + name.removesuffix(".md").replace("_", " ").capitalize()
            + "\n\n**FROZEN**. The CPU preflight passed. [Execution protocol](protocol.md) · [Freeze](freeze.json)\n",
            encoding="utf-8")
    (DEST / "limitations.md").write_text(
        "# LC-038A · Interpretation limits\n\n"
        "The original model-selection process used the SHA and SHB official cohorts. "
        "This replication measures sensitivity to three registered seeds on those cohorts. "
        "Seed means, sample standard deviations and paired sign counts are descriptive. "
        "The experiment does not establish cross-seed generalization on NWPU.\n", encoding="utf-8")
    inventory("FROZEN")


def stamp(path):
    path.write_text(datetime.now(timezone.utc).isoformat() + "\n")


def execute(run):
    frozen = read(DEST / "freeze.json")
    revision = git("rev-parse", "HEAD")
    need(frozen["status"] == "FROZEN" and frozen["gpu_cap_seconds"] == CAP
         and evidence_ref(DEST / "tests.txt") == frozen["tests"], "execution freeze or CPU test evidence differs")
    cases = {}
    for ds in DATASETS:
        f = frozen["datasets"][ds.tag]
        need(check_binding(f, derived=ds.derived) == revision and tuple(f["order"]) == ARMS
             and evidence_ref(ds.source) == f["source_manifest"] and len(dataset_assets(ds, f)) == ds.train_images,
             "training cohort binding changed")
        cohort, official = ds.verify(ds.source, f)
        need(official == f["assets"]["test"], "test assets changed")
        cases[ds.tag] = cohort
    deadline = perf_counter() + CAP
    check_headroom(min_gib=12)
    for ds in DATASETS:
        case = run / ds.tag
        case.mkdir()
        stamp(case / "train.started_at")
        result = 1
        try:
            with (case / "train.log").open("x", buffering=1) as log, redirect_stdout(log), redirect_stderr(log):
                try:
                    run_arms(case, frozen["datasets"][ds.tag], revision, derived=ds.derived, arms=ARMS,
                             train_images=ds.train_images, dataset=ds.name, min_gib=12, freeze_path=DEST / "freeze.json",
                             budget_seconds=deadline - perf_counter())
                    result = 0
                except Exception:
                    traceback.print_exc()
                    raise
        finally:
            (case / "train.exit").write_text(f"{result}\n")
            stamp(case / "train.ended_at")
    deployments = {}
    for ds in DATASETS:
        f = frozen["datasets"][ds.tag]
        for arm in ARMS:
            plan = f["plans"][arm]
            model, facts = seal_checkpoint(run / ds.tag / "training" / arm, f, arm, revision, train_images=ds.train_images)
            trained = block_hashes(model)
            need(len(set(trained)) == len(trained) and all(a != b for a, b in zip(trained, plan["block_core_sha256"], strict=True)),
                 f"{ds.tag}/{arm} trained cores did not all change")
            cfg = plan["deployment_config"]
            single = deploy(model, cfg)
            proof = parity(model, single, cfg)
            path = run / ds.tag / f"{arm}.deploy.pt"
            with path.open("xb") as stream:
                torch.save(single.state_dict(), stream)
            deployments[ds.tag, arm] = single, {"trained": facts, "trained_block_core_sha256": trained,
                "synthetic_parity": proof, "deployment_state_sha256": state_sha(single), "local_deployment": evidence_ref(path)}
    write_json(run / "sealed_deployments.json", {f"{ds}/{arm}": facts for (ds, arm), (_, facts) in deployments.items()})
    for ds in DATASETS:
        output = run / ds.tag / "official"
        output.mkdir()
        f = frozen["datasets"][ds.tag]
        for arm in ARMS:
            model, facts = deployments[ds.tag, arm]
            evaluate(ds, arm, model, facts, f, cases[ds.tag], output, deadline)
    need(perf_counter() < deadline, "combined GPU budget expired")
    write_json(run / "scope.json", {"updates": 28160, "model_images": 1992, "cap_seconds": CAP,
        "elapsed_seconds": CAP - (deadline - perf_counter()), "downloads": 0, "revision": revision})


def evaluate(ds, arm, model, facts, frozen, cohort, output, deadline):
    def check():
        need(perf_counter() < deadline, "combined GPU budget expired during evaluation")

    device = torch.device("cuda:0")
    check()
    torch.cuda.empty_cache()
    check_headroom(allow_self=True, min_gib=12)
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    cfg = frozen["plans"][arm]["deployment_config"]
    need((cfg["tile_size"], cfg["tile_overlap"], cfg["precision"]) == (512, 128, "bf16"), "unexpected official tiling")
    started = perf_counter()
    with (output / f"{arm}.jsonl").open("x", buffering=1) as log:
        for record, original in cohort:
            check()
            maps, bounds, windows = [], [], []

            def observe(tile, mass):
                check()
                maps.append(mass)
                bounds.append(tile["image_xyxy"])
                windows.append(tile["ownership_xyxy"])

            with load_rgb(record, ds.source.parent) as image:
                need(image.size == (record.image_width, record.image_height), "official native dimensions changed")
                point = predict_image(model, image, cfg, device, require_finite=True, density_observer=observe)
            check()
            need(point is None, "unexpected point output")
            group = density_bin(density(record), frozen["density_tertiles"])
            row = mass_rows(record, original, np.asarray(maps), bounds, windows, group)
            log.write(json.dumps(row, allow_nan=False) + "\n")
    write_json(output / f"{arm}_resources.json", {"images": len(cohort), "seconds": perf_counter() - started,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(), "peak_reserved_bytes": torch.cuda.max_memory_reserved()})
    model.cpu()
    need(state_sha(model) == facts["deployment_state_sha256"], "evaluation changed deployment state")


def stratum(count):
    return next(group for bound, group in zip((0, 100, 500, 5000, math.inf), GROUPS[1:], strict=True) if count <= bound)


def convert(row, arm):
    return {"arm": arm[:2], "seed": int(arm[2:]), "image_id": row["image_id"],
        "width": int(row["width"]), "height": int(row["height"]), "tiles": int(row["tiles"]),
        "original_gt": int(row["official_gt"]), "cleaned_gt": int(row["gt"]), "predicted": float(row["predicted"]),
        **{f"game{k}": float(row[f"game{k}"]) for k in range(4)}}


def summarize(per_image, ds, complete):
    cohorts = {}
    for row in per_image:
        cohorts.setdefault((row["seed"], row["arm"]), []).append(row)
    key = lambda r: (r["image_id"], r["width"], r["height"], r["tiles"], r["original_gt"], r["cleaned_gt"])
    baseline = {key(r) for r in cohorts[42, "BJ"]}
    need(len(baseline) == ds.test_images, "archived official image keys differ")
    rows = []
    for (seed, arm), images in sorted(cohorts.items()):
        if len(images) != ds.test_images:
            need(not complete, "missing image coverage")
            continue
        need({key(r) for r in images} == baseline, "paired official image IDs or GT differ")
        for group in GROUPS:
            selected = [r for r in images if group == "all" or stratum(r["original_gt"]) == group]
            values = aggregate(selected, ds.test_images)
            rows.append({"dataset": ds.tag, "seed": seed, "arm": arm, "group": group, "n": values["n"],
                "nae_n": values["nae_n"], **{k: values[k] for k in METRICS}})
    return rows


def seed_statistics(rows):
    index = {(r["dataset"], r["group"], r["seed"], r["arm"]): r for r in rows}
    deltas, summary = [], []
    for ds, group, metric in itertools.product(DATASETS, GROUPS, METRICS):
        differences = []
        for seed in (42, 43, 44):
            bj = index.get((ds.tag, group, seed, "BJ"), {}).get(metric)
            uj = index.get((ds.tag, group, seed, "UJ"), {}).get(metric)
            if bj is None or uj is None:
                continue
            delta = bj - uj
            differences.append(delta)
            deltas.append({"dataset": ds.tag, "group": group, "metric": metric, "seed": seed,
                "BJ": bj, "UJ": uj, "BJ_minus_UJ": delta, "relative_percent": 100 * delta / uj if uj else None})
        for series in ("BJ", "UJ", "BJ-UJ"):
            values = differences if series == "BJ-UJ" else [
                index.get((ds.tag, group, s, series), {}).get(metric) for s in (42, 43, 44)]
            values = [v for v in values if v is not None]
            summary.append({"dataset": ds.tag, "group": group, "metric": metric, "series": series, "seeds": len(values),
                "mean": statistics.mean(values) if values else None, "sample_sd": statistics.stdev(values) if len(values) > 1 else None,
                "negative_pairs": sum(v < 0 for v in values) if series == "BJ-UJ" else None,
                "zero_pairs": sum(v == 0 for v in values) if series == "BJ-UJ" else None,
                "positive_pairs": sum(v > 0 for v in values) if series == "BJ-UJ" else None})
    return deltas, summary


def archive(run):
    scope = run / "scope.json"
    complete = scope.is_file() and (run / "worker.exit").read_text().strip() == "0"
    status = "READY_FOR_REVIEW" if complete else "BLOCKED"
    root = DEST / "execution"
    root.mkdir(exist_ok=True)
    for name in ("scope.json", "sealed_deployments.json", "worker.exit", "worker.log", "worker.started_at", "worker.ended_at"):
        if (run / name).is_file():
            copyfile(run / name, root / name)
    rows = []
    messages = []
    for ds in DATASETS:
        case, target = run / ds.tag, DEST / ds.tag
        target.mkdir(exist_ok=True)
        if (case / "train.exit").is_file() and not (target / "training").exists():
            try:
                archive_training(case, destination=target, train_images=ds.train_images, arms=ARMS)
            except Exception as exc:
                messages.append(f"{ds.tag} training archive: {exc}")
                status = "BLOCKED"
        data = []
        archive_path = ds.destination / "results/per_image.csv"
        need(evidence_ref(archive_path) == read(DEST / "freeze.json")["datasets"][ds.tag]["archived_per_image"],
             "seed42 per-image archive mismatch")
        with archive_path.open(newline="", encoding="utf-8") as stream:
            data.extend(convert(row, row["arm"] + "42") for row in csv.DictReader(stream) if row["arm"] in ("BJ", "UJ"))
        output = case / "official"
        if output.is_dir():
            for arm in ARMS:
                path = output / f"{arm}.jsonl"
                if path.is_file():
                    data.extend(convert(json.loads(line), arm) for line in path.read_text().splitlines())
                resources = output / f"{arm}_resources.json"
                if resources.is_file():
                    copyfile(resources, target / resources.name)
        table(target / "per_image.csv", data)
        rows.extend(summarize(data, ds, complete))
    deltas, summary = seed_statistics(rows)
    metrics = run / "seed_metrics.csv"
    table(metrics, rows)
    copyfile(metrics, DEST / metrics.name)
    table(DEST / "paired_seed_deltas.csv", deltas)
    table(DEST / "seed_summary.csv", summary)
    indexed = {(r["dataset"], r["metric"], r["series"]): r for r in summary if r["group"] == "all"}
    lines = ["# LC-038A · Official test", "", f"**{status}**", "",
        "| Dataset | Metric | BJ mean ± sample SD | UJ mean ± sample SD | Paired BJ−UJ mean ± sample SD | BJ lower |",
        "|---|---|---:|---:|---:|---:|"]
    for ds, metric in itertools.product(DATASETS, METRICS):
        bj, uj, diff = (indexed[ds.tag, metric, arm] for arm in ("BJ", "UJ", "BJ-UJ"))
        fmt = lambda row: ("—" if row["mean"] is None else
            f"{row['mean']:.5f} ± {row['sample_sd']:.5f}" if row["sample_sd"] is not None else f"{row['mean']:.5f}")
        lines.append(f"| {ds.tag} | {metric.upper()} | {fmt(bj)} | {fmt(uj)} | {fmt(diff)} | {diff['negative_pairs']}/{diff['seeds']} |")
        if diff["seeds"] < 3:
            status = "BLOCKED"
    if status == "READY_FOR_REVIEW":
        lines.append("")
        for ds in DATASETS:
            findings = []
            for metric in ("mae", "rmse"):
                delta = indexed[ds.tag, metric, "BJ-UJ"]
                direction = "lower" if delta["mean"] < 0 else "higher" if delta["mean"] > 0 else "equal"
                findings.append(f"mean {metric.upper()} was {direction} for BJ, with BJ lower in "
                                f"{delta['negative_pairs']} of 3 pairs")
            lines.append(f"- **{ds.tag}**. " + " and ".join(findings) + ".")
    lines.extend(["", "NAE uses positive original counts. GAME uses cleaned labels and fractional ownership. Bias is signed.",
        "Seed 42 uses the unchanged LC-030A per-image archive. SHA and SHB were previously used in model development.",
        "The shared density deployment reduces trainable parameters by 44.86%. Three paired seeds provide descriptive evidence.",
        "The official results do not establish generalization to NWPU or statistical significance.",
        "", "[Per-seed metrics](seed_metrics.csv) · [Paired differences](paired_seed_deltas.csv) · [Seed summaries](seed_summary.csv)"])
    if messages:
        lines.extend(["", *messages])
    if status == "BLOCKED" and (root / "worker.log").is_file():
        errors = (root / "worker.log").read_text(errors="replace").splitlines()
        lines.extend(["", "Last worker output", "", "```text", *errors[-12:], "```"])
    lines[2] = f"**{status}**"
    for name in ("results.md", "paper_tables.md"):
        (DEST / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    (DEST / "training.md").write_text("# LC-038A · GPU execution\n\n"
        f"**{status}**\n\n[Worker records](execution/) · [SHA training](SHA/) · [SHB training](SHB/)\n")
    inventory(status)


def inventory(status):
    write_json(DEST / "evidence.json", {"status": status, "files": {
        path.relative_to(DEST).as_posix(): evidence_ref(path) for path in sorted(DEST.rglob("*"))
        if path.is_file() and path != DEST / "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "register", "execute", "archive"))
    parser.add_argument("path", type=Path, nargs="?")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "register":
        register()
    else:
        globals()[args.phase](args.path)
