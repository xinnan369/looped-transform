"""Freeze the HQR-PRS CPU evidence or run the separately authorized single attempt."""

import argparse
import math
from pathlib import Path
import signal
from statistics import median
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, write_json
from loopcrowd.manifest import read_manifest
from loopcrowd.prs import PAIR_ROWS, sort_loss
from loopcrowd.training import optimizer_for
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007k import assert_paired_exposure
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import read_csv
from scripts.run_lc008b2 import execute, require_clean_checkout, verify_source
from scripts.run_lc008c import reference_status
from scripts.run_lc008e import launch_lock
from scripts.run_lc008f import authorize as bind_authorization
from scripts.run_lc009a import CONFIG as HQR_CONFIG, LEDGER, SCREEN as HQR_SCREEN, preflight as hqr_preflight


CONFIG = Path("configs/lc009b_prs.json")
SCREEN = Path("configs/lc009b_launch.json")
REPORT = Path("reports/LC-009B")
FREEZE = REPORT / "freeze_manifest.json"
ARM = "S4-shift-768-LN-HQR-PRS"
CASE = f"42/{ARM}"
HQR = Path("reports/LC-009A/training_results")


def hqr_record(name):
    path = HQR / name
    record = read_json(HQR / "index.json")["files"][name]
    require_file(path, record["sha256"], record["bytes"])
    return path


def authorize(owner, plan, digest, revision, tree, freeze_digest):
    bind_authorization(owner, plan, digest, revision, tree, freeze_digest, label="HQR-PRS")
    if owner["technical_review"].split("#", 1)[0] == "https://github.com/xinnan369/looped-transform/pull/58":
        raise ValueError("the parent HQR review cannot authorize PRS")


def cpu_pair_profile(positives):
    # Exercise all tiers and both forward telemetry and training backward.
    scores = torch.linspace(-8., 8., positives).requires_grad_()
    quality = (torch.arange(positives) % 11).float() / 10
    samples = []
    for _ in range(9):
        start = perf_counter()
        loss = sort_loss(scores, quality, {})
        torch.autograd.grad(loss, scores)
        samples.append(perf_counter() - start)
    return dict(median_seconds=median(samples[1:]), max_seconds=max(samples[1:]))


def pair_resources(train, training, previous, plan, benchmark):
    largest = sorted((len(row.points) for row in train), reverse=True)[:2]
    max_positives = sum(largest)
    typical = round(sum(int(row["positive_slots"]) for row in training) / 7200)
    resources = dict(
        typical_positives=typical, maximum_positives=max_positives, largest_cleaned_images=largest,
        unordered_pairs_upper_bound=max_positives * (max_positives-1) // 2,
        max_block_rows=PAIR_ROWS, maximum_block_cells=PAIR_ROWS * max_positives,
        pair_tensor_payload_bound_bytes=16 * PAIR_ROWS * max_positives + 160 * max_positives,
        hqr_reference_charged_seconds=read_json(hqr_record("evidence.json"))["execution"]["charged_seconds"],
        hqr_paths=previous["paths"], physical_headroom_bytes=plan["headroom_bytes"],
    )
    if benchmark:
        timing = {name: cpu_pair_profile(count) for name, count in
                  (("typical", typical), ("maximum", max_positives))}
    else:
        timing = read_json(REPORT / "initialization_audit.json")["resources"]["synthetic_cpu"]
    reserved = max(previous["projected_seconds"], math.ceil(resources["hqr_reference_charged_seconds"] * 1.25))
    projection = math.ceil(reserved + 7200 * timing["maximum"]["median_seconds"])
    if projection >= plan["limits_if_approved"]["gpu_seconds"]:
        raise ValueError(f"PRS resource forecast {projection}s exceeds the proposed envelope")
    return resources | dict(synthetic_cpu=timing, reserved_historical_seconds=reserved, projected_seconds=projection)


def preflight(manifest, plan, *, benchmark=False):
    require_file(CONFIG, plan["recipe_file_sha256"])
    base, candidate = read_config(HQR_CONFIG), read_config(CONFIG)
    if candidate != base | {"prs": True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("PRS differs from the exact HQR recipe plus one training flag")
    parent_plan = read_json(HQR_SCREEN)
    if any(plan["references"].get(name) != ref for name, ref in parent_plan["references"].items()):
        raise ValueError("PRS changed a retained HQR comparator")
    parent = hqr_preflight(manifest, parent_plan)
    training = read_csv(hqr_record("training.csv"))
    assert_paired_exposure(parent["exposure"], training)
    if (parent["data"]["manifest_sha256"] != plan["manifest_sha256"]
            or parent["data"]["cached_resnet18_sha256"] != plan["weight_sha256"]
            or parent["original_training_spacing_sha256"] != plan["spacing_sha256"]):
        raise ValueError("PRS manifest, weight or spacing differs from the frozen input")
    seed_all(42)
    model = make_model(candidate, initialize=True)
    actual = initialization(model)
    optimizer, ema = optimizer_for(model, candidate), ParameterEMA(model, candidate["ema_decay"])
    parameters = dict(model.named_parameters())
    buffers = dict(model.named_buffers())
    optimizer_ids = [id(p) for group in optimizer.param_groups for p in group["params"]]
    with ema.use_shadow():
        live_bn = sum(dict(model.named_buffers())[key] is value for key, value in buffers.items())
    if (actual != parent["initialization"]["candidate"] or actual["initial_sha256"] != plan["initial_sha256"]
            or len(model.state_dict()) != 95 or actual["parameters"] != 1599706
            or len(optimizer_ids) != 65 or set(optimizer_ids) != {id(p) for p in parameters.values()}
            or ema.shadow.keys() != parameters.keys() or any(p.dtype != torch.float32 for p in ema.shadow.values())
            or optimizer.state or ema.step or len(buffers) != 30 or live_bn != 30):
        raise ValueError("PRS changes HQR initialization, RNG, model state, AdamW, EMA or BN coverage")
    train = read_manifest(manifest, splits=("train",))
    resources = pair_resources(train, training, parent["resources"], plan, benchmark)
    refs = {"HQR": plan["references"]["HQR"]}
    return parent | dict(
        plan_sha256=file_sha(SCREEN), planned_starts={CASE: actual | {"config_sha256": plan["recipe_sha256"]}},
        data=parent["data"] | {"matched_historical_arms": 8, "matched_epochs_per_historical_arm": len(parent["exposure"])},
        initialization=dict(hqr_initialization=actual, prs_initialization=actual, state_tensors=95, unchanged_tensors=95,
                            adamw_tensors=65, fp32_ema_tensors=65, live_bn_buffers=30, added_parameters=0),
        resources=resources, historical_candidates=parent["historical_candidates"] | reference_status(
            {"references": refs}, parent["data"]["ordered_val_ids"]),
    )


def deadline(signum, frame):
    raise TimeoutError("LC-009B external wall-clock limit reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-verify-only", action="store_true")
    mode.add_argument("--authorization", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    plan = read_json(SCREEN)
    require_clean_checkout()
    git("merge-base", "--is-ancestor", plan["parent"], "HEAD")
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        result = preflight(args.manifest, plan, benchmark=True)
        require_clean_checkout()
        write_json(args.output, result)
        return
    revision, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    owner = read_json(args.authorization)
    authorize(owner, plan, file_sha(SCREEN), revision, tree, file_sha(FREEZE))
    verify_source(plan, read_json(FREEZE), revision, report_dir=f"{REPORT.as_posix()}/")
    signal.signal(signal.SIGTERM, deadline)
    with launch_lock("hqr-prs"):
        execute(args.manifest, args.output, plan, revision, tree, owner, screen=SCREEN, preflight_check=preflight,
                recipe_path=CONFIG, case_label=CASE, attempt_name="lc009b-seed42.attempt.json",
                ledger_name=LEDGER, capture="capture_hqr")


if __name__ == "__main__":
    main()
