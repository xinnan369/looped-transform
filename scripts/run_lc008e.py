"""CPU freeze and separately authorized DQS single-attempt launcher."""

import argparse
from contextlib import contextmanager
import hashlib
from pathlib import Path
import signal

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.data import training_spacings
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, state_sha, write_json
from loopcrowd.manifest import read_manifest
from loopcrowd.training import optimizer_for
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007k import crop_control
from scripts.prepare_lc007l import ARM as LN_ARM, CASE as LN_CASE, SCREEN as LN_SCREEN, controls, recipe
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES, train_metadata
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008b2 import authorize as bind_authorization, execute, require_clean_checkout, verify_source
from scripts.run_lc008c import reference_status


CONFIG = Path("configs/lc008e_dqs.json")
SCREEN = Path("configs/lc008e_launch.json")
FREEZE = Path("reports/LC-008E/freeze_manifest.json")
ARM = "S4-shift-768-LN-DQS"
CASE = f"42/{ARM}"
LEDGER = "dqs_e40_ema"
DIRECT_INSTRUCTION = "直接推进DQS单组训练"
DIRECT_TECHNICAL_HEAD = "cd4e37a1f05358f53d46ea36bb54328542784924"
DIRECT_TECHNICAL_REVIEW = "https://github.com/xinnan369/looped-transform/pull/54#pullrequestreview-6113166432"


def authorize(owner, plan, digest, revision, tree, freeze_digest):
    direct_fields = {"owner_direct_launch", "direct_launch_commit", "technical_reviewed_commit", "technical_review"}
    if "owner_review_waiver" in owner:
        raise ValueError("DQS requires its own exact-commit review and separate owner authorization")
    if direct_fields & owner.keys():
        if (owner.get("owner_direct_launch") != DIRECT_INSTRUCTION
                or owner.get("direct_launch_commit") != revision
                or owner.get("technical_reviewed_commit") != DIRECT_TECHNICAL_HEAD
                or owner.get("technical_review") != DIRECT_TECHNICAL_REVIEW
                or {"independent_review", "reviewed_commit"} & owner.keys()):
            raise ValueError("DQS direct execution requires the new owner instruction and its exact technical-review record")
    elif (owner.get("reviewed_commit") != revision or not isinstance(owner.get("independent_review"), str)
          or not owner["independent_review"].strip()):
        raise ValueError("DQS requires its own exact-commit review and separate owner authorization")
    bind_authorization(owner, plan, digest, revision, tree, freeze_digest, direct_instruction=DIRECT_INSTRUCTION)


def initialize(base, candidate, archived, expected_sha):
    seed_all(42)
    baseline = make_model(base, initialize=True).eval()
    original = initialization(baseline)
    seed_all(42)
    model = make_model(candidate, initialize=True).eval()
    actual = initialization(model)
    old, new = baseline.state_dict(), model.state_dict()
    added = sorted(new.keys() - old.keys())
    if (original | {"config_sha256": json_digest(base)} != archived
            or actual["initial_sha256"] != expected_sha or actual["parameters"] != 1599304
            or actual["rng_after_init_sha256"] != original["rng_after_init_sha256"]
            or added != ["quality_head.bias", "quality_head.weight"]
            or new["quality_head.weight"].shape != (2, 192, 1, 1)
            or any(torch.count_nonzero(new[name]) for name in added)
            or any(not torch.equal(new[name], tensor) for name, tensor in old.items())):
        raise ValueError("DQS initialization, base tensors, RNG or final decoder geometry differs")
    named = dict(model.named_parameters())
    optimizer = optimizer_for(model, candidate)
    optimized = [p for group in optimizer.param_groups for p in group["params"]]
    ema = ParameterEMA(model, candidate["ema_decay"])
    bn = {k: v for k, v in model.named_buffers() if k.endswith(("running_mean", "running_var", "num_batches_tracked"))}
    with ema.use_shadow():
        if any(dict(model.named_buffers())[key] is not value for key, value in bn.items()):
            raise ValueError("DQS EMA changed live BN buffers")
    if (len(optimized) != len(named) or {id(p) for p in optimized} != {id(p) for p in named.values()}
            or ema.shadow.keys() != named.keys() or any(p.dtype != torch.float32 for p in ema.shadow.values())
            or optimizer.state or ema.step or state_sha(model) != expected_sha):
        raise ValueError("DQS optimizer or EMA has missing/repeated parameters or changed state")
    return dict(baseline=original, candidate=actual, compared_base_tensors=len(old), added_tensors=added,
                quality_tensor_sha256=state_sha(model, prefixes="quality_head."), added_params=386,
                adamw_unique_tensors=len(optimized), ema_fp32_shadows=len(ema.shadow), live_bn_buffers=len(bn),
                initial_ema_steps=ema.step, dense_final_channels=model.quality_head.in_channels)


def preflight(manifest, plan):
    require_file(CONFIG, plan["recipe_file_sha256"])
    require_file(HISTORY / "preflight_cpu.json", plan["accepted_audit_sha256"])
    prior = read_json(LN_SCREEN)
    base, candidate = recipe(prior), read_config(CONFIG)
    if candidate != base | {"dqs": True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("DQS recipe differs from the frozen S768-LN single-mechanism plan")
    accepted = read_json(HISTORY / "preflight_cpu.json")
    (shared, _), (unshared, _) = controls(prior)
    ln, runtime = crop_control(HISTORY, LN_HASHES, LN_ARM)
    data = train_metadata(manifest, accepted["data"], candidate, (shared, unshared, ln))
    if data["manifest_sha256"] != plan["manifest_sha256"] or data["cached_resnet18_sha256"] != plan["weight_sha256"]:
        raise ValueError("manifest or cached weights differ from the DQS plan")
    stats = initialize(base, candidate, accepted["planned_starts"][LN_CASE], plan["initial_sha256"])
    records = read_manifest(manifest, splits=("train",))
    spacing = training_spacings(records)
    digest = hashlib.sha256()
    for record, values in zip(records, spacing, strict=True):
        digest.update(bytes.fromhex(json_digest([record.dataset, record.image_id, len(values)])))
        digest.update(values.astype("<f8", copy=False).tobytes())
    data = accepted["data"] | data
    return dict(status="cpu_verified", plan_sha256=file_sha(SCREEN), data=data,
                planned_starts={CASE: stats["candidate"] | {"config_sha256": plan["recipe_sha256"]}},
                exposure=data["epochs"], initialization=stats, original_training_spacing_sha256=digest.hexdigest(),
                original_training_spacing_points=sum(map(len, spacing)),
                historical_ln_charged_seconds=runtime["execution"]["charged_seconds"],
                historical_candidates=reference_status(plan, data["ordered_val_ids"]),
                frozen_decoder_reads=dict(p_only=1, midpoint_and_final=2, all_stages=4),
                quality_head_mac_per_read={str(size): (size // 4)**2 * 192 * 2 for size in (512, 768)},
                decoded_dataset_images=0, real_model_forwards=0, gpu_seconds=0, device_probes=0,
                optimizer_updates=0, external_download_bytes=0, checkpoint_replays=0, new_dependencies=0)


@contextmanager
def launch_lock(name="dqs"):
    import fcntl

    path = Path.home() / f".local/state/loopcrowd/{name}-execution.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as file:
        try:
            fcntl.flock(file.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"another guarded {name.upper()} process holds the execution lock") from error
        yield


def deadline(signum, frame):
    raise TimeoutError("LC-008E external wall-clock limit reached")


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
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        audit = preflight(args.manifest, plan)
        require_clean_checkout()
        write_json(args.output, audit)
        return
    revision, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    owner = read_json(args.authorization)
    authorize(owner, plan, file_sha(SCREEN), revision, tree, file_sha(FREEZE))
    verify_source(plan, read_json(FREEZE), revision, report_dir="reports/LC-008E/")
    signal.signal(signal.SIGTERM, deadline)
    with launch_lock():
        execute(args.manifest, args.output, plan, revision, tree, owner, screen=SCREEN, preflight_check=preflight,
                recipe_path=CONFIG, case_label=CASE, attempt_name="lc008e-seed42.attempt.json", ledger_name=LEDGER,
                capture="capture_dqs")


if __name__ == "__main__":
    main()
