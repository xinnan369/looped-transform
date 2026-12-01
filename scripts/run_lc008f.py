"""CPU-only freeze and a separately authorized final LCPR attempt."""

import argparse
import math
from pathlib import Path
import signal
from statistics import median
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, state_sha, write_json
from loopcrowd.targets import point_targets
from loopcrowd.training import optimizer_for, supervised_point_loss
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007k import crop_control
from scripts.prepare_lc007l import ARM as LN_ARM, CASE as LN_CASE, SCREEN as LN_SCREEN, controls, recipe
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES, train_metadata
from scripts.profile import forward_costs
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc007h_training import require_training_authorization
from scripts.run_lc008b2 import execute, require_clean_checkout, verify_source
from scripts.run_lc008c import reference_status
from scripts.run_lc008e import launch_lock


CONFIG = Path("configs/lc008f_lcpr.json")
SCREEN = Path("configs/lc008f_launch.json")
FREEZE = Path("reports/LC-008F/freeze_manifest.json")
ARM = "S4-shift-768-LN-LCPR"
CASE = f"42/{ARM}"
LEDGER = "lcpr_e40_ema"
DIRECT_FIELDS = {"owner_direct_launch", "owner_review_waiver", "direct_launch_commit"}


def authorize(owner, plan, digest, revision, tree, freeze_digest, *, label="LCPR"):
    review = owner.get("technical_review")
    if (DIRECT_FIELDS & owner.keys() or owner.get("reviewed_commit") != revision
            or not isinstance(review, str)
            or not review.startswith("https://github.com/xinnan369/looped-transform/pull/")
            or not review.partition("#pullrequestreview-")[2].isdigit()
            or owner.get("freeze_manifest_sha256") != freeze_digest
            or any(owner.get(key) != plan[key] for key in ("recipe_file_sha256", "recipe_sha256", "manifest_sha256",
                                                          "weight_sha256", "initial_sha256"))):
        raise ValueError(f"{label} requires a separate owner record and exact-head technical acceptance")
    require_training_authorization(owner, plan, digest, revision, tree)


def initial_models(base, candidate, accepted, expected):
    seed_all(42)
    baseline = make_model(base, initialize=True).eval()
    original = initialization(baseline)
    seed_all(42)
    model = make_model(candidate, initialize=True).eval()
    actual = initialization(model)
    before, after = baseline.state_dict(), model.state_dict()
    added = sorted(after.keys() - before.keys())
    if (original | {"config_sha256": json_digest(base)} != accepted or len(before) != 93
            or actual["initial_sha256"] != expected or actual["parameters"] != 1599706
            or actual["rng_after_init_sha256"] != original["rng_after_init_sha256"]
            or added != ["coordinate_update.bias", "coordinate_update.weight"]
            or after["coordinate_update.weight"].shape != (4, 196, 1, 1)
            or any(torch.count_nonzero(after[key]) for key in added)
            or any(not torch.equal(tensor, after[key]) for key, tensor in before.items())):
        raise ValueError("LCPR initial tensor, parameter, feature or RNG parity differs")
    optimizer, ema = optimizer_for(model, candidate), ParameterEMA(model, candidate["ema_decay"])
    params = dict(model.named_parameters())
    ids = [id(p) for entry in optimizer.param_groups for p in entry["params"]]
    bn = dict(model.named_buffers())
    with ema.use_shadow():
        if any(dict(model.named_buffers())[key] is not value for key, value in bn.items()):
            raise ValueError("expected live original BN buffers in EMA context")
    if (len(ids) != len(params) or set(ids) != {id(p) for p in params.values()}
            or ema.shadow.keys() != params.keys() or any(p.dtype != torch.float32 for p in ema.shadow.values())
            or optimizer.state or ema.step or state_sha(model) != expected):
        raise ValueError("LCPR AdamW/EMA coverage or state differs")
    return baseline, model, dict(baseline=original, candidate=actual, identical_base_tensors=len(before),
                                 added_tensors=added, added_parameters=788, adamw_tensors=len(ids),
                                 fp32_ema_tensors=len(ema.shadow), live_bn_buffers=len(bn))


def resource_plan(historical, ln_seconds, dqs_seconds):
    # Delta includes changed fusion and point-offset read counts and both shared residual calls.
    paths = {}
    for name, size, base_reads, reads, offset_read_delta, old_key in (
        ("final_only", 512, 1, 3, 0, "deploy512_final"),
        ("midpoint_final", 768, 2, 3, -1, "train768_two_reads"),
        ("four_stage", 512, 4, 4, -2, "val512_four_reads"),
        ("e40_native_diagnostic", 512, 4, 4, 0, "val512_four_reads"),
    ):
        grid = (size // 4)**2
        fusion = (reads - base_reads) * grid * 256 * 192 * 9
        offsets = offset_read_delta * grid * 192 * 4
        updater = 2 * grid * 196 * 4
        original = historical[old_key]["dense_flops"]
        paths[name] = dict(size=size, base_fusion_reads=base_reads, lcpr_fusion_reads=reads, extra_fusion_mac=fusion,
                           native_offset_mac_delta=offsets, two_updater_mac=updater, base_dense_flops=original,
                           lcpr_dense_flops=original + 2 * (fusion + offsets + updater))
    train = paths["midpoint_final"]
    ratio = train["lcpr_dense_flops"] / train["base_dense_flops"]
    upper = math.ceil(max(ln_seconds, dqs_seconds) * ratio * 1.25)
    return dict(paths=paths, latest_dqs_charged_seconds=dqs_seconds, ln_charged_seconds=ln_seconds,
                projected_seconds_with_25pct_reserve=upper,
                projection="max archived LN/DQS elapsed × training dense FLOP ratio × 1.25; planning estimate")


def synthetic_timing(baseline, model, config, resources):
    size = 128
    generator = torch.Generator().manual_seed(42)
    images = torch.randn(1, 3, size, size, generator=generator)
    target = {k: v.unsqueeze(0) for k, v in point_targets([[5., 5.], [21., 14.]], size, size).items()}
    modes = {"final_only": {}, "midpoint_final": {"depth_midpoint": True}, "four_stage": {"depth_staged": True},
             "e40_native_diagnostic": {"depth_staged": True, "native_geometry": True}}
    report = {}
    for mode, flags in modes.items():
        sizes = resources["paths"][mode]
        counts = [forward_costs(arm, images, **(flags if i else {k: v for k, v in flags.items() if k != "native_geometry"}))["dense_flops"]
                  for i, arm in enumerate((baseline, model))]
        if (counts[1] - counts[0]) * (sizes["size"] // size)**2 != sizes["lcpr_dense_flops"] - sizes["base_dense_flops"]:
            raise ValueError(f"LCPR synthetic hook counts differ for {mode}")
        report[mode] = {"dense_flops_at_128": dict(zip(("ln", "lcpr"), counts, strict=True))}
        timings = {"ln": [], "lcpr": []}
        for iteration in range(7):
            order = (("ln", baseline), ("lcpr", model))
            for key, arm in order if iteration % 2 == 0 else order[::-1]:
                start = perf_counter()
                with torch.autocast("cpu", dtype=torch.bfloat16):
                    if mode == "midpoint_final":
                        arm.zero_grad(set_to_none=True)
                        loss = supervised_point_loss(arm, images, target, config)
                    else:
                        with torch.inference_mode():
                            if flags.get("depth_staged"):
                                arm.forward_depth_stages(images, diagnostic=True,
                                                         native_geometry=flags.get("native_geometry", False) and key == "lcpr")
                            else:
                                arm(images)
                if mode == "midpoint_final":
                    loss.backward()
                if iteration:
                    timings[key].append((perf_counter()-start) * 1000)
        report[mode].update(ms=timings, median_ms={k: median(v) for k, v in timings.items()})
    return dict(generated_size=size, batch_size=1, dtype="cpu_bf16_autocast", timings=report)


def preflight(manifest, plan, *, benchmark=False):
    require_file(CONFIG, plan["recipe_file_sha256"])
    require_file(HISTORY / "preflight_cpu.json", plan["accepted_audit_sha256"])
    prior = read_json(LN_SCREEN)
    base, candidate = recipe(prior), read_config(CONFIG)
    if candidate != base | {"lcpr": True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("LCPR recipe differs from the frozen S768-LN recipe")
    accepted = read_json(HISTORY / "preflight_cpu.json")
    (shared, _), (unshared, _) = controls(prior)
    ln, runtime = crop_control(HISTORY, LN_HASHES, LN_ARM)
    data = train_metadata(manifest, accepted["data"], candidate, (shared, unshared, ln))
    if data["manifest_sha256"] != plan["manifest_sha256"] or data["cached_resnet18_sha256"] != plan["weight_sha256"]:
        raise ValueError("LCPR manifest or cached weights differ")
    baseline, model, stats = initial_models(base, candidate, accepted["planned_starts"][LN_CASE], plan["initial_sha256"])
    dqs_root = Path("reports/LC-008E/training_results")
    dqs_sha = read_json(dqs_root / "index.json")["files"]["evidence.json"]["sha256"]
    require_file(dqs_root / "evidence.json", dqs_sha)
    dqs_seconds = read_json(dqs_root / "evidence.json")["execution"]["charged_seconds"]
    resources = resource_plan(accepted["dense_paths"], runtime["execution"]["charged_seconds"], dqs_seconds)
    if resources["projected_seconds_with_25pct_reserve"] >= plan["limits_if_approved"]["gpu_seconds"]:
        raise ValueError("LCPR projected execution exceeds the frozen 1800-second envelope")
    if benchmark:
        resources["synthetic_cpu"] = synthetic_timing(baseline, model, candidate, resources)
    return dict(status="cpu_verified", plan_sha256=file_sha(SCREEN), data=accepted["data"] | data,
                planned_starts={CASE: stats["candidate"] | {"config_sha256": plan["recipe_sha256"]}},
                exposure=data["epochs"], initialization=stats, resources=resources,
                historical_candidates=reference_status(plan, accepted["data"]["ordered_val_ids"]),
                real_model_forwards=0, gpu_seconds=0, device_probes=0, optimizer_updates=0,
                checkpoint_replays=0, external_download_bytes=0, new_dependencies=0)


def deadline(signum, frame):
    raise TimeoutError("LC-008F external wall-clock limit reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--cpu-verify-only", action="store_true")
    modes.add_argument("--authorization", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    plan = read_json(SCREEN)
    require_clean_checkout()
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        evidence = preflight(args.manifest, plan, benchmark=True)
        require_clean_checkout()
        write_json(args.output, evidence)
        return
    revision, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    owner = read_json(args.authorization)
    authorize(owner, plan, file_sha(SCREEN), revision, tree, file_sha(FREEZE))
    verify_source(plan, read_json(FREEZE), revision, report_dir="reports/LC-008F/")
    signal.signal(signal.SIGTERM, deadline)
    with launch_lock("lcpr"):
        execute(args.manifest, args.output, plan, revision, tree, owner, screen=SCREEN, preflight_check=preflight,
                recipe_path=CONFIG, case_label=CASE, attempt_name="lc008f-seed42.attempt.json", ledger_name=LEDGER,
                capture="capture_lcpr")


if __name__ == "__main__":
    main()
