"""CPU freeze and separately authorized single-attempt HQR screen."""

import argparse
import hashlib
import math
from pathlib import Path
import signal
from statistics import median
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.data import training_spacings
from loopcrowd.experiment import file_sha, make_model, read_config, write_json
from loopcrowd.hqr import rank_loss
from loopcrowd.manifest import read_manifest
from loopcrowd.targets import point_targets
from scripts.archive_lc008f import historical_tables
from scripts.prepare_lc007l import ARM as LN_ARM, CASE as LN_CASE, SCREEN as LN_SCREEN, recipe
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES, train_metadata
from scripts.prepare_lc007k import crop_control
from scripts.profile import forward_costs
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008b2 import execute, require_clean_checkout, verify_source
from scripts.run_lc008c import reference_status
from scripts.run_lc008e import launch_lock
from scripts.run_lc008f import authorize as bind_authorization, initial_models
from scripts.run_lc008a import read_csv


CONFIG = Path("configs/lc009a_hqr.json")
SCREEN = Path("configs/lc009a_launch.json")
FREEZE = Path("reports/LC-009A/freeze_manifest.json")
ARM = "S4-shift-768-LN-HQR"
CASE = f"42/{ARM}"
LEDGER = "hqr_e40_ema"
LCPR = Path("reports/LC-008F/training_results")


def authorize(owner, plan, digest, revision, tree, freeze_digest):
    bind_authorization(owner, plan, digest, revision, tree, freeze_digest, label="HQR")


def lcpr_records(name):
    path = LCPR / name
    ref = read_json(LCPR / "index.json")["files"][name]
    require_file(path, ref["sha256"], ref["bytes"])
    return path


def resource_plan(accepted, prior_seconds):
    entries = (("final_only", 512, 1, 2, "deploy512_final"), ("midpoint_final", 768, 2, 2, "train768_two_reads"),
               ("four_stage", 512, 4, 4, "val512_four_reads"))
    paths = {}
    for name, size, old, new, key in entries:
        grid = (size // 4)**2
        extra_fusion = (new-old) * grid * 256 * 192 * 9
        extra_offsets = (new-old) * grid * 192 * 4
        updater = grid * 196 * 4
        core = accepted["dense_paths"][key]["dense_flops"]
        paths[name] = dict(size=size, historical_reads=old, hqr_reads=new, added_fusion_mac=extra_fusion,
                           added_native_offset_mac=extra_offsets, updater_mac=updater, ln_dense_flops=core,
                           u_dense_flops=core, hqr_dense_flops=core + 2*(extra_fusion+extra_offsets+updater))
    return dict(paths=paths, archived_charged_seconds=prior_seconds,
                projected_seconds=math.ceil(max(prior_seconds.values()) * 1.25),
                forecast="max LN/U768/LCPR GPU time ×1.25; historical reserve, not measured HQR throughput",
                full_training_rank_slots_per_batch=2*2*192**2,
                dense_fp64_target_bytes_per_batch=2*2*192**2*3*8)


def synthetic_profile(ln, hqr, base, resources):
    unshared = make_model(base | {"variant": "shifted_unshared_4", "loop_norm": False}, False).eval()
    if sum(p.numel() for p in unshared.parameters()) != 2931206:
        raise ValueError("U768 parameter count differs")
    size = 64
    image = torch.zeros(1,3,size,size)
    result = {}
    for name, flags in (("final_only", {}), ("midpoint_final", {"depth_midpoint":True}),
                        ("four_stage", {"depth_staged":True})):
        timings, counts = {}, {}
        for model, arm in (("ln", ln),("u", unshared),("hqr", hqr)):
            counts[model] = forward_costs(arm, image, **flags)["dense_flops"]
            samples = []
            for i in range(4):
                start = perf_counter()
                with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                    if flags:
                        arm.forward_depth_stages(image, diagnostic=bool(flags.get("depth_staged")))
                    else:
                        arm(image)
                if i:
                    samples.append((perf_counter()-start)*1000)
            timings[model] = median(samples)
        path = resources["paths"][name]
        # At small grids the shifted-window padding fraction differs. Only the extra
        # pointwise/fusion work scales exactly with stride-4 area.
        if (counts["u"] != counts["ln"] or (counts["hqr"]-counts["ln"]) * (path["size"] // size)**2
                != path["hqr_dense_flops"]-path["ln_dense_flops"]):
            raise ValueError(f"HQR native shape operation estimate differs for {name}")
        result[name] = dict(dense_flops=counts, median_ms=timings)
    target = {k: v.unsqueeze(0).repeat(2, *([1]*v.ndim)) for k,v in point_targets(
        [[i+.5, 4*j+.5] for i in range(16) for j in range(12)], 768,768, spacings=[8.] * 192).items()}
    early = dict(logits=torch.zeros_like(target["labels"]))
    final = dict(logits=torch.randn_like(target["labels"], requires_grad=True), offsets=target["offsets"])
    rank_times = []
    for _ in range(5):
        start = perf_counter()
        torch.autograd.grad(rank_loss(early,final,target), final["logits"])
        rank_times.append((perf_counter()-start)*1000)
    return dict(size=size, dtype="CPU BF16 autocast", forwards=result, batch2_768_rank_forward_backward_ms=median(rank_times))


def preflight(manifest, plan, *, benchmark=False):
    require_file(CONFIG, plan["recipe_file_sha256"])
    require_file(HISTORY/"preflight_cpu.json", plan["accepted_audit_sha256"])
    prior = read_json(LN_SCREEN)
    base, candidate = recipe(prior), read_config(CONFIG)
    if candidate != base | {"hqr":True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("HQR recipe differs from the frozen S768-LN recipe")
    original = read_json(HISTORY/"preflight_cpu.json")
    historical = historical_tables()
    historical["LCPR"] = {name: read_csv(lcpr_records(f"{name}.csv")) for name in ("training","metrics")}
    data = train_metadata(manifest, original["data"], candidate, tuple(historical.values()))
    if data["manifest_sha256"] != plan["manifest_sha256"] or data["cached_resnet18_sha256"] != plan["weight_sha256"]:
        raise ValueError("HQR manifest or weight cache differs")
    ln, hqr, state = initial_models(base, candidate, original["planned_starts"][LN_CASE], plan["initial_sha256"])
    train = read_manifest(manifest, splits=("train",))
    spacings = training_spacings(train)
    spacing_digest = hashlib.sha256()
    for row, values in zip(train, spacings, strict=True):
        spacing_digest.update(bytes.fromhex(json_digest([row.dataset,row.image_id,len(values)])))
        spacing_digest.update(values.astype("<f8",copy=False).tobytes())
    dqs = read_json(Path("reports/LC-008E/initialization_audit.json"))
    if spacing_digest.hexdigest() != dqs["original_training_spacing_sha256"]:
        raise ValueError("HQR full-image training spacing differs from the audited DQS path")
    _, runtime = crop_control(HISTORY,LN_HASHES,LN_ARM)
    u = read_json(Path("reports/LC-007K/training_results/run_evidence.json"))
    times = dict(ln=runtime["execution"]["charged_seconds"], u=u["execution"]["charged_seconds"],
                 lcpr=read_json(lcpr_records("evidence.json"))["execution"]["charged_seconds"])
    resources = resource_plan(original, times)
    if resources["projected_seconds"] >= plan["limits_if_approved"]["gpu_seconds"]:
        raise ValueError("HQR projected run exceeds the proposed execution envelope")
    if benchmark:
        resources["synthetic_cpu"] = synthetic_profile(ln,hqr,base,resources)
    return dict(status="cpu_verified", plan_sha256=file_sha(SCREEN), data=original["data"]|data, exposure=data["epochs"],
                planned_starts={CASE:state["candidate"]|{"config_sha256":plan["recipe_sha256"]}}, initialization=state,
                original_training_spacing_sha256=spacing_digest.hexdigest(), original_training_spacing_points=sum(map(len,spacings)),
                resources=resources, historical_candidates=reference_status(plan,original["data"]["ordered_val_ids"]),
                gpu_seconds=0, device_probes=0, real_model_forwards=0, optimizer_updates=0, checkpoint_replays=0,
                external_download_bytes=0, new_dependencies=0)


def deadline(signum, frame):
    raise TimeoutError("LC-009A external wall-clock limit reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-verify-only",action="store_true")
    mode.add_argument("--authorization",type=Path)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use a fresh output path")
    plan = read_json(SCREEN)
    require_clean_checkout()
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        result = preflight(args.manifest,plan,benchmark=True)
        require_clean_checkout()
        write_json(args.output,result)
        return
    revision, tree = git("rev-parse","HEAD"), git("rev-parse","HEAD^{tree}")
    owner = read_json(args.authorization)
    authorize(owner,plan,file_sha(SCREEN),revision,tree,file_sha(FREEZE))
    verify_source(plan,read_json(FREEZE),revision,report_dir="reports/LC-009A/")
    signal.signal(signal.SIGTERM,deadline)
    with launch_lock("hqr"):
        execute(args.manifest,args.output,plan,revision,tree,owner,screen=SCREEN,preflight_check=preflight,
                recipe_path=CONFIG,case_label=CASE,attempt_name="lc009a-seed42.attempt.json",ledger_name=LEDGER,capture="capture_hqr")


if __name__ == "__main__":
    main()
