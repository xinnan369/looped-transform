"""CPU preflight and separately scoped single-attempt QACS launcher."""

import argparse
import json
from pathlib import Path
from statistics import median
import signal
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, write_json
from loopcrowd.targets import point_loss
from loopcrowd.training import optimizer_for
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007k import crop_control
from scripts.prepare_lc007l import ARM as LN_ARM, CASE as LN_CASE, SCREEN as LN_SCREEN, controls, recipe
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES, train_metadata
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008b2 import authorize as bind_authorization, execute, verify_source

CONFIG = Path("configs/lc008c_qacs.json")
SCREEN = Path("configs/lc008c_launch.json")
FREEZE = Path("reports/LC-008C/freeze_manifest.json")
ARM = "S4-shift-768-LN-QACS"
CASE = f"42/{ARM}"
LEDGER = "qacs_e40_ema"
DIRECT_INSTRUCTION = "进入QACS单组GPU正式训练"


def authorize(owner, plan, digest, revision, tree, freeze_digest):
    if (owner.get("owner_review_waiver")
            or owner.get("owner_direct_launch") not in (None, DIRECT_INSTRUCTION)
            or (owner.get("direct_launch_commit") and owner.get("owner_direct_launch") != DIRECT_INSTRUCTION)):
        raise ValueError("QACS requires its own scoped review and authorization")
    bind_authorization(owner, plan, digest, revision, tree, freeze_digest, direct_instruction=DIRECT_INSTRUCTION)


def historical_candidate_files(spec, order):
    index = Path(spec["index"])
    require_file(index, spec["sha256"])
    if index.suffix == ".jsonl":
        files = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    else:
        record = read_json(index)
        if record["parity"] != "pass":
            raise ValueError("historical replay did not pass parity")
        files = record["files"]
    if [row["image_id"] for row in files] != order or len({row["path"] for row in files}) != len(order):
        raise ValueError("historical reference cohort or artifact names differ")
    directory = Path(spec["directory"])
    for row in files:
        if Path(row["path"]).name != row["path"]:
            raise ValueError("invalid historical candidate path")
        require_file(directory / row["path"], row["sha256"], row["bytes"])
    return directory, files


def reference_status(plan, order):
    statuses = {}
    for name, ref in plan["references"].items():
        require_file(Path(ref["index"]), ref["sha256"])
        try:
            _, files = historical_candidate_files(ref, order)
            statuses[name] = dict(status="verified", image_files=len(files), ledger_sha256=ref["sha256"])
        except (OSError, ValueError) as error:
            statuses[name] = dict(status="unavailable", reason=str(error), ledger_sha256=ref["sha256"])
    return statuses


def preflight(manifest, plan):
    require_file(CONFIG, plan["recipe_file_sha256"])
    prior = read_json(LN_SCREEN)
    baseline, candidate = recipe(prior), read_config(CONFIG)
    if candidate != baseline | {"qacs": True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("QACS recipe differs from the single-loss freeze")
    accepted = read_json(HISTORY / "preflight_cpu.json")
    (shared, _), (unshared, _) = controls(prior)
    ln, runtime = crop_control(HISTORY, LN_HASHES, LN_ARM)
    data = train_metadata(manifest, accepted["data"], candidate, (shared, unshared, ln))
    if data["manifest_sha256"] != plan["manifest_sha256"] or data["cached_resnet18_sha256"] != plan["weight_sha256"]:
        raise ValueError("manifest or weights differ from the QACS freeze")
    seed_all(42)
    baseline_model = make_model(baseline, initialize=True).eval()
    base_init = initialization(baseline_model)
    seed_all(42)
    model = make_model(candidate, initialize=True).eval()
    actual = initialization(model)
    if (base_init != actual or actual | {"config_sha256": json_digest(baseline)} != accepted["planned_starts"][LN_CASE]
            or actual["initial_sha256"] != plan["initial_sha256"] or actual["parameters"] != 1598918
            or model.score_refiner is not None):
        raise ValueError("QACS altered initialization, RNG or parameter topology")
    named = dict(model.named_parameters())
    optimizer = optimizer_for(model, candidate)
    optimized = [p for group in optimizer.param_groups for p in group["params"]]
    ema = ParameterEMA(model, candidate["ema_decay"])
    if (len(optimized) != len(named) or {id(p) for p in optimized} != {id(p) for p in named.values()}
            or ema.shadow.keys() != named.keys() or any(p.dtype != torch.float32 for p in ema.shadow.values())
            or optimizer.state or ema.step):
        raise ValueError("optimizer or EMA coverage changed")
    frozen_data = accepted["data"] | data
    return dict(status="cpu_verified", plan_sha256=file_sha(SCREEN), data=frozen_data,
                planned_starts={CASE: actual | {"config_sha256": plan["recipe_sha256"]}},
                exposure=data["epochs"], baseline_initialization=base_init, adamw_tensors=len(optimized),
                ema_fp32_shadows=len(ema.shadow), same_inference_dense_flops=accepted["dense_paths"],
                historical_ln_charged_seconds=runtime["execution"]["charged_seconds"],
                historical_candidates=reference_status(plan, frozen_data["ordered_val_ids"]),
                decoded_dataset_images=0, gpu_seconds=0, optimizer_updates=0, external_download_bytes=0)


def synthetic_loss_timing():
    """Generate paired CPU loss-only forward/backward samples with no step."""
    generator = torch.Generator().manual_seed(42)
    shape = (2, 2, 192, 192)
    labels = (torch.rand(shape, generator=generator) < .1).float()
    offsets = torch.rand(2, 2, 2, 192, 192, generator=generator)
    logits = torch.randn(shape, generator=generator)
    target = dict(labels=labels, offsets=torch.rand(offsets.shape, generator=generator),
                  valid=torch.ones(2, 1, 192, 192, dtype=torch.bool))
    times = {"binary": [], "qacs": []}
    for rep in range(7):
        for enabled in ((False, True) if rep % 2 == 0 else (True, False)):
            prediction = dict(logits=logits.clone().requires_grad_(), offsets=offsets.clone().requires_grad_())
            start = perf_counter()
            loss = point_loss(prediction, target, quality_aware=enabled)
            loss.backward()
            elapsed = perf_counter() - start
            if rep:
                times["qacs" if enabled else "binary"].append(elapsed * 1000)
    return dict(method="synthetic FP32 CPU loss forward/backward only", dense_slots=labels.numel(),
                samples_ms=times, median_ms={key: median(vals) for key, vals in times.items()},
                extra_named_fp32_tensor_estimate_bytes=labels.numel() * 32)


def deadline(signum, frame):
    raise TimeoutError("LC-008C external wall-clock limit reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-verify-only", action="store_true")
    mode.add_argument("--authorization", type=Path)
    parser.add_argument("--benchmark-loss", action="store_true")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or (args.benchmark_loss and not args.cpu_verify_only):
        parser.error("use a fresh output path; benchmark is CPU-preflight only")
    plan = read_json(SCREEN)
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        audit = preflight(args.manifest, plan)
        if args.benchmark_loss:
            audit["synthetic_loss_overhead"] = synthetic_loss_timing()
        write_json(args.output, audit)
        return
    revision, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    owner = read_json(args.authorization)
    authorize(owner, plan, file_sha(SCREEN), revision, tree, file_sha(FREEZE))
    verify_source(plan, read_json(FREEZE), revision, report_dir="reports/LC-008C/")
    signal.signal(signal.SIGTERM, deadline)
    execute(args.manifest, args.output, plan, revision, tree, owner, screen=SCREEN, preflight_check=preflight,
            recipe_path=CONFIG, case_label=CASE, attempt_name="lc008c-seed42.attempt.json",
            ledger_name=LEDGER, capture="capture_qacs")


if __name__ == "__main__":
    main()
