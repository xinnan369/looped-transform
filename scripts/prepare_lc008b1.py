"""Produce the LC-008B1 freeze from train metadata and synthetic CPU fixtures."""

import argparse
from pathlib import Path
import statistics
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.ema import ParameterEMA
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, state_sha, write_json
from loopcrowd.inference import autocast
from loopcrowd.manifest import read_manifest
from loopcrowd.model import pretrained_path
from loopcrowd.training import optimizer_for
from scripts.prepare_lc007d import initialization
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc007k import assert_paired_exposure, crop_control
from scripts.prepare_lc007l import ARM, CASE, SCREEN, controls, recipe
from scripts.profile import forward_costs
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file

CONFIG = Path("configs/lc008b1_lcsr.json")
PARENT = "1dbfd191dc0791c7f3b75bfeb4414f5926e56c44"
HISTORY = Path("reports/LC-007L/training_results")
LN_HASHES = {
    "epoch_index.csv": "8d917e9c005554addf6356c0de4c8debf8a498087c259d1edc5848b35216991b",
    "run_evidence.json": "eab8f7e444d89b25eca87384ed3f848fc27805cdf654aa397591c20c9ebbd6c4",
    "research_decision.json": "6254fa4f52f9d70e51b52297394877e5ea9be18f0caa4f7258e7304d66a12b3a",
    "preflight_cpu.json": "d97d6b2f91cee932235b1ca17da9cb4586c90ae942dee45d67aec72f7937259d",
}
CPU = torch.device("cpu")


def train_metadata(manifest, data, config, tables):
    require_file(manifest, data["manifest_sha256"])
    weights = pretrained_path()
    require_file(weights, data["pretrained_weight_sha256"])
    records = read_manifest(manifest, splits=("train",))
    if len(records) != 360 or sum(len(r.points) for r in records) != data["images_and_cleaned_heads"]["train"][1]:
        raise ValueError("frozen training split coverage differs")
    if any(not (manifest.parent / r.image_path).is_file() for r in records):
        raise FileNotFoundError("a referenced local training image is absent")
    planned = list(exposure(records, manifest.parent, config))
    for table in tables:
        assert_paired_exposure(planned, table["training"])
    return dict(train_images=len(records), train_heads=sum(len(r.points) for r in records),
                archived_internal_val_images=data["images_and_cleaned_heads"]["val"][0],
                manifest_sha256=file_sha(manifest), cached_resnet18_sha256=file_sha(weights),
                recipe_trajectory_sha256=json_digest(planned), matched_epochs_per_historical_arm=len(planned),
                epochs=planned, decoded_dataset_images=0)


def initialize(base_config, config, accepted):
    seed_all(42)
    base = make_model(base_config, initialize=True).eval()
    original = initialization(base)
    if original | {"config_sha256": json_digest(base_config)} != accepted:
        raise ValueError("same-seed legacy initialization differs from LC-007L")
    seed_all(42)
    candidate = make_model(config, initialize=True).eval()
    candidate_init = initialization(candidate)
    old, new = base.state_dict(), candidate.state_dict()
    added = sorted(new.keys() - old.keys())
    if (not all(torch.equal(new[key], value) for key, value in old.items())
            or candidate_init["rng_after_init_sha256"] != original["rng_after_init_sha256"]
            or len(added) != 4 or any(not name.startswith("score_refiner.") for name in added)
            or candidate_init["parameters"] - original["parameters"] != 65
            or candidate_init["parameters"] > 1650000
            or torch.count_nonzero(candidate.score_refiner.output.weight)
            or torch.count_nonzero(candidate.score_refiner.output.bias)):
        raise ValueError("adapter changed base initialization, RNG or budget")
    named = dict(candidate.named_parameters())
    optimizer = optimizer_for(candidate, config)
    params = [p for group in optimizer.param_groups for p in group["params"]]
    ema = ParameterEMA(candidate, config["ema_decay"])
    bn = {name: value for name, value in candidate.named_buffers() if name.endswith(("running_mean", "running_var",
                                                                                      "num_batches_tracked"))}
    if (len(params) != len(named) or {id(p) for p in params} != {id(p) for p in named.values()}
            or ema.shadow.keys() != named.keys() or any(p.dtype != torch.float32 for p in ema.shadow.values())
            or optimizer.state or ema.step):
        raise ValueError("new parameters are missing or repeated in optimizer or EMA")
    buffer_hash = state_sha(candidate)
    with ema.use_shadow():
        if any(dict(candidate.named_buffers())[name] is not tensor for name, tensor in bn.items()):
            raise ValueError("EMA unexpectedly replaced live BN buffers")
    if state_sha(candidate) != buffer_hash:
        raise ValueError("EMA context changed initialization")
    return base, candidate, dict(base=original, candidate=candidate_init, added_tensors=added, added_params=65,
                                 adapter_tensor_sha256=state_sha(candidate, prefixes="score_refiner."),
                                 compared_baseline_tensors=len(old), adamw_unique_tensors=len(params),
                                 ema_fp32_shadows=len(ema.shadow), live_bn_buffers=len(bn), initial_ema_steps=ema.step)


def measure(base, model, historical_costs):
    results = {}
    for name, batch, size, mode, archived_path in (
        ("train768_midpoint_final", 2, 768, {"depth_midpoint": True}, "train768_two_reads"),
        ("val512_four_stages", 1, 512, {"depth_staged": True}, "val512_four_reads"),
        ("deploy512_final", 1, 512, {}, "deploy512_final"),
    ):
        print(f"Synthetic CPU cost: {name}", flush=True)
        cpu_size = size // 4
        image = torch.zeros(batch, 3, cpu_size, cpu_size)
        timings = {"base": [], "lcsr": []}
        cpu_costs = {tag: forward_costs(arm, image, **mode)["dense_flops"]
                     for tag, arm in (("base", base), ("lcsr", model))}

        @torch.inference_mode()
        def forward(arm):
            with autocast(CPU, "bf16"):
                result = arm.forward_depth_stages(image, diagnostic="depth_staged" in mode) if mode else arm(image)
            logits = result["final"]["logits"] if mode else result["logits"]
            if not torch.isfinite(logits).all():
                raise ValueError("synthetic latency run had nonfinite output")

        for arm in (base, model):
            forward(arm)
        for index in range(5):
            arms = (("base", base), ("lcsr", model))
            for tag, arm in arms if index % 2 == 0 else arms[::-1]:
                start = perf_counter()
                forward(arm)
                timings[tag].append(1000 * (perf_counter() - start))
        grid = batch * (size // 4)**2
        extra_classifier_read = "depth_staged" not in mode
        full_decoder_reads = 4 if "depth_staged" in mode else 2 if mode else 1
        head_slots = grid * 2
        # Neither new path changes attention windows. The classifier and MLP
        # deltas are exactly proportional to the stride-4 grid area.
        full_delta = head_slots * 96 + int(extra_classifier_read) * grid * 2 * (192 * 256 * 9 + 2 * 192)
        if full_delta != (cpu_costs["lcsr"] - cpu_costs["base"]) * (size // cpu_size)**2:
            raise ValueError(f"profiled and analytical dense deltas differ for {name}")
        baseline_cost = historical_costs[archived_path]["dense_flops"] * batch
        costs = {"base": baseline_cost, "lcsr": baseline_cost + full_delta}
        adapter_bytes = head_slots * (2 + 16 + 16 + 4) * 4
        # Upsample, concat, convolution, normalization and activation. These
        # buffers need not coexist; this is a conservative named-tensor sum.
        classifier_bytes = grid * (192 + 256 + 3 * 192 + 2) * 4 if extra_classifier_read else 0
        results[name] = dict(batch=batch, size=size, cpu_proxy_size=cpu_size, cpu_proxy_dense_flops=cpu_costs,
                             full_decoder_reads=full_decoder_reads,
                             extra_stage3_classification_reads=int(extra_classifier_read), dense_flops=costs,
                             added_dense_flops=costs["lcsr"] - costs["base"],
                             dense_ratio=costs["lcsr"] / costs["base"], samples_ms=timings,
                             median_ms={k: statistics.median(values) for k, values in timings.items()},
                             extra_named_fp32_tensor_bytes=classifier_bytes + adapter_bytes,
                             extra_adapter_and_context_bytes=adapter_bytes,
                             extra_classifier_working_bytes=classifier_bytes)
    return results


def audit(manifest, config):
    plan = read_json(SCREEN)
    base_config = recipe(plan)
    if config != base_config | {"lcsr": True} or config.get("lcsr") is not True:
        raise ValueError("the frozen run differs from LC-007L by more than the LCSR flag")
    (s, _), (u, _) = controls(plan)
    ln, evidence = crop_control(HISTORY, LN_HASHES, ARM)
    accepted = read_json(HISTORY / "preflight_cpu.json")
    data = train_metadata(manifest, accepted["data"], config, (s, u, ln))
    base, candidate, init = initialize(base_config, config, accepted["planned_starts"][CASE])
    paths = measure(base, candidate, accepted["dense_paths"])
    execution = evidence["execution"]
    historical = execution["charged_seconds"]
    phases = ("training", "validation_live", "validation_ema")
    times = {phase: sum(row["seconds"] for row in evidence["phases"] if row["phase"] == phase) for phase in phases}
    train_path, val_path = paths["train768_midpoint_final"], paths["val512_four_stages"]
    projected = historical + times["training"] * (train_path["dense_ratio"] - 1) + (
        times["validation_live"] + times["validation_ema"]) * (val_path["dense_ratio"] - 1)
    peak = execution["peak_reserved_bytes"]
    named_tensors = train_path["extra_named_fp32_tensor_bytes"]
    return dict(status="cpu_verified", parent=PARENT, parent_review=6103304405, config_file_sha256=file_sha(CONFIG),
                config_sha256=json_digest(config), baseline_config_sha256=json_digest(base_config),
                code_sha256={name: file_sha(name) for name in (
                    "scripts/prepare_lc008b1.py", "src/loopcrowd/model/__init__.py",
                    "src/loopcrowd/model/refinement.py", "src/loopcrowd/experiment.py", "src/loopcrowd/inference.py",
                    "src/loopcrowd/training.py")},
                torch_version=torch.__version__, cpu_threads=torch.get_num_threads(), data=data,
                initialization=init, synthetic_paths=paths,
                projection=dict(historical_charged_gpu_seconds=historical, historical_phase_seconds=times,
                                historical_peak_reserved_bytes=peak, dense_scaled_gpu_seconds=projected,
                                prospective_charged_ceiling_seconds=1800,
                                padded_gpu_time_estimate_seconds=1.25 * projected + 120,
                                initial_headroom_estimate_bytes=2 * (peak + named_tensors),
                                gpu_runtime_and_peak_unmeasured=True),
                gpu_seconds=0, real_inference_sweeps=0, optimizer_updates=0, asset_download_bytes=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("use an unused CPU output path")
    torch.set_num_threads(2)
    write_json(args.output, audit(args.manifest, read_config(CONFIG)))


if __name__ == "__main__":
    main()
