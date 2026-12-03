"""One read-only SHB test sweep each for QP-LCU and matched U768 E40 EMA."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path
import time

import numpy as np
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.benchmark import aggregate, image_metrics
from loopcrowd.data import load_rgb
from loopcrowd.datasets import _shanghai_points
from loopcrowd.experiment import file_sha, state_sha, write_json
from loopcrowd.inference import predict_image
from loopcrowd.manifest import read_manifest
from scripts.profile import forward_costs
from scripts.run_lc007h_e40 import reconstruct


AUDIT_SHA = "a5d5b0690daa7fb13bd4e62c02b59cbf8487c49d90d95627c2a4e59bc32c8404"
E40 = {"epoch": 40, "ema_step": 7200}
ARMS = {
    "QP-LCU": ("loopcrowd-lc009e-run.eGtire/result/run/train/42/S4-shift-768-LN-HQR-QP-LCU",
               "236a6f71a920f3076e8ebaf49a18eb8b434cf9172cc49277df82f57e2e0f45a6",
               "f1dc67f1cb0be46333116e8172f658da78a5e5934cca2196848707eb16ffba15",
               "shifted_shared_4", 1599706),
    "U768": ("loopcrowd-lc007k-run-20261128/result/run/train/42/U4-shift-768",
             "aeb8771f1de6b8178e9217c3e427c968d698e583780db9aee7bee8f6292575f8",
             "69b1b8d8e226778d89bca9f68f617eb018c41393d2969582180514965e78a7c0",
             "shifted_unshared_4", 2931206),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def partition_parameters(model):
    totals = defaultdict(lambda: {"total": 0, "trainable": 0})
    for name, parameter in model.named_parameters():
        top = name.split(".")[0]
        if top in ("p2", "p3"):
            part = "resnet18_through_layer2"
        elif top == "loop_norms" or (top == "blocks" and any(f".{norm}." in name for norm in ("norm1", "norm2"))):
            part = "layer_norm"
        elif top == "blocks":
            part = "loop_blocks_excluding_layer_norm"
        elif top in ("project", "fuse"):
            part = "projection_and_fusion"
        else:
            part = "readout_heads_and_coordinate_update"
        totals[part]["total"] += parameter.numel()
        totals[part]["trainable"] += parameter.numel() if parameter.requires_grad else 0
    return dict(totals) | {"all": {key: sum(value[key] for value in totals.values())
                                  for key in ("total", "trainable")}}


def load_arm(name):
    directory, checkpoint_sha, manifest_sha, variant, count = ARMS[name]
    directory = Path.home() / directory
    run_manifest = directory / "run_manifest.json"
    require(file_sha(run_manifest) == manifest_sha, f"{name}: run manifest hash mismatch")
    run = json.loads(run_manifest.read_text())
    config = run["config"]
    require((config["variant"], config["seed"], config["batch_size"], config["tile_size"], config["tile_overlap"],
             config["count_threshold"], config["localization_min_score"], config["precision"]) ==
            (variant, 42, 2, 512, 128, .30, .05, "bf16")
            and not config.get("qpr") and bool(config.get("qp_lcu")) == (name == "QP-LCU")
            and run["completed_epochs"] == 40 and run["global_step"] == 7200,
            f"{name}: frozen model or evaluation configuration mismatch")
    path = directory / "last.pt"
    require(run["checkpoints"]["last.pt"]["sha256"] == checkpoint_sha, f"{name}: checkpoint manifest mismatch")
    model, _ = reconstruct({"path": str(path), "sha256": checkpoint_sha, "bytes": path.stat().st_size,
                            "config_sha256": run["config_sha256"], **E40},
                           config, run["data"]["sha256"], run["git_commit"], E40)
    params = partition_parameters(model)
    require(params["all"]["total"] == count, f"{name}: actual parameter count {params['all']} differs")
    return model, config, {"checkpoint": str(path), "checkpoint_sha256": checkpoint_sha,
                           "run_manifest_sha256": manifest_sha, "training_commit": run["git_commit"],
                           "config_sha256": run["config_sha256"], "config": config,
                           "ema_model_state_sha256": state_sha(model), "parameters": params,
                           "manifest_sha256": run["data"]["sha256"], "policy": "EMA parameters with live buffers",
                           **E40}


def preflight(output):
    output.mkdir(parents=True, exist_ok=False)
    fixture = torch.zeros((1, 3, 512, 512))
    models = {}
    for name in ARMS:
        model, _, evidence = load_arm(name)
        with torch.inference_mode():
            final = model(fixture)
            staged = model.forward_depth_stages(fixture, diagnostic=True)["final"]
            for key in ("logits", "offsets"):
                torch.testing.assert_close(final[key], staged[key], atol=0, rtol=0)
        evidence["nominal_512_final_only"] = forward_costs(model, fixture)
        evidence["nominal_512_four_readouts"] = forward_costs(model, fixture, depth_staged=True)
        models[name] = evidence
        print(f"{name}: EMA, parameter count and synthetic final output parity verified", flush=True)
    write_json(output / "cpu_preflight.json", models)


def summarize(rows):
    return aggregate(rows) | {"gt_total": sum(row["gt"] for row in rows),
                              "predicted_total": sum(row["predicted"] for row in rows)}


def test_records(manifest):
    audit_path = Path("reports/LC-012A/data_audit.json")
    require(file_sha(audit_path) == AUDIT_SHA, "accepted CPU data audit hash mismatch")
    audit = json.loads(audit_path.read_text())
    require(file_sha(manifest) == audit["manifest_sha256"], "SHB manifest hash mismatch")
    records = read_manifest(manifest, splits=("test",))
    require([row.image_id for row in records] == audit["ordered_image_ids"]["test"] and len(records) == 316,
            "official test image order or membership differs")
    cohort = []
    for record in records:
        image = Path(record.image_path)
        source = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        require(file_sha(source) == audit["annotation_sha256"][record.image_id], f"{source}: SHA-256 differs")
        original = _shanghai_points(source) - audit["coordinate_base"]
        cohort.append((record, original))
    require(sum(len(original) for _, original in cohort) == 39208
            and sum(len(row.points) for row, _ in cohort) == 39121, "frozen GT totals differ")
    return cohort


def evaluate(output, manifest, commit):
    frozen = json.loads((output / "cpu_preflight.json").read_text())
    cohort = test_records(manifest)
    models = {}
    for name in ARMS:
        model, config, evidence = load_arm(name)
        require(all(frozen[name][key] == value for key, value in evidence.items())
                and evidence["manifest_sha256"] == file_sha(manifest), f"{name}: CPU freeze differs")
        models[name] = model, config
    evaluate_models(output, manifest, commit, models, cohort)


def evaluate_models(output, manifest, commit, models, cohort, *, loop_counts=None, check=None,
                    density_boundaries=(82.65177408854167, 180.98619249131943),
                    expected_images=316, expected_gt=(39208, 39121)):
    device = torch.device("cuda:0")
    write_json(output / "execution.json", {"commit": commit, "torch": torch.__version__,
                                           "cuda": torch.version.cuda, "gpu": torch.cuda.get_device_name(device),
                                           "ordered_models": list(models), "downloads": 0, "training_updates": 0,
                                           **({"loop_counts": loop_counts} if loop_counts is not None else {})})
    for name, (model, config) in models.items():
        if check is not None:
            check()
        directory = output / name
        directory.mkdir()
        model.to(device)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        clean, raw, latencies = [], [], []
        started = time.perf_counter()
        with (directory / "predictions.jsonl").open("x", encoding="utf-8") as index:
            for number, (record, original) in enumerate(cohort, 1):
                if check is not None:
                    check()
                torch.cuda.synchronize(device)
                if check is not None:
                    check()
                t0 = time.perf_counter()
                with load_rgb(record, manifest.parent) as image:
                    require(image.size == (record.image_width, record.image_height),
                            f"{record.image_id}: native dimensions differ")
                    options = {"loop_count": loop_counts[name]} if loop_counts is not None else {}
                    candidates = predict_image(model, image, config, device, require_finite=True, export_identity=True, **options)
                counted = candidates.count_candidates()
                counted = counted[counted[:, 2] > config["count_threshold"]]
                torch.cuda.synchronize(device)
                if check is not None:
                    check()
                latencies.append((time.perf_counter() - t0) * 1000)
                path = directory / f"{number:03}.npz"
                np.savez_compressed(path, final_xy_score=candidates.candidates, final_owned=candidates.owned,
                                    final_ids=candidates.candidate_ids, tile_ids=candidates.tile_ids,
                                    tile_bounds=[tile["image_xyxy"] for tile in candidates.tiles],
                                    cleaned_gt=record.points, original_gt=original)
                index.write(json.dumps({"image_id": record.image_id, "file": path.name,
                                        "sha256": file_sha(path), "bytes": path.stat().st_size}) + "\n")
                index.flush()
                dimensions = (record.image_width, record.image_height)
                reference = {"image_id": record.image_id, "width": dimensions[0], "height": dimensions[1],
                             "density_group": density_bin(density(record), density_boundaries),
                             "batch1_ms": latencies[-1]}
                clean.append(reference | image_metrics(record.points, *dimensions, predictions=counted[:, :2]))
                raw.append(reference | image_metrics(original, *dimensions, predictions=counted[:, :2],
                                                       allow_ungriddable_gt=True))
        for policy, rows, gt in zip(("official", "cleaned"), (raw, clean), expected_gt, strict=True):
            results = summarize(rows)
            require(results["gt_total"] == gt and results["images"] == expected_images, f"{name}: incomplete or wrong cohort")
            with (directory / f"{policy}_per_image.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
                writer.writeheader()
                writer.writerows(rows)
            write_json(directory / f"{policy}_metrics.json", {"overall": results, "groups": {
                group: summarize([row for row in rows if row["density_group"] == group])
                for group in ("low", "mid", "high") if any(row["density_group"] == group for row in rows)}})
        write_json(directory / "resources.json", {"images": len(cohort), "sweep_wall_seconds_including_exports": time.perf_counter() - started,
                                                  "batch1_median_ms": float(np.median(latencies)),
                                                  "batch1_p95_ms": float(np.quantile(latencies, .95)),
                                                  "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                                                  "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        model.cpu()
        print(f"{name}: {len(cohort)} official {cohort[0][0].dataset} images archived", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cpu", "gpu"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--commit")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "cpu":
        preflight(args.output)
    elif args.manifest is None or not args.commit:
        parser.error("gpu phase requires --manifest and --commit")
    else:
        evaluate(args.output, args.manifest, args.commit)


if __name__ == "__main__":
    main()
