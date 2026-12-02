"""Freeze a P2PNet threshold on internal validation, then export one SHB test pass."""

import argparse
import csv
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.benchmark import aggregate, image_metrics, in_frame
from loopcrowd.datasets import _shanghai_points
from loopcrowd.manifest import read_manifest
from loopcrowd.metrics import count_metrics
from scripts.audit_lc012a import require, sha


CUTOFFS = (0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70)
TERTILES = (82.65177408854167, 180.98619249131943)


def write_json(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")


def write_csv(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def predict(model, dataset, records, destination):
    from util.misc import collate_fn_crowd

    # The upstream loader sorts path strings. The derived list uses manifest row numbers.
    order = {int(Path(name).stem.split("_")[-1]): i for i, name in enumerate(dataset.img_list)}
    require(set(order) == set(range(1, len(records) + 1)), "derived dataset IDs differ")
    destination.mkdir()
    with torch.inference_mode():
        for number, record in enumerate(records, 1):
            index = order[number]
            require(Path(dataset.img_list[index]).resolve() == Path(record.image_path).resolve(),
                    f"{record.image_id}: derived image identity mismatch")
            samples, targets = collate_fn_crowd([dataset[index]])
            require(len(targets[0]["point"]) == len(record.points), f"{record.image_id}: derived GT count mismatch")
            samples = samples.to("cuda")
            torch.cuda.synchronize()
            start = perf_counter()
            output = model(samples)
            torch.cuda.synchronize()
            elapsed_ms = (perf_counter() - start) * 1_000
            points = output["pred_points"][0].cpu().numpy()
            scores = output["pred_logits"].softmax(-1)[0, :, 1].cpu().numpy()
            valid = in_frame(points, record.image_width, record.image_height)
            require(np.isfinite(scores).all(), f"{record.image_id}: nonfinite scores")
            path = destination / f"{number:03}.npz"
            np.savez_compressed(path, xy=points, scores=scores, in_frame=valid)
            file = {"image_id": record.image_id, "file": path.name, "sha256": sha(path),
                    "bytes": path.stat().st_size}
            yield record, points, scores, valid, elapsed_ms, file


def evaluate(run, manifest):
    source = run / "source"
    sys.path.insert(0, str(source))
    from crowd_datasets.SHHA.loading_data import loading_data
    from models import build_model
    from train import get_args_parser

    from scripts.prepare_p2pnet import prepare

    audit = json.loads((run / "data_audit.json").read_text())
    require(sha(manifest) == audit["manifest_sha256"], "SHB manifest differs from Stage 0")
    records = read_manifest(manifest)
    val = [row for row in records if row.split == "val"]
    test = [row for row in records if row.split == "test"]
    for split, cohort in (("val", val), ("test", test)):
        require([row.image_id for row in cohort] == audit["ordered_image_ids"][split], f"{split}: frozen IDs differ")
    checkpoint = run / "checkpoints/best_mae.pth"
    checkpoint_hash = sha(checkpoint)
    model = build_model(get_args_parser().parse_args([]), training=False)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["model"])
    model = model.eval().to("cuda")
    _, validation = loading_data(str(run / "shb-val"))
    all_counts, native_counts, validation_index = [], [], []
    for _, _, scores, valid, _, file in predict(model, validation, val, run / "val_predictions"):
        all_counts.append([int((scores > cutoff).sum()) for cutoff in CUTOFFS])
        native_counts.append([int(((scores > cutoff) & valid).sum()) for cutoff in CUTOFFS])
        validation_index.append(file)
    gt = [len(row.points) for row in val]
    sweep = []
    for cutoff, counts, native in zip(CUTOFFS, np.asarray(all_counts).T, np.asarray(native_counts).T, strict=True):
        sweep.append({"threshold": cutoff, **count_metrics(native, gt),
                      "upstream_all_candidates": count_metrics(counts, gt)})
    chosen = min(sweep, key=lambda row: (row["mae"], row["rmse"], abs(row["threshold"] - .5), row["threshold"]))
    cutoff = chosen["threshold"]
    write_json(run / "val_prediction_index.json", validation_index)
    write_json(run / "selection.json", {"checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_hash,
                                        "checkpoint_rule": "upstream best_mae.pth on val, score > 0.50",
                                        "threshold_rule": "val native-point MAE, RMSE, proximity to 0.5, then cutoff",
                                        "selected": chosen, "sweep": sweep})
    require(sha(checkpoint) == checkpoint_hash, "validation-selected checkpoint changed")
    # Construct the test adapter only once settings are sealed.
    prepare(manifest, run / "shb-test", "test")
    _, official_test = loading_data(str(run / "shb-test"))
    clean, raw, test_index, timed = [], [], [], []
    overlays = run / "overlays"
    overlays.mkdir()
    seen_groups = set()
    # This also prevents an accidental second pass through the test set.
    torch.cuda.reset_peak_memory_stats()
    for record, points, scores, valid, ms, file in predict(model, official_test, test, run / "test_predictions"):
        image = Path(record.image_path)
        annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        require(sha(annotation) == audit["annotation_sha256"][record.image_id], f"{annotation}: hash mismatch")
        original = _shanghai_points(annotation) - audit["coordinate_base"]
        dimensions = (record.image_width, record.image_height)
        group = density_bin(density(record), TERTILES)
        selected = scores > cutoff
        native = points[selected & valid]
        common = {"image_id": record.image_id, "density_group": group, "width": dimensions[0],
                  "height": dimensions[1], "excluded_out_of_frame_predictions": int((selected & ~valid).sum()),
                  "upstream_all_at_selected_threshold": int(selected.sum()),
                  "upstream_all_at_0_50": int((scores > .5).sum())}
        clean.append(common | image_metrics(record.points, *dimensions, predictions=native))
        raw.append(common | image_metrics(original, *dimensions, predictions=native, allow_ungriddable_gt=True))
        if group not in seen_groups:
            with Image.open(image) as original_image:
                overlay = original_image.convert("RGB")
            draw = ImageDraw.Draw(overlay)
            for population, color in ((record.points, "lime"), (native, "red")):
                for x, y in population:
                    draw.ellipse((x - 2, y - 2, x + 2, y + 2), outline=color)
            overlay.save(overlays / f"{group}_{image.stem}.png")
            seen_groups.add(group)
        test_index.append(file)
        timed.append(ms)
    hardware = {"gpu": torch.cuda.get_device_name(), "test_forward_ms_median_excluding_first": float(np.median(timed[1:])),
                "test_forward_ms_p95_excluding_first": float(np.quantile(timed[1:], .95)),
                "peak_test_allocated_bytes": torch.cuda.max_memory_allocated(),
                "peak_test_reserved_bytes": torch.cuda.max_memory_reserved(),
                "parameters": sum(param.numel() for param in model.parameters())}
    from util.misc import nested_tensor_from_tensor_list

    fixture = nested_tensor_from_tensor_list([torch.zeros((3, 768, 1024))]).to("cuda")
    try:
        with torch.inference_mode(), torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], with_flops=True
        ) as profiler:
            model(fixture)
            torch.cuda.synchronize()
        hardware["profile_768x1024_conv_and_matmul_flops"] = sum(event.flops or 0 for event in profiler.key_averages())
    except RuntimeError as error:
        hardware["flops_profile_error"] = str(error)
    write_json(run / "test_prediction_index.json", test_index)
    for policy, rows in (("cleaned", clean), ("official_annotations", raw)):
        write_csv(run / f"{policy}_per_image.csv", rows)
        write_json(run / f"{policy}_metrics.json", {
            "status": "controlled reproduction", "label_policy": policy, "threshold": cutoff,
            "selection_sha256": sha(run / "selection.json"), "checkpoint_sha256": checkpoint_hash,
            "overall": aggregate(rows),
            "density_groups": {group: aggregate([row for row in rows if row["density_group"] == group])
                               for group in ("low", "mid", "high") if any(row["density_group"] == group for row in rows)},
            "out_of_bounds_gt": sum(row["invalid_gt"] for row in rows),
            "out_of_frame_predictions": sum(row["excluded_out_of_frame_predictions"] for row in rows),
            "upstream_all_predictions_fixed_0_50": count_metrics([row["upstream_all_at_0_50"] for row in rows],
                                                                 [row["gt"] for row in rows]),
            "hardware": hardware,
        })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    evaluate(args.run.resolve(), args.manifest.resolve())
