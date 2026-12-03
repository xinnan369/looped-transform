"""Verify assets and freeze scale-specific SHA development trajectories on CPU."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from loopcrowd.calibration import json_digest
from loopcrowd.crops import crop_points
from loopcrowd.data import TrainingCrops
from loopcrowd.experiment import file_sha, make_model, read_config, state_sha, write_json
from loopcrowd.model import pretrained_path
from loopcrowd.scale_diversity import POLICY, SIZE, draw_side, pixel_count, scale_exposure
from loopcrowd.scheduling import UpdateSchedule
from scripts.prepare_lc014a import MANIFEST, WEIGHT, development_audit, need


ARMS = ("S", "U")
CONTROLS = {"S": "A", "U": "B"}
EXPOSURE = ("image_order_sha256", "valid_crop_pixels", "sampled_gt", "overflow_gt", "positive_slots",
            "negative_slots", "scale_draw_sha256", "scale_exposure")


def exposure(train, config, directory):
    schedule = UpdateSchedule(SimpleNamespace(param_groups=[{}]), config, 5400)
    points = [np.asarray(row.points, dtype=float).reshape(-1, 2) for row in train]
    need(schedule.warmup_updates == 270, "unexpected warmup length")
    for epoch in range(1, 41):
        dataset = TrainingCrops(train, directory, config, epoch, spacings=(),
                                qp_scenes=() if config.get("qp_lcu") else None)
        batches = DataLoader(range(len(train)), batch_size=2, shuffle=True,
                             generator=torch.Generator().manual_seed(43 + epoch))
        crop_order, image_order = hashlib.sha256(), hashlib.sha256()
        scale_rows, rates = [], []
        valid_slots = 0
        for batch in batches:
            identities = []
            for index in batch.tolist():
                row = train[index]
                side = draw_side(43, epoch, row)
                factor = SIZE / side
                left, top = dataset.origin(row, points[index], native_side=side)
                width, height = min(side, row.image_width - left), min(side, row.image_height - top)
                local, ids = crop_points(points[index], left, top, side, return_indices=True)
                extent = np.asarray([width * factor, height * factor])
                scaled = local * factor
                need(min(extent) > 0 and ((scaled >= 0) & (scaled < extent)).all()
                     and len(ids) == len(np.unique(ids)), f"invalid transformed GT: {row.image_id} E{epoch}")
                cols, rows = np.ceil(extent / 4).astype(int)
                cells = np.floor_divide(scaled, 4).astype(int)
                need(((cells >= 0) & (cells < [cols, rows])).all(), f"GT outside scaled target mask: {row.image_id}")
                counts = np.bincount(cells[:, 1] * cols + cells[:, 0])
                overflow = int(np.maximum(counts - 2, 0).sum())
                valid_slots += 2 * int(cols * rows)
                scale_rows.append([side, width, height, pixel_count(width, side), pixel_count(height, side),
                                   len(ids), overflow, dataset.density_groups[index]])
                identities.append((index, left, top, SIZE))
            crop_order.update(np.asarray(identities, dtype="<i8").tobytes())
            image_order.update(batch.numpy().astype("<i8", copy=False).tobytes())
            rates.append(schedule.apply())
            schedule.global_step += 1
        need(len(rates) == 135, "unexpected updates per epoch")
        valid = sum(w * h for _, _, _, w, h, *_ in scale_rows)
        sampled = sum(row[5] for row in scale_rows)
        overflow = sum(row[6] for row in scale_rows)
        yield {"epoch": epoch, "crop_order_sha256": crop_order.hexdigest(), "image_order_sha256": image_order.hexdigest(),
               "learning_rates_sha256": json_digest(rates), "valid_crop_pixels": int(valid), "sampled_gt": sampled,
               "overflow_gt": overflow, "positive_slots": sampled - overflow,
               "negative_slots": valid_slots - (sampled - overflow),
               "max_crop_gt": max(row[5] for row in scale_rows), **scale_exposure(scale_rows)}


def freeze(manifest, original, commit):
    need(file_sha(manifest) == MANIFEST and file_sha(pretrained_path()) == WEIGHT, "local assets differ")
    prior = json.loads(Path("reports/LC-014A/freeze.json").read_text())
    train, _, data = development_audit(manifest, original)
    need(data == prior["development"], "SHA ordered IDs, image or annotation hashes differ from LC-014A")
    plans, trajectories = {}, {}
    for arm, parent in CONTROLS.items():
        path = Path(f"configs/lc014b_{arm.lower()}.json")
        config = read_config(path)
        need(config == prior["arm"][parent]["config"] | {"scale_diversity": POLICY}, f"{arm}: recipe differs from control")
        torch.manual_seed(43)
        model = make_model(config, initialize=True)
        init = state_sha(model)
        params = sum(p.numel() for p in model.parameters())
        need(init == prior["arm"][parent]["initial_sha256"] and params == prior["arm"][parent]["params"],
             f"{arm}: initial model or parameter count differs from LC-014A")
        plans[arm] = {"path": str(path), "file_sha256": file_sha(path), "config_sha256": json_digest(config),
                      "initial_sha256": init, "control": parent, "parameters": params}
        trajectories[arm] = list(exposure(train, config, manifest.parent))
    need(trajectories["S"] == trajectories["U"], "scaled trajectories differ")
    need(all(a["image_order_sha256"] == b["image_order_sha256"]
             and a["learning_rates_sha256"] == b["learning_rates_sha256"]
             for a, b in zip(trajectories["S"], prior["exposure"], strict=True)),
         "scale intervention changed image order or learning rates")
    return {"implementation_commit": commit, "manifest_sha256": MANIFEST, "weight_sha256": WEIGHT,
            "historical_freeze_sha256": file_sha(Path("reports/LC-014A/freeze.json")),
            "torch": torch.__version__, "order": list(ARMS), "epoch_updates": 135,
            "updates_per_arm": 5400, "plans": plans, "exposure": trajectories["S"], "development": data,
            "qp_scene_capacity": prior["qp_metadata"]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--original", required=True, type=Path)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    need(not args.output.exists(), "a new freeze file is required")
    torch.set_num_threads(2)
    write_json(args.output, freeze(args.manifest, args.original, args.commit))
