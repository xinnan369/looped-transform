"""Freeze the ShanghaiTech A development-only LC-014A exercise on CPU."""

import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from loopcrowd.accuracy_diagnosis import density
from loopcrowd.calibration import json_digest
from loopcrowd.data import TrainingCrops, photometric_draw, photometric_enabled, training_spacings
from loopcrowd.datasets import _by_stem, _record, _shanghai_points
from loopcrowd.experiment import file_sha, make_model, read_config, state_sha, write_json
from loopcrowd.manifest import read_manifest
from loopcrowd.model import pretrained_path
from loopcrowd.qp_lcu import build_scenes
from scripts.prepare_lc007i import exposure


ARMS = tuple("ABCD")
MANIFEST = "e026bb299a54f28b85c245e707f952361684b5bb0db9e50f031679950f641316"
WEIGHT = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
EXPOSURE = ("image_order_sha256", "valid_crop_pixels", "sampled_gt", "overflow_gt",
            "positive_slots", "negative_slots")


def need(condition, message):
    if not condition:
        raise ValueError(message)


def development_audit(manifest, original):
    proposal = json.loads(Path("configs/shanghaitech_a.json").read_text())
    records = read_manifest(manifest, splits=("train", "val"))
    test_ids = [row["image_id"] for line in manifest.read_text().splitlines()
                if (row := json.loads(line))["split"] == "test"]
    folder = original / "train_data"
    images = _by_stem(folder / "images", ".jpg")
    annotations = _by_stem(folder / "ground_truth", ".mat")
    need(len(images) == 300 and set(annotations) == {f"GT_{name}" for name in images}, "original SHA training IDs differ")
    need(len(test_ids) == len(set(test_ids)) == 182 and set(test_ids).isdisjoint(row.image_id for row in records)
         and all(name.startswith("test/") for name in test_ids), "unexpected official SHA test membership")
    val_ids = {row.image_id for row in records if row.split == "val"}
    rank = sorted((f"train/{name}" for name in images), key=lambda name: (hashlib.sha256(f"42:{name}".encode()).digest(), name))
    need(val_ids == set(rank[:30]), "SHA development split seed/order differs")
    pairs, excluded = {}, []
    rebuilt = []
    for name, image in sorted(images.items()):
        annotation = annotations[f"GT_{name}"]
        identity = f"train/{name}"
        record = _record(proposal, image, identity, "train", _shanghai_points(annotation), excluded)
        rebuilt.append(replace(record, split="val") if identity in val_ids else record)
        pairs[identity] = {"image_sha256": file_sha(image), "annotation_sha256": file_sha(annotation)}
    need(rebuilt == records, "existing manifest differs from official SHA training images or cleaned points")
    old_rejections = json.loads(manifest.with_name("shanghaitech_a_rejections.json").read_text())
    need(excluded == [row for row in old_rejections if row["official_split"] == "train"], "SHA training exclusion log differs")
    train = [row for row in records if row.split == "train"]
    val = [row for row in records if row.split == "val"]
    need((len(train), len(val)) == (270, 30), "SHA count differs")
    audit = {split: {"ids": [row.image_id for row in selected], "gt": sum(len(row.points) for row in selected)}
             for split, selected in (("train", train), ("val", val))}
    return train, val, audit | {"content": pairs, "official_test_id_count": len(test_ids),
                                 "official_test_id_sha256": json_digest(test_ids),
                                 "official_training_excluded_points": len(excluded)}


def augment_exposure(train, config):
    for epoch in range(1, 41):
        sampler = DataLoader(range(len(train)), batch_size=config["batch_size"], shuffle=True,
                             generator=torch.Generator().manual_seed(config["seed"] + epoch))
        draws = np.asarray([photometric_draw(config["seed"], epoch, train[index])
                            for batch in sampler for index in batch.tolist()], dtype="<i8")
        yield {"photometric_draw_sha256": hashlib.sha256(draws.tobytes()).hexdigest(),
               "photometric_applied": sum(map(photometric_enabled, draws))}


def freeze(manifest, original, code_commit):
    need(file_sha(manifest) == MANIFEST and file_sha(pretrained_path()) == WEIGHT, "SHA or cached weights hash differs")
    train, val, audit = development_audit(manifest, original)
    plans, trajectories, aug = {}, {}, {}
    for arm in ARMS:
        path = Path(f"configs/lc014a_{arm.lower()}.json")
        config = read_config(path)
        torch.manual_seed(43)
        model = make_model(config, initialize=True)
        count = sum(p.numel() for p in model.parameters())
        need(count == (1599706 if arm in "AC" else 2931206), f"{arm}: architecture parameter count changed")
        trajectories[arm] = list(exposure(train, manifest.parent, config, expected_steps=135, expected_warmup=270))
        if arm in "CD":
            aug[arm] = list(augment_exposure(train, config))
        plans[arm] = {"path": str(path), "config": config, "file_sha256": file_sha(path),
                      "config_sha256": json_digest(config), "initial_sha256": state_sha(model), "params": count}
    need(all(rows == trajectories["A"] for rows in trajectories.values()), "image, crop or LR plan differs by arm")
    need(aug["C"] == aug["D"], "augmentation plan differs by arm")
    for control, treated in (("A", "C"), ("B", "D")):
        treatment = plans[treated]["config"].copy()
        treatment.pop("photometric")
        need(treatment == plans[control]["config"] and plans[treated]["initial_sha256"] == plans[control]["initial_sha256"],
             "augmentation changed core recipe or initialization")
    config = plans["A"]["config"]
    spacing = training_spacings(train)
    scenes = build_scenes(train, spacing)
    # Exercise metadata from the largest original scene directly, without an image or model forward.
    largest = max(range(len(train)), key=lambda i: len(train[i].points))
    rec = train[largest]
    dataset = TrainingCrops(train, manifest.parent, config, 1, spacings=spacing, qp_scenes=scenes)
    pts = np.asarray(rec.points, dtype=float)
    left, top = dataset.origin(rec, pts)
    from loopcrowd.crops import crop_points
    from loopcrowd.qp_lcu import crop_metadata
    from loopcrowd.targets import point_targets

    selected, ids = crop_points(pts, left, top, 768, return_indices=True)
    dims = (min(768, rec.image_width - left), min(768, rec.image_height - top))
    scene = scenes[largest]
    target = point_targets(selected, 768, 768, valid_width=dims[0], valid_height=dims[1],
                           spacings=spacing[largest][ids], original_ids=ids, anchor_capacity=len(scene.heads))
    target.update(crop_metadata(scene, ids, (left, top), dims, target))
    metadata = {"max_original_gt": len(rec.points), "largest_scene_id": rec.image_id,
                "example_crop_gt": len(selected), "example_qp_tensor_bytes": sum(
                    value.numel() * value.element_size() for key, value in target.items() if key.startswith("qp_")),
                "max_qp_bin_columns": max(scene.bins.shape[1] for scene in scenes),
                "max_qp_scene_tensor_bytes": max(sum(value.numel() * value.element_size()
                    for value in (scene.heads, scene.bins)) for scene in scenes)}
    return {"code_commit": code_commit, "manifest_sha256": MANIFEST, "pretrained_sha256": WEIGHT,
            "torch": torch.__version__, "order": list(ARMS), "updates_per_arm": 5400,
            "arm": plans, "development": audit, "qp_metadata": metadata,
            "train_density_tertiles": np.quantile([density(row) for row in train], (1 / 3, 2 / 3)).tolist(),
            "val_density": {row.image_id: density(row) for row in val},
            "exposure": trajectories["A"], "augmentation": aug["C"]}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--original", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--commit", required=True)
    a = p.parse_args()
    need(not a.output.exists(), "a new output file is required")
    torch.set_num_threads(2)
    write_json(a.output, freeze(a.manifest, a.original, a.commit))
