"""Native-scale image crops and deterministic training fixtures."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset, default_collate

from .crops import crop_origin, crop_points
from .density_regression import gaussian_target
from .metrics import point_spacing
from .qp_lcu import build_scenes, crop_metadata
from .targets import point_targets


def load_rgb(record, manifest_dir):
    path = manifest_dir / Path(record.image_path)
    with Image.open(path) as image:
        if image.size != (record.image_width, record.image_height):
            raise ValueError(f"image dimensions changed after manifest creation: {path}")
        return image.convert("RGB")


PHOTOMETRIC = "brightness_contrast_v1"


def photometric_draw(seed, epoch, record):
    key = json.dumps([PHOTOMETRIC, seed, epoch, record.dataset, record.image_id],
                     ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return struct.unpack(">III", hashlib.sha256(key).digest()[:12])


def photometric_enabled(draw):
    return 5 * int(draw[0]) < 4 * 2**32


def photometric_rgb(pixels, draw):
    if not photometric_enabled(draw):
        return pixels
    brightness, contrast = (np.float32(.85 + .30 * int(value) / 2**32) for value in draw[1:])
    center = pixels.mean(axis=(0, 1), dtype=np.float32, keepdims=True)
    return np.clip(((pixels - center) * contrast + center) * brightness, 0, 1)


def image_tile(image, left, top, size, *, draw=None):
    width = min(size, image.width - left)
    height = min(size, image.height - top)
    pixels = np.asarray(image.crop((left, top, left + width, top + height)), dtype=np.float32) / 255
    if draw is not None:
        pixels = photometric_rgb(pixels, draw)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tile = np.zeros((3, size, size), dtype=np.float32)
    tile[:, :height, :width] = ((pixels - mean) / std).transpose(2, 0, 1)
    return torch.from_numpy(tile), width, height


def training_spacings(records):
    if any(record.split != "train" for record in records):
        raise ValueError("DQS spacing requires original training records")
    return tuple(point_spacing(np.asarray(record.points, dtype=float).reshape(-1, 2)) for record in records)


def collate_crop_bins(batch):
    """Pad native QP-LCU targets only to the maxima within the current batch."""
    items = [target for _, target in batch]
    heads = max(len(item["qp_heads"]) for item in items)
    bins = max(item["qp_bins"].shape[0] for item in items)
    overlaps = max(item["qp_bins"].shape[1] for item in items)
    for item in items:
        padded = item["qp_heads"].new_zeros((heads, 3))
        padded[:, 2] = 1.
        padded[:len(item["qp_heads"])] = item["qp_heads"]
        item["qp_heads"] = padded
        for field, fill in (("qp_kind", 0), ("qp_anchor_slots", -1), ("qp_anchor_ids", -1)):
            item[field] = torch.nn.functional.pad(item[field], (0, heads - len(item[field])), value=fill)
        height, width = item["qp_bins"].shape
        item["qp_bins"] = torch.nn.functional.pad(item["qp_bins"], (0, overlaps - width, 0, bins - height), value=-1)
    return default_collate(batch)


class TrainingCrops(Dataset):
    def __init__(self, records, manifest_dir, config, epoch, *, spacings=None, qp_scenes=None):
        self.records = records
        if config.get("photometric") is not None and (
                config["photometric"] != PHOTOMETRIC or any(record.split != "train" for record in records)):
            raise ValueError("photometric policy requires training records")
        self.manifest_dir = manifest_dir
        self.config = config
        self.epoch = epoch
        self.size = config.get("train_crop_size", config["tile_size"])
        self.spacings = None
        if any(config.get(key) for key in ("dqs", "hqr", "qp_lcu")):
            self.spacings = training_spacings(records) if spacings is None else spacings
        self.qp_scenes = qp_scenes
        if config.get("qp_lcu") and self.qp_scenes is None:
            self.qp_scenes = build_scenes(records,self.spacings)

    def __len__(self):
        return len(self.records)

    def origin(self, record, points):
        return crop_origin(
            points, record.image_width, record.image_height, self.size, self.config["crop_mode"],
            self.config["seed"], f"{record.dataset}:{record.image_id}", self.epoch,
        )

    def __getitem__(self, index):
        record = self.records[index]
        points = np.asarray(record.points, dtype=float).reshape(-1, 2)
        size = self.size
        left, top = self.origin(record, points)
        draw = photometric_draw(self.config["seed"], self.epoch, record) if self.config.get("photometric") else None
        with load_rgb(record, self.manifest_dir) as image:
            tile, width, height = image_tile(image, left, top, size, draw=draw)
        options = {}
        if self.spacings is not None:
            cropped, indices = crop_points(points, left, top, size, return_indices=True)
            options["spacings"] = self.spacings[index][indices]
        else:
            cropped = crop_points(points, left, top, size)
        if self.qp_scenes is not None:
            scene = self.qp_scenes[index]
            options.update(original_ids=indices,anchor_capacity=len(scene.heads))
        mode = self.config.get("density_regression")
        if mode == "density":
            side = (size + 3) // 4
            axis = np.arange(side) * 4
            cells = (cropped // 4).astype(int)
            occupancy = np.bincount(cells[:, 1] * side + cells[:, 0])
            target = {"valid": torch.from_numpy(((axis[:, None] < height) & (axis < width))[None]),
                      "heads": torch.tensor(len(cropped)),
                      "overflow": torch.tensor(np.maximum(occupancy - self.config["slots"], 0).sum())}
        else:
            target = point_targets(cropped, size, size, self.config["slots"], valid_width=width, valid_height=height, **options)
        if mode:
            target["gaussian_density"] = torch.from_numpy(gaussian_target(cropped, size, width, height))
        if self.qp_scenes is not None:
            target.update(crop_metadata(scene,indices,(left,top),(width,height),target))
        if draw is not None:
            target["photometric_draw"] = torch.tensor(draw, dtype=torch.int64)
        if self.config.get("early_loss_weight") is not None or self.config.get("audit_training"):
            identity = [index, left, top]
            if "train_crop_size" in self.config:
                identity.append(size)
                target["valid_pixels"] = torch.tensor(width * height)
            target["crop_identity"] = torch.tensor(identity)
        return tile, target
