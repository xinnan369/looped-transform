"""Native-scale image crops and deterministic training fixtures."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from .crops import crop_origin, crop_points
from .metrics import point_spacing
from .qp_lcu import build_scenes, crop_metadata
from .scale_diversity import POLICY as SCALE_POLICY, SIZE as SCALE_SIZE, draw_side, pixel_count, scaled_rgb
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


def image_tile(image, left, top, size, *, draw=None, native_side=None):
    side = size if native_side is None else native_side
    width = min(side, image.width - left)
    height = min(side, image.height - top)
    pixels = np.asarray(image.crop((left, top, left + width, top + height)), dtype=np.float32) / 255
    if draw is not None:
        pixels = photometric_rgb(pixels, draw)
    if native_side is not None:
        pixels = scaled_rgb(pixels, native_side)
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    tile = np.zeros((3, size, size), dtype=np.float32)
    pixel_h, pixel_w = pixels.shape[:2]
    tile[:, :pixel_h, :pixel_w] = ((pixels - mean) / std).transpose(2, 0, 1)
    return torch.from_numpy(tile), width, height


def training_spacings(records):
    if any(record.split != "train" for record in records):
        raise ValueError("DQS spacing requires original training records")
    return tuple(point_spacing(np.asarray(record.points, dtype=float).reshape(-1, 2)) for record in records)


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
        self.scale = config.get("scale_diversity")
        if self.scale is not None:
            if (self.scale != SCALE_POLICY or self.size != SCALE_SIZE or config.get("photometric")
                    or any(record.split != "train" for record in records)):
                raise ValueError("scale diversity requires 768-pixel training crops without photometric augmentation")
            densities = [len(r.points) * 1_000_000 / (r.image_width * r.image_height) for r in records]
            self.density_groups = np.searchsorted(np.quantile(densities, (1/3, 2/3)), densities, side="right")
        self.spacings = None
        if config.get("dqs") or config.get("hqr"):
            self.spacings = training_spacings(records) if spacings is None else spacings
        self.qp_scenes = qp_scenes
        if config.get("qp_lcu") and self.qp_scenes is None:
            self.qp_scenes = build_scenes(records,self.spacings)

    def __len__(self):
        return len(self.records)

    def origin(self, record, points, *, native_side=None):
        return crop_origin(
            points, record.image_width, record.image_height, self.size if native_side is None else native_side,
            self.config["crop_mode"],
            self.config["seed"], f"{record.dataset}:{record.image_id}", self.epoch,
        )

    def __getitem__(self, index):
        record = self.records[index]
        points = np.asarray(record.points, dtype=float).reshape(-1, 2)
        size = self.size
        native_side = draw_side(self.config["seed"], self.epoch, record) if self.scale else None
        side = size if native_side is None else native_side
        factor = size / side
        left, top = self.origin(record, points, native_side=native_side)
        draw = photometric_draw(self.config["seed"], self.epoch, record) if self.config.get("photometric") else None
        with load_rgb(record, self.manifest_dir) as image:
            tile, width, height = image_tile(image, left, top, size, draw=draw, native_side=native_side)
        options = {}
        if self.spacings is not None:
            cropped, indices = crop_points(points, left, top, side, return_indices=True)
            options["spacings"] = self.spacings[index][indices] * factor if native_side is not None else self.spacings[index][indices]
        else:
            cropped = crop_points(points, left, top, side)
        if self.qp_scenes is not None:
            scene = self.qp_scenes[index]
            options.update(original_ids=indices,anchor_capacity=len(scene.heads))
        extent = (width, height) if native_side is None else (width * factor, height * factor)
        if native_side is not None and native_side != size:
            cropped = cropped * factor
        target = point_targets(cropped, size, size, self.config["slots"],
                               valid_width=extent[0], valid_height=extent[1], **options)
        if self.qp_scenes is not None:
            target.update(crop_metadata(scene, indices, (left, top), (width, height), target))
            if native_side is not None:
                target["qp_native_side"] = torch.tensor(native_side)
                target["qp_scaled_size"] = torch.tensor(extent, dtype=torch.float64)
        if draw is not None:
            target["photometric_draw"] = torch.tensor(draw, dtype=torch.int64)
        valid_w, valid_h = (width, height) if native_side is None else (pixel_count(width, side), pixel_count(height, side))
        if self.config.get("early_loss_weight") is not None or self.config.get("audit_training"):
            identity = [index, left, top]
            if "train_crop_size" in self.config:
                identity.append(size)
                target["valid_pixels"] = torch.tensor(valid_w * valid_h)
            target["crop_identity"] = torch.tensor(identity)
        if native_side is not None:
            target["scale_metadata"] = torch.tensor([side, width, height, valid_w, valid_h, len(cropped),
                                                     int(target["overflow"]), self.density_groups[index]])
        return tile, target
