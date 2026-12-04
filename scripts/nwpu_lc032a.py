"""Audit the existing NWPU splits and create a local train-only manifest."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re
from zipfile import ZipFile

import numpy as np
from PIL import Image

from loopcrowd.benchmark import in_frame
from loopcrowd.datasets import _nwpu_split
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import Record
from scripts.prepare_lc014a import need


ROOT = Path("/mnt/e/date/NWPU-Crowd")
DATASET = "nwpu_crowd"
SPLIT_SIZES = {"train": 3109, "val": 500, "test": 1500}


def digest(raw):
    return {"bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()}


def points_for(payload, image_id):
    obj = json.loads(payload)
    need(isinstance(obj, dict) and obj.get("img_id") in (f"{image_id}.jpg", f"{image_id}.jpeg"), f"{image_id}: annotation identity")
    points = obj.get("points")
    need(isinstance(points, list) and type(obj.get("human_num")) is int and len(points) == obj["human_num"]
         and all(isinstance(p, list) and len(p) == 2 and all(type(x) in (int, float) for x in p) for p in points),
         f"{image_id}: human_num or coordinate schema")
    points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    need(np.isfinite(points).all(), f"{image_id}: nonfinite point coordinates")
    return points


def splits(root):
    ordered, seen = {}, set()
    for name, size in SPLIT_SIZES.items():
        path = root / f"{name}.txt"
        if name == "test":
            with path.open(encoding="utf-8-sig") as stream:
                ids = [line.split(maxsplit=1)[0] for line in stream if line.strip()]
            need(all(re.fullmatch(r"[0-9]{4}", i) for i in ids), f"{path}: invalid hidden-test ID")
        else:
            ids = _nwpu_split(path, name)
        need(len(ids) == len(set(ids)) == size and not (seen & set(ids)), f"{path}: count or disjointness")
        ordered[name] = ids
        seen.update(ids)
    return ordered


def inspect(root, output):
    ordered = splits(root)
    ids = {i for group in ordered.values() for i in group}
    files = {}
    for path in root.glob("images*/**/*"):
        if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg") and path.stem in ids:
            need(path.stem not in files, f"{path}: duplicate native asset")
            files[path.stem] = path
    need(not (ids - files.keys()), f"{root}: missing native assets {sorted(ids - files.keys())}")
    output.mkdir(parents=True, exist_ok=False)
    sets = {name: [] for name in ordered}
    rejects, duplicates = [], []
    hashes = defaultdict(list)
    with ZipFile(root / "jsons.zip") as annotations, (output / "train.jsonl").open("x", encoding="utf-8") as manifest:
        for split, order in ordered.items():
            for image_id in order:
                file = files[image_id]
                ref = evidence_ref(file)
                relative = file.relative_to(root)
                with Image.open(file) as image:
                    width, height = image.size
                    format_name = image.format
                    image.load()
                original = {"id": image_id, "path": relative.as_posix(), "image": ref,
                            "width": width, "height": height, "format": format_name}
                if format_name != "JPEG":
                    archive = root / f"{relative.parts[0]}.zip"
                    with ZipFile(archive) as source:
                        need(digest(source.read(file.name)) == ref, f"{file}: native format differs from archive")
                    original["native_archive"] = archive.name
                if split != "test":
                    raw = annotations.read(f"{image_id}.json")
                    points = points_for(raw, image_id)
                    valid = in_frame(points, width, height)
                    original |= {"annotation": digest(raw), "original_gt": len(points), "cleaned_gt": int(valid.sum())}
                    rejects.extend({"split": split, "id": image_id, "point_index": int(i), "xy": points[i].tolist()}
                                   for i in np.flatnonzero(~valid))
                    if split == "train":
                        row = Record(image_id, DATASET, split, str(file), width, height, points[valid].tolist())
                        manifest.write(json.dumps(asdict(row), ensure_ascii=False, allow_nan=False) + "\n")
                sets[split].append(original)
                hashes[ref["sha256"]].append({"split": split, "id": image_id})
            print(f"Audited NWPU {split}: {len(order)} native assets", flush=True)
    duplicates.extend({"sha256": sha, "images": matches} for sha, matches in hashes.items()
                      if len({match["split"] for match in matches}) > 1)
    write_json(output / "out_of_bounds.local.json", rejects)
    ledger = {"root": str(root), "splits": {name: evidence_ref(root / f"{name}.txt") for name in ordered},
              "records": sets, "cross_split_duplicates": duplicates,
              "train_manifest": evidence_ref(output / "train.jsonl"),
              "out_of_bounds": evidence_ref(output / "out_of_bounds.local.json")}
    write_json(output / "assets.json", ledger)
    need(not duplicates, f"cross-split exact-image duplicates: {duplicates}")
    return ledger


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    inspect(ROOT, parser.parse_args().output)
