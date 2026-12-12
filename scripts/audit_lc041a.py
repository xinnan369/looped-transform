"""Audit only local NWPU train and public validation inputs."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from loopcrowd.benchmark import in_frame
from loopcrowd.datasets import _nwpu_split
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from scripts.nwpu_lc032a import ROOT, digest, points_for
from scripts.run_lc015b import read
from scripts.run_lc033a import PREV


def audit():
    old = read(PREV / "freeze.json")
    folder = Path(old["inputs"])
    assert evidence_ref(folder / "assets.json") == old["assets"] == evidence_ref(PREV / "assets.json")
    assert evidence_ref(folder / "train.jsonl") == old["derived_manifest"]
    ledger = read(folder / "assets.json")
    train = read_manifest(folder / "train.jsonl", preserve_order=True)
    seen = set()
    with ZipFile(ROOT / "jsons.zip") as labels:
        for split, n in (("train", 3109), ("val", 500)):
            path = ROOT / f"{split}.txt"
            assert evidence_ref(path) == ledger["splits"][split]
            ids = _nwpu_split(path, split)
            rows = ledger["records"][split]
            assert ids == [r["id"] for r in rows] and len(set(ids)) == len(ids) == n
            assert not seen.intersection(ids)
            seen.update(ids)
            if split == "train":
                assert ids == [r.image_id for r in train]
            for i, r in enumerate(rows):
                key = r["id"]
                file = ROOT / r["path"]
                assert file.stem == key and evidence_ref(file) == r["image"], key
                raw = labels.read(key + ".json")
                assert digest(raw) == r["annotation"]
                xy = points_for(raw, key)
                clean = xy[in_frame(xy, r["width"], r["height"])]
                assert (len(xy), len(clean)) == (r["original_gt"], r["cleaned_gt"])
                if split == "train":
                    rec = train[i]
                    assert rec.split == split and rec.dataset == "nwpu_crowd"
                    assert rec.image_width == r["width"] and rec.image_height == r["height"]
                    assert np.array_equal(np.asarray(rec.points).reshape(-1, 2), clean)
            print(split, n, "IDs/images/annotations/GT verified", sum(r["original_gt"] for r in rows),
                  sum(r["cleaned_gt"] for r in rows), old["assets"]["sha256"], flush=True)


if __name__ == "__main__":
    audit()
