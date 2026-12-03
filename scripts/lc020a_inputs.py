"""Read the frozen LC-019A/LC-018A native ledgers without inference."""

from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np

from loopcrowd.benchmark import in_frame
from loopcrowd.inference import tile_axis
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.prepare_lc014a import need


PRIOR = Path("reports/LC-019A")
DIAG = Path("reports/LC-018A")
AUDIT = Path("reports/LC-012A/data_audit.json")
ARMS = ("F4", "S3+U1", "U4")
DIAG_LABELS = {"F4": "F", "U4": "U"}
GT_TOTALS = {"internal": (4306, 4295), "official": (39208, 39121)}
GROUP_COUNTS = {"internal": {"low": 13, "mid": 16, "high": 11}, "official": {"low": 110, "mid": 99, "high": 107}}
BASE = "1d3a7de05d72b2b8fe13fe1a455aba7a971a27b1"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def index_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def assert_hash(path, expected):
    info = evidence_ref(path)
    need(info == expected, f"{path}: evidence bytes or SHA-256 changed")
    return info


def common_checkpoint(info):
    return {key: info[key] for key in ("checkpoint_sha256", "model_state_sha256", "config_sha256", "training_commit")}


class Sources:
    def __init__(self):
        self.binding = read(PRIOR / "evaluation_freeze.json")
        self.archive = read(PRIOR / "results/evidence.json")
        self.diagnostic = read(DIAG / "results/evidence.json")
        self.diagnostic_freeze = read(DIAG / "freeze.json")
        self.audit = read(AUDIT)
        self.references = {}
        for p in (PRIOR / "evaluation_freeze.json", PRIOR / "results/evidence.json", DIAG / "results/evidence.json",
                  DIAG / "freeze.json", AUDIT, PRIOR / "training/evidence.json"):
            self.references[p.as_posix()] = evidence_ref(p)
        need(self.archive["status"] == self.diagnostic["status"] == "COMPLETE / READY_FOR_REVIEW",
             "reviewed archives are incomplete")
        need(self.binding["manifest"]["sha256"] == self.diagnostic_freeze["manifest_sha256"] == self.audit["manifest_sha256"],
             "manifest commitment differs")
        observed = read(PRIOR / "training/evidence.json")
        self.models = {}
        for arm in ARMS:
            fixed = common_checkpoint(self.binding["models"][arm])
            checkpoint = PRIOR / "results" / arm / "source.json"
            self.bind(checkpoint)
            need(fixed == common_checkpoint(read(checkpoint)["checkpoint"]), f"{arm}: official checkpoint mismatch")
            if arm in DIAG_LABELS:
                historic = self.diagnostic_freeze["models"][DIAG_LABELS[arm]]
                need(common_checkpoint(historic) == fixed, f"{arm}: internal actual-readout checkpoint mismatch")
            else:
                need(common_checkpoint(observed["model"]) == fixed and
                     assert_hash(PRIOR / "training/last.pt", observed["model"]["checkpoint"])["sha256"] ==
                     fixed["checkpoint_sha256"], "hybrid internal/official checkpoint mismatch")
            self.models[arm] = fixed
        for arm in ARMS:
            for mode in ("internal", "official"):
                self.bind(self.location(arm, mode)[1])
        for name in ("official_metrics.csv", "fp_per_image.csv"):
            self.bind(PRIOR / "results" / name)
        self.bind(DIAG / "results/points_per_image.csv")
        for arm in ARMS:
            for name in ("official_per_image.csv", "cleaned_per_image.csv", "recomputed_per_image.csv"):
                self.bind(PRIOR / "results" / arm / name)

    def archived_ref(self, path):
        for prefix, inventory in ((PRIOR / "results", self.archive["files"]), (DIAG / "results", self.diagnostic["files"])):
            if path.is_relative_to(prefix):
                return inventory[path.relative_to(prefix).as_posix()]
        raise ValueError(f"not an archived source: {path}")

    def bind(self, path):
        ref = assert_hash(path, self.archived_ref(path))
        self.references[path.as_posix()] = ref

    def location(self, arm, split):
        if split == "official":
            root = PRIOR / "results" / arm
            return root / "native", root / "predictions.jsonl"
        if arm in DIAG_LABELS:
            root = DIAG / "results/native" / DIAG_LABELS[arm]
            return root, root / "index.jsonl"
        root = PRIOR / "results/internal"
        return root, root / "predictions.jsonl"

    def cohort(self, split):
        key = "val" if split == "internal" else "test"
        meta = self.binding[f"ordered_shb_{split}"]
        if split == "internal":
            need(meta == self.diagnostic_freeze["images"], "internal image commitments changed")
        ids = [row["id"] for row in meta]
        need(ids == self.audit["ordered_image_ids"][key] and len(set(ids)) == len(ids),
             f"{split}: frozen image IDs/order mismatch")
        need(all(self.audit["annotation_sha256"][r["id"]] == r["annotation_sha256"] and len(r["image_sha256"]) == 64
                 for r in meta), f"{split}: missing image or annotation binding")
        return meta


@dataclass(frozen=True)
class NativeImage:
    image_id: str
    group: str
    width: int
    height: int
    raw_gt: np.ndarray
    cleaned_gt: np.ndarray
    candidates: np.ndarray
    owned: np.ndarray
    ids: np.ndarray
    tiles: np.ndarray
    ref: dict


def array_digest(*arrays):
    h = hashlib.sha256()
    for arr in arrays:
        h.update(json.dumps([arr.dtype.str, arr.shape], separators=(",", ":")).encode())
        h.update(arr.tobytes(order="C"))
    return h.hexdigest()


def checked_pool(meta, scores, owned, ids, tiles, tile_ids=None):
    need(scores.dtype == np.float64 and scores.shape == (len(owned), 3) and owned.dtype == np.bool_
         and ids.dtype.kind in "iu" and ids.shape == (len(owned), 4)
         and np.isfinite(scores).all() and (scores[:, 2] > .05).all() and (scores[:, 2] <= 1.).all(),
         "unexpected archived native arrays or precision")
    width, height = meta["width"], meta["height"]
    lattice = [(left, top, min(left + 512, width), min(top + 512, height), x0, y0, x1, y1)
               for top, y0, y1 in tile_axis(height, 512, 128) for left, x0, x1 in tile_axis(width, 512, 128)]
    geometry = np.asarray(lattice)
    need(np.array_equal(tiles, geometry[:, :4]) and (ids >= 0).all() and (ids[:, 0] < len(tiles)).all()
         and (ids[:, 1:3] < 128).all() and (ids[:, 3] < 2).all(), "native tile and candidate identity mismatch")
    if tile_ids is not None:
        np.testing.assert_array_equal(tile_ids, ids[:, 0])
    order = np.lexsort((ids[:, 2], ids[:, 1], ids[:, 3], ids[:, 0]))
    need(np.array_equal(order, np.arange(len(ids))) and not (ids[1:] == ids[:-1]).all(axis=1).any(),
         "native tile/slot/row/column order or uniqueness changed")
    xy, bounds = scores[:, :2], geometry[ids[:, 0]]
    need(((xy >= bounds[:, :2]) & (xy < bounds[:, 2:4])).all(), "in-frame candidate outside its source tile")
    mask = ((xy >= bounds[:, 4:6]) & (xy < bounds[:, 6:8])).all(axis=1)
    np.testing.assert_array_equal(mask, owned)


def load_arm(sources, arm, split):
    root, index = sources.location(arm, split)
    entries, metadata = index_rows(index), sources.cohort(split)
    need([r["image_id"] for r in entries] == [r["id"] for r in metadata], f"{arm}/{split}: index order differs")
    shortlist = {r["id"] for r in metadata}
    rejected = {}
    if split == "internal":
        for row in sources.audit["out_of_bounds_log"]:
            if row["image_id"] in shortlist:
                rejected.setdefault(row["image_id"], []).append((row["point_index"], row["point_xy"]))
        need(sum(map(len, rejected.values())) == 11, "audited internal OOB count differs")
    else:
        official = csv_rows(PRIOR / "results" / arm / "cleaned_per_image.csv")
        need([r["image_id"] for r in official] == [r["id"] for r in metadata], "official density index differs")
    observed = []
    for i, (row, meta) in enumerate(zip(entries, metadata, strict=True)):
        old_diag = split == "internal" and arm in DIAG_LABELS
        if old_diag:
            need(row["number"] == i, "internal native sequence differs")
            name, ref = f"{i:02}.npz", row["predictions"]
            reduction = root / f"{i:02}.json"
            assert_hash(reduction, row["tile_reductions"])
            need(sources.archived_ref(reduction) == row["tile_reductions"] and read(reduction)["image"] == meta,
                 "internal trajectory metadata differs")
        else:
            name, ref = row["file"], {k: row[k] for k in ("sha256", "bytes")}
            need(name == f"{i + 1:03}.npz", "native filename differs")
        path = root / name
        need(ref == sources.archived_ref(path), f"{path}: index and evidence inventory disagree")
        assert_hash(path, ref)
        with np.load(path, allow_pickle=False) as f:
            if old_diag:
                valid = f["actual_valid"]
                need(valid.dtype == np.bool_ and f["actual_native"].shape == (len(valid), 6)
                     and not (f["actual_owned"] & ~valid).any(), "invalid pre-clip endpoint ledger")
                scores, own, ids = (f[key][valid] for key in ("actual_native", "actual_owned", "actual_ids"))
                scores = scores[:, :3]
                tiles = np.asarray([tile["image_xyxy"] for tile in read(reduction)["tiles"]])
                cleaned, tile_ids = f["gt"], None
            else:
                scores, own, ids, tiles, cleaned = (f[k] for k in ("final_xy_score", "final_owned", "final_ids",
                     "tile_bounds", "cleaned_gt"))
                tile_ids = f["tile_ids"] if "tile_ids" in f.files else None
            if split == "official":
                raw = f["original_gt"]
                need((len(raw), len(cleaned)) == (meta["official_gt"], meta["cleaned_gt"]), "official GT totals differ")
                group = official[i]["density_group"]
            else:
                # Reinsert the exact rejected points at their audited original annotation positions.
                points = sorted(rejected.get(meta["id"], []))
                oob = {j: xy for j, xy in points}
                need(len(oob) == len(points) and all(0 <= j < len(cleaned) + len(oob) for j in oob),
                     "invalid audited annotation index")
                valid_gt = iter(cleaned)
                raw = np.asarray([oob[j] if j in oob else next(valid_gt) for j in range(len(cleaned) + len(oob))], dtype=float)
                need(len(cleaned) == meta["gt"], "internal cleaned GT differs")
                group = meta["density_group"]
        np.testing.assert_array_equal(raw[in_frame(raw, meta["width"], meta["height"])], cleaned)
        checked_pool(meta, scores, own, ids, tiles, tile_ids)
        for arr in (raw, cleaned, scores, own, ids, tiles):
            arr.flags.writeable = False
        observed.append(NativeImage(meta["id"], group, meta["width"], meta["height"], raw, cleaned, scores, own, ids, tiles, ref))
    need((sum(len(r.raw_gt) for r in observed), sum(len(r.cleaned_gt) for r in observed)) == GT_TOTALS[split]
         and Counter(r.group for r in observed) == GROUP_COUNTS[split], f"{arm}/{split}: group or GT totals differ")
    return observed


def checked_pairing(data):
    for arm in ARMS[1:]:
        for a, b in zip(data[ARMS[0]], data[arm], strict=True):
            need((a.image_id, a.group, a.width, a.height) == (b.image_id, b.group, b.width, b.height),
                 f"{arm}: cohort differs")
            np.testing.assert_array_equal(a.raw_gt, b.raw_gt)
            np.testing.assert_array_equal(a.cleaned_gt, b.cleaned_gt)
            np.testing.assert_array_equal(a.tiles, b.tiles)
