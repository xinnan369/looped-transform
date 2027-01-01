"""LC-059A: strict, lossless private raw records -> official NWPU counting text.

This module is independent of torch, images, hidden labels, and network services.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from decimal import Decimal
from itertools import zip_longest
from pathlib import Path

N = 1500
BASE = "5f905c31de1c0ec1647a2e1855b19a0ea6cd9e9a"
ID_HASH = "7ebac15f3a8232aed7d35d6b16e9619c4b405ef0d804e1c3904db73797a5bbd4"
MODELS = {
    "BJ-PLG-D": {
        "txt": "LoopCrowd_NWPU_Test.txt", "params": 1637505,
        "checkpoint": "a2fc63cd36c9e4c90d474865b96b68984cc062434a33439a92fae42c9a99e308",
        "deployment": "c03b8c9ffb901b9209dc00863c8647cc2900c9000c989518148b47463d1895ec",
    },
    "UJ-PLG-D": {
        "txt": "Unshared_NWPU_Test.txt", "params": 2969793,
        "checkpoint": "7969410dea7d1d9a3a717888eef352ab8777192fd5557600459425dd8fc2c8ed",
        "deployment": "b3145b921cd5c3daa81f218e126d7f86b0ec66d34bf5f068c7d8f33edae9f49e",
    },
}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds")


def digest_file(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_official(path):
    data = Path(path).read_bytes()
    need(hashlib.sha256(data).hexdigest() == ID_HASH, "official test split SHA-256 differs")
    ids = [line.split(maxsplit=1)[0] for line in data.decode("utf-8-sig").splitlines() if line.strip()]
    need(len(ids) == len(set(ids)) == N and all(re.fullmatch(r"[0-9]{4}", i) for i in ids),
         "invalid official split: 1,500 distinct four-digit IDs required")
    return ids


def raw_value(record, arm, ident):
    need(isinstance(record, dict) and set(record) == {"id", "model", "deployment", "count_hex"},
         "invalid private raw record")
    need((record["id"], record["model"], record["deployment"]) == (ident, arm, MODELS[arm]["deployment"]),
         "raw ID/order or model binding differs")
    v = float.fromhex(record["count_hex"])
    need(math.isfinite(v) and v >= 0 and v.hex() == record["count_hex"], "invalid raw count")
    return v


def export(raw, target, ids, arm):
    """Use the public authors' '{filename} {pred:.4f}' convention, not integer counts."""
    need(target.name == MODELS[arm]["txt"], "incorrect model-to-filename mapping")
    partial = target.with_suffix(".txt.partial")
    need(not target.exists() and not partial.exists(), "refusing to overwrite an export")
    with raw.open(encoding="ascii") as fr, partial.open("x", encoding="ascii", newline="\n") as fw:
        for ident, line in zip(ids, fr, strict=True):
            pred = raw_value(json.loads(line), arm, ident)
            fw.write(f"{ident} {pred:.4f}\n")
    partial.rename(target)


def verify_pair(out, ids):
    """Separate read-back: parse four decimals exactly; compare against raw binary64, not a rounded copy."""
    need(len(ids) == len(set(ids)) == N, "official ID reference size/uniqueness mismatch")
    results = {}
    for arm, spec in MODELS.items():
        target = out / spec["txt"]
        raw = out / (arm + ".raw.jsonl")
        seen = set()
        with target.open("rb") as f, raw.open(encoding="ascii") as fr:
            for ident, row, original in zip_longest(ids, f, fr):
                need(None not in (ident, row, original), "missing or excess row")
                match = re.fullmatch(rb"([0-9]{4}) ([0-9]+\.[0-9]{4})\n", row)
                need(match is not None, "require ASCII ID, one space, unsigned fixed-four value, LF")
                i, number = (t.decode("ascii") for t in match.groups())
                need(i == ident and i not in seen, "wrong ID, order, or duplicate")
                seen.add(i)
                val = Decimal(number)
                raw_float = raw_value(json.loads(original), arm, ident)
                need(val.is_finite() and val >= 0 and
                     abs(Decimal.from_float(raw_float) - val) <= Decimal("0.00005"),
                     "file prediction differs from corresponding raw value beyond export precision")
                need(number == format(raw_float, ".4f"), "formatted value differs, including tie behavior")
        need(seen == set(ids), "incomplete official ID set")
        results[arm] = {"filename": target.name, "rows": len(seen), "bytes": target.stat().st_size,
                        "sha256": digest_file(target), "raw_sha256": digest_file(raw)}
    return {"verified_at_utc": utc(), "official_split_sha256": ID_HASH,
            "reference_rows": N, "ordered_identical_ids": True, "max_allowed_absolute_export_error": 0.00005,
            "format": "ASCII ID SPACE count:.4f LF; headerless", "files": results}
