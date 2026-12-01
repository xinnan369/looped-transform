"""Verify Issue #61's frozen input bindings before reading candidate arrays."""

import argparse
import hashlib
import json
from pathlib import Path
import re
from time import perf_counter


SPECS = {
    "HQR": (
        "reports/LC-009A/training_results/e40_image_index.jsonl",
        "/home/xinnan/loopcrowd-lc009a-run.50ibIf/result/run/train/42/S4-shift-768-LN-HQR/hqr_e40_ema/images.jsonl",
        "91fa3fd51974681215bf63e523b736c0ef1e08adb9ebd133e21009d35c98c1bf",
        "reports/LC-009A/training_results/e40_seal.json",
    ),
    "HQR-PRS": (
        "reports/LC-009B/training_results/e40_image_index.jsonl",
        "/home/xinnan/loopcrowd-lc009b-run.l1FhPe/result/run/train/42/S4-shift-768-LN-HQR-PRS/hqr_e40_ema/images.jsonl",
        "5c5bdf4e07c4da31d9681f20298ae140e339db0c1c739edfa84457ba90081fc0",
        "reports/LC-009B/training_results/e40_seal.json",
    ),
    "U768": (
        "reports/LC-008A/results/replay/U768/parity.json",
        "/home/xinnan/loopcrowd-lc008a-run.LADCzY/replay/U768/parity.json",
        "3664eec7495f55300b71710bc34d5f0936b645fe2f064fd4c2396c1429be5056",
        None,
    ),
}


def fingerprint(path):
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def bind_index(repository, native, expected, seal=None):
    record = {"issue_sha256": expected, "issue_digest_characters": len(expected)}
    reasons = []
    if re.fullmatch(r"[0-9a-f]{64}", expected) is None:
        reasons.append("INVALID_ISSUE_SHA256")
    for name, path in (("repository", repository), ("native", native)):
        try:
            record[name] = fingerprint(path)
        except OSError as error:
            reasons.append(f"{name.upper()}_INDEX_UNAVAILABLE")
            record[f"{name}_error"] = str(error)
        else:
            if record[name]["sha256"] != expected:
                reasons.append(f"{name.upper()}_SHA256_MISMATCH")
    if seal is not None:
        try:
            record["archive_seal"] = json.loads(seal.read_bytes())["image_index"]
        except (OSError, ValueError, KeyError) as error:
            reasons.append("ARCHIVE_SEAL_UNAVAILABLE")
            record["seal_error"] = str(error)
        else:
            if any(record.get(name) != record["archive_seal"] for name in ("repository", "native")):
                reasons.append("ARCHIVE_SEAL_INDEX_MISMATCH")
    return record | {"status": "BLOCKED" if reasons else "INDEX_BOUND", "reasons": reasons}


def audit(root):
    start = perf_counter()
    inputs = {
        name: bind_index(root / repository, Path(native), expected, root / seal if seal else None)
        for name, (repository, native, expected, seal) in SPECS.items()
    }
    blocked = [name for name, row in inputs.items() if row["status"] == "BLOCKED"]
    return {
        "status": "BLOCKED" if blocked else "INDEX_BINDINGS_VERIFIED",
        "blocked_arms": blocked,
        "inputs": inputs,
        "candidate_arrays_loaded": 0,
        "elapsed_seconds": perf_counter() - start,
        "resources": dict(gpu_seconds=0, device_probes=0, real_model_forwards=0,
                          checkpoint_replays=0, optimizer_updates=0, external_download_bytes=0,
                          new_dependencies=0),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.root)
    with args.output.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")
    return 2 if result["status"] == "BLOCKED" else 0


if __name__ == "__main__":
    raise SystemExit(main())
