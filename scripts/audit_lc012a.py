"""Reconcile the local SHB release with the frozen benchmark split on CPU."""

import argparse
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from loopcrowd.datasets import _shanghai
from loopcrowd.manifest import read_manifest
from loopcrowd.metrics import count_metrics


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def audit_release(manifest, root, rejection_log):
    config = json.loads(Path("configs/shanghaitech_b.json").read_text())
    removed = []
    rebuilt = sorted(_shanghai(config, root, removed), key=lambda record: record.key)
    records = read_manifest(manifest)
    require(rebuilt == records, "annotation points, dimensions, paths or split differ from the released files")
    require(records == [type(row)(**json.loads(line)) for row, line in
                        zip(records, manifest.read_text().splitlines(), strict=True)],
            "stored manifest order differs from canonical order")
    require(removed == json.loads(rejection_log.read_text()), "rejection log differs from original annotations")
    totals, ordered_ids, annotation_hashes = {}, {}, {}
    for split, expected in (("train", 360), ("val", 40), ("test", 316)):
        cohort = [row for row in records if row.split == split]
        require(len(cohort) == expected, f"bad {split} image count")
        invalid = Counter(row["image_id"] for row in removed)
        cleaned = sum(len(row.points) for row in cohort)
        excluded = sum(invalid[row.image_id] for row in cohort)
        ids = [row.image_id for row in cohort]
        ordered_ids[split] = ids
        totals[split] = {"images": len(cohort), "cleaned_gt": cleaned, "out_of_bounds": excluded,
                         "official_gt": cleaned + excluded,
                         "ordered_ids_sha256": hashlib.sha256(("\n".join(ids) + "\n").encode()).hexdigest()}
        for row in cohort:
            image = Path(row.image_path)
            annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
            annotation_hashes[row.image_id] = sha(annotation)
            with Image.open(image) as source:
                source.verify()
    require(sum(totals[key]["official_gt"] for key in ("train", "val")) == 49280
            and totals["test"]["official_gt"] == 39208 and totals["test"]["out_of_bounds"] == 87,
            "raw SHB release totals differ from LC-001")
    return records, {"manifest_sha256": sha(manifest), "rejection_log_sha256": sha(rejection_log),
                     "coordinate_base": config["coordinate_base"], "validation_seed": 42,
                     "splits": totals, "ordered_image_ids": ordered_ids,
                     "annotation_sha256": annotation_hashes, "out_of_bounds_log": removed}


def parity(records, directory, model):
    cohort = {row.image_id: len(row.points) for row in records if row.split == "val"}
    with (directory / "images.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    with (directory / "metrics.csv").open(newline="") as stream:
        archived = list(csv.DictReader(stream))
    results = []
    for epoch in range(36, 41):
        selected = [row for row in rows if (row["epoch"], row["policy"], row["stage"])
                    == (str(epoch), "ema", "final")]
        require(len(selected) == len(cohort)
                and {row["image_id"]: int(row["gt"]) for row in selected} == cohort, f"{model}: cohort mismatch")
        gt = [int(row["gt"]) for row in selected]
        pred = [int(row["predicted"]) for row in selected]
        metrics = count_metrics(pred, gt)
        # A single cell depends on cardinality alone. No spatial estimate is made here.
        one_cell = [abs(g - p) for g, p in zip(gt, pred, strict=True)]
        require(one_cell == [int(row["abs_count_error"]) for row in selected],
                f"{model}: per-image count ledger differs at E{epoch}")
        game0 = np.mean(one_cell)
        [reference] = [row for row in archived if (row["epoch"], row["policy"], row["stage"], row["density_group"])
                       == (str(epoch), "ema", "final", "all")]
        require(all(abs(metrics[key] - float(reference[key])) <= 1e-12 for key in ("mae", "rmse"))
                and abs(metrics["mae"] - game0) <= 1e-12, f"{model}: metric parity failed at E{epoch}")
        results.append({"epoch": epoch, "mae": metrics["mae"], "rmse": metrics["rmse"], "game0": game0})
    return {"epochs": results, "window_mean": {key: float(np.mean([row[key] for row in results]))
                                               for key in ("mae", "rmse", "game0")}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.local_root
    records, evidence = audit_release(root / "shanghaitech_b.jsonl", root / "data/part_B_final",
                                      root / "shanghaitech_b_rejections.json")
    evidence["historical_internal_validation"] = {
        name: parity(records, Path(f"reports/{issue}/training_results"), name)
        for name, issue in (("QP-LCU", "LC-009E"), ("U768", "LC-007K"))
    }
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(evidence, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
