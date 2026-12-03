"""Audit SHA split identity and stop if complete training overlaps official test."""

import argparse
from collections import defaultdict
from pathlib import Path

from loopcrowd.datasets import _by_stem, _record, _shanghai_points
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.experiment import write_json
from scripts.prepare_lc014a import MANIFEST, need
from scripts.run_lc015b import read


def audit(manifest):
    ref = evidence_ref(manifest)
    need(ref["sha256"] == MANIFEST, "historical SHA manifest SHA differs")
    rejections = manifest.with_name("shanghaitech_a_rejections.json")
    old = read(rejections)
    cohort = read_manifest(manifest)
    historical = read(Path("reports/LC-014A/freeze.json"))["development"]
    for split in ("train", "val"):
        ids = [r.image_id for r in cohort if r.split == split]
        need(ids == historical[split]["ids"], f"{split}: historical split changed")
    need(len({r.image_id for r in cohort}) == len({Path(r.image_path).resolve() for r in cohort}) == len(cohort) == 482,
         "duplicate image IDs or resolved file paths")
    config = read(Path("configs/shanghaitech_a.json"))
    by_digest = defaultdict(list)
    totals = {}
    for official, count in (("train", 300), ("test", 182)):
        rows = [r for r in cohort if (r.split == "test") == (official == "test")]
        parent = Path(rows[0].image_path).parent.parent
        images = _by_stem(parent / "images", ".jpg")
        annotations = _by_stem(parent / "ground_truth", ".mat")
        need(len(rows) == len(images) == count and {r.image_id for r in rows} ==
             {f"{official}/{name}" for name in images} and set(annotations) == {f"GT_{name}" for name in images},
             f"{official}: original directory and manifest membership differ")
        removed, cleaned, original = [], 0, 0
        for row in rows:
            name = row.image_id.split("/", 1)[1]
            image, annotation = images[name], annotations[f"GT_{name}"]
            points = _shanghai_points(annotation)
            rebuilt = _record(config, image, row.image_id, official, points, removed)
            need(rebuilt.points == row.points and rebuilt.image_path == row.image_path
                 and (rebuilt.image_width, rebuilt.image_height) == (row.image_width, row.image_height),
                 f"{row.image_id}: source label, path or dimensions differ")
            image_ref, gt_ref = evidence_ref(image), evidence_ref(annotation)
            if official == "train":
                need(historical["content"][row.image_id] ==
                     {"image_sha256": image_ref["sha256"], "annotation_sha256": gt_ref["sha256"]},
                     f"{row.image_id}: reviewed training byte commitment changed")
            cleaned += len(rebuilt.points)
            original += len(points)
            by_digest[image_ref["sha256"]].append({
                "id": row.image_id, "previous_split": row.split, "requested_split": official,
                "path": str(image), "bytes": image_ref["bytes"], "annotation_sha256": gt_ref["sha256"],
                "original_heads": len(points), "cleaned_heads": len(rebuilt.points)})
        need(removed == [row for row in old if row["official_split"] == official] and original - cleaned == len(removed),
             f"{official}: original GT/OOB evidence differs")
        totals[official] = {"images": count, "original_gt": original, "cleaned_gt": cleaned, "oob": len(removed)}
    collisions = []
    for digest, rows in by_digest.items():
        if len(rows) < 2:
            continue
        first = Path(rows[0]["path"]).read_bytes()
        need(all(Path(row["path"]).read_bytes() == first for row in rows[1:]), "digest match without byte equality")
        collisions.append({"image_sha256": digest, "byte_identical": True,
                           "cross_requested_split": len({row["requested_split"] for row in rows}) > 1, "records": rows})
    return {"issue": 99, "status": "BLOCKED" if collisions else "PASS", "source_manifest": ref,
        "rejection_log": evidence_ref(rejections), "coordinate_base": config["coordinate_base"], "totals": totals,
        "content_collisions": collisions, "gpu_started": False, "official_model_forwards": 0, "downloads": 0}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.manifest)
    write_json(args.output, result)
    print(result["status"], result["totals"], result["content_collisions"], flush=True)
    raise SystemExit(2 if result["status"] == "BLOCKED" else 0)
