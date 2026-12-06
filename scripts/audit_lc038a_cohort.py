"""Read-only LC-038A cohort preflight. Does not construct or run a model."""

import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


DEST = Path("reports/LC-038A")
BASE = "ef1f66767d648ce8a893f826cb3efc9489c1e102"
MANIFESTS = {"SHA": Path("reports/LC-022A/sha_train299.jsonl"), "SHB": Path("reports/LC-021A/shb_train400.jsonl")}
REQUESTED = {"SHA": 300, "SHB": 400}
RECORDS = {"SHA": 182, "SHB": 316}
IDENTITY = "ce975ec8c254e18687c2a4485a6bd19e3b18e797cc94ce03883732a3ae5fe4ca"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024**2), b""):
            digest.update(block)
    return {"sha256": digest.hexdigest(), "bytes": path.stat().st_size}


def table(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def gather():
    archive = Path("reports/LC-037A/freeze.json")
    reference = read(archive)
    status = read(archive.parent / "evidence.json")
    assert status["files"]["freeze.json"] == fingerprint(archive)
    collision_path = Path("reports/LC-022A/data_audit.json")
    [collision] = read(collision_path)["content_collisions"]
    assert collision["byte_identical"] and collision["cross_requested_split"]
    assert [r["id"] for r in collision["records"]] == ["train/IMG_121", "test/IMG_98"]
    assert collision["image_sha256"] == IDENTITY
    for r in collision["records"]:
        assert fingerprint(Path(r["path"])) == {"sha256": IDENTITY, "bytes": r["bytes"]}
    audit, output = {}, []
    factorial = Path("reports/LC-030A")
    index = read(factorial / "evidence.json")["files"]
    for ds, path in MANIFESTS.items():
        raw = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        counts = Counter(r["split"] for r in raw)
        assert set(counts) == {"train", "test"} and counts["test"] == RECORDS[ds]
        assert counts["train"] == (299 if ds == "SHA" else 400)
        assert len({r["image_id"] for r in raw}) == len(raw)
        train_ids = {r["image_id"] for r in raw if r["split"] == "train"}
        for arm in ("BJ", "UJ"):
            p = reference["checkpoints"][ds][arm]
            assert p["training_manifest"] == fingerprint(path)
            assert p["checkpoint"] == fingerprint(Path(p["checkpoint_path"]))
            assert p["epoch"] == p["recipe"]["epochs"] == 80 and p["recipe"]["batch_size"] == 8
            assert p["recipe"]["seed"] == 42 and p["ema_step"] == 80 * math.ceil(counts["train"] / 8)
        if ds == "SHA":
            assert "train/IMG_121" not in train_ids and "test/IMG_98" in {r["image_id"] for r in raw if r["split"] == "test"}
        recipe_path = factorial / ds / "freeze.json"
        assert index[f"{ds}/freeze.json"] == fingerprint(recipe_path)
        f = read(recipe_path)
        assert len(f["assets"]["train"]) == counts["train"] and f["derived_manifest"] == fingerprint(path)
        assert not (set(r["image_sha256"] for r in f["assets"]["train"]) & set(r["image_sha256"] for r in f["assets"]["test"]))
        per_image = factorial / ds / "results/per_image.csv"
        for file in (per_image, factorial / ds / "results/metrics.csv"):
            assert index[file.relative_to(factorial).as_posix()] == fingerprint(file)
        rows = table(per_image)
        expected = table(factorial / ds / "results/metrics.csv")
        for arm in ("BJ", "UJ"):
            data = [r for r in rows if r["arm"] == arm]
            assert {r["image_id"] for r in data} == {r["image_id"] for r in raw if r["split"] == "test"}
            assert len(data) == counts["test"]
            errors = [float(r["predicted"])-int(r["official_gt"]) for r in data]
            mae = math.fsum(map(abs, errors))/len(errors)
            rmse = math.sqrt(math.fsum(e*e for e in errors)/len(errors))
            [m] = [r for r in expected if r["arm"] == arm and r["group"] == "all"]
            assert math.isclose(mae, float(m["mae"]), abs_tol=1e-10, rel_tol=0)
            assert math.isclose(rmse, float(m["rmse"]), abs_tol=1e-10, rel_tol=0)
            output.append({"dataset": ds, "arm": arm, "seed": 42, "n_test": len(data), "mae": mae, "rmse": rmse,
                           "status": "archived"})
        audit[ds] = {"requested_train_images": REQUESTED[ds], "frozen_train_images": counts["train"], "official_test_images": counts["test"],
                     "approved_last_batch_in_t2": 4 if ds == "SHA" else 8, "frozen_last_batch": (counts["train"]-1)%8+1,
                     "frozen_updates_per_epoch": math.ceil(counts["train"]/8),
                     "manifest": str(path), "manifest_file": fingerprint(path), "archive_recipe": str(recipe_path),
                     "archive_recipe_file": fingerprint(recipe_path)}
    assert audit["SHA"]["requested_train_images"] != audit["SHA"]["frozen_train_images"]
    steps = 4*80*sum(a["frozen_updates_per_epoch"] for a in audit.values())
    exposures = 4*80*sum(a["frozen_train_images"] for a in audit.values())
    assert (steps, exposures) == (28160, 223680)
    return {"issue": 131, "base": BASE, "status": "BLOCKED", "training_frozen_for_execution": False,
            "blocker": "Explicit SHA300 / final batch4 conflicts with the mandatory matched SHA299 seed42 cohort.",
            "datasets": audit, "duplicate": {"image_ids": ["train/IMG_121", "test/IMG_98"], "sha256": IDENTITY, "bytes": 69796},
            "verified_archive": fingerprint(archive), "verified_collision_audit": fingerprint(collision_path),
            "candidate_matched_update_count": steps, "candidate_matched_crop_exposures": exposures,
            "observed_training_updates": 0, "observed_model_image_forwards": 0, "downloads": 0}, output


if __name__ == "__main__":
    evidence, rows = gather()
    (DEST / "freeze.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8", newline="\n")
    with (DEST / "seed_metrics.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print("PASS: LC-037A freeze hash, four model checkpoint hashes and SHA/SHB frozen manifest hashes.")
    print("PASS: verified the two original SHA JPEGs byte-for-byte by SHA-256. Frozen SHA excludes the training copy and retains the test copy.")
    print("PASS: recomputed all four archived seed-42 test MAE and RMSE values.")
    print("BLOCKED: Issue 131 T2 requests SHA300 and batch4; the matched SHA dataset uses 299 images and batch3.")
    print("Scope: read-only checks. No model was constructed and no training, inference or downloads were run.")
