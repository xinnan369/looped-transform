"""Verify and publish the saved LC-013A training evidence without model execution."""

import argparse
import csv
from datetime import datetime
import gzip
import hashlib
import json
import math
from pathlib import Path
from shutil import copyfile
from statistics import mean


ARMS = ("shared", "unshared")
EXPOSURE = ("crop_order_sha256", "image_order_sha256", "valid_crop_pixels", "sampled_gt",
            "overflow_gt", "positive_slots", "negative_slots")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def compress(source, target):
    data = source.read_bytes()
    packed = gzip.compress(data, mtime=0)
    require(gzip.decompress(packed) == data, f"compression parity failed: {source}")
    target.write_bytes(packed)


def table(target, rows):
    with target.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def verify_endpoint(rows, expected, label):
    gt = sum(row["gt"] for row in rows)
    predicted = sum(row["predicted"] for row in rows)
    errors = [row["predicted"] - row["gt"] for row in rows]
    require(all((row["count_error"], row["abs_count_error"]) == (error, abs(error))
                for row, error in zip(rows, errors, strict=True)), f"{label}: per-image arithmetic mismatch")
    mae, rmse = mean(map(abs, errors)), math.sqrt(mean(error**2 for error in errors))
    require((len(rows), gt, predicted) == (expected["images"], expected["expected_heads"],
                                         expected["predicted_heads_on_labeled"])
            and all(math.isclose(actual, expected["count"][metric], abs_tol=1e-12, rel_tol=0)
                    for metric, actual in (("mae", mae), ("rmse", rmse)))
            and all(sum(row[key] for row in rows) == expected[key] for key in ("local_tp", "local_fp", "local_fn")),
            f"{label}: endpoint metrics differ from saved per-image counts")


def archive(run, freeze_path, output):
    frozen = load(freeze_path)
    binding = load(run / "binding.json")
    progress = load(run / "progress.json")
    require((run / "exit.status").read_text().strip() == "0"
            and progress == {"status": "completed", "completed": list(ARMS)}
            and binding["order"] == list(ARMS) and binding["freeze_sha256"] == sha(freeze_path)
            and binding["external_download_bytes"] == 0 and binding["updates_per_arm"] == 7200,
            "paired execution status or freeze binding differs")
    require(sha(run / "train_pair.py") == binding["launcher_sha256"], "launcher hash differs")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("exit.status", "start_time.txt", "end_time.txt", "progress.json", "binding.json",
                 "train_pair.py", "worker.sh"):
        sourced = {"start_time.txt": "started_at.txt", "end_time.txt": "ended_at.txt"}.get(name, name)
        copyfile(run / sourced, output / name)
    compress(run / "training.log", output / "training.log.gz")
    cohort = None
    evidence = {}
    columns_to_average = ("mae", "rmse", "local_nap", "local_tp", "local_fp", "local_fn")
    for arm in ARMS:
        case = run / arm
        target = output / arm
        target.mkdir()
        manifest = load(case / "run_manifest.json")
        history = load(case / "history.json")
        checkpoints = load(case / "checkpoint_index.json")
        require((manifest["execution"], manifest["completed_epochs"], manifest["global_step"],
                 manifest["git_commit"], manifest["config_sha256"], manifest["initial_state_sha256"],
                 manifest["data"]["sha256"], manifest["data"]["training_images"],
                 manifest["data"]["validation_images"])
                == ("completed", 40, 7200, binding["git_commit"], frozen["arms"][arm]["config_sha256"],
                    frozen["arms"][arm]["full_initial_state_sha256"], frozen["dataset_manifest_sha256"], 360, 40)
                and len(history) == len(checkpoints) == 40, f"{arm}: execution manifest differs")
        checkpoint = case / "last.pt"
        checkpoint_sha = sha(checkpoint)
        require(checkpoints[-1]["sha256"] == manifest["checkpoints"]["last.pt"]["sha256"]
                == checkpoint_sha, f"{arm}: E40 checkpoint digest differs")
        image_rows, summary_rows, epoch_rows, source_images = [], [], [], {}
        for epoch, (detail, expected, indexed) in enumerate(
                zip(history, frozen["planned_paired_exposure"], checkpoints, strict=True), 1):
            require((detail["epoch"], detail["global_step"], detail["ema_step"], detail["optimizer_updates"],
                     detail["amp_skipped_updates"], indexed["epoch"], indexed["step"])
                    == (epoch, epoch * 180, epoch * 180, 180, 0, epoch, epoch * 180)
                    and all(detail[key] == expected[key] for key in EXPOSURE), f"{arm} E{epoch}: trajectory differs")
            lr_hash = hashlib.sha256(json.dumps(detail["learning_rates"], sort_keys=True, separators=(",", ":"),
                                               ensure_ascii=False).encode()).hexdigest()
            require(lr_hash == expected["learning_rates_sha256"], f"{arm} E{epoch}: LR trajectory differs")
            images_path = case / "images" / f"{epoch:02}.json"
            image_sha = sha(images_path)
            require(image_sha == detail["image_metrics_sha256"], f"{images_path}: digest differs")
            source_images[images_path.name] = image_sha
            rows = load(images_path)
            require(len(rows) == 320, f"{images_path}: wrong number of per-image records")
            image_rows.extend({"epoch": epoch, **row} for row in rows)
            for policy, metric_key in (("live", "depth_live_validation"), ("ema", "ema_validation")):
                for stage, metrics in detail[metric_key].items():
                    selected = [row for row in rows if row["policy"] == policy and row["stage"] == stage]
                    ids = [(row["image_id"], row["gt"], row["density_group"]) for row in selected]
                    if cohort is None:
                        cohort = ids
                    require(ids == cohort and len({item[0] for item in ids}) == 40, f"{arm}: cohort differs")
                    for group, result in [("all", metrics), *metrics["density_groups"].items()]:
                        bucket = [row for row in selected if group in ("all", row["density_group"])]
                        verify_endpoint(bucket, result, f"{arm} E{epoch} {policy} {stage} {group}")
                        summary_rows.append({"epoch": epoch, "policy": policy, "stage": stage, "group": group,
                                             "images": result["images"], "gt": result["expected_heads"],
                                             "predicted": result["predicted_heads_on_labeled"], **result["count"],
                                             "local_nap": result["nap_local_v1"]["nap"],
                                             **{key: result[key] for key in ("local_tp", "local_fp", "local_fn")}})
            keys = ("epoch", "global_step", "optimizer_updates", "train_seconds", "epoch_seconds",
                    "peak_train_allocated_bytes", "peak_train_reserved_bytes", "loss", "hqr_total_final_loss",
                    "qp_total_final_loss", "crop_order_sha256", "image_order_sha256", "valid_crop_pixels")
            epoch_rows.append({key: detail[key] for key in keys} | {"learning_rates_sha256": lr_hash})
        for name in ("run_manifest.json", "checkpoint_index.json"):
            copyfile(case / name, target / name)
        compress(case / "history.json", target / "history.json.gz")
        # Preserve the original per-epoch JSON bytes as well as the convenient combined CSV.
        for epoch in range(1, 41):
            source = case / "images" / f"{epoch:02}.json"
            destination = target / "raw_images"
            destination.mkdir(exist_ok=True)
            compress(source, destination / f"{source.name}.gz")
        table(target / "per_image.csv", image_rows)
        table(target / "validation_metrics.csv", summary_rows)
        table(target / "training_epochs.csv", epoch_rows)
        ends = [row for row in summary_rows if (row["policy"], row["stage"], row["group"]) == ("ema", "final", "all")]
        evidence[arm] = {
            "checkpoint": {"path": str(checkpoint), "sha256": checkpoint_sha, "bytes": checkpoint.stat().st_size},
            "raw_history_sha256": sha(case / "history.json"), "original_image_json_sha256": source_images,
            "e40": ends[-1], "e36_40_mean": {key: mean(row[key] for row in ends[-5:]) for key in columns_to_average},
            "epoch_wall_seconds_sum": sum(row["epoch_seconds"] for row in epoch_rows),
            "peak_train_allocated_bytes": max(row["peak_train_allocated_bytes"] for row in epoch_rows),
            "peak_train_reserved_bytes": max(row["peak_train_reserved_bytes"] for row in epoch_rows),
            "per_image_rows": len(image_rows), "frozen_trajectory_verified": True}
    started = datetime.fromisoformat((run / "started_at.txt").read_text().strip())
    ended = datetime.fromisoformat((run / "ended_at.txt").read_text().strip())
    result = {"status": "COMPLETE / READY_FOR_REVIEW", "run_root": str(run), "binding": binding,
              "started_at": started.isoformat(), "ended_at": ended.isoformat(),
              "wall_seconds": (ended - started).total_seconds(), "official_test_used": False,
              "raw_training_log_sha256": sha(run / "training.log"), "cohort_images": len(cohort),
              "cohort_gt": sum(item[1] for item in cohort), "arms": evidence,
              "files": {path.relative_to(output).as_posix(): {"sha256": sha(path), "bytes": path.stat().st_size}
                        for path in sorted(output.rglob("*")) if path.is_file()}}
    (output / "evidence.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, default=Path("reports/LC-013A/freeze.json"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive(args.run, args.freeze, args.output)
