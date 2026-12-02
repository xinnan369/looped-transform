"""Audit and score the frozen LC-009G native predictions on CPU."""

import argparse
import csv
import hashlib
import io
import json
import platform
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
import scipy

from loopcrowd.calibration import COUNT_CUTOFF, DENSITY_GROUPS, count_match_metrics, summarize_counts


BASE = "f9a3d66ac06be70203f1cbd1318abc16b06120bd"
EXECUTION = "2b08db16d1860fccf23d2f3972b77d1059e55004"
ARMS = ("QPR", "Unshared")
EPOCHS = (40, 160)
LEVELS = range(4)
GROUPS = ("all", *DENSITY_GROUPS)
SEED = DRAWS = 2000
ATOL = 1e-12


def require(condition, message):
    if not condition:
        raise ValueError(message)


def signature(data):
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def checked_bytes(path, expected):
    data = path.read_bytes()
    require(signature(data) == expected, f"{path}: byte count or SHA-256 mismatch")
    return data


def grid_counts(points, dimensions, level):
    """Bin native x/y points with identical half-open cells on both axes."""
    side = 2**level
    width, height = dimensions
    require(width > 0 and height > 0, "invalid image dimensions")
    require(points.ndim == 2 and points.shape[1] == 2 and np.isfinite(points).all()
            and ((points >= 0) & (points <= dimensions)).all(), "invalid native coordinates")
    x_edges = np.arange(1, side, dtype=float) * width / side
    y_edges = np.arange(1, side, dtype=float) * height / side
    x = np.searchsorted(x_edges, points[:, 0], side="right")
    y = np.searchsorted(y_edges, points[:, 1], side="right")
    return np.bincount(y * side + x, minlength=side**2)


def count_view(candidates, owned, cutoff):
    owned_candidates = candidates[owned]
    return owned_candidates[owned_candidates[:, 2] > cutoff]


def game_errors(points, predictions, dimensions):
    return [int(np.abs(grid_counts(points, dimensions, level)
                       - grid_counts(predictions, dimensions, level)).sum()) for level in LEVELS]


def read_native(path, item, annotation):
    data = checked_bytes(path, {key: item[key] for key in ("bytes", "sha256")})
    try:
        with np.load(io.BytesIO(data), allow_pickle=False) as raw:
            points, bounds, candidates, owned = (
                raw[key] for key in ("points", "tile_bounds", "final_xy_score", "final_owned")
            )
        require(points.shape == (item["gt"], 2) and np.array_equal(points, annotation["points"]),
                "GT shape or native coordinates differ from frozen manifest")
        require(bounds.shape == (item["tiles"], 4) and len(bounds) > 0
                and np.isfinite(bounds).all() and (bounds == np.floor(bounds)).all()
                and (bounds >= 0).all() and (bounds[:, :2].min(axis=0) == 0).all()
                and (bounds[:, 2:] > bounds[:, :2]).all(), "invalid native tile bounds")
        dimensions = tuple(map(int, bounds[:, 2:].max(axis=0)))
        require(dimensions == (annotation["image_width"], annotation["image_height"]),
                f"derived image dimensions {dimensions} differ from frozen manifest")
        require(candidates.ndim == 2 and candidates.shape[1] == 3 and np.isfinite(candidates).all()
                and ((candidates[:, 2] >= 0) & (candidates[:, 2] <= 1)).all()
                and owned.dtype == np.bool_ and owned.shape == (len(candidates),),
                "invalid candidate or ownership arrays")
        for xy in (points, candidates[:, :2]):
            require(((xy >= 0) & (xy <= dimensions)).all(), "native coordinates outside image bounds")
        return points, candidates, owned, dimensions
    except (BadZipFile, ValueError, KeyError) as error:
        raise ValueError(f"{path}: {error}") from error


def endpoint_rows(data):
    return [row for row in csv.DictReader(io.StringIO(data.decode()))
            if row["policy"] == "ema" and row["stage"] == "final" and int(row["epoch"]) in EPOCHS]


def load_endpoints(archive, run_root, manifest_override):
    index_path = archive / "index.json"
    index_data = index_path.read_bytes()
    index = json.loads(index_data)
    freeze_path = archive.parent / "freeze_manifest.json"
    freeze_data = freeze_path.read_bytes()
    freeze = json.loads(freeze_data)
    require(index["execution_commit"] == freeze["execution_commit"] == EXECUTION,
            f"{index_path}: wrong execution commit")
    provenance = {"archive_index": signature(index_data), "archive_freeze": signature(freeze_data),
                  "archive_inputs": {}, "native_ledgers": []}

    def archived(name):
        expected = index["files"][name]
        path = archive / name
        require(expected["sha256"] == freeze["files"][f"reports/LC-009G/training_results/{name}"],
                f"{path}: archive index and freeze manifest disagree")
        result = checked_bytes(path, expected)
        provenance["archive_inputs"][name] = expected
        return result

    results = {}
    cohort = None
    for arm in ARMS:
        run = json.loads(archived(f"{arm}/run_manifest.json"))
        cutoff = run["config"]["count_threshold"]
        require(run["git_commit"] == EXECUTION and run["seed"] == 43
                and cutoff == COUNT_CUTOFF == 0.30, f"{arm}: unexpected run identity or count threshold")
        manifest_path = manifest_override or Path(run["data"]["manifest"])
        manifest_data = manifest_path.read_bytes()
        manifest_hash = signature(manifest_data)
        require(manifest_hash["sha256"] == run["data"]["sha256"], f"{manifest_path}: manifest SHA-256 mismatch")
        manifest_rows = [json.loads(line) for line in manifest_data.splitlines()]
        val = [row for row in manifest_rows if row["split"] == "val"]
        annotations = {row["image_id"]: row for row in val}
        require(len(val) == len(annotations) == run["data"]["validation_images"] == 40,
                f"{manifest_path}: invalid frozen validation cohort")
        provenance["data_manifest"] = {"path": str(manifest_path), **manifest_hash}
        image_rows = endpoint_rows(archived(f"{arm}/images.csv"))
        metric_rows = endpoint_rows(archived(f"{arm}/metrics.csv"))
        for epoch in EPOCHS:
            tag = f"{arm} E{epoch}"
            directory = run_root / arm / "run" / "train" / f"paired_e{epoch}_ema"
            seal_data = archived(f"{arm}/e{epoch}_seal.json")
            native_index = archived(f"{arm}/e{epoch}_native_index.jsonl")
            seal = json.loads(seal_data)
            items = [json.loads(line) for line in native_index.splitlines()]
            keys = [(item["image_id"], item["gt"], item["density_group"]) for item in items]
            ids = [key[0] for key in keys]
            require(seal["policy"] == "ema" and seal["status"] == "complete"
                    and seal["epoch"] == epoch and seal["ema_step"] == epoch * 45
                    and seal["code_commit"] == EXECUTION and seal["manifest_sha256"] == manifest_hash["sha256"]
                    and seal["config_sha256"] == run["config_sha256"]
                    and seal["image_index"] == signature(native_index)
                    and len(items) == seal["collected_images"] == 40
                    and ids == seal["ordered_image_ids"] and len(set(ids)) == 40
                    and set(ids) == set(annotations)
                    and all(group in DENSITY_GROUPS for _, _, group in keys),
                    f"{directory}: invalid frozen index or seal")
            if cohort is None:
                cohort = keys
            require(keys == cohort, f"{directory}: ordered IDs, GT counts or density groups differ")
            frozen_images = [row for row in image_rows if int(row["epoch"]) == epoch]
            require([(row["image_id"], int(row["gt"]), row["density_group"]) for row in frozen_images] == keys,
                    f"{tag}: archived per-image cohort differs")
            rows = []
            for i, (item, frozen) in enumerate(zip(items, frozen_images, strict=True)):
                require(item["path"] == f"{i:02}.npz", f"{directory}: unexpected index path {item['path']}")
                path = directory / item["path"]
                points, candidates, owned, dimensions = read_native(path, item, annotations[item["image_id"]])
                active = count_view(candidates, owned, cutoff)
                matches, = count_match_metrics(points, active, (cutoff,))
                games = game_errors(points, active[:, :2], dimensions)
                require(all(value == int(frozen[key]) for key, value in matches.items())
                        and games[0] == matches["abs_count_error"] and len(active) == matches["predicted"],
                        f"{path}: original per-image count evaluation or GAME(0) parity failed")
                rows.append({"arm": arm, "epoch": epoch, "image_id": item["image_id"],
                             "density_group": item["density_group"], "gt": item["gt"],
                             "predicted": len(active), "width": dimensions[0], "height": dimensions[1],
                             **{f"game{level}": games[level] for level in LEVELS}, "matches": matches})
            for group in GROUPS:
                bucket = [row for row in rows if group in ("all", row["density_group"])]
                expected = [row for row in metric_rows
                            if int(row["epoch"]) == epoch and row["density_group"] == group]
                require(len(expected) == 1, f"{tag} {group}: ambiguous archived endpoint")
                metrics = summarize_counts(bucket, "matches")
                require(all(metrics[key] == int(expected[0][key]) for key in ("images", "gt", "predicted"))
                        and np.isclose(metrics["mae"], float(expected[0]["mae"]), rtol=0, atol=ATOL)
                        and np.isclose(metrics["mae"], np.mean([row["game0"] for row in bucket]),
                                       rtol=0, atol=ATOL),
                        f"{tag} {group}: archived endpoint totals or GAME(0)=MAE parity failed")
            provenance["native_ledgers"].append({"arm": arm, "epoch": epoch, "directory": str(directory),
                                                  "seal": signature(seal_data), "files": items})
            results[arm, epoch] = rows
    return results, provenance


def compare(results):
    metrics, intervals = [], []
    for epoch in EPOCHS:
        for group in GROUPS:
            buckets = [[row for row in results[arm, epoch] if group in ("all", row["density_group"])]
                       for arm in ARMS]
            qpr, unshared = (np.asarray([[row[f"game{level}"] for level in LEVELS] for row in bucket])
                             for bucket in buckets)
            diffs = qpr - unshared
            # Same RNG and percentile procedure as archive_lc008d, with mean per-image errors.
            indices = np.random.default_rng(SEED).integers(len(diffs), size=(DRAWS, len(diffs)))
            limits = np.quantile(diffs[indices].mean(axis=1), (.025, .5, .975), axis=0)
            for level in LEVELS:
                point = {"epoch": epoch, "density_group": group, "images": len(diffs), "level": level,
                         "qpr": qpr[:, level].mean(), "unshared": unshared[:, level].mean(),
                         "qpr_minus_unshared": diffs[:, level].mean()}
                metrics.append(point)
                intervals.append(point | dict(zip(("q025", "median", "q975"), limits[:, level], strict=True))
                                 | {"qpr_lower": int((diffs[:, level] < 0).sum()),
                                    "equal": int((diffs[:, level] == 0).sum()),
                                    "qpr_higher": int((diffs[:, level] > 0).sum()),
                                    "draws": DRAWS, "seed": SEED})
    return metrics, intervals


def write_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path("reports/LC-009G/training_results"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Alternate local path for the same hashed manifest")
    parser.add_argument("--output", type=Path, required=True, help="A new directory for derived outputs")
    args = parser.parse_args()
    try:
        results, provenance = load_endpoints(args.archive, args.run_root, args.manifest)
        metrics, intervals = compare(results)
        args.output.mkdir(parents=True, exist_ok=False)
        images = [{key: value for key, value in row.items() if key != "matches"}
                  for rows in results.values() for row in rows]
        write_csv(args.output / "game_per_image.csv", images)
        write_csv(args.output / "game_metrics.csv", metrics)
        write_csv(args.output / "paired_bootstrap.csv", intervals)
        write_json(args.output / "evidence.json", {
            "status": "COMPLETE / STOP", "base_commit": BASE, "execution_commit": EXECUTION,
            "runtime": {"device": "CPU", "python": platform.python_version(),
                        "numpy": np.__version__, "scipy": scipy.__version__, "downloads": 0},
            "protocol": {"policy": "ema", "stage": "final", "count_threshold": COUNT_CUTOFF,
                         "grid_levels": list(LEVELS), "ownership": "saved final_owned",
                         "bootstrap": {"seed": SEED, "draws": DRAWS, "unit": "paired validation image",
                                       "confidence": .95, "method": "percentile"},
                         "absolute_mae_tolerance": ATOL},
            "integrity": {"verified_npz_files": len(images), "ordered_validation_images": len(results["QPR", 40]),
                          "per_image_count_and_match_parity": "pass", "endpoint_count_and_game0_mae_parity": "pass"},
            **provenance,
        })
        names = ("game_per_image.csv", "game_metrics.csv", "paired_bootstrap.csv", "evidence.json")
        write_json(args.output / "index.json", {
            "status": "COMPLETE / STOP", "base_commit": BASE, "execution_commit": EXECUTION,
            "ordered_validation_images": 40, "image_rows": len(images), "metric_rows": len(metrics),
            "bootstrap_rows": len(intervals), "source_npz_hash_manifest": "evidence.json",
            "files": {name: signature((args.output / name).read_bytes()) for name in names},
        })
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"BLOCKED / STOP: {error}\n")


if __name__ == "__main__":
    main()
