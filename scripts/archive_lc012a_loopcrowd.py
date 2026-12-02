"""Verify and package LC-012A results using saved predictions, without inference."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile

import numpy as np

from loopcrowd.benchmark import image_metrics
from scripts.audit_lc012a import sha
from scripts.eval_lc012a_loopcrowd import ARMS, require, summarize, test_records


def archive(run, manifest, output):
    require((run / "exit.status").read_text().strip() == "0", "evaluation did not exit successfully")
    root = run / "results"
    execution = json.loads((root / "execution.json").read_text())
    require(execution["commit"] == (run / "attempt.commit").read_text().strip()
            and execution["ordered_models"] == list(ARMS)
            and execution["downloads"] == execution["training_updates"] == 0, "unexpected execution provenance")
    cohort = test_records(manifest)
    for arm in ARMS:
        folder = root / arm
        entries = [json.loads(line) for line in (folder / "predictions.jsonl").read_text().splitlines()]
        require(len(list(folder.glob("*.npz"))) == len(entries) == len(cohort), f"{arm}: incomplete predictions")
        tables = {}
        for policy in ("official", "cleaned"):
            with (folder / f"{policy}_per_image.csv").open(newline="") as stream:
                tables[policy] = list(csv.DictReader(stream))
        recalculated = {policy: [] for policy in tables}
        for position, (index, (record, original)) in enumerate(zip(entries, cohort, strict=True)):
            path = folder / f"{position + 1:03}.npz"
            require(index["image_id"] == record.image_id and index["file"] == path.name
                    and path.stat().st_size == index["bytes"] and sha(path) == index["sha256"],
                    f"{path}: prediction hash or image ID differs")
            with np.load(path, allow_pickle=False) as saved:
                xy_score, owned = saved["final_xy_score"], saved["final_owned"]
                require(xy_score.ndim == 2 and xy_score.shape[1] == 3 and np.isfinite(xy_score).all()
                        and owned.dtype == np.bool_ and owned.shape == (len(xy_score),), f"{path}: invalid candidates")
                require(np.array_equal(saved["cleaned_gt"], record.points)
                        and np.array_equal(saved["original_gt"], original), f"{path}: annotation mismatch")
                active = xy_score[owned & (xy_score[:, 2] > .30), :2]
            for policy, points in (("official", original), ("cleaned", record.points)):
                row = tables[policy][position]
                metrics = image_metrics(points, record.image_width, record.image_height, predictions=active,
                                        allow_ungriddable_gt=policy == "official")
                require(row["image_id"] == record.image_id and all(
                    row[key] == "" if value is None else float(row[key]) == value
                    for key, value in metrics.items()), f"{path}: {policy} per-image metrics differ")
                recalculated[policy].append(metrics)
        for policy, computed in recalculated.items():
            with (folder / f"{policy}_metrics.json").open() as stream:
                reported = json.load(stream)["overall"]
            require(summarize(computed) == reported, f"{arm} {policy}: aggregate differs")
    output.mkdir(parents=True, exist_ok=False)
    for name in ("evaluation.log", "preflight.log", "exit.status", "attempt.commit"):
        copyfile(run / name, output / name)
    for name in ("cpu_preflight.json", "execution.json"):
        copyfile(root / name, output / name)
    for arm in ARMS:
        destination = output / arm
        destination.mkdir()
        for path in (root / arm).iterdir():
            if path.suffix in (".csv", ".json", ".jsonl"):
                copyfile(path, destination / path.name)
    evidence = {"local_run": str(run), "verified_prediction_files": len(ARMS) * len(cohort),
                "files": {path.relative_to(output).as_posix(): {"bytes": path.stat().st_size, "sha256": sha(path)}
                          for path in sorted(output.rglob("*")) if path.is_file()}}
    (output / "archive.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {evidence['verified_prediction_files']} native NPZ files and both label policies.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    archive(args.run, args.manifest, args.output)
