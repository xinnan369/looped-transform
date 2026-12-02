"""Seal completed or partial SHA development results strictly from saved artifacts."""

import argparse
import csv
import gzip
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from loopcrowd.benchmark import aggregate, image_metrics
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches
from scripts.lc008a2_metrics import bootstrap_ap
from scripts.prepare_lc014a import ARMS, EXPOSURE, need


GROUPS = ("all", "low", "mid", "high")
METRICS = ("mae", "rmse", "game0", "game1", "game2", "game3", "local_nap")
CONTRASTS = {"A-B": (1, -1, 0, 0), "C-D": (0, 0, 1, -1), "C-A": (-1, 0, 1, 0),
             "D-B": (0, -1, 0, 1), "(C-A)-(D-B)": (-1, 1, 1, -1)}


def read(path):
    return json.loads(path.read_text())


def table(path, rows):
    with path.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save_gzip(source, target):
    target.write_bytes(gzip.compress(source.read_bytes(), mtime=0))


def collect_arm(case, output, arm, frozen):
    output.mkdir()
    for name in ("run_manifest.json", "checkpoint_index.json", "history.json"):
        source = case / name
        if source.is_file():
            save_gzip(source, output / f"{name}.gz")
    if (case / "images").is_dir():
        per_epoch = output / "raw_epoch_images"
        per_epoch.mkdir()
        for source in sorted((case / "images").glob("*.json")):
            save_gzip(source, per_epoch / f"{source.name}.gz")
    checkpoint_files = {name: evidence_ref(case / name) for name in ("last.pt", "interrupted.pt")
                        if (case / name).is_file()}
    write_json(output / "checkpoint_hashes.json", checkpoint_files)
    if not (case / "run_manifest.json").is_file() or read(case / "run_manifest.json")["execution"] != "completed":
        return None
    manifest = read(case / "run_manifest.json")
    history = read(case / "history.json")
    idx = read(case / "checkpoint_index.json")
    need(len(history) == len(idx) == 40 and manifest["global_step"] == 5400
         and manifest["config_sha256"] == frozen["arm"][arm]["config_sha256"]
         and manifest["data"]["sha256"] == frozen["manifest_sha256"]
         and manifest["initial_state_sha256"] == frozen["arm"][arm]["initial_sha256"],
         f"{arm}: frozen training provenance differs")
    summary, final_rows, ranks = [], [], []
    for epoch, (item, refs, augmentation) in enumerate(zip(history, frozen["exposure"], frozen["augmentation"],
                                                          strict=True), 1):
        need((item["epoch"], item["optimizer_updates"], item["ema_step"], item["amp_skipped_updates"])
             == (epoch, 135, epoch * 135, 0) and idx[epoch - 1]["step"] == epoch * 135
             and all(item[key] == refs[key] for key in ("crop_order_sha256", *EXPOSURE))
             and json_digest(item["learning_rates"]) == refs["learning_rates_sha256"]
             and (all(item[key] == value for key, value in augmentation.items()) if arm in "CD"
                  else not any(key in item for key in augmentation)), f"{arm}: invalid E{epoch} trajectory")
        need(file_sha(case / "images" / f"{epoch:02}.json") == item["image_metrics_sha256"],
             f"{arm}: archive image source mismatch at E{epoch}")
        values = item["ema_validation"]["final"]
        summary.append({"arm": arm, "epoch": epoch, **values["count"], "local_nap": values["nap_local_v1"]["nap"],
                        "train_loss": item["loss"], "train_final_loss": item["final_loss"],
                        "epoch_seconds": item["epoch_seconds"], "train_seconds": item["train_seconds"],
                        "peak_allocated": item["peak_train_allocated_bytes"],
                        "peak_reserved": item["peak_train_reserved_bytes"],
                        "augmented_crops": item.get("photometric_applied", 0)})
    table(output / "epoch_metrics.csv", summary)
    native = case / "sha_e40_ema"
    copied = output / "native_e40"
    copied.mkdir()
    seal = read(native / "progress.json")
    index_path = native / "images.jsonl"
    items = [json.loads(line) for line in index_path.read_text().splitlines()]
    need((seal["epoch"], seal["ema_step"], seal["status"], seal["policy"], len(items)) == (40, 5400, "complete", "ema", 30)
         and seal["code_commit"] == manifest["git_commit"] and seal["config_sha256"] == manifest["config_sha256"]
         and seal["manifest_sha256"] == frozen["manifest_sha256"]
         and seal["image_index"] == evidence_ref(index_path) == history[-1]["sha_native_ledger_index"]
         and seal["checkpoint"] == checkpoint_files["last.pt"]
         and seal["checkpoint"]["sha256"] == idx[-1]["sha256"] == manifest["checkpoints"]["last.pt"]["sha256"]
         and [item["image_id"] for item in items] == frozen["development"]["val"]["ids"],
         f"{arm}: incomplete or different E40 native seal")
    for name in ("progress.json", "images.jsonl"):
        copyfile(native / name, copied / name)
    archived = {row["image_id"]: row for row in read(case / "images/40.json")
                if (row["policy"], row["stage"]) == ("ema", "final")}
    for sequence, item in enumerate(items):
        name = f"{sequence:02}.npz"
        path = native / name
        need(item["path"] == name and evidence_ref(path) == {key: item[key] for key in ("sha256", "bytes")},
             f"{path}: native byte hash differs")
        copyfile(path, copied / name)
        with np.load(path, allow_pickle=False) as data:
            xy, gt, owned, tiles = (data[key] for key in ("final_xy_score", "points", "final_owned", "tile_bounds"))
            shape = tuple(int(value) for value in tiles[:, 2:].max(axis=0))
            need(len(gt) == item["gt"] and xy.shape == (len(owned), 3) and owned.dtype == np.bool_
                 and np.isfinite(xy).all() and (xy[:, 2] > .05).all(), f"{path}: invalid candidate schema")
            active = xy[owned & (xy[:, 2] > .30), :2]
            counts = image_metrics(gt, *shape, predictions=active)
            order, matches = image_matches(gt, xy, NAP_THRESHOLDS)
        original = archived[item["image_id"]]
        need((counts["predicted"], counts["gt"], item["density_group"]) ==
             (original["predicted"], original["gt"], original["density_group"]), f"{path}: count parity failed")
        final_rows.append({"image_id": item["image_id"], "density_group": item["density_group"],
                           **counts, "count_bias": counts["predicted"] - counts["gt"],
                           **{key: original[key] for key in ("local_tp", "local_fp", "local_fn")}})
        ranks.append(SimpleNamespace(scores=xy[order, 2], matched=matches >= 0, gt=len(gt)))
    table(output / "e40_per_image.csv", final_rows)
    return summary, final_rows, ranks


def compare(all_arms, output):
    pooled_rows, differences = [], []
    for group in GROUPS:
        shared = [row for row in all_arms["A"][1] if group in ("all", row["density_group"])]
        identity = [(row["image_id"], row["density_group"], row["gt"]) for row in shared]
        n = len(identity)
        if not n:
            continue
        rng = np.random.default_rng(2000)
        samples = np.vstack((np.arange(n), rng.integers(n, size=(2000, n))))
        all_draws = []
        for arm in ARMS:
            epochs, rows, ranks = all_arms[arm]
            selected = [i for i, row in enumerate(rows) if group in ("all", row["density_group"])]
            bucket = [rows[i] for i in selected]
            need([(r["image_id"], r["density_group"], r["gt"]) for r in bucket] == identity, "paired cohort differs")
            scores = aggregate(bucket)
            ap = bootstrap_ap([ranks[i] for i in selected], samples)[:, -1]
            error = np.asarray([r["count_bias"] for r in bucket])[samples]
            draws = np.column_stack((np.abs(error).mean(axis=1), np.sqrt((error**2).mean(axis=1)),
                *[np.asarray([r[f"game{level}"] for r in bucket])[samples].mean(axis=1) for level in range(4)], ap))
            if group == "all":
                np.testing.assert_allclose(draws[0, [0, 1, -1]],
                    [epochs[-1][key] for key in ("mae", "rmse", "local_nap")], rtol=0, atol=1e-12)
            all_draws.append(draws)
            pooled_rows.append({"arm": arm, "density_group": group, **scores, "local_nap": float(ap[0]),
                "count_bias_mean": float(error[0].mean()),
                **{key: sum(r[key] for r in bucket) for key in ("local_tp", "local_fp", "local_fn")}})
        for contrast, coefficients in CONTRASTS.items():
            draws = np.einsum("a,abm->bm", coefficients, np.asarray(all_draws))
            intervals = np.quantile(draws[1:], (.025, .975), axis=0)
            for index, metric in enumerate(METRICS):
                differences.append({"density_group": group, "images": n, "contrast": contrast, "metric": metric,
                    "estimate": float(draws[0, index]), "q025": float(intervals[0, index]),
                    "q975": float(intervals[1, index]), "draws": 2000, "seed": 2000})
    table(output / "e40_metrics.csv", pooled_rows)
    table(output / "paired_bootstrap.csv", differences)
    table(output / "e36_40_means.csv", [{"arm": arm, **{
        key: np.mean([row[key] for row in all_arms[arm][0][-5:]])
        for key in ("mae", "rmse", "local_nap", "train_loss", "train_final_loss")}} for arm in ARMS])
    ends = {row["arm"]: row for row in pooled_rows if row["density_group"] == "all"}
    a, c, d = (ends[arm] for arm in "ACD")
    checks = {"C_improves_on_A": c["mae"] < a["mae"] and c["rmse"] < a["rmse"] and c["local_nap"] >= a["local_nap"],
              "C_beats_D": c["mae"] < d["mae"] and c["rmse"] < d["rmse"] and c["local_nap"] > d["local_nap"]}
    return {"point_estimates": ends, "checks": checks, "promising": all(checks.values())}


def archive(run, output, freeze):
    frozen = read(freeze)
    output.mkdir(parents=True, exist_ok=False)
    if (run / "training.log").is_file():
        save_gzip(run / "training.log", output / "training.log.gz")
    for name in ("started_at.txt", "ended_at.txt", "exit.status"):
        if (run / name).is_file():
            copyfile(run / name, output / name)
    results = run / "results"
    for name in ("progress.json", "binding.json"):
        if (results / name).is_file():
            copyfile(results / name, output / name)
    all_arms = {arm: collect_arm(results / arm, output / arm, arm, frozen) for arm in ARMS
                if (results / arm).is_dir()}
    complete = list(all_arms) == list(ARMS) and all(all_arms.values())
    complete = complete and (run / "exit.status").read_text().strip() == "0"
    decision = compare(all_arms, output) if complete else {}
    write_json(output / "evidence.json", {
        "status": "COMPLETE / READY_FOR_REVIEW" if complete else "PARTIAL / STOP",
        "decision": decision, "local_run": str(run), "freeze_sha256": file_sha(freeze),
        "files": {p.relative_to(output).as_posix(): evidence_ref(p) for p in output.rglob("*") if p.is_file()},
    })


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--freeze", type=Path, default=Path("reports/LC-014A/freeze.json"))
    a = p.parse_args()
    archive(a.run, a.output, a.freeze)
