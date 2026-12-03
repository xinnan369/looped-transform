"""Recompute factorial effects exclusively from the saved SHB development ledger."""

import argparse
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from loopcrowd.benchmark import aggregate, image_metrics
from loopcrowd.calibration import count_match_metrics, json_digest
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches
from scripts.archive_lc014a import GROUPS, METRICS, save_gzip, table
from scripts.lc008a2_metrics import bootstrap_ap
from scripts.prepare_lc014a import need
from scripts.run_lc015b import EXPOSURE, local_case, observed_trajectory, read
from scripts.run_lc016a import ARMS


ALL = ("A", *ARMS)
CONTRASTS = {"B-A": (-1, 1, 0, 0), "C-A": (-1, 0, 1, 0), "D-B": (0, -1, 0, 1),
             "D-C": (0, 0, -1, 1), "D-A": (-1, 0, 0, 1), "D-B-C+A": (1, -1, -1, 1),
             "marginal_remove_shift": (-.5, .5, -.5, .5),
             "marginal_remove_HQR": (-.5, -.5, .5, .5)}


def collect(arm, source, destination, frozen, binding):
    destination.mkdir()
    for name in ("run_manifest.json", "checkpoint_index.json", "history.json"):
        path = source / name
        if path.is_file():
            save_gzip(path, destination / f"{name}.gz")
    if (source / "images").is_dir():
        per_epoch = destination / "raw_epoch_images"
        per_epoch.mkdir()
        for path in sorted((source / "images").glob("*.json")):
            save_gzip(path, per_epoch / f"{path.name}.gz")
    attachments = {name: evidence_ref(source / name) for name in ("last.pt", "interrupted.pt")
                   if (source / name).is_file()}
    write_json(destination / "checkpoint_hashes.json", attachments)
    if not (source / "run_manifest.json").is_file() or read(source / "run_manifest.json")["execution"] != "completed":
        return None
    run = read(source / "run_manifest.json")
    epochs = read(source / "history.json")
    checkpoints = read(source / "checkpoint_index.json")
    need(len(epochs) == len(checkpoints) == 40 and run["global_step"] == 7200
         and run["config_sha256"] == frozen["plans"][arm]["config_sha256"]
         and run["data"]["sha256"] == frozen["manifest_sha256"]
         and run["initial_state_sha256"] == frozen["plans"][arm]["initial_sha256"]
         and run["git_commit"] == (frozen["historical_a"]["training_commit"] if arm == "A" else binding["revision"]),
         f"{arm}: frozen run provenance differs")
    late = observed_trajectory(source, frozen["exposure"])
    metrics = []
    for i, row in enumerate(epochs, 1):
        image_path = source / "images" / f"{i:02}.json"
        need(file_sha(image_path) == row["image_metrics_sha256"] and row["amp_skipped_updates"] == 0,
             f"{arm}: bad E{i} image ledger or update")
        val = row["ema_validation"]["final"]
        metrics.append({"epoch": i, **val["count"], "local_nap": val["nap_local_v1"]["nap"],
                        **{key: row.get(key) for key in ("loss", "final_loss", "qp_total_final_loss",
                                "qp_selected", "qp_inactive_crops", "qp_unique_gt", "train_seconds", "epoch_seconds",
                                "peak_train_allocated_bytes", "peak_train_reserved_bytes", *EXPOSURE)},
                        "learning_rates_sha256": json_digest(row["learning_rates"])})
    table(destination / "epoch_metrics.csv", metrics)
    native = Path(frozen["historical_a"]["native"]["path"]) if arm == "A" else source / "shb_e40_ema"
    if not (native / "progress.json").is_file() and arm == "A":
        return {"metrics": metrics, "late": late, "native": None}
    sealed = read(native / "progress.json")
    index = native / "images.jsonl"
    items = [json.loads(line) for line in index.read_text().splitlines()]
    ref = epochs[-1]["hqr_ledger_index" if arm == "A" else "factorial_native_ledger_index"]
    need((sealed["policy"], sealed["status"], sealed["epoch"], sealed["ema_step"], len(items))
         == ("ema", "complete", 40, 7200, 40)
         and sealed["code_commit"] == run["git_commit"] and sealed["config_sha256"] == run["config_sha256"]
         and sealed["manifest_sha256"] == frozen["manifest_sha256"]
         and sealed["image_index"] == ref == evidence_ref(index)
         and sealed["checkpoint"] == attachments["last.pt"]
         and sealed["checkpoint"]["sha256"] == checkpoints[-1]["sha256"]
         and [item["image_id"] for item in items] == frozen["ordered_validation"],
         f"{arm}: E40 seal differs")
    if arm == "A":
        need(evidence_ref(index) == frozen["historical_a"]["native"]["index"]
             and evidence_ref(native / "progress.json") == frozen["historical_a"]["native"]["seal"], "A archive differs")
    exported = destination / "native"
    exported.mkdir()
    for name in ("progress.json", "images.jsonl"):
        copyfile(native / name, exported / name)
    expected = {row["image_id"]: row for row in read(source / "images/40.json")
                if (row["policy"], row["stage"]) == ("ema", "final")}
    rows, ranks = [], []
    for index_no, item in enumerate(items):
        path = native / f"{index_no:02}.npz"
        need(path.name == item["path"] and evidence_ref(path) == {key: item[key] for key in ("sha256", "bytes")},
             f"{path}: native candidate digest differs")
        copyfile(path, exported / path.name)
        with np.load(path, allow_pickle=False) as arrays:
            points, xy, own, tiles = (arrays[key] for key in ("points", "final_xy_score", "final_owned", "tile_bounds"))
            need(len(points) == item["gt"] and xy.shape == (len(own), 3) and own.dtype == np.bool_
                 and np.isfinite(xy).all() and (xy[:, 2] > .05).all(), f"{path}: invalid native arrays")
            active = xy[own & (xy[:, 2] > .30)]
            dimensions = tuple(int(value) for value in tiles[:, 2:].max(axis=0))
            counts = image_metrics(points, *dimensions, predictions=active[:, :2])
            match, = count_match_metrics(points, active, (.30,))
            order, hit = image_matches(points, xy, NAP_THRESHOLDS)
        ref_row = expected[item["image_id"]]
        need(all(ref_row[key] == value for key, value in match.items())
             and ref_row["density_group"] == item["density_group"], f"{path}: E40 row parity mismatch")
        rows.append({"image_id": item["image_id"], "group": item["density_group"], **counts, **match})
        ranks.append(SimpleNamespace(scores=xy[order, 2], matched=hit >= 0, gt=len(points)))
    table(destination / "e40_per_image.csv", rows)
    return {"metrics": metrics, "late": late, "native": (rows, ranks)}


def compare(all_results, frozen, output):
    summaries, contrasts = [], []
    has_a = all_results["A"]["native"] is not None
    arms = ALL if has_a else ARMS
    for group in GROUPS:
        cohort, draws = None, {}
        for arm in arms:
            rows, ranks = all_results[arm]["native"]
            indices = [i for i, row in enumerate(rows) if group in ("all", row["group"])]
            bucket = [rows[i] for i in indices]
            keys = [(row["image_id"], row["gt"], row["group"]) for row in bucket]
            if cohort is None:
                cohort = keys
            need(keys == cohort and len(keys) > 0, "factorial paired cohort differs")
            n = len(keys)
            samples = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
            error = np.asarray([row["count_error"] for row in bucket])[samples]
            ap = bootstrap_ap([ranks[i] for i in indices], samples)[:, -1]
            draws[arm] = np.column_stack((np.abs(error).mean(axis=1), np.sqrt((error**2).mean(axis=1)),
                 *[np.asarray([row[f"game{k}"] for row in bucket])[samples].mean(axis=1) for k in range(4)], ap))
            if group == "all":
                expected = all_results[arm]["metrics"][-1]
                np.testing.assert_allclose(draws[arm][0, [0, 1, -1]],
                    [expected[key] for key in ("mae", "rmse", "local_nap")], rtol=0, atol=1e-12)
            summaries.append({"arm": arm, "group": group, **aggregate(bucket), "local_nap": float(ap[0]),
                              "count_bias": float(error[0].mean()), "parameters": frozen["plans"][arm]["parameters"],
                              "dense_final_only_flops_512": frozen["plans"][arm]["dense_final_only"],
                              "dense_four_readout_flops_512": frozen["plans"][arm]["dense_four_readout"],
                              **{k: sum(row[k] for row in bucket) for k in ("local_tp", "local_fp", "local_fn")}})
        for contrast, coefficients in CONTRASTS.items():
            required = [arm for arm, coeff in zip(ALL, coefficients, strict=True) if coeff]
            if any(arm not in draws for arm in required):
                continue
            values = sum(coeff * draws[arm] for arm, coeff in zip(ALL, coefficients, strict=True) if coeff)
            limits = np.quantile(values[1:], (.025, .975), axis=0)
            contrasts.extend({"group": group, "images": len(cohort), "contrast": contrast, "metric": metric,
                              "estimate": float(values[0, j]), "q025": float(limits[0, j]),
                              "q975": float(limits[1, j]), "draws": 2000, "seed": 2000}
                             for j, metric in enumerate(METRICS))
    table(output / "e40_metrics.csv", summaries)
    table(output / "paired_bootstrap.csv", contrasts)
    table(output / "e36_40_means.csv", [{"arm": arm, **all_results[arm]["late"]} for arm in ALL])
    results = {row["arm"]: row for row in summaries if row["group"] == "all"}
    if not has_a:
        results["A"] = all_results["A"]["metrics"][-1]
    score = lambda arm: (results[arm]["mae"], results[arm]["rmse"], -results[arm]["local_nap"])
    frontier = [arm for arm in ALL if not any(all(a <= b for a, b in zip(score(other), score(arm), strict=True))
                and score(other) != score(arm) for other in ALL)]
    improved = [arm for arm in ARMS if results[arm]["mae"] < results["A"]["mae"]
                and results[arm]["rmse"] < results["A"]["rmse"] and results[arm]["local_nap"] >= results["A"]["local_nap"]]
    return {"point_estimates": results, "historical_u": frozen["historical_u"],
            "pareto_arms": frontier, "improved_over_A": improved, "a_native_available": has_a,
            "disposition": "CANDIDATE / REVIEW" if improved else "MIXED_OR_FAIL / STOP"}


def archive(run, target, freeze):
    frozen = read(freeze)
    target.mkdir()
    for name in ("exit.status", "started_at.txt", "ended_at.txt"):
        copyfile(run / name, target / name)
    save_gzip(run / "training.log", target / "training.log.gz")
    results = run / "results"
    binding = {}
    for name in ("progress.json", "binding.json"):
        if (results / name).is_file():
            copyfile(results / name, target / name)
    if (results / "binding.json").is_file():
        binding = read(results / "binding.json")
        need(binding["freeze_sha256"] == file_sha(freeze) and binding["official_test_used"] is False
             and binding["order"] == list(ARMS), "run scope differs")
    collected = {arm: collect(arm, results / arm, target / arm, frozen, binding) for arm in ARMS
                 if (results / arm).is_dir()}
    complete = list(collected) == list(ARMS) and all(collected.values()) and (run / "exit.status").read_text().strip() == "0"
    decision = {}
    if complete:
        need(file_sha(local_case("M4") / "history.json") == frozen["historical_a_history_sha256"], "historical A history changed")
        collected["A"] = collect("A", local_case("M4"), target / "A", frozen, binding)
        decision = compare(collected, frozen, target)
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if complete else "PARTIAL / STOP",
        "binding": binding, "decision": decision, "local_run": str(run),
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--freeze", type=Path, default=Path("reports/LC-016A/freeze.json"))
    a = p.parse_args()
    archive(a.run, a.output, a.freeze)
