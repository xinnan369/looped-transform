"""Verify all six official ledgers and compute fixed paired SHB comparisons on CPU."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from loopcrowd.benchmark import image_metrics
from loopcrowd.calibration import count_match_metrics
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc012a_loopcrowd import summarize, test_records
from scripts.lc008a2_metrics import bootstrap_ap
from scripts.prepare_lc014a import need
from scripts.run_lc015b import ALL, FRESH_VIEWS, REUSED, REUSE_ROOT, read


METRICS = ("official_mae", "official_rmse", "cleaned_mae", "cleaned_rmse",
           "game0", "game1", "game2", "game3", "local_nap")
GROUPS = ("all", "low", "mid", "high")
CONTRASTS = tuple(zip(ALL[1:5], ALL[:4], strict=True)) + tuple((arm, "U") for arm in ALL[:5])


def ledger(name, source, target, cohort, registry, *, native=None, reused=None, count_cutoff=.30, expected_images=316):
    items = [json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()]
    need(len(items) == len(cohort) == expected_images, f"{name}: incomplete official ledger")
    source_csv = {}
    for policy in ("official", "cleaned"):
        with (source / f"{policy}_per_image.csv").open(newline="") as stream:
            source_csv[policy] = list(csv.DictReader(stream))
    if target is not None:
        target.mkdir()
        candidates_out = target / "native"
        candidates_out.mkdir()
    rows, ranks = [], []
    for i, (entry, (record, original)) in enumerate(zip(items, cohort, strict=True), 1):
        path = (native or source) / f"{i:03}.npz"
        need(entry["image_id"] == record.image_id and entry["file"] == path.name
             and evidence_ref(path) == {key: entry[key] for key in ("sha256", "bytes")},
             f"{name} {record.image_id}: sealed prediction differs")
        if target is not None:
            copyfile(path, candidates_out / path.name)
        with np.load(path, allow_pickle=False) as saved:
            xy, own = (saved[key] for key in ("final_xy_score", "final_owned"))
            need(np.array_equal(saved["cleaned_gt"], record.points) and np.array_equal(saved["original_gt"], original)
                 and xy.shape == (len(own), 3) and own.dtype == np.bool_
                 and np.isfinite(xy).all() and (xy[:, 2] > .05).all(), f"{path}: invalid candidate data")
            active = xy[own & (xy[:, 2] > count_cutoff)]
            dimensions = (record.image_width, record.image_height)
            clean = image_metrics(record.points, *dimensions, predictions=active[:, :2])
            raw = image_metrics(original, *dimensions, predictions=active[:, :2], allow_ungriddable_gt=True)
            match, = count_match_metrics(np.asarray(record.points), active, (count_cutoff,))
            order, assignments = image_matches(record.points, xy, NAP_THRESHOLDS)
        for policy, values in (("official", raw), ("cleaned", clean)):
            prior = source_csv[policy][i - 1]
            need(prior["image_id"] == record.image_id and all(
                prior[key] == "" if value is None else float(prior[key]) == value
                for key, value in values.items()), f"{path}: {policy} result differs from source")
        rows.append({"image_id": record.image_id, "group": source_csv["cleaned"][i - 1]["density_group"],
                     "official_gt": raw["gt"], **clean, **match})
        ranks.append(SimpleNamespace(scores=xy[order, 2], matched=assignments >= 0, gt=clean["gt"]))
    if target is not None:
        for path in source.iterdir():
            if path.suffix in (".json", ".jsonl", ".csv") and path.name not in (
                "recomputed_per_image.csv", "source.json"
            ):
                copyfile(path, target / path.name)
        table(target / "recomputed_per_image.csv", rows)
        write_json(target / "source.json", {"checkpoint": registry[name], "prediction_source": str(source),
                   "reused": name in REUSED if reused is None else reused,
                   "index_sha256": file_sha(source / "predictions.jsonl")})
    return rows, ranks


def measured(data, models, output, *, arms=ALL, contrasts=None, write_internal=True, all_readout_column=False,
             count_details=False):
    effects = contrasts if contrasts is not None else {
        f"{left}-{right}": {left: 1, right: -1} for left, right in CONTRASTS}
    readout_key = "nominal_dense_all_readout_flops_512" if all_readout_column else "nominal_dense_four_readout_flops_512"
    metric_names = METRICS + (("official_bias",) if count_details else ())
    metrics, changes = [], []
    for group in GROUPS:
        aligned = None
        draws = {}
        for arm in arms:
            rows, ranks = data[arm]
            selected = [i for i, row in enumerate(rows) if group in ("all", row["group"])]
            bucket = [rows[i] for i in selected]
            ids = [(row["image_id"], row["gt"], row["official_gt"], row["group"]) for row in bucket]
            if aligned is None:
                aligned = ids
            need(ids == aligned and len(ids) > 0, "paired official cohort differs")
            n = len(selected)
            samples = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
            pred = np.asarray([row["predicted"] for row in bucket])[samples]
            raw = pred - np.asarray([row["official_gt"] for row in bucket])[samples]
            clean = pred - np.asarray([row["gt"] for row in bucket])[samples]
            ap = bootstrap_ap([ranks[i] for i in selected], samples)[:, -1]
            draws[arm] = np.column_stack((np.abs(raw).mean(axis=1), np.sqrt((raw**2).mean(axis=1)),
                np.abs(clean).mean(axis=1), np.sqrt((clean**2).mean(axis=1)),
                *[np.asarray([row[f"game{i}"] for row in bucket])[samples].mean(axis=1) for i in range(4)], ap))
            if count_details:
                draws[arm] = np.column_stack((draws[arm], raw.mean(axis=1)))
            need(draws[arm][0, 2] == draws[arm][0, 4], "GAME(0) and MAE differ")
            values = {key: float(value) for key, value in zip(metric_names, draws[arm][0], strict=True)}
            metrics.append({"model": arm, "group": group, "images": n, "official_gt": sum(row["official_gt"] for row in bucket),
                "cleaned_gt": sum(row["gt"] for row in bucket), "parameters": models[arm]["parameters"],
                "nominal_dense_final_only_flops_512": models[arm]["dense_final_only"],
                readout_key: models[arm]["dense_four_readout"],
                **values, "official_bias": float(raw[0].mean()), "cleaned_bias": float(clean[0].mean()),
                **({"official_mse": float((raw[0]**2).mean()), "predicted_heads": int(pred[0].sum()),
                    "undercount_images": int((raw[0] < 0).sum()), "overcount_images": int((raw[0] > 0).sum()),
                    "exact_count_images": int((raw[0] == 0).sum())} if count_details else {}),
                **{k: sum(row[k] for row in bucket) for k in ("local_tp", "local_fp", "local_fn")}})
        for effect, weights in effects.items():
            delta = sum(weight * draws[arm] for arm, weight in weights.items())
            reference = next((draws[arm][0] for arm, weight in weights.items() if weight == -1), None)
            if len(weights) != 2:
                reference = None
            intervals = np.quantile(delta[1:], (.025, .975), axis=0)
            for i, metric in enumerate(metric_names):
                changes.append({"group": group, "images": len(aligned), "contrast": effect,
                                "metric": metric, "estimate": float(delta[0, i]),
                                "relative_percent": float(100 * delta[0, i] / reference[i])
                                if reference is not None and reference[i] else None,
                                "q025": float(intervals[0, i]), "q975": float(intervals[1, i]),
                                "draws": 2000, "seed": 2000})
    table(output / "official_metrics.csv", metrics)
    table(output / "paired_bootstrap.csv", changes)
    if write_internal:
        table(output / "internal_e40_e36_40.csv", [{"model": arm, "e40_mae": row["internal_e40"]["count"]["mae"],
            "e40_rmse": row["internal_e40"]["count"]["rmse"], "e40_local_nap": row["internal_e40"]["nap_local_v1"]["nap"],
            **{f"e36_40_{key}": value for key, value in row["internal_e36_40"].items()}}
            for arm in arms for row in (models[arm],)])
    return {row["model"]: row for row in metrics if row["group"] == "all"}


def screening(rows):
    def error_vector(row):
        return row["official_mae"], row["official_rmse"], -row["local_nap"]

    def dominates(a, b):
        pairs = list(zip(error_vector(rows[a]), error_vector(rows[b]), strict=True))
        return all(x <= y for x, y in pairs) and any(x < y for x, y in pairs)

    prefixes = FRESH_VIEWS + ("M4",)
    frontier = [a for a in prefixes if not any(dominates(b, a) for b in prefixes if b != a)]
    beats_u = [a for a in prefixes if all(x < y for x, y in
               zip(error_vector(rows[a]), error_vector(rows["U"]), strict=True))]
    qualified = [arm for i, arm in enumerate(prefixes) if arm in frontier and all(
        error_vector(rows[arm])[j] < error_vector(rows[earlier])[j]
        for earlier in prefixes[:i] for j in (0, 1)
    ) and all(rows[arm]["local_nap"] >= rows[earlier]["local_nap"] for earlier in prefixes[:i])]
    choice = min(qualified or frontier, key=lambda arm: (rows[arm]["official_mae"], rows[arm]["official_rmse"],
                                                         rows[arm]["parameters"], prefixes.index(arm)))
    return {"pareto_prefixes": frontier, "prefixes_beating_U_all_three": beats_u, "review_candidate": choice,
            "rationale": "Prioritize Pareto prefixes that lower both count errors and preserve AP versus all simpler prefixes; "
                         "within that set (or if a trade-off is unavoidable), order by MAE, RMSE, and parameters. "
                         "Point estimates propose a fixed architecture for owner review; no automatic promotion.",
            "scope": "descriptive SHB model-selection benchmark, not confirmatory"}


def archive(run, manifest, archive_dir):
    archive_dir.mkdir()
    for name in ("exit.status", "started_at.txt", "ended_at.txt"):
        copyfile(run / name, archive_dir / name)
    save_gzip(run / "execution.log", archive_dir / "execution.log.gz")
    output = run / "results"
    for name in ("progress.json", "official_binding.json"):
        if (output / name).is_file():
            copyfile(output / name, archive_dir / name)
    m0 = output / "M0_train"
    if m0.is_dir():
        training = archive_dir / "M0_train"
        training.mkdir()
        for path in sorted(m0.rglob("*")):
            if path.is_file():
                destination = training / path.relative_to(m0)
                destination.parent.mkdir(parents=True, exist_ok=True)
                if path.suffix == ".pt":
                    write_json(destination.with_suffix(".sha256.json"), evidence_ref(path))
                elif path.name == "history.json":
                    save_gzip(path, destination.with_suffix(".json.gz"))
                else:
                    copyfile(path, destination)
    success = (run / "exit.status").read_text().strip() == "0"
    result, decision = {}, {}
    if success:
        registry = read(output / "official_binding.json")
        progress = read(output / "progress.json")
        need(registry["new_order"] == progress["new_sweeps"] == list(FRESH_VIEWS)
             and progress["new_images"] == 1264, "official sweep budget differs")
        cohort = test_records(manifest)
        result = measured({arm: ledger(arm, REUSE_ROOT / REUSED[arm] if arm in REUSED else output / "official" / arm,
                 archive_dir / arm, cohort, registry["models"]) for arm in ALL}, registry["models"], archive_dir)
        decision = screening(result)
    elif (output / "official").is_dir():
        from shutil import copytree
        copytree(output / "official", archive_dir / "partial_official")
    write_json(archive_dir / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "PARTIAL / STOP",
        "results": result, "decision": decision, "run_root": str(run),
        "files": {p.relative_to(archive_dir).as_posix(): evidence_ref(p)
                  for p in sorted(archive_dir.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", required=True, type=Path)
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    a = p.parse_args()
    archive(a.run, a.manifest, a.output)
