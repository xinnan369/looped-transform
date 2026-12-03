"""Recompute the frozen SHA benchmark and diagnose undercount from stored evidence."""

import argparse
import csv
import gzip
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from loopcrowd.accuracy_diagnosis import density, density_bin, near_ownership_seam
from loopcrowd.benchmark import image_metrics
from loopcrowd.calibration import json_digest
from loopcrowd.crops import crop_points
from loopcrowd.data import TrainingCrops
from loopcrowd.experiment import write_json
from loopcrowd.inference import tile_axis
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.metrics import NAP_THRESHOLDS, count_metrics, image_matches, point_spacing, pooled_point_nap
from loopcrowd.training import FULL_SHB_UPDATE_FIELDS, UpdateSchedule
from scripts.archive_lc014a import table
from scripts.archive_lc018a import geometry_hits
from scripts.eval_lc019a import FP_TYPES
from scripts.eval_lc022a import EVAL_FREEZE, verified_official
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc022a import ARMS, DERIVED, DEST, FREEZE, SOURCE, local_metadata


BASE = "02d3dc5a5e1cc4b993eab4545cb98f4a03929632"
OUT = Path("reports/LC-023A")
SCORES = (.05, .10, .20, .31, .40, .60, .80, 1.)
SPACING = (0., 4., 8., 16., 32., np.inf)
PERIODS = ((1, 10), (11, 20), (21, 30), (31, 40), (31, 35), (36, 40))
EXPECTED = {
    "B": (165.16483516483515, 245.85669908203943, .22364535465915608, 51120, 34192, 16928, 44670),
    "U": (147.9835164835165, 241.2368654968085, .22375366227287027, 54987, 36208, 18779, 42654),
}


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def inventory(root):
    evidence = read(root / "evidence.json")
    need(evidence["status"].startswith("COMPLETE"), f"incomplete archive {root}")
    for name, ref in evidence["files"].items():
        need(evidence_ref(root / name) == ref, f"archive mismatch {root / name}")
    return evidence


def parse_gzip(path, expected=None):
    content = gzip.decompress(path.read_bytes())
    if expected:
        need({"sha256": hashlib.sha256(content).hexdigest(), "bytes": len(content)} == expected,
             f"uncompressed seal mismatch {path}")
    return json.loads(content)


def checkpoint(arm, root, freeze, evaluated, sealed):
    ref = sealed[arm]
    need(all(evaluated["models"][arm][key] == ref[key] for key in (
        "checkpoint", "checkpoint_path", "epoch", "ema_step", "training_commit", "config_sha256",
        "model_state_sha256", "history", "run_manifest")), f"{arm}: evaluation checkpoint seal differs")
    need(read(root / "local_checkpoints.json")["last.pt"] == ref["checkpoint"], f"{arm}: local checkpoint inventory mismatch")
    path = Path(ref["checkpoint_path"])
    need(path.is_file(), f"missing required checkpoint {path}")
    need(evidence_ref(path) == ref["checkpoint"], f"checkpoint hash differs {path}")
    manifest = parse_gzip(root / "run_manifest.json.gz", ref["run_manifest"])
    config = freeze["plans"][arm]["config"]
    need(manifest["config"] == config and json_digest(config) == ref["config_sha256"]
         and manifest["data"]["sha256"] == freeze["derived_manifest"]["sha256"]
         and manifest["git_commit"] == ref["training_commit"] and manifest["train_only"]
         and manifest["completed_epochs"] == ref["epoch"] == 40
         and manifest["global_step"] == ref["ema_step"] == 6000
         and manifest["validation_sweeps"] == manifest["official_forwards"] == manifest["best_epoch"] == 0
         and config["ema_decay"] == .99 and manifest["data"]["validation_images"] == 0
         and manifest["data"]["training_images"] == 299 and manifest["warmup_updates"] == 300
         and manifest["checkpoints"]["last.pt"]["sha256"] == ref["checkpoint"]["sha256"],
         f"{arm}: train-only E40/EMA provenance mismatch")
    return parse_gzip(root / "history.json.gz", ref["history"]), config


def verify_epoch(arm, row, exposure, updates, schedule, epoch):
    step = 150 * epoch
    need((row["epoch"], row["global_step"], row["ema_step"], row["optimizer_updates"], row["amp_skipped_updates"],
          row["crops"]) == (epoch, step, step, 150, 0, 299)
         and not any("validation" in key for key in row)
         and all(row[k] == exposure[k] for k in (
             "crop_order_sha256", "image_order_sha256", "valid_crop_pixels", "sampled_gt", "overflow_gt",
             "positive_slots", "negative_slots")), f"{arm} E{epoch}: update or exposure differs")
    rates = []
    for _ in range(150):
        rates.append(schedule.apply())
        schedule.global_step += 1
    need(rates == row["learning_rates"] and json_digest(rates) == exposure["learning_rates_sha256"],
         f"{arm} E{epoch}: LR trajectory differs")
    ledger = np.asarray([[float(r[key]) for key in FULL_SHB_UPDATE_FIELDS] for r in updates])
    need(ledger.shape == (150, 4) and np.isfinite(ledger).all()
         and np.array_equal(ledger, row["full_shb_updates"]) and row["gradient_l2"]["nonfinite"] == 0
         and all((int(r["epoch"]), int(r["batch"]), int(r["update"]), float(r["learning_rate"])) ==
                 (epoch, i, step - 150 + i, rates[i - 1]) for i, r in enumerate(updates, 1)),
         f"{arm} E{epoch}: update CSV differs")
    return ledger


def training(freeze, evaluated):
    root = DEST / "training"
    updates, sealed = csv_rows(root / "updates.csv"), read(root / "sealed.json")
    need(len(updates) == 12000 and {r["arm"] for r in updates} == set(ARMS), "training update inventory differs")
    rows, terms = [], []
    keys = ("loss", "early_loss", "final_loss", "classification_loss", "offset_loss",
            "early_classification_loss", "early_offset_loss")
    for arm in ARMS:
        history, config = checkpoint(arm, root / arm, freeze, evaluated, sealed)
        schedule = UpdateSchedule(SimpleNamespace(param_groups=[{}]), config, 6000)
        rates = [r for r in updates if r["arm"] == arm]
        need(len(history) == 40 and len(rates) == 6000, f"{arm}: incomplete training")
        for epoch, (row, exposure) in enumerate(zip(history, freeze["train_exposure"], strict=True), 1):
            ledger = verify_epoch(arm, row, exposure, rates[(epoch - 1)*150:epoch*150], schedule, epoch)
            need(np.isfinite([row[k] for k in keys]).all(), f"{arm} E{epoch}: non-finite epoch loss")
            rows.append({"arm": arm, "epoch": epoch, **{k: row[k] for k in keys},
                         "gradient_mean": float(ledger[:, 1].mean()), "gradient_median": float(np.median(ledger[:, 1])),
                         "gradient_max": float(ledger[:, 1].max()), "start_lr": row["learning_rates"][0],
                         "end_lr": row["learning_rates"][-1], "sampled_gt": row["sampled_gt"],
                         "positive_slots": row["positive_slots"], "negative_slots": row["negative_slots"],
                         "overflow_gt": row["overflow_gt"], "valid_fraction": row["valid_crop_pixels"] / (299*768**2)})
            if arm == "B":
                terms.append({"arm": arm, "epoch": epoch, **{k: v for k, v in row.items()
                              if k.startswith(("hqr_", "qp_"))}})
    periods = []
    for arm in ARMS:
        for first, last in PERIODS:
            selected = [r for r in rows if r["arm"] == arm and first <= r["epoch"] <= last]
            for name in (*keys, "gradient_mean", "gradient_median", "start_lr", "end_lr", "positive_slots", "negative_slots"):
                values = [r[name] for r in selected]
                periods.append({"arm": arm, "first": first, "last": last, "variable": name,
                                "mean": float(np.mean(values)), "median": float(np.median(values))})
    late = {(r["arm"], r["first"], r["variable"]): r["mean"] for r in periods}
    changes = [{"arm": arm, "variable": key, "mean_e31_35": late[arm, 31, key],
                "mean_e36_40": late[arm, 36, key],
                "relative_change": late[arm, 36, key] / late[arm, 31, key] - 1}
               for arm in ARMS for key in (*keys, "gradient_mean")]
    return rows, terms, periods, changes


def crops(records, freeze):
    groups = []
    config = freeze["plans"]["B"]["config"]
    boundaries = freeze["density_tertiles"]
    need(sum(min(r.image_width, r.image_height) < 768 for r in records) == 245, "train padding inventory differs")
    for epoch, expected in enumerate(freeze["train_exposure"], 1):
        cropper = TrainingCrops(records, SOURCE.parent, config, epoch)
        totals = defaultdict(lambda: np.zeros(4, dtype=np.int64))
        for record in records:
            xy = np.asarray(record.points).reshape(-1, 2)
            x, y = cropper.origin(record, xy)
            width, height = min(768, record.image_width - x), min(768, record.image_height - y)
            kept = crop_points(xy, x, y, 768)
            cells = (kept // 4).astype(int)
            capacity = np.bincount(cells[:, 1] * ((width + 3) // 4) + cells[:, 0])
            overflow = np.maximum(capacity - 2, 0).sum()
            totals[density_bin(density(record), boundaries)] += [1, width * height, len(kept), overflow]
        for group, (n, valid, heads, overflow) in totals.items():
            groups.append({"epoch": epoch, "group": group, "crops": int(n), "valid_pixels": int(valid),
                           "padding_pixels": int(n * 768**2 - valid), "valid_fraction": valid / (n * 768**2),
                           "heads": int(heads), "heads_per_million_valid_pixels": 1e6 * heads / valid,
                           "overflow": int(overflow), "overflow_fraction": overflow / heads if heads else 0})
        need(np.asarray(list(totals.values())).sum(axis=0).tolist() ==
             [299, expected["valid_crop_pixels"], expected["sampled_gt"], expected["overflow_gt"]],
             f"E{epoch}: crop exposure replay differs")
    need(tuple(sum(r[k] for r in groups) for k in ("heads", "overflow", "padding_pixels")) ==
         (5397800, 2014, 1893073000), "aggregate crop exposure differs")
    return groups


def native_geometry(record, archive):
    raw, owned, ids, tile_ids, bounds = (archive[k] for k in
                                        ("final_xy_score", "final_owned", "final_ids", "tile_ids", "tile_bounds"))
    w, h = record.image_width, record.image_height
    tiles = [{"ownership_xyxy": [x0, y0, x1, y1], "image_xyxy": [x, y, min(x + 512, w), min(y + 512, h)]}
             for y, y0, y1 in tile_axis(h, 512, 128) for x, x0, x1 in tile_axis(w, 512, 128)]
    score = raw[:, 2]
    need(raw.dtype == np.float64 and np.array_equal(score, score.astype(np.float32))
         and np.isfinite(raw).all() and (score > float(np.float32(.05))).all() and (score <= 1).all()
         and owned.dtype == np.bool_ and owned.shape == score.shape and ids.shape == (len(raw), 4)
         and np.issubdtype(ids.dtype, np.integer) and np.array_equal(ids[:, 0], tile_ids)
         and ((tile_ids >= 0) & (tile_ids < len(tiles))).all()
         and ((ids[:, 1:3] >= 0) & (ids[:, 1:3] < 128)).all() and ((ids[:, 3] >= 0) & (ids[:, 3] < 2)).all()
         and np.array_equal(bounds, [t["image_xyxy"] for t in tiles]), f"{record.image_id}: identity/precision mismatch")
    order = ((ids[:, 0] * 2 + ids[:, 3]) * 128 + ids[:, 1]) * 128 + ids[:, 2]
    inside = bounds[tile_ids]
    windows = np.asarray([t["ownership_xyxy"] for t in tiles])[tile_ids]
    xy = raw[:, :2]
    need((np.diff(order) > 0).all() and ((xy >= inside[:, :2]) & (xy < inside[:, 2:])).all()
         and np.array_equal(owned, ((xy >= windows[:, :2]) & (xy < windows[:, 2:])).all(axis=1)),
         f"{record.image_id}: native ordering, tile or ownership mismatch")
    return raw, owned, tiles


def owned_matching(points, candidates):
    order, matches = image_matches(points, candidates, (.50,))
    ranked, gt = candidates[order], matches[0]
    high = ranked[:, 2] > .31
    match = gt >= 0
    # Stable descending score puts the fixed set first. Every high match is therefore identical.
    fixed_order, fixed_matches = image_matches(points, candidates[candidates[:, 2] > .31], (.50,))
    need(np.array_equal(ranked[high], candidates[candidates[:, 2] > .31][fixed_order])
         and np.array_equal(gt[high], fixed_matches[0]), "auxiliary matching changed fixed-prefix assignments")
    xy = ranked[:, :2]
    scale = point_spacing(points)
    half, _ = geometry_hits(points, xy, scale, .50)
    full, _ = geometry_hits(points, xy, scale, 1.)
    fp_masks = (~match & half, ~match & ~half & full, ~match & ~full)
    return ranked, gt, high, fp_masks


def score_bins(score):
    return np.searchsorted(SCORES[1:], score, side="left")


def matched_strata(points, ranked, gt, high, tiles, record):
    assigned = np.full(len(points), -1, dtype=int)
    accepted = gt >= 0
    assigned[gt[accepted]] = np.flatnonzero(accepted)
    matched = assigned >= 0
    fixed = np.zeros(len(points), dtype=bool)
    fixed[matched] = high[assigned[matched]]
    error = np.full(len(points), np.nan)
    error[matched] = np.linalg.norm(points[matched] - ranked[assigned[matched], :2], axis=1)
    nearest = cKDTree(points).query(points, k=2)[0][:, 1]
    bins = np.searchsorted(SPACING[1:], nearest, side="right")
    seam = near_ownership_seam(points, tiles, record.image_width, record.image_height)
    strata = [("spacing", label, bins == i) for i, label in enumerate(("[0,4)", "[4,8)", "[8,16)", "[16,32)", ">=32"))]
    strata.extend((("seam", "within_4px", seam), ("seam", "beyond_4px", ~seam)))
    rows = []
    for typ, label, selected in strata:
        rows.append({"stratum": typ, "bin": label, "gt": int(selected.sum()),
                     "exact_duplicate_spacing_zero": int((selected & (nearest == 0)).sum()),
                     "fixed_tp": int((selected & fixed).sum()), "raw_owned_tp": int((selected & matched).sum()),
                     "fixed_distance_sum": float(error[selected & fixed].sum()),
                     "raw_distance_sum": float(error[selected & matched].sum())})
    return rows


def check_reference(row, current, ref):
    need(row["image_id"] == ref, f"{ref}: archived image order differs")
    for key, value in current.items():
        need(row[key] == "" if value is None else float(row[key]) == value,
             f"{ref}: archived {key} differs")


def evaluate_archive(cohort, freeze):
    per_image, scores, spacing, totals = [], [], [], {}
    density_archived = {(r["arm"], r["group"]): r for r in csv_rows(DEST / "results/official_density_decomposition.csv")}
    for arm in ARMS:
        source = DEST / "results" / arm
        index = [json.loads(line) for line in (source / "predictions.jsonl").read_text().splitlines()]
        raw_csv, clean_csv, counts = (csv_rows(source / name) for name in
                                     ("official_per_image.csv", "cleaned_per_image.csv", "recomputed_per_image.csv"))
        ranks, hits, owned_score_rows, arm_rows = [], [], [], []
        for i, ((record, original), entry, raw_row, clean_row, count_row) in enumerate(
                zip(cohort, index, raw_csv, clean_csv, counts, strict=True), 1):
            path = source / "native" / f"{i:03}.npz"
            name = record.image_id
            need(entry == {"image_id": name, "file": path.name, **evidence_ref(path)}, f"{arm} {name}: NPZ index mismatch")
            with np.load(path, allow_pickle=False) as archive:
                points = np.asarray(record.points).reshape(-1, 2)
                need(np.array_equal(archive["original_gt"], original) and np.array_equal(archive["cleaned_gt"], points),
                     f"{arm} {name}: archived GT differs")
                raw, owned, tiles = native_geometry(record, archive)
            ranked, gt, high, fp = owned_matching(points, raw[owned])
            order, matches = image_matches(points, raw, NAP_THRESHOLDS)
            ranks.append(raw[order, 2])
            hits.append(matches >= 0)
            tp = int(((gt >= 0) & high).sum())
            recovered = int(((gt >= 0) & ~high).sum())
            count = int(high.sum())
            fixed_fp = {k: int((mask & high).sum()) for k, mask in zip(FP_TYPES, fp, strict=True)}
            low_fp = {"low_" + k: int((mask & ~high).sum()) for k, mask in zip(FP_TYPES, fp, strict=True)}
            active = ranked[high, :2]
            w, h = record.image_width, record.image_height
            clean = image_metrics(points, w, h, predictions=active)
            orig = image_metrics(original, w, h, predictions=active, allow_ungriddable_gt=True)
            check_reference(raw_row, orig, name)
            check_reference(clean_row, clean, name)
            check_reference(count_row, {"predicted": count, "local_tp": tp, "local_fn": len(points)-tp,
                                        "local_fp": count-tp, "official_gt": len(original)}, name)
            group = density_bin(density(record), freeze["density_tertiles"])
            need(group == clean_row["density_group"] == raw_row["density_group"] == count_row["group"]
                 and sum(fixed_fp.values()) == count - tp
                 and sum(low_fp.values()) + recovered == len(ranked)-count, f"{arm} {name}: decomposition differs")
            arm_rows.append({"arm": arm, "image_id": name, "group": group, "width": w, "height": h,
                             "size_bin": "<512" if min(w, h) < 512 else "512–767" if min(w, h) < 768 else ">=768",
                             "tile_count": len(tiles), "tile_bin": "single" if len(tiles) == 1 else "multiple",
                             "original_gt": len(original), "cleaned_gt": len(points), "predicted": count,
                             "signed_error": count-len(original), "abs_error": abs(count-len(original)),
                             "squared_error": (count-len(original))**2,
                             **{f"game{j}": clean[f"game{j}"] for j in range(4)}, "tp": tp, "fp": count-tp,
                             "fn": len(points)-tp, "raw_all_tiles": len(raw), "raw_owned": len(ranked),
                             "low_owned": len(ranked)-count, "new_gt_raw_owned": recovered,
                             "unmatched_after_raw": len(points)-tp-recovered, **fixed_fp, **low_fp})
            score = ranked[:, 2]
            owned_score_rows.append(score)
            bins = score_bins(score)
            for j, (lo, hi) in enumerate(zip(SCORES[:-1], SCORES[1:], strict=True)):
                selected = bins == j
                scores.append({"arm": arm, "image_id": name, "group": group, "lo_open": lo, "hi_closed": hi,
                               "candidates": int(selected.sum()), "raw_owned_assigned": int((selected & (gt >= 0)).sum()),
                               **{k: int((m & selected).sum()) for k, m in zip(FP_TYPES, fp, strict=True)}})
            spacing.extend({"arm": arm, "image_id": name, "density_group": group, **r} for r in
                           matched_strata(points, ranked, gt, high, tiles, record))
        sums = {k: sum(r[k] for r in arm_rows) for k in ("original_gt", "cleaned_gt", "predicted", "tp", "fp", "fn")}
        pred = [r["predicted"] for r in arm_rows]
        orig = count_metrics(pred, [r["original_gt"] for r in arm_rows])
        clean = count_metrics(pred, [r["cleaned_gt"] for r in arm_rows])
        ap = pooled_point_nap(ranks, hits, sums["cleaned_gt"])
        actual = (orig["mae"], orig["rmse"], ap["nap"], sums["predicted"], sums["tp"], sums["fp"], sums["fn"])
        need((sums["original_gt"], sums["cleaned_gt"]) == (78970, 78862) and
             np.allclose(actual[:3], EXPECTED[arm][:3], rtol=0, atol=1e-12) and actual[3:] == EXPECTED[arm][3:],
             f"{arm}: archived overall metric parity failed: {actual}")
        for group in ("all", "low", "mid", "high"):
            rows = [r for r in arm_rows if group in ("all", r["group"])]
            ref = density_archived[arm, group]
            need(len(rows) == int(ref["images"]) and
                 sum(r["squared_error"] for r in rows) == int(ref["sse"])
                 and all(sum(r[k] for r in rows) == int(ref[k]) for k in ("tp", "fp", "fn", *FP_TYPES)),
                 f"{arm}: {group} density totals differ")
        all_scores = np.concatenate(ranks)
        owned_scores = np.concatenate(owned_score_rows)
        totals[arm] = {"original": orig, "cleaned": clean, "local_ap": ap, **sums,
                       "raw_all_score_quantiles": quantiles(all_scores), "owned_score_quantiles": quantiles(owned_scores),
                       "fixed_score_quantiles": quantiles(owned_scores[owned_scores > .31]),
                       "low_score_quantiles": quantiles(owned_scores[owned_scores <= .31])}
        per_image.extend(arm_rows)
        print(f"{arm}: official parity and native ownership verified for {len(arm_rows)} images", flush=True)
    return per_image, scores, spacing, totals


def quantiles(scores):
    return dict(zip(("p00", "p10", "p25", "p50", "p75", "p90", "p100"),
                    np.quantile(scores, (0, .1, .25, .5, .75, .9, 1)).tolist(), strict=True))


def group_rows(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        grouped[tuple(row[key] for key in keys)].append(row)
    return grouped


def summarize_scores(rows):
    summary, pairs = [], []
    columns = ("candidates", "raw_owned_assigned", *FP_TYPES)
    for kind, cohort in (("all", rows), ("density", rows)):
        keys = ("lo_open", "hi_closed") if kind == "all" else ("group", "lo_open", "hi_closed")
        for bucket, selected in group_rows(cohort, keys).items():
            label = dict(zip(keys, bucket, strict=True))
            by_arm = group_rows(selected, ("arm",))
            metrics = {}
            for (arm,), members in by_arm.items():
                tally = {k: sum(r[k] for r in members) for k in columns}
                metrics[arm] = tally
                summary.append({"view": kind, "group": label.get("group", "all"), "arm": arm,
                                "lo_open": label["lo_open"], "hi_closed": label["hi_closed"], "images": len(members),
                                **tally, "assigned_fraction": tally["raw_owned_assigned"] / tally["candidates"]
                                if tally["candidates"] else None})
            b, u = (by_arm[a,] for a in ARMS)
            need([r["image_id"] for r in b] == [r["image_id"] for r in u], "unpaired score bins")
            pairs.append({"view": kind, "group": label.get("group", "all"), "lo_open": label["lo_open"],
                          "hi_closed": label["hi_closed"], "images": len(b),
                          **{f"mean_delta_{k}": (metrics["B"][k] - metrics["U"][k]) / len(b) for k in columns}})
    return summary, pairs


def summarize_spacing(rows):
    cols = ("gt", "exact_duplicate_spacing_zero", "fixed_tp", "raw_owned_tp", "fixed_distance_sum", "raw_distance_sum")
    result = []
    for (arm, kind, label), members in group_rows(rows, ("arm", "stratum", "bin")).items():
        total = {k: sum(r[k] for r in members) for k in cols}
        need(total["fixed_tp"] <= total["raw_owned_tp"] <= total["gt"], "invalid spacing assignment tally")
        result.append({"arm": arm, "stratum": kind, "bin": label, "images": len(members), **total,
                       "fixed_recall": total["fixed_tp"] / total["gt"] if total["gt"] else None,
                       "raw_recall": total["raw_owned_tp"] / total["gt"] if total["gt"] else None,
                       "fixed_mean_distance": total["fixed_distance_sum"] / total["fixed_tp"] if total["fixed_tp"] else None,
                       "raw_mean_distance": total["raw_distance_sum"] / total["raw_owned_tp"] if total["raw_owned_tp"] else None})
    return result


def grouped(rows):
    keys = ("original_gt", "cleaned_gt", "predicted", "tp", "fp", "fn", "raw_owned", "low_owned", "new_gt_raw_owned",
            "unmatched_after_raw", *FP_TYPES, *("low_" + k for k in FP_TYPES))
    paired_keys = ("abs_error", "signed_error", "squared_error", "new_gt_raw_owned", "unmatched_after_raw")
    groups, paired = [], []
    for field in ("all", "group", "size_bin", "tile_bin"):
        subsets = {("all",): rows} if field == "all" else group_rows(rows, (field,))
        for (label,), subset in subsets.items():
            b, u = (group_rows(subset, ("arm",))[a,] for a in ARMS)
            n = len(b)
            need([(r["image_id"], r["cleaned_gt"], r["tile_count"]) for r in b] ==
                 [(r["image_id"], r["cleaned_gt"], r["tile_count"]) for r in u], "unpaired image strata")
            for arm, selected in zip(ARMS, (b, u), strict=True):
                bias = float(np.mean([r["signed_error"] for r in selected]))
                sse = sum(r["squared_error"] for r in selected)
                groups.append({"view": field, "bin": label, "arm": arm, "images": n,
                               **{k: sum(r[k] for r in selected) for k in keys}, "bias": bias,
                               "mae": float(np.mean([r["abs_error"] for r in selected])), "rmse": float(np.sqrt(sse/n)),
                               "sse": sse, "bias_squared": bias**2, "error_variance": sse/n-bias**2,
                               "global_mse_contribution": sse/182})
            samples = np.random.default_rng(2000).integers(n, size=(2000, n))
            for metric in paired_keys:
                delta = np.array([left[metric] - right[metric] for left, right in zip(b, u, strict=True)], dtype=float)
                lo, hi = np.quantile(delta[samples].mean(axis=1), (.025, .975))
                paired.append({"view": field, "bin": label, "metric": metric, "images": n, "estimate": delta.mean(),
                               "ci025": lo, "ci975": hi, "seed": 2000, "draws": 2000})
    return groups, paired


def plot(target, training_rows, score_summary, aggregate):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"B": "#1f6286", "U": "#a05232"}
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), layout="constrained")
    for arm in ARMS:
        rows = [r for r in training_rows if r["arm"] == arm]
        for key, style in (("early_loss", "--"), ("final_loss", "-")):
            axes[0].plot([r["epoch"] for r in rows], [r[key] for r in rows], style, color=colors[arm],
                         label=f"{arm} {key.replace('_loss', '')}")
        axes[1].plot([r["epoch"] for r in rows], [r["gradient_mean"] for r in rows], color=colors[arm], label=arm)
    axes[0].set(ylabel="Logged loss", xlabel="Epoch")
    axes[1].set(ylabel="Mean raw gradient L2", xlabel="Epoch")
    for ax in axes:
        ax.legend(fontsize=8)
        ax.grid(alpha=.2)
    fig.savefig(target / "training_trends.png", dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.5), layout="constrained")
    for arm, offset in (("B", -.18), ("U", .18)):
        rows = [r for r in score_summary if r["view"] == "all" and r["arm"] == arm]
        fractions = [r["assigned_fraction"] if r["candidates"] else np.nan for r in rows]
        axes[0].bar(np.arange(len(rows)) + offset, fractions,
                    .36, color=colors[arm], label=arm)
        by_density = {r["bin"]: r for r in aggregate if r["arm"] == arm and r["view"] == "group"}
        axes[1].bar(np.arange(3) + offset, [by_density[g]["global_mse_contribution"] for g in ("low", "mid", "high")],
                    .36, color=colors[arm], label=arm)
    axes[0].set_xticks(range(7), [f"{b:g}–{e:g}" for b, e in zip(SCORES[:-1], SCORES[1:], strict=True)], rotation=30)
    axes[0].set(xlabel="Archived owned score bin", ylabel="Assigned fraction at δ = 0.50")
    for i, upper in enumerate(SCORES[1:]):
        if not any(r["candidates"] for r in score_summary if r["view"] == "all" and r["hi_closed"] == upper):
            axes[0].text(i, .04, "empty", ha="center", fontsize=8)
    axes[1].set_xticks(range(3), ["Low", "Mid", "High"])
    axes[1].set(xlabel="Frozen density stratum", ylabel="SSE / 182")
    for ax in axes:
        ax.legend()
        ax.grid(axis="y", alpha=.2)
    fig.savefig(target / "score_density.png", dpi=150)
    plt.close(fig)


def main(target, source):
    git("merge-base", "--is-ancestor", BASE, git("rev-parse", "HEAD"))
    freeze, evaluated = read(FREEZE), read(EVAL_FREEZE)
    training_root, eval_root = DEST / "training", DEST / "results"
    train_inventory, evaluation_inventory = inventory(training_root), inventory(eval_root)
    need(train_inventory["updates_archived"] == 12000 and train_inventory["official_forwards"] == 0
         and train_inventory["validation_sweeps"] == 0 and list(evaluation_inventory["new_sweeps"]) == list(ARMS)
         and evaluation_inventory["new_sweeps"] == dict.fromkeys(ARMS, 182)
         and evaluated["training_freeze"] == evidence_ref(FREEZE)
         and evaluated["training_evidence"] == evidence_ref(training_root / "evidence.json")
         and evaluated["source_manifest"] == evidence_ref(source) == freeze["historical_manifest"]
         and evaluated["derived_manifest"] == evidence_ref(DERIVED) == freeze["derived_manifest"]
         and evaluated["count_strict"] == .31 and evaluated["raw_strict"] == .05
         and (evaluated["tile"], evaluated["overlap"], evaluated["precision"]) == (512, 128, "bf16")
         and (training_root / "train.exit").read_text().strip() == (eval_root / "eval.exit").read_text().strip() == "0",
         "frozen LC-022A provenance differs")
    cohort, assets = verified_official(source, freeze)
    need(assets == evaluated["test_assets"]
         and read(eval_root / "binding.json")["freeze"] == evidence_ref(EVAL_FREEZE)
         and all(freeze["plans"][arm]["config"]["count_threshold"] == .31
                 and freeze["plans"][arm]["config"]["localization_min_score"] == .05 for arm in ARMS),
         "official asset or evaluator binding differs")
    train = read_manifest(DERIVED, splits=("train",))
    need(len(train) == 299 and "train/IMG_121" not in {r.image_id for r in train}
         and "test/IMG_98" in {r.image_id for r, _ in cohort} and len(read_manifest(DERIVED)) == 481
         and local_metadata(train, source) == freeze["assets"]["train"], "approved data split or SHA input differs")
    print("Verified both evidence inventories, the 299/182 cohort and original/cleaned labels", flush=True)
    epochs, terms, phases, late_changes = training(freeze, evaluated)
    crops_by_group = crops(train, freeze)
    print("Verified 12,000 finite updates, matching exposures, E40/EMA hashes and crop capacity", flush=True)
    images, scores, spacing, parity = evaluate_archive(cohort, freeze)
    grouped_images, paired = grouped(images)
    score_summary, score_pairs = summarize_scores(scores)
    for name, rows in (
        ("per_epoch", epochs), ("hqr_qp_by_epoch", terms), ("training_periods", phases), ("late_change", late_changes),
        ("train_crop_density", crops_by_group), ("per_image", images), ("score_bins_per_image", scores),
        ("score_bins", score_summary), ("score_bins_paired", score_pairs), ("spacing_per_image", spacing),
        ("spacing_and_seams", summarize_spacing(spacing)), ("image_groups", grouped_images),
        ("paired_bootstrap", paired),
    ):
        table(target / f"{name}.csv", rows)
    write_json(target / "metric_parity.json", parity)
    plot(target, epochs, score_summary, grouped_images)
    files = (FREEZE, EVAL_FREEZE, DERIVED, training_root / "evidence.json", eval_root / "evidence.json",
             training_root / "sealed.json", source, source.with_name("shanghaitech_a_rejections.json"))
    write_json(target / "inputs.json", {"base": BASE, "files": {str(p): evidence_ref(p) for p in files},
                "owned_score_bins": SCORES, "score_bin_rule": "(lower, upper], compared in archived float64",
                "spacing_rule": "[lower, upper), zero distances retain duplicate GT as separate annotation IDs",
                "eval_delta": .50, "bootstrap": {"draws": 2000, "seed": 2000},
                "execution": {"device": "cpu", "model_forwards": 0, "gpu_jobs": 0, "optimizer_updates": 0, "downloads": 0}})
    print("All diagnostic tables and plots written", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    main(args.output, args.source)
