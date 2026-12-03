"""Verify native ledgers and compute image-paired directional diagnostics on CPU."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
from shutil import copyfile, copytree
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import rankdata

from loopcrowd.benchmark import image_metrics
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, image_matches, point_spacing, pooled_point_nap
from scripts.archive_lc014a import GROUPS, save_gzip, table
from scripts.lc008a2_metrics import bootstrap_ap
from scripts.lc018a_trajectory import MASKS, STAGES, measures
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc018a import ARMS, DEST, FREEZE


PAIRS = (("k2", "k3"), ("k3", "k4"), ("k2", "k4"), ("k4", "actual"))
STATE_METRICS = ("state_rms", "cos_final", "residual_to_final", "update_rms", "rel_previous",
                 "rel_current", "cos_consecutive", "cos_updates", "attention_rms", "ffn_rms", "state_gate_rms")
POINT_METRICS = ("mae", "rmse", "game0", "game1", "game2", "game3", "local_nap", "count_error",
                 "tp", "fp", "fn", "duplicate_fp", "near_localization_fp", "background_fp",
                 "fn_raw_strict_covered", "fn_no_raw_strict_candidate")
BOOT_DRAWS = 2000
EPS = 1e-12


def tiles_summary(tiles, mask):
    elements = sum(t[mask]["tokens"] * t["features_per_token"] for t in tiles)
    need(elements > 0, "empty pooled token cohort")
    gram = sum(np.asarray(t[mask]["gram"]) for t in tiles)
    rows = measures(gram, elements)
    for k, row in enumerate(rows):
        row.update({key: float(np.sqrt(sum(t[mask]["residual_energies"][k - 1][feature] for t in tiles) / elements))
                    if k else None for key, feature in (("attention_rms", "attention_sq"), ("ffn_rms", "ffn_sq"),
                                                       ("state_gate_rms", "state_gate_sq"))})
    return rows


def geometry_hits(points, xy, spacing, radius):
    """All feasible point-candidate relationships at a strict normalized radius."""
    hit = np.zeros(len(xy), dtype=bool)
    head = np.zeros(len(points), dtype=bool)
    if not len(xy):
        return hit, head
    hits = cKDTree(xy).query_ball_point(points, radius * spacing)
    for gt, indices in enumerate(hits):
        if len(indices):
            index = np.asarray(indices)
            feasible = index[np.linalg.norm(xy[index] - points[gt], axis=1) / spacing[gt] < radius]
            hit[feasible] = True
            head[gt] = bool(len(feasible))
    return hit, head


def point_record(saved, stage, gt, metadata, spacing):
    pool = saved[f"{stage}_native"]
    identities = saved[f"{stage}_ids"]
    valid, owned = (saved[f"{stage}_{key}"] for key in ("valid", "owned"))
    need(len(identities) == len(pool) == len(valid) == len(owned) and pool.shape[1] == 6
         and identities.shape[1] == 4 and np.isfinite(pool).all() and (pool[:, 2] > .05).all()
         and not (owned & ~valid).any(), f"{stage}: malformed pre-crop pool")
    active = owned & (pool[:, 2] > .30)
    kept = pool[active, :3]
    ap = pool[valid, :3]
    order, matches = image_matches(gt, ap, NAP_THRESHOLDS)
    rank = SimpleNamespace(scores=ap[order, 2], matched=matches >= 0, gt=len(gt))
    ap_result = pooled_point_nap([rank.scores], [rank.matched], rank.gt)
    count_order, strict = image_matches(gt, kept, (.50,))
    count_ids = strict[0]
    tp = count_ids >= 0
    near_strict, _ = geometry_hits(gt, kept[count_order, :2], spacing, .50)
    near_one, _ = geometry_hits(gt, kept[count_order, :2], spacing, 1.)
    _, raw_covered = geometry_hits(gt, ap[:, :2], spacing, .50)
    miss = np.ones(len(gt), dtype=bool)
    miss[count_ids[tp]] = False
    metrics = image_metrics(gt, metadata["width"], metadata["height"], predictions=kept[:, :2])
    error = metrics["predicted"] - metrics["gt"]
    metrics.update(count_error=error, abs_count_error=abs(error))
    metrics.update(tp=int(tp.sum()), fp=int((~tp).sum()), fn=int(miss.sum()), local_nap=ap_result["nap"],
                   duplicate_fp=int((~tp & near_strict).sum()), near_localization_fp=int((~tp & ~near_strict & near_one).sum()),
                   background_fp=int((~tp & ~near_one).sum()), fn_raw_strict_covered=int((miss & raw_covered).sum()),
                   fn_no_raw_strict_candidate=int((miss & ~raw_covered).sum()))
    associations = dict(zip(map(tuple, identities[active][count_order]), count_ids, strict=True))
    by_id = dict(zip(map(tuple, identities), zip(pool, valid, owned, strict=True), strict=True))
    need(len(by_id) == len(identities), f"{stage}: duplicate candidate identity")
    return metrics, rank, by_id, associations


def transitions(before, after):
    _, _, source, active_before = before
    _, _, target, active_after = after
    old, new = set(active_before), set(active_after)
    common = sorted(old & new)
    births, deaths = new - old, old - new

    def reasons(ids, other):
        status = defaultdict(int)
        for key in ids:
            if key not in other:
                status["below_raw_floor"] += 1
                continue
            values, valid, owned = other[key]
            low, out = values[2] <= .30, not valid
            unowned = valid and not owned
            if low:
                status["crossed_count_cutoff"] += 1
            if out:
                status["outside_tile"] += 1
            if unowned:
                status["outside_ownership"] += 1
            status["both_score_and_geometry"] += int(low and (out or unowned))
        return status

    gain, loss = reasons(births, source), reasons(deaths, target)
    displacement = [float(np.linalg.norm(source[key][0][:2] - target[key][0][:2])) for key in common]
    matches = [(active_before[key], active_after[key]) for key in common]
    return {"stable": len(common), "new": len(births), "disappeared": len(deaths),
            **{f"{side}_{reason}": stat.get(reason, 0) for side, stat in (("new", gain), ("lost", loss))
               for reason in ("below_raw_floor", "crossed_count_cutoff", "outside_tile", "outside_ownership", "both_score_and_geometry")},
            "spatial_displacement_mean": float(np.mean(displacement)) if common else None,
            "spatial_displacement_median": float(np.median(displacement)) if common else None,
            "spatial_displacement_p90": float(np.quantile(displacement, .9)) if common else None,
            "stable_lost_match": sum(a >= 0 and b < 0 for a, b in matches),
            "stable_gained_match": sum(a < 0 and b >= 0 for a, b in matches),
            "stable_changed_gt": sum(a >= 0 and b >= 0 and a != b for a, b in matches),
            "stable_same_gt": sum(a >= 0 and a == b for a, b in matches)}


def read_arm(directory, arm, frozen):
    entries = [json.loads(line) for line in (directory / "index.jsonl").read_text().splitlines()]
    need([r["image_id"] for r in entries] == [r["id"] for r in frozen["images"]], f"{arm}: misaligned native ledger")
    data = []
    for row, meta in zip(entries, frozen["images"], strict=True):
        number = row["number"]
        prediction = directory / f"{number:02}.npz"
        reduced = directory / f"{number:02}.json"
        need(evidence_ref(prediction) == row["predictions"] and evidence_ref(reduced) == row["tile_reductions"],
             f"{arm}/{meta['id']}: native evidence digest changed")
        raw = read(reduced)
        tiles = raw["tiles"]
        need(raw["image"] == meta and len(tiles) == row["tiles"]
             and [t["tile_id"] for t in tiles] == list(range(len(tiles))), "tile binding differs")
        with np.load(prediction, allow_pickle=False) as saved:
            gt = saved["gt"]
            need(gt.shape == (meta["gt"], 2) and np.isfinite(gt).all(), "native GT binding differs")
            spacing = point_spacing(gt)
            stages = {stage: point_record(saved, stage, gt, meta, spacing) for stage in STAGES}
        if arm == "U":
            need(stages["actual"][0] == stages["k4"][0], "unshared actual and ordinary endpoint differ")
        yield {"meta": meta, "tiles": tiles, "latent": {mask: tiles_summary(tiles, mask) for mask in MASKS},
               "points": {stage: values[0] for stage, values in stages.items()},
               "rank": {stage: values[1] for stage, values in stages.items()},
               "changes": {f"{left}-{right}": transitions(stages[left], stages[right]) for left, right in PAIRS}}


def samples(count):
    rng = np.random.default_rng(2000)
    return np.vstack((np.arange(count), rng.integers(count, size=(BOOT_DRAWS, count))))


def dist(values):
    valid = np.asarray(values, dtype=float)
    valid = valid[np.isfinite(valid)]
    if not len(valid):
        return dict(mean=None, median=None, q25=None, q75=None, defined_images=0, undefined_images=len(values))
    quartiles = np.quantile(valid, (.25, .5, .75))
    return dict(mean=float(valid.mean()), median=float(quartiles[1]), q25=float(quartiles[0]), q75=float(quartiles[2]),
                defined_images=len(valid), undefined_images=len(values) - len(valid))


def ci(values):
    valid = values[1:][np.isfinite(values[1:])]
    limits = np.quantile(valid, (.025, .975)) if len(valid) else (None, None)
    return {"estimate": float(values[0]) if np.isfinite(values[0]) else None,
            "q025": limits[0], "q975": limits[1], "defined_draws": len(valid),
            "undefined_draws": BOOT_DRAWS - len(valid), "resamples": BOOT_DRAWS, "seed": 2000}


def mean_draw(values, index):
    matrix = np.asarray(values, dtype=float)[index]
    count = np.isfinite(matrix).sum(axis=1)
    return np.divide(np.nansum(matrix, axis=1), count, out=np.full(len(matrix), np.nan), where=count > 0)


def latent_tables(buckets, index, group):
    distributions, inference, relative = [], [], {}
    for mask in MASKS:
        for arm, bucket in buckets.items():
            global_rows = tiles_summary([tile for r in bucket for tile in r["tiles"]], mask)
            for step in range(5):
                for key in STATE_METRICS:
                    vals = [r["latent"][mask][step][key] for r in bucket]
                    stats = dist(vals)
                    draws = mean_draw(vals, index)
                    relative[arm, mask, step, key] = np.asarray(vals, dtype=float)
                    distributions.append({"arm": arm, "mask": mask, "group": group, "step": step, "metric": key,
                        **stats, "token_pooled": global_rows[step][key], "images": len(bucket),
                        "positive_cos_change_before_final_images": sum(all(
                            (a is not None and b is not None and b > a) for a, b in zip(
                                [s["cos_final"] for s in r["latent"][mask][:3]],
                                [s["cos_final"] for s in r["latent"][mask][1:4]], strict=True)) for r in bucket),
                        "decreasing_relative_update_images": sum(all(
                            b["rel_previous"] < a["rel_previous"] for a, b in zip(
                                r["latent"][mask][1:4], r["latent"][mask][2:5], strict=True)) for r in bucket),
                        **ci(draws)})
        for (left, right) in (("F", "A"), ("F", "U"), ("A", "U")):
            for step in range(5):
                for key in STATE_METRICS:
                    values = relative[left, mask, step, key] - relative[right, mask, step, key]
                    inference.append({"contrast": f"{left}-{right}", "mask": mask, "group": group,
                        "step": step, "metric": key, **dist(values), **ci(mean_draw(values, index))})
        for arm, bucket in buckets.items():
            effects = ((0, 1, "cos_final"), (1, 2, "cos_final"), (2, 3, "cos_final"), (0, 3, "cos_final"),
                       (1, 2, "rel_previous"), (2, 3, "rel_previous"), (3, 4, "rel_previous"),
                       (1, 4, "rel_previous"), (0, 3, "residual_to_final"))
            for left, right, key in effects:
                values = relative[arm, mask, right, key] - relative[arm, mask, left, key]
                inference.append({"contrast": arm, "mask": mask, "group": group,
                    "step": f"{right}-{left}", "metric": key, **dist(values), **ci(mean_draw(values, index))})
    return distributions, inference


def point_draws(bucket, stage, index):
    ap = bootstrap_ap([r["rank"][stage] for r in bucket], index)
    data = [row["points"][stage] for row in bucket]
    errors = np.asarray([r["count_error"] for r in data])[index]
    return {"mae": np.abs(errors).mean(axis=1), "rmse": np.sqrt(np.square(errors).mean(axis=1)),
            "local_nap": ap[:, -1], **{k: mean_draw([r[k] for r in data], index)
            for k in POINT_METRICS if k not in ("mae", "rmse", "local_nap")},
            **{f"ap_{k:.2f}": ap[:, j] for j, k in enumerate(NAP_THRESHOLDS)}}


def rank_correlation(x, y, index):
    a, b = (rankdata(np.asarray(v)[index], axis=1) for v in (x, y))
    a -= a.mean(axis=1, keepdims=True)
    b -= b.mean(axis=1, keepdims=True)
    norm = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    return np.divide((a * b).sum(axis=1), norm, out=np.full(len(a), np.nan), where=norm > EPS)


def summarize(data, target):
    curves, latent_ci, points, point_ci, correlations = [], [], [], [], []
    for group in GROUPS:
        buckets = {arm: [r for r in rows if group in ("all", r["meta"]["density_group"])] for arm, rows in data.items()}
        ordered = [[r["meta"]["id"] for r in rows] for rows in buckets.values()]
        need(all(order == ordered[0] for order in ordered) and bool(ordered[0]), "paired cohorts differ")
        index = samples(len(ordered[0]))
        dist_rows, diff_rows = latent_tables(buckets, index, group)
        curves.extend(dist_rows)
        latent_ci.extend(diff_rows)
        draws = {}
        for arm, bucket in buckets.items():
            for stage in STAGES:
                values = point_draws(bucket, stage, index)
                draws[arm, stage] = values
                points.append({"arm": arm, "stage": stage, "group": group, "images": len(bucket),
                               **{key: float(v[0]) for key, v in values.items()},
                               **{f"total_{key}": sum(r["points"][stage][key] for r in bucket)
                                  for key in ("gt", "predicted", "tp", "fp", "fn", "duplicate_fp",
                                              "near_localization_fp", "background_fp")}})
                point_ci.extend({"comparison": f"{arm}:{stage}", "group": group, "metric": k, **ci(v)}
                                for k, v in values.items())
            for before, after in PAIRS:
                current, prior = draws[arm, after], draws[arm, before]
                point_ci.extend({"comparison": f"{arm}:{after}-{before}", "group": group, "metric": k, **ci(v - prior[k])}
                                for k, v in current.items())
            x = [r["latent"]["owned"][4]["rel_previous"] for r in bucket]
            for key in ("abs_count_error", "fp", "local_nap"):
                y = [r["points"]["k4"][key] - r["points"]["k3"][key] for r in bucket]
                correlations.append({"arm": arm, "group": group, "images": len(bucket),
                    "x": "k4 relative RMS vs previous state", "y": f"k4-k3 {key} (per-image AP proxy for local_nap)",
                    **ci(rank_correlation(x, y, index))})
        for left, right in (("F", "A"), ("F", "U"), ("A", "U")):
            for stage in STAGES:
                current, prior = draws[left, stage], draws[right, stage]
                point_ci.extend({"comparison": f"{left}-{right}:{stage}", "group": group, "metric": k, **ci(v - prior[k])}
                                for k, v in current.items())
        print(f"{group}: paired image reductions and pooled AP bootstrap complete", flush=True)
    for name, rows in (("state_summary", curves), ("state_paired", latent_ci), ("point_summary", points),
                       ("point_paired", point_ci), ("late_correlations", correlations)):
        table(target / f"{name}.csv", rows)
    return curves, points, point_ci


def write_image_tables(data, target):
    state, metrics, change, gates, differences = [], [], [], [], []
    for arm, bucket in data.items():
        for row in bucket:
            meta, tiles = row["meta"], row["tiles"]
            fields = {"arm": arm, "image_id": meta["id"], "density_group": meta["density_group"], "tiles": len(tiles)}
            for mask in MASKS:
                state.extend(fields | {"mask": mask, "tokens": sum(tile[mask]["tokens"] for tile in tiles),
                    "lattice_tokens": sum(t["lattice_tokens"] for t in tiles),
                    "padding_tokens": sum(t["lattice_tokens"] - t["valid"]["tokens"] for t in tiles),
                    "overlap_excluded_tokens": sum(t["valid"]["tokens"] - t["owned"]["tokens"] for t in tiles),
                    **values} for values in row["latent"][mask])
            metrics.extend(fields | {"stage": stage, **values} for stage, values in row["points"].items())
            change.extend(fields | {"transition": pair, **values} for pair, values in row["changes"].items())
            if arm == "F":
                for tile in tiles:
                    for step, branches in enumerate(tile["gate_scales"], 1):
                        for name, stats in zip(("attention", "ffn", "state"), branches, strict=True):
                            gates.append(fields | {"tile_id": tile["tile_id"], "step": step, "branch": name,
                                **dict(zip(("mean", "rms", "min", "max", "negative_fraction"), stats, strict=True))})
    for left, right in (("F", "A"), ("F", "U"), ("A", "U")):
        for a, b in zip(data[left], data[right], strict=True):
            need(a["meta"] == b["meta"], "paired per-image state cohort differs")
            for mask in MASKS:
                for x, y in zip(a["latent"][mask], b["latent"][mask], strict=True):
                    differences.append({"contrast": f"{left}-{right}", "image_id": a["meta"]["id"],
                        "density_group": a["meta"]["density_group"], "mask": mask, "step": x["step"],
                        **{key: x[key] - y[key] if x[key] is not None and y[key] is not None else None
                           for key in STATE_METRICS}})
    for name, rows in (("state_per_image", state), ("state_deltas_per_image", differences), ("points_per_image", metrics),
                       ("identity_transitions", change), ("f_scales_per_tile", gates)):
        table(target / f"{name}.csv", rows)


def archive(run):
    source = run / "raw"
    target = DEST / "results"
    target.mkdir()
    for name in ("exit.status", "started_at.txt", "ended_at.txt"):
        copyfile(run / name, target / name)
    save_gzip(run / "gpu.log", target / "gpu.log.gz")
    if source.is_dir():
        copytree(source, target / "native")
    native = target / "native"
    success = (run / "exit.status").read_text().strip() == "0"
    conclusion = {}
    if success:
        binding = read(native / "binding.json")
        execution = read(native / "execution.json")
        need(binding["freeze_sha256"] == file_sha(FREEZE) and binding["order"] == list(ARMS)
             and execution["model_images"] == 120 and execution["optimizer_updates"] == execution["official_images"] == 0,
             "completed evidence differs from frozen scope")
        frozen = read(FREEZE)
        data = {arm: list(read_arm(native / arm, arm, frozen)) for arm in ARMS}
        need(sum(len(row["tiles"]) for rows in data.values() for row in rows) == execution["tiles"],
             "recorded tile counts differ")
        write_image_tables(data, target)
        state, points, contrasts = summarize(data, target)
        from scripts.report_lc018a import report
        conclusion = report(DEST / "results.md", data, state, points, contrasts, execution)
    else:
        (DEST / "results.md").write_text("# LC-018A directional refinement\n\n**PARTIAL / STOP**. See the archived GPU log.\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "PARTIAL / STOP",
        "run": str(run), "conclusion": conclusion,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--run", type=Path, required=True)
    archive(p.parse_args().run)
