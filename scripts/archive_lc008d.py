"""Analyze sealed native candidate arrays only, with no model or image load."""

import argparse
from collections import Counter, defaultdict
import gzip
import io
import json
from pathlib import Path
from time import monotonic

import numpy as np

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import count_metrics
from scripts.archive_lc008a import GROUPS, POOLS, STAGES, image_inputs, select_pool
from scripts.archive_lc008b2 import TIERS, same_geometry, stage_arrays
from scripts.archive_lc008c import factorial_effects
from scripts.lc008a2_metrics import COMBINATIONS, bootstrap_ap, common_pool, encode, evaluate, moment_summary, pooled
from scripts.lc008a_geometry import cell_capacity, tile_bounds
from scripts.lc008d_retention import (
    PARTS, candidate_detail, check_stage, eligible_distances, late_transition, match_on_raw,
    nested_oracle, score_profile, spacing_rows,
)
from scripts.run_lc007a import write_csv
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import data_inputs, read_csv
from scripts.run_lc008c import historical_candidate_files


BASE = "15e38227c4b4de4e188863a0bf094a8d4c9bc2ee"
REPLAY = Path("reports/LC-008A/results/replay")
TRAINED = {"LCSR": "LC-008B2", "QACS": "LC-008C"}
SEED, DRAWS = 2000, 2000
ORACLE_METRICS = (*PARTS, "combined_geometry", "owned30_fn", "raw_max", "owned05_max", "owned30_max")


def json_file(path):
    return json.loads(path.read_text(encoding="utf-8"))


def official_rows(root):
    result = {}
    for name, key in (("images", "image_id"), ("metrics", "density_group")):
        rows = [row for row in read_csv(root / f"{name}.csv") if row["epoch"] == "40" and row["policy"] == "ema"]
        result[name] = {(row["stage"], row[key]): row for row in rows}
        if len(rows) != len(result[name]) or len(rows) != (160 if name == "images" else 16):
            raise ValueError(f"invalid E40 official {name} row coverage")
    return result


def source_inputs(model, directory, qacs_ledger, order, plan):
    if model in TRAINED:
        root = Path("reports", TRAINED[model], "training_results")
        archive = json_file(root / "index.json")["files"]
        mechanism = "mechanism_summary.json" if model == "QACS" else "attribution_summary.json"
        for name in ("e40_seal.json", "e40_image_index.jsonl", "images.csv", "metrics.csv", mechanism):
            require_file(root / name, archive[name]["sha256"], archive[name]["bytes"])
        seal = json_file(root / "e40_seal.json")
        if (seal["status"], seal["collected_images"], seal["ema_step"]) != ("complete", 40, 7200):
            raise ValueError("E40 ledger was not sealed at step 7200")
        index = root / "e40_image_index.jsonl"
        require_file(index, seal["image_index"]["sha256"], seal["image_index"]["bytes"])
        local = qacs_ledger if model == "QACS" else Path(json_file(Path("configs/lc008c_launch.json"))["references"][model]["directory"])
        require_file(local / "progress.json", archive["e40_seal.json"]["sha256"], archive["e40_seal.json"]["bytes"])
        spec = dict(directory=str(local), index=str(index), sha256=seal["image_index"]["sha256"])
        content = json_file(root / mechanism)
        if model == "QACS":
            saved = content["grouped"][model]
            ap = {(stage, group): saved[group][stage]["raw"]["ap_by_delta_and_nap"] for stage in STAGES for group in GROUPS}
        else:
            saved = content["official_and_native_grouped"]
            ap = {(stage, group): list(saved[stage][group]["nap_local_v1"]["ap_by_delta"].values())
                  + [saved[stage][group]["nap_local_v1"]["nap"]] for stage in STAGES for group in GROUPS}
    else:
        index = REPLAY / model / "parity.json"
        spec = dict(directory=str(directory / model), index=str(index), sha256=json_file(REPLAY / "progress.json")["completed"][model])
        root = Path(plan["cases"][model]["archive"])
        require_file(root / "epoch_index.csv", plan["cases"][model]["index_sha256"])
        for item in read_csv(root / "epoch_index.csv"):
            if item["kind"] in ("metrics", "images"):
                require_file(root / item["path"], item["sha256"], int(item["bytes"]))
        saved = json_file(index)["metrics"]
        ap = {(s, g): list(saved[s][g]["ap_by_delta"].values()) + [saved[s][g]["local_nap"]] for s in STAGES for g in GROUPS}
    local, items = historical_candidate_files(spec, order)
    return local, items, spec["sha256"], official_rows(root), ap


def assert_image(row, summary):
    keys = dict(predicted="candidates", local_tp="tp", local_fp="fp", local_fn="fn",
                gt="gt", count_error="count_error", abs_count_error="abs_error")
    if row["density_group"] != summary["density_group"] or any(int(row[k]) != summary[v] for k, v in keys.items()):
        raise ValueError(f"original E40 per-image count parity failed for {summary['image_id']}")


def cohort_geometry(records, tertiles):
    cohort = {}
    for record in records:
        points = np.asarray(record.points, dtype=float).reshape(-1, 2)
        tiles, bounds = tile_bounds(record.image_width, record.image_height)
        group = density_bin(density(record), tertiles)
        cohort[record.image_id] = (group, points, tiles, bounds)
    if Counter(v[0] for v in cohort.values()) != {"low": 13, "mid": 16, "high": 11}:
        raise ValueError("original density groups differ")
    return cohort


def compact_rows(path, rows):
    with path.open("xb") as stream:
        with gzip.GzipFile(fileobj=stream, filename="", mode="wb", mtime=0) as compressed:
            with io.TextIOWrapper(compressed, encoding="utf-8", newline="\n") as writer:
                for row in rows:
                    writer.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")


def retain_details(label, pool, tier, keys, details):
    before, after, ga, gb, cross, own_change, lost, legitimate, ra, rb, na, nb, present_a, present_b = details
    selection = np.flatnonzero(present_a | present_b) if tier == 9 else np.flatnonzero(lost)
    if not len(selection):
        return None
    rows = []
    for i in selection:
        ratios = [float(x) if np.isfinite(x) else None for x in (ra[i], rb[i], na[i], nb[i])]
        rows.append([int(keys[i]), *map(float, before[i]), *map(float, after[i]), int(ga[i]), int(gb[i]),
                     str(cross[i]), bool(own_change[i]), bool(lost[i]), bool(legitimate[i]), *ratios,
                     bool(present_a[i]), bool(present_b[i])])
    return label | dict(pool=pool, delta=TIERS[tier], candidates=rows)


def image_reductions(data, label, rows, *, early_transition=False):
    points = data["points"]
    stages, metrics, masks, nearest, ranks = {}, {}, {}, {}, {}
    for stage in STAGES:
        stages[stage] = array, ids, owned = stage_arrays(data, stage)
        check_stage(data, stage, array, ids, owned)
        nearest[stage] = eligible_distances(points, array)
        counted_row = None
        for pool in POOLS:
            mask = masks[stage, pool] = select_pool(array, owned, pool)
            metric = metrics[stage, pool] = evaluate(points, array[mask], ids[mask], owned[mask])
            ranks[stage, pool] = metric.ranked
            for tier, stats in enumerate(metric.rows):
                count, tp, gt = (stats[name] for name in ("candidates", "original_tp", "gt"))
                row = label | dict(stage=stage, pool=pool, delta=TIERS[tier], gt=gt, candidates=count,
                                   count_error=count-gt, abs_error=abs(count-gt), tp=tp, fp=count-tp, fn=gt-tp,
                                   same_tile_fp=stats["original_duplicate_same_tile"],
                                   cross_tile_fp=stats["original_duplicate_cross_tile"], background=stats["original_background"])
                row.update(score_profile(points, array[mask], metric, tier, nearest[stage][mask]))
                rows["image_metrics"].append(row)
                if pool == "owned" and tier == 9:
                    counted_row = row
            rows["spacing"].extend(label | dict(stage=stage, pool=pool) | item for item in spacing_rows(points, array[mask, :2], metric))
        rows["owned_count"].append(counted_row)
        rows["oracle"].extend(label | dict(stage=stage, delta=TIERS[i]) | item for i, item in enumerate(
            nested_oracle(points, array, owned, metrics[stage, "raw"], metrics[stage, "owned"])))
    fixed = stage_comparison(data, label, rows, stages, metrics, masks, nearest, ("stage3", "final"))
    result = dict(label, ranks=ranks, fixed=fixed)
    if early_transition:
        result["early_fixed"] = stage_comparison(data, label, rows, stages, metrics, masks, nearest, ("early", "stage3"))
    if label["model"] == "LCSR":
        rows["lcsr"].extend(lcsr_union(data, label, points, metrics, masks))
    return result


def stage_comparison(data, label, rows, stages, metrics, masks, nearest, stages_pair):
    fixed = {}
    points = data["points"]
    before, after = stages_pair
    left, right = stages[before], stages[after]
    key = "retention" if before == "stage3" else "early_retention"
    for pool in POOLS:
        ma, mb = metrics[before, pool], metrics[after, pool]
        change, a, b = late_transition(points, data, left, right, ma, mb, pool == "owned", stages=stages_pair)
        fixed[pool] = common_pool(points, left[0], right[0], a, b)
        raw_a, raw_b = match_on_raw(ma, masks[before, pool]), match_on_raw(mb, masks[after, pool])
        # For owned transitions also inspect raw common IDs that crossed the cutoff.
        if pool == "owned":
            common, a, b = np.intersect1d(encode(left[1]), encode(right[1]), assume_unique=True, return_indices=True)
        else:
            common = encode(left[1])[a]
        for tier, item in enumerate(change):
            present = masks[before, pool], masks[after, pool]
            summary, pairs = candidate_detail(points, left, right, a, b, raw_a, raw_b, tier,
                                              nearest[before], nearest[after], present)
            rows[key].append(label | dict(pool=pool, delta=TIERS[tier]) | item | {f"shared_{k}": v for k, v in summary.items()})
            if label["model"] in ("QACS", "S768-LN", "U768", "LCSR", "DQS"):
                detail = retain_details(label, pool, tier, common, pairs)
                if detail:
                    rows["detail"].append(detail)
    return fixed


def lcsr_union(data, label, points, metrics, masks):
    recomputed = same_geometry(points, data)
    pair, ids, in_frame, owned = (data[f"pair_{k}"] for k in ("xy_scores", "ids", "in_frame", "owned"))
    native, refined = pair[:, [0, 1, 2]], pair[:, [0, 1, 3]]
    raw_native, raw_refined = (in_frame & (arr[:, 2] > .05) for arr in (native, refined))
    nearest = eligible_distances(points, native)
    for pool in POOLS:
        mask_a = raw_native if pool == "raw" else raw_native & owned & (native[:, 2] > .30)
        mask_b = raw_refined if pool == "raw" else raw_refined & owned & (refined[:, 2] > .30)
        native_metric = evaluate(points, native[mask_a], ids[mask_a], owned[mask_a])
        raw_a = match_on_raw(native_metric, mask_a)
        raw_b = match_on_raw(metrics["final", pool], mask_b)
        if not np.array_equal(owned[raw_refined] if pool == "raw" else owned[raw_refined] & (refined[raw_refined, 2] > .30),
                              data["final_owned"] if pool == "raw" else masks["final", pool]):
            raise ValueError("LCSR union ownership mismatch")
        frame = np.flatnonzero(in_frame)
        for tier, delta in enumerate(TIERS[:-1]):
            summary, _ = candidate_detail(points, (native, ids, owned), (refined, ids, owned), frame, frame,
                                          raw_a, raw_b, tier, nearest, nearest, (mask_a, mask_b))
            yield label | dict(pool=pool, delta=delta) | recomputed[pool]["membership"] | summary


def grouped_metrics(model, images, rows, official, expected_ap):
    grouped = defaultdict(list)
    for row in rows["image_metrics"]:
        for group in ("all", row["density_group"]):
            grouped[row["stage"], group, row["pool"], row["delta"]].append(row)
    results = []
    for (stage, group, pool, tier), subset in grouped.items():
        stats = Counter()
        for row in subset:
            stats.update({k: v for k, v in row.items() if isinstance(v, (int, float))})
        error = [row["count_error"] for row in subset]
        scores = moment_summary(stats, "nearest") | moment_summary(stats, "assigned")
        for kind in ("tp", "fp"):
            n = stats[f"{kind}_score_n"]
            scores[f"{kind}_mean_score"] = stats[f"{kind}_score_sum"]/n if n else None
        counts = count_metrics(error, np.zeros(len(error)))
        ident = dict(model=model, stage=stage, density_group=group, pool=pool, delta=tier)
        results.append(ident | dict(images=len(error)) | stats | counts | scores)
    lookup = {(r["stage"], r["density_group"], r["pool"], r["delta"]): r for r in results}
    for stage in STAGES:
        for group in GROUPS:
            subset = [image for image in images if group in ("all", image["density_group"])]
            for pool in POOLS:
                ap = pooled([image["ranks"][stage, pool] for image in subset])
                if pool == "raw" and not np.allclose(ap, expected_ap[stage, group], rtol=0, atol=1e-12):
                    raise ValueError(f"E40 original AP parity failed for {model}/{stage}/{group}")
                for tier, value in zip(TIERS[:-1], ap[:-1], strict=True):
                    lookup[stage, group, pool, tier].update(ap=float(value), nap=float(ap[-1]))
            actual = lookup[stage, group, "owned", "0.50"] | dict(local_nap=lookup[stage, group, "raw", "0.50"]["nap"])
            desired = official["metrics"][stage, group]
            field_map = dict(predicted="candidates", signed_count_error="count_error")
            for name in ("images", "gt", "predicted", "signed_count_error", "mae", "rmse", "local_nap", "tp", "fp", "fn"):
                if not np.isclose(actual[field_map.get(name, name)], float(desired[name]), rtol=0, atol=1e-12):
                    raise ValueError(f"E40 grouped {name} parity failed for {model}/{stage}/{group}")
    return results


def draw_indices(count, draws=DRAWS):
    samples = np.random.default_rng(SEED).integers(count, size=(draws, count))
    return np.vstack((np.arange(count), samples))


def intervals(values):
    low, median, high = np.quantile(values[1:], (.025, .5, .975), axis=0)
    for item in zip(values[0], low, median, high, strict=True):
        yield dict(zip(("point", "q025", "median", "q975"), map(float, item), strict=True))


def oracle_intervals(rows, models, *, candidate="QACS", references=("S768-LN", "U768")):
    lookup = {(row["model"], row["image_id"], row["stage"], row["delta"]): row for row in rows}
    if candidate not in models:
        return
    for group in GROUPS:
        ids = [row["image_id"] for row in models[candidate] if group in ("all", row["density_group"])]
        samples = draw_indices(len(ids))
        for reference in references:
            if reference not in models:
                continue
            for stage in STAGES:
                for tier in TIERS[:-1]:
                    diffs = np.asarray([[int(lookup[candidate, image, stage, tier][field]) - int(lookup[reference, image, stage, tier][field])
                                         for field in ORACLE_METRICS] for image in ids])
                    for field, interval in zip(ORACLE_METRICS, intervals(diffs[samples].sum(axis=1)), strict=True):
                        yield dict(analysis="oracle", contrast=f"{candidate} minus {reference}", density_group=group,
                                   images=len(ids), stage=stage, pool="nested", delta=tier, metric=field) | interval


def summarize_oracle(rows):
    grouped = defaultdict(Counter)
    for row in rows:
        stats = {k: v for k, v in row.items() if isinstance(v, (int, float))}
        for group in ("all", row["density_group"]):
            grouped[row["model"], group, row["stage"], row["delta"]].update(stats | {"images": 1})
    for (model, group, stage, tier), stats in grouped.items():
        for pool in ("raw", "owned05", "owned30"):
            stats[f"{pool}_greedy_gap"] = stats[f"{pool}_max"] - stats[f"{pool}_tp"]
            stats[f"{pool}_oracle_coverage"] = stats[f"{pool}_max"] / stats["gt"] if stats["gt"] else None
        yield dict(model=model, density_group=group, stage=stage, delta=tier) | stats


def common_intervals(models, *, candidate="QACS", references=("S768-LN", "U768")):
    for group in GROUPS:
        for pool in POOLS:
            arms = {}
            for model, images in models.items():
                subset = [item for item in images if group in ("all", item["density_group"])]
                samples = draw_indices(len(subset))
                variants = {}
                for name in COMBINATIONS:
                    rank = [item["fixed"][pool][name] for item in subset]
                    values = bootstrap_ap(rank, samples) if model in (candidate, *references) else pooled(rank)[None, :]
                    if not np.allclose(values[0], pooled(rank), rtol=0, atol=1e-12):
                        raise ValueError("original/bootstrapped common-pool AP differs")
                    variants[name] = values
                before, final = ([item["ranks"][stage, pool] for item in subset] for stage in ("stage3", "final"))
                full = pooled(final) - pooled(before)
                effects = factorial_effects(variants)
                arms[model] = effects
                ident = dict(density_group=group, images=len(subset), stage="stage3_to_final", pool=pool)
                point = {key: values[0] for key, values in (variants | effects).items()}
                point.update(full_gain=full, membership_order_residual=full - point["common_gain"])
                for metric, values in point.items():
                    for tier, value in zip(TIERS, values, strict=True):
                        yield ident | dict(analysis="common_point", contrast=model, delta=tier, metric=metric, point=float(value))
            for model in references:
                if candidate not in arms or model not in arms:
                    continue
                for metric, values in arms[candidate].items():
                    for tier, interval in zip(TIERS, intervals(values - arms[model][metric]), strict=True):
                        yield ident | dict(analysis="common_contrast", contrast=f"{candidate} minus {model}", delta=tier, metric=metric) | interval
        print(f"completed paired common-pool AP for {group}", flush=True)


def choose_mechanism(paired, retention, all_present):
    primary = {(r["delta"], r["metric"]): r for r in paired if r["analysis"] == "oracle" and r["density_group"] == "high"
               and r["stage"] == "final" and r["contrast"] == "QACS minus S768-LN"}
    legitimate = sum(r["shared_legitimate_lost"] for r in retention if r["model"] == "QACS" and r["density_group"] == "high"
                     and r["pool"] == "owned" and r["delta"] == "0.50")
    if not all_present or not primary:
        return dict(decision="NONE", reason="incomplete evidence", legitimate_lost=legitimate)
    excess = primary["0.50", "owned30_fn"]["point"]
    if excess <= 0:
        return dict(decision="NONE", reason="nonpositive excess FN", excess_fn=excess, legitimate_lost=legitimate)
    checks = {}
    for metric in ("cutoff_deficit", "combined_geometry"):
        final = primary["0.50", metric]
        ratio = final["point"] / excess
        material = ratio >= .50 if metric == "cutoff_deficit" else ratio > .50
        direction = {d: primary[d, metric]["point"] for d in ("0.15", "0.25", "0.35", "0.45")}
        checks[metric] = final | dict(fraction=ratio, secondary=direction,
                                      passed=material and final["q025"] > 0 and all(value > 0 for value in direction.values())
                                      and (metric != "cutoff_deficit" or legitimate > 0))
    passing = [label for label, key in (("DQS_DESIGN_REVIEW", "cutoff_deficit"), ("GEOMETRY_DESIGN_REVIEW", "combined_geometry"))
               if checks[key]["passed"]]
    return dict(decision=passing[0] if len(passing) == 1 else "NONE", excess_fn=excess, legitimate_lost=legitimate, checks=checks)


def analyze(manifest, replay, qacs, output):
    started = monotonic()
    output.mkdir()
    plan = json_file(Path("configs/lc008a.json"))
    records, tertiles = data_inputs(manifest, plan)
    cohort = cohort_geometry(records, tertiles)
    audit = dict(base=BASE, manifest=evidence_ref(manifest), density_tertiles=tertiles, models={},
                 cpu_only=True, device_probes=0, gpu_seconds=0, forwards=0, optimizer_updates=0,
                 checkpoint_replays=0, external_download_bytes=0, new_dependencies=0)
    models, all_rows = {}, defaultdict(list)
    capacities = [dict(image_id=key, density_group=group, region=region) | stats
                  for key, (group, points, tiles, bounds) in cohort.items()
                  for region, stats in cell_capacity(points, tiles, bounds).items()]
    write_csv(output / "cell_capacity.csv", capacities)
    for model in ("S768", "U768", "S768-LN", "LCSR", "QACS"):
        rows, images = defaultdict(list), []
        try:
            local, specs, digest, official, ap = source_inputs(model, replay, qacs, list(cohort), plan)
            for spec in specs:
                image = spec["image_id"]
                group, points, tiles, bounds = cohort[image]
                data = image_inputs(local, spec)
                if (spec["density_group"] != group or spec.get("gt", len(points)) != len(points)
                        or spec.get("tiles", len(tiles)) != len(tiles)
                        or any(not np.array_equal(data[key], value) for key, value in
                               (("points", points), ("tile_bounds", tiles), ("ownership_bounds", bounds)))):
                    raise ValueError(f"candidate ledger differs from manifest geometry at {image}")
                images.append(image_reductions(data, dict(model=model, image_id=image, density_group=group), rows))
            for row in rows["owned_count"]:
                assert_image(official["images"][row["stage"], row["image_id"]], row)
            rows["density"] = grouped_metrics(model, images, rows, official, ap)
            models[model] = images
            audit["models"][model] = dict(status="verified", index_sha256=digest, images=len(specs),
                                          bytes=sum(row["bytes"] for row in specs), per_image_parity_rows=160,
                                          grouped_parity_rows=16, raw_ap_parity_delta_checks=160)
            for key, values in rows.items():
                if key != "owned_count":
                    all_rows[key].extend(values)
        except (OSError, KeyError, ValueError) as error:
            audit["models"][model] = dict(status="excluded", reason=f"{type(error).__name__}: {error}")
        print(model, audit["models"][model], flush=True)
    write_json(output / "ledger_audit.json", audit)
    for key, name in (("oracle", "oracle_decomposition.csv"), ("density", "density_summary.csv"),
                      ("retention", "per_image_retention.csv"), ("lcsr", "lcsr_same_forward.csv")):
        write_csv(output / name, all_rows[key])
    write_csv(output / "oracle_density_summary.csv", list(summarize_oracle(all_rows["oracle"])))
    for key in ("image_metrics", "spacing", "detail"):
        compact_rows(output / f"{key}.jsonl.gz", all_rows[key])
    paired = list(oracle_intervals(all_rows["oracle"], models))
    write_json(output / "mechanism_decision.json", choose_mechanism(paired, all_rows["retention"], len(models) == 5))
    paired.extend(common_intervals(models))
    write_csv(output / "paired_bootstrap.csv", paired)
    audit["cpu_archive_wall_seconds"] = round(monotonic() - started, 3)
    audit["status"] = "complete" if len(models) == 5 else "partial"
    write_json(output / "ledger_audit.json", audit)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("manifest", "replay-root", "qacs-ledger", "output"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.manifest, args.replay_root, args.qacs_ledger, args.output)


if __name__ == "__main__":
    main()
