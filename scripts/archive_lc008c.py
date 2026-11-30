"""CPU-only archive and predeclared QACS score/geometry diagnostics."""

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from loopcrowd.calibration import count_match_metrics
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.grouped_validation import summarize
from loopcrowd.lcsr_diagnostic import QACS_SCHEMA, STAGES as ALL_STAGES, evidence_ref
from loopcrowd.metrics import NAP_THRESHOLDS, point_spacing
from scripts.archive_lc007d import close_out, endpoint, verify_case
from scripts.archive_lc008a import BINS, GROUPS, POOLS, image_inputs, select_pool
from scripts.archive_lc008b2 import TIERS, TOLERANCE, bound_ledger, compare_group, decision, stage_arrays
from scripts.lc008a2_metrics import bootstrap_ap, common_pool, encode, evaluate, memberships, moment_summary, pooled, transition
from scripts.prepare_lc007k import crop_control, assert_paired_exposure
from scripts.prepare_lc007l import ARM as LN_ARM, SCREEN as LN_SCREEN, controls
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import git, read_json
from scripts.run_lc008c import ARM, CASE, FREEZE, LEDGER, SCREEN, authorize, historical_candidate_files
from scripts.run_lc008a import read_csv

STAGES = ALL_STAGES[:-1]
COUNT = .30
HISTORICAL_LCSR = Path("reports/LC-008B2/training_results")


def per_image(data):
    points = data["points"]
    spacing = point_spacing(points)
    reductions, diagnostics = {}, {}
    transitions, factorial = {}, {}
    for stage in STAGES:
        array, ids, owned = stage_arrays(data, stage)
        for pool in POOLS:
            mask = select_pool(array, owned, pool)
            values, keys, ownership = array[mask], ids[mask], owned[mask]
            info = evaluate(points, values, keys, ownership)
            reductions[stage, pool] = info
            last = info.assignments[-1]
            tp = last >= 0
            sep = {}
            for key, selection in (("tp", tp), ("fp", ~tp)):
                scores = values[selection, 2]
                sep[key] = dict(n=len(scores), sum=float(scores.sum()), square_sum=float(scores @ scores),
                                bins=np.bincount(np.searchsorted(BINS, scores, side="left") - 1,
                                                 minlength=4).tolist())
            targets = last[tp]
            distance = np.linalg.norm(values[tp, :2] - points[targets], axis=1) / spacing[targets]
            sep["matched_normalized_distance_bins"] = np.histogram(distance, bins=(0., *NAP_THRESHOLDS))[0].tolist()
            diagnostics[stage, pool] = sep
    ca, ka, oa = stage_arrays(data, "stage3")
    cb, kb, ob = stage_arrays(data, "final")
    for pool in POOLS:
        ia, ib, a, b, membership = memberships(
            (ca, encode(ka), oa), (cb, encode(kb), ob), encode(data["stage3_out_of_frame_ids"]),
            encode(data["final_out_of_frame_ids"]), pool == "owned")
        change = transition(points, ca[ia], cb[ib], reductions["stage3", pool], reductions["final", pool], a, b, membership)
        transitions[pool] = dict(zip(TIERS[:-1], change, strict=True))
        factorial[pool] = common_pool(points, ca[ia], cb[ib], a, b)
    return reductions, diagnostics, transitions, factorial


def score_groups(pairs):
    output = {}
    for kind in ("tp", "fp"):
        rows = [pair[kind] for pair in pairs]
        n = sum(row["n"] for row in rows)
        mean = sum(row["sum"] for row in rows) / n if n else None
        variance = max(0., sum(row["square_sum"] for row in rows) / n - mean**2) if n else None
        output[kind] = dict(n=n, mean=mean, standard_deviation=float(np.sqrt(variance)) if n else None,
                            bins=[sum(row["bins"][i] for row in rows) for i in range(4)])
    output["matched_normalized_distance_bins"] = [
        sum(row["matched_normalized_distance_bins"][i] for row in pairs) for i in range(len(NAP_THRESHOLDS))]
    return output


def factorial_effects(values):
    ee, le, el, ll = (values[k] for k in ("EE", "LE", "EL", "LL"))
    return {"coordinate": le-ee, "score": el-ee, "interaction": ll-le-el+ee, "common_gain": ll-ee}


def paired_effects(sources, draws=2000):
    count = len(sources["QACS"])
    indices = np.random.default_rng(2000).integers(count, size=(draws, count))
    samples = np.vstack((np.arange(count), indices))
    results = {}
    for pool in POOLS:
        variants = {}
        points = {}
        for name, images in sources.items():
            table = {k: [image[pool][k] for image in images] for k in ("EE", "LE", "EL", "LL")}
            variants[name] = factorial_effects({k: bootstrap_ap(vals, samples) for k, vals in table.items()})
            points[name] = factorial_effects({k: pooled(vals) for k, vals in table.items()})
            if any(not np.allclose(values[0], points[name][key], rtol=0, atol=TOLERANCE)
                   for key, values in variants[name].items()):
                raise ValueError("paired AP resampling differs from the original matcher")
        scopes = {}
        for name, metrics in variants.items():
            comparisons = metrics if name == "QACS" else {m: variants["QACS"][m] - values for m, values in metrics.items()}
            label = name if name == "QACS" else f"QACS minus {name}"
            scopes[label] = {}
            for key, values in comparisons.items():
                low, mid, high = np.quantile(values[1:], (.025, .50, .975), axis=0)
                scopes[label][key] = {tier: dict(point=values[0, i], q025=low[i], median=mid[i], q975=high[i])
                                      for i, tier in enumerate(TIERS)}
        results[pool] = scopes
    return dict(seed=2000, draws=draws, image_clusters=count, comparison=results)


def aggregate(images):
    by_group = {}
    for group in GROUPS:
        subset = [item for item in images if group == "all" or item["density_group"] == group]
        by_group[group] = {}
        for stage in STAGES:
            by_group[group][stage] = {}
            for pool in POOLS:
                key = stage, pool
                entries = [row["metrics"][key] for row in subset]
                stats = Counter()
                for info in entries:
                    stats.update(info.rows[-1])
                true_positives, n, gt = (stats[k] for k in ("original_tp", "candidates", "gt"))
                fp = n - true_positives
                err = [r.ranked.gt - r.rows[-1]["candidates"] for r in entries]
                by_group[group][stage][pool] = dict(
                    ap_by_delta_and_nap=pooled([info.ranked for info in entries]).tolist(),
                    gt=gt, count=n, tp=true_positives, fp=fp, fn=gt-true_positives,
                    precision=true_positives/n if n else None, recall=true_positives/gt if gt else None,
                    count_error=n-gt, mae=float(np.abs(err).mean()),
                    duplicate_same_tile=stats["original_duplicate_same_tile"],
                    duplicate_cross_tile=stats["original_duplicate_cross_tile"],
                    background=stats["original_background"],
                    score_separation_delta50=score_groups([row["scores"][key] for row in subset]),
                    **moment_summary(stats, "assigned"), **moment_summary(stats, "nearest"))
        by_group[group]["transitions"] = {}
        for pool in POOLS:
            by_group[group]["transitions"][pool] = {}
            for tier in TIERS[:-1]:
                counts = Counter()
                for row in subset:
                    counts.update(row["transitions"][pool][tier])
                by_group[group]["transitions"][pool][tier] = counts
    return by_group


def verify_official(images, history, original_rows):
    expected = {(row["stage"], row["image_id"]): row for row in original_rows
                if row["epoch"] == 40 and row["policy"] == "ema"}
    for stage in STAGES:
        rows, ranked = [], []
        for image in images:
            i = expected.pop((stage, image["image_id"]))
            r, = count_match_metrics(image["points"], image["owned_final_views"][stage], (COUNT,))
            if i["density_group"] != image["density_group"] or i["gt"] != len(image["points"]) or any(
                    i[key] != value for key, value in r.items()):
                raise ValueError("saved E40 per-image rows differ from native candidate arrays")
            rows.append(dict(gt=i["gt"], image_id=i["image_id"], density_group=i["density_group"], matches=r))
            raw = image["metrics"][stage, "raw"].ranked
            ranked.append((raw.scores, raw.matched))
        for group in GROUPS:
            subset = [j for j, row in enumerate(rows) if group == "all" or row["density_group"] == group]
            summary = summarize([rows[j] for j in subset], [ranked[j] for j in subset])
            archived = history[stage] if group == "all" else history[stage]["density_groups"][group]
            compare_group(summary, archived, f"{stage}/{group}")
    if expected:
        raise ValueError("unreconciled E40 official rows")


def collect(path, files, geometry=None):
    data, fixed = [], []
    for i, spec in enumerate(files):
        arrays = image_inputs(path, spec)
        if (len(arrays["points"]) != spec.get("gt", len(arrays["points"]))
                or len(arrays["tile_bounds"]) != spec.get("tiles", len(arrays["tile_bounds"]))):
            raise ValueError("candidate ledger GT or tile denominator differs")
        if geometry is not None and (spec["image_id"] != geometry[i]["image_id"]
                                     or spec["density_group"] != geometry[i]["density_group"]
                                     or any(not np.array_equal(arrays[k], geometry[i][k])
                                            for k in ("points", "tile_bounds", "ownership_bounds"))):
            raise ValueError("historical reference image, density, GT or geometry differs")
        metrics, scores, changes, combos = per_image(arrays)
        label = dict(image_id=spec["image_id"], density_group=spec["density_group"])
        owned_views = {}
        for stage in STAGES:
            arr, _, own = stage_arrays(arrays, stage)
            owned_views[stage] = arr[select_pool(arr, own, "owned")]
        data.append(label | dict(metrics=metrics, scores=scores, transitions=changes, owned_final_views=owned_views)
                    | {key: arrays[key] for key in ("points", "tile_bounds", "ownership_bounds")})
        fixed.append(combos)
    return data, fixed


def mechanism(path, files, plan, order, history, official):
    current, variants = collect(path, files)
    verify_official(current, history, official)
    records = {"QACS": aggregate(current)}
    matched = {"QACS": variants}
    missing = {}
    for name, ref in plan["references"].items():
        try:
            local, entries = historical_candidate_files(ref, order)
            sample, matched[name] = collect(local, entries, current)
            records[name] = aggregate(sample)
        except (OSError, ValueError) as error:
            missing[name] = str(error)
            matched.pop(name, None)
    return dict(delta_keys=TIERS, score_bin_edges=BINS, grouped=records, unavailable_historical=missing,
                same_seed_noncontemporaneous=True, bootstrap=paired_effects(matched),
                per_image_qacs=[dict(image_id=row["image_id"], density_group=row["density_group"],
                                     transitions=row["transitions"]) for row in current])


def archive(root, output):
    output.mkdir()
    plan = read_json(SCREEN)
    run = root / "run"
    case = run / "train" / CASE
    evidence = {}
    try:
        owner, progress, phases, runtime = close_out(root, plan, config_path=SCREEN, allow_truncated_tail=True)
        revision = owner["code_commit"]
        authorize(owner, plan, file_sha(SCREEN), revision, git("rev-parse", f"{revision}^{{tree}}"), file_sha(FREEZE))
        evidence.update(execution=runtime | progress, phases=phases)
        complete = progress["execution"] == "completed"
        audit = read_json(run / "preflight_cpu.json")
        if audit["plan_sha256"] != file_sha(SCREEN) or progress["source_tree"] != owner["source_tree"]:
            raise ValueError("runtime plan or source tree differs")
        verified, training, metrics, images, _ = verify_case(
            case, 42, ARM, plan, audit, audit["exposure"], complete, revision, depth_calls=4)
        evidence["case"] = verified
        if training:
            assert_paired_exposure(audit["exposure"][:len(training)], training)
            for name, records in (("training", training), ("metrics", metrics), ("images", images)):
                write_csv(output / f"{name}.csv", records)
        if not complete:
            raise ValueError("single run did not finish under the frozen scope")
        history = read_json(case / "history.json")
        path, files, seal = bound_ledger(case, history, audit, plan, revision, name=LEDGER, schema=QACS_SCHEMA,
                                         history_key="qacs_ledger_index")
        evidence["e40_sealed_ledger"] = seal
        write_json(output / "mechanism.json", mechanism(path, files, plan, audit["data"]["ordered_val_ids"],
                                                       history[-1]["ema_validation"], images))
        (s, _), (u, _) = controls(read_json(LN_SCREEN))
        ln, _ = crop_control(HISTORY, LN_HASHES, LN_ARM)
        lcsr = {key: read_csv(HISTORICAL_LCSR / f"{key}.csv") for key in ("metrics", "training")}
        historic = {"S768": s, "U768": u, "S768-LN": ln, "LCSR": lcsr}
        outcome = decision(training, metrics, historic, plan["decision"])
        write_json(output / "decision.json", outcome)
        tables = {ARM: metrics} | {key: value["metrics"] for key, value in historic.items()}
        write_csv(output / "endpoints.csv", [
            dict(arm=arm, window=window, policy="ema", stage=stage, density_group=group)
            | endpoint(table, epochs, "ema", stage, group)
            for arm, table in tables.items()
            for window, epochs in (("E36-40", plan["decision"]["analysis_epochs"]), ("E40", [40]))
            for stage in STAGES for group in GROUPS])
        evidence["status"] = "COMPLETE / READY_FOR_REVIEW"
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
        evidence.update(status="BLOCKED / PARTIAL_EVIDENCE_ARCHIVED", reason=f"{type(error).__name__}: {error}")
    finally:
        evidence["available_run_evidence"] = {
            path.relative_to(root).as_posix(): evidence_ref(path)
            for path in (root / "exit_status.txt", root / "runner.log", run / "queue_progress.json",
                         run / "gpu_phases.jsonl", case / "history.json", case / "interrupted.pt",
                         case / LEDGER / "progress.json", case / LEDGER / "images.jsonl") if path.is_file()}
        evidence["archived_files"] = {p.name: evidence_ref(p) for p in output.iterdir() if p.is_file()}
        write_json(output / "evidence.json", evidence)
    return evidence["status"].startswith("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not archive(args.run_root, args.output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
