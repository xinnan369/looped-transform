"""CPU-only archive, primary gates and exact same-forward LCSR attribution."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from loopcrowd.calibration import count_match_metrics
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.grouped_validation import summarize
from loopcrowd.lcsr_diagnostic import EPOCH, EMA_STEP, SCHEMA, STAGES, evidence_ref, views_from_union
from scripts.archive_lc007d import close_out, endpoint, stability, verify_case
from scripts.archive_lc008a import GROUPS, POOLS, image_inputs, select_pool
from scripts.lc008a2_metrics import bootstrap_ap, common_pool, encode, evaluate, memberships, pool_matches, pooled, transition
from scripts.prepare_lc007k import crop_control, assert_paired_exposure
from scripts.prepare_lc007l import ARM as LN_ARM, SCREEN as LN_SCREEN, controls
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008b2 import ARM, CASE, FREEZE, SCREEN, authorize

FLOOR, COUNT = .05, .30
TOLERANCE = 1e-12
TIERS = tuple(f"{index / 20:.2f}" for index in range(1, 11)) + ("nAP",)


def stage_arrays(data, stage):
    return tuple(data[f"{stage}_{key}"] for key in ("xy_score", "ids", "owned"))


def reductions(points, array, ids, owned):
    result = {}
    for pool in POOLS:
        mask = select_pool(array, owned, pool)
        metric = evaluate(points, array[mask], ids[mask], owned[mask])
        result[pool] = metric
    return result


def same_geometry(points, data):
    pair, ids, valid, owned = (data[f"pair_{name}"] for name in ("xy_scores", "ids", "in_frame", "owned"))
    order = np.lexsort((ids[:, 2], ids[:, 1], ids[:, 3], ids[:, 0]))
    if (pair.shape != (len(ids), 4) or not np.isfinite(pair).all() or valid.dtype != bool or owned.dtype != bool
            or (owned & ~valid).any() or not np.array_equal(order, np.arange(len(ids)))
            or len(np.unique(ids, axis=0)) != len(ids)
            or np.any((pair[:, 2:] < 0) | (pair[:, 2:] > 1))
            or np.any(np.max(pair[:, 2:], axis=1) <= float(np.float32(FLOOR)))):
        raise ValueError("invalid saved union schema, stable order or scores")
    native, final = tuple(views_from_union(pair, ids, valid, owned, FLOOR, COUNT))
    for stage, side, col in (("native_final", native, 2), ("final", final, 3)):
        xy, keys, ownership = stage_arrays(data, stage)
        if (not np.array_equal(xy, pair[side[0]][:, [0, 1, col]]) or not np.array_equal(keys, ids[side[0]])
                or not np.array_equal(ownership, owned[side[0]])
                or not np.array_equal(side[2], data[f"{stage}_out_of_frame_ids"])):
            raise ValueError("offline score union differs from the native or refined final view")
    result = {}
    for index, pool in enumerate(POOLS):
        a, b = native[index], final[index]
        for label, selected in (("full_native", a), ("full_refined", b), ("common_native", a & b),
                                ("common_refined", a & b), ("union_native", a | b), ("union_refined", a | b)):
            col = 2 if label.endswith("_native") else 3
            matches, _, _ = pool_matches(points, pair[selected][:, [0, 1, col]])
            result.setdefault(pool, {})[label] = matches
        result[pool]["membership"] = {
            "native": int(a.sum()), "refined": int(b.sum()), "common": int((a & b).sum()),
            "union": int((a | b).sum()), "entered": int((b & ~a).sum()), "exited": int((a & ~b).sum()),
            "absolute_score_delta_sum_on_common": float(np.abs(pair[a & b, 3] - pair[a & b, 2]).sum()),
            "signed_score_delta_sum_on_common": float((pair[a & b, 3] - pair[a & b, 2]).sum()),
        }
    return result


def late(points, data, stage="final"):
    before, after = (stage_arrays(data, key) for key in ("stage3", stage))
    ca, ka, oa = before
    cb, kb, ob = after
    for pool in POOLS:
        ia, ib, a, b, membership = memberships(
            (ca, encode(ka), oa), (cb, encode(kb), ob), encode(data["stage3_out_of_frame_ids"]),
            encode(data[f"{stage}_out_of_frame_ids"]), pool == "owned")
        combo = common_pool(points, ca[ia], cb[ib], a, b)
        yield pool, (combo["EE"], combo["EL"]), membership


def bound_ledger(case, history, preflight, plan, revision, *, name="lcsr_e40_ema", schema=SCHEMA,
                 history_key="lcsr_ledger_index"):
    path = case / name
    seal = read_json(path / "progress.json")
    index = path / "images.jsonl"
    run = read_json(case / "run_manifest.json")
    ckpt = case / "last.pt"
    final = history[-1]
    if (len(history) != EPOCH or seal["status"] != "complete" or seal["schema"] != schema
            or seal["epoch"] != EPOCH or seal["policy"] != "ema" or seal["ema_step"] != EMA_STEP
            or final["epoch"] != EPOCH or final["ema_step"] != EMA_STEP
            or seal["checkpoint"] != evidence_ref(ckpt) or seal["checkpoint"]["sha256"] != run["checkpoints"]["last.pt"]["sha256"]
            or seal["image_index"] != final[history_key] or evidence_ref(index) != seal["image_index"]
            or seal["code_commit"] != revision or seal["config_sha256"] != plan["recipe_sha256"]
            or seal["manifest_sha256"] != plan["manifest_sha256"]
            or any(history_key in row for row in history[:-1])):
        raise ValueError("E40 diagnostic checkpoint, history or freeze binding differs")
    files = [json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
    if ([row["image_id"] for row in files] != preflight["data"]["ordered_val_ids"]
            or seal["ordered_image_ids"] != preflight["data"]["ordered_val_ids"]
            or len(files) != 40 or seal["collected_images"] != 40 or sum(row["gt"] for row in files) != 4295):
        raise ValueError("sealed E40 validation cohort differs")
    return path, files, seal


def compare_group(actual, expected, name):
    for key in ("images", "expected_heads", "predicted_heads_on_labeled", "signed_count_error",
                "local_tp", "local_fp", "local_fn"):
        if actual[key] != expected[key]:
            raise ValueError(f"{name} grouped count differs for {key}")
    for a, b in ((actual["count"], expected["count"]),
                 (actual["nap_local_v1"]["ap_by_delta"], expected["nap_local_v1"]["ap_by_delta"])):
        if a.keys() != b.keys() or not np.allclose(list(a.values()), list(b.values()), atol=TOLERANCE, rtol=0):
            raise ValueError(f"{name} grouped AP or errors differ")
    if not np.isclose(actual["nap_local_v1"]["nap"], expected["nap_local_v1"]["nap"], atol=TOLERANCE, rtol=0):
        raise ValueError(f"{name} grouped nAP differs")


def pool_diagnostics(items):
    labels = tuple(items[0]["geometry"])
    membership = Counter()
    for row in items:
        membership.update(row["geometry"]["membership"])
    def available(values):
        return [float(value) if np.isfinite(value) else None for value in values]

    values = {label: pooled([item["geometry"][label] for item in items])
              for label in labels if label != "membership"}
    full = values["full_refined"] - values["full_native"]
    common = values["common_refined"] - values["common_native"]
    union = values["union_refined"] - values["union_native"]
    return dict(membership=membership, ap={k: available(v) for k, v in values.items()}, delta_keys=TIERS,
                full_delta=available(full), fixed_common_delta=available(common), fixed_union_delta=available(union),
                membership_order_residual=available(full-common))


def analyze(path, files, reference, reference_files, saved, historical_rows):
    rows, grouped_summary = [], {}
    official = {(item["stage"], item["image_id"]): item for item in historical_rows
                if item["epoch"] == 40 and item["policy"] == "ema"}
    if len(official) != 160 or len(files) != len(reference_files):
        raise ValueError("missing E40 per-image official rows or historical references")
    paired = {pool: [] for pool in POOLS}
    for spec, ref in zip(files, reference_files, strict=True):
        data, old = image_inputs(path, spec), image_inputs(reference, ref)
        points = data["points"]
        image_id, group = spec["image_id"], spec["density_group"]
        if (image_id != ref["image_id"] or group != ref["density_group"] or len(points) != spec["gt"]
                or any(not np.array_equal(data[key], old[key]) for key in ("points", "tile_bounds", "ownership_bounds"))):
            raise ValueError("paired historical cohort/geometry differs")
        geom = same_geometry(points, data)
        analysis = {stage: reductions(points, *stage_arrays(data, stage)) for stage in STAGES}
        for stage in STAGES:
            array, _, owned = stage_arrays(data, stage)
            active = owned & (array[:, 2] > COUNT)
            counts, = count_match_metrics(points, array[active], (COUNT,))
            identity = dict(image_id=image_id, density_group=group, gt=len(points), matches=counts)
            raw = analysis[stage]["raw"].ranked
            grouped_summary.setdefault(stage, []).append((identity, (raw.scores, raw.matched)))
            if stage != "native_final":
                past = official.pop((stage, image_id))
                if past["density_group"] != group or past["gt"] != len(points) or any(
                        counts[key] != past[key] for key in counts):
                    raise ValueError(f"new E40 saved per-image count differs for {image_id}/{stage}")
        lcsr_late = dict((p, (values, member)) for p, values, member in late(points, data))
        ref_late = dict((p, values) for p, values, _ in late(points, old))
        for pool in POOLS:
            paired[pool].append(dict(image_id=image_id, density_group=group, geometry=geom[pool],
                                     current=lcsr_late[pool][0], historical=ref_late[pool]))
        a, b = (analysis[key]["owned"] for key in ("stage3", "final"))
        ca, ka, oa = stage_arrays(data, "stage3")
        cb, kb, ob = stage_arrays(data, "final")
        ia, ib, common_a, common_b, membership = memberships(
            (ca, encode(ka), oa), (cb, encode(kb), ob), encode(data["stage3_out_of_frame_ids"]),
            encode(data["final_out_of_frame_ids"]), True)
        counts = list(transition(points, ca[ia], cb[ib], a, b, common_a, common_b, membership))[-1]
        rows.append(dict(image_id=image_id, density_group=group, owned_stage3_to_final=counts,
                         scope={pool: pool_diagnostics([paired[pool][-1]]) for pool in POOLS},
                         stage_fp={stage: {pool: evaluation.rows[-1] for pool, evaluation in values.items()}
                                   for stage, values in analysis.items()}))
    if official:
        raise ValueError("unreconciled official E40 image rows")
    metrics = {}
    for stage, items in grouped_summary.items():
        metrics[stage] = {}
        for group in GROUPS:
            rows_rank = [(r, v) for r, v in items if group == "all" or r["density_group"] == group]
            current = summarize(*zip(*rows_rank))
            metrics[stage][group] = current
            if stage != "native_final":
                expected = saved[stage] if group == "all" else saved[stage]["density_groups"][group]
                compare_group(current, expected, f"{stage}/{group}")
    # Bootstrap matrices reuse the same cluster positions across four score
    # conditions and the reference. Stable tie order is kept by bootstrap_ap.
    samples = np.random.default_rng(2000).integers(len(files), size=(2000, len(files)))
    intervals, geometry = {}, {}
    for pool, items in paired.items():
        geometry[pool] = {group: pool_diagnostics(
            [r for r in items if group == "all" or r["density_group"] == group]) for group in GROUPS}
        differences, points_estimate = {}, {}
        for key in ("current", "historical"):
            first, second = zip(*(row[key] for row in items), strict=True)
            point = pooled(second) - pooled(first)
            generated = tuple(bootstrap_ap(list(values), np.vstack((np.arange(len(files)), samples)))
                              for values in (first, second))
            contrast = generated[1] - generated[0]
            if not np.allclose(point, contrast[0], rtol=0, atol=TOLERANCE):
                raise ValueError("late score-effect bootstrap and official pooled matcher differ")
            differences[key], points_estimate[key] = contrast[1:], point
        draws = differences["current"] - differences["historical"]
        quantiles = np.quantile(draws, (.025, .50, .975), axis=0)
        intervals[pool] = {tier: {"candidate_score_effect": points_estimate["current"][i],
                                 "historical_score_effect": points_estimate["historical"][i],
                                 "difference": points_estimate["current"][i] - points_estimate["historical"][i],
                                 "q025": quantiles[0, i], "median": quantiles[1, i], "q975": quantiles[2, i]}
                           for i, tier in enumerate(TIERS)}
    owned_transitions = {g: Counter() for g in GROUPS}
    for row in rows:
        for group in ("all", row["density_group"]):
            owned_transitions[group].update(row["owned_stage3_to_final"])
    return dict(geometry=geometry, official_and_native_grouped=metrics, stage3_to_final_score_effect=intervals,
                owned_stage3_to_final_delta50=owned_transitions,
                bootstrap_seed=2000, bootstrap_draws=2000, per_image=rows)


def decision(training, metrics, controls, rules):
    primary = lambda rows: endpoint(rows, rules["analysis_epochs"], "ema", "final", "all")
    current = primary(metrics)
    stable = stability(training, metrics, rules)
    originals = {name: primary(table["metrics"]) for name, table in controls.items()}
    u768 = originals["U768"]
    if any(not np.isclose(u768[field], rules[f"u768_{field}"], rtol=0, atol=TOLERANCE)
           for field in ("rmse", "fp", "fn")) or abs(u768["local_nap"] - rules["u768_nap"]) > TOLERANCE:
        raise ValueError("frozen U768 scientific reference differs")
    passed = dict(mae=current["mae"] <= rules["u768_mae_max"], nap=current["local_nap"] > rules["u768_nap"],
                  stability=stable["passed"],
                  **{key: current[key] <= rules[f"{key}_ratio"] * rules[f"u768_{key}"] for key in ("rmse", "fp", "fn")})
    return dict(decision="pass" if all(passed.values()) else "fail", checks=passed, candidate=current, stability=stable,
                controls=originals, deltas={k: {m: current[m] - v for m, v in ref.items()}
                                            for k, ref in originals.items()},
                historical_stability={k: stability(v["training"], v["metrics"], rules)
                                      for k, v in controls.items()},
                raw_improvement=dict(mae=current["mae"] < rules["raw_mae_strict_max"],
                                     nap=current["local_nap"] > rules["raw_nap_strict_min"]))


def archive(root, output, reference):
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
        preflight = read_json(run / "preflight_cpu.json")
        if preflight["plan_sha256"] != file_sha(SCREEN) or progress.get("source_tree") != owner["source_tree"]:
            raise ValueError("archived launch plan or source tree differs")
        verified, training, metrics, images, _ = verify_case(
            case, 42, ARM, plan, preflight, preflight["exposure"], complete, revision, depth_calls=4)
        evidence["case"] = verified
        if training:
            assert_paired_exposure(preflight["exposure"][:len(training)], training)
            for name, records in (("training", training), ("metrics", metrics), ("images", images)):
                write_csv(output / f"{name}.csv", records)
        if not complete:
            raise ValueError("training did not complete under the frozen scope")
        history = read_json(case / "history.json")
        path, files, seal = bound_ledger(case, history, preflight, plan, revision)
        evidence["e40_sealed_ledger"] = seal
        require_file(reference / "parity.json", plan["reference_parity_sha256"])
        ref = read_json(reference / "parity.json")
        results = analyze(path, files, reference, ref["files"], history[-1]["ema_validation"], images)
        grouped = results["official_and_native_grouped"]
        gains = {}
        for group in GROUPS:
            current = (grouped["final"][group]["nap_local_v1"]["nap"] -
                       grouped["stage3"][group]["nap_local_v1"]["nap"])
            old = ref["metrics"]["final"][group]["local_nap"] - ref["metrics"]["stage3"][group]["local_nap"]
            gains[group] = dict(candidate=current, historical_ln=old, difference=current-old)
        results["full_raw_stage3_to_final_gain"] = gains
        write_json(output / "score_attribution.json", results)
        (s, _), (u, _) = controls(read_json(LN_SCREEN))
        ln, _ = crop_control(HISTORY, LN_HASHES, LN_ARM)
        historic = {"S768": s, "U768": u, "S768-LN": ln}
        science = decision(training, metrics, historic, plan["decision"])
        write_json(output / "decision.json", science)
        tables = {ARM: metrics} | {key: table["metrics"] for key, table in historic.items()}
        write_csv(output / "endpoints.csv", [
            dict(arm=arm, window=window, policy="ema", stage=stage, density_group=group) |
            endpoint(table, epochs, "ema", stage, group)
            for arm, table in tables.items()
            for window, epochs in (("E36-40", plan["decision"]["analysis_epochs"]), ("E40", [40]))
            for stage in STAGES[:-1] for group in GROUPS])
        evidence["status"] = "COMPLETE / READY_FOR_REVIEW"
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
        evidence.update(status="BLOCKED / PARTIAL_EVIDENCE_ARCHIVED", reason=f"{type(error).__name__}: {error}")
    finally:
        evidence["available_run_evidence"] = {
            path.relative_to(root).as_posix(): evidence_ref(path)
            for path in (root / "exit_status.txt", root / "runner.log", run / "queue_progress.json",
                         run / "gpu_phases.jsonl", case / "history.json", case / "interrupted.pt",
                         case / "lcsr_e40_ema" / "progress.json", case / "lcsr_e40_ema" / "images.jsonl")
            if path.is_file()}
        evidence["archived_files"] = {path.name: evidence_ref(path) for path in output.iterdir() if path.is_file()}
        write_json(output / "evidence.json", evidence)
    return evidence["status"].startswith("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--reference-ln", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not archive(args.run_root, args.output, args.reference_ln):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
