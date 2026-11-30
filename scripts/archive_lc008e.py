"""CPU reconciliation for a separately authorized, sealed DQS single run."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.grouped_validation import DQS_FUSED_METRIC
from loopcrowd.inference import fused_dqs_candidates
from loopcrowd.lcsr_diagnostic import DQS_SCHEMA, evidence_ref
from loopcrowd.metrics import point_spacing
from loopcrowd.targets import DQS_AUXILIARY_WEIGHT, DQS_LOSS_FIELDS, DQS_NEGATIVE_WEIGHT
from scripts.archive_lc007d import close_out, endpoint, verify_case
from scripts.archive_lc008a import GROUPS, STAGES, image_inputs
from scripts.archive_lc008b2 import TIERS, TOLERANCE, bound_ledger, decision
from scripts.archive_lc008c import collect
from scripts.archive_lc008d import (
    assert_image, cohort_geometry, common_intervals, compact_rows, draw_indices, grouped_metrics, image_reductions,
    intervals, oracle_intervals, summarize_oracle,
)
from scripts.lc008a2_metrics import bootstrap_ap, moment_summary, moments, pool_matches, pooled
from scripts.prepare_lc007k import assert_paired_exposure, crop_control
from scripts.prepare_lc007l import ARM as LN_ARM, SCREEN as LN_SCREEN, controls
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import SCREEN as REPLAY_SCREEN, data_inputs, read_csv
from scripts.run_lc008c import historical_candidate_files
from scripts.run_lc008e import ARM, CASE, FREEZE, LEDGER, SCREEN, authorize


def fusion_rows(data, label):
    """Measure ordering and assignment on the same raw native IDs and XY."""
    points, presence, q = (data[k] for k in ("points", "final_xy_score", "final_quality"))
    if q.shape != (len(presence),) or q.dtype != np.float32 or not np.isfinite(q).all() or ((q < 0) | (q > 1)).any():
        raise ValueError("invalid quality vector in sealed DQS ledger")
    fused = fused_dqs_candidates(presence, q)
    if not np.array_equal(fused[:, 2], data["final_fused_score"]):
        raise ValueError("sealed fused scores do not reconstruct as FP32 p*q")
    p_ranked, p_order, p_matches = pool_matches(points, presence)
    s_ranked, s_order, s_matches = pool_matches(points, fused)
    p_pos, s_pos = np.argsort(p_order), np.argsort(s_order)
    displacement = p_pos - s_pos
    p_match, s_match = p_matches[:, p_pos], s_matches[:, s_pos]
    spacing = point_spacing(points)
    rows = []
    for tier, (p_gt, s_gt) in enumerate(zip(p_match, s_match, strict=True)):
        p_tp, s_tp = p_gt >= 0, s_gt >= 0
        row = label | dict(delta=TIERS[tier], candidates=len(q), gt=len(points), p_tp=int(p_tp.sum()), s_tp=int(s_tp.sum()),
                           tp_to_fp=int((p_tp & ~s_tp).sum()), fp_to_tp=int((~p_tp & s_tp).sum()),
                           reassigned_tp=int((p_tp & s_tp & (p_gt != s_gt)).sum()),
                           gt_lost=int(np.setdiff1d(p_gt[p_tp], s_gt[s_tp]).size),
                           gt_recovered=int(np.setdiff1d(s_gt[s_tp], p_gt[p_tp]).size))
        for ranking, assigned in (("p", p_gt), ("fused", s_gt)):
            tp = assigned >= 0
            for name, mask in (("tp", tp), ("fp", ~tp)):
                prefix = f"{ranking}_{name}"
                row.update({f"{prefix}_n": int(mask.sum()), f"{prefix}_p_sum": float(presence[mask, 2].sum()),
                            f"{prefix}_q_sum": float(q[mask].astype(float).sum()),
                            f"{prefix}_s_sum": float(fused[mask, 2].sum()),
                            f"{prefix}_promoted": int((displacement[mask] > 0).sum()),
                            f"{prefix}_rank_gain_sum": int(displacement[mask].sum())})
            distance = np.linalg.norm(presence[tp, :2] - points[assigned[tp]], axis=1) / spacing[assigned[tp]]
            for field, values in (("p", presence[:, 2]), ("q", q), ("s", fused[:, 2])):
                row.update({f"{ranking}_{field}_distance_{k}": v for k, v in moments(values[tp].astype(float), distance).items()})
        rows.append(row)
    return rows, (p_ranked, s_ranked)


def fusion_groups(images, per_image, archived):
    summary, bootstrap = [], []
    for group in GROUPS:
        subset = [rank for label, rank in images if group in ("all", label["density_group"])]
        rank_p, rank_s = map(list, zip(*subset))
        scores = pooled(rank_p), pooled(rank_s)
        expected = archived if group == "all" else archived["density_groups"][group]
        samples = draw_indices(len(subset))
        estimates = bootstrap_ap(rank_s, samples) - bootstrap_ap(rank_p, samples)
        for view, metric in zip(scores, ("nap_local_v1", DQS_FUSED_METRIC), strict=True):
            before = expected[metric]
            if not np.allclose(view, list(before["ap_by_delta"].values()) + [before["nap"]], rtol=0, atol=TOLERANCE):
                raise ValueError(f"E40 fused or p-only AP differs for {group}")
        if not np.allclose(estimates[0], scores[1] - scores[0], rtol=0, atol=TOLERANCE):
            raise ValueError("fused AP bootstrap lost native tie order")
        for tier, interval in zip(TIERS, intervals(estimates), strict=True):
            bootstrap.append(dict(density_group=group, images=len(subset), delta=tier, **interval))
        for tier, p, s in zip(TIERS, *scores, strict=True):
            stats = Counter()
            for row in per_image:
                if row["delta"] == tier and group in ("all", row["density_group"]):
                    stats.update({k: v for k, v in row.items() if isinstance(v, (int, float))})
            correlations = {}
            if stats:
                for name in ("p", "fused"):
                    for field in ("p", "q", "s"):
                        correlations.update(moment_summary(stats, f"{name}_{field}_distance"))
            summary.append(dict(density_group=group, images=len(subset), delta=tier, presence_ap=float(p), fused_ap=float(s))
                           | dict(stats) | correlations)
    return summary, bootstrap


def historical_models(plan, cohort, current, *, candidate="DQS"):
    models, missing = {candidate: current}, {}
    geometry = [dict(image_id=key, density_group=g, points=p, tile_bounds=t, ownership_bounds=b)
                for key, (g, p, t, b) in cohort.items()]
    for name, ref in plan["references"].items():
        try:
            path, files = historical_candidate_files(ref, list(cohort))
            images, fixed = collect(path, files, geometry)
            models[name] = [dict(image_id=row["image_id"], density_group=row["density_group"], fixed=variants,
                                 ranks={key: value.ranked for key, value in row["metrics"].items()})
                            for row, variants in zip(images, fixed, strict=True)]
        except (OSError, ValueError, KeyError) as error:
            missing[name] = f"{type(error).__name__}: {error}"
    return models, missing


def diagnostic(path, files, history, official, manifest, plan, output):
    records, tertiles = data_inputs(manifest, read_json(REPLAY_SCREEN))
    cohort = cohort_geometry(records, tertiles)
    rows, images, fusion, fusion_ranks = defaultdict(list), [], [], []
    archived = history["ema_validation"]
    for spec in files:
        image = spec["image_id"]
        group, points, tiles, bounds = cohort[image]
        data = image_inputs(path, spec)
        if (spec["density_group"] != group or spec["gt"] != len(points) or spec["tiles"] != len(tiles)
                or any(not np.array_equal(data[key], value) for key, value in
                       (("points", points), ("tile_bounds", tiles), ("ownership_bounds", bounds)))):
            raise ValueError("DQS ledger does not match original validation geometry")
        label = dict(model="DQS", image_id=image, density_group=group)
        images.append(image_reductions(data, label, rows))
        observed, rank = fusion_rows(data, label)
        fusion.extend(observed)
        fusion_ranks.append((label, rank))
    for row in rows["owned_count"]:
        assert_image(official["images"][row["stage"], row["image_id"]], row)
    expected_ap = {}
    for stage in STAGES:
        for group in GROUPS:
            saved = archived[stage] if group == "all" else archived[stage]["density_groups"][group]
            rank = saved["nap_local_v1"]
            expected_ap[stage, group] = list(rank["ap_by_delta"].values()) + [rank["nap"]]
    density = grouped_metrics("DQS", images, rows, official, expected_ap)
    fusion_grouped, paired_fusion = fusion_groups(fusion_ranks, fusion, archived["final"])
    for name, table in (("e40_density", density), ("e40_fusion_per_image", fusion), ("e40_fusion_grouped", fusion_grouped),
                        ("e40_fusion_bootstrap", paired_fusion), ("e40_nested_oracle", rows["oracle"]),
                        ("e40_nested_density", list(summarize_oracle(rows["oracle"]))), ("e40_retention", rows["retention"])):
        write_csv(output / f"{name}.csv", table)
    compact_rows(output / "e40_shared_candidates.jsonl.gz", rows["detail"])
    models, missing = historical_models(plan, cohort, images)
    prior = Path("reports/LC-008D/oracle_decomposition.csv")
    frozen = read_json(prior.with_name("freeze_manifest.json"))["artifacts"][prior.name]
    require_file(prior, frozen["sha256"], frozen["bytes"])
    prior_rows = [row for row in read_csv(prior) if row["model"] in models]
    diagnostics = list(oracle_intervals(rows["oracle"] + prior_rows, models, candidate="DQS", references=tuple(plan["references"])))
    diagnostics.extend(common_intervals(models, candidate="DQS", references=("S768-LN", "U768", "LCSR", "QACS")))
    write_csv(output / "e40_paired_bootstrap.csv", diagnostics)
    return missing


def epoch_evidence(history, training, rules):
    fused = []
    for row, batch in zip(history, training, strict=True):
        parts = {key: row[key] for key in DQS_LOSS_FIELDS}
        if (not all(np.isfinite(v) and v >= 0 for v in parts.values())
                or not np.isclose(parts["dqs_quality_loss"], parts["dqs_positive_loss"] + DQS_NEGATIVE_WEIGHT * parts["dqs_negative_loss"], atol=1e-6)
                or not np.isclose(parts["dqs_total_final_loss"], row["final_loss"] + DQS_AUXILIARY_WEIGHT * parts["dqs_quality_loss"], atol=1e-6)):
            raise ValueError("archived DQS epoch objectives do not reconcile")
        batch.update(parts)
        if row["epoch"] in rules["analysis_epochs"]:
            final = row["ema_validation"]["final"]
            for group in GROUPS:
                bucket = final if group == "all" else final["density_groups"][group]
                p, s = (bucket[k] for k in ("nap_local_v1", DQS_FUSED_METRIC))
                for view in (p, s):
                    if (view["ap_by_delta"].keys() != p["ap_by_delta"].keys() or len(view["ap_by_delta"]) != 10
                            or not np.isclose(view["nap"], mean(view["ap_by_delta"].values()), rtol=0, atol=TOLERANCE)):
                        raise ValueError("invalid late diagnostic AP coverage or nAP")
                for delta, ap_p in p["ap_by_delta"].items():
                    ap_s = s["ap_by_delta"][delta]
                    if not 0 <= ap_s <= 1:
                        raise ValueError("invalid fused diagnostic AP")
                    fused.append(dict(epoch=row["epoch"], density_group=group, delta=delta, presence_ap=ap_p, fused_ap=ap_s))
                fused.append(dict(epoch=row["epoch"], density_group=group, delta="nAP", presence_ap=p["nap"], fused_ap=s["nap"]))
    return fused


def archive(root, manifest, output):
    output.mkdir()
    plan = read_json(SCREEN)
    run, case = root / "run", root / "run/train" / CASE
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
        verified, training, metrics, images, _ = verify_case(case, 42, ARM, plan, audit, audit["exposure"], complete, revision, depth_calls=4)
        evidence["case"] = verified
        if training:
            assert_paired_exposure(audit["exposure"][:len(training)], training)
            for name, records in (("training", training), ("metrics", metrics), ("images", images)):
                write_csv(output / f"{name}.csv", records)
            history = read_json(case / "history.json")
            fused = epoch_evidence(history, training, plan["decision"])
            write_csv(output / "training.csv", training)
            if fused:
                write_csv(output / "late_ema_fused_ap.csv", fused)
        if not complete or not training or len(fused) != 220:
            raise ValueError("single run or late fused metrics did not finish under the frozen scope")
        path, files, seal = bound_ledger(case, history, audit, plan, revision, name=LEDGER, schema=DQS_SCHEMA,
                                         history_key="dqs_ledger_index")
        evidence["e40_sealed_ledger"] = seal
        (s, _), (u, _) = controls(read_json(LN_SCREEN))
        ln, _ = crop_control(HISTORY, LN_HASHES, LN_ARM)
        historical = {"S768": s, "U768": u, "S768-LN": ln}
        for name, folder in (("LCSR", "LC-008B2"), ("QACS", "LC-008C")):
            saved = Path("reports", folder, "training_results")
            index = read_json(saved / "index.json")["files"]
            for field in ("metrics.csv", "training.csv"):
                require_file(saved / field, index[field]["sha256"], index[field]["bytes"])
            historical[name] = {field: read_csv(saved / f"{field}.csv") for field in ("metrics", "training")}
        rules = plan["decision"]
        outcome = decision(training, metrics, historical, rules)
        loss_by_epoch = {row["epoch"]: row["dqs_total_final_loss"] for row in training}
        before, after = (mean(loss_by_epoch[e] for e in rules[k]) for k in ("loss_reference_epochs", "analysis_epochs"))
        outcome["total_final_objective"] = dict(reference=before, late=after, relative_change=(after-before)/before if before > 0 else None)
        write_json(output / "decision.json", outcome)
        tables = {ARM: metrics} | {name: item["metrics"] for name, item in historical.items()}
        write_csv(output / "endpoints.csv", [dict(arm=arm, window=window, stage=stage, density_group=group)
                  | endpoint(table, epochs, "ema", stage, group) for arm, table in tables.items()
                  for window, epochs in (("E36-40", rules["analysis_epochs"]), ("E40", [40]))
                  for stage in STAGES for group in GROUPS])
        official = {name: {(row["stage"], row[key]): row for row in rows if row["epoch"] == 40 and row["policy"] == "ema"}
                    for name, key, rows in (("metrics", "density_group", metrics), ("images", "image_id", images))}
        evidence["unavailable_historical"] = diagnostic(path, files, history[-1], official, manifest, plan, output)
        evidence["status"] = "COMPLETE / READY_FOR_REVIEW"
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
        evidence.update(status="BLOCKED / PARTIAL_EVIDENCE_ARCHIVED", reason=f"{type(error).__name__}: {error}")
    finally:
        evidence["available_run_evidence"] = {p.relative_to(root).as_posix(): evidence_ref(p) for p in (
            root / "exit_status.txt", root / "runner.log", run / "queue_progress.json", run / "gpu_phases.jsonl",
            case / "history.json", case / "interrupted.pt", case / LEDGER / "progress.json", case / LEDGER / "images.jsonl") if p.is_file()}
        evidence["archived_files"] = {p.name: evidence_ref(p) for p in output.iterdir() if p.is_file()}
        write_json(output / "evidence.json", evidence)
    return evidence["status"].startswith("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("run-root", "manifest", "output"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    args = parser.parse_args()
    if not archive(args.run_root, args.manifest, args.output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
