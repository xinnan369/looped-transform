"""CPU close-out for the final LCPR attempt, including the mandatory stop decision."""

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.special import expit

from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import LCPR_SCHEMA, evidence_ref
from scripts.archive_lc007d import close_out, endpoint, verify_case
from scripts.archive_lc008a import GROUPS, POOLS, STAGES, image_inputs
from scripts.archive_lc008b2 import TIERS, bound_ledger, decision
from scripts.archive_lc008d import (
    assert_image, cohort_geometry, common_intervals, draw_indices, grouped_metrics,
    image_reductions, intervals, oracle_intervals, summarize_oracle,
)
from scripts.archive_lc008e import historical_models
from scripts.lc008a2_metrics import bootstrap_ap, pool_matches, pooled
from scripts.lc008d_retention import check_ids
from scripts.prepare_lc007k import assert_paired_exposure, crop_control
from scripts.prepare_lc007l import ARM as LN_ARM, SCREEN as LN_SCREEN, controls
from scripts.prepare_lc008b1 import HISTORY, LN_HASHES
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import git, read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import SCREEN as REPLAY_SCREEN, data_inputs, read_csv
from scripts.run_lc008f import ARM, CASE, FREEZE, LEDGER, SCREEN, authorize


def coordinate_rows(data, stage, points, label):
    xy, p, ids, visible, owned = (data[f"{stage}_pair_{k}"] for k in ("xy", "p", "ids", "visible", "owned"))
    check_ids(ids, len(data["tile_bounds"]))
    n = len(ids)
    if (xy.shape != (n, 2, 2) or p.shape != (n,) or visible.shape != (n, 2) or owned.shape != (n, 2)
            or visible.dtype != bool or owned.dtype != bool or (owned & ~visible).any()
            or not np.isfinite(p).all() or ((p <= .05) | (p > 1)).any()):
        raise ValueError("LCPR paired coordinate ledger is malformed")
    tiles, bounds = data["tile_bounds"][ids[:, 0]], data["ownership_bounds"][ids[:, 0]]
    if f"{stage}_pair_native_logits" in data:
        native, residual, actual = (data[f"{stage}_pair_{key}"] for key in ("native_logits", "residual_logits", "refined_offsets"))
        if (any(a.shape != (n, 2) or a.dtype != np.float32 or not np.isfinite(a).all()
                for a in (native, residual, actual)) or (np.abs(residual) > .5).any()
                or not np.allclose(actual, expit(native + residual), rtol=0, atol=2e-7)):
            raise ValueError("HQR captured logit state or bounded refinement differs")
        cell = ids[:, [2, 1]].astype(np.float32)
        absolute = np.stack(((cell + actual) * 4, (cell + expit(native)) * 4), axis=1)
        if not np.allclose(xy, absolute.astype(float) + tiles[:, None, :2], rtol=0, atol=1e-4):
            raise ValueError("HQR captured coordinate states do not reconstruct the paired views")
    valid = ((xy >= tiles[:, None, :2]) & (xy < tiles[:, None, 2:])).all(axis=-1)
    correct_owned = valid & ((xy >= bounds[:, None, :2]) & (xy < bounds[:, None, 2:])).all(axis=-1)
    native_available = np.isfinite(xy[:, 1]).all(axis=-1)
    refined = visible[:, 0]
    if (not np.array_equal(visible, valid) or not np.array_equal(owned, correct_owned)
            or not np.array_equal(ids[refined], data[f"{stage}_ids"])
            or not np.array_equal(ids[~refined], data[f"{stage}_out_of_frame_ids"])
            or not np.array_equal(owned[refined, 0], data[f"{stage}_owned"])
            or not np.array_equal(np.column_stack((xy[refined, 0], p[refined])), data[f"{stage}_xy_score"])):
        raise ValueError("LCPR paired ledger does not reconstruct official coordinates, membership or probabilities")
    summaries, ranked = [], {}
    for pool in POOLS:
        pool_mask = visible if pool == "raw" else owned & (p[:, None] > .30)
        # IDs with unavailable coordinates are omitted from the contrast on both sides.
        mask = pool_mask & native_available[:, None]
        common = mask.all(axis=1)
        membership = dict(union_ids=n, unavailable_native=int((~native_available).sum()),
                          refined_excluded_unavailable=int((pool_mask[:, 0] & ~native_available).sum()),
                          refined_candidates=int(mask[:, 0].sum()), native_candidates=int(mask[:, 1].sum()),
                          fixed_common=int(common.sum()), refined_only=int((mask[:, 0] & ~mask[:, 1]).sum()),
                          native_only=int((mask[:, 1] & ~mask[:, 0]).sum()),
                          common_distance_pixels_sum=float(np.linalg.norm(xy[common, 0]-xy[common, 1], axis=1).sum()))
        ranked[pool] = {key: pool_matches(points, np.column_stack((xy[selection, side], p[selection])))[0]
                        for key, selection, side in (("full_refined", mask[:, 0], 0), ("full_native", mask[:, 1], 1),
                                                     ("common_refined", common, 0), ("common_native", common, 1))}
        for tier, delta in enumerate(TIERS[:-1]):
            stats = {f"{key}_tp": int(r.matched[tier].sum()) for key, r in ranked[pool].items()}
            summaries.append(label | dict(stage=stage, pool=pool, delta=delta, gt=len(points)) | membership | stats)
    return summaries, ranked


def compare_geometry(images, stages=("stage3", "final")):
    for stage in stages:
        for group in GROUPS:
            subset = [rank[stage] for label, rank in images if group in ("all", label["density_group"])]
            draw = draw_indices(len(subset))
            for pool in POOLS:
                values, points = {}, {}
                for key in ("full_refined", "full_native", "common_refined", "common_native"):
                    rows = [r[pool][key] for r in subset]
                    values[key] = bootstrap_ap(rows, draw)
                    points[key] = pooled(rows)
                    if not np.allclose(values[key][0], points[key], rtol=0, atol=1e-12):
                        raise ValueError("LCPR coordinate bootstrap differs from original matcher")
                full = values["full_refined"] - values["full_native"]
                common = values["common_refined"] - values["common_native"]
                for metric, estimates in (("full_geometry_difference", full), ("fixed_common_geometry_difference", common),
                                          ("membership_order_residual", full-common)):
                    for delta, interval in zip(TIERS, intervals(estimates), strict=True):
                        yield dict(stage=stage, density_group=group, images=len(subset), pool=pool, delta=delta,
                                   metric=metric) | interval


def native_diagnostic(path, files, history, official, plan, manifest, output, *, candidate="LCPR",
                      pair_stages=("stage3", "final"), extra_oracles=(), per_image_metrics=False):
    records, tertiles = data_inputs(manifest, read_json(REPLAY_SCREEN))
    cohort = cohort_geometry(records, tertiles)
    rows, images, pairs, pair_rows = defaultdict(list), [], [], []
    for spec in files:
        key = spec["image_id"]
        group, points, tiles, bounds = cohort[key]
        data = image_inputs(path, spec)
        if (spec["density_group"] != group or spec["gt"] != len(points) or spec["tiles"] != len(tiles)
                or any(not np.array_equal(data[k], v) for k, v in zip(("points", "tile_bounds", "ownership_bounds"),
                                                                     (points, tiles, bounds), strict=True))):
            raise ValueError("LCPR E40 candidate arrays differ from frozen validation geometry")
        label = dict(model=candidate, image_id=key, density_group=group)
        images.append(image_reductions(data, label, rows, early_transition=True))
        entries = {}
        for stage in pair_stages:
            table, entries[stage] = coordinate_rows(data, stage, points, label)
            pair_rows.extend(table)
        pairs.append((label, entries))
    for row in rows["owned_count"]:
        assert_image(official["images"][row["stage"], row["image_id"]], row)
    expected = {}
    for stage in STAGES:
        full = history["ema_validation"][stage]
        for group in GROUPS:
            raw = (full if group == "all" else full["density_groups"][group])["nap_local_v1"]
            expected[stage, group] = list(raw["ap_by_delta"].values()) + [raw["nap"]]
    density = grouped_metrics(candidate, images, rows, official, expected)
    for name, table in (("e40_density", density), ("e40_nested_oracle", rows["oracle"]),
                        ("e40_nested_density", list(summarize_oracle(rows["oracle"]))), ("e40_retention", rows["retention"]),
                        ("e40_early_retention", rows["early_retention"]), ("e40_geometry_per_image", pair_rows),
                        ("e40_geometry_bootstrap", list(compare_geometry(pairs, pair_stages)))):
        write_csv(output / f"{name}.csv", table)
    if per_image_metrics:
        write_csv(output / "e40_candidate_image_metrics.csv", rows["image_metrics"])
    models, missing = historical_models(plan, cohort, images, candidate=candidate)
    prior = Path("reports/LC-008D/oracle_decomposition.csv")
    dqs = Path("reports/LC-008E/training_results/e40_nested_oracle.csv")
    for source, expected in ((prior, read_json(prior.with_name("freeze_manifest.json"))["artifacts"][prior.name]),
                             *((path, read_json(path.with_name("index.json"))["files"][path.name])
                               for path in (dqs, *extra_oracles))):
        require_file(source, expected["sha256"], expected["bytes"])
    prior_rows = [row for path in (prior, dqs, *extra_oracles) for row in read_csv(path) if row["model"] in models]
    paired = list(oracle_intervals(rows["oracle"] + prior_rows, models, candidate=candidate, references=tuple(plan["references"])))
    references = tuple(model for model in plan["references"] if model != "S768")
    paired.extend(common_intervals(models, candidate=candidate, references=references))
    # Reuse the same factorial reducer for midpoint→stage 3 in the candidate.
    earlier = [row | {"fixed": row["early_fixed"], "ranks": {(left, pool): row["ranks"][right, pool]
               for pool in POOLS for left, right in (("stage3", "early"), ("final", "stage3"))}} for row in images]
    early = [row | {"stage": "midpoint_to_stage3"} for row in common_intervals({candidate: earlier}, candidate=candidate, references=())]
    write_csv(output / "e40_paired_bootstrap.csv", paired + early)
    return missing


def historical_tables():
    (s, _), (u, _) = controls(read_json(LN_SCREEN))
    ln, _ = crop_control(HISTORY, LN_HASHES, LN_ARM)
    tables = {"S768": s, "U768": u, "S768-LN": ln}
    for model, folder in (("LCSR", "LC-008B2"), ("QACS", "LC-008C"), ("DQS", "LC-008E")):
        directory = Path("reports", folder, "training_results")
        index = read_json(directory / "index.json")["files"]
        for name in ("metrics.csv", "training.csv"):
            require_file(directory / name, index[name]["sha256"], index[name]["bytes"])
        tables[model] = {name: read_csv(directory / f"{name}.csv") for name in ("metrics", "training")}
    return tables


def archive(root, manifest, output):
    output.mkdir()
    plan = read_json(SCREEN)
    run, case = root / "run", root / "run/train" / CASE
    evidence = {"next_execution": "STOP", "max_additional_attempts": 0}
    try:
        owner, progress, phases, runtime = close_out(root, plan, config_path=SCREEN, allow_truncated_tail=True)
        revision = owner["code_commit"]
        authorize(owner, plan, file_sha(SCREEN), revision, git("rev-parse", f"{revision}^{{tree}}"), file_sha(FREEZE))
        evidence.update(execution=runtime | progress, phases=phases)
        done = progress["execution"] == "completed"
        audit = read_json(run / "preflight_cpu.json")
        if audit["plan_sha256"] != file_sha(SCREEN) or progress["source_tree"] != owner["source_tree"]:
            raise ValueError("LCPR archive plan or source differs")
        verified, train, metrics, images, _ = verify_case(case, 42, ARM, plan, audit, audit["exposure"], done, revision, depth_calls=4)
        evidence["case"] = verified
        if train:
            assert_paired_exposure(audit["exposure"][:len(train)], train)
            for name, rows in (("training", train), ("metrics", metrics), ("images", images)):
                write_csv(output / f"{name}.csv", rows)
        if not done or not train:
            raise ValueError("the final authorized attempt ended before a complete screen")
        history = read_json(case / "history.json")
        path, files, seal = bound_ledger(case, history, audit, plan, revision, name=LEDGER, schema=LCPR_SCHEMA,
                                         history_key="lcpr_ledger_index")
        evidence["e40_sealed_ledger"] = seal
        rules = plan["decision"]
        historical = historical_tables()
        outcome = decision(train, metrics, historical, rules)
        outcome["next_execution"] = "STOP"
        write_json(output / "decision.json", outcome)
        tables = {ARM: metrics} | {model: table["metrics"] for model, table in historical.items()}
        write_csv(output / "endpoints.csv", [dict(arm=arm, window=window, policy="ema", stage=stage, density_group=group)
                  | endpoint(table, epochs, "ema", stage, group) for arm, table in tables.items()
                  for window, epochs in (("E36-40", rules["analysis_epochs"]), ("E40", [40]))
                  for stage in STAGES for group in GROUPS])
        official = {name: {(row["stage"], row[key]): row for row in rows if row["epoch"] == 40 and row["policy"] == "ema"}
                    for name, key, rows in (("metrics", "density_group", metrics), ("images", "image_id", images))}
        evidence["unavailable_historical"] = native_diagnostic(path, files, history[-1], official, plan, manifest, output)
        evidence["status"] = "COMPLETE / READY_FOR_REVIEW"
        evidence["scientific_stop"] = "ONE_SEED_PASS" if outcome["decision"] == "pass" else "JOINT_GATE_FAIL"
    except (OSError, ValueError, KeyError, RuntimeError, TypeError, IndexError) as error:
        evidence.update(status="BLOCKED / PARTIAL_EVIDENCE_ARCHIVED", scientific_stop="INCOMPLETE",
                        reason=f"{type(error).__name__}: {error}")
    finally:
        evidence["available_run_evidence"] = {p.relative_to(root).as_posix(): evidence_ref(p) for p in (
            root / "runner.log", root / "exit_status.txt", run / "queue_progress.json", run / "gpu_phases.jsonl",
            case / "history.json", case / "interrupted.pt", case / LEDGER / "progress.json", case / LEDGER / "images.jsonl") if p.is_file()}
        evidence["archived_files"] = {p.name: evidence_ref(p) for p in output.iterdir() if p.is_file()}
        write_json(output / "evidence.json", evidence)
    return evidence["status"].startswith("COMPLETE")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("run-root", "manifest", "output"):
        parser.add_argument(f"--{field}", type=Path, required=True)
    args = parser.parse_args()
    if not archive(args.run_root, args.manifest, args.output):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
