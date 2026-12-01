"""Reconcile and compare the fixed LC-009C splice using sealed CPU arrays."""

import argparse
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import write_json
from loopcrowd.metrics import NAP_THRESHOLDS, count_metrics, point_spacing
from scripts.archive_lc008a import COUNT, image_inputs
from scripts.archive_lc008b2 import TIERS, stage_arrays
from scripts.archive_lc008d import cohort_geometry, draw_indices, intervals
from scripts.lc008a2_metrics import bootstrap_ap, evaluate, pooled
from scripts.lc008d_retention import check_stage, nested_oracle
from scripts.lc009c_input_audit import SPECS, audit, fingerprint
from scripts.prepare_lc007k import UNSHARED_ARM, crop_control
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import SCREEN, data_inputs, read_csv
from scripts.run_lc008c import historical_candidate_files


PARENTS = tuple(SPECS)
MIX = "COUNTERFACTUAL_GT_ROUTED_NOT_MODEL"
GROUPS = ("all", "low", "mid", "high")
EPOCHS = tuple(range(36, 41))
FROZEN = dict(nap=.353256598881246, lower=0., mae=18.155, rmse=23.222588272729265,
              fp=1730, fn=1224.8, cv=.04555234370687862)
COUNT_KEYS = ("predicted", "gt", "signed_count_error", "mae", "rmse", "tp", "fp", "fn")
ORIGINAL = ("tp", "background", "duplicate_same_tile", "duplicate_cross_tile")
GATE_OUTCOMES = ("DENSITY_COMPLEMENTARITY_SUPPORTED_FOR_DESIGN_REVIEW",
                 "DENSITY_COMPLEMENTARITY_INSUFFICIENT / STOP_DA_PRS_PROPOSAL")


def donor(group):
    return {"low": "HQR-PRS", "mid": "HQR-PRS", "high": "HQR"}[group]


def splice(parents, groups):
    return [parents[donor(group)][i] for i, group in enumerate(groups)]


def assert_fields(actual, expected, fields, label):
    for key in fields:
        if not np.isclose(float(actual[key]), float(expected[key]), rtol=0, atol=1e-12):
            raise ValueError(f"{label} differs at {key}")


def subset(rows, group):
    return [row for row in rows if group == "all" or row["density_group"] == group]


def summarize(rows):
    count = count_metrics([row["predicted"] for row in rows], [row["gt"] for row in rows])
    return dict(images=len(rows), **count) | {
        key: sum(row[key] for row in rows) for key in COUNT_KEYS if key not in count
    }


def late_average(epochs):
    mae = [row["mae"] for row in epochs]
    return {key: mean(row[key] for row in epochs) for key in COUNT_KEYS} | {"mae_cv": stdev(mae) / mean(mae)}


def diagnostic_decision(nap, paired_lower, late):
    nap = float(nap)
    criteria = dict(A=nap > FROZEN["nap"], B=paired_lower > FROZEN["lower"],
                    C=late["mae"] <= FROZEN["mae"] and late["rmse"] <= FROZEN["rmse"],
                    D={key: late["mae_cv" if key == "cv" else key] < FROZEN[key] for key in ("fp", "fn", "cv")})
    supported = all(criteria[key] for key in ("A", "B", "C"))
    return dict(status="COMPLETE / READY_FOR_REVIEW", scientific_decision=GATE_OUTCOMES[0 if supported else 1],
                diagnostic_checks=criteria, observed=dict(nap=nap, hqr_nap_paired_lower=paired_lower, late=late),
                thresholds=FROZEN, late_window_mixed_ap_nap="NOT_COMPUTABLE", next_execution="STOP")


def archive_inputs(plan, cohort, evidence):
    tables, ledgers = {}, {}
    for model, (idx, native, digest, seal_file) in SPECS.items():
        path, specs = historical_candidate_files(
            dict(index=idx, directory=str(Path(native).parent), sha256=digest), list(cohort))
        checkpoint = plan["cases"]["U768"] if model == "U768" else None
        if checkpoint is None:
            archive = Path(seal_file).parent
            index = read_json(archive / "index.json")["files"]
            seal_index = index["e40_seal.json"]
            require_file(Path(seal_file), seal_index["sha256"], seal_index["bytes"])
            saved = read_json(Path(seal_file))
            if (read_json(path / "progress.json") != saved
                    or (saved["status"], saved["epoch"], saved["policy"], saved["ema_step"]) != ("complete", 40, "ema", 7200)
                    or saved["manifest_sha256"] != plan["manifest_sha256"]
                    or saved["ordered_image_ids"] != list(cohort)):
                raise ValueError(f"{model} native completion seal differs")
            checkpoint_path = path.parent / "last.pt"
            end = saved["checkpoint"]
            require_file(checkpoint_path, end["sha256"], end["bytes"])
            tables[model] = {}
            for kind in ("training", "images", "metrics"):
                name = f"{kind}.csv"
                require_file(archive / name, index[name]["sha256"], index[name]["bytes"])
                tables[model][kind] = read_csv(archive / name)
        else:
            archive = Path(checkpoint["archive"])
            source = read_json(Path("configs/lc007l_loopnorm.json"))["u768_sha256"]
            if source["epoch_index.csv"] != checkpoint["index_sha256"] or source["run_evidence.json"] != checkpoint["evidence_sha256"]:
                raise ValueError("U768 published references disagree")
            tables[model], _ = crop_control(archive, source, UNSHARED_ARM)
            checkpoint_path = Path(checkpoint["path"])
            end = dict(sha256=checkpoint["sha256"], bytes=checkpoint["bytes"])
            if read_json(Path(idx))["checkpoint_sha256"] != end["sha256"]:
                raise ValueError("U768 replay checkpoint reference differs")
            require_file(checkpoint_path, end["sha256"], end["bytes"])
        if len(tables[model]["training"]) != 40 or tables[model]["training"][-1]["checkpoint_sha256"] != end["sha256"]:
            raise ValueError(f"{model} training table checkpoint differs")
        evidence[model] = dict(checkpoint=end, files_verified=len(specs), bytes_verified=sum(item["bytes"] for item in specs),
                               tables={key:fingerprint(archive / f"{key}.csv") for key in tables[model]})
        ledgers[model] = path, specs
    return tables, ledgers


def image_statistics(path, item, canonical):
    image = item["image_id"]
    group, points, tiles, bounds = canonical
    data = image_inputs(path, item)
    if item["density_group"] != group or any(
        not np.array_equal(data[key], value) for key, value in
        (("points", points), ("tile_bounds", tiles), ("ownership_bounds", bounds))
    ):
        raise ValueError(f"{image} frozen GT, density or tile geometry differs")
    array, ids, owned = stage_arrays(data, "final")
    check_stage(data, "final", array, ids, owned)
    active = owned & (array[:, 2] > COUNT)
    reduced, scores = {}, {}
    for pool, mask in (("raw", np.ones(len(array), dtype=bool)), ("owned", active)):
        reduced[pool] = evaluate(points, array[mask], ids[mask], owned[mask])
        scores[pool] = array[mask, 2].copy()
    deficits = list(nested_oracle(points, array, owned, reduced["raw"], reduced["owned"]))
    last = reduced["owned"].rows[-1]
    predicted, tp, gt = last["candidates"], last["original_tp"], len(points)
    return dict(image_id=image, density_group=group, gt=gt, predicted=predicted,
                signed_count_error=predicted-gt, tp=tp, fp=predicted-tp, fn=gt-tp, deficits=deficits,
                ranked=reduced["raw"].ranked, raw_rows=reduced["raw"].rows, owned_rows=reduced["owned"].rows, scores=scores)


def indexed_rows(table, epoch, key):
    rows = [r for r in table if (int(r["epoch"]), r["policy"], r["stage"]) == (epoch, "ema", "final")]
    indexed = {row[key]:row for row in rows}
    if len(indexed) != len(rows):
        raise ValueError("duplicate final validation row")
    return indexed


def image_counts(table, cohort, epoch):
    source = indexed_rows(table, epoch, "image_id")
    if list(source) != list(cohort):
        raise ValueError("archived image cohort or order differs")
    counts = []
    for image, row in source.items():
        group, points, *_ = cohort[image]
        result = {key:int(row[column]) for key, column in (
            ("gt","gt"), ("predicted","predicted"), ("signed_count_error","count_error"),
            ("tp","local_tp"), ("fp","local_fp"), ("fn","local_fn"))}
        if (row["density_group"] != group or result["gt"] != len(points)
                or result["tp"] + result["fn"] != result["gt"]
                or result["tp"] + result["fp"] != result["predicted"]
                or result["predicted"] - result["gt"] != result["signed_count_error"]
                or int(row["abs_count_error"]) != abs(result["signed_count_error"])):
            raise ValueError(f"archived {image} E{epoch} count identity differs")
        counts.append(result | dict(image_id=image, density_group=group))
    return counts


def verify_parents(results, tables, comparisons):
    expected_nap = {"HQR":.34637437904981605, "HQR-PRS":.3474656420281552, "U768":FROZEN["nap"]}
    ap = {}
    u_parity = read_json(Path(SPECS["U768"][0]))["metrics"]["final"]
    for name in PARENTS:
        saved = indexed_rows(tables[name]["metrics"], 40, "density_group")
        for group in GROUPS:
            rows = subset(results[name], group)
            assert_fields(summarize(rows), saved[group], COUNT_KEYS, f"{name}/{group} E40 counts")
            values = pooled([row["ranked"] for row in rows])
            ap[name, group] = values
            assert_fields({"local_nap":values[-1]}, saved[group], ("local_nap",), f"{name}/{group} E40 nAP")
            for delta, value in zip(TIERS, values, strict=True):
                matches = comparisons["HQR" if name == "HQR-PRS" else name, group, delta]
                expected = matches["prs_ap" if name == "HQR-PRS" else "reference_ap"]
                if not np.isclose(value, float(expected), rtol=0, atol=1e-12):
                    raise ValueError(f"{name}/{group} AP parity differs at {delta}")
            if name == "U768":
                assert_fields(dict(zip((f"{d:g}" for d in NAP_THRESHOLDS), values[:-1], strict=True)),
                              u_parity[group]["ap_by_delta"], u_parity[group]["ap_by_delta"], f"{name}/{group} replay AP")
        if not np.isclose(ap[name,"all"][-1], expected_nap[name], rtol=0, atol=1e-12):
            raise ValueError(f"{name} frozen overall E40 nAP differs")
    return ap


def count_draws(rows, samples):
    error, fp, fn = (np.asarray([row[key] for row in rows])[samples] for key in ("signed_count_error","fp","fn"))
    return dict(mae=np.abs(error).mean(1), rmse=np.sqrt(np.square(error).mean(1)), fp=fp.sum(1), fn=fn.sum(1))


def paired_results(results, ap, comparisons):
    output = []
    for group in GROUPS:
        grouped = {name:subset(rows, group) for name, rows in results.items()}
        samples = draw_indices(len(grouped[MIX]))
        draws = {name:bootstrap_ap([row["ranked"] for row in rows], samples) for name, rows in grouped.items()}
        for name, series in draws.items():
            np.testing.assert_allclose(series[0], ap[name, group], atol=1e-12, rtol=0)
        for ref in PARENTS:
            for delta, summary in zip(TIERS, intervals(draws[MIX]-draws[ref]), strict=True):
                output.append(dict(reference=ref, density_group=group, metric="raw_ap", delta=delta) | summary)
        for ref in ("HQR", "U768"):
            for delta, summary in zip(TIERS, intervals(draws["HQR-PRS"]-draws[ref]), strict=True):
                assert_fields(summary, comparisons[ref, group, delta], ("point","q025","median","q975"),
                              f"archived parent bootstrap {ref}/{group}/{delta}")
        if group == "all":
            mix = count_draws(grouped[MIX], samples)
            for ref in PARENTS:
                parent = count_draws(grouped[ref], samples)
                for key in mix:
                    summary, = intervals((mix[key]-parent[key])[:, None])
                    output.append(dict(reference=ref, density_group=group, metric=key, delta="") | summary)
    return output


def diagnostic_tables(results, ap):
    counts, aps, deficits, profiles = [], [], [], []
    for name, rows in results.items():
        for group in GROUPS:
            selected = subset(rows, group)
            label = dict(model=name, density_group=group)
            counts.append(label | summarize(selected) | {
                f"{pool}_{key}":sum(row[f"{pool}_rows"][-1][f"original_{key}"] for row in selected)
                for pool in ("raw","owned") for key in ORIGINAL
            })
            for delta, value in zip(TIERS, ap[name, group], strict=True):
                aps.append(label | dict(delta=delta, ap=value,
                                         **({f"minus_{p}":value-ap[p,group][TIERS.index(delta)] for p in PARENTS}
                                            if name == MIX else {})))
            for tier, delta in enumerate(TIERS[:-1]):
                totals = Counter()
                for row in selected:
                    totals.update(row["deficits"][tier])
                deficits.append(label | {"delta":delta} | totals)
            for pool in ("raw","owned"):
                scores = np.concatenate([r["scores"][pool] for r in selected])
                quantiles = dict(zip(("p05","p50","p95"), np.quantile(scores, (.05,.50,.95)), strict=True))
                for tier, delta in enumerate(TIERS[:-1]):
                    ms = [r[f"{pool}_rows"][tier] for r in selected]
                    n = sum(r["assigned_n"] for r in ms)
                    tp_p = sum(r["assigned_x"] for r in ms)
                    profiles.append(label | dict(pool=pool, delta=delta, candidates=len(scores), **quantiles,
                                         tp=n, fp=len(scores)-n, mean_tp_score=tp_p/n if n else None,
                                         mean_fp_score=(scores.sum()-tp_p)/(len(scores)-n) if len(scores)>n else None,
                                         mean_tp_normalized_distance=sum(r["assigned_y"] for r in ms)/n if n else None))
    return dict(e40_counts=counts, e40_ap=aps, e40_deficits=deficits, e40_score_profiles=profiles)


def late_window(tables, cohort):
    result, means, images = [], {}, []
    for epoch in EPOCHS:
        parents = {name:image_counts(tables[name]["images"], cohort, epoch) for name in PARENTS}
        for name in PARENTS:
            expected = indexed_rows(tables[name]["metrics"], epoch, "density_group")
            for group in GROUPS:
                assert_fields(summarize(subset(parents[name], group)), expected[group], COUNT_KEYS, f"{name}/{group} E{epoch}")
        choices = parents | {MIX:splice(parents, [row[0] for row in cohort.values()])}
        for name, rows in choices.items():
            images.extend(dict(model=name, window="late", epoch=epoch, **row) for row in rows)
            for group in GROUPS:
                result.append(dict(model=name, density_group=group, epoch=epoch) | summarize(subset(rows, group)))
    for name in (*PARENTS, MIX):
        for group in GROUPS:
            summary = late_average([row for row in result if row["model"] == name and row["density_group"] == group])
            means[name,group] = dict(model=name, density_group=group, epoch="E36-40_mean", **summary)
    return result + list(means.values()), means, images


def execute(manifest, output):
    start = perf_counter()
    output.mkdir()
    evidence = audit(Path.cwd())
    primary = None
    try:
        if evidence["status"] == "BLOCKED":
            raise ValueError("frozen index binding failed")
        plan = read_json(SCREEN)
        records, tertiles = data_inputs(manifest, plan)
        cohort = cohort_geometry(records, tertiles)
        group_gt = {group:sum(len(v[1]) for v in cohort.values() if v[0] == group) for group in GROUPS[1:]}
        if group_gt != {"low":566, "mid":1511, "high":2218}:
            raise ValueError("frozen density GT totals differ")
        evidence["cohort"] = dict(images=len(cohort), gt_by_group=group_gt, density_tertiles=tertiles,
                                  spacing_sha256=json_digest([[image,point_spacing(row[1]).tolist()] for image,row in cohort.items()]))
        evidence["verified_archives"] = {}
        tables, ledgers = archive_inputs(plan, cohort, evidence["verified_archives"])
        res = {}
        for name, (path, items) in ledgers.items():
            source = image_counts(tables[name]["images"], cohort, 40)
            res[name] = []
            for item, expected in zip(items, source, strict=True):
                row = image_statistics(path, item, cohort[item["image_id"]])
                evidence["candidate_arrays_loaded"] += 1
                assert_fields(row, expected, ("gt","predicted","signed_count_error","tp","fp","fn"), f"{name}/{item['image_id']}")
                res[name].append(row)
        compare_path = Path(SPECS["HQR-PRS"][0]).parent / "e40_final_ap_comparisons.csv"
        compare_meta = read_json(compare_path.with_name("index.json"))["files"][compare_path.name]
        require_file(compare_path, compare_meta["sha256"], compare_meta["bytes"])
        comparisons = {(r["reference"],r["density_group"],r["delta"]):r for r in read_csv(compare_path)}
        ap = verify_parents(res, tables, comparisons)
        evidence["parent_e40_parity"] = "PASS"
        late, means, late_images = late_window(tables, cohort)
        res[MIX] = splice(res, [row[0] for row in cohort.values()])
        for group in GROUPS:
            selected = subset(res[MIX], group)
            ap[MIX,group] = pooled([row["ranked"] for row in selected])
            if group != "all":
                parent = donor(group)
                if any(a is not b for a,b in zip(selected, subset(res[parent], group), strict=True)):
                    raise ValueError("splice is not an exact parent subgroup")
                np.testing.assert_array_equal(ap[MIX,group], ap[parent,group])
        paired = paired_results(res, ap, comparisons)
        lower = next(p["q025"] for p in paired if (p["reference"],p["density_group"],p["delta"]) == ("HQR","all","nAP"))
        primary = diagnostic_decision(ap[MIX,"all"][-1], lower, means[MIX,"all"])
        images = [dict(model=name, window="E40", epoch=40,
                       **{k: row[k] for k in ("image_id","density_group","gt","predicted","signed_count_error","tp","fp","fn")})
                  for name, rows in res.items() for row in rows]
        image_table = images + late_images
        by_key = {(r["model"],r["window"],r["epoch"],r["image_id"]):r for r in image_table}
        for row in image_table:
            if row["model"] == MIX:
                row["selected_parent"] = donor(row["density_group"])
                for name in PARENTS:
                    parent = by_key[name,row["window"],row["epoch"],row["image_id"]]
                    for key in ("predicted","fp","fn"):
                        row[f"{key}_minus_{name}"] = row[key] - parent[key]
        artifacts = diagnostic_tables(res, ap) | dict(per_image=image_table, paired_bootstrap=paired, late_count_window=late)
        for name, table in artifacts.items():
            write_csv(output / f"{name}.csv", table)
        evidence.update(status="COMPLETE", parent_bootstrap_parity="PASS", splice_subgroup_parity="PASS",
                        bootstrap=dict(seed=2000, draws=2000, unit="paired image cluster"))
    except (OSError, ValueError, KeyError, TypeError, AssertionError, StopIteration) as error:
        evidence.update(status="BLOCKED", reason=f"{type(error).__name__}: {error}")
        primary = dict(status="BLOCKED", scientific_decision="NOT_EVALUATED", reason=evidence["reason"])
    evidence["total_elapsed_seconds"] = perf_counter()-start
    write_json(output / "input_audit.json", evidence)
    write_json(output / "decision.json", primary)
    return evidence["status"] == "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return 0 if execute(args.manifest, args.output) else 2


if __name__ == "__main__":
    raise SystemExit(main())
