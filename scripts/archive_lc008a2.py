"""Analyze retained LC-008A identity ledgers without opening any model or GPU."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
from pathlib import Path

import numpy as np

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.metrics import count_metrics
from scripts.archive_lc008a import GROUPS, POOLS, image_inputs, select_pool
from scripts.lc008a2_metrics import (COMBINATIONS, DELTAS, bootstrap_ap, common_pool, encode, evaluate,
                                     memberships, moment_summary, pooled, transition)
from scripts.lc008a_geometry import tile_bounds
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import e40_rows, require_file
from scripts.run_lc008a import CASES, COUNT, FLOOR, SCREEN, STAGES, data_inputs, read_csv

PARENT = "aa5b51fac869ec38a3e2c76eb0e9366e79f973c3"
EVIDENCE = Path("reports/LC-008A/results")
LATE = (("early", "stage3"), ("stage3", "final"))
TOLERANCE = 1e-12
TIERS = [f"{value:.2f}" for value in DELTAS] + ["nAP"]
EPOCH = 40
BOOTSTRAP_SEED = 2000
BOOTSTRAP_DRAWS = 2000


def close(actual, expected, label):
    if not np.allclose(actual, expected, rtol=0, atol=TOLERANCE):
        raise ValueError(f"{label}: archived and recomputed values differ")


def hashed(path):
    return dict(bytes=path.stat().st_size, sha256=file_sha(path))


def validate_ids(ids, tiles):
    if (ids.ndim != 2 or ids.shape[1] != 4 or not np.issubdtype(ids.dtype, np.integer)
            or (ids < 0).any() or (ids >= [tiles, 128, 128, 2]).any()
            or len(np.unique(encode(ids))) != len(ids)):
        raise ValueError("missing, invalid or duplicate native candidate identity")


def native_arrays(sample, record):
    points = np.asarray(record.points, dtype=float).reshape(-1, 2)
    boxes, ownership = tile_bounds(record.image_width, record.image_height)
    geometry = {"points": points, "tile_bounds": boxes, "ownership_bounds": ownership}
    if any(not np.array_equal(sample[key], value) for key, value in geometry.items()):
        raise ValueError(f"retained GT or tile geometry changed for {record.image_id}")
    stages, boundaries = {}, {}
    for stage in STAGES:
        fields = tuple(f"{stage}_{key}" for key in ("xy_score", "ids", "owned", "out_of_frame_ids"))
        missing = set(fields).difference(sample)
        if missing:
            raise ValueError(f"native identity evidence unavailable: {sorted(missing)}")
        candidates, ids, owned, outside = (sample[f"{stage}_{key}"]
                                           for key in ("xy_score", "ids", "owned", "out_of_frame_ids"))
        validate_ids(ids, len(boxes))
        validate_ids(outside, len(boxes))
        if (candidates.shape != (len(ids), 3) or owned.shape != (len(ids),) or owned.dtype != bool
                or not np.isfinite(candidates).all() or not ((candidates[:, 2] > FLOOR) & (candidates[:, 2] <= 1)).all()
                or np.intersect1d(encode(ids), encode(outside)).size):
            raise ValueError(f"missing or invalid native scores/ownership at {record.image_id}/{stage}")
        tile, row, col, slot = ids.T
        lower = boxes[tile, :2] + np.column_stack((col, row)) * 4
        xy = candidates[:, :2]
        own = ownership[tile]
        order = ((tile * 2 + slot) * 128 + row) * 128 + col
        if (not (np.diff(order) > 0).all() or not ((xy >= lower) & (xy <= lower + 4)).all()
                or not (xy < boxes[tile, 2:]).all()
                or not np.array_equal(owned, ((xy >= own[:, :2]) & (xy < own[:, 2:])).all(axis=1))):
            raise ValueError(f"native order, cell or ownership changed at {record.image_id}/{stage}")
        stages[stage] = candidates, ids, owned
        boundaries[stage] = encode(outside)
    return points, stages, boundaries


def sources(source, manifest):
    plan = read_json(SCREEN)
    records, tertiles = data_inputs(manifest, plan)
    index = read_json(EVIDENCE / "index.json")
    progress_path = source / "progress.json"
    require_file(progress_path, index["source_progress_sha256"])
    progress = read_json(progress_path)
    if progress["status"] != "completed" or set(progress["completed"]) != set(CASES):
        raise ValueError("the approved GPU replay did not complete")
    accepted_pairs = read_json(EVIDENCE / "analysis/paired-images.json")
    paired_meta = index["published_files"]["analysis/paired-images.json"]
    require_file(EVIDENCE / "analysis/paired-images.json", paired_meta["sha256"], paired_meta["bytes"])
    if [r["image_id"] for r in accepted_pairs] != [r.image_id for r in records]:
        raise ValueError("published paired rows out of order")
    case_sources = {}
    total = 0
    for case in CASES:
        meta = plan["cases"][case]
        checkpoint = Path(meta["path"])
        require_file(checkpoint, meta["sha256"], meta["bytes"])
        root = Path(meta["archive"])
        require_file(root / "epoch_index.csv", meta["index_sha256"])
        require_file(root / "run_evidence.json", meta["evidence_sha256"])
        run = read_json(root / "run_evidence.json")
        execution = run["execution"]
        if execution["execution"] != "completed" or execution["code_commit"] != meta["source_commit"]:
            raise ValueError(f"invalid archived training source for {case}")
        original_manifest = run["case"]["manifest"]
        require_file(Path(original_manifest["path"]), original_manifest["sha256"], original_manifest["bytes"])
        archive = {}
        for row in read_csv(root / "epoch_index.csv"):
            require_file(root / row["path"], row["sha256"], int(row["bytes"]))
            archive[row["kind"]] = read_csv(root / row["path"])
        case_dir = source / case
        parity_path = case_dir / "parity.json"
        require_file(parity_path, progress["completed"][case])
        parity = read_json(parity_path)
        if parity["parity"] != "pass" or parity["case"] != case or parity["checkpoint_sha256"] != meta["sha256"]:
            raise ValueError(f"wrong replay checkpoint or parity for {case}")
        ledger = case_dir / "raw_index.jsonl"
        accepted = EVIDENCE / "replay" / case
        require_file(ledger, file_sha(accepted / "raw_index.jsonl"))
        require_file(parity_path, file_sha(accepted / "parity.json"))
        files = parity["files"]
        if (len(files) != 40 or [x["image_id"] for x in files] != [r.image_id for r in records]
                or len({x["path"] for x in files}) != 40):
            raise ValueError(f"native image coverage differs for {case}")
        total += sum(row["bytes"] for row in files)
        case_sources[case] = dict(meta=meta, parity=parity, ledger=hashed(ledger), parity_hash=hashed(parity_path),
                                  grouped=e40_rows(archive["metrics"], EPOCH, ("stage", "density_group")),
                                  images=e40_rows(archive["images"], EPOCH, ("stage", "image_id")))
    if total != 107184360 or total != index["native_archive"]["bytes"]:
        raise ValueError("native replay bytes differ")
    return records, tertiles, accepted_pairs, case_sources, progress


def add_identity(stats, identifier, stage, tier):
    return identifier | dict(stage=stage, delta=tier) | stats


def metric_row(stats, ap):
    exclude = {f"{m}_{k}" for m in ("nearest", "assigned") for k in ("n", "x", "y", "xx", "yy", "xy")}
    gt = stats["gt"]
    return {key: value for key, value in stats.items() if key not in exclude} | dict(
        ap=float(ap), maximum_cardinality=stats["oracle_tp"], ideal_rank_ap_bound=stats["oracle_tp"] / gt if gt else None,
        **moment_summary(stats, "nearest"), **moment_summary(stats, "assigned"))


def transition_row(row):
    n = row["tp_tp_same_gt"]
    return row | {f"pair_{name}_delta_mean": row[f"pair_{name}_delta_sum"] / n if n else None
                  for name in ("distance", "score", "rank")}


def effects(values):
    ee, le, el, ll, before, after = (values[key] for key in (*COMBINATIONS, "before", "after"))
    coordinate, score = le - ee, el - ee
    return values | dict(coordinate=coordinate, score=score, interaction=ll - le - el + ee,
                         common_gain=ll - ee, full_gain=after - before,
                         membership_residual=(after - before) - (ll - ee), coordinate_minus_score=coordinate - score)


def summarize_factorial(inputs, identifier, stages, membership):
    values = effects({key: pooled(row) for key, row in inputs.items()})
    for i, tier in enumerate(TIERS):
        yield identifier | dict(transition="→".join(stages), delta=tier) | membership | {
            key: float(value[i]) for key, value in values.items()}


def check_group(old, accepted, samples, raw_ap):
    counts = [r.rows[-1]["candidates"] for r in samples]
    heads = [r.ranked.gt for r in samples]
    tp = sum(r.rows[-1]["original_tp"] for r in samples)
    values = dict(images=len(samples), gt=sum(heads), predicted=sum(counts), signed_count_error=sum(counts) - sum(heads),
                  tp=tp, fp=sum(counts) - tp, fn=sum(heads) - tp)
    for key, value in values.items():
        if value != int(old[key]) or value != accepted[key]:
            raise ValueError(f"E40 grouped {key} differs")
    metrics = count_metrics(counts, heads) | dict(local_nap=raw_ap[-1])
    for key, value in metrics.items():
        close(value, float(old[key]), key)
        close(value, accepted[key], key)
    close(raw_ap[:-1], list(accepted["ap_by_delta"].values()), "all ten grouped APs")


def check_final(case, image, old, published, evaluation):
    for pool, result in evaluation.items():
        m = result.rows[-1]
        n, gt, tp = m["candidates"], m["gt"], m["original_tp"]
        expected = published["models"][case][pool]
        values = dict(candidates=n, gt=gt, tp=tp, fp=n-tp, fn=gt-tp)
        if any(value != expected[key] for key, value in values.items()):
            raise ValueError(f"final {pool} published rows differ for {case}/{image}")
        ap = pooled([result.ranked])
        close(ap[:-1], list(expected["ap_by_delta"].values()), f"final {case}/{image}/{pool} AP")
        close(ap[-1], expected["nap"], "final per-image nAP")
        if pool == "owned":
            native = dict(predicted=n, gt=gt, local_tp=tp, local_fp=n-tp, local_fn=gt-tp,
                          count_error=n-gt, abs_count_error=abs(n-gt))
            if any(value != int(old[key]) for key, value in native.items()) or old["density_group"] != published["density_group"]:
                raise ValueError(f"historical final row differs for {case}/{image}")


class Outputs:
    def __init__(self, output, filenames):
        self.files = {name: (output / f"{name}.csv").open("x", encoding="utf-8", newline="") for name in filenames}
        self.writers = {}

    def row(self, name, values):
        if name not in self.writers:
            self.writers[name] = csv.DictWriter(self.files[name], list(values), lineterminator="\n")
            self.writers[name].writeheader()
        self.writers[name].writerow(values)

    def close(self):
        for stream in self.files.values():
            stream.close()


def ap_entries(out, identifier, stage, rows, aps):
    for index, tier in enumerate(TIERS[:-1]):
        row = metric_row(rows[index], aps[index])
        out.row("ap_by_delta", add_identity(row, identifier, stage, tier))


def analyze_case(case, source, specs, records, tertiles, published, out):
    groups = []
    stage_rows = {(s, p): [] for s in STAGES for p in POOLS}
    late_rows = {(t, p): [] for t in LATE for p in POOLS}
    for record, file, past in zip(records, specs["parity"]["files"], published, strict=True):
        group = density_bin(density(record), tertiles)
        if group != file["density_group"] or group != past["density_group"]:
            raise ValueError(f"original density differs for {record.image_id}")
        groups.append(group)
        ident = dict(case=case, scope="image", density=group, image_id=record.image_id)
        points, stages, boundaries = native_arrays(image_inputs(source / case, file), record)
        evaluations = {}
        for stage, (candidates, ids, owned) in stages.items():
            for pool in POOLS:
                mask = select_pool(candidates, owned, pool)
                result = evaluate(points, candidates[mask], ids[mask], owned[mask])
                evaluations[stage, pool] = result
                stage_rows[stage, pool].append(result)
                ap_entries(out, ident | dict(pool=pool), stage, result.rows, pooled([result.ranked]))
        check_final(case, record.image_id, specs["images"]["final", record.image_id], past,
                    {pool: evaluations["final", pool] for pool in POOLS})
        for before, after in LATE:
            for pool in POOLS:
                earlier, later = stages[before], stages[after]
                ca, ka, oa = earlier
                cb, kb, ob = later
                ia, ib, a, b, counts = memberships((ca, encode(ka), oa), (cb, encode(kb), ob),
                                                    boundaries[before], boundaries[after], pool == "owned")
                left, right = evaluations[before, pool], evaluations[after, pool]
                entries = transition(points, ca[ia], cb[ib], left, right, a, b, counts)
                changes = list(entries)
                for tier, row in zip(TIERS, changes):
                    out.row("late_transition", ident | dict(pool=pool, transition=f"{before}→{after}", delta=tier)
                            | transition_row(row))
                fixed = common_pool(points, ca[ia], cb[ib], a, b)
                fixed.update(before=left.ranked, after=right.ranked)
                late_rows[(before, after), pool].append((fixed, counts, changes))
                singleton = {key: [row] for key, row in fixed.items()}
                for row in summarize_factorial(singleton, ident | dict(pool=pool), (before, after), counts):
                    out.row("fixed_pool_factorial", row)
    raw_final_and_late = {}
    for group in GROUPS:
        indices = [i for i, g in enumerate(groups) if group == "all" or group == g]
        ident = dict(case=case, scope="group", density=group, image_id="")
        for stage in STAGES:
            raw_ap = None
            for pool in POOLS:
                selected = [stage_rows[stage, pool][i] for i in indices]
                match_rows = [r.ranked for r in selected]
                ap = pooled(match_rows)
                if pool == "raw":
                    raw_ap = ap
                else:
                    check_group(specs["grouped"][stage, group], specs["parity"]["metrics"][stage][group], selected, raw_ap)
                aggregated = [Counter() for _ in DELTAS]
                for r in selected:
                    for stats, row in zip(aggregated, r.rows, strict=True):
                        stats.update(row)
                ap_entries(out, ident | dict(pool=pool), stage, aggregated, ap)
        for change in LATE:
            for pool in POOLS:
                key = change, pool
                membership = Counter()
                transitions = [Counter() for _ in DELTAS]
                fixed = {name: [] for name in (*COMBINATIONS, "before", "after")}
                for i in indices:
                    rows, counts, stats = late_rows[key][i]
                    membership.update(counts)
                    for name, row in rows.items():
                        fixed[name].append(row)
                    for combined, sample in zip(transitions, stats, strict=True):
                        combined.update(sample)
                for tier, stats in zip(TIERS, transitions):
                    out.row("late_transition", ident | dict(pool=pool, transition="→".join(change), delta=tier)
                            | transition_row(stats))
                for row in summarize_factorial(fixed, ident | dict(pool=pool), change, membership):
                    out.row("fixed_pool_factorial", row)
                if group == "all":
                    raw_final_and_late[key] = fixed
    return raw_final_and_late


def emit_interval(out, name, pool, change, endpoint, point, draws):
    q = np.quantile(draws, [.025, .50, .975], axis=0)
    for i, delta in enumerate(TIERS):
        out.row("paired_bootstrap", dict(comparison=name, pool=pool, transition=change, estimand=endpoint,
                                         delta=delta, point=point[i], q025=q[0, i], median=q[1, i], q975=q[2, i]))


def paired_bootstrap(cases, out, samples):
    for stages in LATE:
        for pool in POOLS:
            estimates = {}
            for case, inputs in cases.items():
                print(f"Bootstrap {case} {pool} {'→'.join(stages)}", flush=True)
                variants = inputs[stages, pool]
                point = effects({k: pooled(ranked) for k, ranked in variants.items()})
                intervals = {}
                for k, ranked in variants.items():
                    generated = bootstrap_ap(ranked, np.vstack((np.arange(len(ranked)), samples)))
                    close(generated[0], point[k], f"bootstrap reference parity for {case}/{pool}/{stages}/{k}")
                    intervals[k] = generated[1:]
                bootstrap = effects(intervals)
                estimates[case] = point, bootstrap
                for condition in ("before", "after", "EE", "LE", "EL", "LL", "coordinate", "score", "interaction",
                                  "common_gain", "full_gain", "membership_residual", "coordinate_minus_score"):
                    emit_interval(out, case, pool, "→".join(stages), condition, point[condition], bootstrap[condition])
            for a, b in (("U768", "S768"), ("S768-LN", "S768"), ("S768-LN", "U768")):
                a_point, a_draws = estimates[a]
                b_point, b_draws = estimates[b]
                for condition in a_point:
                    emit_interval(out, f"{a} minus {b}", pool, "→".join(stages), condition,
                                  a_point[condition] - b_point[condition], a_draws[condition] - b_draws[condition])


def analyze(source, manifest, output):
    records, tertiles, published, specs, progress = sources(source, manifest)
    output.mkdir()
    names = ("ap_by_delta", "late_transition", "fixed_pool_factorial", "paired_bootstrap")
    out = Outputs(output, names)
    try:
        cases = {}
        for case in CASES:
            print(f"Verify and analyze {case}", flush=True)
            cases[case] = analyze_case(case, source, specs[case], records, tertiles, published, out)
        samples = np.random.default_rng(BOOTSTRAP_SEED).integers(len(records), size=(BOOTSTRAP_DRAWS, len(records)))
        paired_bootstrap(cases, out, samples)
    finally:
        out.close()
    write_json(output / "ledger_audit.json", dict(
        status="verified", accepted_parent=PARENT, accepted_parent_review=6103006669,
        source_progress_sha256=file_sha(source / "progress.json"),
        ordered_val_ids=[record.image_id for record in records], gt=4295, stage_names=STAGES,
        native_files=120, native_bytes=107184360,
        manifest_sha256=file_sha(manifest), grouped_parity_rows=48, individual_ap_parity_checks=480,
        historical_final_image_rows=120, native_replay_revision=progress["code_commit"],
        tolerance=TOLERANCE, bootstrap_draws=BOOTSTRAP_DRAWS, bootstrap_seed=BOOTSTRAP_SEED,
        bootstrap_sample_indices_sha256=sha256(samples.astype("<i8").tobytes()).hexdigest(),
        analysis_sources={path: hashed(Path(path)) for path in (
            "scripts/archive_lc008a2.py", "scripts/lc008a2_metrics.py", "reports/LC-008A2/protocol.md")},
        cases={case: {key: spec[key] for key in ("meta", "ledger", "parity_hash")} for case, spec in specs.items()},
        outputs={f"{name}.csv": hashed(output / f"{name}.csv") for name in names},
        gpu_seconds=0, optimizer_updates=0, inference_sweeps=0, downloads=0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    analyze(args.source, args.manifest, args.output)


if __name__ == "__main__":
    main()
