"""Offline LC-009D taxonomy, winner retention, and the fixed HQR oracle."""

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from time import perf_counter, process_time

import numpy as np

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import write_json
from loopcrowd.metrics import point_spacing
from scripts.archive_lc008a import COUNT, image_inputs, select_pool, strict_edges
from scripts.archive_lc008b2 import TIERS, stage_arrays
from scripts.archive_lc008d import cohort_geometry, draw_indices, intervals
from scripts.lc008a2_metrics import DELTAS, bootstrap_ap, encode, evaluate, pooled
from scripts.lc008d_retention import check_stage, nested_oracle
from scripts.lc009c_density_complementarity import (
    COUNT_KEYS, GROUPS, PARENTS, archive_inputs, assert_fields, count_draws, summarize,
)
from scripts.lc009c_input_audit import audit, fingerprint
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import SCREEN, data_inputs, read_csv


STAGES = ("stage3", "final")
POOLS = ("raw", "owned")
CATEGORIES = ("background", "same_cell_distinct_slot", "adjacent_cell", "farther_cell", "cross_tile",
              "eligible_unmatched_only")
VALUES = ("score", "matched_gt_distance", "tp_minus_fp_score", "cell_chebyshev")
ORACLE = "HQR_GT_FILTERED_ORACLE_A"
FROZEN = dict(nap=.353256598881246, lower=0., mae=18.75, rmse=23.720244518132606, fp=1804, fn=1196, high_fn=712)
MEMBERSHIP = ("gt_retained", "gt_recovered", "gt_lost", "gt_still_missed", "gt_net",
              "before_candidates", "after_candidates", "common_candidates")
STATS = ("candidates","gt","tp","fp","fn","same_tile_fp","cross_tile_fp","background")
REASONS = ("out_of_frame", "raw_floor_censored", "outside_delta", "ownership", "cutoff",
           "same_gt_winner", "switched_gt", "eligible_unselected")


def inverse_matches(assignment, n_gt):
    index = np.flatnonzero(assignment >= 0)
    inverse = np.full(n_gt, -1, dtype=int)
    inverse[assignment[index]] = index
    if (inverse >= 0).sum() != len(index):
        raise ValueError("greedy matching is not one-to-one")
    return inverse


def stage_view(points, data, stage, spacing):
    array, ids, owned = stage_arrays(data, stage)
    check_stage(data, stage, array, ids, owned)
    codes = encode(ids)
    return dict(array=array, ids=ids, owned=owned, codes=codes, lookup={code:i for i,code in enumerate(codes)},
                outside=set(encode(data[f"{stage}_out_of_frame_ids"])),
                edges=strict_edges(points, array[:, :2], spacing))


def pool_view(points, stage, pool):
    included = select_pool(stage["array"], stage["owned"], pool)
    array, ids, owned = (stage[key][included] for key in ("array", "ids", "owned"))
    edges = stage["edges"]
    if pool == "owned":
        indices, targets, distance = edges
        active = included[indices]
        edges = (np.cumsum(included)[indices[active]]-1, targets[active], distance[active])
    return dict(array=array, ids=ids, owned=owned, codes=stage["codes"][included], edges=edges, raw_rows=np.flatnonzero(included),
                metric=evaluate(points, array, ids, owned))


def duplicate_taxonomy(view, tier, gt):
    array, ids, metric = (view[k] for k in ("array", "ids", "metric"))
    assigned = metric.assignments[tier]
    inverse = inverse_matches(assigned, gt)
    rows, targets, dist = view["edges"]
    use = (dist < DELTAS[tier]) & (assigned[rows] < 0)
    rows, targets, dist = rows[use], targets[use], dist[use]
    eligible = np.bincount(rows, minlength=len(array))
    matched = inverse[targets] >= 0
    unmatched = np.bincount(rows[~matched], minlength=len(array))
    category = np.full(len(array), -1, dtype=np.int8)
    category[assigned < 0] = 0
    category[(eligible > 0) & (eligible == unmatched)] = 5
    measures = np.full((len(array), 3), np.nan)
    rows, targets, dist = rows[matched], targets[matched], dist[matched]
    order = np.lexsort((targets, dist, rows))
    _, first = np.unique(rows[order], return_index=True)
    chosen = order[first]
    duplicate, winner = rows[chosen], inverse[targets[chosen]]
    same = ids[duplicate, 0] == ids[winner, 0]
    cheb = np.abs(ids[duplicate, 1:3].astype(int)-ids[winner, 1:3]).max(axis=1)
    category[duplicate] = np.where(same, np.minimum(cheb+1, 3), 4)
    if np.any(same & (cheb == 0) & (ids[duplicate, 3] == ids[winner, 3])):
        raise ValueError("same-cell duplicates share an original slot ID")
    measures[duplicate, 0] = dist[chosen]
    measures[duplicate, 1] = array[winner, 2]-array[duplicate, 2]
    measures[duplicate[same], 2] = cheb[same]
    totals = metric.rows[tier]
    if (np.count_nonzero(category >= 0) != len(array)-totals["original_tp"]
            or np.count_nonzero((category >= 1) & (category <= 3)) != totals["original_duplicate_same_tile"]
            or np.count_nonzero(category == 4) != totals["original_duplicate_cross_tile"]
            or np.count_nonzero(category == 0) != totals["original_background"]):
        raise ValueError("new duplicate taxonomy disagrees with original greedy FP groups")
    return category, eligible, unmatched, measures


def oracle_mask(classified):
    category, eligible, _, _ = classified
    return (eligible == 1) & ((category == 1) | (category == 2))


def distribution(values, name):
    clean = values[np.isfinite(values)]
    if not len(clean):
        return {f"{name}_n":0}
    q = np.quantile(clean, (.05,.50,.95))
    return {f"{name}_n":len(clean), f"{name}_mean":float(clean.mean()),
            **{f"{name}_p{pct}":float(x) for pct,x in zip(("05","50","95"),q,strict=True)}}


def taxon_rows(view, classified, label, buffers):
    category, eligible, unmatched, measures = classified
    n_fp = int((category >= 0).sum())
    for index, name in enumerate(CATEGORIES):
        use = category == index
        p = view["array"][use,2]
        n = len(p)
        stats = dict(fp=n, single_gt=int((eligible[use] == 1).sum()), multiple_gt=int((eligible[use] > 1).sum()),
                     eligible_matched_gt=int((eligible[use] > unmatched[use]).sum()),
                     eligible_unmatched_gt=int((unmatched[use] > 0).sum()), high_score_tail=int((p > .75).sum()))
        values = np.column_stack((p, measures[use]))
        item = dict(taxon=name, **stats)
        for group in ("all", label["density_group"]):
            key = label["stage"], label["pool"], label["delta"], group, name
            buffers[key].append((stats, values))
        yield label | item | {"fraction_of_fp":n/n_fp if n_fp else None} | {
            k:v for i,name in enumerate(VALUES) for k,v in distribution(values[:,i],name).items()
        }


def taxonomy_groups(model, buffers):
    denominator = Counter()
    records = []
    for (stage,pool,delta,group,category), items in buffers.items():
        counts = Counter()
        for summary,_ in items:
            counts.update(summary)
        denomin = stage,pool,delta,group
        denominator[denomin] += counts["fp"]
        vectors = np.concatenate([vector for _,vector in items])
        stats = {k:v for i,name in enumerate(VALUES) for k,v in distribution(vectors[:,i],name).items()}
        records.append((denomin, dict(model=model,stage=stage,pool=pool,delta=delta,density_group=group,
                                     taxon=category) | counts | stats))
    return [row | {"fraction_of_fp":row["fp"]/denominator[key] if denominator[key] else None} for key,row in records]


def raw_winner_map(stage, view, tier):
    assigned = np.full(len(stage["array"]), -1, dtype=int)
    assigned[view["raw_rows"]] = view["metric"].assignments[tier]
    return assigned


def directed_events(points, spacing, target, left, right, target_raw, tier, pool, gt_ids):
    delta = DELTAS[tier]
    from_match = left["metric"].assignments[tier]
    from_winner = inverse_matches(from_match,len(points))
    to_matched = raw_winner_map(target,right,tier)
    to_raw_matched = target_raw["metric"].assignments[tier]
    rows, heads, distances = target["edges"]
    active = distances < delta
    fo = target["owned"] & (target["array"][:,2] > COUNT)
    rows, heads = rows[active], heads[active]
    head_order = np.argsort(heads, kind="stable")
    starts = np.searchsorted(heads[head_order], np.arange(len(points)+1))
    eligibility = np.bincount(rows,minlength=len(target["array"]))
    for gt_id in gt_ids:
        winner = from_winner[gt_id]
        code = left["codes"][winner]
        location = target["lookup"].get(code)
        present = location is not None
        raw = rows[head_order[starts[gt_id]:starts[gt_id+1]]]
        alternate = raw[target["codes"][raw] != code]
        score_change = displacement = None
        near = ambiguous = duplicate = False
        old_id = left["ids"][winner].astype(int)
        if len(alternate):
            ids = target["ids"][alternate].astype(int)
            near_cells = (ids[:,0] == old_id[0]) & (np.abs(ids[:,1:3]-old_id[1:3]).max(axis=1) <= 1)
            near = bool(near_cells.any())
            ambiguous = bool((near_cells & (eligibility[alternate] > 1)).any())
            duplicate = bool((near_cells & (to_raw_matched[alternate] < 0)).any() and
                             np.any(to_raw_matched[raw] == gt_id))
        if not present:
            reason = "out_of_frame" if code in target["outside"] else "raw_floor_censored"
        else:
            now = target["array"][location]
            then = left["array"][winner]
            score_change = float(now[2]-then[2])
            displacement = float(np.linalg.norm(now[:2]-then[:2]))
            ratio = np.linalg.norm(now[:2]-points[gt_id])/spacing[gt_id]
            if ratio >= delta:
                reason = "outside_delta"
            elif pool == "owned" and not target["owned"][location]:
                reason = "ownership"
            elif pool == "owned" and now[2] <= COUNT:
                reason = "cutoff"
            elif to_matched[location] == gt_id:
                reason = "same_gt_winner"
            elif to_matched[location] >= 0:
                reason = "switched_gt"
            else:
                reason = "eligible_unselected"
        yield gt_id, reason, dict(raw_feasible=bool(len(raw)), owned_feasible=bool(fo[raw].any()),
                                  alternate_raw=bool(len(alternate)), alternate_owned=bool(fo[alternate].any()),
                                  near_alternate=near, ambiguous_near=ambiguous, near_raw_duplicate=duplicate,
                                  id_in_both=present,
                                  same_id_geometry_valid=present and ratio < delta,
                                  same_id_ownership_loss=present and left["owned"][winner] and not target["owned"][location],
                                  same_id_ownership_gain=present and not left["owned"][winner] and target["owned"][location],
                                  same_id_cutoff_down=present and then[2] > COUNT >= now[2],
                                  same_id_cutoff_up=present and then[2] <= COUNT < now[2]), score_change, displacement


def retention_row(points, spacing, stages, views, tier, pool, raw):
    a,b = (views[stage] for stage in STAGES)
    before, after = (inverse_matches(view["metric"].assignments[tier],len(points)) >= 0 for view in (a,b))
    retained, recovered, lost = before & after, ~before & after, before & ~after
    row = dict(gt=len(points), gt_retained=int(retained.sum()), gt_recovered=int(recovered.sum()),
               gt_lost=int(lost.sum()), gt_still_missed=int((~before & ~after).sum()),
               gt_net=int(recovered.sum()-lost.sum()), before_candidates=len(a["codes"]),
               after_candidates=len(b["codes"]), common_candidates=len(np.intersect1d(a["codes"],b["codes"])))
    for old,new,left,right,target_raw,eligible in (
        ("stage3","final",a,b,raw["final"],before), ("final","stage3",b,a,raw["stage3"],recovered),
    ):
        shared = defaultdict(Counter)
        for gt,reason,flags,dp,dx in directed_events(
                points,spacing,stages[new],left,right,target_raw,tier,pool,np.flatnonzero(eligible)):
            event = "recovered" if old == "final" else "retained" if retained[gt] else "lost"
            summary = shared[event]
            summary[f"reason_{reason}"] += 1
            summary.update({k:int(v) for k,v in flags.items()})
            if event == "lost":
                feasible = flags["owned_feasible"] if pool == "owned" else flags["raw_feasible"]
                summary["greedy_competition" if feasible else "coverage_loss"] += 1
                if reason == "cutoff" and flags["near_raw_duplicate"]:
                    summary["cutoff_near_duplicate_overlap"] += 1
            elif event == "retained" and reason != "same_gt_winner":
                summary["different_gt_winner_id"] += 1
            if dp is not None:
                summary["score_pairs"] += 1
                summary["score_change_sum"] += dp
                summary["pixel_displacement_sum"] += dx
        for event in ("recovered",) if old == "final" else ("retained","lost"):
            outcome = shared[event]
            if sum(outcome[f"reason_{r}"] for r in REASONS) != row[f"gt_{event}"]:
                raise ValueError("winner tracking reason counts differ from GT events")
            row.update({f"{event}_{k}":v for k,v in outcome.items()})
    return row


def reference_artifacts(model):
    if model == "U768":
        base = Path("reports/LC-008D")
        names = "density_summary.csv", "per_image_retention.csv"
        index = read_json(base/"freeze_manifest.json")["artifacts"]
    else:
        base = Path("reports", "LC-009A" if model == "HQR" else "LC-009B", "training_results")
        names = "e40_density.csv", "e40_retention.csv"
        index = read_json(base/"index.json")["files"]
    tables, evidence = [], {}
    for name in names:
        expected = index[name]
        path = base/name
        require_file(path,expected["sha256"],expected["bytes"])
        tables.append([row for row in read_csv(path) if row["model"] == model])
        evidence[path.as_posix()] = expected
    return tables[0], tables[1], evidence


def image_originals(tables):
    stages, groups = {}, {}
    for row in tables["images"]:
        if (int(row["epoch"]),row["policy"]) == (40,"ema") and row["stage"] in STAGES:
            key = row["stage"],row["image_id"]
            if key in stages:
                raise ValueError("duplicate original E40 image row")
            stages[key] = row
    for row in tables["metrics"]:
        if (int(row["epoch"]),row["policy"]) == (40,"ema") and row["stage"] in STAGES:
            key = row["stage"],row["density_group"]
            if key in groups:
                raise ValueError("duplicate original E40 group row")
            groups[key] = row
    return stages, groups


def evaluation_rows(view):
    for row in view["metric"].rows:
        tp = row["original_tp"]
        yield dict(candidates=row["candidates"], gt=row["gt"], tp=tp, fp=row["candidates"]-tp, fn=row["gt"]-tp,
                   same_tile_fp=row["original_duplicate_same_tile"], cross_tile_fp=row["original_duplicate_cross_tile"],
                   background=row["original_background"])


def count_record(view):
    last = list(evaluation_rows(view))[-1]
    return dict(gt=last["gt"], predicted=last["candidates"], signed_count_error=last["candidates"]-last["gt"],
                tp=last["tp"], fp=last["fp"], fn=last["fn"],
                same_tile_fp=last["same_tile_fp"], cross_tile_fp=last["cross_tile_fp"], background=last["background"])


def oracle_image(points, spacing, stage, views, mask, label):
    stage_a = {key:stage[key][~mask] for key in ("array","ids","owned","codes")}
    stage_a["edges"] = strict_edges(points,stage_a["array"][:,:2],spacing)
    filtered = {pool:pool_view(points,stage_a,pool) for pool in POOLS}
    deficits = list(nested_oracle(points,stage_a["array"],stage_a["owned"],filtered["raw"]["metric"],filtered["owned"]["metric"]))
    original_deficits = list(nested_oracle(points,stage["array"],stage["owned"],views["raw"]["metric"],views["owned"]["metric"]))
    rows = []
    for pool in POOLS:
        original, current = views[pool], filtered[pool]
        removed = mask[original["raw_rows"]]
        for tier, delta in enumerate(TIERS[:-1]):
            before, after = (view["metric"].assignments[tier] for view in (original,current))
            before_gt = inverse_matches(before,len(points)) >= 0
            after_gt = inverse_matches(after,len(points)) >= 0
            rows.append(label | dict(model=ORACLE,pool=pool,delta=delta,removed=int(removed.sum()),
                removed_original_tp=int(np.count_nonzero((before >= 0) & removed)),
                original_tp=int(before_gt.sum()), filtered_tp=int(after_gt.sum()),
                gt_lost=int((before_gt & ~after_gt).sum()), gt_recovered=int((~before_gt & after_gt).sum()),
                original_candidates=len(before), filtered_candidates=len(after)) |
                (deficits[tier] | {f"change_{k}":v-original_deficits[tier][k] for k,v in deficits[tier].items()}
                 if pool == "owned" else {}))
    if rows[9]["removed_original_tp"]:
        raise ValueError("fixed oracle removed a raw δ=.50 true positive")
    return rows, filtered


def reduce_arm(model, ledger, cohort, tables):
    path, specs = ledger
    ref_metrics, ref_retention, evidence = reference_artifacts(model)
    expected = {(r["stage"],r["pool"],r["delta"],r["density_group"]):r for r in ref_metrics if r["stage"] in STAGES}
    retain = {(r["image_id"],r["pool"],r["delta"]):r for r in ref_retention}
    image_refs, group_refs = image_originals(tables)
    taxon, trans, oracle = [], [], []
    buffers = defaultdict(list)
    aggregate = defaultdict(Counter)
    ranks, counts = defaultdict(list), defaultdict(list)
    for item in specs:
        image = item["image_id"]
        group, points, tiles, bounds = cohort[image]
        data = image_inputs(path,item)
        if item["density_group"] != group or any(not np.array_equal(data[k],v) for k,v in (
                ("points",points),("tile_bounds",tiles),("ownership_bounds",bounds))):
            raise ValueError(f"{model}/{image} GT, density or tile geometry mismatch")
        spacing = point_spacing(points)
        label = dict(model=model,image_id=image,density_group=group)
        stage = {s:stage_view(points,data,s,spacing) for s in STAGES}
        pools = {s:{pool:pool_view(points,stage[s],pool) for pool in POOLS} for s in STAGES}
        final_mask = None
        for s in STAGES:
            official = image_refs[s,image]
            count = count_record(pools[s]["owned"])
            assert_fields(count,official,("gt","predicted"),f"{model}/{s}/{image} owned")
            if official["density_group"] != group or any(int(official[column]) != count[key] for key,column in (
                    ("signed_count_error","count_error"),("tp","local_tp"),("fp","local_fp"),("fn","local_fn"))):
                raise ValueError(f"{model}/{s}/{image} original owned counts differ")
            counts[s].append(label | count)
            for pool in POOLS:
                view = pools[s][pool]
                ranks[s,pool].append((group,view["metric"].ranked))
                for tier,(delta,values) in enumerate(zip(TIERS[:-1],evaluation_rows(view),strict=True)):
                    for g in ("all",group):
                        aggregate[s,pool,delta,g].update(values)
                    info = duplicate_taxonomy(view,tier,len(points))
                    taxon.extend(taxon_rows(view,info,label | dict(stage=s,pool=pool,delta=delta),buffers))
                    if (model,s,pool,delta) == ("HQR","final","raw","0.50"):
                        final_mask = oracle_mask(info)
        for pool in POOLS:
            views = {s:pools[s][pool] for s in STAGES}
            raw = {s:pools[s]["raw"] for s in STAGES}
            for tier,delta in enumerate(TIERS[:-1]):
                row = retention_row(points,spacing,stage,views,tier,pool,raw)
                assert_fields(row,retain[image,pool,delta],(*MEMBERSHIP,"gt"),f"{model}/{image}/{pool}/{delta} retention")
                trans.append(label | dict(pool=pool,delta=delta) | row)
        if final_mask is not None:
            rows, filtered = oracle_image(points,spacing,stage["final"],pools["final"],final_mask,label)
            oracle.extend(rows)
            ranks[ORACLE,"raw"].append((group,filtered["raw"]["metric"].ranked))
            counts[ORACLE].append((label | count_record(filtered["owned"])) | {"model":ORACLE})
    for key,row in aggregate.items():
        assert_fields(row,expected[key],STATS,f"{model}/{key} original duplicate/count parity")
    parent_ap = {}
    for (s,pool), values in ranks.items():
        if s == ORACLE:
            continue
        for group in GROUPS:
            ap = pooled([rank for g,rank in values if group in ("all",g)])
            parent_ap[s,pool,group] = ap
            for delta,value in zip(TIERS[:-1],ap[:-1],strict=True):
                if not np.isclose(value,float(expected[s,pool,delta,group]["ap"]),rtol=0,atol=1e-12):
                    raise ValueError(f"{model}/{s}/{pool}/{group}/{delta} original AP differs")
            if pool == "raw":
                saved = group_refs[s,group]
                count = summarize([r for r in counts[s] if group in ("all",r["density_group"])])
                assert_fields(count|{"local_nap":ap[-1]},saved,(*COUNT_KEYS,"local_nap"),f"{model}/{s}/{group} original group")
    return dict(duplicate_per_image=taxon,duplicate_groups=taxonomy_groups(model,buffers),retention_per_image=trans,
                oracle_per_image=oracle,ranks=ranks,counts=counts,ap=parent_ap,reference_artifacts=evidence)


def summarize_retention(rows):
    aggregate = defaultdict(Counter)
    for row in rows:
        fields = {k:v for k,v in row.items() if k not in ("model","image_id","density_group","pool","delta")}
        for group in ("all",row["density_group"]):
            aggregate[row["model"],row["pool"],row["delta"],group].update(fields)
    grouped = []
    for (model,pool,delta,group), values in aggregate.items():
        for event in ("retained","lost","recovered"):
            n = values[f"{event}_score_pairs"]
            if n:
                values[f"{event}_score_change_mean"] = values[f"{event}_score_change_sum"]/n
                values[f"{event}_pixel_displacement_mean"] = values[f"{event}_pixel_displacement_sum"]/n
        grouped.append(dict(model=model,pool=pool,delta=delta,density_group=group,**values))
    return grouped


def compare_groups(rows, keys, metrics):
    lookup = {(r["model"],*(r[key] for key in keys)):r for r in rows}
    for row in rows:
        ref = {"HQR":"U768", "HQR-PRS":"HQR"}.get(row["model"])
        if ref is None:
            continue
        other = lookup[(ref,*(row[key] for key in keys))]
        row["comparison_reference"] = ref
        for key in metrics:
            if row.get(key) is not None and other.get(key) is not None:
                row[f"{key}_minus_reference"] = row[key]-other[key]


def oracle_decision(nap, lower, overall, high):
    checks = dict(nap=nap>FROZEN["nap"], paired_lower=lower>FROZEN["lower"],
                  mae=overall["mae"]<=FROZEN["mae"], rmse=overall["rmse"]<=FROZEN["rmse"],
                  fp=overall["fp"]<FROZEN["fp"], fn=overall["fn"]<=FROZEN["fn"], high_fn=high["fn"]<=FROZEN["high_fn"])
    return dict(status="COMPLETE / READY_FOR_REVIEW", checks=checks, thresholds=FROZEN,
                scientific_decision=("UNIQUENESS_OPPORTUNITY_SUPPORTED_FOR_DESIGN_REVIEW" if all(checks.values())
                                     else "UNIQUENESS_OPPORTUNITY_INSUFFICIENT / STOP_LCU_PROPOSAL"),
                observed=dict(nap=nap, paired_lower=lower, overall=overall, high_fn=high["fn"]),
                late_window_oracle_nap="NOT_COMPUTABLE", next_execution="STOP")


def oracle_tables(arms):
    results = []
    rank = {model:arm["ranks"]["final","raw"] for model,arm in arms.items()}
    rank[ORACLE] = arms["HQR"]["ranks"][ORACLE,"raw"]
    counts = {model:arm["counts"]["final"] for model,arm in arms.items()}
    counts[ORACLE] = arms["HQR"]["counts"][ORACLE]
    totals, aps, ap_values = {}, [], {}
    for model, records in counts.items():
        for group in GROUPS:
            selected = [row for row in records if group in ("all",row["density_group"])]
            totals[model,group] = dict(model=model,density_group=group) | summarize(selected) | {
                field:sum(row[field] for row in selected) for field in ("background","same_tile_fp","cross_tile_fp")}
            values = pooled([r for g,r in rank[model] if group in ("all",g)])
            ap_values[model,group] = values
            for delta,value in zip(TIERS,values,strict=True):
                aps.append(dict(model=model,density_group=group,delta=delta,ap=float(value)))
    if (not np.isclose(ap_values["U768","all"][-1],FROZEN["nap"],atol=1e-12,rtol=0)
            or totals["HQR","all"]["fn"] != FROZEN["fn"] or totals["HQR","high"]["fn"] != FROZEN["high_fn"]):
        raise ValueError("original gate references differ")
    for group in GROUPS:
        ranks = {m:[r for g,r in rank[m] if group in ("all",g)] for m in (ORACLE,"HQR","U768")}
        draws = draw_indices(len(ranks[ORACLE]))
        ap = {m:bootstrap_ap(r,draws) for m,r in ranks.items()}
        for m,values in ap.items():
            np.testing.assert_allclose(values[0],ap_values[m,group],atol=1e-12,rtol=0)
        counterfactual = count_draws([row for row in counts[ORACLE] if group in ("all",row["density_group"])],draws)
        for model in ("HQR","U768"):
            for delta,stats in zip(TIERS,intervals(ap[ORACLE]-ap[model]),strict=True):
                results.append(dict(model=ORACLE,reference=model,density_group=group,metric="raw_ap",delta=delta)|stats)
            reference = count_draws([row for row in counts[model] if group in ("all",row["density_group"])],draws)
            for metric,values in counterfactual.items():
                summary, = intervals((values-reference[metric])[:,None])
                results.append(dict(model=ORACLE,reference=model,density_group=group,metric=metric,delta="")|summary)
    lower = next(r["q025"] for r in results if (r["reference"],r["density_group"],r["delta"]) == ("HQR","all","nAP"))
    decision = oracle_decision(float(ap_values[ORACLE,"all"][-1]),lower,totals[ORACLE,"all"],totals[ORACLE,"high"])
    return dict(oracle_ap=aps,oracle_counts=list(totals.values()),paired_bootstrap=results), decision


def execute(manifest, output):
    start, cpu = perf_counter(), process_time()
    output.mkdir()
    evidence = audit(Path.cwd())
    try:
        if evidence["status"] == "BLOCKED":
            raise ValueError("frozen index binding failed")
        plan = read_json(SCREEN)
        records, tertiles = data_inputs(manifest,plan)
        cohort = cohort_geometry(records,tertiles)
        group_gt = {g:sum(len(v[1]) for v in cohort.values() if v[0]==g) for g in GROUPS[1:]}
        if group_gt != {"low":566,"mid":1511,"high":2218}:
            raise ValueError("original cohort GT totals differ")
        evidence["cohort"] = dict(images=len(cohort),gt_by_group=group_gt,density_tertiles=tertiles,
                                  spacing_sha256=json_digest([[image,point_spacing(row[1]).tolist()] for image,row in cohort.items()]))
        evidence["verified_archives"] = {}
        tables, ledgers = archive_inputs(plan,cohort,evidence["verified_archives"])
        arms = {}
        for name in PARENTS:
            arms[name] = reduce_arm(name,ledgers[name],cohort,tables[name])
            evidence["verified_archives"][name]["reference_artifacts"] = arms[name]["reference_artifacts"]
            evidence["candidate_arrays_loaded"] += len(ledgers[name][1])
            print(f"{name} stage3/final matching, duplicate and retention parity passed",flush=True)
        output_tables = {key:[row for arm in arms.values() for row in arm[key]] for key in (
            "duplicate_per_image","duplicate_groups","retention_per_image","oracle_per_image")}
        ret = summarize_retention(output_tables["retention_per_image"])
        for name,net in (("HQR",-62),("HQR-PRS",-63),("U768",61)):
            high = next(r for r in ret if (r["model"],r["density_group"],r["pool"],r["delta"]) == (name,"high","owned","0.50"))
            if high["gt_net"] != net:
                raise ValueError(f"{name} frozen E40 high retention differs")
        output_tables["retention_groups"] = ret
        compare_groups(output_tables["duplicate_groups"],("stage","pool","delta","density_group","taxon"),
                       ("fp","fraction_of_fp","multiple_gt","high_score_tail","score_mean","matched_gt_distance_mean",
                        "tp_minus_fp_score_mean"))
        compare_groups(ret,("pool","delta","density_group"),("gt_lost","gt_recovered","gt_net","lost_reason_cutoff",
                                                           "lost_greedy_competition","lost_coverage_loss"))
        more, decision = oracle_tables(arms)
        for name, rows in (output_tables|more).items():
            write_csv(output/f"{name}.csv",rows)
        evidence.update(status="COMPLETE",original_stage3_final_parity="PASS", missing_inputs=[],
                        bootstrap=dict(seed=2000,draws=2000,unit="paired image cluster"))
    except (OSError,ValueError,KeyError,TypeError,AssertionError,StopIteration) as error:
        evidence.update(status="BLOCKED",reason=f"{type(error).__name__}: {error}")
        decision = dict(status="BLOCKED",scientific_decision="NOT_EVALUATED",reason=evidence["reason"],next_execution="STOP")
    evidence.update(total_elapsed_seconds=perf_counter()-start,process_cpu_seconds=process_time()-cpu)
    write_json(output/"input_audit.json",evidence)
    write_json(output/"decision.json",decision)
    print(decision["scientific_decision"],flush=True)
    if evidence["status"] == "BLOCKED":
        print(evidence["reason"],flush=True)
    return evidence["status"] == "COMPLETE"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args = parser.parse_args()
    return 0 if execute(args.manifest,args.output) else 2


if __name__ == "__main__":
    raise SystemExit(main())
