"""Archive the conditional QP-LCU run with the prospectively frozen gate."""

import argparse
from collections import defaultdict
from math import isclose, isfinite
from pathlib import Path

import numpy as np

from loopcrowd.metrics import point_spacing
from loopcrowd.qp_lcu import QP_FIELDS, REASONS, WEIGHT
from scripts.archive_lc007d import endpoint
from scripts.archive_lc008a import image_inputs
from scripts.archive_lc008b2 import TIERS
from scripts.archive_lc008d import cohort_geometry, draw_indices, intervals
from scripts.archive_lc009a import archive, hqr_decision
from scripts.archive_lc009b import diagnostic as native_profiles, objective_drift
from scripts.lc008a2_metrics import bootstrap_ap, pooled
from scripts.lc009c_density_complementarity import GROUPS
from scripts.lc009d_candidate_uniqueness import (
    POOLS, STAGES, duplicate_taxonomy, pool_view, retention_row, stage_view, summarize_retention,
    taxon_rows, taxonomy_groups,
)
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc008a import SCREEN as REPLAY_SCREEN, data_inputs, read_csv
from scripts.run_lc008c import historical_candidate_files
from scripts.run_lc009b import hqr_record
from scripts.run_lc009e import ARM, CASE, FREEZE, SCREEN, authorize, prs_record


NAME = "QP-LCU"


def decision(training, metrics, history, rules):
    result = hqr_decision(training,metrics,history,rules)
    reference = result["controls"]["HQR"]
    if any(not isclose(reference[key],rules[f"hqr_{key}_max"],rel_tol=0,abs_tol=1e-12) for key in ("mae","rmse")):
        raise ValueError("QP-LCU HQR counting gate reference differs")
    high = endpoint(metrics,rules["analysis_epochs"],"ema","final","high")
    hqr_high = endpoint(history["HQR"]["metrics"],rules["analysis_epochs"],"ema","final","high")
    if (not isclose(hqr_high["fn"],rules["hqr_high_fn_max"],rel_tol=0,abs_tol=1e-12)
            or not isclose(hqr_high["local_nap"],rules["hqr_high_nap"],rel_tol=0,abs_tol=1e-12)):
        raise ValueError("QP-LCU HQR high density reference differs")
    candidate = result["candidate"]
    result["checks"].update(mae=candidate["mae"]<=rules["hqr_mae_max"],rmse=candidate["rmse"]<=rules["hqr_rmse_max"],
                            high_fn=high["fn"]<=rules["hqr_high_fn_max"])
    result["decision"] = "pass" if all(result["checks"].values()) else "fail"
    result["high_density"] = dict(candidate=high,hqr=hqr_high)
    result["hqr_total_final_objective"] = result.pop("total_final_objective")
    result["original_final_objective"] = objective_drift(training,"final_loss",rules)
    result["qp_total_final_objective"] = objective_drift(training,"qp_total_final_loss",rules)
    result["training_pair_signal"] = dict(total_nonzero_epochs=sum(float(r["qp_selected"])>0 for r in training),
                                          mean_selected_pairs=float(np.mean([float(r["qp_selected"]) for r in training])))
    return result


def telemetry(history, rows):
    for rec,row in zip(history,rows,strict=True):
        parts={key:rec[key] for key in QP_FIELDS}
        selected=parts["qp_selected"]
        if (not all(isfinite(x) for x in parts.values()) or min(parts.values())<0
                or not isclose(rec["hqr_total_final_loss"]+WEIGHT*parts["qp_loss"],
                               parts["qp_total_final_loss"],rel_tol=1e-5,abs_tol=1e-6)
                or not isclose(parts["qp_enumerated"],sum(parts[f"qp_{k}"] for k in REASONS),abs_tol=.01)
                or not 0 <= selected <= parts["qp_eligible"]+.001 or abs(selected-parts["qp_unique_gt"])>.001
                or not 0 <= parts["qp_inactive_crops"] <= 1.00001):
            raise ValueError("QP-LCU training telemetry or objective identity differs")
        for side in ("anchor","negative"):
            for label,count in (("tier",11),("score_bin",5)):
                n=sum(parts[f"qp_{side}_{label}_{k}"] for k in range(count))
                if not isclose(n,selected,abs_tol=.002):
                    raise ValueError("QP-LCU selected histogram denominator differs")
        row.update(parts)


def references():
    return ({"HQR":{name:read_csv(hqr_record(f"{name}.csv")) for name in ("training","metrics")},
             "HQR-PRS":{name:read_csv(prs_record(f"{name}.csv")) for name in ("training","metrics")}},
            (hqr_record("e40_nested_oracle.csv"),prs_record("e40_nested_oracle.csv")))


def qp_reduction(path,files,cohort,*, taxonomy,name=NAME):
    buffers=defaultdict(list)
    ranks=defaultdict(list)
    image_taxa, transitions = [], []
    for item in files:
        image=item["image_id"]
        group,points,tiles,bounds=cohort[image]
        data=image_inputs(path,item)
        if any(not np.array_equal(data[key],value) for key,value in (
                ("points",points),("tile_bounds",tiles),("ownership_bounds",bounds))):
            raise ValueError("QP-LCU stage geometry differs from cohort")
        spacing=point_spacing(points)
        stages={s:stage_view(points,data,s,spacing) for s in STAGES}
        pools={s:{p:pool_view(points,stages[s],p) for p in POOLS} for s in STAGES}
        label=dict(model=name,image_id=image,density_group=group)
        raw={s:pools[s]["raw"] for s in STAGES}
        for pool in POOLS:
            views={s:pools[s][pool] for s in STAGES}
            for stage,view in views.items():
                ranks[stage,pool].append((group,view["metric"].ranked))
                if taxonomy:
                    for tier,delta in enumerate(TIERS[:-1]):
                        info=duplicate_taxonomy(view,tier,len(points))
                        image_taxa.extend(taxon_rows(view,info,label|dict(stage=stage,pool=pool,delta=delta),buffers))
            if taxonomy:
                for tier,delta in enumerate(TIERS[:-1]):
                    row=retention_row(points,spacing,stages,views,tier,pool,raw)
                    transitions.append(label|dict(pool=pool,delta=delta)|row)
    return ranks,image_taxa,taxonomy_groups(name,buffers),transitions


def paired_final(arms,candidate=NAME):
    for group in GROUPS:
        ranks={name:[r for g,r in ranks["final","raw"] if group in ("all",g)] for name,ranks in arms.items()}
        samples=draw_indices(len(ranks[candidate]))
        values={name:bootstrap_ap(rows,samples) for name,rows in ranks.items()}
        for name,rows in ranks.items():
            np.testing.assert_allclose(values[name][0],pooled(rows),rtol=0,atol=1e-12)
        for name,array in values.items():
            if name != candidate:
                for delta,outcome in zip(TIERS,intervals(values[candidate]-array),strict=True):
                    yield dict(model=candidate,reference=name,density_group=group,delta=delta)|outcome


def diagnostic(path,files,history,official,plan,manifest,output,*,extra_groups=None,**options):
    missing=native_profiles(path,files,history,official,plan,manifest,output,**options)
    records,tertiles=data_inputs(manifest,read_json(REPLAY_SCREEN))
    cohort=cohort_geometry(records,tertiles)
    label=options["candidate"]
    candidate,taxa,groups,transitions=qp_reduction(path,files,cohort,taxonomy=True,name=label)
    retention=summarize_retention(transitions)
    previous=Path("reports/LC-009D")
    frozen=read_json(previous/"freeze_manifest.json")["files"]
    for name,new in (("duplicate_groups",groups),("retention_groups",retention)):
        source=previous/f"{name}.csv"
        require_file(source,frozen[source.as_posix()])
        known=[r for r in read_csv(source) if r["model"] not in missing]
        if extra_groups is not None:
            known += extra_groups(name,missing)
        write_csv(output/f"e40_qp_{name}.csv",new+known)
    write_csv(output/"e40_qp_duplicate_per_image.csv",taxa)
    write_csv(output/"e40_qp_retention_per_image.csv",transitions)
    arms={label:candidate}
    for name in ("HQR","U768","HQR-PRS","QP-LCU"):
        if name in plan["references"] and name not in missing:
            directory,specs=historical_candidate_files(plan["references"][name],list(cohort))
            arms[name]=qp_reduction(directory,specs,cohort,taxonomy=False)[0]
    write_csv(output/"e40_qp_paired_final_raw_ap.csv",list(paired_final(arms,label)))
    return missing


def close_out(root,manifest,output):
    return archive(root,manifest,output,plan_path=SCREEN,freeze_path=FREEZE,arm=ARM,case_label=CASE,
                   bind_owner=authorize,decide=decision,add_telemetry=telemetry,extra_references=references,
                   diagnostic=diagnostic,candidate=NAME)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("run-root","manifest","output"):
        parser.add_argument(f"--{key}",type=Path,required=True)
    args=parser.parse_args()
    return 0 if close_out(args.run_root,args.manifest,args.output) else 2


if __name__ == "__main__":
    raise SystemExit(main())
