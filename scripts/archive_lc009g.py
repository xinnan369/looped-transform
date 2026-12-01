"""Verify and archive both LC-009G arms after the detached queue exits."""

import argparse
import gzip
import json
from pathlib import Path
from shutil import copyfile
from statistics import mean

import numpy as np

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, write_json
from loopcrowd.lcsr_diagnostic import HQR_SCHEMA, QACS_SCHEMA, evidence_ref
from scripts.archive_lc007d import endpoint, stability, verify_case
from scripts.archive_lc008b2 import TIERS
from scripts.archive_lc008d import cohort_geometry, draw_indices, intervals
from scripts.archive_lc008f import coordinate_rows, historical_tables
from scripts.archive_lc009a import rank_evidence
from scripts.archive_lc009e import qp_reduction
from scripts.archive_lc009f import telemetry
from scripts.lc008a2_metrics import bootstrap_ap, pooled
from scripts.lc009c_density_complementarity import GROUPS, assert_fields, count_draws
from scripts.lc009d_candidate_uniqueness import summarize_retention
from scripts.run_lc007a import write_csv
from scripts.run_lc007d import read_json
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc007i import EXPOSURE_FIELDS
from scripts.run_lc008a import SCREEN, data_inputs, read_csv
from scripts.archive_lc008a import image_inputs
from scripts.run_lc009g import ARMS, EPOCHS, PARENT, RECIPES, SCOPE, STEPS, TOTAL


WINDOWS = ((36,40),(156,160))
HISTORICAL_LIMITS = dict(mae=18.155,rmse=23.222588272729265,local_nap=.3512938785239617,
                         fp=1730.,fn=1224.8,cv=.04555234370687862,absolute_drift=.03,high_fn=726.4)
BETTER_HIGHER = {"local_nap","high_nap"}


def overall(training,metrics,lo,hi):
    epochs=tuple(range(lo,hi+1))
    result=endpoint(metrics,epochs,"ema","final","all")
    high=endpoint(metrics,epochs,"ema","final","high")
    rules=dict(analysis_epochs=epochs,loss_reference_epochs=tuple(range(lo-5,lo)),
               late_mae_sample_cv_max=.1,absolute_relative_final_loss_change_max=.03)
    stable=stability(training,metrics,rules)
    result.update(cv=stable["sample_mae_cv"],original_loss_drift=stable["relative_final_loss_change"],
                  absolute_drift=abs(stable["relative_final_loss_change"]),high_fn=high["fn"],high_nap=high["local_nap"])
    return result


def historical_scorecard(values):
    return dict(mae=values["mae"]<=HISTORICAL_LIMITS["mae"],rmse=values["rmse"]<=HISTORICAL_LIMITS["rmse"],
                local_nap=values["local_nap"]>HISTORICAL_LIMITS["local_nap"],
                fp=values["fp"]<HISTORICAL_LIMITS["fp"],fn=values["fn"]<HISTORICAL_LIMITS["fn"],
                cv=values["cv"]<HISTORICAL_LIMITS["cv"],absolute_drift=values["absolute_drift"]<=HISTORICAL_LIMITS["absolute_drift"],
                high_fn=values["high_fn"]<=HISTORICAL_LIMITS["high_fn"])


def decisions(tables):
    archive=Path("reports/LC-009F/training_results")
    specs=read_json(archive/"index.json")["files"]
    old={}
    for key in ("metrics","training"):
        name=f"{key}.csv"
        require_file(archive/name,specs[name]["sha256"],specs[name]["bytes"])
        old[key]=read_csv(archive/name)
    references={"QPR_seed42_batch2":old,"U768_seed42_batch2":historical_tables()["U768"]}
    windows={}
    endpoints=[]
    for lo,hi in WINDOWS:
        key=f"E{lo}–{hi}"
        values={arm:overall(t["training"],t["metrics"],lo,hi) for arm,t in tables.items()}
        a,b=(values[arm] for arm in ARMS)
        metrics=(*HISTORICAL_LIMITS,"high_nap")
        checks={k:a[k]>b[k] if k in BETTER_HIGHER else a[k]<b[k] for k in metrics}
        windows[key]=dict(arms=values,paired_checks=checks,all_nine_pass=all(checks.values()),
                          qpr_minus_unshared={k:a[k]-b[k] for k in metrics},
                          historical_scorecards={arm:historical_scorecard(v) for arm,v in values.items()})
        if hi==40:
            past={name:overall(t["training"],t["metrics"],lo,hi) for name,t in references.items()}
            windows[key]["historical_arms"]=past
            windows[key]["qpr_minus_historical"]={name:{k:a[k]-v[k] for k in metrics} for name,v in past.items()}
            windows[key]["unshared_minus_historical"]={name:{k:b[k]-v[k] for k in metrics} for name,v in past.items()}
        for label,epochs in ((key,range(lo,hi+1)),(f"E{hi}",[hi])):
            for arm,table in tables.items():
                for group in GROUPS:
                    endpoints.append(dict(window=label,arm=arm,density_group=group)|
                        endpoint(table["metrics"],epochs,"ema","final",group))
            if hi==40:
                for arm,table in references.items():
                    for group in GROUPS:
                        endpoints.append(dict(window=label,arm=arm,density_group=group)|
                            endpoint(table["metrics"],epochs,"ema","final",group))
    return dict(status="COMPLETE / READY_FOR_REVIEW",windows=windows,historical_thresholds=HISTORICAL_LIMITS,
                scientific_decision=("PAIRED_ALL_NINE_PASS" if windows["E156–160"]["all_nine_pass"]
                                     else "PAIRED_JOINT_GATE_FAIL"),next_execution="STOP"),endpoints


def put(source,destination,*,compressed=False):
    if source.is_file():
        destination.parent.mkdir(parents=True,exist_ok=True)
        if compressed:
            destination.write_bytes(gzip.compress(source.read_bytes(),mtime=0))
        else:
            copyfile(source,destination)


def copy_runtime(root, archive):
    for name in ("authorization.json","launch_time.txt","exit_time.txt","exit_status.txt"):
        put(root/name,archive/name)
    put(root.parent/"supervisor.log",archive/"supervisor.log.gz",compressed=True)
    for arm in ARMS:
        source=root/arm
        out=archive/arm
        for name in ("launch_time.txt","exit_time.txt","exit_status.txt"):
            put(source/name,out/name)
        put(source/"runner.log",out/"runner.log.gz",compressed=True)
        work=source/"run"
        for name in ("queue_progress.json","gpu_phases.jsonl","device_memory_start.json","device_memory_end.json",
                     "launch_inputs.json","exposure.json"):
            put(work/name,out/name)
        for name in ("background_start.txt","background_end.txt"):
            put(work/name,out/f"{name}.gz",compressed=True)
        for name in ("run_manifest.json","checkpoint_index.json","mismatched_epoch.json"):
            put(work/"train"/name,out/name)
        put(work/"train/history.json",out/"history.json.gz",compressed=True)
        for epoch in (40,EPOCHS):
            folder=work/"train"/f"paired_e{epoch}_ema"
            put(folder/"progress.json",out/f"e{epoch}_seal.json")
            put(folder/"images.jsonl",out/f"e{epoch}_native_index.jsonl")


def verify_arm(root,archive,arm,owner,validation,tertiles):
    bundle=root/arm
    run=bundle/"run"
    path=run/"train"
    if not (path/"history.json").is_file():
        return None
    launch=read_json(run/"launch_inputs.json")
    manifest=read_json(path/"run_manifest.json")
    initial=manifest["paired_initialization"]
    planned=read_json(run/"exposure.json")
    complete=(bundle/"exit_status.txt").read_text().strip()=="0"
    recipe_hash=file_sha(RECIPES[arm])
    if recipe_hash!=owner["recipe_sha256"][arm] or launch["config_sha256"]!=json_digest(manifest["config"]):
        raise ValueError(f"{arm} recipe binding differs")
    plan=dict(arms={arm:dict(variant=launch["recipe"]["variant"])},
              limits_if_approved=dict(epochs_per_run=EPOCHS,updates_per_epoch=STEPS))
    preflight=dict(planned_starts={f"43/{arm}":dict(initial_sha256=initial["state_sha256"],config_sha256=launch["config_sha256"])},
                   data=dict(manifest_sha256=launch["manifest_sha256"],pretrained_weight_sha256=launch["weight_sha256"],
                             train_only_density_tertiles=tertiles,ordered_val_ids=[r.image_id for r in validation]))
    case,training,metrics,images,_=verify_case(path,43,arm,plan,preflight,planned,complete,owner["code_commit"],depth_calls=4)
    history=read_json(path/"history.json")
    for actual,expected in zip(history,planned[:len(history)],strict=True):
        if actual["crops"]!=360 or any(actual[k]!=expected[k] for k in EXPOSURE_FIELDS):
            raise ValueError(f"{arm} observed exposure differs at E{actual['epoch']}")
    if arm=="QPR":
        rank_evidence(history,training)
        telemetry(history,training)
    for name,rows in (("training",training),("metrics",metrics),("images",images)):
        write_csv(archive/arm/f"{name}.csv",rows)
    ledgers={}
    if complete:
        progress=read_json(run/"queue_progress.json")
        if progress["successful_updates"]!=TOTAL or progress["execution"]!="completed":
            raise ValueError(f"{arm} resource totals differ")
        for epoch in (40,EPOCHS):
            folder=path/f"paired_e{epoch}_ema"
            seal=read_json(folder/"progress.json")
            index=folder/"images.jsonl"
            refs=[json.loads(line) for line in index.read_text(encoding="utf-8").splitlines()]
            saved=read_json(path/"checkpoint_index.json")[epoch-1]
            known=history[epoch-1]["paired_ledger_index"]
            if (seal["schema"]!=(HQR_SCHEMA if arm=="QPR" else QACS_SCHEMA)
                    or (seal["epoch"],seal["ema_step"],seal["status"],seal["policy"],seal["collected_images"])
                    !=(epoch,epoch*STEPS,"complete","ema",40)
                    or seal["code_commit"]!=owner["code_commit"] or seal["config_sha256"]!=launch["config_sha256"]
                    or seal["manifest_sha256"]!=launch["manifest_sha256"]
                    or seal["image_index"]!=known or evidence_ref(index)!=known
                    or seal["checkpoint"]["sha256"]!=saved["sha256"] or saved["step"]!=epoch*STEPS
                    or [r["image_id"] for r in refs]!=preflight["data"]["ordered_val_ids"]
                    or sum(r["gt"] for r in refs)!=4295
                    or len({r["path"] for r in refs})!=40):
                raise ValueError(f"{arm} E{epoch} checkpoint or native index binding differs")
            if epoch==EPOCHS and seal["checkpoint"]!=evidence_ref(path/"last.pt"):
                raise ValueError(f"{arm} final native seal differs from retained checkpoint")
            for item in refs:
                if Path(item["path"]).name!=item["path"]:
                    raise ValueError("invalid candidate filename")
                require_file(folder/item["path"],item["sha256"],item["bytes"])
            ledgers[epoch]=(folder,refs)
    return dict(case=case,training=training,metrics=metrics,images=images,initial=initial,complete=complete,
                planned=planned,ledgers=ledgers)


def candidate_diagnostics(tables,archive,cohort):
    for epoch in (40,EPOCHS):
        ranks={}
        counts={}
        for arm,result in tables.items():
            path,files=result["ledgers"][epoch]
            ranks[arm],taxa,groups,trans=qp_reduction(path,files,cohort,taxonomy=True,name=arm)
            target=archive/arm
            for name,rows in (("duplicate_per_image",taxa),("duplicate_groups",groups),
                              ("retention_per_image",trans),("retention_groups",summarize_retention(trans))):
                write_csv(target/f"e{epoch}_{name}.csv",rows)
            if arm=="QPR":
                geo=[]
                for item in files:
                    image=item["image_id"]
                    group,points,*_=cohort[image]
                    rows,_=coordinate_rows(image_inputs(path,item),"final",points,
                                           dict(model=arm,image_id=image,density_group=group))
                    geo.extend(rows)
                write_csv(target/f"e{epoch}_native_refined_geometry.csv",geo)
            counts[arm]=[
                dict(density_group=r["density_group"],signed_count_error=int(r["count_error"]),
                     fp=int(r["local_fp"]),fn=int(r["local_fn"]))
                for r in result["images"] if (r["epoch"],r["policy"],r["stage"])==(epoch,"ema","final")
            ]
        pooled_rows,paired=[],[]
        for group in GROUPS:
            with_group={arm:[value for g,value in data["final","raw"] if group in ("all",g)] for arm,data in ranks.items()}
            points={arm:pooled(items) for arm,items in with_group.items()}
            for arm,data in ranks.items():
                for (stage,pool),items in data.items():
                    if pool=="raw":
                        actual=pooled([item for g,item in items if group in ("all",g)])
                        expected=endpoint(tables[arm]["metrics"],[epoch],"ema",stage,group)
                        assert_fields({"local_nap":actual[-1]},expected,("local_nap",),f"{arm} {stage} E{epoch} AP")
                    else:
                        actual=pooled([item for g,item in items if group in ("all",g)])
                    pooled_rows.extend(dict(arm=arm,stage=stage,pool=pool,density_group=group,delta=delta,ap=float(value))
                                       for delta,value in zip(TIERS,actual,strict=True))
            samples=draw_indices(len(with_group["QPR"]))
            draws={arm:bootstrap_ap(items,samples) for arm,items in with_group.items()}
            for arm,values in draws.items():
                np.testing.assert_allclose(values[0],points[arm],rtol=0,atol=1e-12)
            for delta,summary in zip(TIERS,intervals(draws["QPR"]-draws["Unshared"]),strict=True):
                paired.append(dict(density_group=group,metric="raw_ap",delta=delta)|summary)
            if group=="all":
                a,b=(count_draws(counts[arm],samples) for arm in ARMS)
                for key in a:
                    summary,=intervals((a[key]-b[key])[:,None])
                    paired.append(dict(density_group=group,metric=key,delta="")|summary)
        write_csv(archive/f"e{epoch}_pooled_ap.csv",pooled_rows)
        write_csv(archive/f"e{epoch}_paired_bootstrap.csv",paired)


def archive(root,manifest,output):
    output.mkdir()
    copy_runtime(root,output)
    evidence=dict(cpu_preflight="SKIPPED_BY_OWNER",synthetic_tests="SKIPPED_BY_OWNER",next_execution="STOP",
                  external_download_bytes=0,planned_arms=list(ARMS),cases={})
    initial={}
    failure=[]
    tables={}
    try:
        owner=read_json(root/"authorization.json")
        if owner["scope"]!=SCOPE or owner["epochs"]!=EPOCHS or owner["updates_per_arm"]!=TOTAL:
            raise ValueError("paired owner scope differs")
        evidence["execution_commit"]=owner["code_commit"]
        evidence["source_tree"]=owner["source_tree"]
        validation,tertiles=data_inputs(manifest,read_json(SCREEN))
        cohort=cohort_geometry(validation,tertiles)
        for arm in ARMS:
            try:
                value=verify_arm(root,output,arm,owner,validation,tertiles)
                if value is not None:
                    tables[arm]=value
                    initial[arm]=value["initial"]
                    evidence["cases"][arm]=value["case"]
            except (ValueError,KeyError,OSError,AssertionError,RuntimeError) as error:
                failure.append(f"{arm}: {error}")
        if tuple(tables)!=ARMS or not all(result["complete"] for result in tables.values()):
            for arm in ARMS:
                if arm not in tables or not tables[arm]["complete"]:
                    status=root/arm/"run/queue_progress.json"
                    failure.append(f"{arm}: {read_json(status).get('reason','incomplete') if status.is_file() else 'unavailable or not started'}")
            raise ValueError("both arms did not complete with verifiable evidence")
        a,b=(tables[arm] for arm in ARMS)
        if a["planned"]!=b["planned"] or a["initial"]["backbone_sha256"]!=b["initial"]["backbone_sha256"]:
            raise ValueError("paired exposure or pretrained backbone differs")
        result,endpoints=decisions(tables)
        write_csv(output/"endpoints.csv",endpoints)
        candidate_diagnostics(tables,output,cohort)
        evidence.update(status="COMPLETE / READY_FOR_REVIEW",bootstrap=dict(seed=2000,draws=2000,unit="paired image cluster"))
    except (ValueError,KeyError,OSError,TypeError,AssertionError,RuntimeError) as error:
        failure.append(str(error))
        evidence.update(status="BLOCKED / PARTIAL_EVIDENCE_ARCHIVED",reasons=failure)
        result=dict(status=evidence["status"],scientific_decision="NOT_EVALUATED",next_execution="STOP",reasons=failure)
    evidence["paired_initialization"]=initial
    write_json(output/"evidence.json",evidence)
    write_json(output/"decision.json",result)
    write_json(output/"index.json",dict(status=evidence["status"],execution_commit=evidence.get("execution_commit"),
               next_execution="STOP",files={p.relative_to(output).as_posix():evidence_ref(p)
                                            for p in sorted(output.rglob("*")) if p.is_file()}))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for option in ("run-root","manifest","output"):
        parser.add_argument(f"--{option}",type=Path,required=True)
    args=parser.parse_args()
    print(archive(args.run_root,args.manifest,args.output)["status"],flush=True)


if __name__=="__main__":
    main()
