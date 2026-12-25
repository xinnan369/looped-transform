"""Publish task-scoped aggregate evidence only. Private inputs, images and giant checkpoints remain local."""
from pathlib import Path
import csv,gzip,io,json,shutil
import numpy as np
from loopcrowd.training import FULL_SHB_UPDATE_FIELDS,DENSITY_FIELDS
from loopcrowd.lc055a_loss import FIELDS as REGION
from scripts.prepare_lc054a import csvrows,writecsv,load,ref,write,need,SIZES,TRIG,git
from scripts.prepare_lc055a import ORDER,ARMS,DS,N,STEPS,DEST,FREEZE,ROOT,CAP
from scripts.eval_lc055a import FIELDS,RES
from scripts.stats_lc055a import stats
from scripts.lc055a_telemetry import summary as sensor_summary
AUX=("lambda_point","complete_point","weighted_point","density_plus_final_G","early_point","final_point","hqr_rank","qp","qpc")
def gzcopy(inp,out):
    with inp.open("rb") as a,out.open("wb") as b,gzip.GzipFile(filename="",mode="wb",fileobj=b,mtime=0,compresslevel=6) as z:shutil.copyfileobj(a,z)
def archive_steps(d,a,epochs,dest):
    sc=("epoch","step","lr",*FULL_SHB_UPDATE_FIELDS,*DENSITY_FIELDS,*AUX,*REGION)
    pos=0;region=a in ("BJ-PG","BJ-PLG")
    with dest.open("wb") as f,gzip.GzipFile(filename="",mode="wb",fileobj=f,mtime=0,compresslevel=6) as g,io.TextIOWrapper(g,encoding="utf-8",newline="") as s:
        ow=csv.writer(s,lineterminator="\n");ow.writerow(sc)
        for e,h in enumerate(epochs,1):
            rows=h["full_shb_updates"];ds=h["density_updates"];aux=h["auxiliary_updates"]
            spans=h["lc055a_region_updates"] if region else [[""]*len(REGION)]*len(rows)
            need(e==h["epoch"] and len(rows)==STEPS[d],"partial epoch may not masquerade as complete")
            for lr,v,v2,v3,v4 in zip(h["learning_rates"],rows,ds,aux,spans,strict=True):
                pos+=1
                if region:need(len(v4)==len(REGION) and np.isfinite(v4).all() and v4[8]==0 and v4[7]<=2e-6,"bad region trace")
                need(len(v)==len(FULL_SHB_UPDATE_FIELDS) and len(v2)==len(DENSITY_FIELDS) and len(v3)==len(AUX),"step decomposition")
                ow.writerow((e,pos,lr,*v,*v2,*v3,*v4))
    return pos
def paper(outs,technical):
    lines=["# LC-055A: single-seed development screen","",f"Technical disposition: **{technical}**. All estimates use seed 42. The accuracy gate is separate from technical completion.","",
       "| Data | Inference | Cell | MAE | RMSE | Bias | NAE (>0) | GAME3 |","|---|---|---|---:|---:|---:|---:|---:|"]
    for r in outs["matrix"]:
        x=lambda k:format(r[k],".4f") if r[k]!="" else "—"
        lines.append("| "+" | ".join([r["dataset"],r["protocol"],r["arm"],*[x(m) for m in ("mae","rmse","bias","nae","game3")]])+" |")
    lines+=["","## Registered native512 screen",""]
    for r in outs["cross_domain"]:
        label="incomplete" if r["candidate"]=="" else ("passes" if r["candidate"] else "does not pass")
        lines.append(f"- {r['arm']}: {r['passing_domains']} passing domains out of {r['technical_coverage']} covered; cross-domain screen: {label}.")
    lines+=["","## Interpretation","",
       "Results are per-domain, seed-42 development screens rather than multi-seed evidence. Native512 is primary; adaptive is secondary. NWPU has only six 1024 triggers, all empty; unchanged rows are exact same-run reuse, not independent samples. Historical UJ-P is context, not a sharing ablation. BJ-L uses fixed point supervision; BJ-R includes a density prior. No claims on the hidden test or across arbitrary backbones.",
       "","See paired.csv (including the interaction), fusion.csv, strata.csv, nwpu.csv and gates.csv. Partial or blocked cells are never substituted. No accuracy-triggered retraining, paper replacement or automatic merge."]
    (DEST/"paper_tables.md").write_text("\n".join(lines)+"\n",encoding="utf8")
def archive():
    terminal=load(ROOT/"terminal.json");need(terminal["status"] in ("BLOCKED","PARTIAL","READY_FOR_REVIEW"),"active batch not scoreable")
    f=load(FREEZE);ledger=load(ROOT/"resources.json") if (ROOT/"resources.json").is_file() else []
    charges=[sum(r["charged_seconds"] for r in ledger if r["dataset"] in ("SHA","SHB"))]+[sum(r["charged_seconds"] for r in ledger if (r["dataset"],r["arm"])==("NWPU",a)) for a in ARMS]
    breach=sum(r["charged_seconds"] for r in ledger)>CAP or any(v>m for v,m in zip(charges,[16200,10800,10800,10800]))
    if breach:terminal=dict(terminal,status="BLOCKED",measured_budget_breach=True)
    # Always publish a failure record, including a measured overshoot, rather than losing the evidence.
    complete=[];raw=[];res=[];states=[];logs=[];sensors=[]
    # Public repo only: retain exact private diagnostics locally; publish status and content digests.
    def clean_exit(r):
        return {k:v for k,v in r.items() if k!="error"}|dict(error="" if not r.get("error") else r["status"]+"; full diagnostic retained in local run")
    if "reason" in terminal:
        terminal=dict(terminal,reason="Shared runtime/resource guard; exact diagnostic kept in local terminal receipt.",local_terminal_sha256=ref(ROOT/"terminal.json")["sha256"])
    for d,a in ORDER:
        local=ROOT/(d+"_"+a);o=DEST/"groups"/(d+"_"+a);o.mkdir(parents=True,exist_ok=True)
        phase={r["phase"]:r for r in ledger if (r["dataset"],r["arm"])==(d,a)}
        for stage,r in phase.items():
            sp=local/(stage+"-telemetry.csv")
            if sp.is_file():
                readings=csvrows(sp);shutil.copyfile(sp,o/(stage+"-telemetry.csv"))
                sensors.append(dict(dataset=d,arm=a,phase=stage,**sensor_summary(readings)))
            log=local/(stage+".log");need(ref(log)==r["log"],"raw run log no longer matches")
            # Copy exact raw stdout only when every line is a registered aggregate epoch
            # or our stage banner. Private paths and arbitrary exception messages stay local.
            safe=True
            with log.open(encoding="utf8",errors="replace") as stream:
                for line in stream:
                    line=line.strip()
                    if not line or (line.startswith("LC-055A ") and " started, " in line):continue
                    if not line.startswith("{"):safe=False;break
                    try:payload=json.loads(line)
                    except ValueError:safe=False;break
                    if not {"epoch","global_step","full_shb_updates","density_updates"}<=set(payload) or any(k in payload for k in ("images","points","coordinates","annotation","image_path")):safe=False;break
            if safe:gzcopy(log,o/(stage+".log.gz"))
            logs.append(dict(dataset=d,arm=a,stage=stage,raw_log_bytes=r["log"]["bytes"],raw_log_sha256=r["log"]["sha256"],exit=r["exit"],duration_s=r["charged_seconds"],status=r["status"]))
            tail=local/(stage+"-exit.json");write(o/(stage+"-exit.json"),clean_exit(r)|{"local_receipt":ref(tail)})
        train=local/"training"/a
        history=load(train/"history.json") if (train/"history.json").exists() else []
        ne=len(history)
        pos=archive_steps(d,a,history,o/"step_ledger.csv.gz") if history else 0
        compact=[]
        for h in history:
            compact.append({k:h[k] for k in ("epoch","optimizer_updates","global_step","ema_step","loss","amp_skipped_updates","sampled_gt","padding_pixels","valid_crop_pixels","overflow_gt","image_order_sha256","crop_order_sha256","peak_train_allocated_bytes","peak_train_reserved_bytes") if k in h})
        write(o/"epochs.json",compact)
        rm=train/"run_manifest.json"
        if rm.is_file():
            native=load(rm);keys=("execution","config","config_sha256","seed","data_sha256","initial_state_sha256","precision","git_commit","train_only","global_step","completed_epochs","validation_sweeps","official_forwards","warmup_updates","updates_per_epoch","best_epoch","checkpoints")
            write(o/"run_manifest.json",dict(raw_private=ref(rm),verified_fields={k:native[k] for k in keys if k in native}))
        for name in ("history.json","checkpoint_index.json","mismatched_epoch.json"):
            q=train/name
            if q.exists():gzcopy(q,o/(name+".gz"))
        ck=train/"last.pt"
        if ck.exists():
            write(o/"checkpoint-reference.json",dict(epoch=ne,sha=ref(ck),published_weights=False))
        training=phase.get("train",{}).get("status","NOT_RUN");evaluation=phase.get("eval",{}).get("status","NOT_RUN")
        if training=="COMPLETED":need(ne==80 and pos==80*STEPS[d],"invalid sealed history")
        qe=local/"eval-complete.json"
        if evaluation=="COMPLETED":
            need(training=="COMPLETED" and qe.is_file(),"missing seal")
            fact=load(qe);need(ref(local/"per_image.csv")==fact["per_image"] and ref(local/"eval-resources.csv")==fact["resources"],"eval hashes")
            rows=csvrows(local/"per_image.csv");rr=csvrows(local/"eval-resources.csv")
            need(len(rows)==2*SIZES[d] and (fact["native512"],fact["actual1024"],fact["reuse"])==(SIZES[d],TRIG[d],SIZES[d]-TRIG[d]),"incomplete route")
            raw+=rows;res+=rr;complete.append((d,a))
        elif (local/"per_image.csv").is_file():
            shutil.copyfile(local/"per_image.csv",o/"PARTIAL-unscored.csv")
        states.append(dict(dataset=d,arm=a,training=training,eval=evaluation,epochs=ne,updates=pos,scheduled_updates=80*STEPS[d],
            seconds_train=phase.get("train",{}).get("charged_seconds",""),seconds_eval=phase.get("eval",{}).get("charged_seconds",""),
            peak_train_allocated_bytes=max((r["peak_train_allocated_bytes"] for r in history),default=""),peak_train_reserved_bytes=max((r["peak_train_reserved_bytes"] for r in history),default="")))
    if terminal["status"]=="READY_FOR_REVIEW":
        need(len(complete)==9 and len(raw)==5988 and sum(r["source"]=="same_run_512_reused" for r in raw)==1482 and
            sum(r["protocol"]=="adaptive" and r["source"]=="measured" for r in raw)==1512 and sum(r["updates"] for r in states)==114480,"fullness")
    writecsv(DEST/"gpu_telemetry_summary.csv",sensors,fields=["dataset","arm","phase",*sensor_summary([])])
    writecsv(DEST/"groups.csv",states);writecsv(DEST/"per_image.csv",raw,FIELDS);writecsv(DEST/"resources.csv",res,RES)
    writecsv(DEST/"raw_log_receipts.csv",logs,fields=["dataset","arm","stage","raw_log_bytes","raw_log_sha256","exit","duration_s","status"])
    history_resources=[r for r in csvrows(Path("reports/LC-054A/resources.csv")) if r["seed"]=="42"]
    outs=stats(raw,history_resources+res,DEST);paper(outs,terminal["status"])
    orig=ROOT/"all_training_sealed.json"
    if orig.exists():shutil.copyfile(orig,DEST/"all_training_sealed.json")
    stopped=ROOT/"stopped_dispositions.json"
    if stopped.exists():shutil.copyfile(stopped,DEST/"stopped_dispositions.json")
    write(DEST/"charged.json",[clean_exit(x) for x in ledger]);write(DEST/"terminal.json",terminal)
    write(DEST/"evidence.json",dict(issue=167,previous_review=6506451522,technical=terminal["status"],freeze=ref(FREEZE),training_commit=load(ROOT/"admission.json")["revision"] if (ROOT/"admission.json").exists() else "",completed=[d+"/"+a for d,a in complete],new_predictions=len(raw),charge_s=sum(x["charged_seconds"] for x in ledger),raw_inputs_in_git=False,
        files={str(p.relative_to(DEST)):ref(p) for p in sorted(DEST.rglob("*")) if p.is_file() and p.name!="evidence.json"}))
