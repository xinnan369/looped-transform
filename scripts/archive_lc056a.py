"""Publish task-scoped aggregate evidence only. Private inputs, images and giant checkpoints remain local."""
from pathlib import Path
import csv,gzip,io,json,shutil
import numpy as np
from loopcrowd.training import FULL_SHB_UPDATE_FIELDS,DENSITY_FIELDS
from loopcrowd.lc055a_loss import FIELDS as REGION
from scripts.prepare_lc054a import csvrows,writecsv,load,ref,write,need,SIZES,TRIG,git
from scripts.prepare_lc056a import ORDER,ARMS,DS,N,STEPS,DEST,FREEZE,ROOT,CAP
from scripts.eval_lc056a import FIELDS,RES
from scripts.stats_lc056a import stats
from scripts.lc055a_telemetry import summary as sensor_summary
AUX=("lambda_point","complete_point","weighted_point","density_plus_final_G","early_point","final_point","hqr_rank","qp","qpc")
def gzcopy(inp,out):
    with inp.open("rb") as a,out.open("wb") as b,gzip.GzipFile(filename="",mode="wb",fileobj=b,mtime=0,compresslevel=6) as z:shutil.copyfileobj(a,z)
def archive_steps(d,a,epochs,dest):
    sc=("epoch","step","lr",*FULL_SHB_UPDATE_FIELDS,*DENSITY_FIELDS,*AUX,*REGION)
    pos=0;region=True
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
    lines=["# LC-056A R2: MAE-first single-seed development evidence","",f"Technical disposition: **{technical}**. All trained models start independently with seed 42; SHA was scored once at the owner-requested checkpoint.",""]
    for pr in ("native512","adaptive"):
        lines+=["## "+pr,"","| Domain | Rank | Arm | MAE | vs direct parent | vs BJ-P |","|---|---:|---|---:|---:|---:|"]
        for r in outs["rank_domain"]:
            if r["protocol"]==pr:lines.append(f"| {r['dataset']} | {r['rank']} | {r['arm']} | {r['mae']:.4f} | {r['direct_delta_mae']:+.4f} | {r['common_delta_mae']:+.4f} |")
        lines+=["","| Unified rank | Complete recipe | Equal-domain mean MAE reduction vs BJ-P | Regressing domains |","|---:|---|---:|---|"]
        for r in outs["rank_unified"]:
            if r["protocol"]==pr:lines.append(f"| {r['rank']} | {r['arm']} | {r['mean_reduction_percent']:.4f}% | {r['regressing_domains'] or 'none'} |")
        lines+=[""]
    lines+=["Primary candidate(s) for future replication: "+", ".join(r["arm"] for r in outs["rank_unified"] if r["protocol"]=="native512" and r["rank"]==1)+". No automatic extra training.",
       "Paired 2,000 image bootstraps express cohort variability conditional on this seed, not across-seed robustness. Informal changes can cross zero. Empty images are included once in MAE, not an independent veto. Only six NWPU images trigger the adaptive route. No hidden test, claim of general superiority, or inference from an inactive crop policy. UJ-P is descriptive. Historical rankings were recomputed for this R2 rule; they are not LC-055A acceptance outcomes."]
    (DEST/"paper_tables.md").write_text("\n".join(lines)+"\n",encoding="utf8")
def archive():
    terminal=load(ROOT/"terminal.json");need(terminal["status"] in ("BLOCKED","PARTIAL","READY_FOR_REVIEW"),"active batch not scoreable")
    f=load(FREEZE);ledger=load(ROOT/"resources.json") if (ROOT/"resources.json").is_file() else []
    charges=[sum(r["charged_seconds"] for r in ledger if r["dataset"] in ("SHA","SHB"))]+[sum(r["charged_seconds"] for r in ledger if (r["dataset"],r["arm"])==("NWPU",a)) for a in ARMS]
    breach=sum(r["charged_seconds"] for r in ledger)>CAP or any(v>m for v,m in zip(charges,[21600,10800,10800,10800,10800]))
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
                    if not line or (line.startswith("LC-056A ") and " started, " in line):continue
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
        need(len(complete)==12 and len(raw)==7984 and sum(r["source"]=="same_run_512_reused" for r in raw)==1976 and
            sum(r["protocol"]=="adaptive" and r["source"]=="measured" for r in raw)==2016 and sum(r["updates"] for r in states)==152640,"fullness")
    writecsv(DEST/"gpu_telemetry_summary.csv",sensors,fields=["dataset","arm","phase",*sensor_summary([])])
    writecsv(DEST/"groups.csv",states);writecsv(DEST/"per_image.csv",raw,FIELDS);writecsv(DEST/"resources.csv",res,RES)
    writecsv(DEST/"raw_log_receipts.csv",logs,fields=["dataset","arm","stage","raw_log_bytes","raw_log_sha256","exit","duration_s","status"])
    history_resources=[r for r in csvrows(Path("reports/LC-054A/resources.csv")) if r["seed"]=="42"]
    history_resources+=csvrows(Path("reports/LC-055A/resources.csv"));outs=stats(raw,history_resources+res,DEST);paper(outs,terminal["status"])
    for name in ("sha_training_sealed.json","sha-checkpoint.json","awaiting-owner.json"):
        if (ROOT/name).is_file():shutil.copyfile(ROOT/name,DEST/name)
    orig=ROOT/"all_training_sealed.json"
    if orig.exists():shutil.copyfile(orig,DEST/"all_training_sealed.json")
    stopped=ROOT/"stopped_dispositions.json"
    if stopped.exists():shutil.copyfile(stopped,DEST/"stopped_dispositions.json")
    write(DEST/"charged.json",[clean_exit(x) for x in ledger]);write(DEST/"terminal.json",terminal)
    write(DEST/"evidence.json",dict(issue=169,previous_review=6510908890,technical=terminal["status"],freeze=ref(FREEZE),training_commit=load(ROOT/"admission.json")["revision"] if (ROOT/"admission.json").exists() else "",completed=[d+"/"+a for d,a in complete],new_predictions=len(raw),charge_s=sum(x["charged_seconds"] for x in ledger),raw_inputs_in_git=False,
        files={str(p.relative_to(DEST)):ref(p) for p in sorted(DEST.rglob("*")) if p.is_file() and p.name!="evidence.json"}))
