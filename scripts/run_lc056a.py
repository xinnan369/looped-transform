"""R2 one-shot local scheduler. All four SHA train to E80 before a single fixed SHA checkpoint; no epoch or protocol selection."""
import argparse,contextlib,datetime as dt,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
from shutil import copyfile,disk_usage
import torch
from scripts.prepare_lc054a import git,ref,load,write,need
from scripts.run_lc054a import idle
from scripts.prepare_lc056a import FREEZE,DEST,BASE,BRANCH,ROOT,BOUNDS,CAP,ORDER,DS,DOM,N,STEPS,ARMS,manifest,newplan,training_cell,weight_binding
from scripts.lc056a_train import bindings
from scripts.lc055a_telemetry import Sampler
from scripts.eval_lc056a import cache_eval,deployed,evaluate
READY=Path.home()/"loopcrowd-lc056a-ready-01"
def now():return dt.datetime.now(dt.timezone.utc)
def timestamp():return now().isoformat()
def verify_clock(when=None):
    # LC-055A date does not apply; current issue authorizes immediate start after freeze.
    return None
def receipt(path,content):
    tmp=path.with_name(path.name+".tmp");write(tmp,content);os.replace(tmp,path)
def loadnow(p):return json.loads(p.read_text(encoding="utf8"))
def verified_revision():
    f=load(FREEZE);revision=git("rev-parse","HEAD")
    need(f["status"]=="PASS_CPU_FREEZE" and f["base"]==BASE and f["budgets_seconds"]==BOUNDS and f["version"]=="R2","invalid freeze")
    need(git("branch","--show-current")==BRANCH and not git("status","--porcelain","--untracked-files=no"),"wrong or dirty branch")
    git("merge-base","--is-ancestor",BASE,f["implementation_commit"])
    need(git("rev-parse","HEAD^")==f["implementation_commit"],"not the specific pre-execution freeze commit")
    need(git("diff","--name-only",f["implementation_commit"],"HEAD")==str(FREEZE),"freeze commit must touch only its receipt")
    need(git("show","HEAD:"+str(FREEZE))==FREEZE.read_text().strip(),"freeze not tracked")
    for p,record in {**f["source_hashes"],**f["anchors"]}.items():need(ref(p)==record,"changed frozen source "+p)
    need(weight_binding()==f["weights"] and torch.__version__==f["torch"] and torch.version.cuda==f["cuda_build"],"source/runtime changed")
    for ds,arm in ORDER:
        need(ref(manifest(ds))==f["training"][ds]["manifest"] and newplan(ds,arm)["config_sha256"]==f["init"][ds+"/"+arm]["config_sha256"],"cell manifest/config changed")
    return f,revision
def prepare_ready():
    f,r=verified_revision();need(not torch.cuda.is_initialized() and not ROOT.exists(),"CPU only; no run started")
    if (READY/"ready.json").exists():
        ready=load(READY/"ready.json");need(ready["freeze"]==ref(FREEZE) and all(ref(READY/("private-"+s+".npz"))==v for s,v in ready["private_cohort_refs"].items()),"stale readiness proof")
        print("CPU_READY existing",r,flush=True);return
    READY.mkdir(parents=True,exist_ok=True)
    refs=cache_eval(READY,f)
    write(READY/"ready.json",dict(revision=r,freeze=ref(FREEZE),private_cohort_refs=refs,prepared=timestamp(),started_training=False))
    print("CPU_READY",r,"no training or CUDA worker",flush=True)
def gpu_pids():
    cmd=["/usr/lib/wsl/lib/nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"]
    s=subprocess.check_output(cmd,text=True,timeout=8);return {int(p.strip()) for p in s.splitlines() if p.strip()}
def remaining(ledger,ds,arm):
    total=sum(x["charged_seconds"] for x in ledger)
    if ds in ("SHA","SHB"):
        local=sum(x["charged_seconds"] for x in ledger if x["dataset"] in ("SHA","SHB"));loc=BOUNDS["shanghai"]-local
    else:
        local=sum(x["charged_seconds"] for x in ledger if x["dataset"]==ds and x["arm"]==arm);loc=BOUNDS["NWPU_each"]-local
    return min(CAP-total,loc)
def category(error):
    e=error.lower()
    if "out of memory" in e or "cublas_status_alloc_failed" in e:return "OOM"
    if "nonfinite" in e or "non-finite" in e:return "NONFINITE"
    if "gpu deadline" in e or "timeout" in e:return "TIMEOUT"
    if "occupied" in e or "headroom" in e or "compute pids" in e or "cuda admission" in e:return "DEVICE_CONFLICT"
    return "SHARED_ERROR"
def child(ds,arm,phase,deadline):
    verify_clock();need((ds,arm) in ORDER and phase in ("train","eval"),"invalid child")
    path=ROOT/(ds+"_"+arm)
    request=load(path/(phase+"-request.json"))
    need(request["parent_pid"]==os.getppid() and request["phase"]==phase and request["deadline"]==deadline and request["key"]==ds+"/"+arm,"not a supervisor child")
    need((path/(phase+"-exit.json")).exists() is False,"sealed disposition")
    if phase=="train":
        need(not (ROOT/"all_training_sealed.json").exists() and (ds!="SHA" or not (ROOT/"sha_training_sealed.json").exists()),"training barrier closed")
        f=training_cell(ds,arm);_,run=bindings(f["plans"][arm]["config"])
        run(path,f,request["revision"],derived=manifest(ds),arms=(arm,),train_images=N[ds],dataset=DOM[ds],
            min_gib=12,freeze_path=FREEZE,budget_seconds=deadline-time.monotonic(),shared_deadline=deadline)
    else:evaluate(ds,arm,deadline)
def kill_own(p):
    if p.poll() is None:
        try:os.killpg(p.pid,signal.SIGTERM)
        except ProcessLookupError:pass
        try:p.wait(timeout=4)
        except subprocess.TimeoutExpired:
            try:os.killpg(p.pid,signal.SIGKILL)
            except ProcessLookupError:pass
            p.wait()
def stage(ds,arm,phase,r,ledger):
    key=ds+"/"+arm;path=ROOT/(ds+"_"+arm);path.mkdir(exist_ok=True)
    cap=remaining(ledger,ds,arm)
    if phase=="train":
        # Reserve evaluation time before charging the training call: 180s per outstanding
        # Shanghai arm; 900s per independent NWPU arm, following LC-055A telemetry.
        if ds=="NWPU":cap-=900
        else:cap-=180*(8-sum(r["dataset"] in ("SHA","SHB") and r["phase"]=="eval" for r in ledger))
    need(CAP-sum(x["charged_seconds"] for x in ledger)>5,"aggregate GPU budget exhausted")
    if cap<=5:
        # Only this pre-registered budget pool is unavailable. The independent NWPU
        # pools are not removed when the combined Shanghai budget has run out.
        reason="no remaining time in this domain/arm allocation; no worker created";log=path/(phase+".log")
        log.write_text(reason+"\n",encoding="utf8")
        fact=dict(dataset=ds,arm=arm,phase=phase,status="NO_DOMAIN_BUDGET",charged_seconds=0.,exit=None,ended=timestamp(),error=reason,log=ref(log))
        receipt(path/(phase+"-exit.json"),fact);ledger.append(fact);receipt(ROOT/"resources.json",ledger);return fact
    snap=idle();begin=time.monotonic();# reserve four seconds to terminate child/release its context
    limit=begin+cap-4
    receipt(path/(phase+"-request.json"),dict(parent_pid=os.getpid(),key=key,phase=phase,deadline=limit,revision=r,admitted=timestamp(),device=snap))
    print("START",phase,key,timestamp(),"remaining_s",round(cap,1),flush=True)
    cmd=[sys.executable,"-u","-m","scripts.run_lc056a","--child",ds,arm,phase,str(limit)]
    status="SHARED_ERROR";msg="";p=None;rc=None;sensor=None
    with (path/(phase+".log")).open("x",encoding="utf8") as log:
        try:
            sensor=Sampler(path/(phase+"-telemetry.csv"))
            p=subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
            receipt(path/(phase+"-active.json"),dict(pid=p.pid,parent=os.getpid(),started=timestamp()))
            check=0.
            while p.poll() is None:
                t=time.monotonic()
                if t>=limit:status="TIMEOUT";msg="GPU deadline";break
                if t>=check and limit-t>15:
                    others=gpu_pids()-{p.pid}
                    if others:status="DEVICE_CONFLICT";msg="other compute process observed";break
                    sensor.sample()
                    check=t+15
                time.sleep(min(1.,max(.01,limit-t)))
            if p.poll() is not None:
                rc=p.returncode
                status="COMPLETED" if rc==0 else "SHARED_ERROR"
                if rc:
                    with (path/(phase+".log")).open("rb") as err:
                        err.seek(max(0,err.seek(0,2)-4096));tail=err.read().decode("utf8","replace").strip().splitlines()
                    msg=tail[-1] if tail else "child exited without diagnostic";status=category(msg)
        except Exception as e:
            msg=type(e).__name__+": "+str(e);status=category(msg)
        finally:
            if p is not None:kill_own(p);rc=p.returncode
            if sensor is not None:
                if time.monotonic()<limit-8:sensor.sample()
                sensor.close()
    fact=dict(dataset=ds,arm=arm,phase=phase,status=status,charged_seconds=time.monotonic()-begin,exit=rc,ended=timestamp(),error=msg,log=ref(path/(phase+".log")))
    receipt(path/(phase+"-exit.json"),fact);ledger.append(fact);receipt(ROOT/"resources.json",ledger)
    print("END",phase,key,status,round(fact["charged_seconds"],1),flush=True)
    return fact
def settlement(ds_list,revision,ledger,receipts,seals,evals):
    for d,a in ORDER:
        if d not in ds_list:continue
        key=d+"/"+a
        if key in receipts:raise ValueError("one-shot training receipt already exists")
        rec=stage(d,a,"train",revision,ledger)
        receipts[key]=rec["status"];receipt(ROOT/"training-status.json",receipts)
        if rec["status"] not in ("COMPLETED","NONFINITE","OOM","TIMEOUT","NO_DOMAIN_BUDGET"):raise RuntimeError(rec["error"])
        if rec["status"]!="COMPLETED":idle()
    for d,a in ORDER:
        key=d+"/"+a
        if d in ds_list and receipts[key]=="COMPLETED":
            mm,fact=deployed(d,a);seals[key]=fact;del mm
    is_sha=ds_list==("SHA",)
    seal_name="sha_training_sealed.json" if is_sha else "all_training_sealed.json"
    need(not (ROOT/seal_name).exists(),"do not overwrite a training barrier")
    write(ROOT/seal_name,dict(complete_training_dispositions=len(receipts),training=dict(receipts),successful_seals=dict(seals),sealed_at=timestamp()))
    for d,a in ORDER:
        key=d+"/"+a
        if d not in ds_list or key not in seals:continue
        need(key not in evals and not (ROOT/(d+"_"+a)/"eval-exit.json").exists(),"already evaluated")
        rec=stage(d,a,"eval",revision,ledger);evals[key]=rec["status"]
        receipt(ROOT/"eval-status.json",evals)
        if rec["status"] not in ("COMPLETED","NONFINITE","OOM","TIMEOUT","NO_DOMAIN_BUDGET"):raise RuntimeError(rec["error"])
        if rec["status"]!="COMPLETED":idle()
def sha_checkpoint(evals):
    import numpy as np
    from scripts.prepare_lc054a import csvrows
    hist=csvrows(Path("reports/LC-055A/per_image.csv"))
    ref_rows=[r for r in hist if (r["dataset"],r["arm"],r["protocol"])==("SHA","BJ-PLG","native512")]
    err=lambda r: abs(float(r["predicted"])-float(r["original_gt"]))
    ids=sorted(r["id"] for r in ref_rows);base={r["id"]:err(r) for r in ref_rows}
    need(len(ids)==len(base)==182,"historic best coverage")
    draws=np.random.default_rng(2000).choice(np.arange(182),(2000,182),replace=True)
    result={};aggregate=None
    for a in ARMS:
        if evals.get("SHA/"+a)!="COMPLETED":continue
        local=ROOT/("SHA_"+a);p=local/"per_image.csv";proof=loadnow(local/"eval-complete.json")
        need(ref(p)==proof["per_image"],"changed SHA scores")
        rr={r["id"]:r for r in csvrows(p) if r["protocol"]=="native512"};need(set(rr)==set(ids),"unpaired SHA rows")
        vals=np.array([err(rr[i]) for i in ids]);dt=vals-np.array([base[i] for i in ids])
        result[a]=dict(native512_mae=float(vals.mean()),delta_from_historical_best=float(dt.mean()),
            paired95=[float(v) for v in np.quantile(dt[draws].mean(1),[.025,.975])],per_image=ref(p))
    best=min((v["native512_mae"] for v in result.values()),default=None)
    return dict(version="R2-owner-stage",historic_best="BJ-PLG",historical_mae=float(np.mean([base[i] for i in ids])),
        requirement="all four SHA E80 endpoints scored; any complete native512 MAE < 70",results=result,best=best,
        proceed_automatically=bool(len(result)==4 and best is not None and best<70.),ended=timestamp())
def safe_run(continue_held=False):
    f,revision=verified_revision()
    ready=load(READY/"ready.json");need(ready["revision"]==revision and ready["freeze"]==ref(FREEZE),"ready binding")
    for d in DS:need(ref(READY/("private-"+d+".npz"))==ready["private_cohort_refs"][d],"evaluation hash changed")
    need(disk_usage(ROOT.parent).free>3*2**30,"less than 3 GiB runtime headroom")
    if continue_held:
        need((ROOT/"awaiting-owner.json").is_file() and not (ROOT/"terminal.json").exists(),"not held")
        need(not (ROOT/"continuation-claimed.json").exists(),"continuation already claimed")
        decision=loadnow(ROOT/"owner-continuation.json")
        need(decision.get("continue_frozen_remaining_eight") is True and bool(decision.get("owner_message_id")) and
             decision.get("freeze_commit")==revision and decision.get("checkpoint")==ref(ROOT/"sha-checkpoint.json"),"specific owner release missing")
        admission=loadnow(ROOT/"admission.json");need(admission["revision"]==revision,"freeze changed")
        for _ in range(3):idle();time.sleep(2)
        with (ROOT/"continuation-claimed.json").open("x") as fp:json.dump(dict(supervisor=os.getpid(),at=timestamp(),owner=decision),fp)
        s=loadnow(ROOT/"sha_training_sealed.json");receipts=s["training"];seals=s["successful_seals"];evals=loadnow(ROOT/"eval-status.json");ledger=loadnow(ROOT/"resources.json")
        need(len(receipts)==4 and all(k.startswith("SHA/") for k in receipts),"unexpected training after SHA")
        audit=sha_checkpoint(evals);saved=loadnow(ROOT/"sha-checkpoint.json")
        need(audit["results"]==saved["results"] and not saved["proceed_automatically"],"SHA evidence changed")
    else:
        need(not ROOT.exists(),"one-shot run already claimed")
        samples=[]
        for i in range(3):
            samples.append(idle())
            if i<2:time.sleep(3)
        ROOT.mkdir(exist_ok=False);receipts={};ledger=[];seals={};evals={}
        for d in DS:copyfile(READY/("private-"+d+".npz"),ROOT/("private-"+d+".npz"))
        write(ROOT/"admission.json",ready|dict(supervisor=os.getpid(),admitted=timestamp(),idle=samples,cap=BOUNDS,hosted_ci=False,hidden_test=False))
    try:
        if not continue_held:
            settlement(("SHA",),revision,ledger,receipts,seals,evals);check=sha_checkpoint(evals)
            write(ROOT/"sha-checkpoint.json",check)
            print("SHA_CHECKPOINT",json.dumps(check),flush=True)
            if not check["proceed_automatically"]:
                write(ROOT/"awaiting-owner.json",dict(status="HELD_AFTER_SHA",remaining_domains=["SHB","NWPU"],
                    unstarted=8,no_retuning_or_rerun=True,checkpoint=ref(ROOT/"sha-checkpoint.json"),held=timestamp()))
                print("HELD_AFTER_SHA; supervisor exiting, remaining work not launched",flush=True);return
        settlement(("SHB","NWPU"),revision,ledger,receipts,seals,evals)
        status="READY_FOR_REVIEW" if len(evals)==12 and all(v=="COMPLETED" for v in evals.values()) else "PARTIAL"
        write(ROOT/"terminal.json",dict(status=status,training=receipts,evaluation=evals,charged_seconds=sum(x["charged_seconds"] for x in ledger),ended=timestamp()))
    except BaseException as e:
        disposition={d+"/"+a:receipts.get(d+"/"+a,"NOT_RUN_SHARED_STOP") for d,a in ORDER};missing=[]
        for d,a in ORDER:
            key=d+"/"+a
            if disposition[key]=="COMPLETED" and key not in seals:
                try:m,fact=deployed(d,a);seals[key]=fact;del m
                except Exception:missing.append(key)
        receipt(ROOT/"stopped_dispositions.json",dict(training=disposition,successful_seals=seals,failed_cpu_restore=missing,further_scoring_permitted=False,ended=timestamp()))
        receipt(ROOT/"terminal.json",dict(status="BLOCKED",reason=type(e).__name__+": "+str(e),training=disposition,charged_seconds=sum(x["charged_seconds"] for x in ledger),ended=timestamp()));raise
def main():
    ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True)
    for opt in ("ready","run","continue-after-sha","archive"):mode.add_argument("--"+opt,action="store_true")
    mode.add_argument("--child",nargs=4);a=ap.parse_args();torch.set_num_threads(2)
    if a.ready:prepare_ready()
    elif a.run or a.continue_after_sha:safe_run(a.continue_after_sha)
    elif a.archive:
        from scripts.archive_lc056a import archive
        archive()
    else:child(*a.child[:3],float(a.child[3]))
if __name__=="__main__":main()
