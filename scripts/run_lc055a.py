"""One-shot CPU preparation, scheduler, child-stage entry and bounded exit accounting.
Run --ready with CUDA_VISIBLE_DEVICES=-1. At/after the owner's 22:00 release, use --run.
No hidden data, resume, replacement cells, or evaluation before the entire training barrier.
"""
import argparse,contextlib,datetime as dt,json,os,signal,subprocess,sys,time,traceback
from pathlib import Path
from shutil import copyfile,disk_usage
import torch
from scripts.prepare_lc054a import git,ref,load,write,need
from scripts.run_lc054a import idle
from scripts.prepare_lc055a import FREEZE,DEST,BASE,BRANCH,ROOT,BOUNDS,CAP,DUE,ORDER,DS,DOM,N,STEPS,ARMS,manifest,newplan,training_cell,weight_binding
from scripts.lc055a_train import bindings
from scripts.lc055a_telemetry import Sampler
from scripts.eval_lc055a import cache_eval,deployed,evaluate
READY=Path.home()/"loopcrowd-lc055a-ready-01"
def now():return dt.datetime.now(dt.timezone.utc)
def timestamp():return now().isoformat()
def verify_clock(when=None):
    if (when or now())<dt.datetime.fromisoformat(DUE):raise ValueError("owner not-before is 2026-12-25 22:00 Beijing (CPU preparation only)")
def receipt(path,content):
    tmp=path.with_name(path.name+".tmp");write(tmp,content);os.replace(tmp,path)
def loadnow(p):return json.loads(p.read_text(encoding="utf8"))
def verified_revision():
    f=load(FREEZE);revision=git("rev-parse","HEAD")
    need(f["status"]=="PASS_CPU_FREEZE" and f["base"]==BASE and f["budgets_seconds"]==BOUNDS and f["not_before"]==DUE,"invalid freeze")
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
        need(not (ROOT/"all_training_sealed.json").exists(),"training barrier closed")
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
    cap=remaining(ledger,ds,arm);need(CAP-sum(x["charged_seconds"] for x in ledger)>5,"aggregate GPU budget exhausted")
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
    cmd=[sys.executable,"-u","-m","scripts.run_lc055a","--child",ds,arm,phase,str(limit)]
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
def safe_run():
    verify_clock();f,revision=verified_revision()
    need(not ROOT.exists() and (READY/"ready.json").is_file(),"already claimed or CPU-bound inputs missing")
    ready=load(READY/"ready.json");need(ready["revision"]==revision and ready["freeze"]==ref(FREEZE),"ready receipt differs")
    for ds in DS:need(ref(READY/("private-"+ds+".npz"))==ready["private_cohort_refs"][ds],"private eval binding differs")
    need(disk_usage(ROOT.parent).free>3*2**30,"insufficient local scratch, minimum 3 GiB")
    samples=[]
    for i in range(3):
        samples.append(idle())
        if i<2:time.sleep(3)
    ROOT.mkdir(exist_ok=False);receipts={};ledger=[];seals={}
    try:
        for ds in DS:copyfile(READY/("private-"+ds+".npz"),ROOT/("private-"+ds+".npz"))
        write(ROOT/"admission.json",ready|dict(supervisor=os.getpid(),admitted=timestamp(),idle=samples,cap=BOUNDS,hosted_ci=False,hidden_test=False))
        for ds,arm in ORDER:
            rec=stage(ds,arm,"train",revision,ledger);receipts[ds+"/"+arm]=rec["status"]
            receipt(ROOT/"training-status.json",receipts)
            if rec["status"] not in ("COMPLETED","NONFINITE","OOM","TIMEOUT","NO_DOMAIN_BUDGET"):raise RuntimeError(rec["error"])
            if rec["status"]!="COMPLETED":idle() # independent cells only if safely released
        for ds,arm in ORDER:
            key=ds+"/"+arm
            if receipts[key]=="COMPLETED":
                model,facts=deployed(ds,arm);seals[key]=facts;del model
        write(ROOT/"all_training_sealed.json",dict(complete_training_dispositions=9,training=receipts,successful_seals=seals,sealed_at=timestamp()))
        evaluated={}
        for ds,arm in ORDER:
            key=ds+"/"+arm
            if key not in seals:continue
            rec=stage(ds,arm,"eval",revision,ledger);evaluated[key]=rec["status"]
            if rec["status"] not in ("COMPLETED","NONFINITE","OOM","TIMEOUT","NO_DOMAIN_BUDGET"):raise RuntimeError(rec["error"])
            if rec["status"]!="COMPLETED":idle()
        status="READY_FOR_REVIEW" if len(evaluated)==9 and all(v=="COMPLETED" for v in evaluated.values()) else "PARTIAL"
        write(ROOT/"terminal.json",dict(status=status,training=receipts,evaluation=evaluated,charged_seconds=sum(x["charged_seconds"] for x in ledger),ended=timestamp()))
    except BaseException as e:
        # A shared stop never unlocks scoring, but all completed independent checkpoints and
        # their CPU-restorable deployment hashes still get a local, immutable disposition.
        disposition={ds+"/"+arm:receipts.get(ds+"/"+arm,"NOT_RUN_SHARED_STOP") for ds,arm in ORDER}
        missing=[]
        for ds,arm in ORDER:
            key=ds+"/"+arm
            if disposition[key]=="COMPLETED" and key not in seals:
                try:
                    m,fact=deployed(ds,arm);seals[key]=fact;del m
                except Exception:missing.append(key)
        receipt(ROOT/"stopped_dispositions.json",dict(training=disposition,successful_seals=seals,
            failed_cpu_restore=missing,scoring_permitted=False,ended=timestamp()))
        receipt(ROOT/"terminal.json",dict(status="BLOCKED",reason=type(e).__name__+": "+str(e),training=disposition,
             charged_seconds=sum(x["charged_seconds"] for x in ledger),ended=timestamp()));raise
def main():
    ap=argparse.ArgumentParser();mode=ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--ready",action="store_true");mode.add_argument("--run",action="store_true")
    mode.add_argument("--archive",action="store_true");mode.add_argument("--child",nargs=4);a=ap.parse_args()
    torch.set_num_threads(2)
    if a.ready:prepare_ready()
    elif a.run:safe_run()
    elif a.archive:
        from scripts.archive_lc055a import archive
        archive()
    else:child(*a.child[:3],float(a.child[3]))
if __name__=="__main__":main()
