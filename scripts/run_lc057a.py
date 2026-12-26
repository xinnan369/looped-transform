"""One-shot local scheduler, deny reruns, no outcome gate. Train all 15 before public eval."""
import argparse,datetime as dt,json,os,sys,subprocess,time
from pathlib import Path
from shutil import copyfile,disk_usage
import torch
from scripts.prepare_lc054a import git,ref,load,write,need
from scripts.run_lc054a import idle
from scripts.prepare_lc057a import *
from loopcrowd.lc057a import bindings
from scripts.lc055a_telemetry import Sampler
from scripts.run_lc056a import receipt,timestamp,category,gpu_pids,kill_own
from scripts.eval_lc057a import deployed,evaluate
def verified():
    f=load(FREEZE);r=git('rev-parse','HEAD')
    need(f['base']==BASE and f['recipe_commit']==FROZEN_D and f['budgets']==BOUNDS and f['status']=='PASS_CPU_FREEZE','bad freeze')
    need(git('branch','--show-current')==BRANCH and git('rev-parse','HEAD^')==f['implementation'] and not git('status','--porcelain','--untracked-files=no'),'branch/commits/worktree')
    need(git('diff','--name-only',f['implementation'],'HEAD')==str(FREEZE) and git('show','HEAD:'+str(FREEZE))==FREEZE.read_text().strip(),'receipt not tracked')
    for p,v in f['source_hashes'].items():need(ref(p)==v,'frozen source changed '+p)
    need(weight_binding()==f['weights'] and torch.__version__==f['torch'] and torch.version.cuda==f['cuda_build'],'runtime')
    for d in DS:
        need(ref(READY/('private-'+d+'.npz'))==f['private_cohort_refs'][d] and ref(manifest(d))==f['training'][d]['manifest'],'data binding')
        need(verify_old(d,load(OLD_FREEZE))==f['history'][d],'historical seal changed')
    for d,a,s in ORDER:need(get_cell(d,a,s)['plans'][a]['config_sha256']==f['initializations'][key(d,a,s)]['config_sha256'],'protocol changed')
    return f,r
def remaining(ledger,ds,arm,seed,phase):
    total=sum(i['charged_seconds'] for i in ledger)
    if phase=='efficiency':
        loc=BOUNDS['efficiency']-sum(i['charged_seconds'] for i in ledger if i['phase']=='efficiency')
    elif ds in ('SHA','SHB'):
        loc=BOUNDS['shanghai']-sum(i['charged_seconds'] for i in ledger if i['dataset'] in ('SHA','SHB') and i['phase']!='efficiency')
    else:loc=BOUNDS['NWPU_each']-sum(i['charged_seconds'] for i in ledger if (i['dataset'],i['arm'],i['seed'])==(ds,arm,seed))
    return min(CAP-total,loc)
def child(ds,arm,seed,phase,deadline):
    need(((ds,arm,seed) in ORDER and phase in ('train','eval')) or ((ds,arm,seed,phase)==('SHA','PROFILE',43,'efficiency')),'unregistered worker')
    p=case(ds,arm,seed);req=load(p/(phase+'-request.json'));k=key(ds,arm,seed)
    need(req['parent_pid']==os.getppid() and req['phase']==phase and req['key']==k and req['deadline']==deadline and not (p/(phase+'-exit.json')).exists(),'supervisor binding')
    if phase=='train':
        need(not (ROOT/'all_training_sealed.json').exists(),'training barrier closed')
        cell=get_cell(ds,arm,seed);f=load(FREEZE)
        _,run=bindings(cell['plans'][arm]['config'],f['exposure'][ds][str(seed)]['interventions'])
        run(p,cell,req['revision'],derived=manifest(ds),arms=(arm,),train_images=N[ds],dataset=DOM[ds],min_gib=12,freeze_path=FREEZE,budget_seconds=deadline-time.monotonic(),shared_deadline=deadline)
    elif phase=='eval':evaluate(ds,arm,seed,deadline)
    else:
        from scripts.efficiency_lc057a import profile
        profile(p,deadline)
def stage(ds,arm,seed,phase,r,ledger):
    k=key(ds,arm,seed);path=case(ds,arm,seed);path.mkdir(exist_ok=True)
    cap=remaining(ledger,ds,arm,seed,phase)
    if phase=="train":
        # Reserve evaluation time before charging the training call: 200s per outstanding
        # Shanghai arm; 1800s per independent NWPU arm, following LC-055A telemetry.
        if ds=="NWPU":cap-=1800
        else:cap-=200*(10-sum(r["dataset"] in ("SHA","SHB") and r["phase"]=="eval" for r in ledger))
    need(CAP-sum(x["charged_seconds"] for x in ledger)>5,"aggregate GPU budget exhausted")
    if cap<=5:
        # Only this pre-registered budget pool is unavailable. The independent NWPU
        # pools are not removed when the combined Shanghai budget has run out.
        reason="no remaining time in this domain/arm allocation; no worker created";log=path/(phase+".log")
        log.write_text(reason+"\n",encoding="utf8")
        fact=dict(dataset=ds,arm=arm,seed=seed,phase=phase,status="NO_DOMAIN_BUDGET",charged_seconds=0.,exit=None,ended=timestamp(),error=reason,log=ref(log))
        receipt(path/(phase+"-exit.json"),fact);ledger.append(fact);receipt(ROOT/"resources.json",ledger);return fact
    snap=idle();begin=time.monotonic();# reserve four seconds to terminate child/release its context
    limit=begin+cap-4
    receipt(path/(phase+"-request.json"),dict(parent_pid=os.getpid(),key=k,phase=phase,deadline=limit,revision=r,admitted=timestamp(),device=snap))
    print("START",phase,k,timestamp(),"remaining_s",round(cap,1),flush=True)
    cmd=[sys.executable,"-u","-m","scripts.run_lc057a","--child",ds,arm,str(seed),phase,str(limit)]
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
    fact=dict(dataset=ds,arm=arm,seed=seed,phase=phase,status=status,charged_seconds=time.monotonic()-begin,exit=rc,ended=timestamp(),error=msg,log=ref(path/(phase+".log")))
    receipt(path/(phase+"-exit.json"),fact);ledger.append(fact);receipt(ROOT/"resources.json",ledger)
    print("END",phase,k,status,round(fact["charged_seconds"],1),flush=True)
    return fact

def execute():
    f,r=verified()
    need(not ROOT.exists() and disk_usage(ROOT.parent).free>5*2**30,'duplicate supervisor or <5 GiB free')
    samples=[]
    for i in range(3):
        samples.append(idle())
        if i<2:time.sleep(3)
    ROOT.mkdir(exist_ok=False);ledger=[];tr={};seals={};ev={};eff='NOT_RUN'
    for d in DS:copyfile(READY/('private-'+d+'.npz'),ROOT/('private-'+d+'.npz'))
    write(ROOT/'admission.json',dict(revision=r,supervisor=os.getpid(),admitted=timestamp(),freeze=ref(FREEZE),idle=samples,private_cohort_refs=f['private_cohort_refs'],caps=BOUNDS,hidden_test=False,new_downloads=0))
    independent=('COMPLETED','NONFINITE','OOM','TIMEOUT','NO_DOMAIN_BUDGET')
    try:
        for d,a,s in ORDER:
            k=key(d,a,s);v=stage(d,a,s,'train',r,ledger);tr[k]=v['status'];receipt(ROOT/'training-status.json',tr)
            if v['status'] not in independent:raise RuntimeError(v['error'])
            if v['status']=='COMPLETED':
                model,seal=deployed(d,a,s);seals[k]=seal;del model
                receipt(case(d,a,s)/'deployment_seal.json',seal)
            else:idle()
        write(ROOT/'all_training_sealed.json',dict(complete_training_dispositions=15,training=tr,successful_seals=seals,sealed_at=timestamp()))
        for d,a,s in ORDER:
            k=key(d,a,s)
            if k not in seals:ev[k]='MISSING_TRAIN';continue
            v=stage(d,a,s,'eval',r,ledger);ev[k]=v['status'];receipt(ROOT/'eval-status.json',ev)
            if v['status'] not in independent:raise RuntimeError(v['error'])
            if v['status']!='COMPLETED':idle()
        if all(key('SHA',a,43) in seals for a in (D,U)):
            v=stage('SHA','PROFILE',43,'efficiency',r,ledger);eff=v['status']
            if eff not in independent:raise RuntimeError(v['error'])
        status='READY_FOR_REVIEW' if len(ev)==15 and all(v=='COMPLETED' for v in ev.values()) and eff=='COMPLETED' else 'PARTIAL'
        receipt(ROOT/'terminal.json',dict(status=status,training=tr,evaluation=ev,efficiency=eff,charged_seconds=sum(v['charged_seconds'] for v in ledger),ended=timestamp()))
    except BaseException as e:
        receipt(ROOT/'terminal.json',dict(status='BLOCKED',reason=type(e).__name__+': '+str(e),training={key(*cell):tr.get(key(*cell),'NOT_RUN_SHARED_STOP') for cell in ORDER},successful_seals=seals,evaluation=ev,efficiency=eff,charged_seconds=sum(v['charged_seconds'] for v in ledger),ended=timestamp()));raise
def main():
    ap=argparse.ArgumentParser();group=ap.add_mutually_exclusive_group(required=True);group.add_argument('--run',action='store_true');group.add_argument('--child',nargs=5)
    a=ap.parse_args();torch.set_num_threads(2)
    if a.run:execute()
    else:child(a.child[0],a.child[1],int(a.child[2]),a.child[3],float(a.child[4]))
if __name__=='__main__':main()
