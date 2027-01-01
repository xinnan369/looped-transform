"""Restart-aware, single-card supervisor: fail closed; never score while training is open."""
import contextlib, csv, datetime, fcntl, json, os, signal, shutil, subprocess, sys, time
from pathlib import Path
from scripts.prepare_lc060a import BASE, BRANCH, OLD, OLD_ROOT, ORDER, ROOT, DEST, FREEZE, now, key,ref,put,load,git,need
from scripts.lc060a_training import train,restore,bench_smoke
SMI='/usr/lib/wsl/lib/nvidia-smi'
def load_deployment(arm,seed,root):
    root=Path(root)
    bundle=load(root/'all_training_sealed.json')
    from scripts.eval_lc060a import check_bundle
    groups=check_bundle(bundle,ref(FREEZE)['sha256'])
    model,seal=restore(arm,seed,root)
    need(seal==groups[key(arm,seed)]==load(root/key(arm,seed)/'seal.json'),'restored seal differs')
    return model,seal

def sub_out(cmd):return subprocess.check_output(cmd,text=True,timeout=14).strip()
def telemetry():
    row=next(csv.reader([sub_out([SMI,'--query-gpu=name,driver_version,temperature.gpu,utilization.gpu,memory.used,memory.free,power.draw,pcie.link.gen.current,pcie.link.width.current','--format=csv,noheader,nounits'])],skipinitialspace=True))
    pids={int(v.strip()) for v in sub_out([SMI,'--query-compute-apps=pid','--format=csv,noheader,nounits']).splitlines() if v.strip()}
    need(len(row)==9 and '5070 Ti' in row[0] and row[1]=='621.47','wrong device or driver')
    return dict(gpu=row[0],driver=row[1],temp_C=float(row[2]),util_percent=int(row[3]),memory_used_mib=int(row[4]),memory_free_mib=int(row[5]),power_w=float(row[6]),pcie_gen=int(row[7]),pcie_width=int(row[8]),pids=sorted(pids))
def host(since):
    ps=sub_out(['wslpath','-w',str(Path('scripts/lc060a_health.ps1').resolve())])
    return json.loads(sub_out(['powershell.exe','-NoLogo','-NoProfile','-NonInteractive','-File',ps,'-Since',since]))
def judge(v,h,*,worker=None,idle=False):
    own=set() if worker is None else {worker}
    need(set(v['pids'])<=own,'device conflict: other WSL compute process')
    need(h['serious']==h['display_reset']==h['gpu_driver']==0,'shared hardware or driver reset')
    need(h['port17_in_60s']<3 and h['port17']<10,'recurring PEG10 WHEA17')
    need(v['temp_C']<85,'GPU temperature stop')
    if idle:need(v['memory_free_mib']>=12288 and v['util_percent']<35,'GPU lacks idle headroom')
def check_freeze():
    f=load(FREEZE);rev=git('rev-parse','HEAD')
    need(f['base']==BASE and git('branch','--show-current')==BRANCH and git('rev-parse','HEAD^')==f['implementation'] and git('rev-parse','HEAD^^')==BASE,'branch/freeze ancestry')
    need(git('diff','--name-only',f['implementation'],rev)==FREEZE.as_posix() and not git('status','--porcelain','--untracked-files=no'),'dirty code or not frozen')
    for p,v in f['source_hashes'].items():need(ref(p)==v,'frozen file changed: '+p)
    need(ref(OLD)==f['dataset']['parent_freeze'],'historical protocol changed')
    import torch
    need(str(torch.__version__)==f['torch']=='2.8.0+cu128' and torch.version.cuda==f['cuda_build']=='12.8','wrong PyTorch')
    return rev
def stage(root,cmd,name,since,attempt,group=None):
    """Subprocess owns the GPU; the outer CPU process watches Windows events even on a stalled kernel."""
    d=root/'supervision';d.mkdir(exist_ok=True)
    stem=d/(f'{attempt:02d}-{name}');begin=time.monotonic()
    judge(telemetry(),host(since),idle=True)
    with stem.with_suffix('.log').open('x') as log,stem.with_suffix('.jsonl').open('x',buffering=1) as metrics:
        worker=subprocess.Popen([sys.executable,'-u','-m','scripts.lc060a_entry',*cmd],stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
        started=now(); pid=worker.pid;put(root/'active.json',dict(status='RUNNING',stage=name,since=started,supervisor=os.getpid(),worker=pid))
        reason=None
        try:
            while worker.poll() is None:
                v=telemetry();h=host(since)
                metrics.write(json.dumps(dict(utc=now(),**v,host=h))+'\n')
                judge(v,h,worker=pid)
                snap=dict(status='RUNNING',stage=name,since=started,supervisor=os.getpid(),worker=pid,last_utc=now(),temp_C=v['temp_C'],WHEA17=h['port17'])
                if group and (root/group/'train/history.json').is_file():
                    try:
                        hist=load(root/group/'train/history.json')
                        if hist:snap|=dict(epochs=len(hist),steps=hist[-1]['global_step'],wall_epoch_seconds=hist[-1]['train_seconds'],loss=hist[-1]['loss'])
                    except (OSError,ValueError,IndexError):pass
                put(root/'active.json',snap)
                for _ in range(12):
                    if worker.poll() is not None:break
                    if (root/'STOP_SAFE').exists():raise RuntimeError('explicit safety stop requested')
                    time.sleep(1.)
        except BaseException as e:
            reason=type(e).__name__+': '+str(e);put(root/'STOP_SAFE',dict(reason=reason,utc=now()))
            with contextlib.suppress(subprocess.TimeoutExpired):worker.wait(18)
            if worker.poll() is None:
                with contextlib.suppress(ProcessLookupError):os.killpg(pid,signal.SIGTERM)
                with contextlib.suppress(subprocess.TimeoutExpired):worker.wait(10)
            if worker.poll() is None:
                with contextlib.suppress(ProcessLookupError):os.killpg(pid,signal.SIGKILL)
            worker.wait();raise
        finally:
            put(stem.with_suffix('.exit.json'),dict(stage=name,pid=pid,started=started,ended=now(),elapsed_s=time.monotonic()-begin,exit=worker.poll(),supervisor_error=reason))
    return worker.returncode,stem.with_suffix('.log')

def disposition(root,ledger):
    put(root/'ledger.json',{'parent':BASE,'freeze_sha256':ref(FREEZE)['sha256'],'order':[key(a,s) for s,a in ORDER],'groups':ledger,'at':now()})
def run():
    rev=check_freeze();ROOT.mkdir(parents=True,exist_ok=True)
    with (ROOT/'supervisor.lock').open('a+') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError as e:raise RuntimeError('duplicate active supervisor; no worker launched') from e
        need(not (ROOT/'STOP_SAFE').exists(),'retained safety stop; review before proceeding')
        admission=ROOT/'admission.json';bundle_file=ROOT/'all_training_sealed.json';ledger={}
        if (ROOT/'ledger.json').is_file():ledger=load(ROOT/'ledger.json')['groups']
        n=1;attempts=ROOT/'supervision'
        if attempts.is_dir():n=max([int(x.name.split('-')[0]) for x in attempts.glob('*-*.log')]+[0])+1
        if admission.exists():
            adm=load(admission);need(adm['training_commit']==rev and adm['freeze_sha256']==ref(FREEZE)['sha256'],'resume provenance mismatch')
            since=adm['since']
        else:
            # Capture this same boot's preflight WHEA (not errors belonging to older boots).
            boot=sub_out(['powershell.exe','-NoProfile','-NonInteractive','-Command','Get-Date -Date ((Get-CimInstance Win32_OperatingSystem).LastBootUpTime) -Format o'])
            hs=host(boot)
            judge(telemetry(),hs,idle=True);since=now()
            adm=dict(parent=BASE,training_commit=rev,freeze_sha256=ref(FREEZE)['sha256'],since=since,boot=boot,host_preflight=hs)
            need(shutil.disk_usage(ROOT).free>=6*2**30,'less than 6 GiB free for the local evidence')
            put(admission,adm)
        try:
            if not (ROOT/'smoke.json').exists():
                rc,_=stage(ROOT,['run_lc060a','smoke'],'bf16-smoke',since,n)
                need(rc==0 and load(ROOT/'smoke.json')['steps']==0,'narrow-card BF16 preflight failed')
            for s,a in ORDER:
                k=key(a,s);folder=ROOT/k
                if (folder/'seal.json').is_file():
                    model,seal=restore(a,s,ROOT);del model
                    need(seal==load(folder/'seal.json'),'prior E80 seal failed reread')
                    ledger[k]=dict(status='SEALED',**seal);disposition(ROOT,ledger);continue
                if ledger.get(k,{}).get('status') in ('INDEPENDENT_OOM','INDEPENDENT_NONFINITE'):continue
                if folder.exists():
                    # A completed last.pt may be intact after an interruption between E80 and seal.
                    if (folder/'train'/'run_manifest.json').is_file() and load(folder/'train'/'run_manifest.json').get('execution')=='completed':
                        m,seal=restore(a,s,ROOT);del m;put(folder/'seal.json',seal);ledger[k]=dict(status='SEALED',**seal);disposition(ROOT,ledger);continue
                    raise RuntimeError('preserved interrupted group '+k+'; no blind retraining')
                folder.mkdir();ledger[k]=dict(status='STARTING',started=now());disposition(ROOT,ledger)
                rc,log=stage(ROOT,['run_lc060a','child',a,str(s)],k,since,n,k)
                if rc==0 and (folder/'seal.json').is_file():
                    seal=load(folder/'seal.json');ledger[k]=dict(status='SEALED',**seal);disposition(ROOT,ledger)
                else:
                    with log.open('rb') as fp:
                        fp.seek(max(0,fp.seek(0,2)-6000));tail=fp.read().decode(errors='replace')
                    t=tail.lower()
                    if 'outofmemoryerror' in t or 'cuda out of memory' in t:status='INDEPENDENT_OOM'
                    elif 'nonfinite' in t or 'non-finite' in t:status='INDEPENDENT_NONFINITE'
                    else:status='COMMON_STOP'
                    ledger[k]=dict(status=status,exit=rc,ended=now());disposition(ROOT,ledger)
                    if status=='COMMON_STOP':raise RuntimeError(k+' shared failure; see private log')
                    judge(telemetry(),host(since),idle=True)
            if not all(ledger.get(key(a,s),{}).get('status')=='SEALED' for s,a in ORDER):
                put(ROOT/'terminal.json',dict(status='PARTIAL',complete=sum(x.get('status')=='SEALED' for x in ledger.values()),missing=[k for k,x in ledger.items() if x.get('status')!='SEALED'],ended=now()))
                return
            seals={key(a,s):load(ROOT/key(a,s)/'seal.json') for s,a in ORDER}
            bundle=dict(status='ALL_TRAINING_SEALED',parent=BASE,freeze_sha256=ref(FREEZE)['sha256'],groups=seals)
            if bundle_file.exists():need(load(bundle_file)==bundle,'barrier differs')
            else:put(bundle_file,bundle)
            if not (ROOT/'public-results'/'complete.json').is_file():
                rc,_=stage(ROOT,['eval_lc060a','evaluate','--root',str(ROOT),'--cache-root',str(OLD_ROOT),'--freeze',str(FREEZE)],'native512',since,n)
                need(rc==0,'post-barrier inference failed; retain partial records')
                from scripts.eval_lc060a import summarize
                summarize(ROOT,FREEZE,DEST/'model-preflight.json',ROOT/'public-results')
            put(ROOT/'terminal.json',dict(status='READY_FOR_REVIEW',sealed_groups=9,epochs=720,steps=36000,ended=now(),public_summary_sha256=ref(ROOT/'public-results/complete.json')['sha256']))
        except BaseException as e:
            put(ROOT/'terminal.json',dict(status='BLOCKED',reason=type(e).__name__+': '+str(e),sealed_groups=sum(x.get('status')=='SEALED' for x in ledger.values()),ended=now()))
            raise
        finally:put(ROOT/'active.json',dict(status=load(ROOT/'terminal.json')['status'] if (ROOT/'terminal.json').exists() else 'STOPPED',at=now()))
def main():
    import torch
    torch.set_num_threads(2)
    args=sys.argv[1:]
    if args==['diagnose']:
        h=host(now());v=telemetry();judge(v,h,idle=True);print(json.dumps(dict(gpu=v,host=h)))
    elif args==['run']:run()
    elif args==['smoke']:put(ROOT/'smoke.json',bench_smoke())
    elif len(args)==3 and args[0]=='child':
        a,s=args[1],int(args[2])
        need((ROOT/'admission.json').is_file() and load(ROOT/'active.json')['supervisor']==os.getppid() and load(ROOT/'active.json')['stage']==key(a,s),'orphan or unregistered worker')
        train(a,s)
    else:raise SystemExit('run | smoke | child E1/E2/E3 42/43/44')
if __name__=='__main__':main()
