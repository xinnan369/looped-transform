"""Frozen opt-in registration and CPU-only data/sampling replay. Never scores any new model."""
import argparse, datetime, hashlib, json, os, subprocess
from pathlib import Path
import numpy as np
import torch
from loopcrowd.calibration import json_digest
from loopcrowd.experiment import state_sha, seed_all
from loopcrowd.lc057a import D,U,geometry
from scripts.prepare_lc057a import FREEZE as OLD, READY as OLD_READY, ROOT as OLD_ROOT, plan, run_trace, get_cell
from scripts.prepare_lc055a import manifest, weight_binding
from scripts.prepare_lc054a import ref, need, git
from scripts.run_lc030a import dataset_assets, BY_TAG
from scripts.eval_lc056a import read_cache
from loopcrowd.manifest import read_manifest
BASE='5f905c31de1c0ec1647a2e1855b19a0ea6cd9e9a'
BRANCH='codex/lc060a-shb-budget-ablation'
ORDER=[(s,a) for s in (42,43,44) for a in ('E1','E2','E3')]
DEST=Path('reports/LC-060A')
FREEZE=DEST/'freeze.json'
ROOT=Path(os.getenv('LC060A_PRIVATE_ROOT',str(Path.home()/'.local/share/loopcrowd/lc060a-run01')))
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def load(p):return json.loads(Path(p).read_text())
def put(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.'+str(os.getpid())+'.tmp')
    tmp.write_text(json.dumps(x,sort_keys=True,indent=2,allow_nan=False)+'\n');os.replace(tmp,p)
def key(a,s):return f's{s}-{a}'
def cfg(a,s):
    need((s,a) in ORDER,'unregistered cell')
    return plan('SHB',U if a=='E1' else D,s)['config']|{'lc060a_arm':a}
def raw_config(c):return {k:v for k,v in c.items() if k!='lc060a_arm'}
def eq_obs(got,expected):
    need(got==expected,'sampler identities, windows, density trigger/replacement, heads, support or LR differ')
def data_audit():
    need(not torch.cuda.is_initialized() and git('branch','--show-current')==BRANCH and git('merge-base',BASE,'HEAD')==BASE,'CPU or base')
    f=load(OLD);m=manifest('SHB');data={}
    need(ref(m)==f['training']['SHB']['manifest'],'SHB train manifest hash')
    weights=weight_binding();need(weights==f['weights'],'R18 cached bytes do not match #172')
    rr=read_manifest(m,splits=('train',));verified=dataset_assets(BY_TAG['SHB'],load(BY_TAG['SHB'].prior/'freeze.json'))
    need(len(rr)==len(set(r.image_id for r in rr))==400 and [r.image_id for r in rr]==[r.image_id for r in verified],'SHB400 items')
    official=read_cache(OLD_ROOT,'SHB')
    need(len(official)==len({r[0] for r in official})==316 and all(Path(r[1]).is_file() for r in official),'SHB316 missing test input')
    cohort=ref(OLD_ROOT/'private-SHB.npz');need(cohort==f['private_cohort_refs']['SHB'],'test cohort')
    for s in (42,43,44):
        print('CPU actual #172 geometry replay seed',s,flush=True)
        t=run_trace(rr,raw_config(cfg('E2',s)));target=f['exposure']['SHB'][str(s)];eq_obs(t,target)
        totals={k:sum(v[k] for v in t['interventions']) for k in ('records','changed','triggered','selected_heads','valid_pixels')}
        need(totals['records']==32000 and totals['changed']>0,'missing D')
        # Negative controls: actual B recipe with intervention disabled and a constant seed.
        from loopcrowd import lc056a as old
        base=raw_config(cfg('E3',s)); epoch=1;d_hit=False
        for i,r in enumerate(rr):
            p=np.asarray(r.points,dtype=np.float64).reshape(-1,2)
            obs=geometry(i,r,p,epoch,base)[0]
            plain=old.window(r,p,epoch,'BJ-PLG-D',seed=s,force_trigger=False)
            if tuple(obs[3:5])!=tuple(plain[2:4]):d_hit=True;break
        need(d_hit,'missing D not detectable')
        if s!=42:
            try:eq_obs(f['exposure']['SHB']['42'],target)
            except ValueError:pass
            else:raise ValueError('constant-seed negative control did not reject')
        data[str(s)]=dict(trace_sha256=json_digest(t),**totals,checked_epochs=80,
            disabled_D_negative_control='DETECTED',constant42_negative_control='REFERENCE' if s==42 else 'DETECTED')
    need(data['42']['changed']==6175 and len({r['trace_sha256'] for r in data.values()})==3,'sampler identity')
    result=dict(parent=BASE,dataset='SHB',training=400,test=316,manifest=ref(m),test_cache=cohort,
        weights_sha256=weights.get('sha256') or json_digest(weights),parent_freeze=ref(OLD),seeds=data)
    put(DEST/'data-preflight.json',result);print('DATA_PASS',json.dumps(data),flush=True)
def inputs():
    paths=[p for top in ('scripts','tests','src/loopcrowd') for p in Path(top).glob('*lc060a*') if p.is_file()]
    return sorted(set(paths+[DEST/s for s in ('protocol.md','data-preflight.json','model-preflight.json','tests.txt')]))
def freeze():
    need(not torch.cuda.is_initialized() and not FREEZE.exists(),'must freeze exactly once with CPU')
    need(git('branch','--show-current')==BRANCH and git('rev-parse','HEAD^')==BASE and not git('status','--porcelain','--untracked-files=no'),'unexpected implementation ancestry or tracked edits')
    d=load(DEST/'data-preflight.json');need(d['seeds']['42']['changed']==6175,'CPU gate missing')
    from loopcrowd.lc060a_model import build
    ini={}
    for s,a in ORDER:
        c=cfg(a,s);seed_all(s);m=build(a,c,deployment=False,initialize=True);st=state_sha(m)
        ini[key(a,s)]=dict(arm=a,seed=s,config=c,config_sha256=json_digest(c),initial_sha256=st,training_parameters=sum(v.numel() for v in m.parameters()))
    paths=inputs();names={p.name for p in paths}
    need({'run_lc060a.py','eval_lc060a.py','test_eval_lc060a.py','lc060a_model.py','protocol.md','model-preflight.json','tests.txt'}<=names,'preflight or scoring not registered')
    for p in paths:need(git('ls-files','--error-unmatch','--',p.as_posix())==p.as_posix(),'untracked protocol source')
    value=dict(issue=176,base=BASE,implementation=git('rev-parse','HEAD'),device='NVIDIA GeForce RTX 5070 Ti',torch=str(torch.__version__),cuda_build=torch.version.cuda,
        old_device='NVIDIA GeForce RTX 3090',dataset=d,order=[key(a,s) for s,a in ORDER],groups=ini,branch=BRANCH,
        status='FROZEN_BEFORE_FORMAL_GPU',epochs=720,optimizer_updates=36000,evaluation='native512',bootstrap={'draws':2000,'generator':'PCG64','seed':2000},
        source_hashes={p.as_posix():ref(p) for p in paths})
    put(FREEZE,value);print('FREEZE_SHA256',ref(FREEZE)['sha256'])
def main():
    import sys
    torch.set_num_threads(2)
    if sys.argv[1:] == ['data']:data_audit()
    elif sys.argv[1:] == ['freeze']:freeze()
    else:raise SystemExit('use data or freeze')
if __name__=='__main__':main()
