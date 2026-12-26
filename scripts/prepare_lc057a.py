"""Fresh fixed-seed LC-057A CPU preflight and preregistration, no official inference."""
import hashlib,json,sys,os
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from torch.utils.data import DataLoader
from loopcrowd.lc057a import KEY,D,U,recipe,geometry,observe,finish,digest_state
from loopcrowd import lc056a as r2
from loopcrowd.experiment import state_sha
from loopcrowd.training import optimizer_for
from loopcrowd.calibration import json_digest
from loopcrowd.scheduling import UpdateSchedule
from scripts.prepare_lc054a import DS,SIZES,TRIG,load,ref,need,git,write,csvrows
from scripts.prepare_lc055a import historical,manifest,weight_binding,STEPS,N,DOM
from scripts.prepare_lc056a import newplan as oldplan
from scripts.prepare_lc047a import nw_assets,read_manifest,PREV
from scripts.run_lc030a import dataset_assets,BY_TAG,block_hashes
from scripts.run_lc038a import init
from scripts.eval_lc028a import deploy,parity,POINT_KEYS
from scripts.eval_lc056a import cache_eval
BASE='794b8d6098c4d560f7218cee9103a705b4b6c8d7'
FROZEN_D='4c1b0c8407b6ff9b4b43e01b57b12237c608cbd0'
BRANCH='codex/lc057a-final-matched-seeds'
ARR=((U,42),(D,43),(U,43),(D,44),(U,44))
ORDER=tuple((d,a,s) for d in DS for a,s in ARR)
DEST=Path('reports/LC-057A'); FREEZE=DEST/'freeze.json'
READY=Path.home()/'loopcrowd-lc057a-ready-01'; ROOT=Path.home()/'loopcrowd-lc057a-run-01'
CAP=86800; BOUNDS={'shanghai':20000,'NWPU_each':13000,'efficiency':1800,'aggregate':CAP}
OLD=Path('reports/LC-056A'); OLD_FREEZE=OLD/'freeze.json'
def key(ds,arm,seed):return f'{ds}_{arm}_s{seed}'
def case(ds,arm,seed):return ROOT/key(ds,arm,seed)
def plan(ds,a,s):
    p=oldplan(ds,D); cfg=dict(p['config'],variant='shared_4' if a==D else 'unshared_4',seed=s,density_seed_replication=True)
    cfg[KEY]='PLG-D'; recipe(cfg)
    return p|dict(config=cfg,config_sha256=json_digest(cfg),deployment_config=dict(p['deployment_config'],variant=cfg['variant'],seed=s),parameters=1639451 if a==D else 2971739)
def get_cell(ds,a,s):
    f=load(FREEZE); st=f['initializations'][key(ds,a,s)]; h=historical(ds)
    spec=plan(ds,a,s); need(st['config_sha256']==spec['config_sha256'],'init binding')
    spec.update(initial_sha256=st['initial_sha256'],train_exposure=f['exposure'][ds][str(s)]['trace'])
    return {k:h[k] for k in ('derived_manifest','density_tertiles','weights','train_exposure')}|dict(plans={a:spec})
def run_trace(recs,cfg):
    s=cfg['seed'];n=len(recs);steps=(n+7)//8
    pts=[np.asarray(r.points,dtype=np.float64).reshape(-1,2) for r in recs]
    sch=UpdateSchedule(SimpleNamespace(param_groups=[{}]),cfg,80*steps)
    traces=[];inter=[]
    for epoch in range(1,81):
        dg=digest_state();over=slots=0;rates=[]
        for batch in DataLoader(range(n),batch_size=8,shuffle=True,generator=torch.Generator().manual_seed(s+epoch)):
            rates.append(sch.apply());sch.global_step+=1; meta=[]
            for i in batch.tolist():
                rr,xy,_=geometry(i,recs[i],pts[i],epoch,cfg);meta.append(rr)
                W,H=rr[6:8];cols=(W+3)//4;ox=(xy//4).astype(np.int64)
                counts=np.bincount(ox[:,1]*cols+ox[:,0]);over+=int(np.maximum(counts-cfg['slots'],0).sum())
                slots+=cfg['slots']*cols*((H+3)//4)
            observe(dg,meta)
        h=finish(dg);g=h['selected_heads'];pix=h['valid_pixels']
        traces.append(dict(epoch=epoch,crop_size=768,crop_order_sha256=h['selected_windows'],image_order_sha256=h['image_order'],
            learning_rates_sha256=json_digest(rates),valid_crop_pixels=pix,padding_pixels=n*768**2-pix,
            sampled_gt=g,overflow_gt=over,positive_slots=g-over,negative_slots=slots-(g-over)))
        inter.append(h)
    return dict(trace=traces,interventions=inter)
def group_old(d):
    return OLD/('sha-stage/groups/'+D if d=='SHA' else 'plgd-results/groups/'+d)
def historic_rows(d):
    g=group_old(d); p=OLD/'sha-stage/per_image.csv' if d=='SHA' else g/'per_image.csv'
    return [r for r in csvrows(p) if (r['dataset'],r['arm'],int(r['seed']))==(d,D,42)]
def verify_old(d,old):
    g=group_old(d);full=historic_rows(d);stand=csvrows(g/'per_image.csv')
    need(full==stand and len(stand)==2*SIZES[d] and ref(g/'per_image.csv')==load(g/'eval-complete.json')['per_image'],'official B42 file')
    seal=load(g/('seal.json' if d=='SHA' else 'deployment_seal.json'))
    need(seal['training_commit']==FROZEN_D and seal['deployment']==load(g/'eval-complete.json')['deployment'],'B42 public seal')
    p=Path.home()/'loopcrowd-lc056a-run-01'/(d+'_'+D)/'training'/D/'last.pt'
    need(ref(p)==seal['checkpoint'],'B42 private checkpoint no longer matches')
    ma=[]
    for prot in ('native512','adaptive'):
        rows=[r for r in full if r['protocol']==prot]
        need(len(set(r['id'] for r in rows))==len(rows)==SIZES[d],'B42 ids')
        ma.append(float(np.mean([abs(float(r['predicted'])-int(r['original_gt'])) for r in rows])))
    nums=dict(SHA=(71.763034,70.031534),SHB=(10.399652,8.964168),NWPU=(73.576029,73.571857))[d]
    need(np.max(np.abs(np.array(ma)-nums))<=5.01e-7,'historical displayed MAE differs')
    return dict(seal=seal,mae=ma,file=ref(g/'per_image.csv'),count=len(stand),local_checkpoint=f'{d}_{D}/training/{D}/last.pt')
def pair_check(b,u,br,ur):
    sa,su=b.state_dict(),u.state_dict()
    need(torch.equal(br,ur) and all(torch.equal(v,su[k]) for k,v in sa.items()),'shared initial tensors/first core or RNG differ')
    need(len(u.blocks)==4 and not u.shared and b.shared and len(b.blocks)==1 and {k.split('.')[1] for k in su.keys()-sa.keys()}=={'1','2','3'} and all(k.startswith('blocks.') for k in su.keys()-sa.keys()),'incorrect graph')
    hu=block_hashes(u);need(block_hashes(b)==hu[:1] and len(set(hu))==4,'unshared core unexpectedly shared')
    for m in (b,u):
        vals=[v.untyped_storage().data_ptr() for v in m.parameters()]
        need(len(vals)==len(set(vals)),'aliased parameter storage')
def pair(ds,s,old):
    fmt={}
    b,br=init(plan(ds,D,s)['config']);u,ur=init(plan(ds,U,s)['config']);pair_check(b,u,br,ur)
    if s==42:need(state_sha(b)==old['init'][ds+'/'+D]['initial_sha256'],'B42 initial state')
    # Shanghai seed 43/44 and all U42 cores bind against the established #053/#047 streams.
    if s!=42 and ds!='NWPU':
        refplan=load('reports/LC-053A/freeze.json')['datasets'][ds]['plans']['UJ-P'+str(s)]
        need(block_hashes(u)==refplan['block_core_sha256'] and state_sha(u)==refplan['initial_sha256'],'frozen LC053 initialization')
    if s==42:
        hist=historical(ds) if ds=='NWPU' else load('reports/LC-046A/freeze.json')['datasets'][ds]
        need(state_sha(u)==hist['plans']['UJ-P']['initial_sha256'],'historical U42 initialization')
    for a,m,rng in ((D,b,br),(U,u,ur)):
        p=plan(ds,a,s);dp=deploy(m,p['deployment_config']);parity(m,dp,p['deployment_config'])
        ct=sum(v.numel() for v in m.parameters());cp=sum(v.numel() for v in dp.parameters())
        need((ct,cp)==((1639451,1637505) if a==D else (2971739,2969793)),'parameter counts')
        ids=[id(x) for group in optimizer_for(m,p['config']).param_groups for x in group['params']]
        need(len(set(ids))==len(ids) and set(ids)=={id(x) for x in m.parameters() if x.requires_grad},'optimizer coverage')
        fmt[key(ds,a,s)]=dict(config=p['config'],config_sha256=p['config_sha256'],initial_sha256=state_sha(m),rng_sha256=json_digest(rng.tolist()),core_sha256=block_hashes(m),seed_streams=[s] if a==D else [s]+[s*1000+j for j in (2,3,4)],deployment_init=state_sha(dp),joint_params=ct,deploy_params=cp,removed=sorted(POINT_KEYS))
    return fmt
def bind():
    need(not torch.cuda.is_initialized() and not ROOT.exists(),'CPU-only gate')
    READY.mkdir(exist_ok=True);old=load(OLD_FREEZE); need(ref(OLD_FREEZE)['sha256']=='73bea1faf445d8559377e1c8c0f0fc50930b471658a02dc1c4fbded42f02d333','D freeze')
    refs=cache_eval(READY,old); train={};ex={};start={};history={}
    weight=weight_binding();need(weight==old['weights'],'offline R18 weights')
    for d in DS:
        history[d]=verify_old(d,old)
        m=manifest(d);h=historical(d);need(ref(m)==h['derived_manifest']==old['training'][d]['manifest'],'manifest SHA')
        if d=='NWPU':nw_assets(load(PREV/'freeze.json'));rr=read_manifest(m,splits=('train',),preserve_order=True)
        else:
            checked=dataset_assets(BY_TAG[d],load(BY_TAG[d].prior/'freeze.json'));rr=read_manifest(m,splits=('train',))
            need([r.image_id for r in rr]==[r.image_id for r in checked],'cohort order')
        need(len(rr)==N[d]==len(set(r.image_id for r in rr)) and (d!='SHA' or 'train/IMG_121' not in {r.image_id for r in rr}),'cohort')
        train[d]=dict(images=N[d],steps=STEPS[d],manifest=ref(m))
        ex[d]={}
        for s in (42,43,44):
            start.update(pair(d,s,old));t=run_trace(rr,plan(d,D,s)['config']);ex[d][str(s)]=t
            if s==42:
                od=old['exposures'][d]['D']; need(t['trace']==od['trace'],'B42 old training trace')
                for a,b in zip(t['interventions'],od['interventions'],strict=True):
                    need((a['full_trace'],a['original_windows'],a['selected_windows'],a['triggered'],a['changed'])==(b['full_trace_sha256'],b['original_crop_hash'],b['actual_crop_hash'],b['triggered'],b['changed']),'B42 intervention binding')
                need(sum(x['changed'] for x in t['interventions'])==dict(SHA=2952,SHB=6175,NWPU=51250)[d],'historical D change count')
            print('BOUND',d,s,'changes',sum(r['changed'] for r in t['interventions']),flush=True)
        need(len({ex[d][str(s)]['trace'][0]['image_order_sha256'] for s in (42,43,44)})==3,'fixed seed')
    need(not torch.cuda.is_initialized() and sum(STEPS[d]*80 for d,_,_ in ORDER)==190800,'scope')
    return dict(training=train,initializations=start,exposure=ex,history=history,weights=weight,evaluation=old['evaluation'],private_cohort_refs=refs)
def main():
    torch.set_num_threads(2); mode=sys.argv[1]; b=READY/'binding.json'
    if mode=='bind':
        need(not b.exists(),'binding already exists'); write(b,bind()); print('PASS CPU BIND',flush=True)
    elif mode=='freeze':
        f=load(b);need(not FREEZE.exists() and git('rev-parse','HEAD^')==BASE and git('branch','--show-current')==BRANCH and not git('diff','--name-only','HEAD'),'wrong branch or dirty')
        paths=git('diff','--name-only',BASE,'HEAD').splitlines()
        need(all('lc057a' in p.lower() or p.startswith('reports/LC-057A/') or p=='src/loopcrowd/training.py' for p in paths),'outside scope')
        need('passed' in (DEST/'tests.txt').read_text() and len(f['initializations'])==18,'test/bind missing')
        write(FREEZE,dict(issue=171,base=BASE,recipe_commit=FROZEN_D,implementation=git('rev-parse','HEAD'),status='PASS_CPU_FREEZE',order=[key(*i) for i in ORDER],new_epochs=1200,new_updates=190800,budgets=BOUNDS,bootstrap={'draws':2000,'seed':2000},source_hashes={p:ref(p) for p in paths},torch=torch.__version__,cuda_build=torch.version.cuda,**f))
    else:raise ValueError(mode)
if __name__=='__main__':main()
