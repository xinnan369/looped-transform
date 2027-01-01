"""Bind #176 graphs to cloned #172 callables; never replace globals on legacy modules."""
import inspect, os, time
from pathlib import Path
import numpy as np
import torch
from loopcrowd import training
from loopcrowd.experiment import state_sha
from loopcrowd.lc057a import bindings, MatchedCrops
from loopcrowd.lc060a_model import build,deploy,POINT_KEYS
from scripts.lc055a_train import clone
from scripts.prepare_lc060a import ROOT,OLD,FREEZE,cfg,raw_config,key,load,ref,need,now,put,manifest,json_digest
from scripts.run_lc014a import Guard
from scripts.run_lc021a import EXPOSURE
from scripts.run_lc007h_e40 import reconstruct

class TaggedCrops(MatchedCrops):
    """The explicit new model label must never enter or alter the inherited sampler."""
    def __init__(self,records,folder,c,epoch,**kwargs):
        a,s=c['lc060a_arm'],c['seed']
        need(c==cfg(a,s),'local model/recipe label differs')
        super().__init__(records,folder,raw_config(c),epoch,**kwargs)

class SafeGuard(Guard):
    def __init__(self,root):super().__init__(4000);self.root=root
    def check(self,operation=None):
        super().check(operation)
        if (self.root/'STOP_SAFE').exists():raise RuntimeError('shared safety stop requested')

def bound_fit(a,s):
    c=cfg(a,s); source=load(OLD)['exposure']['SHB'][str(s)]
    _,driver=bindings(raw_config(c),source['interventions'])
    wrapper=driver.__globals__['fit']
    nf=inspect.getclosurevars(wrapper).nonlocals['nf']
    need(nf.__code__ is training.fit.__code__,'old train callable identity changed')
    ns=nf.__globals__
    # All callables returned by bindings have fresh per-group globals; never alter
    # registered legacy modules. Dataset inherits the existing audited D loader.
    need(ns is not vars(training) and ns['TrainingCrops'] is MatchedCrops,'non-isolated training namespace')
    ns['TrainingCrops']=TaggedCrops
    def factory(cc,initialize):
        need(cc==c,'only the frozen recipe may build a graph')
        return build(a,cc,deployment=False,initialize=initialize)
    ns['make_model']=factory
    return nf

def train(a,s,root=ROOT):
    folder=root/key(a,s);c=cfg(a,s);f=load(FREEZE);frozen=f['groups'][key(a,s)]
    need(frozen['config']==c and frozen['config_sha256']==json_digest(c),'freeze differs')
    old=load(OLD);t=old['exposure']['SHB'][str(s)]['trace']
    m=manifest('SHB');base_meta=f['dataset']
    need(ref(m)==base_meta['manifest'],'training data differs')
    from scripts.prepare_lc055a import historical
    expected=dict(manifest_sha256=base_meta['manifest']['sha256'],initial_sha256=frozen['initial_sha256'],
        density_tertiles=historical('SHB')['density_tertiles'],trajectory=[(v['crop_order_sha256'],v['learning_rates_sha256']) for v in t],
        crop_exposure=[{j:v[j] for j in EXPOSURE if j!='crop_order_sha256'} for v in t])
    need(not (root/'all_training_sealed.json').exists() and not (folder/'train').exists(),'existing training output or scoring barrier closed')
    guard=SafeGuard(root);timer=time.monotonic()
    v=bound_fit(a,s)(c,m,folder/'train',torch.device('cuda:0'),expected=expected,guard=guard,
        train_only=True,train_only_dataset='shanghaitech_b',loop_schedule=[4]*4000)
    guard.check()
    need((v['execution'],v['completed_epochs'],v['global_step'],v['validation_sweeps'],v['official_forwards'],v['initial_state_sha256'],guard.updates)==
         ('completed',80,4000,0,0,frozen['initial_sha256'],4000),'incomplete group or test leakage')
    seal_model,_seal=restore(a,s,root);del seal_model
    put(folder/'seal.json',_seal)
    print('SEALED',key(a,s),round(time.monotonic()-timer,1),_seal['deployment_sha256'],flush=True)

def restore(a,s,root):
    folder=Path(root)/key(a,s)/'train'
    f=load(FREEZE);c=cfg(a,s);fr=f['groups'][key(a,s)];obs=load(folder/'run_manifest.json')
    h=load(folder/'history.json');ix=load(folder/'checkpoint_index.json');p=folder/'last.pt'
    digest=ref(p);data_sha=f['dataset']['manifest']['sha256'];rev=load(Path(root)/'admission.json')['training_commit']
    need(len(h)==len(ix)==80 and obs['config']==c and obs['config_sha256']==fr['config_sha256'] and obs['initial_state_sha256']==fr['initial_sha256'],'config/epoch mismatch')
    need((obs['execution'],obs['git_commit'],obs['validation_sweeps'],obs['official_forwards'],obs['train_only'],obs['data']['sha256'],obs['data']['validation_images'],obs['data']['training_images'])==
         ('completed',rev,0,0,True,data_sha,0,400),'unsealed cohort/run')
    need(not (folder/'best.pt').exists() and ix[-1]['sha256']==digest['sha256']==obs['checkpoints']['last.pt']['sha256'],'checkpoint integrity')
    old=load(OLD)['exposure']['SHB'][str(s)]['trace']
    for e,(row,idx,ex) in enumerate(zip(h,ix,old,strict=True),1):
        need((row['epoch'],row['optimizer_updates'],row['global_step'],row['ema_step'],row['amp_skipped_updates'],idx['epoch'],idx['step'])==(e,50,50*e,50*e,0,e,50*e),'optimizer/EMA updates mismatch')
        need(all(row[k]==ex[k] for k in EXPOSURE) and json_digest(row['learning_rates'])==ex['learning_rates_sha256'] and row['continuous_time']['depths']==[4]*50,'sampling or LR/K trace mismatch')
        need('validation' not in row and 'ema_validation' not in row and np.isfinite(row['loss']),'nonfinite or test leakage')
    fn=clone(reconstruct,{**reconstruct.__globals__,'make_model':lambda cc,initialize:build(a,cc,deployment=False,initialize=initialize)})
    ep=dict(epoch=80,ema_step=4000)
    joint,_=fn(dict(path=str(p),config_sha256=fr['config_sha256'],**digest,**ep),c,data_sha,rev,ep,require_validation=False)
    model=deploy(a,joint,c)
    need(set(joint.state_dict())-set(model.state_dict())==POINT_KEYS,'wrong deployment transformation')
    seal=dict(arm=a,seed=s,epoch=80,steps=4000,training_commit=rev,config_sha256=fr['config_sha256'],initial_sha256=fr['initial_sha256'],
        checkpoint_sha256=digest['sha256'],joint_sha256=state_sha(joint),deployment_sha256=state_sha(model),removed=sorted(POINT_KEYS),history_sha256=ref(folder/'history.json')['sha256'],
        training_parameters=sum(p.numel() for p in joint.parameters()),deployment_parameters=sum(p.numel() for p in model.parameters()),completed_train_seconds=sum(x['train_seconds'] for x in h),
        peak_allocated_bytes=max(x['peak_train_allocated_bytes'] for x in h),peak_reserved_bytes=max(x['peak_train_reserved_bytes'] for x in h))
    return model.eval(),seal

def bench_smoke():
    """Disposable synthetic inference and backward only. No optimizer update/experimental image."""
    need(torch.cuda.device_count()==1 and torch.cuda.get_device_capability(0)==(12,0),'single SM120 GPU required')
    need(torch.cuda.is_bf16_supported() and torch.cuda.get_device_name(0)=='NVIDIA GeForce RTX 5070 Ti','5070 Ti BF16')
    free,total=torch.cuda.mem_get_info();need(free>=12*2**30,'insufficient headroom')
    from loopcrowd.experiment import seed_all
    info=dict(device=torch.cuda.get_device_name(0),precision='bf16',runtime=str(torch.__version__),cuda=torch.version.cuda,free_bytes=free,total_bytes=total)
    seed_all(42);c=cfg('E1',42);m=build('E1',c,deployment=False,initialize=True).cuda().train()
    obs=[];handle=m.project.register_forward_hook(lambda _m,_a,out:obs.append(str(out.dtype)))
    with torch.autocast('cuda',dtype=torch.bfloat16):
        r=m.forward_depth_stages(torch.linspace(-1,1,3*128*128,device='cuda').reshape(1,3,128,128),loop_count=4)
        loss=sum(v['density'].float().mean()+v['logits'].float().square().mean()+v['offsets'].float().mean() for v in r.values())
    loss.backward();torch.cuda.synchronize();handle.remove()
    need(set(r)=={'early','final'} and obs==['torch.bfloat16'] and torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters() if p.requires_grad) and m.blocks[0].attn.in_proj_weight.grad.abs().sum()>0,'narrow BF16 forward/backward failed')
    return info|dict(projection_dtype=obs[0],finite_gradient=True,steps=0,test_images=0,checked='E1 joint graph')
