"""Narrow #171 opt-in. The D recipe is independent of the core-sharing variant."""
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from loopcrowd import lc056a as prior
from loopcrowd.crops import crop_points
from loopcrowd.data import load_rgb,collate_crop_bins,TrainingCrops
from loopcrowd.targets import point_targets
from loopcrowd.qp_lcu import crop_metadata
from loopcrowd.density_regression import gaussian_target
from loopcrowd.lc055a_loss import target8
from scripts.lc055a_train import clone
from scripts import lc056a_train
KEY='lc057a_paired'
D='BJ-PLG-D'
U='UJ-PLG-D'
def recipe(cfg):
    if cfg.get(KEY)!='PLG-D' or type(cfg.get('seed')) is not int or cfg['seed'] not in (42,43,44):
        raise ValueError('unregistered final recipe or seed')
    if cfg['variant'] not in ('shared_4','unshared_4') or cfg.get('density_seed_replication') is not True:
        raise ValueError('unregistered core/initialization')
    canonical={k:v for k,v in cfg.items() if k not in (KEY,'density_seed_replication')}
    spec=prior.recipe(dict(canonical,seed=42,variant='shared_4'))
    if spec['arm']!=D:raise ValueError('both architectures require the original D intervention')
    return spec
def registered_nwpu(cfg):
    return KEY in cfg and recipe(cfg)['dataset']=='nwpu_crowd'
def window(rec,pts,epoch,cfg):
    # Old branch dispatch keys on BJ-PLG-D, not on shared/unshared architecture.
    # Retain its PCG64 namespace and strict candidate/no-replacement-on-tie rule.
    return prior.window(rec,pts,epoch,cfg[prior.KEY]['arm'],seed=cfg['seed'])
def geometry(index,r,pts,epoch,cfg):
    ox,oy,x,y,L,tr=window(r,pts,epoch,cfg)
    w,h,W,H=prior.dimensions(r,x,y,L)
    xy,ids=crop_points(pts,x,y,L,return_indices=True)
    before=len(xy) if (x,y)==(ox,oy) else len(crop_points(pts,ox,oy,L))
    return (int(index),ox,oy,x,y,L,W,H,before,len(xy),len(pts),int(tr)),xy,ids
class MatchedCrops(TrainingCrops):
    def __init__(self,recs,folder,cfg,epoch,**kw):
        recipe(cfg);super().__init__(recs,folder,cfg,epoch,**kw)
    def __getitem__(self,index):
        r=self.records[index];p=np.asarray(r.points,dtype=np.float64).reshape(-1,2)
        meta,xy,ids=geometry(index,r,p,self.epoch,self.config)
        _,ox,oy,x,y,L,W,H,_,_,_,_=meta
        assert L==768
        with load_rgb(r,self.manifest_dir) as im:tile=prior.image_warp(im,x,y,L,W,H)
        s=self.spacings[index];scene=self.qp_scenes[index]
        t=point_targets(xy,L,L,self.config['slots'],valid_width=W,valid_height=H,
            spacings=s[ids],original_ids=ids,anchor_capacity=len(scene.heads))
        t['gaussian_density']=torch.from_numpy(gaussian_target(xy,L,W,H))
        t.update(crop_metadata(scene,ids,(x,y),(W,H),t))
        t.setdefault('qp_bin_origin',torch.zeros(2,dtype=torch.long))
        t['qp_bins']=t['qp_bins'].to(torch.int32)
        t['lc055_region_counts']=target8(xy,W,H)
        if int(t['lc055_region_counts'].sum())!=int(t['heads']):raise ValueError('region count')
        t['valid_pixels']=torch.tensor(W*H)
        t['crop_identity']=torch.tensor((index,x,y,L))
        t['lc057_meta']=torch.tensor(meta,dtype=torch.int64)
        return tile,t
def digest_state():
    return [hashlib.sha256() for _ in range(4)],[0]*6
def observe(state,meta):
    out,counts=state
    a=np.asarray(meta,dtype='<i8').reshape(-1,12)
    for h,v in zip(out,(a[:,0],a[:,[0,1,2,5]],a[:,[0,3,4,5]],a),strict=True):h.update(np.ascontiguousarray(v).tobytes())
    vals=(len(a),a[:,11].sum(),np.any(a[:,1:3]!=a[:,3:5],axis=1).sum(),a[:,8].sum(),a[:,9].sum(),(a[:,6]*a[:,7]).sum())
    for i,v in enumerate(vals):counts[i]+=int(v)
def finish(state):
    h,n=state
    return dict(zip(('image_order','original_windows','selected_windows','full_trace'),[x.hexdigest() for x in h]))|dict(zip(('records','triggered','changed','original_heads','selected_heads','valid_pixels'),n))
def bindings(cfg,interventions):
    recipe(cfg)
    class AuditedLoader(DataLoader):
        def __iter__(self):
            if not isinstance(self.dataset,MatchedCrops):
                yield from super().__iter__();return
            obs=digest_state()
            for image,target in super().__iter__():
                meta=target.pop('lc057_meta').numpy();observe(obs,meta)
                if not np.array_equal(meta[:,9],target['heads'].numpy().reshape(-1)) or not np.array_equal(meta[:,6]*meta[:,7],target['valid_pixels'].numpy().reshape(-1)):
                    raise ValueError('observed target/crop tally differs')
                yield image,target
            got=finish(obs)
            if got!=interventions[self.dataset.epoch-1]:raise ValueError('observed D sampler differs at E'+str(self.dataset.epoch))
    class BoundTraining:
        def __init__(self,old):
            self.__dict__.update(vars(old));self.DataLoader=AuditedLoader
    # Reuse the unmodified LC056 D density, region, point, optimizer, EMA and sealing code.
    # Historical bindings use vars(old) and old.DataLoader, so wrap both in one isolated namespace.
    return clone(lc056a_train.bindings,dict(vars(lc056a_train),recipe=recipe,R2Crops=MatchedCrops,old=BoundTraining(lc056a_train.old)))(cfg)
