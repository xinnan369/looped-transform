"""Isolated R2 training dispatch. All inherited layers, update paths, and optimizer are unchanged."""
import numpy as np
import torch
from torch.nn import functional as F
import loopcrowd.training as old
from loopcrowd.data import collate_crop_bins
from loopcrowd.lc055a_loss import FIELDS,region_loss
from loopcrowd.lc056a import KEY,recipe,R2Crops
from scripts.lc055a_train import clone
import scripts.run_lc021a as driver
def adaptive_loss(pred,target,stage,diagnostics=None,force=None):
    pred=pred.float();valid=target["valid"];truth=target["gaussian_density"].detach().float()
    P=(pred*valid).flatten(1).sum(1);T=(truth*valid).flatten(1).sum(1);N=target["heads"].detach().float()
    rel=(P-T)/T.clamp_min(1);log=torch.log1p(P)-torch.log1p(T)
    rr=F.smooth_l1_loss(rel,torch.zeros_like(rel),reduction="none",beta=1.)
    ll=F.smooth_l1_loss(log,torch.zeros_like(log),reduction="none",beta=1.)
    w=N/(N+32.) if force is None else torch.full_like(N,float(force))
    cnt=(1-w)*rr+w*ll;space=((pred-truth).square()*valid).flatten(1).sum(1)/T.clamp_min(1)
    if diagnostics is not None:
        err=(T-N).abs();err=torch.where(err<=1e-4+2e-7*N,err,torch.inf)
        from loopcrowd.density_regression import COMPONENTS
        for k,v in zip(COMPONENTS,(space.mean(),cnt.mean(),(P-T).mean(),T.mean(),P.mean(),err.max()),strict=True):
            diagnostics[f"density_{stage}_{k}"]=v.detach()
        bins=(N==0,(N>0)&(N<=100),(N>100)&(N<=500),(N>500)&(N<=5000),N>5000)
        diagnostics["lc056_"+stage]=torch.stack([v for mask in bins for v in (mask.sum(),(w*mask).sum(),(cnt*mask).sum())]).detach()
    return (space+.1*cnt).mean()
def bindings(cfg):
    spec=recipe(cfg);arm=spec["arm"];env=dict(vars(old));pending=[];dynamic=[]
    def kernel(pred,t,stage,diagnostics=None,**kw):
        if any(kw.get(k) for k in ("log_count","empty_sqrt","empty_linear","empty_alpha")):raise ValueError("conflicting loss")
        if arm.endswith("-A"):
            value=adaptive_loss(pred,t,stage,diagnostics)
            if diagnostics is not None and stage=="final":dynamic.append(torch.cat([diagnostics["lc056_early"],diagnostics["lc056_final"]]))
        else:
            kw["log_count"]=arm!="BJ-PG-S";value=old.density_loss(pred,t,stage,diagnostics,**kw)
        if stage=="final":
            g,d=region_loss(pred,t)
            if diagnostics is not None:diagnostics["lc055a_region"]=d;pending.append(d)
            value=value+.01*g
        return value
    def loader(dataset,*a,**kw):
        if isinstance(dataset,R2Crops):kw["collate_fn"]=collate_crop_bins
        return old.DataLoader(dataset,*a,**kw)
    env.update(density_loss=kernel,TrainingCrops=R2Crops,DataLoader=loader,progressive_recipe=lambda c:True)
    env["supervised_point_loss"]=clone(old.supervised_point_loss,env)
    native_step=clone(old.train_step,env)
    def step(*a,**kw):
        try:return native_step(*a,**kw)
        except ValueError as error:
            d=a[7].get("lc055a_region") if len(a)>7 else None
            if d is not None and (float(d[8])!=0 or (torch.isfinite(d[7]) and float(d[7])>2e-6)):raise RuntimeError("shared region conservation") from error
            raise
    env["train_step"]=step
    native_epoch=clone(old._epoch,env)
    def epoch(*a,**kw):
        if pending or dynamic:raise ValueError("incomplete previous epoch")
        out=native_epoch(*a,**kw);r=torch.stack(pending).cpu()
        if r.shape!=(out["optimizer_updates"],len(FIELDS)) or not torch.isfinite(r).all():raise ValueError("invalid region trace")
        out["lc055a_region_updates"]=r.tolist();pending.clear()
        if arm.endswith("-A"):
            dyn=torch.stack(dynamic).cpu()
            if dyn.shape!=(out["optimizer_updates"],30) or not torch.isfinite(dyn).all():raise ValueError("invalid adaptive trace")
            out["r2_dynamic_groups"]=dyn.sum(0).tolist();dynamic.clear()
        return out
    env["_epoch"]=epoch; nf=clone(old.fit,env)
    def fit(config,*a,**kw):
        if cfg!=config or not kw.get("train_only") or kw.get("train_only_dataset")!=spec["dataset"] or kw.get("resume") or kw.get("stop_after"):raise ValueError("unregistered R2 training")
        return nf(config,*a,**kw)
    return env["supervised_point_loss"],clone(driver.run_arms,dict(vars(driver),fit=fit))
