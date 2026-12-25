"""Isolated training bindings, leaving the archived training module/functions intact.

The legacy trainer uses module globals for its density kernel, data pipeline and epoch.
Give copies of its *unaltered code objects* a per-cell namespace. All 9 use the
same historic optimizer/point loss/loop schedule/EMA/BN/checkpoint machinery.
"""
from types import FunctionType
import numpy as np
import torch
import loopcrowd.training as old
import scripts.run_lc021a as driver
from loopcrowd.crops import crop_points
from loopcrowd.lc055a_loss import KEY, ARMS, FIELDS, recipe, region_loss, target8

class FactorialCrops(old.TrainingCrops):
    def __getitem__(self,index):
        tile,t=super().__getitem__(index)
        if self.config[KEY]["arm"] in ("BJ-PG","BJ-PLG"):
            record=self.records[index]
            ix,left,top,size=t["crop_identity"].tolist()
            assert ix==index and size==self.size==768
            pts=np.asarray(record.points,dtype=np.float64).reshape(-1,2)
            # The frozen seed-42 historical BJ recipe has no geometric augmentation other than the crop.
            # Reuse the unchanged crop_points and the *observed* crop offset, including overflowing heads.
            xy=crop_points(pts,left,top,size)
            w,h=min(size,record.image_width-left),min(size,record.image_height-top)
            b=target8(xy,w,h)
            if int(b.sum())!=int(t["heads"]):
                raise ValueError("LC-055A point grid / crop identity differs")
            t["lc055_region_counts"]=b
        return tile,t

def clone(fn,namespace):
    result=FunctionType(fn.__code__,namespace,fn.__name__,fn.__defaults__,fn.__closure__)
    result.__kwdefaults__=fn.__kwdefaults__
    return result

def bindings(cfg, *, reference00=False):
    spec=None if reference00 else recipe(cfg)
    if not reference00 and spec is None:raise ValueError("missing LC-055A config")
    arm=spec["arm"] if spec else "BJ-P"
    use_L=arm in ("BJ-PL","BJ-PLG")
    use_G=arm in ("BJ-PG","BJ-PLG")
    env=dict(vars(old))
    pending=[]
    def loss(pred,target,stage,diagnostics=None,**options):
        # Against the original flags: neither old log-count nor empty-specific terms may be active.
        if options.get("log_count") or any(options.get(k) for k in ("empty_sqrt","empty_linear","empty_alpha")):
            raise ValueError("overlapping objective")
        options["log_count"]=use_L
        native=old.density_loss(pred,target,stage,diagnostics,**options)
        if use_G and stage=="final":
            g,d=region_loss(pred,target)
            if diagnostics is not None:
                diagnostics["lc055a_region"]=d
                pending.append(d)
            return native + .01*g
        return native
    env.update(density_loss=loss,TrainingCrops=FactorialCrops if not reference00 else old.TrainingCrops,
               progressive_recipe=lambda c: True)
    env["supervised_point_loss"]=clone(old.supervised_point_loss,env)
    native_step=clone(old.train_step,env)
    def guarded_step(*args,**kw):
        try:return native_step(*args,**kw)
        except ValueError as err:
            diag=args[7] if len(args)>7 else kw.get("diagnostics",{})
            d=diag.get("lc055a_region") if diag else None
            if d is not None and (float(d[8])!=0 or (torch.isfinite(d[7]) and float(d[7])>2e-6)):
                raise RuntimeError("shared region conservation fault: count or valid mass inconsistent") from err
            raise
    env["train_step"]=guarded_step
    native_epoch=clone(old._epoch,env)
    def epoch(*args,**kw):
        if pending:raise ValueError("unclosed region ledger")
        out=native_epoch(*args,**kw)
        if use_G:
            records=torch.stack(pending).cpu()
            if records.shape!=(out["optimizer_updates"],len(FIELDS)):
                raise ValueError("incomplete shared region trace")
            if not torch.isfinite(records).all():
                raise ValueError("nonfinite region trace")
            out["lc055a_region_updates"]=records.tolist()
            pending.clear()
        return out
    env["_epoch"]=epoch
    native_fit=clone(old.fit,env)
    def fit(config,*args,**kw):
        if (reference00 or config!=cfg or recipe(config)!=spec or not kw.get("train_only")
            or kw.get("train_only_dataset")!=spec["dataset"] or kw.get("resume") or kw.get("stop_after")):
            raise ValueError("LC-055A only fresh fixed-domain training: no 00 training")
        return native_fit(config,*args,**kw)
    return env["supervised_point_loss"],clone(driver.run_arms, dict(vars(driver),fit=fit))
