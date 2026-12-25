"""Opt-in, training-only count/region factorial. No inference modules or trainable state."""
import hashlib
import json
import numpy as np
import torch
from torch.nn import functional as F

KEY = "lc055a_count_region_factorial"
ARMS = ("BJ-PL", "BJ-PG", "BJ-PLG")
DATASETS = ("shanghaitech_a", "shanghaitech_b", "nwpu_crowd")
BASE_SHA = "39c1dd73ef56dad307adc26f97f00e15d04fe1e22d8df936d84df11be1186cc2"
SCALES = (2, 4, 8)
FIELDS = ("G", "weighted_G", "empty_G_sum", "positive_G_sum", "empty_crops", "positive_crops",
          "max_absolute_mass_error", "max_relative_mass_error", "max_count_error", "valid_heads", "predicted_mass")

def recipe(config):
    item = config.get(KEY)
    if item is None:
        return None
    base = {k:v for k,v in config.items() if k != KEY}
    if (not isinstance(item, dict) or set(item) != {"dataset", "arm"} or item["dataset"] not in DATASETS
            or item["arm"] not in ARMS or
            hashlib.sha256(json.dumps(base, sort_keys=True, separators=(",",":")).encode()).hexdigest()!=BASE_SHA):
        raise ValueError("LC-055A requires the original seed-42 BJ recipe and pre-registered arm/dataset")
    return item

def target8(points, width, height, *, size=768):
    """Final augmented crop coordinates, not truncated point-slot assignments. Half-open original extent."""
    p = np.asarray(points, dtype=np.float64).reshape(-1,2)
    if size!=768 or not (0 < width <= size and 0 < height <= size):
        raise ValueError("LC-055A fixed crop geometry")
    use = np.isfinite(p).all(1) & (p[:,0]>=0) & (p[:,0]<width) & (p[:,1]>=0) & (p[:,1]<height)
    q = np.floor(p[use]/(size//8)).astype(np.int64)
    return torch.from_numpy(np.bincount(8*q[:,1]+q[:,0],minlength=64).reshape(8,8))

def aggregate(x,s):
    b,h,w=x.shape
    if h!=w or h%s:
        raise ValueError("non-divisible fixed grid")
    return x.reshape(b,s,h//s,s,w//s).sum(dim=(2,4))

def region_loss(pred, target):
    if pred.ndim!=4 or pred.shape[1:]!=(1,192,192) or target["valid"].shape!=pred.shape:
        raise ValueError("LC-055A density/valid must be Bx1x192x192")
    a=(pred.float()*target["valid"])[:,0]
    n=target["heads"].detach().float()
    bins=target["lc055_region_counts"].detach().float()
    if bins.shape != (len(a),8,8) or n.shape!=(len(a),):
        raise ValueError("LC-055A full-point targets not present")
    mass=a.flatten(1).sum(1)
    vals=[]; delta=[]; cerr=[]
    for s in SCALES:
        p=aggregate(a,s)
        g=aggregate(bins,s)
        vals.append(F.smooth_l1_loss(p,g,reduction="none",beta=1).sum((1,2))/n.clamp_min(1))
        delta.append((p.detach().sum((1,2))-mass.detach()).abs())
        cerr.append((g.sum((1,2))-n).abs())
    per=torch.stack(vals).mean(0)
    err=torch.stack(delta).amax(0)
    re=err/mass.detach().abs().clamp_min(1)
    ce=torch.stack(cerr).amax()
    good=(re.amax()<=2e-6)&(ce==0)
    raw=per.mean()
    # Guarded training rejects nonfinite diagnostics/loss before an optimizer step.
    guarded=torch.where(good,raw,torch.full_like(raw,torch.nan))
    pos=n>0
    d=torch.stack((guarded.detach(), .01*guarded.detach(), (per.detach()*(~pos)).sum(),(per.detach()*pos).sum(),
        (~pos).sum(),pos.sum(),err.amax(),re.amax(),ce,n.sum(),mass.detach().mean()))
    return guarded,d
