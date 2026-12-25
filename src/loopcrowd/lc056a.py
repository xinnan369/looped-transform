"""Opt-in R2 training geometry. All decisions use training metadata only."""
import hashlib
import json
import numpy as np
import torch
from PIL import Image
from loopcrowd.crops import crop_origin, crop_points
from loopcrowd.data import TrainingCrops, image_tile, load_rgb, collate_crop_bins
from loopcrowd.qp_lcu import BIN, CropScene, crop_metadata
from loopcrowd.targets import point_targets
from loopcrowd.density_regression import gaussian_target
from loopcrowd.lc055a_loss import BASE_SHA, DATASETS, target8
KEY="lc056a_r2"
ARMS=("BJ-PG-S","BJ-PLG-S","BJ-PLG-D","BJ-PLG-A")
PARENT=dict(zip(ARMS,("BJ-PG","BJ-PLG","BJ-PLG","BJ-PLG")))
def recipe(cfg):
    spec=cfg[KEY]
    if set(spec)!={"arm","dataset"} or spec["arm"] not in ARMS or spec["dataset"] not in DATASETS:
        raise ValueError("unknown R2 recipe or domain")
    base={k:v for k,v in cfg.items() if k!=KEY}
    if hashlib.sha256(json.dumps(base,sort_keys=True,separators=(",",":")).encode()).hexdigest()!=BASE_SHA:
        raise ValueError("non-parent config")
    return spec

def stream(seed,r,e,tag):
    if r.split!="train":raise ValueError("nontraining record rejected")
    k=json.dumps(["LC-056A-R2",seed,r.dataset,e,r.image_id,tag],ensure_ascii=False,separators=(",",":")).encode()
    return np.random.default_rng(int.from_bytes(hashlib.sha256(k).digest()[:16],"big"))
def window(r,p,e,arm,seed=42,force_scale=None,force_trigger=None):
    if r.split!="train" or arm not in ARMS:raise ValueError("requires registered training arm")
    base=crop_origin(p,r.image_width,r.image_height,768,"random",seed,f"{r.dataset}:{r.image_id}",e)
    oldx,oldy=base; L=768; x,y=base; trigger=False
    if arm.endswith("-S"):
        z=stream(seed,r,e,"paired-scale").integers(4)
        L=(640,768,768,896)[z] if force_scale is None else force_scale
        if L not in (640,768,896):raise ValueError("invalid scale")
        if L!=768:
            g=stream(seed,r,e,"paired-window")
            x,y=[int(g.integers(max(0,m-L)+1)) for m in (r.image_width,r.image_height)]
    if arm=="BJ-PLG-D":
        trigger=(stream(seed,r,e,"dense-trigger").integers(4)==0) if force_trigger is None else force_trigger
        if trigger and len(p):
            # Same four-window rule as crops.crop_origin: strict > retains original on ties.
            g=stream(seed,r,e,"dense-candidates");limit=(max(0,r.image_width-L),max(0,r.image_height-L))
            best=len(crop_points(p,x,y,L))
            for j in g.integers(len(p),size=3):
                a,b=np.clip(np.floor(p[j]-g.uniform(.25,.75,size=2)*L),0,limit).astype(int)
                count=len(crop_points(p,a,b,L))
                if count>best: x,y,best=int(a),int(b),count
    return oldx,oldy,x,y,L,int(trigger)
def dimensions(r,x,y,L):
    w,h=min(L,r.image_width-x),min(L,r.image_height-y)
    # A destination pixel with positive overlap with the source is valid.
    return w,h,(w*768+L-1)//L,(h*768+L-1)//L
def image_warp(im,x,y,L,w,h):
    if L==768:return image_tile(im,x,y,768)[0]
    # Edge-extension is only a resampling boundary condition. Never mix zero padding
    # into valid image pixels. Isotropic sampling centers: src=(dst+.5)*L/768-.5.
    a=np.asarray(im.crop((x,y,x+w,y+h)),dtype=np.uint8)
    a=np.pad(a,((0,L-h),(0,L-w),(0,0)),mode="edge")
    rgb=Image.fromarray(a).resize((768,768),Image.Resampling.BILINEAR)
    W,H=(w*768+L-1)//L,(h*768+L-1)//L
    return image_tile(rgb.crop((0,0,W,H)),0,0,768)[0]
def local_scene(p,spacing,origin,L):
    # Express *all* original points (including outside crop) in crop-local scaled
    # continuous coordinates. Each full-scene ID and disk keeps its original index.
    f=768./L; q=(p-np.asarray(origin))*f;s=spacing*f
    head=np.column_stack((q,s))
    if not len(q):head=np.array([[0.,0.,1.]])
    rad=.5*s[:,None]
    lo=np.floor(np.nextafter(q-rad,-np.inf)/BIN).astype(np.int64)
    hi=np.floor(np.nextafter(q+rad,np.inf)/BIN).astype(np.int64)
    return CropScene(torch.from_numpy(head),lo,hi)
class R2Crops(TrainingCrops):
    def __getitem__(self,index):
        r=self.records[index];p=np.asarray(r.points,dtype=np.float64).reshape(-1,2);arm=self.config[KEY]["arm"]
        _,_,x,y,L,_=window(r,p,self.epoch,arm,self.config["seed"])
        w,h,W,H=dimensions(r,x,y,L)
        pts,ids=crop_points(p,x,y,L,return_indices=True);xy=pts*(768./L)
        with load_rgb(r,self.manifest_dir) as im:tile=image_warp(im,x,y,L,w,h)
        spacing=self.spacings[index]
        scene=self.qp_scenes[index] if L==768 else local_scene(p,spacing,(x,y),L)
        t=point_targets(xy,768,768,self.config["slots"],valid_width=W,valid_height=H,
            spacings=spacing[ids]*(768./L),original_ids=ids,anchor_capacity=len(scene.heads))
        t["gaussian_density"]=torch.from_numpy(gaussian_target(xy,768,W,H))
        t.update(crop_metadata(scene,ids,(x,y) if L==768 else (0,0),(W,H),t))
        t.setdefault("qp_bin_origin",torch.zeros(2,dtype=torch.long))
        # Mixed batches may contain an unchanged full Scene (int16) and crop bins
        # (int32). Make lookup and collation uniform without changing their contents.
        t["qp_bins"]=t["qp_bins"].to(torch.int32)
        t["lc055_region_counts"]=target8(xy,W,H)
        if int(t["lc055_region_counts"].sum())!=int(t["heads"]):raise ValueError("regional conservation")
        t["valid_pixels"]=torch.tensor(W*H)
        t["crop_identity"]=torch.tensor((index,x,y,L))
        return tile,t
