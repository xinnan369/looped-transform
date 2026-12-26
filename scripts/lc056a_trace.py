"""CPU-only schedules and actual intervention statistics; never consumes evaluation samples."""
import hashlib
import numpy as np
import torch
from torch.utils.data import DataLoader
from types import SimpleNamespace
from loopcrowd.scheduling import UpdateSchedule
from loopcrowd.calibration import json_digest
from loopcrowd.crops import crop_points
from loopcrowd.lc056a import window,dimensions
def quant(x):
    return [float(a) for a in np.quantile(x,[0,.25,.5,.75,.95,1])]
def replay(recs,cfg,parent,kind):
    arm={"S":"BJ-PG-S","D":"BJ-PLG-D","A":"BJ-PLG-A"}[kind]
    ps=[np.asarray(r.points,dtype=np.float64).reshape(-1,2) for r in recs]
    bs=cfg["batch_size"];steps=(len(recs)+bs-1)//bs
    sch=UpdateSchedule(SimpleNamespace(param_groups=[{}]),cfg,steps*80); rows=[];samples=[]
    for epoch in range(1,81):
        loader=DataLoader(range(len(recs)),batch_size=bs,shuffle=True,generator=torch.Generator().manual_seed(42+epoch))
        ct,orig,ixh,extra=(hashlib.sha256() for _ in range(4))
        rates=[]; ng=ov=vp=slots=0; audit=[]
        for batch in loader:
            ixh.update(batch.numpy().astype("<i8",copy=False).tobytes()); rates.append(sch.apply());sch.global_step+=1
            identities=[];baselines=[];ex=[]
            for i in batch.tolist():
                r,p=recs[i],ps[i];ox,oy,x,y,L,tr=window(r,p,epoch,arm)
                w,h,W,H=dimensions(r,x,y,L);xy=crop_points(p,x,y,L)*(768./L)
                before=len(xy) if (x,y,L)==(ox,oy,768) else len(crop_points(p,ox,oy,768))
                num=len(xy);cols=(W+3)//4;rr=(H+3)//4;ij=(xy//4).astype(int)
                occ=np.bincount(ij[:,1]*cols+ij[:,0]);ng+=num;ov+=int(np.maximum(occ-cfg["slots"],0).sum())
                vp+=W*H;slots+=cfg["slots"]*cols*rr
                identities.append((i,x,y,L));baselines.append((i,ox,oy,768));ex.append((i,ox,oy,x,y,L,W,H,before,num,len(p),tr))
                audit.append((tr,int((x,y,L)!=(ox,oy,768)),before,num,num/max(w*h,1)*1e6,len(p),L,W*H,num/(num+32.),before*1e6/(min(768,r.image_width-ox)*min(768,r.image_height-oy))))
            for dig,values in ((ct,identities),(orig,baselines),(extra,ex)):dig.update(np.asarray(values,dtype="<i8").tobytes())
        row=dict(epoch=epoch,crop_size=768,crop_order_sha256=ct.hexdigest(),image_order_sha256=ixh.hexdigest(),
             learning_rates_sha256=json_digest(rates),valid_crop_pixels=vp,padding_pixels=len(recs)*768**2-vp,
             sampled_gt=ng,overflow_gt=ov,positive_slots=ng-ov,negative_slots=slots-(ng-ov))
        h=parent[epoch-1]
        if orig.hexdigest()!=h["crop_order_sha256"] or any(row[k]!=h[k] for k in ("image_order_sha256","learning_rates_sha256")) or (kind=="A" and row!=h):
            raise ValueError("R2 fails paired sequence in "+kind+" E"+str(epoch))
        b=np.asarray(audit)
        samples.append(dict(epoch=epoch,records=len(b),triggered=int(b[:,0].sum()),changed=int(b[:,1].sum()),changed_fraction=b[:,1].mean(),
            scales={str(v):int((b[:,6]==v).sum()) for v in (640,768,896)},original_crop_hash=orig.hexdigest(),actual_crop_hash=ct.hexdigest(),full_trace_sha256=extra.hexdigest(),
            p_before=quant(b[:,2]),p_after=quant(b[:,3]),original_density_per_valid_source_mpx=quant(b[:,9]),
            density_per_valid_source_mpx=quant(b[:,4]),full_image_counts=quant(b[:,5]),valid_canvas_pixels=quant(b[:,7]),dynamic_weights=quant(b[:,8])))
        rows.append(row)
    return dict(trace=rows,interventions=samples,no_intervention=not any(r["changed"] for r in samples))
