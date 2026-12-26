"""Serial sealed-only deployment inference; unchanged LC-054A integration and exact 512 reuse."""
from pathlib import Path
import os,time
import torch
import numpy as np
from scripts.prepare_lc054a import ref,load,need,write,DS,SIZES,TRIG,adaptive,bind_data,WARMUP,COMPARE
from scripts.run_lc054a import infer_one,reuse,open_table
from scripts.eval_lc028a import deploy,POINT_KEYS
from loopcrowd.experiment import state_sha
from loopcrowd.inference import autocast
from scripts.run_lc007h_e40 import reconstruct
from scripts.prepare_lc056a import newplan,training_cell,ROOT,STEPS,manifest,FREEZE
FIELDS=["dataset","arm","seed","id","protocol","source","trigger","width","height","original_gt","cleaned_gt","tile_size","tiles","pixels","valid_pixels","padding_fraction","physical_tiles","physical_pixels","end_to_end_ms","mass_error",*COMPARE,"source_512_row"]
RES=["dataset","arm","protocol","execution","tile_size","images","logical_tiles","physical_tiles","logical_pixels","physical_pixels","warmup_forwards","warmup_seconds","warmup_pixels","elapsed_seconds","median_ms","p95_ms","peak_allocated_bytes","peak_reserved_bytes","initial_free_bytes","complete"]
def cache_eval(root,frozen):
    data,proof=bind_data();need(proof==frozen["evaluation"],"validated geometry/labels disagree")
    refs={}
    for ds,rr in data.items():
        p=root/("private-"+ds+".npz");offs=np.cumsum([0]+[len(z[5]) for z in rr],dtype=np.int64)
        tmp=p.with_name(p.name+".tmp")
        with tmp.open("wb") as fp:np.savez_compressed(fp,ids=[r[0] for r in rr],paths=[str(r[1]) for r in rr],
            meta=np.asarray([r[2:5] for r in rr],dtype=np.int64),offs=offs,points=np.concatenate([r[5] for r in rr],axis=0))
        os.replace(tmp,p);refs[ds]=ref(p)
    return refs
def read_cache(root,ds):
    p=root/("private-"+ds+".npz");need(ref(p)==load(root/"admission.json")["private_cohort_refs"][ds],"private cohort hash")
    with np.load(p,allow_pickle=False) as z:
        keys=z["ids"];paths=z["paths"];meta=z["meta"];offs=z["offs"];pts=z["points"]
        need(len(keys)==SIZES[ds] and len(set(keys))==len(keys) and offs[-1]==len(pts),"invalid bound inputs")
        return [(str(i),Path(str(path)),int(w),int(h),int(n),pts[offs[j]:offs[j+1]]) for j,(i,path,(w,h,n)) in enumerate(zip(keys,paths,meta,strict=True))]
def deployed(ds,arm):
    run=ROOT/(ds+"_"+arm);seal=load(run/"training"/"sealed.json")[arm];p=newplan(ds,arm)
    ep=dict(epoch=80,ema_step=80*STEPS[ds]);m=dict(path=seal["checkpoint_path"],config_sha256=p["config_sha256"],**seal["checkpoint"],**ep)
    joint,_=reconstruct(m,p["config"],training_cell(ds,arm)["derived_manifest"]["sha256"],seal["training_commit"],ep,require_validation=False)
    need(state_sha(joint)==seal["model_state_sha256"],"joint EMA plus live BN restore")
    model=deploy(joint,p["deployment_config"]);n=sum(v.numel() for v in model.parameters())
    need(n==1637505 and sum(v.numel() for v in joint.parameters())==1639451 and set(joint.state_dict())-set(model.state_dict())==POINT_KEYS,"strict deployment")
    return model,dict(checkpoint=seal["checkpoint"],epoch=80,ema_step=ep["ema_step"],training_commit=seal["training_commit"],
        joint=state_sha(joint),deployment=state_sha(model),removed=sorted(POINT_KEYS),parameters=n,config_sha256=p["config_sha256"])
@torch.inference_mode()
def evaluate(ds,arm,deadline):
    def budget():
        if time.monotonic()>=deadline:raise TimeoutError("LC056 group GPU deadline")
    bundle=load(ROOT/("sha_training_sealed.json" if ds=="SHA" else "all_training_sealed.json"));key=ds+"/"+arm
    need(bundle["complete_training_dispositions"]==(4 if ds=="SHA" else 12) and key in bundle["successful_seals"],"missing pre-registered domain barrier")
    model,facts=deployed(ds,arm);need(facts==bundle["successful_seals"][key],"sealed deployment changed")
    dd=read_cache(ROOT,ds);folder=ROOT/(ds+"_"+arm)
    ip,iw=open_table(folder/"per_image.csv",FIELDS);rp,rw=open_table(folder/"eval-resources.csv",RES)
    device=torch.device("cuda:0")
    need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and "3090" in torch.cuda.get_device_name(0),"CUDA admission")
    base={};m=0;cl=0
    try:
        for mode,size in (("native512",512),("adaptive",1024)):
            budget();torch.cuda.empty_cache();before=int(torch.cuda.mem_get_info()[0]);need(before>=12*2**30,"12 GiB gate")
            torch.cuda.reset_peak_memory_stats(device)
            start=time.monotonic();cw=0;warm_seconds=0.;c={"physical_tiles":0};done=[];clones=[];ok=False
            try:
                model.to(device);t0=time.monotonic();x=torch.zeros(1,3,size,size,device=device)
                for _ in range(WARMUP):
                    budget()
                    with autocast(device,"bf16"):y=model(x)["density"]
                    cw+=1;need(torch.isfinite(y).all(),"nonfinite warmup")
                torch.cuda.synchronize();warm_seconds=time.monotonic()-t0;del x,y
                for rec in dd:
                    i,_,w,h,gt,pts=rec;trigger=int(adaptive(w,h)==1024)
                    if mode=="adaptive" and not trigger:
                        row=reuse(base[i]);iw.writerow(row);clones.append(row);cl+=1;continue
                    vals=infer_one(model,rec,size,device,budget,c)
                    need((vals["width"],vals["height"],vals["original_gt"],vals["cleaned_gt"])==(w,h,gt,len(pts)) and vals["mass_error"]<=1e-9+1e-12*vals["predicted"],"mass/native ID")
                    row=dict(dataset=ds,arm=arm,seed=42,protocol=mode,source="measured",trigger=trigger,**vals,source_512_row="" if mode=="native512" else f"{ds}/{arm}/42/{i}")
                    if mode=="native512":need(i not in base,"duplicate inference ID");base[i]=row
                    else:m+=1
                    done.append(row);iw.writerow(row)
                torch.cuda.synchronize();budget();model.cpu();need(state_sha(model)==facts["deployment"],"mutated deployment");ok=True
            finally:
                used=time.monotonic()-start
                for kind,subset in (("measured",done),("reuse",clones)):
                    if kind=="reuse" and not subset:continue
                    actual=kind=="measured";times=[r["end_to_end_ms"] for r in subset] if actual else []
                    rw.writerow(dict(dataset=ds,arm=arm,protocol=mode,execution=kind,tile_size=size if actual else 512,images=len(subset),
                        logical_tiles=sum(r["tiles"] for r in subset),physical_tiles=c["physical_tiles"] if actual else 0,
                        logical_pixels=sum(r["pixels"] for r in subset),physical_pixels=c["physical_tiles"]*size**2 if actual else 0,
                        warmup_forwards=cw if actual else 0,warmup_seconds=warm_seconds if actual else 0,warmup_pixels=cw*size**2 if actual else 0,
                        elapsed_seconds=used if actual else "",median_ms=np.median(times) if times else "",p95_ms=np.percentile(times,95) if times else "",
                        peak_allocated_bytes=torch.cuda.max_memory_allocated() if actual else "",peak_reserved_bytes=torch.cuda.max_memory_reserved() if actual else "",
                        initial_free_bytes=before if actual else "",complete=int(ok)))
                ip.flush();rp.flush()
        need((len(base),m,cl)==(SIZES[ds],TRIG[ds],SIZES[ds]-TRIG[ds]),"route counts")
    finally:ip.close();rp.close()
    write(folder/"eval-complete.json",dict(native512=len(base),actual1024=m,reuse=cl,per_image=ref(folder/"per_image.csv"),resources=ref(folder/"eval-resources.csv"),deployment=facts["deployment"]))
