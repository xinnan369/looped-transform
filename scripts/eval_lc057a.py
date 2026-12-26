"""LC-054/056 compatible sealed E80 evaluation; the entire 15-cell train stage closes first."""
import torch,time,numpy as np
from loopcrowd.inference import autocast
from loopcrowd.experiment import state_sha
from scripts.prepare_lc054a import ref,load,need,write,SIZES,TRIG,adaptive,WARMUP,COMPARE
from scripts.eval_lc056a import FIELDS,RES,read_cache
from scripts.run_lc054a import infer_one,reuse,open_table
from scripts.eval_lc028a import deploy,POINT_KEYS
from scripts.run_lc007h_e40 import reconstruct
from scripts.prepare_lc057a import plan,get_cell,case,key,D,STEPS,ROOT
def deployed(ds,arm,seed):
    run=case(ds,arm,seed);seal=load(run/"training"/"sealed.json")[arm];p=plan(ds,arm,seed)
    ep=dict(epoch=80,ema_step=80*STEPS[ds]);m=dict(path=seal["checkpoint_path"],config_sha256=p["config_sha256"],**seal["checkpoint"],**ep)
    joint,_=reconstruct(m,p["config"],get_cell(ds,arm,seed)["derived_manifest"]["sha256"],seal["training_commit"],ep,require_validation=False)
    need(state_sha(joint)==seal["model_state_sha256"],"joint EMA plus live BN restore")
    model=deploy(joint,p["deployment_config"]);n=sum(v.numel() for v in model.parameters())
    need((n,sum(v.numel() for v in joint.parameters()))==((1637505,1639451) if arm==D else (2969793,2971739)) and set(joint.state_dict())-set(model.state_dict())==POINT_KEYS,"strict deployment")
    return model,dict(checkpoint=seal["checkpoint"],epoch=80,ema_step=ep["ema_step"],training_commit=seal["training_commit"],
        joint=state_sha(joint),deployment=state_sha(model),removed=sorted(POINT_KEYS),parameters=n,config_sha256=p["config_sha256"])
@torch.inference_mode()
def evaluate(ds,arm,seed,deadline):
    def budget():
        if time.monotonic()>=deadline:raise TimeoutError("LC057 group GPU deadline")
    bundle=load(ROOT/"all_training_sealed.json");k=key(ds,arm,seed)
    need(bundle["complete_training_dispositions"]==15 and k in bundle["successful_seals"],"missing pre-registered domain barrier")
    model,facts=deployed(ds,arm,seed);need(facts==bundle["successful_seals"][k],"sealed deployment changed")
    dd=read_cache(ROOT,ds);folder=case(ds,arm,seed)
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
                    row=dict(dataset=ds,arm=arm,seed=seed,protocol=mode,source="measured",trigger=trigger,**vals,source_512_row="" if mode=="native512" else f"{ds}/{arm}/{seed}/{i}")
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
