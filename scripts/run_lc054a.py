"""LC-054A production entry: explicit CPU freeze, idle-device inference, and archive.
There is no training, download, calibration, hidden split or submission entry point."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from loopcrowd.data import image_tile
from loopcrowd.inference import autocast
from loopcrowd.experiment import state_sha
from scripts.eval_lc039a import calculate,layout
from scripts.prepare_lc054a import (BASE,DEST,DS,CELLS,CAP,WARMUP,TRIG,SIZES,COMPARE,adaptive,bind_data,
    csvrows,git,history,load,need,prepare,ref,restore,write,writecsv)
from scripts.stats_lc054a import summarize, report

FIELDS=["dataset","arm","seed","id","protocol","source","trigger","width","height","original_gt","cleaned_gt","tile_size","tiles",
        "pixels","valid_pixels","padding_fraction","physical_tiles","physical_pixels","end_to_end_ms","mass_error",*COMPARE,
        "historical_prediction","historical_abs_count_error","historical_max_game_error","source_512_row"]
RES=["dataset","arm","seed","protocol","tile_size","execution","images","logical_tiles","physical_tiles","logical_pixels","physical_pixels","valid_pixels","padding_fraction","warmup_forwards","warmup_seconds","warmup_pixels","elapsed_seconds","median_ms","p95_ms","peak_allocated_bytes","peak_reserved_bytes","initial_free_bytes","cumulative_gpu_wall_s","complete"]
def open_table(p,fields):
    f=Path(p).open("x",newline="",encoding="utf-8",buffering=1)
    w=csv.DictWriter(f,fieldnames=fields,lineterminator="\n")
    w.writeheader();f.flush()
    return f,w

def idle():
    exe="/usr/lib/wsl/lib/nvidia-smi"
    stream=subprocess.check_output([exe,"--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
    need(not stream.strip(),"GPU has active compute PID(s): "+stream.strip())
    rows=subprocess.check_output([exe,"--query-gpu=name,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True).splitlines()
    need(len(rows)==1,"one GPU required")
    name,free,util=[x.strip() for x in rows[0].split(",")]
    need("3090" in name and int(free)>=12288,"idle RTX3090 with 12 GiB free required")
    return {"name":name,"free_MiB":int(free),"utilization_percent":int(util),"other_compute_processes":[]}

def infer_one(model, rec, size, device, budget, counts):
    key,ip,w,h,gt,points=rec
    torch.cuda.synchronize(); begin=time.perf_counter(); geom=layout(w,h,size)
    maps=np.empty((len(geom),size//4,size//4),dtype=np.float32);valid=0
    with Image.open(ip) as src,src.convert("RGB") as im:
        need(im.size==(w,h),"input binding changed "+key)
        for i,(box,_) in enumerate(geom):
            budget(); tile,dw,dh=image_tile(im,box[0],box[1],size);valid+=dw*dh
            need((dw,dh)==(box[2]-box[0],box[3]-box[1]),"native crop")
            with autocast(device,"bf16"):out=model(tile[None].to(device))
            counts["physical_tiles"]+=1
            need(set(out)=={"density"} and out["density"].shape==(1,1,size//4,size//4) and out["density"].dtype==torch.float32,"non-deployment output")
            m=out["density"][0,0].cpu().numpy(); need(np.isfinite(m).all() and (m>=0).all(),"nonfinite/negative density")
            maps[i]=m
    v=calculate(w,h,size,maps,points)
    torch.cuda.synchronize(); budget(); ms=1000*(time.perf_counter()-begin); pixels=len(geom)*size**2
    return dict(id=key,width=w,height=h,original_gt=gt,cleaned_gt=len(points),tile_size=size,tiles=len(geom),pixels=pixels,
                valid_pixels=valid,padding_fraction=1-valid/pixels,physical_tiles=len(geom),physical_pixels=pixels,end_to_end_ms=ms,**v)

def check_replay(row,h):
    need(all(row[k]==h[k] for k in ("width","height","original_gt","cleaned_gt","tiles")),"baseline ID metadata mismatch "+row["id"])
    err=abs(row["predicted"]-h["predicted"])
    need(np.isfinite(err) and err<=1e-4,f"historical 512 count disagreement {row['id']} current={row['predicted']:.14g} archived={h['predicted']:.14g} |delta|={err:.12g}")
    return err,max(abs(row[k]-h[k]) for k in COMPARE[1:])

def reuse(base):
    r=dict(base,protocol="adaptive",source="same_run_512_reused",physical_tiles=0,physical_pixels=0,end_to_end_ms="",source_512_row=f"{base['dataset']}/{base['arm']}/{base['seed']}/{base['id']}")
    need(not r["trigger"] and r["tile_size"]==512,"reused a triggered ID")
    need(all(r[k]==base[k] for k in (*COMPARE,"mass_error","tiles","width","height","original_gt","cleaned_gt","pixels","valid_pixels","padding_fraction")),"reuse not exact")
    return r

@torch.inference_mode()
def run(path):
    need(not path.exists(),"refusing duplicate/overwrite of run directory")
    frozen=load(DEST/"freeze.json"); need(frozen["status"]=="PASS_CPU_FREEZE","no completed CPU gate")
    need(git("branch","--show-current")=="codex/lc054a-adaptive-tiling","branch")
    git("merge-base","--is-ancestor",BASE,"HEAD")
    git("merge-base","--is-ancestor",frozen["implementation_commit"],"HEAD")
    need(not git("status","--porcelain","--untracked-files=no"),"tracked tree dirty")
    need(git("show","HEAD:reports/LC-054A/freeze.json")== (DEST/"freeze.json").read_text().strip(),"freeze not committed")
    need(all(ref(p)==e for p,e in frozen["source_file_hashes"].items()),"frozen script/test/protocol changed")
    need(torch.__version__==frozen["torch"] and torch.version.cuda==frozen["cuda_build"],"runtime build")
    data,assets=bind_data(); need(assets==frozen["datasets"],"image/label proof changed")
    hist=history(); models={}
    for c in CELLS:
        m,f=restore(*c);need(f==frozen["states"]["/".join(map(str,c))],"checkpoint proof changed");models[c]=m
    # CPU-only preparation above. Observer must also confirm scheduler idle. Do not initialize CUDA for an occupied GPU.
    snapshots=[]
    for i in range(3):
        snapshots.append(idle())
        if i<2:time.sleep(3)
    path.mkdir(parents=True,exist_ok=False)
    write(path/"binding.json",dict(revision=git("rev-parse","HEAD"),freeze=ref(DEST/"freeze.json"),scheduler_owner_released=True,idle_snapshots=snapshots,device="cuda:0",cap_seconds=CAP))
    start=time.perf_counter()
    def budget():need(time.perf_counter()-start<CAP,"total 5400 s GPU budget exhausted")
    base={}; img=rs=None
    try:
        device=torch.device("cuda:0")
        need(torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported() and "3090" in torch.cuda.get_device_name(0),"CUDA/bf16/device gate")
        free=torch.cuda.mem_get_info()[0];need(free>=12*2**30,"free VRAM changed")
        img,iw=open_table(path/"per_image.csv",FIELDS);rs,rw=open_table(path/"resources.csv",RES)
        for mode,size in [("native512",512),("adaptive",1024)]:
            if mode=="adaptive": need(len(base)==3988,"refusing adaptive forwards before all archived baseline replays matched")
            for c in CELLS:
                ds,a,seed=c;m=models[c];before=state_sha(m);budget()
                torch.cuda.empty_cache(); avail=torch.cuda.mem_get_info()[0]
                torch.cuda.reset_peak_memory_stats(device)
                cellstart=time.perf_counter(); wsec=0.0;cnt={"physical_tiles":0};done=[];clones=[];warm=0;ok=False
                try:
                    m.to(device);begin=time.perf_counter();dummy=torch.zeros(1,3,size,size,device=device)
                    for _ in range(WARMUP):
                        budget()
                        with autocast(device,"bf16"): y=m(dummy)["density"]
                        warm+=1;need(torch.isfinite(y).all(),"nonfinite warmup")
                    torch.cuda.synchronize();wsec=time.perf_counter()-begin;del dummy,y
                    for rec in data[ds]:
                        k=rec[0]; trigger=int(adaptive(rec[2],rec[3])==1024)
                        if mode=="adaptive" and not trigger:
                            rr=reuse(base[c,k]);iw.writerow(rr);clones.append(rr);continue
                        values=infer_one(m,rec,size,device,budget,cnt); prior=hist[c][k]
                        err=game=""
                        rr=dict(dataset=ds,arm=a,seed=seed,protocol=mode,source="measured",trigger=trigger,**values,
                                historical_prediction=prior["predicted"],historical_abs_count_error="",historical_max_game_error="",source_512_row="")
                        if mode=="native512":
                            try:err,game=check_replay(values,prior)
                            except ValueError:
                                write(path/"failed_replay.json",dict(dataset=ds,arm=a,seed=seed,id=k,measured=values,archive=prior));raise
                            rr.update(historical_abs_count_error=err,historical_max_game_error=game);base[c,k]=rr
                        else:rr["source_512_row"]=f"{ds}/{a}/{seed}/{k}"
                        iw.writerow(rr);done.append(rr)
                    torch.cuda.synchronize();budget();m.cpu();need(state_sha(m)==before,"deployment state changed during inference")
                    ok=True
                finally:
                    sec=time.perf_counter()-cellstart
                    for kind,subset in [("measured",done),("reuse",clones)]:
                        if not subset and kind=="reuse":continue
                        px=sum(r["pixels"] for r in subset);vp=sum(r["valid_pixels"] for r in subset)
                        timing=[r["end_to_end_ms"] for r in subset] if kind=="measured" else []
                        rw.writerow(dict(dataset=ds,arm=a,seed=seed,protocol=mode,tile_size=size if kind=="measured" else 512,execution=kind,images=len(subset),
                            logical_tiles=sum(r["tiles"] for r in subset),physical_tiles=cnt["physical_tiles"] if kind=="measured" else 0,
                            logical_pixels=px,physical_pixels=cnt["physical_tiles"]*size**2 if kind=="measured" else 0,
                            valid_pixels=vp,padding_fraction=1-vp/px if px else "",warmup_forwards=warm if kind=="measured" else 0,
                            warmup_seconds=wsec if kind=="measured" else 0,warmup_pixels=warm*size**2 if kind=="measured" else 0,
                            elapsed_seconds=sec if kind=="measured" else "",median_ms=np.median(timing) if timing else "",p95_ms=np.percentile(timing,95) if timing else "",
                            peak_allocated_bytes=torch.cuda.max_memory_allocated() if kind=="measured" else "",peak_reserved_bytes=torch.cuda.max_memory_reserved() if kind=="measured" else "",
                            initial_free_bytes=avail if kind=="measured" else "",cumulative_gpu_wall_s=time.perf_counter()-start,complete=int(ok)))
                    img.flush();rs.flush()
                print("PASS",mode,c,len(done),len(clones),round(time.perf_counter()-start,1),flush=True)
        budget()
        write(path/"status.json",{"status":"COMPLETED","cumulative_gpu_wall_s":time.perf_counter()-start})
    except BaseException as e:
        write(path/"status.json",dict(status="BLOCKED",cause=repr(e),cumulative_gpu_wall_s=time.perf_counter()-start))
        raise
    finally:
        if img:img.close()
        if rs:rs.close()

def archive(path):
    import shutil
    status=load(path/"status.json");need(status["status"]=="COMPLETED","blocked/partial results cannot pass the technical gate")
    rows=csvrows(path/"per_image.csv");rsc=csvrows(path/"resources.csv")
    need(len([r for r in rows if r["source"]=="same_run_512_reused"])==988 and len([r for r in rows if r["tile_size"]=="1024" and r["source"]=="measured"])==3000,"real/reused count")
    need(sum(int(r["warmup_forwards"]) for r in rsc)==28*WARMUP and status["cumulative_gpu_wall_s"]<=CAP,"resources")
    for f in ("per_image.csv","resources.csv"):shutil.copyfile(path/f,DEST/f)
    info,metrics=summarize(rows,DEST);report(DEST,info,metrics)
    gates=csvrows(DEST/"gates.csv");gates.insert(0,dict(family="technical",dataset="all",criterion="3988 matched native512, 3000 actual 1024, 988 same-pass exact copies; frozen prereqs and budgets",value=1,threshold=1,operator="==",passed=True,note="separate from scientific screen"));writecsv(DEST/"gates.csv",gates)
    pack=dict(status="READY_FOR_REVIEW",issue=165,binding=load(path/"binding.json"),gpu_accounting=status,scientific=info,
        files={p.name:ref(p) for p in sorted(DEST.iterdir()) if p.is_file() and p.name!="evidence.json"})
    write(DEST/"evidence.json",pack)

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("step",choices=("freeze","run","archive"))
    parser.add_argument("--run-dir",type=Path);args=parser.parse_args();torch.set_num_threads(2)
    if args.step=="freeze":write(DEST/"freeze.json",prepare())
    else:
        need(args.run_dir and args.run_dir.is_absolute(),"explicit absolute scratch directory required")
        (run if args.step=="run" else archive)(args.run_dir)
if __name__=="__main__":main()
