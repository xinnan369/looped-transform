"""Matched final SHA/s43 single-tile LF037 protocol. No test images for the bench."""
import time,platform,numpy as np,torch
from scripts.prepare_lc054a import need,write,writecsv,ref,load
from scripts.prepare_lc057a import ROOT,D,U,key
from scripts.eval_lc057a import deployed
from scripts.profile import forward_costs
from loopcrowd.inference import autocast
from loopcrowd.experiment import state_sha
@torch.inference_mode()
def profile(out,deadline):
    closure=load(ROOT/'all_training_sealed.json');need(closure['complete_training_dispositions']==15,'all-train barrier')
    models={}
    x=torch.rand(1,3,512,512,generator=torch.Generator().manual_seed(2000))
    for a in (D,U):
        m,proof=deployed('SHA',a,43);need(proof==closure['successful_seals'][key('SHA',a,43)],'changed model')
        cost=forward_costs(m,x)['dense_flops'];need(cost==40364195840,'different dense FLOPs semantics')
        models[a]=(m,cost,proof['deployment'])
    device=torch.device('cuda:0');x=x.to(device);vals=[];runs=[]
    def check():
        if time.monotonic()>=deadline:raise TimeoutError('efficiency GPU deadline')
    for pi,precision in enumerate(('bf16','fp32')):
        for repeat in range(3):
            order=(D,U) if (pi+repeat)%2==0 else (U,D)
            for a in order:
                check();torch.cuda.empty_cache();need(torch.cuda.mem_get_info()[0]>=12*2**30,'headroom')
                m,cost,sha=models[a];m.to(device);torch.cuda.reset_peak_memory_stats(device)
                def call():
                    with autocast(device,precision):return m(x)['density']
                for _ in range(20):check();y=call()
                need(bool(torch.isfinite(y).all()),'nonfinite warmup');torch.cuda.synchronize(device)
                events=[(torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)) for _ in range(100)]
                for t0,t1 in events:check();t0.record();y=call();t1.record()
                torch.cuda.synchronize(device);check();need(bool(torch.isfinite(y).all()),'nonfinite timing')
                v=[t0.elapsed_time(t1) for t0,t1 in events];need(np.all(np.asarray(v)>0),'invalid timing')
                n=sum(p.numel() for p in m.parameters());allocated=torch.cuda.max_memory_allocated(device);reserved=torch.cuda.max_memory_reserved(device)
                vals.extend(dict(arm=a,seed=43,precision=precision,repeat=repeat+1,index=i+1,ms=t) for i,t in enumerate(v))
                runs.append(dict(arm=a,precision=precision,repeat=repeat+1,seed=43,parameters=n,fp32_parameter_bytes=4*n,dense_flops=cost,
                    median_ms=float(np.median(v)),p95_ms=float(np.quantile(v,.95)),tiles_per_s=100000/float(np.sum(v)),peak_allocated_bytes=allocated,peak_reserved_bytes=reserved,warmup=20,timed=100))
                del y;m.cpu();need(state_sha(m)==sha,'deploy state changed')
    writecsv(out/'measurements.csv',vals);writecsv(out/'repeats.csv',runs)
    write(out/'profile-complete.json',dict(device=torch.cuda.get_device_name(),platform=platform.platform(),torch=torch.__version__,cuda_build=torch.version.cuda,weights='numel of parameters x 4 bytes; excludes buffers and serializer overhead',memory='absolute CUDA max allocation/reservation of this process after model admission',measurement=ref(out/'measurements.csv'),repeats=ref(out/'repeats.csv'),warmups=240,measured=1200,cohort='fixed SHA seed 43; synthetic 512x512 B1 tile, not whole-image or data loading'))
