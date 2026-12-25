"""Read-only nvidia-smi telemetry during actual scheduled work. No clock/power/fan/control commands."""
import csv,datetime as dt,subprocess,time
from pathlib import Path
import numpy as np
SMI="/usr/lib/wsl/lib/nvidia-smi"
BASIC=("temperature.gpu","utilization.gpu","memory.used","power.draw","power.limit","fan.speed","pstate","clocks.current.graphics","clocks.current.memory")
REASONS=("hw_slowdown","hw_thermal_slowdown","sw_thermal_slowdown","hw_power_brake_slowdown","sw_power_cap")
def choose(helptext):
    fields=list(BASIC);names=list(BASIC)
    if '"temperature.memory"' in helptext:fields.append("temperature.memory");names.append("memory_temperature")
    for k in REASONS:
        keys=[prefix+k for prefix in ("clocks_event_reasons.","clocks_throttle_reasons.")]
        value=next((x for x in keys if '"'+x+'"' in helptext),None)
        if value:fields.append(value);names.append(k)
    return fields,names
class Sampler:
    def __init__(self,path):
        self.p=Path(path);self.started=time.monotonic()
        try:h=subprocess.check_output([SMI,"--help-query-gpu"],text=True,timeout=5,stderr=subprocess.DEVNULL)
        except (OSError,subprocess.SubprocessError):h=""
        self.fields,self.names=choose(h)
        self.f=self.p.open("x",encoding="utf-8",newline="",buffering=1)
        self.w=csv.DictWriter(self.f,fieldnames=["utc","elapsed_s","available",*BASIC,"memory_temperature",*REASONS],lineterminator="\n");self.w.writeheader()
    def sample(self):
        row=dict(utc=dt.datetime.now(dt.timezone.utc).isoformat(),elapsed_s=round(time.monotonic()-self.started,3),available=0)
        for fields,names in ((self.fields,self.names),(BASIC,BASIC)):
            try:
                q=subprocess.check_output([SMI,"--query-gpu="+",".join(fields),"--format=csv,noheader,nounits"],text=True,timeout=3,stderr=subprocess.DEVNULL).strip()
                values=next(csv.reader([q],skipinitialspace=True))
                if len(values)==len(names):
                    row.update(zip(names,values));row["available"]=1;break
            except (OSError,ValueError,subprocess.SubprocessError):pass
        self.w.writerow(row);self.f.flush()
    def close(self):self.f.close()
def summary(rows):
    def vals(k):
        a=[]
        for r in rows:
            try:x=float(r.get(k,""))
            except (ValueError,TypeError):continue
            if np.isfinite(x):a.append(x)
        return np.asarray(a)
    def maximum(k):
        x=vals(k);return float(x.max()) if len(x) else ""
    def mean(k):
        x=vals(k);return float(x.mean()) if len(x) else ""
    def count(k):
        v=[str(r.get(k,"")).strip().lower() for r in rows]
        ok=[s for s in v if s in ("active","not active","yes","no","enabled","disabled","1","0")]
        return sum(s in ("active","yes","enabled","1") for s in ok) if ok else ""
    return dict(samples=len(rows),valid_samples=sum(str(r.get("available"))=="1" for r in rows),
        gpu_peak_C=maximum("temperature.gpu"),memory_junction_peak_C=maximum("memory_temperature"),mean_gpu_pct=mean("utilization.gpu"),
        peak_watts=maximum("power.draw"),mean_watts=mean("power.draw"),reported_limit_W=maximum("power.limit"),
        max_fan_pct=maximum("fan.speed"),max_graphics_MHz=maximum("clocks.current.graphics"),max_memory_MHz=maximum("clocks.current.memory"),
        **{k+"_samples":count(k) for k in REASONS})
