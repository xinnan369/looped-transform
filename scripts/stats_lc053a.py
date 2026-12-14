"""Descriptive seed-level analysis. Image intervals condition on each fixed fit."""
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path

import numpy as np
from scripts.prepare_lc053a import aligned, aggregate, METRICS, rows
from scripts.run_lc038a import GROUPS
from scripts.stats_lc047a import samples


def summarize(frozen,fresh):
    out=defaultdict(list)
    seeds=frozen["analysis"]["seeds"]
    for tag,new in fresh.items():
        f=frozen["datasets"][tag]
        data=aligned(tag,f["density_tertiles"],new)
        assert len(data)==12
        for k,images in data.items():
            for r in images:
                out["per_image"].append(dict(dataset=tag,arm=k[:-2],seed=k[-2:],**r))
        for group in (*GROUPS,"low","mid","high"):
            values={}
            for k,images in data.items():
                sub=[r for r in images if group in ("all",r["density"],r["band"])]
                values[k]=aggregate(sub,len(images))
                out["seed_metrics" if group=="all" else "strata"].append(dict(dataset=tag,group=group,
                    arm=k[:-2],seed=k[-2:],source="new" if k in new else "historical",**values[k]))
            if not sub:
                continue
            for metric in METRICS:
                if values["BJ42"][metric] is None:
                    continue
                series={a:[values[a+str(seed)][metric] for seed in seeds] for a in ("BJ-P","UJ-P","BJ","UJ")}
                for contrast in frozen["analysis"]["effects"]:
                    if contrast=="interaction":
                        left,right="BJ-P minus BJ","UJ-P minus UJ"
                    else:
                        left,right=contrast.split(" minus ")
                    v=[x-y for x,y in zip(series[left],series[right],strict=True)]
                    series[contrast]=v
                    for seed,delta in zip(seeds,v,strict=True):
                        out["paired_seed_deltas"].append(dict(dataset=tag,group=group,metric=metric,
                            contrast=contrast,seed=seed,delta=delta))
                    out["factorial_effects"].append(dict(dataset=tag,group=group,metric=metric,
                        contrast=contrast,seed42=v[0],seed43=v[1],seed44=v[2],mean=mean(v),sample_sd=stdev(v),
                        negative=sum(x<0 for x in v),ties=v.count(0),positive=sum(x>0 for x in v)))
                for a,v in series.items():
                    assert np.isfinite(v).all()
                    out["seed_summary"].append(dict(dataset=tag,group=group,metric=metric,series=a,
                        seeds=3,mean=mean(v),sample_sd=stdev(v),negative=sum(x<0 for x in v) if a in frozen["analysis"]["effects"] else None,
                        ties=v.count(0) if a in frozen["analysis"]["effects"] else None,positive=sum(x>0 for x in v) if a in frozen["analysis"]["effects"] else None))
                if group=="all" and metric in f["gates"]:
                    limit=mean(series["UJ-P"])
                    assert abs(mean(series["BJ-P"])-f["gates"][metric])<1e-10
                    value=mean(series["BJ-P"])
                    op=frozen["analysis"]["primary"][metric]
                    d=series["BJ-P minus UJ-P"]
                    out["gates"].append(dict(dataset=tag,metric=metric,mean=value,operator=op,limit=limit,
                        passed=value<limit if op=="<" else value<=limit,delta=mean(d),sample_sd=stdev(d),wins=sum(x<0 for x in d)))
            if group!="all":
                continue
            idx=np.random.default_rng(2000).integers(len(sub),size=(2000,len(sub)))
            for seed in seeds:
                a,b=(samples(data[k+str(seed)],idx) for k in ("BJ-P","UJ-P"))
                for metric in METRICS:
                    lo,hi=np.quantile(a[metric]-b[metric],[.025,.975])
                    out["paired_bootstrap"].append(dict(dataset=tag,seed=seed,metric=metric,low=lo,high=hi,draws=2000))
    assert len(out["gates"])==6 and len(out["per_image"])==5976 and len(out["seed_metrics"])==24
    return out


def report(out,dest,resources):
    summary={(r["dataset"],r["series"],r["metric"]):r for r in out["seed_summary"] if r["group"]=="all"}
    paper=["# ShanghaiTech · mean ± sample SD across seeds 42, 43 and 44","",
           "BJ and UJ use fixed weights. BJ-P and UJ-P use the progressive schedule. B shares a core across four calls and U uses four independent cores.",""]
    for keys in (("mae","rmse","nae","bias"),("game0","game1","game2","game3")):
        paper+=["| Dataset | Model | "+" | ".join(k.upper() for k in keys)+" |","|---|---|---:|---:|---:|---:|"]
        for tag in ("SHA","SHB"):
            for a in ("BJ-P","UJ-P","BJ","UJ"):
                cells=[]
                for k in keys:
                    r=summary[tag,a,k]
                    cells.append(f"{r['mean']:.5f} ± {r['sample_sd']:.5f}")
                paper.append(f"| {tag} | {a} | "+" | ".join(cells)+" |")
        paper.append("")
    limits=["# Interpretation limits","",
            "Previously observed official cohorts provide development evidence only. Three paired seeds support descriptive comparisons. "
            "Image bootstrap percentiles condition on each fitted seed and cannot quantify training variability. "
            "No empty-scene claim. Interactions are descriptive. No statistical significance, universal superiority or equal-parameter claim. "
            "The LC-049A STOP and all prior negative screens remain in force. V8 unchanged. No follow-up run."]
    lines=["# LC-053A · READY_FOR_REVIEW","","## BJ-P minus UJ-P","",
           "| Dataset | Metric | Paired mean ± SD | Wins | Mean gate |","|---|---|---:|---:|---|"]
    for r in out["gates"]:
        lines.append(f"| {r['dataset']} | {r['metric']} | {r['delta']:+.5f} ± {r['sample_sd']:.5f} | {r['wins']}/3 | {'PASS' if r['passed'] else 'FAIL'} |")
    lines+=["","Negative error differences favor BJ-P. All seeds contribute equally. "
            "Deployment retains 1,637,505 parameters, 44.86131% fewer than UJ at 2,969,793. Both use 40,364,195,840 nominal dense FLOPs at 512.",""]
    wins=sum(r["passed"] for r in out["gates"])
    lines+= [f"Passed {wins}/6 mean gates against UJ-P. Joint outcome {'PASS' if wins==6 else 'FAIL'}.",
             "","## Factorial effects · mean ± sample SD","","Interaction is (BJ-P − BJ) − (UJ-P − UJ).",
             "","| Dataset | Contrast | Metric | Mean ± SD | Negative / tied / positive |",
             "|---|---|---|---:|---:|"]
    for r in out["factorial_effects"]:
        if r["group"]=="all" and r["metric"] in ("mae","rmse","game3"):
            lines.append(f"| {r['dataset']} | {r['contrast']} | {r['metric']} | {r['mean']:+.5f} ± {r['sample_sd']:.5f} | {r['negative']} / {r['ties']} / {r['positive']} |")
    lines+=["","## Measured cost across three seeds","",
            "Storage counts FP32 parameter bytes only, excluding buffers and optimizer state. BJ-P uses 6,550,020 bytes and UJ-P uses 11,879,172. Equal nominal FLOPs do not guarantee equal latency.",
            "","| Domain | Model | Mean training s | Mean sweep ms/image | Max train reserved MiB | Max eval reserved MiB |",
            "|---|---|---:|---:|---:|---:|"]
    for tag in ("SHA","SHB"):
        for arm in ("BJ-P","UJ-P"):
            train,ev=([r for r in resources if r["dataset"]==tag and r["arm"].startswith(arm) and r["stage"]==stage] for stage in ("training","evaluation"))
            assert len(train)==len(ev)==3
            lines.append(f"| {tag} | {arm} | {mean(r['seconds'] for r in train):.2f} | {mean(r['ms_per_image'] for r in ev):.2f} | {max(r['reserved'] for r in train)/2**20:.1f} | {max(r['reserved'] for r in ev)/2**20:.1f} |")
    lines+=["","Historical NWPU public validation seed 42 MAE was 100.03553 for BJ-P versus 85.85895 for UJ-P.",
            "","NWPU public validation remains unfavorable on all three errors. No new NWPU evaluation.",
            "","[Training](training.md) · [Seed metrics](seed_metrics.csv) · [Seed differences](paired_seed_deltas.csv) · [Strata](strata.csv)",""]
    (dest/"paper_tables.md").write_text("\n".join(paper))
    (dest/"limitations.md").write_text("\n".join(limits)+"\n")
    return "\n".join(lines+paper+limits)+"\n"
