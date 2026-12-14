"""Descriptive seed-level analysis. Image intervals condition on each fixed fit."""
from collections import defaultdict
from statistics import mean, stdev
from pathlib import Path

import numpy as np
from scripts.prepare_lc052a import aligned, aggregate, METRICS, rows
from scripts.run_lc038a import GROUPS
from scripts.stats_lc047a import samples


def summarize(frozen,fresh):
    out=defaultdict(list)
    seeds=frozen["analysis"]["seeds"]
    for tag,new in fresh.items():
        f=frozen["datasets"][tag]
        data=aligned(tag,f["density_tertiles"],new)
        assert len(data)==10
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
                series={a:[values[a+str(seed)][metric] for seed in seeds] for a in ("BJ-P","BJ","UJ")}
                for control in ("BJ","UJ"):
                    contrast="BJ-P minus "+control
                    series[contrast]=[x-y for x,y in zip(series["BJ-P"],series[control],strict=True)]
                    for seed,delta in zip(seeds,series[contrast],strict=True):
                        out["paired_seed_deltas"].append(dict(dataset=tag,group=group,metric=metric,
                            contrast=contrast,seed=seed,delta=delta))
                for a,v in series.items():
                    assert np.isfinite(v).all()
                    out["seed_summary"].append(dict(dataset=tag,group=group,metric=metric,series=a,
                        seeds=3,mean=mean(v),sample_sd=stdev(v),negative=sum(x<0 for x in v) if "minus" in a else None,
                        ties=v.count(0) if "minus" in a else None,positive=sum(x>0 for x in v) if "minus" in a else None))
                if group=="all" and metric in f["gates"]:
                    limit=f["gates"][metric]
                    assert abs(mean(series["BJ"])-limit)<1e-10
                    value=mean(series["BJ-P"])
                    op=frozen["analysis"]["primary"][metric]
                    d=series["BJ-P minus BJ"]
                    out["gates"].append(dict(dataset=tag,metric=metric,mean=value,operator=op,limit=limit,
                        passed=value<limit if op=="<" else value<=limit,delta=mean(d),sample_sd=stdev(d),wins=sum(x<0 for x in d)))
            if group!="all":
                continue
            idx=np.random.default_rng(2000).integers(len(sub),size=(2000,len(sub)))
            for seed in seeds:
                a,b=(samples(data[k+str(seed)],idx) for k in ("BJ-P","BJ"))
                for metric in METRICS:
                    lo,hi=np.quantile(a[metric]-b[metric],[.025,.975])
                    out["paired_bootstrap"].append(dict(dataset=tag,seed=seed,metric=metric,low=lo,high=hi,draws=2000))
    assert len(out["gates"])==6 and len(out["per_image"])==4980 and len(out["seed_metrics"])==20
    return out


def report(out,dest):
    summary={(r["dataset"],r["series"],r["metric"]):r for r in out["seed_summary"] if r["group"]=="all"}
    paper=["# ShanghaiTech · mean ± sample SD across seeds 42, 43 and 44","",
           "BJ-P uses progressive auxiliary weighting. BJ and UJ use fixed weights. UJ is the historical unshared control.",""]
    for keys in (("mae","rmse","nae","bias"),("game0","game1","game2","game3")):
        paper+=["| Dataset | Model | "+" | ".join(k.upper() for k in keys)+" |","|---|---|---:|---:|---:|---:|"]
        for tag in ("SHA","SHB"):
            for a in ("BJ-P","BJ","UJ"):
                cells=[]
                for k in keys:
                    r=summary[tag,a,k]
                    cells.append(f"{r['mean']:.5f} ± {r['sample_sd']:.5f}")
                paper.append(f"| {tag} | {a} | "+" | ".join(cells)+" |")
        paper.append("")
    limits=["# Interpretation limits","",
            "Previously observed official cohorts provide development evidence only. Three paired seeds support descriptive comparisons. "
            "Image bootstrap percentiles condition on each fitted seed and cannot quantify training variability. "
            "No empty-scene claim. UJ-P has only seed 42, so there is no multi-seed progressive sharing comparison. "
            "The LC-049A STOP and all prior negative screens remain in force. V8 unchanged. No follow-up run."]
    lines=["# LC-052A · READY_FOR_REVIEW","","## BJ-P minus BJ","",
           "| Dataset | Metric | Paired mean ± SD | Wins | Mean gate |","|---|---|---:|---:|---|"]
    for r in out["gates"]:
        lines.append(f"| {r['dataset']} | {r['metric']} | {r['delta']:+.5f} ± {r['sample_sd']:.5f} | {r['wins']}/3 | {'PASS' if r['passed'] else 'FAIL'} |")
    lines+=["","Negative error differences favor BJ-P. All seeds contribute equally. "
            "Deployment retains 1,637,505 parameters, 44.86131% fewer than UJ at 2,969,793. Both use 40,364,195,840 nominal dense FLOPs at 512.",""]
    for tag,limit in (("SHA",70),("SHB",10)):
        v=summary[tag,"BJ-P","mae"]["mean"]
        lines.append(f"- {tag} mean MAE {v:.5f} below {limit} · {v<limit}")
    lines+=["","## Historical seed 42 · BJ-P minus UJ-P",""]
    for tag in ("SHA","SHB","NWPU"):
        records=out["seed_metrics"] if tag!="NWPU" else rows(Path("reports/LC-047A/metrics.csv"))
        pair={r["arm"]:r for r in records if r["dataset"]==tag and int(r["seed"])==42 and r["group"]=="all"}
        lines.append("- "+tag+" · "+", ".join(k+" "+repr(float(pair["BJ-P"][k])-float(pair["UJ-P"][k])) for k in ("mae","rmse","game3")))
    lines+=["","NWPU public validation remains unfavorable on all three errors. No new NWPU evaluation.",
            "","[Training](training.md) · [Seed metrics](seed_metrics.csv) · [Seed differences](paired_seed_deltas.csv) · [Strata](strata.csv)",""]
    (dest/"paper_tables.md").write_text("\n".join(paper))
    (dest/"limitations.md").write_text("\n".join(limits)+"\n")
    return "\n".join(lines+paper+limits)+"\n"
