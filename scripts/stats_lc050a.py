"""Six paired contrasts, including subgroup contributions to overall MAE."""
from collections import defaultdict
import numpy as np

from scripts.eval_lc032a import aggregate
from scripts.run_lc038a import GROUPS
from scripts.stats_lc047a import panels, samples
from scripts.prepare_lc050a import ARMS, DATASETS, controls

PAIRS={"L3 - "+k:{ARMS[0]:1,k:-1} for k in ("BJ-P","BJ-P-B","BJ-P-W","BJ-P-BW","BD","UJ-P")}


def stats(tag,data,output,plans):
    base=data["BJ"]
    pairs=PAIRS
    groups={g:[i for i,r in enumerate(base) if g in ("all",r["density"],r["band"])] for g in (*GROUPS,"low","mid","high")}
    for a,records in data.items():
        for x in records:
            err=x["predicted"]-x["original_gt"]
            output["per_image"].append(dict(dataset=tag,arm=a,**x,error=err,absolute=abs(err),squared=err**2))
    for label,c in pairs.items():
        for i,r in enumerate(base):
            delta=dict(dataset=tag,contrast=label,image_id=r["image_id"])
            for k in ("predicted","absolute","squared","game0","game1","game2","game3"):
                def value(x):
                    if k in ("absolute","squared"):
                        return abs(x["predicted"]-r["original_gt"])**(1 if k=="absolute" else 2)
                    return x[k]
                delta[k]=sum(w*value(data[a][i]) for a,w in c.items())
            output["paired_deltas"].append(delta)
    for group,indices in groups.items():
        n=len(indices)
        if n:
            idx=np.vstack([np.arange(n),np.random.default_rng(2000).integers(n,size=(2000,n))])
        draws={}
        for a,records in data.items():
            sub=[records[i] for i in indices]
            m=aggregate(sub,len(base))
            m.update(abs_bias=abs(m["bias"]) if n else None,mass_ratio=m["pred_total"]/m["original_gt"] if m["original_gt"] else None,
                     under_fraction=np.mean([x["predicted"]<x["original_gt"] for x in sub]) if n else None)
            new=a in ARMS
            row=dict(dataset=tag,split="official test",arm=a,seed=42,group=group,
                     source="new" if new else "historical",params=plans[a]["deployment_parameters"] if new else 2969793 if a.startswith("U") else {"BJ-P-B":2228353,"BJ-P-W":2117505,"BJ-P-BW":2708353}.get(a,1637505),**m)
            output["metrics" if group=="all" else "strata"].append(row)
            if n:
                draws[a]=samples(sub,idx)
        if not n:
            continue
        for label,c in pairs.items():
            for metric in draws["BJ"]:
                delta=sum(w*draws[a][metric] for a,w in c.items() if w)
                lo,hi=np.nanquantile(delta[1:],[.025,.975])
                output["paired_bootstrap"].append(dict(dataset=tag,group=group,n=n,contrast=label,metric=metric,
                    mae_contribution=delta[0]*n/len(base) if metric=="mae" else None,delta=delta[0],low=lo,high=hi,seed=2000,draws=2000,valid_draws=int(np.isfinite(delta[1:]).sum())))


def summarize(frozen,fresh):
    out=defaultdict(list)
    for ds in DATASETS:
        tag=ds.tag
        f=frozen["datasets"][tag]
        data=panels(tag,controls(ds)|fresh[tag],f["density_tertiles"])
        stats(tag,data,out,f["plans"])
        for a in ARMS:
            row=next(r for r in out["metrics"] if r["dataset"]==tag and r["arm"]==a)
            for k,op,v in zip(("mae","rmse","game3"),("<","<=","<="),f["gates"],strict=True):
                out["gates"].append(dict(dataset=tag,arm=a,screen="primary",metric=k,value=row[k],operator=op,limit=v,
                                         passed=row[k]<v if op=="<" else row[k]<=v))
            for k,v in zip(("mae","rmse","game3"),frozen["best"][tag],strict=True):
                assert min(r[k] for r in f["controls"].values())==v
                out["gates"].append(dict(dataset=tag,arm=a,screen="componentwise",metric=k,value=row[k],
                                         operator="<",limit=v,passed=row[k]<v))
    assert len(out["gates"])==12 and len(out["paired_deltas"])==2988
    return out


def report(out):
    lines=["# LC-050A · READY_FOR_REVIEW","","Seed 42 on previously observed ShanghaiTech test sets. Both E80 endpoints sealed before scoring.",
           "","| Dataset | Arm | MAE | RMSE | GAME3 | NAE | Bias |","|---|---|---:|---:|---:|---:|---:|"]
    for r in out["metrics"]:
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['mae']:.5f} | {r['rmse']:.5f} | {r['game3']:.5f} | {r['nae']:.5f} | {r['bias']:+.5f} |")
    lines+=["","## Screen and separate aspirations",""]
    for r in out["metrics"]:
        a,tag=r["arm"],r["dataset"]
        if a in ARMS:
            checks=[c for c in out["gates"] if c["screen"]=="primary" and c["arm"]==a and c["dataset"]==tag]
            limit=70 if tag=="SHA" else 10
            fail=[c["metric"] for c in checks if not c["passed"]]
            high=next(s["mae"] for s in out["strata"] if s["dataset"]==tag and s["arm"]==a and s["group"]=="high")
            lines.append(f"- {tag} {a} vs P · {'FAIL '+', '.join(fail) if fail else 'PASS'}. High MAE {high:.5f}. "
                         f"Separate MAE < {limit} aspiration met · {r['mae']<limit}.")
    lines+=["","SHB historical BJ-P high MAE 21.22257. BD overall MAE 9.94621. UJ-P MAE 11.42257 on SHB and 73.55567 on SHA.",
            "","## Paired differences and nominal 95% intervals",""]
    for r in out["paired_bootstrap"]:
        if r["group"]=="all" and r["metric"] in ("mae","rmse","game3"):
            lines.append(f"- {r['dataset']} {r['contrast']} {r['metric']} · {r['delta']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}]")
    lines+=["","## Capacity and measured cost",""]
    for r in out["resources"]:
        if r["stage"]=="evaluation":
            lines.append(f"- {r['dataset']} {r['arm']} · {r['ms_per_image']:.2f} ms/image, {r['reserved']} peak reserved bytes.")
    for a in ARMS:
        p=next(r for r in out["capacity"] if r["arm"]==a)
        ok=all(c["passed"] for c in out["gates"] if c["screen"]=="primary")
        strict=sum(c["passed"] for c in out["gates"] if c["screen"]=="componentwise")
        lines.append(f"- {a} · {p['deploy']:,} parameters (+{p['delta_parameters']:,}), {p['flops']:,} FLOPs ({p['delta_flops']:,}), "
                     f"1024 vs 4096 tokens at 512. Strict componentwise wins {strict}/6 against a composite reference. "
                     f"Passed all six numerical gates · {ok}.")
    lines+=["","Pretrained Layer3 and stride16 attention changed together. Their individual effects remain unknown. "
            "Intervals condition on one training seed. No independent confirmation or empty-scene claim. No matched expanded unshared control "
            "was trained, so changes cannot be attributed to sharing alone. No deployment change or automatic follow-up.",
            "","[Gates](gates.csv) · [Training](training.md) · [Paired intervals](paired_bootstrap.csv) · [Protocol](protocol.md)"]
    return "\n".join(lines)+"\n"
