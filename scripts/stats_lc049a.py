"""Predeclared matched comparisons for the BW screen."""
from collections import defaultdict
import numpy as np
from scripts.eval_lc032a import aggregate
from scripts.run_lc038a import GROUPS
from scripts.stats_lc047a import panels,samples
from scripts.stats_lc041a import EXTREME
from scripts.prepare_lc049a import ARM,controls,OLD,rows,read,Path,NW_GATES
from scripts.gate_lc049a import KEYS,LIMITS,decisions

FACTOR={"B - P":{"BJ-P-B":1,"BJ-P":-1},"W - P":{"BJ-P-W":1,"BJ-P":-1},
        "BW - W":{ARM:1,"BJ-P-W":-1},"BW - B":{ARM:1,"BJ-P-B":-1},
        "interaction":{ARM:1,"BJ-P-B":-1,"BJ-P-W":-1,"BJ-P":1}}


def stats(tag,data,output,plans):
    base=data["BJ"]
    pairs={ARM+" - "+k:{ARM:1,k:-1} for k in data if k!=ARM}
    if tag!="NWPU":
        pairs.update(FACTOR)
    groups={g:[i for i,r in enumerate(base) if g in ("all",r["density"],r["band"])] for g in (*GROUPS,"low","mid","high")}
    if tag=="NWPU":
        groups["495"]=[i for i,x in enumerate(base) if x["image_id"] not in EXTREME]
        groups[">500"]=[i for i,x in enumerate(base) if x["original_gt"]>500]
        assert len(groups["495"])==495 and sum(r["original_gt"]==0 for r in base)==35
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
            new=a==ARM
            row=dict(dataset=tag,split="public val" if tag=="NWPU" else "official test",arm=a,seed=42,group=group,
                     source="new" if new else "historical",params=plans[a]["deployment_parameters"] if new else 2969793 if a.startswith("U") else {"BJ-P-B":2228353,"BJ-P-W":2117505}.get(a,1637505),**m)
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
    for tag,items in fresh.items():
        if not items:
            continue
        f=frozen["datasets"][tag]
        data=panels(tag,controls(tag)|items,f["density_tertiles"])
        stats(tag,data,out,f["plans"])
    scores={(r["dataset"],r["group"]):r for r in out["metrics"]+out["strata"] if r["arm"]==ARM}
    for c in decisions({t:scores[t,"all"] for t in LIMITS}):
        out["gates"].append(dict(**c,arm=ARM,test="stage A",operator="<"))
    for c in rows(OLD/"gates.csv"):
        out["gates"].append(dict(c,test="historical vs P"))
    for t in LIMITS:
        for k,v in zip(KEYS,read(OLD/"freeze.json")["datasets"][t]["gates"],strict=True):
            x=scores[t,"all"][k]
            out["gates"].append(dict(dataset=t,arm=ARM,test="vs P",metric=k,value=x,limit=v,
                                     operator="<" if k=="mae" else "<=",passed=x<v if k=="mae" else x<=v))
    if ("NWPU","all") in scores:
        old=read(Path("reports/LC-041A/freeze.json"))["gates"]
        for k,v in NW_GATES.items():
            group,metric={"mae495":("495","mae"),"mae_gt500":(">500","mae"),"empty":("all","zero_mean_pred")}.get(k,("all",k))
            x=scores["NWPU",group][metric]
            for test,limit in (("vs P",v),("LC-041A",old[k]["limit"])):
                op=old[k]["operator"]
                out["gates"].append(dict(dataset="NWPU",arm=ARM,test=test,metric=k,value=x,limit=limit,operator=op,
                                         passed=x<limit if op=="<" else x<=limit))
    out["empty_images"]=[r for r in out["per_image"] if not r["original_gt"]] or [{"availability":"N/A on ShanghaiTech"}]
    out["candidate_matrix"]=out["metrics"]
    out["factorial_effects"]=[r for r in out["paired_bootstrap"] if r["contrast"] in FACTOR]
    return out


def report(out,nw):
    lines=["# LC-049A · READY_FOR_REVIEW","",f"NWPU BJ-P-BW {nw}. NWPU BJ-P-B NOT_RUN.",
           "","| Dataset | Arm | MAE | RMSE | GAME3 | NAE | Bias | Empty |","|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in out["metrics"]:
        empty="N/A" if not r["zero_n"] else f"{r['zero_mean_pred']:.5f}"
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['mae']:.5f} | {r['rmse']:.5f} | {r['game3']:.5f} | {r['nae']:.5f} | {r['bias']:+.5f} | {empty} |")
    lines+=["","## Registered gates",""]
    for c in out["gates"]:
        ok=str(c["passed"])=="True"
        lines.append(f"- {c['dataset']} {c['arm']} {c['test']} {c['metric']} · {c['value']} {c['operator']} {c['limit']} · {'PASS' if ok else 'FAIL'}")
    lines+=["","## Separate aspirations",""]
    for r in out["metrics"]:
        if r["arm"]==ARM:
            limit={"SHA":70,"SHB":10,"NWPU":80}[r["dataset"]]
            lines.append(f"- {r['dataset']} MAE below {limit} · {r['mae']<limit}")
            if r["zero_n"]:
                lines.append(f"- NWPU empty mean at most 4.359697846520613 · {r['zero_mean_pred']<=4.359697846520613}")
    lines+=["","## Paired MAE differences and nominal 95% intervals",""]
    for r in out["paired_bootstrap"]:
        if r["group"]=="all" and r["metric"]=="mae":
            lines.append(f"- {r['dataset']} {r['contrast']} · {r['delta']:+.5f} [{r['low']:+.5f}, {r['high']:+.5f}]")
    lines+=["","Seen development cohorts, one seed. No empty images on ShanghaiTech. Componentwise internal limits can come from different models. "
            "No independent confirmation, synergy, external ranking or matched unshared BW claim. Stop for review.",
            "","[Receipt](stage_a_decision.json) · [Subgroups](strata.csv) · [Factorial contrasts](factorial_effects.csv)"]
    return "\n".join(lines)+"\n"
