"""Matched development cohorts and conditional seed-42 comparisons."""
import json
from pathlib import Path
import numpy as np

from loopcrowd.accuracy_diagnosis import density_bin
from scripts.archive_lc014a import table
from scripts.archive_lc046a import EFFECTS, CELLS
from scripts.eval_lc032a import aggregate
from scripts.prepare_lc047a import DEST, PREV, BY_TAG, read, read_csv
from scripts.run_lc038a import convert, GROUPS, stratum
from scripts.run_lc044a import controls
from scripts.stats_lc041a import checked, EXTREME, limits

MATRIX = ("BJ","UJ","BJ-P","UJ-P","BJ-R","BJ-L","BD","UD")
REF = Path("reports/LC-040A")
NW = "NWPU"


def historical(tag):
    if tag==NW:
        assets = read(PREV/"assets.json")["records"]["val"]
        data = controls()
        for arm,path in (("UD",PREV/"inference/UD/val/per_image.csv"),("BJ-LS",Path("reports/LC-044A/native_per_image.csv"))):
            data[arm]=checked(read_csv(path),assets)
        return data
    prior=read_csv(BY_TAG[tag].destination/"results/per_image.csv")
    data={a:[r for r in prior if r["arm"]==a] for a in ("BJ","UJ","BD","UD")}
    for a,n in (("BJ-P","040"),("BJ-L","045"),("UJ-P","046")):
        path=Path("reports/LC-"+n+"A")/tag/"predictions.jsonl"
        data[a]=[json.loads(line) for line in path.read_text().splitlines()]
    return data


def panels(tag,data,bounds):
    result={}
    identity=None
    for a,raw in data.items():
        records=[]
        for r in raw:
            if tag==NW:
                x={k:r[k] for k in ("width","height","tiles","original_gt","cleaned_gt","predicted","game0","game1","game2","game3")}
                x["image_id"]=r["id"]
            else:
                x=convert(r,"BJ42")
                del x["arm"],x["seed"]
            x["density"]=density_bin(x["cleaned_gt"]*1e6/(x["width"]*x["height"]),bounds)
            x["band"]=stratum(x["original_gt"])
            assert tag==NW or x["density"]==r["group"]
            assert all(np.isfinite(x[k]) and x[k]>=0 for k in ("predicted","game0","game1","game2","game3"))
            records.append(x)
        records.sort(key=lambda x:x["image_id"])
        ids=[tuple(x[k] for k in ("image_id","width","height","tiles","original_gt","cleaned_gt","density","band")) for x in records]
        assert len(set(i[0] for i in ids))==len(ids)==(500 if tag==NW else BY_TAG[tag].test_images)
        assert identity is None or ids==identity
        identity=ids
        result[a]=records
    return result


def rules(data):
    gates={NW:limits(data["BJ"])}
    for tag in ("SHA","SHB"):
        gates[tag]=read(REF/"freeze.json")["datasets"][tag]["gates"]
    gates.update(architecture=[["mae","<"],["rmse","<="],["game3","<="]],
                 strict_transfer="BJ-R MAE < BJ MAE", aspirations={NW:80,"SHA":70,"SHB":10},empty_max=4.359697846520613)
    return gates


def contrasts(tag,data):
    pairs={name:dict(zip(CELLS,coef,strict=True)) for name,coef in EFFECTS.items()} if tag==NW else {}
    for first in (("BJ-P","UJ-P") if tag==NW else ("BJ-R",)):
        for a in data:
            if a!=first and not (first=="UJ-P" and a=="BJ-P"):
                pairs.setdefault(first+" - "+a,{first:1,a:-1})
    return pairs


def samples(rows,idx):
    gt=np.array([r["original_gt"] for r in rows])
    pred=np.array([r["predicted"] for r in rows])
    err=(pred-gt)[idx]
    bias=err.mean(1)
    out=dict(mae=abs(err).mean(1),rmse=np.sqrt((err**2).mean(1)),bias=bias,abs_bias=abs(bias),
             under_fraction=(err<0).mean(1))
    if (gt>0).any():
        valid=gt[idx]>0
        out["nae"]=(abs(err)/np.where(valid,gt[idx],np.inf)).sum(1)/np.where(valid.sum(1),valid.sum(1),np.nan)
    if (gt==0).any():
        empty=gt[idx]==0
        out["empty"]=(pred[idx]*empty).sum(1)/np.where(empty.sum(1),empty.sum(1),np.nan)
    for k in range(4):
        out[f"game{k}"]=np.array([r[f"game{k}"] for r in rows])[idx].mean(1)
    return out


def stats(tag,data,output):
    base=data["BJ"]
    pairs=contrasts(tag,data)
    groups={g:[i for i,r in enumerate(base) if g in ("all",r["density"],r["band"])] for g in (*GROUPS,"low","mid","high")}
    if tag==NW:
        groups["495"]=[i for i,r in enumerate(base) if r["image_id"] not in EXTREME]
        groups[">500"]=[i for i,r in enumerate(base) if r["original_gt"]>500]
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
            new=a in (("BJ-P","UJ-P") if tag==NW else ("BJ-R",))
            row=dict(dataset=tag,split="public val" if tag==NW else "official test",arm=a,seed=42,group=group,
                     source="new" if new else "historical",params=2969793 if a.startswith("U") else 1637505,**m)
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
                    delta=delta[0],low=lo,high=hi,seed=2000,draws=2000,valid_draws=int(np.isfinite(delta[1:]).sum())))
    if tag==NW:
        for a,records in data.items():
            for i,x in enumerate(records):
                rest=records[:i]+records[i+1:]
                m=aggregate(rest,len(records))
                output["leave_one_out"].append(dict(arm=a,omitted=x["image_id"],mae=m["mae"],rmse=m["rmse"],
                    game3=m["game3"],bias=m["bias"],empty=m["zero_mean_pred"]))


def decide(out,gates):
    scores={(r["dataset"],r["arm"],r["group"]):r for r in out["metrics"]+out["strata"]}
    def add(tag,test,a,group,k,op,limit):
        x=scores[tag,a,group][k]
        out["gates"].append(dict(dataset=tag,test=test,arm=a,group=group,metric=k,value=x,operator=op,
                                 limit=limit,passed=x<limit if op=="<" else x<=limit))
    for k,op in gates["architecture"]:
        add(NW,"sharing","BJ-P","all",k,op,scores[NW,"UJ-P","all"][k])
    for k,g in gates[NW].items():
        group,metric={"mae495":("495","mae"),"mae_gt500":(">500","mae"),"empty":("all","zero_mean_pred")}.get(k,("all",k))
        add(NW,"practical","BJ-P",group,metric,g["operator"],g["limit"])
    for tag in ("SHB","SHA"):
        for group,k,op,limit in gates[tag]:
            add(tag,"transfer","BJ-R",group,k,op,limit)
        add(tag,"strict","BJ-R","all","mae","<",scores[tag,"BJ","all"]["mae"])
    for tag,limit in gates["aspirations"].items():
        add(tag,"aspiration","BJ-P" if tag==NW else "BJ-R","all","mae","<",limit)
    add(NW,"aspiration","BJ-P","all","zero_mean_pred","<=",gates["empty_max"])


def summarize(frozen,fresh):
    from collections import defaultdict
    out=defaultdict(list)
    for tag in (NW,"SHB","SHA"):
        data=panels(tag,historical(tag)|fresh[tag],frozen["datasets"][tag]["density_tertiles"])
        stats(tag,data,out)
    decide(out,frozen["gates"])
    out["empty_images"]=[r for r in out["per_image"] if not r["original_gt"]]
    out["candidate_matrix"]=[r for r in out["metrics"] if r["arm"] in MATRIX]
    out["factorial_effects"]=[r for r in out["paired_bootstrap"] if r["dataset"]==NW and r["contrast"] in EFFECTS]
    assert len(out["candidate_matrix"])==24 and len(out["gates"])==25
    assert sum(r["n"] for r in out["metrics"] if r["source"]=="new")==1498
    return out


def report(out):
    lines=["# LC-047A · READY_FOR_REVIEW","","Seed 42 development screens. All four endpoints sealed before scoring.",
           "","| Cohort | Arm | Source | MAE | RMSE | GAME3 | NAE | Bias | Empty |",
           "|---|---|---|---:|---:|---:|---:|---:|---:|"]
    for r in out["metrics"]:
        empty="N/A" if not r["zero_n"] else f"{r['zero_mean_pred']:.4f}"
        lines.append(f"| {r['dataset']} | {r['arm']} | {r['source']} | {r['mae']:.5f} | {r['rmse']:.5f} | "
                     f"{r['game3']:.5f} | {r['nae']:.5f} | {r['bias']:+.5f} | {empty} |")
    lines+=["","## Frozen decisions",""]
    for r in out["gates"]:
        lines.append(f"- {r['dataset']} {r['test']} {r['arm']} {r['group']} {r['metric']} {r['value']:.6f} "
                     f"(required {r['operator']} {r['limit']:.6f}) · {'PASS' if r['passed'] else 'FAIL'}")
    lines+=["","## Conditional differences · nominal 95% paired intervals",""]
    for r in out["paired_bootstrap"]:
        if r["group"]=="all" and r["metric"]=="mae":
            lines.append(f"- {r['dataset']} {r['contrast']} · {r['delta']:+.4f} [{r['low']:+.4f}, {r['high']:+.4f}]")
    lines+=["","NWPU public validation includes 35 empty images. The historical BJ-R and BJ-L both exceed the empty limit. "
            "ShanghaiTech official tests contain no empty images. No background safety inference is available there.",
            "BJ-R minus BJ-L on ShanghaiTech isolates adding the prior under log supervision. BJ-I is absent there. "
            "Single-seed resampling on reused images cannot establish shared synergy or a universal winner.",
            "Shared deployment uses 1,637,505 parameters versus 2,969,793 independent, saving "
            f"{1-1637505/2969793:.5%}. Both use 40,364,195,840 nominal FLOPs. Measured sweep times are in resources.csv.",
            "","[Matrix](candidate_matrix.csv) · [Subgroups](strata.csv) · [Intervals](paired_bootstrap.csv) · [Training](training.md)"]
    return "\n".join(lines)+"\n"
