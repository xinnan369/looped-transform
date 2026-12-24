"""LC-054A paired statistics. No reranking, pooling across seeds, or calibration."""
from collections import defaultdict
from pathlib import Path
import numpy as np
from scripts.prepare_lc054a import ARMS, CELLS, DEST, DS, SIZES, csvrows, need, writecsv

METRICS=("mae","rmse","bias","nae","game0","game1","game2","game3")
PROTOCOLS=("native512","adaptive")
GROUPS=("all","0","1-100","101-500","501-5000",">5000","triggered","not_triggered","excluding_gt5000")
def band(gt):
    return np.select([gt==0,gt<=100,gt<=500,gt<=5000],["0","1-100","101-500","501-5000"],default=">5000")
def calc(arr,ix):
    # arr = [GT original, predicted, GAME0,1,2,3], per image, float64. Rows in ix are independent draws.
    sub=arr[ix]; gt=sub[...,0]; e=sub[...,1]-gt; ae=abs(e)
    mask=gt>0
    nae=np.divide(ae,gt,out=np.zeros_like(ae),where=mask).sum(axis=-1)
    n=mask.sum(axis=-1)
    nae=np.divide(nae,n,out=np.full_like(nae,np.nan),where=n>0)
    return np.stack([ae.mean(axis=-1),np.sqrt(np.square(e).mean(axis=-1)),e.mean(axis=-1),nae,
                     *[sub[...,j].mean(axis=-1) for j in range(2,6)]],axis=-1)
def vectors(rows,ids):
    return np.asarray([[float(rows[i][k]) for k in ("original_gt","predicted","game0","game1","game2","game3")] for i in ids])
def qvals(x):
    finite=x[np.isfinite(x)]
    return ("","",0) if not len(finite) else (*np.quantile(finite,[.025,.975]),len(finite))
def effect_stack(vals):
    # vals axes seed, arm, protocol, and possibly draw, metric
    return {"BJ-P adaptive minus 512":vals[:,0,1]-vals[:,0,0],"UJ-P adaptive minus 512":vals[:,1,1]-vals[:,1,0],
            "BJ-P minus UJ-P at 512":vals[:,0,0]-vals[:,1,0],"BJ-P minus UJ-P at adaptive":vals[:,0,1]-vals[:,1,1],
            "change in BJ-P minus UJ-P":(vals[:,0,1]-vals[:,1,1])-(vals[:,0,0]-vals[:,1,0])}
def relative(a,b): return 100*(a-b)/b
def practical_gate(pairs):
    mae={d:relative(a[0],b[0]) for d,(a,b) in pairs.items()}
    rmse={d:relative(a[1],b[1]) for d,(a,b) in pairs.items()}
    return sum(v<=-2.0 for v in mae.values())>=2 and max(mae.values())<=1.0 and max(rmse.values())<=3.0,mae,rmse
def summarize(raw,outdir):
    raw=list(raw); need(len(raw)==7976,"require paired completed protocols")
    by=defaultdict(dict)
    for r in raw:
        key=(r["dataset"],r["arm"],int(r["seed"]),r["protocol"])
        need(key[:3] in CELLS and key[3] in PROTOCOLS and r["id"] not in by[key],"duplicate or invalid result")
        by[key][r["id"]]=r
    metrics=[]; deltas=[]; ci=[]; strata=[]; gates=[]; domain_pairs={}; summary={}
    for ds in DS:
        seeds=[42] if ds=="NWPU" else [42,43,44]
        n=SIZES[ds]; ids=sorted(by[ds,ARMS[0],42,PROTOCOLS[0]])
        need(len(ids)==n and all(set(by[ds,a,s,p])==set(ids) for s in seeds for a in ARMS for p in PROTOCOLS),"unaligned IDs")
        b0=by[ds,ARMS[0],42,PROTOCOLS[0]]
        trig=np.asarray([int(b0[i]["trigger"]) for i in ids],dtype=bool)
        gt=np.asarray([int(b0[i]["original_gt"]) for i in ids]); bands=band(gt)
        data=np.asarray([[[vectors(by[ds,a,s,p],ids) for p in PROTOCOLS] for a in ARMS] for s in seeds])
        need(np.array_equal(data[...,0],np.broadcast_to(gt,data[...,0].shape)),"matched GT")
        ae=abs(data[...,1]-gt); measures=np.asarray([[[calc(cell,np.arange(n)) for cell in ps] for ps in ars] for ars in data])
        for ai,arm in enumerate(ARMS):
            for pi,p in enumerate(PROTOCOLS):
                for i,seed in enumerate(seeds):
                    r=dict(dataset=ds,seed=seed,arm=arm,protocol=p,stat="value",n=n,positive_n=int(sum(gt>0)))
                    r.update(zip(METRICS,measures[i,ai,pi])); metrics.append(r)
                for stat in (("mean","sample_sd") if len(seeds)>1 else ("mean",)):
                    v=measures[:,ai,pi].mean(axis=0) if stat=="mean" else measures[:,ai,pi].std(axis=0,ddof=1)
                    metrics.append(dict(dataset=ds,seed="all",arm=arm,protocol=p,stat=stat,n=n,positive_n=int(sum(gt>0)),**dict(zip(METRICS,v))))
        domain_pairs[ds]=tuple(measures[:,0,pi].mean(axis=0) for pi in [1,0])
        for name,vs in effect_stack(measures).items():
            for j,m in enumerate(METRICS):
                x=vs[:,j]
                for i,sd in enumerate(seeds):deltas.append(dict(dataset=ds,seed=sd,contrast=name,metric=m,delta=x[i],sample_sd="",negative_seeds="",ties="",positive_seeds=""))
                deltas.append(dict(dataset=ds,seed="mean",contrast=name,metric=m,delta=x.mean(),sample_sd=np.std(x,ddof=1) if len(x)>1 else "",negative_seeds=int(sum(x<0)),ties=int(sum(x==0)),positive_seeds=int(sum(x>0))))
        delta_ae=ae[:,:,1]-ae[:,:,0]
        for ai,arm in enumerate(ARMS):
            rates=(delta_ae[:,ai]<0).mean(axis=-1)
            for i,sd in enumerate(seeds):
                deltas.append(dict(dataset=ds,seed=sd,contrast=arm+" adaptive vs 512",metric="fraction_abs_error_improved",delta=rates[i],sample_sd="",negative_seeds="",ties="",positive_seeds=""))
            deltas.append(dict(dataset=ds,seed="mean",contrast=arm+" adaptive vs 512",metric="fraction_abs_error_improved",delta=rates.mean(),sample_sd=rates.std(ddof=1) if len(rates)>1 else "",negative_seeds="",ties="",positive_seeds=""))
        draws=np.random.default_rng(2000).integers(n,size=(2000,n))
        # Chunk matrix construction; the identical draws index all seeds, arms, protocols for this dataset.
        bs=np.empty((len(seeds),2,2,2000,len(METRICS)))
        imp=np.empty((len(seeds),2,2000))
        for lo in range(0,2000,128):
            chunk=draws[lo:lo+128]; sl=slice(lo,lo+len(chunk))
            for si in range(len(seeds)):
                for ai in range(2):
                    for pi in range(2): bs[si,ai,pi,sl]=calc(data[si,ai,pi],chunk)
                    imp[si,ai,sl]=(delta_ae[si,ai][chunk]<0).mean(axis=1)
        def intervals(name,z,labels):
            for i,sd in enumerate([*seeds,"seed_mean"]):
                v=z[i] if i<len(seeds) else z.mean(axis=0)
                for j,m in enumerate(labels):
                    low,high,valid=qvals(v[:,j]);ci.append(dict(dataset=ds,seed=sd,contrast=name,metric=m,low=low,high=high,valid_draws=valid,draws=2000,rng_seed=2000,interpretation="image-conditional; fixed trained seed(s)"))
        for name,z in effect_stack(bs).items():intervals(name,z,METRICS)
        for ai,a in enumerate(ARMS):intervals(a+" adaptive vs 512",imp[:,ai,:,None],["fraction_abs_error_improved"])
        for g in GROUPS:
            if g=="excluding_gt5000" and ds!="NWPU":continue
            mask=np.ones(n,dtype=bool) if g=="all" else trig if g=="triggered" else ~trig if g=="not_triggered" else gt<=5000 if g=="excluding_gt5000" else bands==g
            ix=np.flatnonzero(mask); m=len(ix)
            for si,sd in enumerate(seeds):
                for ai,a in enumerate(ARMS):
                    base=calc(data[si,ai,0],ix) if m else np.full(len(METRICS),np.nan)
                    adap=calc(data[si,ai,1],ix) if m else np.full(len(METRICS),np.nan)
                    diff=delta_ae[si,ai,ix]
                    row=dict(dataset=ds,seed=sd,arm=a,stratum=g,n=m,positive_n=int(sum(gt[ix]>0)),
                             improved=int(sum(diff<0)),ties=int(sum(diff==0)),worsened=int(sum(diff>0)),
                             improved_fraction=int(sum(diff<0))/m if m else "",overall_delta_mae_contribution=float(diff.sum()/n))
                    for j,k in enumerate(METRICS):
                        for label,v in (("native512",base[j]),("adaptive",adap[j]),("delta",adap[j]-base[j])):
                            row[label+"_"+k]=float(v) if np.isfinite(v) else ""
                    strata.append(row)
        if ds=="NWPU":
            need(sum(gt==0)==35 and sum(gt>5000)==5,"NWPU historical sensitivity cohort changed")
            summary["nwpu_trigger_ids"]=[i for i,t in zip(ids,trig) if t]
            summary["nwpu_trigger_count"]=int(sum(trig));summary["nwpu_trigger_occupied"]=int(sum(gt[trig]>0))
        for j,k in enumerate(METRICS):
            if k not in ("mae","rmse","game3"):continue
            dv=measures[:,0,1,j]-measures[:,1,1,j]
            gates.append(dict(family="same_protocol_comparison",dataset=ds,criterion="adaptive BJ-P minus adaptive UJ-P "+k,value=dv.mean(),threshold=0,operator="<",passed=bool(dv.mean()<0),note=f"{sum(dv<0)}/{len(seeds)} seeds lower; not a technical gate"))
    passed,mae_rel,rmse_rel=practical_gate(domain_pairs)
    for ds in DS:
        for n,val,th,op,ok in (("MAE relative reduction (%)",-mae_rel[ds],2,">=",-mae_rel[ds]>=2),
                                ("MAE relative worsening (%)",mae_rel[ds],1,"<=",mae_rel[ds]<=1),
                                ("RMSE relative worsening (%)",rmse_rel[ds],3,"<=",rmse_rel[ds]<=3)):
            gates.append(dict(family="practical_components",dataset=ds,criterion=n,value=val,threshold=th,operator=op,passed=bool(ok),note="unrounded domain mean; BJ-P only"))
        if ds in ("SHA","SHB"):
            val=domain_pairs[ds][0][0]; th=70 if ds=="SHA" else 10
            gates.append(dict(family="secondary_absolute",dataset=ds,criterion="adaptive BJ-P mean MAE",value=val,threshold=th,operator="<",passed=bool(val<th),note="not technical acceptance"))
    gates.append(dict(family="practical_overall",dataset="all",criterion="2/3 MAE reduction >=2%; remaining worsening <=1%; each RMSE worsening <=3%",value=int(passed),threshold=1,operator="==",passed=bool(passed),note="fixed old BJ-inspired threshold; no retuning"))
    for name,rows in [("seed_metrics",metrics),("paired_deltas",deltas),("paired_bootstrap",ci),("strata",strata),("gates",gates)]:
        writecsv(Path(outdir)/(name+".csv"),rows)
    summary.update(practical=bool(passed),mae_relative_worsening_percent=mae_rel,rmse_relative_worsening_percent=rmse_rel)
    return summary,metrics

def report(out,info,metrics):
    lines=["# LC-054A · Paired native-resolution inference","",
           "| Domain | Model | 512 MAE | Adaptive MAE | Δ MAE | 512 RMSE | Adaptive RMSE |",
           "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DS:
        for arm in ARMS:
            a,b=[[r for r in metrics if r["dataset"]==ds and r["arm"]==arm and r["stat"]=="mean" and r["protocol"]==p][0] for p in PROTOCOLS]
            lines.append(f"| {ds} | {arm} | {a['mae']:.5f} | {b['mae']:.5f} | {b['mae']-a['mae']:+.5f} | {a['rmse']:.5f} | {b['rmse']:.5f} |")
    lines+=["","Shanghai: arithmetic mean over three fixed seeds; NWPU public validation: one seed, descriptive only. Full SD, metrics and intervals in CSV files."]
    (Path(out)/"paper_tables.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    (Path(out)/"results.md").write_text("\n".join([lines[0],"","Technical status: READY_FOR_REVIEW.",
        "Practical screen for BJ-P: "+("PASS" if info["practical"] else "FAIL")+". The separate absolute goals and within-protocol BJ–UJ comparisons are in gates.csv.",
        f"NWPU: {info['nwpu_trigger_count']} images triggered, {info['nwpu_trigger_occupied']} occupied. "+
        ("No evidence that the rule improves occupied NWPU scenes." if not info["nwpu_trigger_occupied"] else "Occupied evidence is limited to the triggered subset."),
        "All cohorts were previously observed; the size rule was informed by historical BJ behavior. Effective context and padding change together, so no causal attribution to either alone. No threshold or trained model was changed.",
        "Count metrics use raw GT; GAME uses cleaned points. Intervals are conditional paired image-bootstrap intervals, not new independent seeds.",
        "No merged changes, hidden-test access, server submissions or changes to the historical 512 main protocol. LC-053A joint-accuracy failure and LC-049A STOP stand.",
        "",*lines[2:]])+"\n",encoding="utf-8")
