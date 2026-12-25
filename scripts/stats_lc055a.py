"""Recompute registered per-seed paired 2x2 factorial statistics; incomplete cells are never imputed."""
from pathlib import Path
from collections import defaultdict
import csv,gzip,json,shutil
import numpy as np
from scripts.prepare_lc054a import csvrows,writecsv,load,ref,write,need,DS,SIZES,TRIG
from scripts.stats_lc054a import calc,vectors,band,METRICS,PROTOCOLS
from scripts.prepare_lc055a import ORDER,ARMS,DEST,ROOT,FREEZE,BOUNDS,STEPS
ALL=("BJ-P",)+tuple(ARMS)
C={"PL-P":(-1,1,0,0),"PG-P":(-1,0,1,0),"PLG-P":(-1,0,0,1),"PLG-PL":(0,-1,0,1),"PLG-PG":(0,0,-1,1),"interaction":(1,-1,-1,1)}
def matched(vals,coeff):
    wanted=[a for a,c in zip(ALL,coeff) if c!=0]
    if not all(a in vals for a in wanted):return None
    return sum(c*vals[a] for a,c in zip(ALL,coeff) if c)
def gate(v,b,upper,same,better=None,empty=None,orig_empty=None):
    return bool(v[0]<=b[0]*(1-upper/100) and v[1]<=b[1]*1.03 and v[7]<=b[7]*1.03 and
        (not same or (better and empty<=orig_empty)))
def finite(v):return {k:(x if not isinstance(x,(float,np.floating)) or np.isfinite(x) else "") for k,x in v.items()}
def stats(raw,resources,output):
    hist=Path("reports/LC-054A");base=[r for r in csvrows(hist/"per_image.csv") if r["seed"]=="42" and r["arm"] in ("BJ-P","UJ-P")]
    by=defaultdict(dict)
    for r in base+raw:
        group=by[r["dataset"],r["arm"],r["protocol"]];i=r["id"];need(i not in group,"duplicated paired ID")
        group[i]=r
    outs={k:[] for k in ("matrix","paired","adaptive_delta","strata","nwpu","gates","cross_domain","fusion","historical_L_R")}
    domain={};empty={}
    def group_rows(ds,a,pr):
        rr=[r for r in resources if (r["dataset"],r["arm"],r["protocol"])==(ds,a,pr) and r["execution"]=="measured"]
        return (sum(float(r["elapsed_seconds"]) for r in rr),max((int(r["peak_allocated_bytes"]) for r in rr),default=0)) if rr else ("","")
    for ds in DS:
        ids=sorted(by[ds,"BJ-P","native512"]);n=len(ids);need(n==SIZES[ds],"base IDs")
        xx=np.arange(n);refgt=np.array([int(by[ds,"BJ-P","native512"][i]["original_gt"]) for i in ids])
        draws=np.random.default_rng(2000).choice(xx,(2000,n),replace=True);state={}
        for pr in PROTOCOLS:
            values={};err={};boots={};allvec={}
            for a in (*ALL,"UJ-P"):
                rs=by[ds,a,pr];label=dict(dataset=ds,arm=a,protocol=pr,seed=42)
                if not rs:
                    outs["matrix"].append(label|dict(status="NOT_AVAILABLE",n=0,seconds="",peak_allocated_bytes="",**{m:"" for m in METRICS}));continue
                need(set(rs)==set(ids),"incomplete official rows not a scored cell")
                for i in ids:
                    b=by[ds,"BJ-P",pr][i]
                    need(all(int(rs[i][k])==int(b[k]) for k in ("width","height","original_gt","cleaned_gt","trigger","tile_size","tiles")),"paired metadata")
                arr=vectors(rs,ids);need(np.isfinite(arr).all() and np.array_equal(arr[:,0],refgt),"GT/finite")
                v=calc(arr,xx);values[a]=v;allvec[a]=arr;err[a]=abs(arr[:,1]-refgt)
                sec,peak=group_rows(ds,a,pr)
                outs["matrix"].append(finite(label|dict(status="HISTORICAL" if a in ("BJ-P","UJ-P") else "SCORED",n=n,seconds=sec,peak_allocated_bytes=peak,**dict(zip(METRICS,v)))))
                if a in ALL:
                    # Keeping the row-identical 2,000 draws bounded at 125 at a time.
                    boots[a]=np.concatenate([calc(arr,z) for z in np.array_split(draws,16)])
                masks={g:band(refgt)==g for g in ("0","1-100","101-500","501-5000",">5000")}
                referr=abs(vectors(by[ds,"BJ-P",pr],ids)[:,1]-refgt)
                def stratum(k,mask):
                    e=arr[:,1]-refgt;count=int(mask.sum())
                    return dict(group=k,n=count,mae=err[a][mask].mean() if count else "",bias=e[mask].mean() if count else "",
                        under_fraction=(e[mask]<0).mean() if count else "",overall_delta_mae_contribution=(err[a][mask]-referr[mask]).sum()/n)
                for k,mask in masks.items():outs["strata"].append(label|stratum(k,mask))
                if ds=="NWPU":
                    for k,mask,num in (("without_gt_over_5000",refgt<=5000,495),("gt_over_500",refgt>500,None),("empty",refgt==0,35)):
                        need(num is None or mask.sum()==num,"NWPU subgroup size")
                        pred=arr[mask,1]
                        outs["nwpu"].append(label|stratum(k,mask)|dict(mean_pred=pred.mean(),median_pred=np.median(pred),max_pred=pred.max(),
                            rmse=np.sqrt(np.mean((pred-refgt[mask])**2)),game3=arr[mask,5].mean()))
                    empty[a,pr]=arr[refgt==0,1].mean()
            state[pr]=values
            for name,coeff in C.items():
                v=matched(values,coeff);b=matched(boots,coeff);e=matched(err,coeff)
                for j,m in enumerate(METRICS):
                    z=b[:,j] if b is not None and m in ("mae","rmse","game3") else []
                    interval=np.quantile(z,[.025,.975]) if len(z) else ("","")
                    # Absolute-count improvement is reported for every contrast. Also supply
                    # the metric-specific fraction, e.g. GAME3 uses the actual per-image GAME3.
                    mk=None
                    if m=="mae":mk=err
                    elif m=="rmse":mk={a:ev**2 for a,ev in err.items()}
                    elif m=="nae":mk={a:ev[refgt>0]/refgt[refgt>0] for a,ev in err.items()}
                    elif m.startswith("game"):mk={a:ar[:,2+int(m[-1])] for a,ar in allvec.items()}
                    zimg=matched(mk,coeff) if mk is not None else None
                    outs["paired"].append(dict(dataset=ds,protocol=pr,contrast=name,metric=m,n=n,estimate=v[j] if v is not None else "",
                        low95=interval[0],high95=interval[1],resamples=len(z),improved_abs_error_image_fraction=(e<0).mean() if e is not None else "",
                        improved_metric_image_fraction=(zimg<0).mean() if zimg is not None and len(zimg) else "",
                        interpretation="negative per-image contrast; squared error for RMSE, positive GT for NAE, undefined for signed bias"))
            b=values["BJ-P"]
            for a in ARMS:
                if a not in values:continue
                v=values[a]
                threshold={"SHA":70.,"SHB":10.,"NWPU":80.}[ds]
                eq=ds=="NWPU";dense=(refgt>500)
                high=err[a][dense].mean()<err["BJ-P"][dense].mean() if eq else None
                passed=gate(v,b,2,eq,high,empty.get((a,pr)),empty.get(("BJ-P",pr)))
                weak=gate(v,b,-1,False)
                row=dict(dataset=ds,arm=a,protocol=pr,role="selection" if pr=="native512" else "descriptive_only",pass_domain=int(passed),
                    pass_remaining_domain=int(weak),mae_change_pct=100*(v[0]/b[0]-1),rmse_change_pct=100*(v[1]/b[1]-1),game3_change_pct=100*(v[7]/b[7]-1),
                    threshold=threshold,below_threshold=int(v[0]<threshold),nwpu_dense_improved=int(high) if eq else "",
                    empty_mean=empty.get((a,pr),"") if eq else "",strong_empty_le_4_359698=int(empty[a,pr]<=4.359698) if eq else "")
                outs["gates"].append(row)
                if pr=="native512":domain[ds,a]=(passed,weak)
            if all(a in values for a in ARMS):
                for j,m in [(0,"mae"),(1,"rmse"),(7,"game3")]:
                    x=values["BJ-PLG"][j];outs["fusion"].append(dict(dataset=ds,protocol=pr,metric=m,PLG_minus_PL=x-values["BJ-PL"][j],PLG_minus_PG=x-values["BJ-PG"][j],beats_both=int(x<min(values["BJ-PL"][j],values["BJ-PG"][j]))))
        for a in (*ALL,"UJ-P"):
            if all(a in state[p] for p in PROTOCOLS):
                delta=state["adaptive"][a]-state["native512"][a]
                outs["adaptive_delta"].append(finite(dict(dataset=ds,arm=a,**dict(zip(METRICS,delta)))))
    for a in ARMS:
        dskeys=[(d,a) for d in DS];known=all(k in domain for k in dskeys);npass=sum(bool(domain[k][0]) for k in dskeys if k in domain)
        noempty=empty.get((a,"native512"),np.inf)<=empty["BJ-P","native512"]
        passed=known and npass>=2 and all(p or w for p,w in [domain[k] for k in dskeys]) and noempty
        outs["cross_domain"].append(dict(arm=a,technical_coverage=sum(k in domain for k in dskeys),passing_domains=npass,candidate=int(passed) if known else "",
            nwpu_empty_not_worse=int(noempty) if (a,"native512") in empty else ""))
    older=csvrows(Path("reports/LC-047A/per_image.csv"))
    for ds in DS:
        for a in ("BJ-L","BJ-R"):
            rr=[r for r in older if r["dataset"]==ds and r["arm"]==a];zeros=[float(r["predicted"]) for r in rr if int(r["original_gt"])==0]
            outs["historical_L_R"].append(dict(dataset=ds,arm=a,protocol="native512",source="LC-047A",n=len(rr),
                mae=np.mean([abs(float(r["predicted"])-int(r["original_gt"])) for r in rr]) if rr else "",empty_n=len(zeros),
                empty_mean=np.mean(zeros) if zeros else "",empty_median=np.median(zeros) if zeros else "",empty_max=max(zeros) if zeros else "",
                caveat="fixed point weight; not progressively weighted" if a=="BJ-L" else "additional density prior; not isolated L effect"))
    fallback={"fusion":["dataset","protocol","metric","PLG_minus_PL","PLG_minus_PG","beats_both"],
        "gates":["dataset","arm","protocol","role","pass_domain","pass_remaining_domain","mae_change_pct","rmse_change_pct","game3_change_pct","threshold","below_threshold","nwpu_dense_improved","empty_mean","strong_empty_le_4_359698"]}
    for k,rows in outs.items():
        writecsv(output/(k+".csv"),rows,fields=list(rows[0]) if rows else fallback[k])
    return outs
