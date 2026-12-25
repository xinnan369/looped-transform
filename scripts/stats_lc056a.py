"""R2 MAE-first, seed-42 paired development analysis. Uses archived per-image rows only."""
from pathlib import Path
from collections import defaultdict
import numpy as np
from scripts.prepare_lc054a import csvrows,writecsv,need,DS,SIZES
from scripts.stats_lc054a import calc,vectors,band,METRICS,PROTOCOLS
from loopcrowd.lc056a import ARMS,PARENT
HIST=("BJ-P","BJ-PL","BJ-PG","BJ-PLG")
ALL=(*HIST,*ARMS,"UJ-P")
CON={
 "PG-S - PG":{"BJ-PG-S":1,"BJ-PG":-1},"PLG-S - PLG":{"BJ-PLG-S":1,"BJ-PLG":-1},
 "PLG-S - PG-S":{"BJ-PLG-S":1,"BJ-PG-S":-1},"PLG - PG":{"BJ-PLG":1,"BJ-PG":-1},
 "scale x count interaction":{"BJ-PLG-S":1,"BJ-PLG":-1,"BJ-PG-S":-1,"BJ-PG":1},
 "D - PLG":{"BJ-PLG-D":1,"BJ-PLG":-1},"A - PLG":{"BJ-PLG-A":1,"BJ-PLG":-1},"A - PG":{"BJ-PLG-A":1,"BJ-PG":-1}}
GROUPS=("0","1-100","101-500","501-5000",">5000")
def numdict(keys,vals):
    return {k:float(v) if np.isfinite(v) else "" for k,v in zip(keys,vals,strict=True)}
def boot(arr,draws):
    return np.concatenate([calc(arr,chunk) for chunk in np.array_split(draws,16)])
def bounds(x):return [float(v) for v in np.quantile(x,[.025,.975])]
def ordering(matrix,protocol):
    result=[]
    ref={r["dataset"]:r["mae"] for r in matrix if r["arm"]=="BJ-P" and r["protocol"]==protocol}
    for arm in (*HIST,*ARMS):
        m={r["dataset"]:r for r in matrix if r["arm"]==arm and r["protocol"]==protocol}
        if set(m)!=set(DS):continue
        vals={d:100*(1-m[d]["mae"]/ref[d]) for d in DS}
        result.append(dict(arm=arm,protocol=protocol,mean_reduction_percent=float(np.mean(list(vals.values()))),
            improved_domains=sum(x>0 for x in vals.values()),worst_reduction_percent=min(vals.values()),regressing_domains=";".join(d for d in DS if vals[d]<0),
            **{d+"_mae":m[d]["mae"] for d in DS},**{d+"_reduction_percent":vals[d] for d in DS},**{d+"_rmse":m[d]["rmse"] for d in DS},parameters=1637505))
    result.sort(key=lambda r:-r["mean_reduction_percent"])
    for i,r in enumerate(result):
        r["rank"]=i+1 if i==0 or result[i-1]["mean_reduction_percent"]!=r["mean_reduction_percent"] else result[i-1]["rank"]
    return result
def stats(raw,resources,output):
    base=[r for r in csvrows("reports/LC-054A/per_image.csv") if r["seed"]=="42" and r["arm"] in ("BJ-P","UJ-P")]
    old=csvrows("reports/LC-055A/per_image.csv")
    by=defaultdict(dict)
    for r in base+old+raw:
        ds,a,pr,i=(r[k] for k in ("dataset","arm","protocol","id"))
        need(ds in DS and a in ALL and pr in PROTOCOLS and i not in by[ds,a,pr],"invalid/duplicate row")
        by[ds,a,pr][i]=r
    results={k:[] for k in ("matrix","paired","protocol_delta","strata","nwpu","rank_domain","rank_unified","coverage")}
    for ds in DS:
        ids=sorted(by[ds,"BJ-P","native512"]);n=len(ids);need(n==SIZES[ds],"bad cohort")
        xx=np.arange(n); gt=np.array([int(by[ds,"BJ-P","native512"][i]["original_gt"]) for i in ids])
        draws=np.random.default_rng(2000).choice(xx,(2000,n),replace=True)
        states={}
        for pr in PROTOCOLS:
            val={};bets={};er={};arrs={};measures={}
            for a in ALL:
                rr=by[ds,a,pr];good=set(rr)==set(ids)
                results["coverage"].append(dict(dataset=ds,arm=a,protocol=pr,status="SCORED" if good else "NOT_AVAILABLE",n=len(rr)))
                if not rr:continue
                need(good,"incomplete rows cannot enter a scored cell")
                for i in ids:
                    b=by[ds,"BJ-P",pr][i]
                    need(all(int(rr[i][k])==int(b[k]) for k in ("width","height","original_gt","cleaned_gt","trigger","tile_size","tiles")),"mismatched cohort")
                arr=vectors(rr,ids);need(np.isfinite(arr).all() and np.array_equal(arr[:,0],gt),"GT or nonfinite")
                x=calc(arr,xx);bt=boot(arr,draws);val[a]=x;bets[a]=bt;ar=arr[:,1]-gt;ae=abs(ar);er[a]=ae;arrs[a]=arr
                resource=[z for z in resources if (z["dataset"],z["arm"],z["protocol"],z["execution"])==(ds,a,pr,"measured")]
                actual=[float(rr[i]["end_to_end_ms"]) for i in ids if rr[i]["source"]=="measured"]
                row=dict(dataset=ds,protocol=pr,arm=a,seed=42,n=n,original="historical" if a not in ARMS else "LC-056A",
                   deployment_parameters=2969793 if a=="UJ-P" else 1637505,**numdict(METRICS,x),latency_median_measured_ms=float(np.median(actual)) if actual else "",
                   latency_p95_measured_ms=float(np.quantile(actual,.95)) if actual else "",
                   elapsed_measured_s=sum(float(z["elapsed_seconds"]) for z in resource) if resource else "",peak_allocated_bytes=max((int(z["peak_allocated_bytes"]) for z in resource),default=""))
                for j in (0,1,7):row[METRICS[j]+"_lo95"],row[METRICS[j]+"_hi95"]=bounds(bt[:,j])
                results["matrix"].append(row);measures[a]=row
            states[pr]=val
            best=min(HIST,key=lambda a:val[a][0]);reference=dict(CON)
            for a in ARMS:
                for b in dict.fromkeys([PARENT[a],"BJ-P",best]):
                    if a in val:reference.setdefault(a+" minus "+b,{a:1,b:-1})
            for name,c in reference.items():
                if not all(k in val for k in c):continue
                diff=sum(w*val[a] for a,w in c.items());sample=sum(w*bets[a] for a,w in c.items());ie=sum(w*er[a] for a,w in c.items())
                for j in (0,1,7):
                    lo,hi=bounds(sample[:,j])
                    results["paired"].append(dict(dataset=ds,protocol=pr,contrast=name,metric=METRICS[j],estimate=float(diff[j]),
                       low95=lo,high95=hi,resamples=2000,seed=2000,negative_abs_error_contrast_fraction=float((ie<0).mean())))
            keys=sorted((a for a in val if a!="UJ-P"),key=lambda a:(val[a][0],val[a][1],measures[a]["deployment_parameters"]))
            rank=0;last=None
            for j,a in enumerate(keys,1):
                order=(val[a][0],val[a][1],measures[a]["deployment_parameters"])
                if order!=last:rank=j;last=order
                parent=PARENT.get(a,"BJ-P");mae=val[a][0]
                row=dict(dataset=ds,protocol=pr,rank=rank,arm=a,mae=mae,rmse=val[a][1],direct_parent=parent,best_prior_shared=best,
                         gain_target_1=int(mae<{"SHA":70,"SHB":9,"NWPU":80}[ds]),gain_target_2=int(mae<{"SHA":68,"SHB":8.5,"NWPU":75}[ds]))
                for label,b in (("direct",parent),("common","BJ-P"),("historical_best",best)):
                    row[label+"_delta_mae"]=mae-val[b][0];row[label+"_reduction_pct"]=100*(1-mae/val[b][0]);row[label+"_win_fraction"]=float((er[a]<er[b]).mean())
                results["rank_domain"].append(row)
            bands=band(gt)
            for a in val:
                arr=arrs[a];e=arr[:,1]-gt;ae=er[a];parent=PARENT.get(a,"BJ-P")
                def detail(g,m):
                    return dict(dataset=ds,protocol=pr,arm=a,group=g,n=int(m.sum()),cohort_n=n,
                        mae=float(ae[m].mean()) if m.any() else "",underestimate_fraction=float((e[m]<0).mean()) if m.any() else "",
                        abs_error_sum=float(ae[m].sum()),total_mae_contribution=float(ae[m].sum()/n),
                        contribution_delta_vs_parent=float((ae[m]-er[parent][m]).sum()/n),contribution_delta_vs_bjp=float((ae[m]-er["BJ-P"][m]).sum()/n))
                bands_rows=[detail(g,bands==g) for g in GROUPS]
                need(np.isclose(sum(x["total_mae_contribution"] for x in bands_rows),val[a][0],rtol=1e-13),"contributions")
                results["strata"]+=bands_rows
                if ds=="NWPU":
                    for g,mask in (("without_top_gt5",gt<=5000),("gt_over_500",gt>500),("empty35",gt==0)):
                        if g=="empty35":need(mask.sum()==35,"empty cohort")
                        if g=="without_top_gt5":need(mask.sum()==495,"NWPU 495")
                        pred=arr[mask,1];errs=ae[mask]
                        results["nwpu"].append(detail(g,mask)|dict(mean_pred=float(pred.mean()),median_pred=float(np.median(pred)),max_pred=float(pred.max()),
                            max_abs_error=float(errs.max()),mean_abs_error=float(errs.mean()),median_abs_error=float(np.median(errs)),
                            max_single_error_fraction=float(errs.max()/errs.sum()) if errs.sum() else 0.,rmse=float(np.sqrt((e[mask]**2).mean())),game3=float(arr[mask,5].mean())))
        for a in ALL:
            if all(a in states[p] for p in PROTOCOLS):
                vals=states["adaptive"][a]-states["native512"][a];results["protocol_delta"].append(dict(dataset=ds,arm=a,**numdict(METRICS,vals)))
    for p in PROTOCOLS:results["rank_unified"]+=ordering(results["matrix"],p)
    for name,rows in results.items():
        need(bool(rows),"empty statistical output "+name);writecsv(output/(name+".csv"),rows)
    return results
