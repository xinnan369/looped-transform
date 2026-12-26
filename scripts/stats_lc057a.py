"""Frozen LC057A statistics: no seed selection, no per-seed/image pooling."""
from collections import defaultdict
from pathlib import Path
import csv,math,numpy as np
from scripts.prepare_lc054a import need,writecsv,csvrows,ref,SIZES,TRIG,COMPARE
from scripts.prepare_lc057a import ROOT,DS,D,U,case,historic_rows,group_old
from scripts.stats_lc054a import METRICS,PROTOCOLS,calc,vectors,band
def finite(x):return float(x) if np.isfinite(x) else 'NA'
def means(values):
    arr=np.array(values,dtype=float)
    return float(np.mean(arr)),float(np.std(arr,ddof=1))
def summarize(rows,out):
    by=defaultdict(dict);metrics=[];paired=[];summary=[];ci=[];strata=[];coverage=[];whole=[]
    for r in rows:
        d,a,s,p=r['dataset'],r['arm'],int(r['seed']),r['protocol'];k=(d,a,s,p);i=r['id']
        need(d in DS and a in (D,U) and s in (42,43,44) and p in PROTOCOLS and i not in by[k],'duplicate/unregistered row')
        by[k][i]=r
    for d in DS:
        ids=sorted(by[d,D,42,'native512']);n=len(ids);need(n==SIZES[d],'historical cohort')
        ground=by[d,D,42,'native512'];gt=np.array([int(ground[i]['original_gt']) for i in ids]);gi=band(gt)
        if d=='NWPU':need(len(gt)==500 and sum(gt<=5000)==495 and sum(gt==0)==35,'NWPU sensitivity counts')
        strata_def={'all':np.ones(n,dtype=bool),'empty':gt==0,'gt1-100':(gt>0)&(gt<=100),'gt101-500':(gt>100)&(gt<=500),'gt501-5000':(gt>500)&(gt<=5000),'gt>5000':gt>5000,'gt>500':gt>500}
        if d=='NWPU':strata_def['exclude_gt>5000']=gt<=5000
        draws=np.random.default_rng(2000).integers(n,size=(2000,n));B={}
        for a in (D,U):
            for s in (42,43,44):
                for p in PROTOCOLS:
                    b=by[d,a,s,p];ok=len(b)==n and set(b)==set(ids)
                    need(not b or ok,'partial result marked complete');coverage.append(dict(dataset=d,arm=a,seed=s,protocol=p,n=len(b),status='SEALED' if ok else 'MISSING'))
                    if not ok:continue
                    for i in ids:
                        rr=b[i];g=ground[i];need(all(rr[k]==g[k] for k in ('width','height','original_gt','cleaned_gt','trigger','id')),'non-identical ID/geometry/GT')
                        if p=='adaptive':
                            rb=by[d,a,s,'native512'][i]
                            if int(rr['trigger']):
                                need((rr['tile_size'],rr['source'])==('1024','measured') and int(rr['physical_tiles'])>0,'adaptive trigger')
                            else:
                                need(rr['source']=='same_run_512_reused' and rr['source_512_row']==f'{d}/{a}/{s}/{i}' and int(rr['physical_tiles'])==int(rr['physical_pixels'])==0 and not rr['end_to_end_ms'] and all(rr[k]==rb[k] for k in (*COMPARE,'mass_error','tiles','valid_pixels','pixels','padding_fraction')),'reuse mismatch')
                        else:need(rr['source']=='measured' and rr['tile_size']=='512' and int(rr['physical_tiles'])>0,'native source')
                    v=vectors(b,ids);val=calc(v,np.arange(n));B[a,s,p]=v
                    metrics.append(dict(dataset=d,arm=a,seed=s,protocol=p,n=n,**{k:finite(x) for k,x in zip(METRICS,val)}))
                    for st,mask in strata_def.items():
                        ix=np.flatnonzero(mask)
                        vv=calc(v,ix) if len(ix) else np.full(len(METRICS),np.nan)
                        strata.append(dict(dataset=d,arm=a,seed=s,protocol=p,stratum=st,n=len(ix),n_positive=int(sum(gt[ix]>0)),**{k:finite(x) for k,x in zip(METRICS,vv)}))
                    measured=[float(r['end_to_end_ms']) for r in b.values() if r['source']=='measured']
                    routed=[float(r['end_to_end_ms']) if r['source']=='measured' else float(by[d,a,s,'native512'][r['id']]['end_to_end_ms']) for r in b.values()]
                    whole.append(dict(dataset=d,arm=a,seed=s,protocol=p,measured_images=len(measured),reused_images=n-len(measured),measured_only_median_ms=np.median(measured),measured_only_p95_ms=np.quantile(measured,.95),routed_median_ms=np.median(routed),routed_p95_ms=np.quantile(routed,.95),routed_mean_ms=np.mean(routed),scope='wall time per image; reused rows borrow own 512 time descriptively, never charged twice'))
        for p in PROTOCOLS:
            vals={};boots={}
            for s in (42,43,44):
                if not all((a,s,p) in B for a in (D,U)):continue
                vals[s]=[calc(B[a,s,p],np.arange(n)) for a in (D,U)]
                b,u=vals[s];delta=b-u
                paired.append(dict(dataset=d,protocol=p,seed=s,n=n,**{'B_'+k:finite(x) for k,x in zip(METRICS,b)},**{'U_'+k:finite(x) for k,x in zip(METRICS,u)},**{'B_minus_U_'+k:finite(x) for k,x in zip(METRICS,delta)}))
                A=np.zeros((2000,3));jj=[0,1,7]
                for start in range(0,2000,100):
                    ix=draws[start:start+100];A[start:start+len(ix)]=(calc(B[D,s,p],ix)-calc(B[U,s,p],ix))[:,jj]
                boots[s]=A
                for j,m in enumerate(('mae','rmse','game3')):
                    lo,hi=np.quantile(A[:,j],[.025,.975]);ci.append(dict(dataset=d,protocol=p,seeds=str(s),metric=m,contrast='B-U',estimate=delta[jj[j]],lo=lo,hi=hi,draws=2000,seed=2000))
            for label,seeds in (('42,43,44',[42,43,44]),('43,44',[43,44])):
                if not all(s in vals for s in seeds):
                    summary.append(dict(dataset=d,protocol=p,seeds=label,metric='mae',B_mean='NA',B_sd='NA',U_mean='NA',U_sd='NA',B_minus_U_mean='NA',B_minus_U_sd='NA',B_wins='NA',ties='NA',B_losses='NA',status='MISSING_PAIR'));continue
                bb=np.array([vals[s][0] for s in seeds]);uu=np.array([vals[s][1] for s in seeds]);v=bb-uu
                for j,m in enumerate(METRICS):
                    bm,bs=means(bb[:,j]);um,us=means(uu[:,j]);dm,ds=means(v[:,j])
                    summary.append(dict(dataset=d,protocol=p,seeds=label,metric=m,B_mean=bm,B_sd=bs,U_mean=um,U_sd=us,B_minus_U_mean=dm,B_minus_U_sd=ds,B_wins=int(sum(v[:,j]<0)) if m!='bias' else 'NA',ties=int(sum(v[:,j]==0)) if m!='bias' else 'NA',B_losses=int(sum(v[:,j]>0)) if m!='bias' else 'NA',status='COMPLETE'))
                av=np.mean([boots[s] for s in seeds],axis=0)
                for j,m in enumerate(('mae','rmse','game3')):
                    lo,hi=np.quantile(av[:,j],[.025,.975]);ci.append(dict(dataset=d,protocol=p,seeds=label,metric=m,contrast='B-U',estimate=v.mean(0)[(0,1,7)[j]],lo=lo,hi=hi,draws=2000,seed=2000))
    tables={'coverage':coverage,'seed_metrics':metrics,'paired':paired,'summary':summary,'ci':ci,'strata':strata,'whole_image_timing':whole}
    for name,data in tables.items():
        if data:writecsv(out/(name+'.csv'),data)
    return tables
def ablations(out):
    arm_order=('BJ','BJ-P','BJ-PL','BJ-PG','BJ-PLG',D);by=defaultdict(dict)
    src={};methods={'BJ':'joint point+density','BJ-P':'P: progressive point weighting','BJ-PL':'P+log-count','BJ-PG':'P+region G','BJ-PLG':'P+log-count+region G',D:'PLG+dense sampling'}
    def add(r,a,i,p,f):
        d=r['dataset'];k=d,a,p
        if i in by[k]:raise ValueError('duplicate historical ablation ID')
        by[k][i]=float(r['predicted']),int(r['original_gt']);src[k]=f
    for tag,arms in [('047',('BJ',)),('054',('BJ-P',)),('055',('BJ-PL','BJ-PG','BJ-PLG'))]:
        stage=Path('reports/LC-'+tag+'A');file=stage/'per_image.csv'
        evidence=__import__('json').loads((stage/'evidence.json').read_text())
        need(ref(file)==evidence['files']['per_image.csv'],'historical ablation evidence')
        for r in csvrows(file):
            if r['arm'] in arms and int(r.get('seed',42))==42:add(r,r['arm'],r.get('id',r.get('image_id')),r.get('protocol','native512'),str(file))
    for d in DS:
        for r in historic_rows(d):add(r,D,r['id'],r['protocol'],str(group_old(d)/'per_image.csv'))
    rows=[];parents={'BJ':None,'BJ-P':'BJ','BJ-PL':'BJ-P','BJ-PG':'BJ-P','BJ-PLG':'BJ-PL','BJ-PLG-D':'BJ-PLG'}
    for d in DS:
        for p in PROTOCOLS:
            ma={};ids=sorted(by[d,D,p]);truth={i:by[d,D,p][i][1] for i in ids}
            for a in arm_order:
                k=(d,a,p);rr=by[k];n=len(rr)
                if n:
                    need(sorted(rr)==ids and all(rr[i][1]==truth[i] for i in ids),'non-aligned ablation')
                    ma[a]=np.mean([abs(rr[i][0]-rr[i][1]) for i in ids])
                par=parents[a]
                rows.append(dict(dataset=d,protocol=p,seed=42,arm=a,factors=methods[a],n=n,mae=ma.get(a,'NA'),comparator=par or 'NA',delta_mae=ma[a]-ma[par] if a in ma and par in ma else 'NA',source=src.get(k,'unavailable for this protocol')))
    writecsv(out/'ablation_seed42.csv',rows);return rows
