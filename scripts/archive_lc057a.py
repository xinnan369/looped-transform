"""Public task-scoped tabular evidence only; image pixels, private paths and weights stay local."""
from pathlib import Path
import json,shutil,numpy as np
from scripts.prepare_lc054a import write,writecsv,ref,need,csvrows
from scripts.prepare_lc057a import *
from scripts.eval_lc057a import FIELDS
from scripts.archive_lc056a import archive_steps
from scripts.stats_lc057a import summarize,ablations
from scripts.lc055a_telemetry import summary as sensor_summary
def read(p):return json.loads(p.read_text())
def paper(out,t,abl,status,bench):
    ls=['# LoopCrowd final locked-model validation','','Technical disposition: **'+status+'**. Lower MAE is better. No search, checkpoint or seed selection. Seed 42 was available during development; seeds 43 and 44 were newly specified.','']
    for p in ('native512','adaptive'):
        ls+=['## '+p,'','| Domain | Fixed seeds | B MAE (mean ± SD) | U MAE (mean ± SD) | Mean paired B−U ± SD | B wins/ties/losses | Image-paired 95% CI |','|---|---|---:|---:|---:|---:|---|']
        for r in t['summary']:
            if r['metric']!='mae' or r['protocol']!=p:continue
            d=r['dataset'];s=r['seeds']
            if r['status']!='COMPLETE':ls.append(f'| {d} | {s} | NA | NA | NA | NA | missing pair |');continue
            v=next(z for z in t['ci'] if (z['dataset'],z['protocol'],z['metric'],z['seeds'])==(d,p,'mae',s))
            ls.append('| {} | {} | {:.3f} ± {:.3f} | {:.3f} ± {:.3f} | {:+.3f} ± {:.3f} | {}/{}/{} | [{:+.3f}, {:+.3f}] |'.format(d,s,r['B_mean'],r['B_sd'],r['U_mean'],r['U_sd'],r['B_minus_U_mean'],r['B_minus_U_sd'],r['B_wins'],r['ties'],r['B_losses'],v['lo'],v['hi']))
        ls+=['']
    full=[r for r in t['summary'] if (r['seeds'],r['metric'],r['protocol'],r['status'])==('42,43,44','mae','native512','COMPLETE')]
    ls+=['## Scope of the observed effect','']
    for r in full:
        label='lower MAE in all three paired seeds' if r['B_wins']==3 else 'no uniform shared-model advantage' if r['B_losses']<3 else 'higher MAE in all three paired seeds'
        ls.append(f"- {r['dataset']}: {label}; signed mean B−U {r['B_minus_U_mean']:+.3f}.")
    ls+=['','Intervals are conditional on the fixed fitted models and common sorted image IDs; they are not seed-population confidence intervals. This is a three-seed study with public evaluation only. Never exclude the five extreme NWPU images from its primary outcome. GAME, extreme and empty strata are diagnostic, not an accuracy veto. See paired.csv, ci.csv and strata.csv.','',
        '## Historical seed-42 ablation (not a three-seed result)','','|Domain|Protocol|Arm|Comparator|MAE|Difference|','|---|---|---|---|---:|---:|']
    for r in abl:ls.append('| {} | {} | {} | {} | {} | {} |'.format(r['dataset'],r['protocol'],r['arm'],r['comparator'],r['mae'] if r['mae']=='NA' else f"{r['mae']:.3f}",r['delta_mae'] if r['delta_mae']=='NA' else f"{r['delta_mae']:+.3f}"))
    ls+=['','## Deployment','','1,637,505 vs 2,969,793 parameters: sharing removes 1,332,288 (44.86%). This does not imply a 44.86% reduction in latency or dense FLOPs. See whole_image_timing.csv for measured per-image and descriptive reconstructed routed latency; copied rows never count as measured executions.','','|Arm|Precision|parameters|FP32 bytes|512 dense FLOPs|pooled median ms|pooled p95 ms|tiles/s|peak allocated/reserved MiB|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for v in bench:ls.append('| {arm} | {precision} | {parameters} | {fp32_parameter_bytes} | {dense_flops} | {median_ms:.3f} | {p95_ms:.3f} | {tiles_per_s:.2f} | {alloc_mib:.1f}/{reserved_mib:.1f} |'.format(**v))
    if not bench:ls.append('| NA | NA | NA | NA | NA | NA | NA | NA | not measured |')
    (out/'paper_tables.md').write_text('\n'.join(ls)+'\n')
def archive():
    need((ROOT/'terminal.json').is_file(),'no mid-run analysis'); f=load(FREEZE);end=read(ROOT/'terminal.json');ledger=read(ROOT/'resources.json') if (ROOT/'resources.json').exists() else []
    out=DEST/'results';need(not out.exists(),'never overwrite an existing report');out.mkdir()
    clean=[{k:v for k,v in rec.items() if k!='error'} for rec in ledger];write(out/'ledger.json',clean)
    total=sum(v['charged_seconds'] for v in ledger)
    sh=sum(v['charged_seconds'] for v in ledger if v['dataset']!='NWPU' and v['phase']!='efficiency')
    en=sum(v['charged_seconds'] for v in ledger if v['phase']=='efficiency')
    pools={key(d,a,s):sum(v['charged_seconds'] for v in ledger if (v['dataset'],v['arm'],v['seed'])==(d,a,s)) for d,a,s in ORDER if d=='NWPU'}
    status=end['status'];breach=sh>20000 or en>1800 or any(t>13000 for t in pools.values()) or total>86800
    if breach:status='BLOCKED'
    write(out/'terminal.json',dict(status=status,phase_status={k:end.get(k) for k in ('training','evaluation','efficiency')},terminal_receipt=ref(ROOT/'terminal.json'),total_gpu_s=total,shanghai_s=sh,nwpu_s=pools,efficiency_s=en,budget_breach=breach))
    raw=[];groups=[];all_new=[];sealed={};tel=[]
    for d in DS:raw+=historic_rows(d)
    if (ROOT/'all_training_sealed.json').exists():shutil.copyfile(ROOT/'all_training_sealed.json',out/'all_training_sealed.json')
    for d,a,s in ORDER:
        k=key(d,a,s);loc=case(d,a,s);o=out/'groups'/k;o.mkdir(parents=True);training=end['training'].get(k,'NOT_RUN');ev=end.get('evaluation',{}).get(k,'NOT_RUN')
        for rec in [r for r in ledger if (r['dataset'],r['arm'],r['seed'])==(d,a,s)]:
            stage=rec['phase'];log=loc/(stage+'.log');need(ref(log)==rec['log'],'raw execution log mismatch')
            tp=loc/(stage+'-telemetry.csv')
            if tp.is_file():shutil.copyfile(tp,o/tp.name);tel.append(dict(dataset=d,arm=a,seed=s,phase=stage,**sensor_summary(csvrows(tp))))
            write(o/(stage+'-exit.json'),{k:v for k,v in rec.items() if k!='error'}|{'local_receipt':ref(loc/(stage+'-exit.json'))})
        hist=loc/'training'/a/'history.json';epochs=read(hist) if hist.is_file() else [];ct=archive_steps(d,a,epochs,o/'step_ledger.csv.gz') if epochs else 0
        units=f['exposure'][d][str(s)]
        ep=[]
        for j,h in enumerate(epochs):
            expect=units['trace'][j];need(all(h[k]==expect[k] for k in ('crop_order_sha256','image_order_sha256','valid_crop_pixels','sampled_gt','overflow_gt','positive_slots','negative_slots')),'epoch actual exposure')
            ep.append({k:h[k] for k in ('epoch','optimizer_updates','global_step','ema_step','amp_skipped_updates','peak_train_allocated_bytes','peak_train_reserved_bytes')}|expect|{'verified_dataloader_intervention':units['interventions'][j]})
        if ep:write(o/'epochs.json',ep)
        if training=='COMPLETED':
            proof=read(loc/'deployment_seal.json');need(len(epochs)==80 and ct==STEPS[d]*80,'missing updates');sealed[k]=proof;write(o/'deployment_seal.json',proof)
            ck=loc/'training'/a/'checkpoint_index.json';write(o/'checkpoint_index.json',[{col:v for col,v in i.items() if col in ('epoch','step','sha256')} for i in read(ck)])
        if ev=='COMPLETED':
            rec=read(loc/'eval-complete.json');need(rec['per_image']==ref(loc/'per_image.csv') and rec['resources']==ref(loc/'eval-resources.csv') and rec['deployment']==sealed[k]['deployment'],'eval evidence')
            rr=csvrows(loc/'per_image.csv');raw+=rr;all_new+=rr
            for nm in ('eval-complete.json','eval-resources.csv'):shutil.copyfile(loc/nm,o/nm)
        groups.append(dict(dataset=d,arm=a,seed=s,training=training,evaluation=ev,epochs=len(epochs),updates=ct))
    writecsv(out/'groups.csv',groups);writecsv(out/'per_image.csv',raw,FIELDS)
    if tel:writecsv(out/'telemetry_summary.csv',tel)
    if status=='READY_FOR_REVIEW':
        need(len(raw)==11976 and len(all_new)==9980 and sum(r['source']=='measured' and r['protocol']=='native512' for r in all_new)==4990 and sum(r['source']=='measured' and r['protocol']=='adaptive' for r in all_new)==2520 and sum(r['source']=='same_run_512_reused' for r in all_new)==2470,'inference ledger')
        need(sum(v['epochs'] for v in groups)==1200 and sum(v['updates'] for v in groups)==190800,'training ledger')
    t=summarize(raw,out);ab=ablations(out);bench=[];profile=case('SHA','PROFILE',43)
    if end.get('efficiency')=='COMPLETED':
        rec=read(profile/'profile-complete.json');o=out/'efficiency';o.mkdir()
        for nm in ('measurements.csv','repeats.csv','profile-complete.json','efficiency-telemetry.csv'):shutil.copyfile(profile/nm,o/nm)
        ms=csvrows(o/'measurements.csv');reps=csvrows(o/'repeats.csv')
        need(len(ms)==1200 and len(reps)==12 and ref(o/'measurements.csv')==rec['measurement'] and ref(o/'repeats.csv')==rec['repeats'],'profile ledger')
        for a in (D,U):
            for p in ('bf16','fp32'):
                rows=[r for r in reps if r['arm']==a and r['precision']==p];times=[float(r['ms']) for r in ms if r['arm']==a and r['precision']==p]
                need(len(times)==300 and len(rows)==3,'profile cell')
                bench.append({k:rows[0][k] for k in ('arm','precision','parameters','fp32_parameter_bytes','dense_flops')}|dict(median_ms=float(np.median(times)),p95_ms=float(np.quantile(times,.95)),tiles_per_s=1000/float(np.mean(times)),alloc_mib=max(int(z['peak_allocated_bytes']) for z in rows)/2**20,reserved_mib=max(int(z['peak_reserved_bytes']) for z in rows)/2**20))
        writecsv(o/'summary.csv',bench)
    paper(out,t,ab,status,bench)
    checklist=['# Future NWPU official-evaluation checklist (not executed)','', 'Only model identifiers and hashes. Do not access a hidden split, generate hidden predictions, upload, or submit to an evaluation server under this task.','',
        'Predesignation: seed 42, E80, reconstructed EMA parameters + live BN, six point tensors removed, final density only, native512 overlap128 fractional region ownership BF16 B1. Confirm eligibility and separate approval before any future official action.','']
    for a in (D,U):
        v=f['history']['NWPU']['seal'] if a==D else sealed.get(key('NWPU',a,42))
        loc=('~/loopcrowd-lc056a-run-01/NWPU_'+D if a==D else '~/loopcrowd-lc057a-run-01/'+key('NWPU',a,42))+'/training/'+a+'/last.pt'
        checklist.append(f"- {a}: local run identifier {loc}; checkpoint SHA-256 {v['checkpoint']['sha256'] if v else 'NA'}; pruned deployment state {v['deployment'] if v else 'NA'}.")
    (out/'nwpu_checklist.md').write_text('\n'.join(checklist)+'\n')
    write(out/'evidence.json',dict(status=status,new_completed_epochs=sum(v['epochs'] for v in groups),new_completed_updates=sum(v['updates'] for v in groups),hidden_tests=0,checkpoint_uploads=0,files={str(p.relative_to(out)):ref(p) for p in sorted(out.rglob('*')) if p.is_file()}))
    print(status,len(all_new),'new rows',total,'charged GPU s')
if __name__=='__main__':archive()
