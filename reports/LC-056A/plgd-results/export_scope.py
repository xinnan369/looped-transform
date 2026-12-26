"""Publish aggregate LC-056A R2 selected-scope evidence from already sealed files.
No model loading, data-set loading, inference, or training. See README for usage.
The frozen experiment code supplies the registered statistics and step schema.
"""
import argparse, csv, datetime, hashlib, io, json, math, os, shutil, sys, tempfile
from pathlib import Path

PIN="4c1b0c8407b6ff9b4b43e01b57b12237c608cbd0"
REL="36ac55d59ef10132c9de7dfa4df5567078814a23"
CK="ce01830b6778262e5c1e283dae2b58e8f1dc430bae8b80ff6a491e003c240f3b"
ARM="BJ-PLG-D"
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--frozen",type=Path,required=True);ap.add_argument("--run",type=Path,required=True)
    ap.add_argument("--previous",type=Path,required=True);ap.add_argument("--output",type=Path,required=True)
    ns=ap.parse_args(); W,R,S,OUT=[p.resolve() for p in (ns.frozen,ns.run,ns.previous,ns.output)]
    assert W not in OUT.parents and R not in OUT.parents and S not in OUT.parents and OUT not in (W,R,S)
    assert os.environ.get("CUDA_VISIBLE_DEVICES")=="-1" and sys.dont_write_bytecode
    os.chdir(W); sys.path[:0]=[str(W/"src"),str(W)]
    import torch,numpy as np
    from scripts.prepare_lc054a import csvrows,writecsv,load,ref,write,need,SIZES,TRIG
    from scripts.prepare_lc056a import ARMS,STEPS,N,ORDER,FREEZE
    from scripts.eval_lc056a import FIELDS,RES
    from scripts.archive_lc056a import archive_steps
    from scripts.stats_lc056a import stats
    from scripts.lc055a_telemetry import summary as sensors
    from loopcrowd.calibration import json_digest
    need(not torch.cuda.is_initialized(),"GPU must remain unused")
    f=load(FREEZE);ad=load(R/"admission.json");term=load(R/"terminal.json");bar=load(R/"all_training_sealed.json")
    plan=load(R/"selected-continuation.json");hold=load(R/"awaiting-owner.json");old=load(S/"evidence.json")
    for rel,info in old["files"].items():
        need(ref(S/rel)==info,"previous SHA evidence changed: "+rel)
    need(old["status"]=="HELD_AFTER_SHA" and old["training_commit"]==PIN and old["sealed_checkpoint_sha256"]==CK,"previous stage does not match")
    need(hold["checkpoint"]==ref(R/"sha-checkpoint.json")==ref(S/"sha-checkpoint.json") and ref(R/"sha-checkpoint.json")["sha256"]==CK and ref(S/"awaiting-owner.json")==ref(R/"awaiting-owner.json"),"SHA checkpoint changed")
    need(f["status"]=="PASS_CPU_FREEZE" and ad["freeze"]==ref(FREEZE) and ad["revision"]==PIN,"freeze binding")
    for src,info in {**f["source_hashes"],**f["anchors"]}.items():
        need(ref(Path(src))==info,"frozen historical input changed: "+src)
    selected=["SHB/"+ARM,"NWPU/"+ARM];done={"SHA/"+a for a in ARMS}|set(selected)
    allkeys={d+"/"+a for d,a in ORDER};skipped=allkeys-done
    need((term["status"],term["selected_scope_status"],term["scope_release"],term["prior_hold_retained"])==("PARTIAL","COMPLETE_SELECTED",REL,True),"terminal scope")
    need(plan["frozen_execution"]==PIN and plan["release"]==REL and plan["held_checkpoint"]==CK and plan["train_order"]==plan["eval_order"]==selected and set(plan["excluded"])==skipped and plan["hidden_test"] is False,"amended scope")
    disp={k:("COMPLETED" if k in done else "NOT_RUN_OWNER_SCOPE") for k in allkeys}
    need(disp==term["training"]==term["evaluation"]==load(R/"training-status.json")==load(R/"eval-status.json")==bar["training"],"12 dispositions")
    need(set(bar["successful_seals"])==done and all(not (R/k.replace("/","_")).exists() for k in skipped),"unrun group exists")
    prior=load(R/"selected-scope-held-snapshot.json"); ledger=load(R/"resources.json")
    need(len(ledger)==12 and ledger[:8]==prior["resources"] and [(z["dataset"]+"/"+z["arm"],z["phase"]) for z in ledger[8:]]==[(k,p) for p in ("train","eval") for k in selected],"stage order")
    need(sum(z["charged_seconds"] for z in ledger)==term["charged_seconds"]<=64800 and sum(z["charged_seconds"] for z in ledger if z["dataset"]!="NWPU")<=21600 and sum(z["charged_seconds"] for z in ledger if z["dataset"]=="NWPU")<=10800,"budget")
    iso=datetime.datetime.fromisoformat
    per,rr,epochs,gtel,inter,logs,groups=[],[],[],[],[],[],[]
    keycols=("epoch","optimizer_updates","global_step","ema_step","amp_skipped_updates","image_order_sha256","crop_order_sha256","valid_crop_pixels","sampled_gt","overflow_gt","loss","train_seconds","epoch_seconds","peak_train_allocated_bytes","peak_train_reserved_bytes")
    with tempfile.TemporaryDirectory(prefix="lc056-selected-cpu-") as tmp:
        out=Path(tmp)
        for d,a in ORDER:
            k=d+"/"+a;done_cell=k in done; nsteps=STEPS[d]*80 if done_cell else 0
            groups.append(dict(dataset=d,arm=a,training=disp[k],evaluation=disp[k],seed=42 if done_cell else "",epochs=80 if done_cell else 0,optimizer_steps=nsteps,source="sha_checkpoint" if d=="SHA" else "owner_selected" if done_cell else "owner_excluded"))
            if not done_cell:continue
            group=R/(d+"_"+a); epdir=group/"training"/a; seal=bar["successful_seals"][k];e=load(group/"eval-complete.json")
            need(seal["training_commit"]==PIN and seal["epoch"]==80 and seal["ema_step"]==nsteps and seal["parameters"]==1637505 and len(seal["removed"])==6,"deployment seal")
            need(ref(epdir/"last.pt")==seal["checkpoint"] and e["deployment"]==seal["deployment"],"checkpoint or deployment digest differs")
            raw=csvrows(group/"per_image.csv");rs=csvrows(group/"eval-resources.csv")
            need(set(raw[0])==set(FIELDS) and set(rs[0])==set(RES) and len(raw)==2*SIZES[d] and e["per_image"]==ref(group/"per_image.csv") and e["resources"]==ref(group/"eval-resources.csv"),"evaluation integrity")
            need((e["native512"],e["actual1024"],e["reuse"])==(SIZES[d],TRIG[d],SIZES[d]-TRIG[d]),"route counts")
            by={(x["protocol"],x["id"]):x for x in raw}
            need(len(by)==len(raw),"repeated prediction")
            for x in raw:
                need(x["dataset"]==d and x["arm"]==a and x["seed"]=="42","bad row")
                if x["protocol"]=="native512":need(x["source"]=="measured" and int(x["tile_size"])==512,"bad native row")
                else:
                    need(x["protocol"]=="adaptive","unknown protocol");b=by["native512",x["id"]]
                    trg=max(int(x["width"]),int(x["height"]))<=1024
                    need(int(x["trigger"])==trg and all(x[j]==b[j] for j in ("original_gt","cleaned_gt","width","height","trigger")),"cohort")
                    if trg:need(x["source"]=="measured" and int(x["tile_size"])==1024,"missing 1024")
                    else:need(x["source"]=="same_run_512_reused" and int(x["physical_tiles"])==int(x["physical_pixels"])==0 and all(float(x[q])==float(b[q]) for q in ("predicted","game0","game1","game2","game3")),"invalid reuse")
            need(all(z["complete"]=="1" for z in rs),"partial resource rows")
            need(sum(int(z["images"]) for z in rs if z["execution"]=="measured")==SIZES[d]+TRIG[d],"resource counts")
            for p in ("train","eval"):
                z=load(group/(p+"-exit.json"));act=load(group/(p+"-active.json"))
                need(z==next(r for r in ledger if (r["dataset"],r["arm"],r["phase"])==(d,a,p)) and z["status"]=="COMPLETED" and z["exit"]==0 and not z["error"] and z["log"]==ref(group/(p+".log")),"phase/log integrity")
                need(iso(act["started"])<iso(z["ended"]),"phase times")
                logs.append(dict(dataset=d,arm=a,phase=p,started=act["started"],ended=z["ended"],seconds=z["charged_seconds"],rc=0,raw_log_sha256=z["log"]["sha256"],raw_log_bytes=z["log"]["bytes"],exit_sha256=ref(group/(p+"-exit.json"))["sha256"]))
            per.extend(raw);rr.extend(rs)
            if d=="SHA":
                need(ref(S/"groups"/a/"per_image.csv")==e["per_image"] and ref(S/"groups"/a/"eval-resources.csv")==e["resources"] and seal==load(S/"groups"/a/"seal.json"),"SHA previously published data changed")
                continue
            g=out/"groups"/d;g.mkdir(parents=True)
            for n in ("eval-complete.json","train-exit.json","eval-exit.json","per_image.csv","eval-resources.csv","eval-telemetry.csv","train-telemetry.csv"):
                shutil.copyfile(group/n,g/n)
            for p in ("train","eval"):gtel.append(dict(dataset=d,arm=a,phase=p,**sensors(csvrows(g/(p+"-telemetry.csv")))))
            tr=load(group/"training"/"sealed.json")[a];m=load(epdir/"run_manifest.json");hist=load(epdir/"history.json");idx=load(epdir/"checkpoint_index.json")
            need(tr["checkpoint"]==seal["checkpoint"] and tr["model_state_sha256"]==seal["joint"] and tr["training_commit"]==m["git_commit"]==PIN and tr["history"]==ref(epdir/"history.json") and tr["run_manifest"]==ref(epdir/"run_manifest.json"),"source seal")
            need(len(hist)==len(idx)==80==m["completed_epochs"] and m["train_only"] and m["official_forwards"]==m["validation_sweeps"]==0 and m["seed"]==42 and m["global_step"]==nsteps and m["config_sha256"]==f["init"][k]["config_sha256"]==seal["config_sha256"] and m["initial_state_sha256"]==f["init"][k]["initial_sha256"],"E80 acceptance")
            vf=f["exposures"][d]["D"];ex=[]
            for ei,(h,t,z,ix) in enumerate(zip(hist,vf["trace"],vf["interventions"],idx,strict=True),1):
                need(ei==t["epoch"]==h["epoch"]==ix["epoch"] and h["optimizer_updates"]==STEPS[d] and h["global_step"]==h["ema_step"]==STEPS[d]*ei==ix["step"] and h["amp_skipped_updates"]==0,"step count")
                need(json_digest(h["learning_rates"])==t["learning_rates_sha256"] and all(h[j]==t[j] for j in ("crop_order_sha256","image_order_sha256","valid_crop_pixels","sampled_gt","overflow_gt","positive_slots","negative_slots")),"exposure trace")
                need(z["actual_crop_hash"]==h["crop_order_sha256"] and t["padding_pixels"]==N[d]*768**2-h["valid_crop_pixels"],"geometry binding")
                ex.append({j:h[j] for j in keycols}|dict(learning_rates_sha256=t["learning_rates_sha256"],padding_pixels=t["padding_pixels"]))
            need(archive_steps(d,a,hist,g/"step_ledger.csv.gz")==nsteps,"audit trace")
            write(g/"epochs.json",ex);write(g/"checkpoint_index.json",idx);write(g/"deployment_seal.json",seal)
            write(g/"run_summary.json",{j:m[j] for j in ("seed","config_sha256","git_commit","initial_state_sha256","completed_epochs","global_step","updates_per_epoch","official_forwards","validation_sweeps","train_only")}|dict(private_history_ref=tr["history"],private_manifest_ref=tr["run_manifest"],private_local_seal_ref=ref(group/"training"/"sealed.json")))
            write(g/"interventions_by_epoch.json",vf["interventions"])
            count=lambda x:sum(z[x] for z in vf["interventions"]);nt=count("records");nc=count("changed")
            inter.append(dict(dataset=d,arm=a,exposures=nt,triggered=count("triggered"),changed=nc,changed_fraction=nc/nt,geometry_no_intervention=vf["no_intervention"]))
        t2=[z for z in logs if z["dataset"] in ("SHB","NWPU")]
        need(max(iso(z["ended"]) for z in t2 if z["phase"]=="train")<=min(iso(z["started"]) for z in t2 if z["phase"]=="eval"),"all-training barrier")
        need(len(per)==3088 and sum(x["source"]=="same_run_512_reused" for x in per)==494 and sum(z["optimizer_steps"] for z in groups)==47280 and sum(z["epochs"] for z in groups)==480,"stage cardinality")
        for n in ("terminal.json","training-status.json","eval-status.json","all_training_sealed.json"):shutil.copyfile(R/n,out/n)
        writecsv(out/"groups.csv",groups);writecsv(out/"phase_ledger.csv",logs);writecsv(out/"extra_gpu_telemetry.csv",gtel);writecsv(out/"extra_interventions.csv",inter)
        rs=[z for z in csvrows("reports/LC-054A/resources.csv") if z["seed"]=="42"]+csvrows("reports/LC-055A/resources.csv")+rr
        agg=stats(per,rs,out);mm=agg["matrix"];pa=agg["paired"];rank=agg["rank_unified"]
        m={(z["dataset"],z["protocol"],z["arm"]):z for z in mm}
        b={(z["dataset"],z["protocol"],z["contrast"],z["metric"]):z for z in pa}
        # Portable recheck uses independent direct definitions & per-dataset identical bootstrap draws.
        checks=check_numbers(per,m,b,out)
        def ci(d,p,q):
            z=b[d,p,"D - PLG",q];return f"{z['estimate']:+.4f} [{z['low95']:+.4f}, {z['high95']:+.4f}]"
        lines=["# LC-056A R2: owner-selected BJ-PLG-D closeout","","**Selected scope: COMPLETE_SELECTED. Original 12-cell design: PARTIAL (6 completed, 6 deliberately not run).** On the primary native512 protocol, PLG-D lowers MAE vs its direct BJ-PLG parent on all three observed cohorts. This is not an overall win on every measure: NWPU RMSE worsens substantially; the secondary adaptive protocol reverses the MAE direction on SHB.","","The four completed SHA arms and unsuccessful strict <70 native512 checkpoint remain [unchanged](../sha-stage/README.md). The owner then selected only BJ-PLG-D for SHB and NWPU. Neither selection nor this comparison is an independent replication. No new SHA inference, selection of epoch, additional seed, or hidden NWPU test. No proposal to declare the winner of the incomplete four-arm matrix.","","## Primary and secondary outcomes","","Rows use all images and original GT counts. D = BJ-PLG-D; parent = BJ-PLG. Negative paired differences favor D. No mixing of protocols. Intervals: percentile, 2,000 paired draws of sorted image IDs, seed 2000; conditional on training seed 42.",""]
        for p in ("native512","adaptive"):
            lines+=["### "+p,"","| Domain (n) | D MAE / RMSE | Parent MAE / RMSE | D minus parent MAE [95% CI] | D minus parent RMSE [95% CI] | D minus common BJ-P MAE |","|---|---:|---:|---:|---:|---:|"]
            for d in ("SHA","SHB","NWPU"):
                D=m[d,p,ARM];P=m[d,p,"BJ-PLG"];C=m[d,p,"BJ-P"]
                lines.append(f"| {d} ({SIZES[d]}) | {D['mae']:.4f} / {D['rmse']:.4f} | {P['mae']:.4f} / {P['rmse']:.4f} | {ci(d,p,'mae')} | {ci(d,p,'rmse')} | {D['mae']-C['mae']:+.4f} |")
            lines+=[""]
        lines+=["## What changes, and what does not","","- SHA: D does not reach the registered native512 <70 checkpoint; secondary performance cannot pass a primary threshold. SHB: D beats its parent in native512 MAE but not the historical BJ-PG, and worsens vs its parent in adaptive MAE and RMSE.","- NWPU: the registered public 500-image cohort is primary. The large native RMSE increase is material despite the lower MAE. Six images trigger the adaptive route; the other 494 outputs are exact 512 reuses, **not** a second timed measurement.",""]
        for p in ("native512","adaptive"):
            a0=next(z for z in agg["nwpu"] if (z["arm"],z["protocol"],z["group"])==(ARM,p,"empty35"))
            a5=next(z for z in agg["nwpu"] if (z["arm"],z["protocol"],z["group"])==(ARM,p,"without_top_gt5"))
            h5=next(z for z in agg["nwpu"] if (z["arm"],z["protocol"],z["group"])==("BJ-PLG",p,"without_top_gt5"))
            s5=next(z for z in agg["strata"] if (z["dataset"],z["arm"],z["protocol"],z["group"])==("NWPU",ARM,p,">5000"))
            lines+=[f"- NWPU {p}: on the predeclared 495-image sensitivity subset, D vs parent MAE {a5['mae']:.4f} vs {h5['mae']:.4f}, RMSE {a5['rmse']:.4f} vs {h5['rmse']:.4f}. The remaining five >5,000-person images contribute {s5['contribution_delta_vs_parent']:+.4f} to the full-cohort D-minus-parent MAE. Across 35 empty images D predicts mean {a0['mean_pred']:.4f}, median {a0['median_pred']:.4f}, maximum {a0['max_pred']:.4f} (all retained in the primary result)."]
        lines+=["","[All metrics, including GAME/NAE/bias/latency](matrix.csv) · [paired comparisons, intervals and fractions with lower absolute error](paired.csv) · [strata and signed contributions](strata.csv) · [NWPU sensitivities](nwpu.csv) · [same-model protocol deltas](protocol_delta.csv). [Within-domain descriptive ranks](rank_domain.csv) and [three-domain equal-weight descriptive ordering](rank_unified.csv) include **available models only**. For SHB/NWPU the three absent variants have no outcomes; do not infer a four-way winner, launch further training, or claim between-seed robustness.","","## Execution and reproducibility","","- One seed (42), E80 endpoints only; 1,637,505 deployment parameters. SHA: four fits, 12,160 updates, 1,456 rows. Selected continuation: two fits, 35,120 updates, 1,632 rows. Combined: six fits, 480 epochs, 47,280 updates, 3,088 rows, zero AMP skips. Six excluded cells are marked "+chr(96)+"NOT_RUN_OWNER_SCOPE"+chr(96)+" rather than numerical failures. In total 1,544 native512 predictions and 1,050 distinct 1024 evaluations; 494 exact reuses. GPU time incl. scoring: "+f"{term['charged_seconds']:.2f} s; NWPU D train+eval: {sum(z['seconds'] for z in logs if z['dataset']=='NWPU'):.2f} s / 10,800 s budget.","- [Twelve-cell disposition](groups.csv), [stage clocks and source log digests](phase_ledger.csv), [two new groups' per-image tables, training summaries, per-step ledgers, intervention distributions, endpoint and evaluation receipts](groups/), [initial SHA-stage records](../sha-stage/), [two new intervention rates](extra_interventions.csv), [telemetry summary](extra_gpu_telemetry.csv), [terminal receipt](terminal.json), [independent numeric checks](independent_checks.csv), [file hashes](evidence.json).","- Deployment and input hashes, row uniqueness, geometry/GT against frozen historical controls, adaptive reuse, 80-epoch image/crop/LR histories and phase ordering were checked before scoring. The 35-empty, 495-image and density strata do not replace the all-image analysis. No raw images, annotations, training/private archives or checkpoints are included.","","For a statistics-only reproduction from a full repository checkout, see [recompute.py](recompute.py). Full local evidence export: use the pinned project Python with bytecode off and CUDA disabled, then run export_scope.py with --frozen (the original execution checkout), --run (completed local run), --previous (unaltered sha-stage publication), and --output (new directory). Use an unchanged source copy and available pinned dependencies. This is CPU-only; it does not launch training or inference.",""]
        (out/"README.md").write_text("\n".join(lines),encoding="utf8")
        for n in ("export_scope.py","recompute.py"):shutil.copyfile(Path(__file__).parent/n,out/n)
        write(out/"evidence.json",dict(issue=169,pr=170,seed=42,training_revision=PIN,scope_release=REL,sha_stage_commit="e35b2cb150f967e6d43d639cfbf5548ad0390da8",freeze=ref(FREEZE),sha_stage_manifest=ref(S/"evidence.json"),scope="COMPLETE_SELECTED",full_matrix="PARTIAL",executed=sorted(done),excluded=sorted(skipped),source_controls=f["anchors"],sha_stage_rows=1456,continuation_rows=1632,combined_rows=3088,unique_native512=1544,actual_1024=1050,reused_512=494,epochs=480,updates=47280,amp_skips=0,paired_resamples=2000,charged_seconds=term["charged_seconds"],includes_raw_inputs_or_weights=False,files={p.relative_to(out).as_posix():ref(p) for p in sorted(out.rglob("*")) if p.is_file()}))
        need(not torch.cuda.is_initialized(),"GPU context unexpectedly initialized")
        for p in sorted(out.rglob("*")):
            if not p.is_file():continue
            q=OUT/p.relative_to(out);q.parent.mkdir(parents=True,exist_ok=True)
            if q.exists():need(ref(q)==ref(p),"refusing to overwrite different output: "+q.name)
            else:shutil.copyfile(p,q)
        print("PASS: six selected cells, 3088 rows, 47280 updates, 0 AMP skips; CPU-only.")

def check_numbers(per,m,b,out):
    from recompute import independent
    return independent(per,m,b,out)
if __name__=="__main__":main()
