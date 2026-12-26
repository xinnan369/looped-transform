"""Rebuild the held SHA snapshot ONLY from existing local, sealed LC-056A R2 records.
Run inside the original freeze checkout with the pinned project Python and PYTHONPATH=src:.
CPU only. Not a launch/continuation/archive-terminal command. Writes only to this file's directory.
"""
import csv, hashlib, json, math, os, shutil, tempfile
from pathlib import Path
import numpy as np
from scripts.prepare_lc054a import csvrows, writecsv, load, ref, write, need, git
from scripts.prepare_lc056a import ARMS, ROOT, FREEZE, STEPS, N
from scripts.eval_lc056a import FIELDS, RES
from scripts.archive_lc056a import archive_steps
from scripts.stats_lc056a import stats
from scripts.lc055a_telemetry import summary as sensors
from loopcrowd.calibration import json_digest

PIN = "4c1b0c8407b6ff9b4b43e01b57b12237c608cbd0"
CK = "ce01830b6778262e5c1e283dae2b58e8f1dc430bae8b80ff6a491e003c240f3b"
OUT = Path(__file__).resolve().parent

def main():
    import torch
    need(os.environ.get("CUDA_VISIBLE_DEVICES") == "-1" and not torch.cuda.is_initialized(),"CPU-only")
    need(git("rev-parse","HEAD") == PIN and (Path.cwd()/"reports/LC-056A/freeze.json").exists(),"use pinned source checkout")
    ck=load(ROOT/"sha-checkpoint.json"); hold=load(ROOT/"awaiting-owner.json")
    need(ref(ROOT/"sha-checkpoint.json")["sha256"]==CK and hold["checkpoint"]==ref(ROOT/"sha-checkpoint.json"),"changed checkpoint")
    need(hold["unstarted"]==8 and hold["status"]=="HELD_AFTER_SHA" and ck["proceed_automatically"] is False,"not held")
    need(not any((ROOT/p).exists() for p in ["terminal.json","owner-continuation.json","continuation-claimed.json","all_training_sealed.json"]),"batch state changed")
    need(not (OUT/"evidence.json").exists(),"destination already published")
    f=load(FREEZE); adm=load(ROOT/"admission.json"); seal=load(ROOT/"sha_training_sealed.json"); ledger=load(ROOT/"resources.json")
    expected={"SHA/"+a:"COMPLETED" for a in ARMS}
    need(adm["revision"]==PIN and adm["freeze"]==ref(FREEZE) and seal["training"]==expected,"invalid freeze/barrier")
    need(load(ROOT/"training-status.json")==expected==load(ROOT/"eval-status.json") and seal["complete_training_dispositions"]==4,"incomplete")
    need(len(ledger)==8 and [(r["dataset"],r["arm"],r["phase"]) for r in ledger]==[("SHA",a,p) for p in ("train","eval") for a in ARMS],"not a single paired SHA stage")
    need(not any((ROOT/(d+"_"+a)).exists() for d in ("SHB","NWPU") for a in ARMS),"held domain was started")
    per=[]; resources=[]; groups=[]; checks=[]; times=[]; gpu=[]; events=[]; ints=[]
    for a in ARMS:
        group=ROOT/("SHA_"+a); train=group/"training"/a; out=OUT/"groups"/a; out.mkdir(parents=True,exist_ok=True)
        idx=load(train/"checkpoint_index.json"); hist=load(train/"history.json")
        m=load(train/"run_manifest.json"); c=seal["successful_seals"]["SHA/"+a]
        need(len(idx)==len(hist)==80 and m["completed_epochs"]==80 and m["global_step"]==3040 and m["seed"]==42,"incomplete E80")
        need(c["epoch"]==80 and c["ema_step"]==3040 and c["parameters"]==1637505 and len(c["removed"])==6 and c["training_commit"]==m["git_commit"]==PIN,"model binding")
        need(m["config_sha256"]==f["init"]["SHA/"+a]["config_sha256"] and m["initial_state_sha256"]==f["init"]["SHA/"+a]["initial_sha256"],"init")
        need(m["validation_sweeps"]==0 and m["official_forwards"]==0 and m["train_only"] is True,"test peeking")
        need(ref(train/"last.pt")==c["checkpoint"],"last checkpoint hash changed")
        ep=[]; v=f["exposures"]["SHA"][a[-1]]
        for i,(h,t,z,ix) in enumerate(zip(hist,v["trace"],v["interventions"],idx,strict=True),1):
            need(i==t["epoch"]==h["epoch"]==ix["epoch"] and h["optimizer_updates"]==38 and h["global_step"]==38*i==ix["step"] and h["amp_skipped_updates"]==0,"epoch receipt")
            need(json_digest(h["learning_rates"])==t["learning_rates_sha256"] and all(h[k]==t[k] for k in ("crop_order_sha256","image_order_sha256","valid_crop_pixels","sampled_gt","overflow_gt","positive_slots","negative_slots")),"trace mismatch")
            padding=int(N["SHA"]*768**2-h["valid_crop_pixels"]); need(padding==t["padding_pixels"],"padding")
            ep.append({k:h[k] for k in ("epoch","optimizer_updates","global_step","ema_step","amp_skipped_updates","image_order_sha256","crop_order_sha256","valid_crop_pixels","sampled_gt","overflow_gt","loss","train_seconds","epoch_seconds","peak_train_allocated_bytes","peak_train_reserved_bytes")}|dict(padding_pixels=padding,learning_rates_sha256=t["learning_rates_sha256"],r2_dynamic_groups=h.get("r2_dynamic_groups")))
        need(archive_steps("SHA",a,hist,out/"step_ledger.csv.gz")==3040,"loss tracking")
        write(out/"epochs.json",ep);shutil.copyfile(train/"checkpoint_index.json",out/"checkpoint_index.json")
        write(out/"seal.json",c);write(out/"run_summary.json",{k:m.get(k) for k in ("seed","config_sha256","git_commit","initial_state_sha256","completed_epochs","global_step","updates_per_epoch","official_forwards","validation_sweeps","train_only")}|dict(history_file=ref(train/"history.json"),checkpoint_index_file=ref(train/"checkpoint_index.json"),run_manifest_file=ref(train/"run_manifest.json")))
        for stage in ("train","eval"):
            fact=next(r for r in ledger if (r["arm"],r["phase"])==(a,stage));ex=group/(stage+"-exit.json")
            need(fact==load(ex) and fact["status"]=="COMPLETED" and fact["exit"]==0 and fact["error"]=="" and fact["log"]==ref(group/(stage+".log")),"failed or changed log")
            act=load(group/(stage+"-active.json"));need(isinstance(act["started"],str),"stage start")
            times.append(dict(dataset="SHA",arm=a,phase=stage,started_utc=act["started"],ended_utc=fact["ended"],seconds=fact["charged_seconds"],status=fact["status"],exit=fact["exit"],log_bytes=fact["log"]["bytes"],log_sha256=fact["log"]["sha256"],exit_receipt_sha256=ref(ex)["sha256"]))
            tele=group/(stage+"-telemetry.csv");shutil.copyfile(tele,out/tele.name);gpu.append(dict(arm=a,phase=stage,**sensors(csvrows(tele))))
        e=load(group/"eval-complete.json");rr=csvrows(group/"per_image.csv");rs=csvrows(group/"eval-resources.csv")
        need(ref(group/"per_image.csv")==e["per_image"]==ck["results"][a]["per_image"] and ref(group/"eval-resources.csv")==e["resources"] and e["deployment"]==c["deployment"],"per-image or deploy mismatch")
        need((e["native512"],e["actual1024"],e["reuse"])==(182,182,0) and len(rr)==364 and len(rs)==2 and set(rr[0])==set(FIELDS) and set(rs[0])==set(RES),"routing/field whitelist")
        need(all(x["source"]=="measured" and x["seed"]=="42" and x["arm"]==a and x["dataset"]=="SHA" and x["trigger"]=="1" for x in rr),"routing membership")
        need(all(x["execution"]=="measured" and x["complete"]=="1" and int(x["images"])==182 for x in rs),"resource incomplete")
        for fname in ("per_image.csv","eval-resources.csv","eval-complete.json","train-exit.json","eval-exit.json"):
            shutil.copyfile(group/fname,out/fname)
        before=sum(x["records"] for x in v["interventions"]);after=sum(x["changed"] for x in v["interventions"])
        ints.append(dict(dataset="SHA",arm=a,images_per_epoch=N["SHA"],epochs=80,exposures=before,crops_changed=after,fraction_changed=after/before,trace_type=a[-1],paired_with_frozen=True))
        groups.append(dict(dataset="SHA",arm=a,status="COMPLETED",training="COMPLETED",evaluation="COMPLETED",epochs=80,updates=3040))
        per+=rr;resources+=rs
    for d in ("SHB","NWPU"):
        groups.extend(dict(dataset=d,arm=a,status="HELD_NOT_STARTED",training="NOT_RUN",evaluation="NOT_RUN",epochs=0,updates=0) for a in ARMS)
    need(len(per)==1456 and sum(x["updates"] for x in groups)==12160 and sum(x["epochs"] for x in groups)==320,"stage totals")
    for name in ("sha-checkpoint.json","awaiting-owner.json","sha_training_sealed.json","training-status.json","eval-status.json"):
        shutil.copyfile(ROOT/name,OUT/name)
    writecsv(OUT/"groups.csv",groups);writecsv(OUT/"interventions.csv",ints);writecsv(OUT/"raw_log_receipts.csv",times)
    writecsv(OUT/"gpu_telemetry_summary.csv",gpu);writecsv(OUT/"resources.csv",resources,RES);writecsv(OUT/"per_image.csv",per,FIELDS)
    historical=[r for r in csvrows("reports/LC-054A/resources.csv") if r["seed"]=="42"]+csvrows("reports/LC-055A/resources.csv")
    with tempfile.TemporaryDirectory() as temp:
        summary=stats(per,historical+resources,Path(temp))
    for k in ("matrix","paired","protocol_delta","strata","rank_domain","coverage"):
        rows=[x for x in summary[k] if x["dataset"]=="SHA"];writecsv(OUT/(k+".csv"),rows)
    lookup={(p,a):next(x for x in summary["matrix"] if x["dataset"]=="SHA" and x["arm"]==a and x["protocol"]==p)
            for p in ("native512","adaptive") for a in ("BJ-PLG","BJ-P",*ARMS)}
    direct=[x for x in summary["paired"] if x["dataset"]=="SHA" and x["metric"]=="mae"]
    for a in ARMS:
        leaf=ck["results"][a]; need(abs(lookup["native512",a]["mae"]-leaf["native512_mae"])<1e-11,"checkpoint replay MAE")
        rows=[x for x in direct if x["contrast"]==a+" minus BJ-PLG" and x["protocol"]=="native512"]
        if not rows: rows=[x for x in direct if x["contrast"]=={"BJ-PLG-S":"PLG-S - PLG","BJ-PLG-D":"D - PLG","BJ-PLG-A":"A - PLG"}.get(a) and x["protocol"]=="native512"]
        need(rows and np.allclose([rows[0]["estimate"],rows[0]["low95"],rows[0]["high95"]],[leaf["delta_from_historical_best"],*leaf["paired95"]],rtol=0,atol=1e-11),"checkpoint paired interval replay")
    charge=sum(x["charged_seconds"] for x in ledger)
    text=["# LC-056A R2: SHA results at the owner checkpoint","",
       "**Status: HELD_AFTER_SHA, not a final three-domain result.** All four SHA arms finished E80 and both evaluations once on seed 42. The best registered native512 MAE was **71.1880 (BJ-PLG-S)**, down 0.8395 from prior best 72.0275. No arm reached the strict <70 checkpoint; SHB and NWPU (eight groups) remain unstarted pending the owner’s decision, not cancelled. No other arm, seed, epoch or protocol was chosen for reporting.","",
       "| SHA method | Native512 MAE ↓ | Change vs prior best (paired 95% CI) | Adaptive MAE ↓ |","|---|---:|---:|---:|"]
    for a in ("BJ-P","BJ-PLG"):
        text.append(f"| {a} (historical) | {lookup['native512',a]['mae']:.4f} | {'reference' if a=='BJ-PLG' else 'common baseline'} | {lookup['adaptive',a]['mae']:.4f} |")
    for a in sorted(ARMS,key=lambda a:lookup["native512",a]["mae"]):
        leaf=ck["results"][a]; lo,hi=leaf["paired95"];text.append(f"| {a} | {leaf['native512_mae']:.4f} | {leaf['delta_from_historical_best']:+.4f} [{lo:+.4f}, {hi:+.4f}] | {lookup['adaptive',a]['mae']:.4f} |")
    text+=["","Negative differences favor the new arm. All four paired intervals vs the historical best contain zero. Intervals resample the same sorted 182 test image IDs 2,000 times (bootstrap seed 2000); they do not represent variation across training seeds. Adaptive is a separately reported secondary protocol; no protocol mixing. No three-domain ranking, replication nomination, or cross-domain claim is possible from this stage.","",
        "## Coverage and evidence", "",
        f"- Four independent E80 fits from the frozen initializations: 320 epochs, 12,160 updates, zero AMP skips. Eight completed train/eval phase receipts; {charge:.2f} charged seconds including evaluation. All four E80 endpoints were sealed before any evaluation.",
        "- 182 SHA test images per method per protocol: 728 measured native512 rows and 728 measured adaptive1024 rows; all 182 SHA images qualify for 1024. No reused SHA rows. Exact source rows and SHA-256 receipts are retained per group. No raw image, annotation, model weight or private staging path is published.",
        "- [Full status matrix](groups.csv), [per-image results](per_image.csv), [performance and resource metrics](matrix.csv), [complete paired contrasts and intervals](paired.csv), [stratification](strata.csv), [SHA rankings](rank_domain.csv), [protocol deltas](protocol_delta.csv), [crop intervention rates](interventions.csv), [GPU telemetry](gpu_telemetry_summary.csv), [durations and raw log digests](raw_log_receipts.csv).",
        "- [Sealed checkpoint comparison](sha-checkpoint.json), [owner hold](awaiting-owner.json), [all SHA model fingerprints](sha_training_sealed.json), [content manifest](evidence.json), [registered design](../protocol.md). Original implementation/freeze stays pinned; this is a read-only export of existing results, not a training/evaluation rerun, terminal closeout or authorization to resume.",
        "- Method controls and row-by-row definitions are in the frozen protocol. The four groups receive equal training budgets, not four seeds. Programmatic rebuild: from the original frozen checkout, run this exporter in a fresh snapshot directory with the project interpreter, PYTHONPATH=src:. and CUDA_VISIBLE_DEVICES=-1. It reads the already sealed local results only."]
    (OUT/"README.md").write_text("\n".join(text)+"\n",encoding="utf-8")
    write(OUT/"evidence.json",dict(issue=169,pr=170,scope="SHA_STAGE_ONLY",status="HELD_AFTER_SHA",terminal=False,training_commit=PIN,
        seed=42,completed_arms=list(ARMS),unstarted_groups=8,epochs=320,optimizer_updates=12160,amp_skips=0,cohort_n=182,new_rows=1456,unique_native512=728,unique_1024=728,reused=0,
        charge_s=charge,raw_inputs_or_models_in_git=False,freeze=ref(FREEZE),sealed_checkpoint_sha256=CK,
        files={p.relative_to(OUT).as_posix():ref(p) for p in sorted(OUT.rglob("*")) if p.is_file() and p.name!="evidence.json"}))
    print("SHA_STAGE_EXPORTED",1456,len(times),charge,flush=True)

if __name__=="__main__":main()
