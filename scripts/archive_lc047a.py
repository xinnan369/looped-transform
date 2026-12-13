"""Archive raw step records and matched development outcomes, including partial runs."""
import json
import traceback
from pathlib import Path
from shutil import copyfile
from types import SimpleNamespace

import numpy as np

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table, save_gzip
from scripts.eval_lc032a import labels, verify_predictions
from scripts.prepare_lc047a import read, read_csv, FREEZE, DEST, ORDER, PREV
from scripts.run_lc026a import archive_training
from scripts.run_lc045a import FIELDS, DENSITY_FIELDS
from scripts.stats_lc041a import checked
from scripts.stats_lc047a import summarize, report


def training(case, ds, target, arm):
    archive_training(case, destination=target, train_images=ds.train_images, arms=(arm,))
    source = case/"training"/arm/"history.json"
    if not source.exists():
        return []
    updates, epochs = [], []
    prefix=[]
    if ds.tag=="NWPU":
        prefix=[r for r in read_csv(PREV/"training/epochs.csv") if r["arm"]==arm[:2]]
    weights = np.array([8]*(ds.steps-1)+[ds.train_images-8*(ds.steps-1)])
    for h in read(source):
        epoch = h["epoch"]
        terms = np.asarray(h["density_recovery_updates"])
        density = np.asarray(h["density_updates"])
        contribution = .1*(density[:,DENSITY_FIELDS.index("density_final_count")] +
                            .25*density[:,DENSITY_FIELDS.index("density_early_count")])
        coef=h["auxiliary_updates"][0][0] if "auxiliary_updates" in h else 1.
        for i,(values,step,rate) in enumerate(zip(terms,h["full_shb_updates"],h["learning_rates"],strict=True),1):
            updates.append(dict(epoch=epoch,batch=i,update=(epoch-1)*ds.steps+i,lr=rate,
                **dict(zip(FIELDS,values,strict=True)),count_contribution=contribution[i-1],
                point_multiplier=coef,point_weighted=coef*values[FIELDS.index("point_objective")],
                point_mid=step[2],point_final=step[3],total=step[0],gradient_norm=step[1]))
        t,p = [float(weights @ density[:,DENSITY_FIELDS.index(f"density_final_{k}_mass")])
               for k in ("target","predicted")]
        sums = dict(zip(FIELDS,terms.sum(0),strict=True))
        empty = int(sums["final_empty_crops"])
        pos = ds.train_images-empty
        error = sum(sums[f"final_{g}_absolute_error_sum"] for g in ("1_58","59_500","over_500"))
        old=prefix[epoch-1] if prefix and epoch<=40 else None
        epochs.append(dict(dataset=ds.tag,arm=arm,epoch=epoch,point_multiplier=coef,
            loss_delta=h["loss"]-float(old["loss"]) if old else None,
            grad_delta=h["gradient_l2"]["mean"]-float(old["grad_l2"]) if old else None,
            mass_delta=density[:,DENSITY_FIELDS.index("density_final_predicted_mass")].mean()-float(old["density_final_predicted_mass"]) if old else None,updates=h["optimizer_updates"],ema_step=h["ema_step"],
            loss=h["loss"],gradient_norm=h["gradient_l2"]["mean"],target=t,predicted=p,mass_ratio=p/t,
            empty_crops=empty,positive_crops=pos,empty_mass=sums["final_empty_predicted_mass"],
            positive_mass=p-sums["final_empty_predicted_mass"],positive_mae=error/pos if pos else None,
            empty_mae=sums["final_empty_absolute_error_sum"]/empty if empty else None,
            crop_sha256=h["crop_order_sha256"],image_sha256=h["image_order_sha256"]))
    if updates:
        table(case/"step_components.csv",updates)
        save_gzip(case/"step_components.csv",target/"step_components.csv.gz")
    return epochs



def archive(run):
    frozen=read(FREEZE)
    fresh={k:{} for k in frozen["datasets"]}
    resources,epochs,errors=[],[],[]
    for name in ("worker.log","worker.exit","worker.started_at","worker.ended_at","scope.json","charged.json","sealed_deployments.json"):
        if (run/name).exists():
            copyfile(run/name,DEST/name)
    for name in ORDER:
        tag,arm=name.split("-",1)
        case,target=run/name,DEST/name
        if not case.exists():
            continue
        target.mkdir()
        for file in ("deployment.json","eval.started_at","eval.ended_at","eval.exit","eval.log"):
            if (case/file).is_file():
                copyfile(case/file,target/file)
        n=frozen["datasets"][tag]["train_images"]
        try:
            if (case/"train.exit").exists():
                epochs.extend(training(case,SimpleNamespace(tag=tag,train_images=n,steps=(n+7)//8),target,arm))
            sealed=case/"training/sealed.json"
            if sealed.exists():
                x=read(sealed)[arm]
                resources.append(dict(dataset=tag,arm=arm,stage="training",seconds=x["seconds"],
                    allocated=x["peak_allocated_bytes"],reserved=x["peak_reserved_bytes"],ms_per_image=None))
            folder=case/"official"
            if not folder.exists():
                continue
            if tag=="NWPU":
                for file in ("binding.json","native_index.jsonl","per_image.csv","resources.json"):
                    if (folder/file).exists():
                        copyfile(folder/file,target/file)
                assets=read(PREV/"assets.json")["records"]["val"]
                verify_predictions(folder,assets,labels(assets))
                fresh[tag][arm]=checked(read_csv(folder/"per_image.csv"),assets)
                info=read(folder/"resources.json")
            else:
                copyfile(folder/(arm+".jsonl"),target/"predictions.jsonl")
                fresh[tag][arm]=[json.loads(line) for line in (target/"predictions.jsonl").read_text().splitlines()]
                info=read(folder/(arm+"_resources.json"))
            resources.append(dict(dataset=tag,arm=arm,stage="evaluation",seconds=info["seconds"],
                allocated=info["peak_allocated_bytes"],reserved=info["peak_reserved_bytes"],
                ms_per_image=1000*info["seconds"]/info["images"]))
        except Exception:
            errors.append(traceback.format_exc())
    for filename,records in (("resources",resources),("mass_trajectory",epochs)):
        if records:
            table(DEST/(filename+".csv"),records)
    lines=["# LC-047A training","",f"{len(epochs)} completed epochs. Full telemetry in each training directory.",
           "","| Arm | E40 mass ratio | E70 | E80 | Max prefix Δloss | Max Δmass | Max Δgrad |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for name in ORDER:
        rows=[r for r in epochs if r["dataset"]+"-"+r["arm"]==name]
        if len(rows)==80:
            cells=[f"{rows[e-1]['mass_ratio']:.6f}" for e in (40,70,80)]
            for k in ("loss_delta","mass_delta","grad_delta"):
                cells.append(f"{max(abs(r[k]) for r in rows[:40]):.8g}" if rows[0][k] is not None else "N/A")
            lines.append("| "+name+" | "+" | ".join(cells)+" |")
    (DEST/"training.md").write_text("\n".join(lines)+"\n")
    status="BLOCKED"
    try:
        if errors or len(epochs)!=320 or len(resources)!=8 or (run/"worker.exit").read_text().strip()!="0":
            raise RuntimeError("Incomplete run. Inspect exit codes and arm logs.")
        out=summarize(frozen,fresh)
        for key,records in out.items():
            table(DEST/(key+".csv"),records)
        outcome=report(out)
        status="READY_FOR_REVIEW"
    except Exception:
        errors.append(traceback.format_exc())
        errors.append((run/"worker.log").read_text(errors="replace")[-3000:])
        outcome="# LC-047A · BLOCKED\n\nPartial evidence retained.\n\n```text\n"+"\n".join(errors).rstrip()+"\n```\n"
    (DEST/"results.md").write_text(outcome)
    write_json(DEST/"evidence.json",dict(status=status,files={p.relative_to(DEST).as_posix():evidence_ref(p)
        for p in sorted(DEST.rglob("*")) if p.is_file() and p.name!=".gitkeep"}))
