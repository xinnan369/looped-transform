"""Archive LC-049A including stopped arms. Rehearse with LC-040A in a temporary tree."""
import json
import gzip
import tempfile
import traceback
from pathlib import Path
from shutil import copyfile

import numpy as np
from loopcrowd.density_regression import FIELDS as DENSITY_FIELDS
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.run_lc026a import archive_training
from scripts.run_lc030a import BY_TAG
from scripts.run_lc046a import FIELDS, rows, REF
from types import SimpleNamespace
from scripts.prepare_lc049a import read, DEST, FREEZE, ORDER, DATASETS, NW, PREV
from scripts.eval_lc032a import labels, verify_predictions
from scripts.stats_lc041a import checked
from scripts.gate_lc049a import ARM,A,B,allowed
from scripts.stats_lc049a import summarize, report


def training(case, ds, target, arm):
    archive_training(case, destination=target, train_images=ds.train_images, arms=(arm,))
    source = case/"training"/arm/"history.json"
    if not source.exists():
        return []
    weights = [8]*(ds.steps-1)+[ds.train_images-8*(ds.steps-1)]
    pred = "density_final_predicted_mass"
    updates, epochs = [], []
    for h in read(source):
        epoch = h["epoch"]

        terms = np.asarray(h["auxiliary_updates"])
        d = np.asarray(h["density_updates"])
        mass = d[:, DENSITY_FIELDS.index(pred)]
        target_mass = d[:, DENSITY_FIELDS.index("density_final_target_mass")]
        for i, (values, step, rate) in enumerate(zip(terms, h["full_shb_updates"], h["learning_rates"], strict=True), 1):
            updates.append({"epoch": epoch, "batch": i, "update": (epoch-1)*ds.steps+i, "lr": rate,
                **dict(zip(FIELDS, values, strict=True)), "total": step[0], "pred_mass": mass[i-1],
                "target_mass": target_mass[i-1], "gradient_norm": step[1]})
        epochs.append({"dataset": ds.tag, "epoch": epoch, "updates": h["optimizer_updates"], "ema_step": h["ema_step"],
            **dict(zip(FIELDS, terms.mean(0), strict=True)), "loss": h["loss"], "gradient_norm": h["gradient_l2"]["mean"],
            "mass_batch_mean": mass.mean(), "target_batch_mean": target_mass.mean(),
            "arm":arm, "mass_ratio":float(np.dot(weights,mass)/np.dot(weights,target_mass)),
            "crop_sha256": h["crop_order_sha256"], "image_sha256": h["image_order_sha256"]})
    if updates:
        table(target/"auxiliary_updates.csv", updates)
    return epochs


def snapshot(run,frozen,record):
    path=run/"stage_a_archive"
    path.mkdir()
    archive(run,path,frozen,stage_only=True)
    info=read(path/"evidence.json")
    assert info["status"]=="READY_FOR_REVIEW"
    assert read(path/"stage_a_decision.json")==record
    for name,ref in info["files"].items():
        assert evidence_ref(path/name)==ref
    write_json(run/"stage_a_inventory.json",info)


def archive(run, destination=DEST, frozen=None, stage_only=False):
    frozen=frozen or read(FREEZE)
    fresh={k:{} for k in frozen["datasets"]}
    resources,epochs,errors=[],[],[]
    extra=(run/B).exists()
    active=ORDER if extra else A
    for name in ("stage_a_decision.json","stage_a_inventory.json","stage_a_scope.json","stage_a_seals.json","worker.log","worker.exit","worker.started_at","worker.ended_at","scope.json","charged.json","sealed_deployments.json"):
        if (run/name).exists():
            copyfile(run/name,destination/name)
    for name in ORDER:
        tag,arm=name.split("-",1)
        case,target=run/name,destination/name
        if not case.exists():
            continue
        target.mkdir()
        for file in ("deployment.json","eval.started_at","eval.ended_at","eval.exit","eval.log"):
            if (case/file).is_file():
                copyfile(case/file,target/file)
        write_json(target/"source.json",frozen["datasets"][tag]["plans"][arm])
        try:
            if (case/"train.exit").exists():
                epochs.extend(training(case,BY_TAG[tag] if tag!="NWPU" else SimpleNamespace(tag=tag,steps=389,train_images=3109),target,arm))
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
                assets=read(NW/"assets.json")["records"]["val"]
                verify_predictions(folder,assets,labels(assets))
                fresh[tag][arm]=checked(rows(folder/"per_image.csv"),assets)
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
    for r in rows(REF/"resources.csv"):
        n=BY_TAG[r["dataset"]].test_images
        resources.append(dict(dataset=r["dataset"],arm="BJ-P",stage=r["stage"],seconds=float(r["seconds"]),
            allocated=int(r["peak_allocated_bytes"]),reserved=int(r["peak_reserved_bytes"]),
            ms_per_image=1000*float(r["seconds"])/n if r["stage"]=="evaluation" else None))
    for filename,records in (("resources",resources),("mass_trajectory",epochs)):
        if records:
            table(destination/(filename+".csv"),records)
    lines=["# LC-049A training","",f"{len(epochs)} completed epochs. Full telemetry in each training directory.",
           "","| Arm | E40 mass ratio | E70 | E80 |",
           "|---|---:|---:|---:|"]
    for name in ORDER:
        history=[r for r in epochs if r["dataset"]+"-"+r["arm"]==name]
        if len(history)==80:
            cells=[f"{history[e-1]['mass_ratio']:.6f}" for e in (40,70,80)]
            lines.append("| "+name+" | "+" | ".join(cells)+" |")
    (destination/"training.md").write_text("\n".join(lines)+"\n")
    if not (destination/"stage_a_decision.json").exists():
        write_json(destination/"stage_a_decision.json",dict(complete=False,decision="BLOCKED"))
    if not (destination/"scope.json").exists():
        write_json(destination/"scope.json",dict(NWPU_BJ_P_B="NOT_RUN",NWPU_BJ_P_BW="PARTIAL" if extra else "NOT_RUN",
            completed_epochs=len(epochs),completed_epoch_updates=sum(r["updates"] for r in epochs)))
    status="BLOCKED"
    try:
        if errors or len(epochs)!=80*len(active) or len(resources)!=4+2*len(active) or (not stage_only and (run/"worker.exit").read_text().strip()!="0"):
            raise RuntimeError("Incomplete run. Inspect exit codes and arm logs.")
        out=summarize(frozen,fresh)
        for key,records in out.items():
            table(destination/(key+".csv"),records)
        out.update(resources=resources,capacity=frozen["capacity"])
        outcome=report(out,"COMPLETE" if extra else "NOT_RUN")
        status="READY_FOR_REVIEW"
    except Exception:
        errors.append(traceback.format_exc())
        errors.append((run/"worker.log").read_text(errors="replace")[-3000:])
        outcome="# LC-049A · BLOCKED\n\nPartial evidence retained.\n\n```text\n"+"\n".join(errors).rstrip()+"\n```\n"
    (destination/"results.md").write_text(outcome)
    write_json(destination/"evidence.json",dict(status=status,files={p.relative_to(destination).as_posix():evidence_ref(p)
        for p in sorted(destination.rglob("*")) if p.is_file() and p.name!=".gitkeep"}))



def dry_run(frozen):
    with tempfile.TemporaryDirectory() as tmp:
        run=Path(tmp)
        target=run/"out"
        target.mkdir()
        (run/"worker.exit").write_text("0")
        (run/"worker.log").touch()
        for name in A:
            tag,arm=name.split("-",1)
            case=run/name
            train=case/"training"
            source=REF/tag/"training"
            (train/arm).mkdir(parents=True)
            for k in ("train.started_at","train.ended_at","train.exit","progress.json","binding.json"):
                copyfile(source/k,(case if k.startswith("train.") else train)/k)
            (case/"train.log").touch()
            (train/arm/"history.json").write_bytes(gzip.decompress((source/"BJ-P/history.json.gz").read_bytes()))
            write_json(train/"sealed.json",{arm:read(source/"sealed.json")["BJ-P"]})
            folder=case/"official"
            folder.mkdir()
            copyfile(REF/tag/"predictions.jsonl",folder/(arm+".jsonl"))
            write_json(folder/(arm+"_resources.json"),dict(seconds=1,images=BY_TAG[tag].test_images,
                       peak_allocated_bytes=1,peak_reserved_bytes=1))
        write_json(run/"stage_a_decision.json",dict(decision="STOP",complete=False))
        snapshot(run,frozen,read(run/"stage_a_decision.json"))
        archive(run,target,frozen)
        assert read(target/"evidence.json")["status"]=="READY_FOR_REVIEW",(target/"results.md").read_text()
        assert all(float(r[k])==0 for r in rows(target/"paired_bootstrap.csv") if r["contrast"]==ARM+" - BJ-P" for k in ("low","high","delta"))
        assert len(rows(target/"mass_trajectory.csv"))==160
        replay={ds.tag:{ARM:[json.loads(x) for x in (REF/ds.tag/"predictions.jsonl").read_text().splitlines()]} for ds in DATASETS}
        replay["NWPU"]={ARM:checked(rows(PREV/"NWPU-BJ-P/per_image.csv"),read(NW/"assets.json")["records"]["val"])}
        all_rows=summarize(frozen,replay)
        assert len(all_rows["empty_images"])==35*13 and report(all_rows,"REPLAY")
        print("Temporary historical-only stage A archive and paired null PASS")
