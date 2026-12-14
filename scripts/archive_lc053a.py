"""Archive LC-053A including stopped arms. Rehearse with LC-040A in a temporary tree."""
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
from scripts.run_lc046a import FIELDS, rows
from scripts.prepare_lc053a import REF, SHARED
from scripts.prepare_lc053a import read, DEST, FREEZE, ORDER, DATASETS
from scripts.stats_lc053a import summarize, report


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


def archive(run, destination=DEST, frozen=None):
    frozen=frozen or read(FREEZE)
    fresh={k:{} for k in frozen["datasets"]}
    resources,epochs,errors=[],[],[]
    for name in ("worker.log","worker.exit","worker.started_at","worker.ended_at","scope.json","charged.json","sealed_deployments.json"):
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
                epochs.extend(training(case,BY_TAG[tag],target,arm))
            sealed=case/"training/sealed.json"
            if sealed.exists():
                x=read(sealed)[arm]
                resources.append(dict(dataset=tag,arm=arm,stage="training",seconds=x["seconds"],
                    allocated=x["peak_allocated_bytes"],reserved=x["peak_reserved_bytes"],ms_per_image=None))
            folder=case/"official"
            if not folder.exists():
                continue
            copyfile(folder/(arm+".jsonl"),target/"predictions.jsonl")
            fresh[tag][arm]=[json.loads(line) for line in (target/"predictions.jsonl").read_text().splitlines()]
            info=read(folder/(arm+"_resources.json"))
            resources.append(dict(dataset=tag,arm=arm,stage="evaluation",seconds=info["seconds"],
                allocated=info["peak_allocated_bytes"],reserved=info["peak_reserved_bytes"],
                ms_per_image=1000*info["seconds"]/info["images"]))
        except Exception:
            errors.append(traceback.format_exc())
    for r in rows(REF/"resources.csv"):
        if r["arm"]!="UJ-P":
            continue
        n=BY_TAG[r["dataset"]].test_images
        resources.append(dict(dataset=r["dataset"],arm="UJ-P42",stage=r["stage"],seconds=float(r["seconds"]),
            allocated=int(r["peak_allocated_bytes"]),reserved=int(r["peak_reserved_bytes"]),
            ms_per_image=1000*float(r["seconds"])/n if r["stage"]=="evaluation" else None))
    for r in rows(SHARED/"resources.csv"):
        resources.append(dict(dataset=r["dataset"],arm=r["arm"] if r["arm"]!="BJ-P" else "BJ-P42",
            stage=r["stage"],seconds=float(r["seconds"]),allocated=int(r["allocated"]),reserved=int(r["reserved"]),
            ms_per_image=float(r["ms_per_image"]) if r["ms_per_image"] else None))
    for filename,records in (("resources",resources),("mass_trajectory",epochs)):
        if records:
            table(destination/(filename+".csv"),records)
    lines=["# LC-053A training","",f"{len(epochs)} completed epochs. Full telemetry in each training directory.",
           "","| Arm | E40 mass ratio | E70 | E80 |",
           "|---|---:|---:|---:|"]
    for name in ORDER:
        history=[r for r in epochs if r["dataset"]+"-"+r["arm"]==name]
        if len(history)==80:
            cells=[f"{history[e-1]['mass_ratio']:.6f}" for e in (40,70,80)]
            lines.append("| "+name+" | "+" | ".join(cells)+" |")
    prefix=[]
    for h in epochs:
        if h["epoch"]<=40:
            loss,mass=frozen["datasets"][h["dataset"]]["plans"][h["arm"]]["uj_prefix"][h["epoch"]-1]
            prefix.append(dict(dataset=h["dataset"],arm=h["arm"],epoch=h["epoch"],loss=h["loss"],UJ_loss=loss,
                delta_loss=h["loss"]-loss,mass=h["mass_batch_mean"],UJ_mass=mass,delta_mass=h["mass_batch_mean"]-mass,
                passed=np.allclose([h["loss"],h["mass_batch_mean"]],[loss,mass],rtol=.01,atol=1e-6)))
    if prefix:
        table(destination/"prefix.csv",prefix)
        lines.extend(["",f"Matched UJ loss and final mass within tolerance in {sum(r['passed'] for r in prefix)}/{len(prefix)} prefix epochs."])
    (destination/"training.md").write_text("\n".join(lines)+"\n")
    status="BLOCKED"
    try:
        if len(fresh)!=2 or errors or len(epochs)!=320 or len(resources)!=24 or (run/"worker.exit").read_text().strip()!="0":
            raise RuntimeError("Incomplete run. Inspect exit codes and arm logs.")
        out=summarize(frozen,fresh)
        for key,records in out.items():
            table(destination/(key+".csv"),records)
        outcome=report(out,destination,resources)
        status="READY_FOR_REVIEW"
    except Exception:
        errors.append(traceback.format_exc())
        errors.append((run/"worker.log").read_text(errors="replace")[-3000:])
        outcome="# LC-053A · BLOCKED\n\nPartial evidence retained.\n\n```text\n"+"\n".join(errors).rstrip()+"\n```\n"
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
        for name in ORDER:
            tag,arm=name.split("-",1)
            case=run/name
            train=case/"training"
            source=REF/tag/"training"
            (train/arm).mkdir(parents=True)
            for k in ("train.started_at","train.ended_at","train.exit","progress.json","binding.json"):
                copyfile(source/k,(case if k.startswith("train.") else train)/k)
            (case/"train.log").touch()
            (train/arm/"history.json").write_bytes(gzip.decompress((source/"UJ-P/history.json.gz").read_bytes()))
            write_json(train/"sealed.json",{arm:read(source/"sealed.json")["UJ-P"]})
            folder=case/"official"
            folder.mkdir()
            copyfile(REF/tag/"predictions.jsonl",folder/(arm+".jsonl"))
            write_json(folder/(arm+"_resources.json"),dict(seconds=1,images=BY_TAG[tag].test_images,
                       peak_allocated_bytes=1,peak_reserved_bytes=1))
        archive(run,target,frozen)
        assert read(target/"evidence.json")["status"]=="READY_FOR_REVIEW",(target/"results.md").read_text()
        assert len(rows(target/"paired_bootstrap.csv"))==48
        assert len(rows(target/"per_image.csv"))==5976
        assert len(rows(target/"gates.csv"))==6
        assert len([r for r in rows(target/"factorial_effects.csv") if r["group"]=="all"])==80
        assert len(rows(target/"mass_trajectory.csv"))==320
        assert len(rows(target/"prefix.csv"))==160
        assert all(float(r["sample_sd"])==0 for r in rows(target/"seed_summary.csv") if r["series"]=="UJ-P")
        print("Temporary historical-only four-arm archive and seed SD null PASS")
