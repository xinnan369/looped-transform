"""Preserve training traces and verify both public sweeps from local native maps."""
import csv
import gzip
from pathlib import Path
from shutil import copyfile
import sys
import traceback

import numpy as np

from loopcrowd.density_regression import BACKGROUND_FIELDS, RECOVERY_FIELDS, FIELDS
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc032a import labels, verify_predictions
from scripts.run_lc015b import read
from scripts.run_lc026a import archive_training
from scripts.run_lc033a import read_csv, PREV
from scripts.run_lc042a import ARMS, DEST, FREEZE, PARENT
from scripts.stats_lc041a import checked
from scripts.stats_lc042a import references, tables

EXTRA = RECOVERY_FIELDS + BACKGROUND_FIELDS + ("point_objective","hqr_rank_loss","qp_loss","qpc_loss")


def telemetry(run):
    motion = []
    with gzip.open(DEST/"step_components.csv.gz","xt",newline="") as out:
        writer = csv.writer(out,lineterminator="\n")
        writer.writerow(["arm","epoch","step","residual","count_contribution",*EXTRA])
        for arm in ARMS:
            file = run/"training"/arm/"history.json"
            if not file.exists():
                continue
            kind = "relative" if arm == "BJ-I" else "log1p"
            for e in read(file):
                extra = np.asarray(e["density_recovery_updates"])
                d = np.asarray(e["density_updates"])
                assert extra.shape == (389,len(EXTRA)) and d.shape == (389,len(FIELDS))
                assert np.isfinite(extra).all() and np.isfinite(d).all()
                counts = .1*(d[:,FIELDS.index("density_final_count")]+.25*d[:,FIELDS.index("density_early_count")])
                epoch = e["epoch"]
                for i,row in enumerate(extra):
                    writer.writerow([arm,epoch,(epoch-1)*389+i+1,kind,counts[i],*row])
                weights = np.array([8]*388+[5])
                gt,pred = [float(weights @ d[:,FIELDS.index("density_final_"+key+"_mass")])
                           for key in ("target","predicted")]
                motion.append(dict(arm=arm,epoch=epoch,target=gt,predicted=pred,mass_ratio=pred/gt,
                                   residual=kind,count_contribution_per_update=counts.mean()))
    if motion:
        table(DEST/"mass_trajectory.csv",motion)
    return motion


def report(results, motion):
    lines = ["# LC-042A · READY_FOR_REVIEW","",
             "Seed 42 on 500 previously observed NWPU development images. No hidden evaluation or selection.","",
             "| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | Positive MAE |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    for row in results["metrics"]:
        lines.append("| "+row["arm"]+" | "+" | ".join(f"{row[k]:.5f}" for k in
            ("mae","rmse","bias","game3","zero_mean_pred","positive_mae"))+" |")
    lines += ["","## Prespecified screens"]
    for arm in ARMS:
        ratios = [r["mass_ratio"] for r in motion if r["arm"] == arm and r["epoch"] in (40,80)]
        lines += ["",f"### {arm}", "", f"E40 and E80 mass ratios were {ratios[0]:.6f} and {ratios[1]:.6f}.",""]
        for screen in ("gates","secondary"):
            rows = [r for r in results["gates"] if r["arm"] == arm and r["screen"] == screen]
            failed = [r["metric"] for r in rows if not r["passed"]]
            lines.append(f"- {screen} · "+("FAIL on "+", ".join(failed) if failed else "PASS"))
        for ref in ("BJ","BJ-R"):
            changes = [r for r in results["paired_bootstrap"] if r["contrast"] == arm+" minus "+ref]
            lines.append("- Compared with "+ref+", "+", ".join(f"{r['metric']} {r['delta']:+.3f}" for r in changes))
    lines += ["","## Factorial effects","","Negative error differences favor the first arm. Signed bias is directional. "
              "Interaction is a difference of effects. Nominal paired intervals condition on one seed and do not establish a mechanism.",
              "", "| Metric | Contrast | Estimate | 95% interval |","|---|---|---:|---:|"]
    for r in results["factorial_effects"]:
        lines.append(f"| {r['metric']} | {r['contrast']} | {r['delta']:.5f} | [{r['low']:.5f}, {r['high']:.5f}] |")
    lines += ["","[All gates](gates.csv) · [Count strata and extremes](strata.csv) · [All 35 empty images](empty_images.csv) · "
              "[Paired intervals](paired_bootstrap.csv) · [Training](training.md)","",
              "Leave-one-out means are descriptive only. No final winner or change to V8, BJ-P or BJ-R status. Stop for review."]
    (DEST/"results.md").write_text("\n".join(lines)+"\n")


def archive(run):
    status = "BLOCKED"
    outcomes = {}
    scope = dict(hidden_test_access=0, submissions=0, downloads=0, sha_shb_updates=0, training_validation=0,
                 retries=0, completed_epoch_updates=0, archived_public_images=0)
    try:
        for arm in ARMS:
            folder = DEST/arm
            folder.mkdir()
            for part in ("started_at","ended_at","exit"):
                file = run/f"{arm}.{part}"
                if file.exists():
                    copyfile(file,folder/("eval."+part))
            if (run/f"{arm}.log").exists():
                save_gzip(run/f"{arm}.log",folder/"eval.log.gz")
            for name in ("deployment.json","official/binding.json","official/native_index.jsonl","official/resources.json",
                         "official/scope.json","official/per_image.csv"):
                if (run/arm/name).exists():
                    copyfile(run/arm/name,folder/Path(name).name)
            if (folder/"native_index.jsonl").exists():
                scope["archived_public_images"] += len((folder/"native_index.jsonl").read_text().splitlines())
        archive_training(run,destination=DEST,train_images=3109,arms=ARMS)
        scope["completed_epoch_updates"] = read(DEST/"training/evidence.json")["updates_archived"]
        motion = telemetry(run)
        for phase in ("train",*ARMS):
            if (run/f"{phase}.exit").read_text().strip() != "0":
                raise RuntimeError(f"{phase} failed, see archived logs")
        assert len(motion)==160 and scope["completed_epoch_updates"]==62240 and scope["archived_public_images"]==1000
        frozen = read(FREEZE)
        assert all(evidence_ref(Path(k)) == v for k,v in frozen["sources"].items())
        data = references()
        assets = read(PREV/"assets.json")["records"]["val"]
        points = labels(assets)
        keys = ("seconds","peak_allocated_bytes","peak_reserved_bytes")
        resources = [dict(arm=r["arm"],phase=r["epoch"], **{k:r[k] for k in keys}) for r in read_csv(DEST/"training/epochs.csv")]
        for arm in ARMS:
            folder = run/arm/"official"
            res = read(folder/"resources.json")
            assert res["state_before"] == res["state_after"] == read(DEST/arm/"deployment.json")["deployed_state"]
            data[arm] = checked(verify_predictions(folder,assets,points),assets)
            resources.append(dict(arm=arm,phase="public_val",**{k:res[k] for k in keys}))
        table(DEST/"resources.csv",resources)
        results = tables(data,frozen)
        for name,rows in results.items():
            table(DEST/f"{name}.csv",rows)
        report(results,motion)
        outcomes = {a:{s:all(r["passed"] for r in results["gates"] if r["arm"]==a and r["screen"]==s)
                       for s in ("gates","secondary")} for a in ARMS}
        status = "READY_FOR_REVIEW"
    except Exception:
        (DEST/"results.md").write_text("# LC-042A · BLOCKED\n\n```\n"+traceback.format_exc()+"```\n")
    write_json(DEST/"evidence.json",dict(status=status, practical=outcomes, scope=scope,
               files={str(p.relative_to(DEST)):evidence_ref(p) for p in sorted(DEST.rglob("*"))
                      if p.is_file() and p != DEST/"evidence.json"}))


if __name__ == "__main__":
    archive(Path(sys.argv[1]))
