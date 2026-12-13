"""BJ-LS audit, compact traces and public comparisons."""
import csv
import gzip
from pathlib import Path
from shutil import copyfile
import sys
import traceback

import numpy as np

from loopcrowd.density_regression import FIELDS, HYBRID_FIELDS
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.archive_lc042a import EXTRA
from scripts.eval_lc032a import labels, verify_predictions
from scripts.run_lc015b import read
from scripts.run_lc026a import archive_training
from scripts.run_lc033a import PREV, read_csv
from scripts.run_lc044a import ARM, DEST, FREEZE, PARENT, LAST, empty_alpha, comparisons, controls
from scripts.stats_lc041a import checked

KEYS = EXTRA + HYBRID_FIELDS + ("empty_alpha",)


def training_summary(run):
    file = run/"training"/ARM/"history.json"
    if not file.exists():
        return []
    baseline = {int(r["epoch"]):r for r in read_csv(PARENT/"mass_trajectory.csv") if r["arm"]=="BJ-L"}
    old = np.zeros((80,3))
    with gzip.open(PARENT/"step_components.csv.gz","rt") as stream:
        for r in csv.DictReader(stream):
            if r["arm"]=="BJ-L":
                old[int(r["epoch"])-1] += [float(r["final_empty_"+k]) for k in
                                           ("crops","predicted_mass","absolute_error_sum")]
    hybrid = {int(r["epoch"]):r for r in read_csv(LAST/"mass_trajectory.csv")}
    previous_epochs = [r for r in read_csv(PARENT/"training/epochs.csv") if r["arm"]=="BJ-L"]
    def prefix(name, field):
        with (PARENT/"training"/name).open() as f:
            return np.array([float(r[field]) for r in csv.DictReader(f)
                             if r["arm"]=="BJ-L" and int(r["epoch"])<=40]).reshape(40,389)
    losses = prefix("updates.csv","loss")
    masses = prefix("density_updates.csv","density_final_predicted_mass")
    changes = []
    motion = []
    with gzip.open(DEST/"step_components.csv.gz","xt",newline="") as stream:
        w = csv.writer(stream,lineterminator="\n")
        w.writerow(["arm","epoch","step","count_contribution",*KEYS])
        for e in read(file):
            n = e["epoch"]
            x = np.asarray(e["density_recovery_updates"])
            d = np.asarray(e["density_updates"])
            assert x.shape == (389,len(KEYS)) and np.isfinite(x).all() and np.isfinite(d).all()
            count = .1*(d[:,FIELDS.index("density_final_count")]+.25*d[:,FIELDS.index("density_early_count")])
            for i,row in enumerate(x):
                w.writerow([ARM,n,(n-1)*389+i+1,count[i],*row])
            assert e["empty_alpha"] == empty_alpha(n) and np.all(x[:,-1] == np.float32(empty_alpha(n)))
            max_loss = max_mass = None
            if n <= 40:
                dl = np.asarray(e["full_shb_updates"])[:,0] - losses[n-1]
                dm = d[:,FIELDS.index("density_final_predicted_mass")] - masses[n-1]
                max_loss, max_mass = np.max(abs(dl)),np.max(abs(dm))
                changes.extend(dict(epoch=n,step=(n-1)*389+j+1,loss_delta=a,final_mass_delta=b)
                               for j,(a,b) in enumerate(zip(dl,dm,strict=True)))
            weights = np.array([8]*388+[5])
            t,p = [float(weights @ d[:,FIELDS.index("density_final_"+k+"_mass")]) for k in ("target","predicted")]
            assert t>0
            sums = dict(zip(KEYS,x.sum(0),strict=True))
            empty = sums["final_empty_crops"]
            old_n,old_p,old_abs = old[n-1]
            assert empty == old_n == sums["early_empty_crops"] and 0 < empty < 3109
            assert sums["final_empty_true_mass"] == sums["early_empty_true_mass"] == 0
            for stage in ("early","final"):
                crops = sum(x[:,KEYS.index(f"{stage}_{g}_crops")] for g in ("empty","1_58","59_500","over_500"))
                assert np.array_equal(crops,weights)
            pos_error = sum(sums[f"final_{g}_absolute_error_sum"] for g in ("1_58","59_500","over_500"))
            motion.append(dict(epoch=n, alpha=empty_alpha(n), loss=e["loss"],
                bj_l_loss=float(previous_epochs[n-1]["loss"]),max_step_loss_delta_abs=max_loss,
                max_step_mass_delta_abs=max_mass,bj_lh_ratio=float(hybrid[n]["mass_ratio"]),
                bj_lh_empty_mae=float(hybrid[n]["empty_mae"]),bj_lh_empty_mass=float(hybrid[n]["empty_mass"]), target=t, predicted=p, mass_ratio=p/t, bj_l_ratio=float(baseline[n]["mass_ratio"]),
                empty_crops=int(empty), positive_crops=int(3109-empty), empty_mass=sums["final_empty_predicted_mass"],
                positive_mass=p-sums["final_empty_predicted_mass"], empty_mae=sums["final_empty_absolute_error_sum"]/empty,
                positive_mae=pos_error/(3109-empty), bj_l_empty_mass=old_p,bj_l_empty_mae=old_abs/old_n,
                empty_mean_abs_count_slope=sums["final_empty_abs_count_slope_sum"]/empty,
                positive_mean_abs_count_slope=sums["final_positive_abs_count_slope_sum"]/(3109-empty),
                count_contribution_mean=count.mean()))
    if changes:
        table(DEST/"prefix_step_deltas.csv",changes)
    if motion:
        table(DEST/"mass_trajectory.csv",motion)
    return motion


def report(result,motion):
    lines = ["# LC-044A · READY_FOR_REVIEW","","NWPU public development cohort, 500 images, seed 42.","",
             "| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | Positive MAE |","|---|---:|---:|---:|---:|---:|---:|"]
    for r in result["metrics"]:
        lines.append("| "+r["arm"]+" | "+" | ".join(f"{r[k]:.5f}" for k in
                     ("mae","rmse","bias","game3","zero_mean_pred","positive_mae"))+" |")
    outcome = {}
    for label,screen in (("Primary","gates"),("Secondary","secondary")):
        failed = [r["metric"] for r in result["gates"] if r["screen"]==screen and not r["passed"]]
        outcome[label] = not failed
        lines += ["",f"{label} · "+("FAIL on "+", ".join(failed) if failed else "PASS")]
    current = next(r for r in result["metrics"] if r["arm"]==ARM)
    lines += ["",f"Separate MAE < 80 aspiration · {current['mae'] < 80}.",
              "", "## Final readout training mass and empty crops",""]
    lines += [f"E1–40 maximum absolute step loss and final mass differences versus BJ-L were "
              f"{max(r['max_step_loss_delta_abs'] for r in motion[:40]):.10g} and "
              f"{max(r['max_step_mass_delta_abs'] for r in motion[:40]):.10g}. "
              "See [step differences](prefix_step_deltas.csv) and [epoch means](mass_trajectory.csv). "
              "Analytical count slopes describe the loss as a function of mass, without establishing parameter-gradient causality.",""]
    for r in (motion[39],motion[69],motion[79]):
        diff = r["mass_ratio"]-r["bj_l_ratio"]
        lines.append(f"- E{r['epoch']} · Mass ratio {r['mass_ratio']:.6f} versus BJ-L {r['bj_l_ratio']:.6f} "
                     f"({diff:+.6f}). Empty crop mass {r['empty_mass']:.3f} versus {r['bj_l_empty_mass']:.3f}, "
                     f"empty MAE {r['empty_mae']:.5f} versus {r['bj_l_empty_mae']:.5f}. "
                     f"BJ-LH ratio {r['bj_lh_ratio']:.6f}, empty mass {r['bj_lh_empty_mass']:.3f}, "
                     f"empty MAE {r['bj_lh_empty_mae']:.5f}.")
    last = motion[-1]
    lines += ["","E80 mass ratio is "+("at least" if last["mass_ratio"]>=last["bj_l_ratio"] else "below")+
              " the BJ-L level. This comparison is descriptive.","","## Paired differences","",
              "| Contrast | Metric | Difference | Nominal 95% interval |","|---|---|---:|---:|"]
    for r in result["paired_bootstrap"]:
        lines.append(f"| {r['contrast']} | {r['metric']} | {r['delta']:.6f} | [{r['low']:.6f}, {r['high']:.6f}] |")
    lines += ["","Intervals are conditional on one seed. Signed bias is directional. These observations do not establish a causal mechanism.",
              "", "[Gates](gates.csv) · [Empty scenes](empty_images.csv) · [Strata](strata.csv) · [Training](training.md)",
              "", "Retain all outcomes and stop for review. No model replacement or additional runs."]
    lines += ["", "Retain candidate for separate review." if outcome["Primary"] else
              "Close this NWPU background-loss search. Keep BJ-L and BJ-R with the documented background tradeoff."]
    (DEST/"results.md").write_text("\n".join(lines)+"\n")
    return outcome


def summarize(run,motion):
    frozen = read(FREEZE)
    assert len(motion)==80 and all(evidence_ref(Path(k))==v for k,v in frozen["sources"].items())
    assets = read(PREV/"assets.json")["records"]["val"]
    fresh = checked(verify_predictions(run/"official",assets,labels(assets)),assets)
    result = comparisons({ARM:fresh,**controls()},frozen)
    for name,rows in result.items():
        table(DEST/f"{name}.csv",rows)
    res = read(run/"official/resources.json")
    assert res["state_before"] == res["state_after"] == read(run/"deployment.json")["deployed_state"]
    keys = ("seconds","peak_allocated_bytes","peak_reserved_bytes")
    resources = [dict(phase=r["epoch"],**{k:r[k] for k in keys}) for r in read_csv(DEST/"training/epochs.csv")]
    table(DEST/"resources.csv",resources+[dict(phase="public_val",**{k:res[k] for k in keys})])
    return report(result,motion)


def archive(run):
    status,screen = "BLOCKED",{}
    updates = 0
    try:
        for name in ("eval.started_at","eval.ended_at","eval.exit","deployment.json","official/binding.json",
                     "official/native_index.jsonl","official/resources.json","official/scope.json","official/per_image.csv"):
            if (run/name).exists():
                copyfile(run/name,DEST/("native_per_image.csv" if name.endswith("per_image.csv") else Path(name).name))
        if (run/"eval.log").exists():
            save_gzip(run/"eval.log",DEST/"eval.log.gz")
        archive_training(run,destination=DEST,train_images=3109,arms=(ARM,))
        updates = read(DEST/"training/evidence.json")["updates_archived"]
        motion = training_summary(run)
        for phase in ("train","eval"):
            if (run/f"{phase}.exit").read_text().strip() != "0":
                raise RuntimeError(f"{phase} failed. See archived logs.")
        assert updates==31120
        screen = summarize(run,motion)
        status = "READY_FOR_REVIEW"
    except Exception:
        (DEST/"results.md").write_text("# LC-044A · BLOCKED\n\n```\n"+traceback.format_exc()+"```\n")
    index = run/"official/native_index.jsonl"
    write_json(DEST/"evidence.json",dict(status=status,practical=screen,hidden_test_access=0,submissions=0,downloads=0,
        completed_epoch_updates=updates,archived_public_images=len(index.read_text().splitlines()) if index.exists() else 0,
        sha_shb_updates=0,training_validation=0,retries=0,files={str(p.relative_to(DEST)):evidence_ref(p)
        for p in sorted(DEST.rglob("*")) if p.is_file() and p != DEST/"evidence.json"}))


if __name__ == "__main__":
    archive(Path(sys.argv[1]))
