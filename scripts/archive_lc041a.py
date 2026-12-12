"""Recompute sealed validation from local maps, archive only compact evidence."""
from pathlib import Path
from shutil import copyfile
import sys
import traceback

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table, save_gzip
from scripts.eval_lc032a import aggregate, labels, verify_predictions
from scripts.run_lc015b import read
from scripts.run_lc033a import archive_train, read_csv, PREV
from scripts.run_lc041a import DEST, FREEZE, ARM
from scripts.stats_lc041a import checked, controls, compare, groups, limits, values, REPAIR


def motion(folder, arms):
    data = read_csv(folder/"training/density_updates.csv")
    for arm in arms:
        rows = [r for r in data if r["arm"] == arm]
        assert len(rows) == 31120
        for i in range(80):
            batch = rows[i*389:(i+1)*389]
            assert [(int(r["epoch"]), int(r["batch"])) for r in batch] == [(i+1, j+1) for j in range(389)]
            def total(k):
                return sum(float(r["density_final_"+k+"_mass"]) * (5 if j == 388 else 8) for j,r in enumerate(batch))
            gt, pred = total("target"), total("predicted")
            yield dict(arm=arm, epoch=i+1, target=gt, predicted=pred, mass_ratio=pred/gt,
                       weighted_log_count_mean_per_update=(sum(.1*(float(r["density_final_count"])+
                       .25*float(r["density_early_count"])) for r in batch)/389 if arm in (ARM, "BD-R") else None))


def summarize(run):
    frozen = read(FREEZE)
    assert all(evidence_ref(Path(n)) == ref for n, ref in frozen["sources"].items())
    assets = read(PREV/"assets.json")["records"]["val"]
    fresh = checked(verify_predictions(run/"official", assets, labels(assets)), assets)
    old = controls()
    assert limits(old["BJ"]) == frozen["gates"]
    paired, intervals = compare(fresh, old)
    table(DEST/"paired_deltas.csv", paired)
    table(DEST/"paired_bootstrap.csv", intervals)
    all_data = {ARM: fresh, **old}
    table(DEST/"per_image.csv", [dict(arm=a, **r) for a, data in all_data.items() for r in data])
    strata = [dict(arm=a, group=g, **aggregate(rows, 500)) for a, data in all_data.items() for g, rows in groups(data)]
    metrics = [r for r in strata if r["group"] == "all"]
    table(DEST/"metrics.csv", metrics)
    table(DEST/"strata.csv", strata)
    mass = [*motion(DEST, [ARM]), *motion(PREV, ["BJ", "BD"]), *motion(REPAIR, ["BD-R"])]
    table(DEST/"mass_trajectory.csv", mass)
    res = read(run/"official/resources.json")
    assert res["state_before"] == res["state_after"] == read(run/"deployment.json")["deployed_state"]
    keys = ("epoch", "seconds", "peak_allocated_bytes", "peak_reserved_bytes")
    table(DEST/"resources.csv", [{k:r[k] for k in keys} for r in read_csv(DEST/"training/epochs.csv")] +
          [dict(epoch="public_val", **{k:res[k] for k in keys[1:]})])
    gates = []
    for k, score in values(fresh).items():
        g = frozen["gates"][k]
        passed = score < g["limit"] if g["operator"] == "<" else score <= g["limit"]
        gates.append(dict(metric=k, value=score, **g, passed=passed))
    table(DEST/"gates.csv", gates)
    outcome = "PASS" if all(g["passed"] for g in gates) else "FAIL"
    lines = ["# LC-041A · READY_FOR_REVIEW", "", f"Practical screen **{outcome}**", "",
             "| Metric | BJ-R | Requirement | Passed |", "|---|---:|---:|---|"]
    for r in gates:
        lines.append(f"| {r['metric']} | {r['value']} | {r['operator']} {r['limit']} | {r['passed']} |")
    lines += ["", "| Arm | MAE | RMSE | Bias | GAME3 | Empty mean | E40 mass | E80 mass |",
              "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m in metrics:
        ratios = [r["mass_ratio"] for r in mass if r["arm"] == m["arm"] and r["epoch"] in (40,80)]
        lines.append("| "+m["arm"]+" | "+" | ".join(f"{v:.6f}" for v in
                     [m["mae"], m["rmse"], m["bias"], m["game3"], m["zero_mean_pred"], *ratios])+" |")
    lines += ["", "[All metrics](metrics.csv) · [Bands and five individual extremes](strata.csv) · "
              "[Paired nominal 95% intervals](paired_bootstrap.csv) · [Training](training.md)", "",
              "Seed 42 on previously seen public validation. The joint change cannot isolate either effect. "
              "Separate ablations and matched seeds require new registration. No paper result changes."]
    (DEST/"results.md").write_text("\n".join(lines)+"\n")
    return outcome


def archive(run):
    status, screen = "BLOCKED", "unavailable"
    try:
        for name in ("eval.started_at", "eval.ended_at", "eval.exit", "deployment.json",
                     "official/binding.json", "official/native_index.jsonl", "official/resources.json", "official/scope.json"):
            if (run/name).is_file():
                copyfile(run/name, DEST/Path(name).name)
        if (run/"eval.log").exists():
            save_gzip(run/"eval.log", DEST/"eval.log.gz")
        archive_train(run, destination=DEST, arm=ARM)
        for phase in ("train", "eval"):
            if (run/f"{phase}.exit").read_text().strip() != "0":
                raise RuntimeError(f"{phase} failed, see archived log")
        screen = summarize(run)
        status = "READY_FOR_REVIEW"
    except Exception:
        (DEST/"results.md").write_text("# LC-041A · BLOCKED\n\n```\n"+traceback.format_exc()+"```\n")
    progress = run/"training"/ARM/"history.json"
    index = run/"official/native_index.jsonl"
    evidence = dict(status=status, practical=screen, hidden_test_access=0, submissions=0, downloads=0,
                    completed_epoch_updates=sum(r["optimizer_updates"] for r in read(progress)) if progress.exists() else 0,
                    archived_validation_images=len(index.read_text().splitlines()) if index.exists() else 0,
                    sha_shb_updates=0, training_validation=0, retries=0,
                    files={str(p.relative_to(DEST)): evidence_ref(p) for p in sorted(DEST.rglob("*"))
                           if p.is_file() and p != DEST/"evidence.json"})
    write_json(DEST/"evidence.json", evidence)


if __name__ == "__main__":
    archive(Path(sys.argv[1]))
