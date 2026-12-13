"""Archive complete and interrupted LC-046A runs without rerunning models."""
import json
import traceback
from shutil import copyfile

import numpy as np

from loopcrowd.density_regression import FIELDS as DENSITY_FIELDS
from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc032a import aggregate
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc026a import archive_training
from scripts.run_lc038a import GROUPS, convert, stratum
from scripts.run_lc046a import ARM, DATASETS, DEST, FIELDS, FREEZE, REF, LOG, rows

CONTROLS = ("BJ", "UJ", "BJ-P", "BD", "UD", "BJ-L")
CELLS = ("BJ", "UJ", "BJ-P", ARM)
EFFECTS = {"BJ - UJ": (1,-1,0,0), "BJ-P - UJ-P": (0,0,1,-1), "UJ-P - UJ": (0,-1,0,1),
           "BJ-P - BJ": (-1,0,1,0), "interaction": (-1,1,1,-1)}


def training(case, ds, target):
    archive_training(case, destination=target, train_images=ds.train_images, arms=(ARM,))
    source = case/"training"/ARM/"history.json"
    if not source.exists():
        return []
    def original(name):
        return [r for r in rows(ds.destination/"training"/(name+".csv")) if r["arm"] == "UJ"]
    previous, steps, masses = map(original, ("epochs", "updates", "density_updates"))
    pred = "density_final_predicted_mass"
    updates, epochs = [], []
    for h in read(source):
        epoch = h["epoch"]
        old = previous[epoch-1]
        terms = np.asarray(h["auxiliary_updates"])
        d = np.asarray(h["density_updates"])
        mass = d[:, DENSITY_FIELDS.index(pred)]
        target_mass = d[:, DENSITY_FIELDS.index("density_final_target_mass")]
        for i, (values, step, rate) in enumerate(zip(terms, h["full_shb_updates"], h["learning_rates"], strict=True), 1):
            idx = len(updates)
            need(all(int(r["update"]) == idx+1 and int(r["epoch"]) == epoch and int(r["batch"]) == i
                     for r in (steps[idx], masses[idx])) and float(steps[idx]["learning_rate"]) == rate, "step mismatch")
            updates.append({"epoch": epoch, "batch": i, "update": (epoch-1)*ds.steps+i, "lr": rate,
                **dict(zip(FIELDS, values, strict=True)), "total": step[0], "pred_mass": mass[i-1],
                "delta_mass_vs_UJ": mass[i-1]-float(masses[idx][pred]), "delta_loss_vs_UJ": step[0]-float(steps[idx]["loss"]), "gradient_norm": step[1]})
        epochs.append({"dataset": ds.tag, "epoch": epoch, "updates": h["optimizer_updates"], "ema_step": h["ema_step"],
            **dict(zip(FIELDS, terms.mean(0), strict=True)), "loss": h["loss"], "gradient_norm": h["gradient_l2"]["mean"],
            "mass_batch_mean": mass.mean(), "target_batch_mean": target_mass.mean(),
            "mass_delta_vs_UJ": mass.mean()-float(old[pred]),
            "prefix_loss_delta": h["loss"]-float(old["loss"]) if epoch <= 40 else None,
            "prefix_gradient_delta": h["gradient_l2"]["mean"]-float(old["grad_l2"]) if epoch <= 40 else None,
            "crop_sha256": h["crop_order_sha256"], "image_sha256": h["image_order_sha256"]})
    if updates:
        table(target/"auxiliary_updates.csv", updates)
    return epochs


def factorial(tag, group, grouped):
    gt = np.array([r["original_gt"] for r in grouped[ARM]])
    n = len(gt)
    idx = np.vstack([np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))])
    draws = {}
    for a in CELLS:
        records = grouped[a]
        err = (np.array([r["predicted"] for r in records])-gt)[idx]
        bias = err.mean(1)
        draws[a] = {"mae": abs(err).mean(1), "rmse": np.sqrt((err**2).mean(1)), "bias": bias,
                    "abs_bias": abs(bias), "under_fraction": (err < 0).mean(1)}
        if (gt > 0).any():
            draws[a]["nae"] = (abs(err)/np.where(gt[idx]>0,gt[idx],np.inf)).sum(1)/(gt[idx]>0).sum(1)
        for k in range(4):
            draws[a][f"game{k}"] = np.array([r[f"game{k}"] for r in records])[idx].mean(1)
    for metric in draws[ARM]:
        for label, coef in EFFECTS.items():
            delta = sum(c*draws[a][metric] for c,a in zip(coef,CELLS,strict=True))
            lo,hi = np.quantile(delta[1:], [.025,.975])
            yield {"dataset":tag,"group":group,"contrast":label,"metric":metric,"n":n,
                   **{a:draws[a][metric][0] for a in CELLS}, "delta":delta[0],"low":lo,"high":hi,"draws":2000,"seed":2000}


def evaluate_rows(ds, fresh):
    prior = rows(ds.destination/"results/per_image.csv")
    data = {arm: [r for r in prior if r["arm"] == arm] for arm in ("BD","UD","BJ","UJ")}
    for a,folder in (("BJ-P",REF),("BJ-L",LOG)):
        data[a] = [json.loads(line) for line in (folder/ds.tag/"predictions.jsonl").read_text().splitlines()]
    data[ARM] = fresh
    panels = {}
    for name, records in data.items():
        panels[name] = {r["image_id"]: convert(r, "BJ42") | {"arm": name, "group": r["group"]} for r in records}
        need(len(panels[name]) == len(records) == ds.test_images, "duplicate or missing IDs")
    keys = sorted(panels[ARM])
    identity = ("image_id", "width", "height", "tiles", "original_gt", "cleaned_gt", "group")
    per_image, metrics, intervals = [], [], []
    for key in keys:
        r = panels[ARM][key]
        row = {"dataset": ds.tag, **r, "signed_error": r["predicted"]-r["original_gt"]}
        for name in CONTROLS:
            old = panels[name][key]
            need(all(r[k] == old[k] for k in identity), "paired GT, group or geometry differs")
            for k in range(4):
                row[f"{name}_game{k}"] = old[f"game{k}"]
            row[f"{name}_predicted"] = old["predicted"]
            row[f"delta_count_vs_{name}"] = r["predicted"]-old["predicted"]
            row[f"delta_absolute_vs_{name}"] = abs(row["signed_error"])-abs(old["predicted"]-r["original_gt"])
        per_image.append(row)
    for group in (*GROUPS, "low", "mid", "high"):
        selected = [k for k in keys if group in ("all", panels[ARM][k]["group"], stratum(panels[ARM][k]["original_gt"]))]
        grouped = {a: [panels[a][k] for k in selected] for a in panels}
        values = {a: aggregate(grouped[a], len(keys)) for a in grouped}
        for name, score in values.items():
            arm_rows = grouped[name]
            score["abs_bias"] = abs(score["bias"]) if selected else None
            score["mass_ratio"] = score["pred_total"]/score["original_gt"] if score["original_gt"] else None
            score["under_fraction"] = np.mean([r["predicted"] < r["original_gt"] for r in arm_rows]) if selected else None
            for control in ("BJ", "BD"):
                score[f"mae_contribution_vs_{control}"] = (
                    (score["mae"] - values[control]["mae"]) * len(selected) / len(keys) if selected else None)
            metrics.append({"dataset": ds.tag, "arm": name, "group": group, **score})
        if selected:
            intervals.extend(factorial(ds.tag, group, grouped))
    return per_image, metrics, intervals


def report(metrics, frozen):
    scores = {(r["dataset"], r["arm"], r["group"]): r for r in metrics}
    lines = ["# LC-046A · Matched sharing and progressive supervision", "", "**Technical execution · READY_FOR_REVIEW**", "",
             "Both E80 endpoints were sealed before any evaluation. The 498 images are previously observed development cohorts.",
             "", "| Dataset | Arm | MAE | RMSE | Bias | NAE | GAME(3) |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for arm in (ARM, *CONTROLS):
            r = scores[ds.tag, arm, "all"]
            lines.append(f"| {ds.tag} | {arm} | {r['mae']:.5f} | {r['rmse']:.5f} | {r['bias']:+.5f} | "
                         f"{r['nae']:.5f} | {r['game3']:.5f} |")
    checks = []
    for ds in DATASETS:
        for metric, op, x in frozen["datasets"][ds.tag]["gates"]:
            limit = scores[ds.tag, ARM, "all"][metric]
            need(np.isclose(x,scores[ds.tag,"BJ-P","all"][metric],rtol=1e-12), "control differs")
            checks.append({"dataset":ds.tag, "metric":metric, "BJ-P":x, "operator":op, "UJ-P":limit,
                           "pass":x < limit if op == "<" else x <= limit})
        passed = all(c["pass"] for c in checks if c["dataset"] == ds.tag)
        lines += ["", f"**{ds.tag} sharing screen · {'PASS' if passed else 'FAIL'}**",
                  "BJ-P minus UJ-P · " + ", ".join(f"{c['metric']} {c['BJ-P']-c['UJ-P']:+.6f}"
                                                   for c in checks if c["dataset"] == ds.tag)]
    table(DEST/"gates.csv", checks)
    lines += ["", "## Interpretation", "",
              "Sharing saves 1 − 1,637,505 / 2,969,793 = " + f"{1-1637505/2969793:.5%} of deployment parameters. "
              "Both execute K4 and 40,364,195,840 nominal FLOPs at 512. See resources.csv for separate sweep timings.",
              "SHB BD and UD beat BJ-P on MAE. Dual-head supervision has no universal advantage. "
              "No empty images support conclusions about zero-count behavior.",
              "These are conditional, single-seed comparisons on reused cohorts. The interaction is descriptive. "
              "Where sharing misses a gate, retain the parameter–accuracy tradeoff for separate multi-seed review. "
              "No replacement, further search or automatic follow-up.",
              "", "[Five contrasts and nominal 95% intervals](factorial_effects.csv) · [Strata](strata.csv) · [Training](training.md)"]
    return "\n".join(lines)


def archive(run):
    frozen = read(FREEZE)
    images, metrics, intervals, epochs, resources, errors = [], [], [], [], [], []
    for name in ("worker.log", "worker.exit", "worker.started_at", "worker.ended_at", "scope.json", "sealed_deployments.json"):
        if (run/name).is_file():
            copyfile(run/name, DEST/name)
    for ds in DATASETS:
        case, target = run/ds.tag, DEST/ds.tag
        target.mkdir(exist_ok=True)
        try:
            if (case/"train.exit").is_file():
                epochs.extend(training(case, ds, target))
            sealed = case/"training/sealed.json"
            if sealed.exists():
                r = read(sealed)[ARM]
                resources.append({"dataset": ds.tag, "stage": "training", "seconds": r["seconds"],
                    "peak_allocated_bytes": r["peak_allocated_bytes"], "peak_reserved_bytes": r["peak_reserved_bytes"]})
            output = case/"official"
            predictions = output/f"{ARM}.jsonl"
            if predictions.exists():
                copyfile(predictions, target/"predictions.jsonl")
                fresh = [json.loads(line) for line in predictions.read_text().splitlines()]
                if len(fresh) == ds.test_images:
                    per_image, scores, paired_rows = evaluate_rows(ds, fresh)
                    images.extend(per_image)
                    metrics.extend(scores)
                    intervals.extend(paired_rows)
                elif fresh:
                    table(target/"partial_predictions.csv", fresh)
            info = output/f"{ARM}_resources.json"
            if info.exists():
                r = read(info)
                resources.append({"dataset": ds.tag, "stage": "evaluation", **{k: r[k] for k in
                                  ("seconds", "peak_allocated_bytes", "peak_reserved_bytes")}})
        except Exception:
            errors.append(traceback.format_exc())
    for r in resources:
        r["arm"] = ARM
    if resources:
        resources.extend(dict(r,arm="BJ-P") for r in rows(REF/"resources.csv"))
    for r in resources:
        ds = next(d for d in DATASETS if d.tag == r["dataset"])
        r["sweep_ms_per_image"] = 1000*float(r["seconds"])/ds.test_images if r["stage"]=="evaluation" else None
    paired_rows = []
    for r in images:
        for name, coeff in EFFECTS.items():
            row = {"dataset":r["dataset"],"image_id":r["image_id"],"contrast":name}
            for k in ("predicted","absolute","squared","game0","game1","game2","game3"):
                values = [r[("" if a==ARM else a+"_")+("predicted" if k in ("absolute","squared") else k)] for a in CELLS]
                if k in ("absolute","squared"):
                    values = [abs(x-r["original_gt"])**(1 if k=="absolute" else 2) for x in values]
                row[k] = sum(x*c for x,c in zip(values,coeff,strict=True))
            paired_rows.append(row)
    for filename, data in (("factorial_effects",[r for r in intervals if r["group"]=="all"]),
                           ("paired_deltas",paired_rows),("mass_trajectory",epochs), ("per_image", images), ("metrics", [r for r in metrics if r["group"] == "all"]),
                           ("strata", [r for r in metrics if r["group"] != "all"]), ("paired_bootstrap", intervals),
                           ("resources", resources), ("epochs", epochs)):
        if data:
            table(DEST/f"{filename}.csv", data)
    complete = (run/"worker.exit").read_text().strip() == "0" and (run/"scope.json").exists()
    complete = complete and len(epochs) == 160 and len(images) == 498 and len(resources) == 8 and not errors
    status = "READY_FOR_REVIEW" if complete else "BLOCKED"
    training_lines = ["# LC-046A · Training", "", f"**{status}**. {len(epochs)} completed epochs archived.", ""]
    for ds in DATASETS:
        prefix = [r for r in epochs if r["dataset"] == ds.tag and r["epoch"] <= 40]
        if prefix:
            training_lines.append(f"- [{ds.tag} logs]({ds.tag}/training/) · E1–{len(prefix)} maximum absolute differences "
                                  f"against archived UJ loss {max(abs(r['prefix_loss_delta']) for r in prefix):.9g}, "
                                  f"mass {max(abs(r['mass_delta_vs_UJ']) for r in prefix):.9g}, gradient norm {max(abs(r['prefix_gradient_delta']) for r in prefix):.9g}.")
    (DEST/"training.md").write_text("\n".join(training_lines).rstrip()+"\n")
    if complete:
        outcome = report(metrics, frozen)
    else:
        errors.append((run/"worker.log").read_text(errors="replace")[-3000:])
        outcome = "# LC-046A · BLOCKED\n\nPartial evidence retained.\n\n```text\n" + "\n".join(errors).rstrip() + "\n```"
    (DEST/"results.md").write_text(outcome+"\n")
    write_json(DEST/"evidence.json", {"status": status, "files": {
        p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
        if p.is_file() and p != DEST/"evidence.json"}})
