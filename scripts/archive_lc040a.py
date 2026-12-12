"""Archive complete and interrupted LC-040A runs without rerunning models."""
import json
import traceback
from shutil import copyfile

import numpy as np

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc032a import aggregate
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc026a import archive_training
from scripts.run_lc038a import GROUPS, convert, stratum
from scripts.run_lc040a import ARM, DATASETS, DEST, FIELDS, FREEZE, rows

CONTROLS = ("BJ", "BD", "UJ", "UD")


def training(case, ds, target):
    archive_training(case, destination=target, train_images=ds.train_images, arms=(ARM,))
    source = case/"training"/ARM/"history.json"
    if not source.exists():
        return []
    previous = [r for r in rows(ds.prior/"training/epochs.csv") if r["arm"] == "J"]
    updates, epochs = [], []
    for h in read(source):
        epoch = h["epoch"]
        old = previous[epoch-1]
        terms = np.asarray(h["auxiliary_updates"])
        for i, (values, step, rate) in enumerate(zip(terms, h["full_shb_updates"], h["learning_rates"], strict=True), 1):
            updates.append({"epoch": epoch, "batch": i, "update": (epoch-1)*ds.steps+i, "lr": rate,
                **dict(zip(FIELDS, values, strict=True)), "total": step[0], "gradient_norm": step[1]})
        epochs.append({"dataset": ds.tag, "epoch": epoch, "updates": h["optimizer_updates"], "ema_step": h["ema_step"],
            **dict(zip(FIELDS, terms.mean(0), strict=True)), "loss": h["loss"], "gradient_norm": h["gradient_l2"]["mean"],
            "prefix_loss_delta": h["loss"]-float(old["loss"]) if epoch <= 40 else None,
            "prefix_gradient_delta": h["gradient_l2"]["mean"]-float(old["grad_l2"]) if epoch <= 40 else None,
            "crop_sha256": h["crop_order_sha256"], "image_sha256": h["image_order_sha256"]})
    if updates:
        table(target/"auxiliary_updates.csv", updates)
    return epochs


def paired(new, old):
    gt = np.array([r["original_gt"] for r in new])
    idx = np.random.default_rng(2000).integers(len(gt), size=(2000, len(gt)))
    def draws(arm):
        err = np.array([r["predicted"] for r in arm])-gt
        sampled = err[idx]
        result = {"mae": abs(sampled).mean(1), "rmse": np.sqrt((sampled**2).mean(1)), "bias": sampled.mean(1)}
        if (gt > 0).any():
            relative = np.divide(abs(err), gt, out=np.zeros_like(err), where=gt > 0)
            result["nae"] = relative[idx].sum(1)/(gt[idx] > 0).sum(1)
        for k in range(4):
            result[f"game{k}"] = np.array([r[f"game{k}"] for r in arm])[idx].mean(1)
        return result
    a, b = draws(new), draws(old)
    return {key: np.quantile(a[key]-b[key], [.025, .975]) for key in a}


def evaluate_rows(ds, fresh):
    prior = rows(ds.destination/"results/per_image.csv")
    data = {arm: [r for r in prior if r["arm"] == arm] for arm in CONTROLS}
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
            score["mass_ratio"] = score["pred_total"]/score["original_gt"] if score["original_gt"] else None
            score["under_fraction"] = np.mean([r["predicted"] < r["original_gt"] for r in arm_rows]) if selected else None
            for control in ("BJ", "BD"):
                score[f"mae_contribution_vs_{control}"] = (
                    (score["mae"] - values[control]["mae"]) * len(selected) / len(keys) if selected else None)
            metrics.append({"dataset": ds.tag, "arm": name, "group": group, **score})
        if len(selected) >= 2:
            for name in ("BJ", "BD"):
                for key, (lo, hi) in paired(grouped[ARM], grouped[name]).items():
                    intervals.append({"dataset": ds.tag, "contrast": f"{ARM} minus {name}", "group": group,
                        "metric": key, "n": len(selected), "delta": values[ARM][key]-values[name][key],
                        "low": lo, "high": hi, "draws": 2000, "seed": 2000})
    return per_image, metrics, intervals


def report(metrics, frozen):
    scores = {(r["dataset"], r["arm"], r["group"]): r for r in metrics}
    lines = ["# LC-040A · Progressive point supervision", "", "**Technical execution · READY_FOR_REVIEW**", "",
             "Both E80 endpoints were sealed before any evaluation. The 498 images are previously observed development cohorts.",
             "", "| Dataset | Arm | MAE | RMSE | Bias | NAE | GAME(3) |", "|---|---|---:|---:|---:|---:|---:|"]
    for ds in DATASETS:
        for arm in (ARM, *CONTROLS):
            r = scores[ds.tag, arm, "all"]
            lines.append(f"| {ds.tag} | {arm} | {r['mae']:.5f} | {r['rmse']:.5f} | {r['bias']:+.5f} | "
                         f"{r['nae']:.5f} | {r['game3']:.5f} |")
    checks = []
    for ds in DATASETS:
        for group, metric, op, limit in frozen["datasets"][ds.tag]["gates"]:
            x = scores[ds.tag, ARM, group][metric]
            checks.append({"dataset": ds.tag, "group": group, "metric": metric, "value": x,
                           "operator": op, "threshold": limit, "pass": x < limit if op == "<" else x <= limit})
    table(DEST/"gates.csv", checks)
    passed = all(c["pass"] for c in checks)
    lines += ["", "## Practical screen · " + ("PASS" if passed else "FAIL"), ""]
    for c in checks:
        lines.append(f"- {c['dataset']} {c['group']} {c['metric']} {c['value']:.6f} "
                     f"(required {c['operator']} {c['threshold']:.6f}) · {'PASS' if c['pass'] else 'FAIL'}")
    lines += ["", "## Secondary comparisons", ""]
    for ds, group in (("SHB", "all"), ("SHB", "high"), ("SHA", "all")):
        new, old = (scores[ds, arm, group] for arm in (ARM, "BJ"))
        lines.append(f"- {ds} {group} BJ-P minus BJ. ΔMAE {new['mae']-old['mae']:+.5f}, "
                     f"Δbias {new['bias']-old['bias']:+.5f}, ΔRMSE {new['rmse']-old['rmse']:+.5f}.")
    shb = scores["SHB", ARM, "all"]["mae"]
    high = scores["SHB", ARM, "high"]["mae"]
    lines += [f"- SHB below 11 and below 10 respectively · {shb < 11}, {shb < 10}.",
              f"- SHB at or below BD overall and high respectively · {shb <= scores['SHB','BD','all']['mae']}, "
              f"{high <= scores['SHB','BD','high']['mae']}.",
              f"- SHA improved over BJ · {scores['SHA',ARM,'all']['mae'] < scores['SHA','BJ','all']['mae']}. "
              f"Below 70 · {scores['SHA',ARM,'all']['mae'] < 70}.", "",
              "Historical high uses cleaned heads per megapixel. Only three SHB images exceed 500 people. "
              "Nominal paired image intervals are conditional on seed 42. A total gradient norm cannot establish task conflict.",
              "", "[Strata](strata.csv) · [Paired intervals](paired_bootstrap.csv) · [Training](training.md) · [Protocol](protocol.md)"]
    if passed:
        lines += ["", "Propose a separately reviewed matched U-Aux schedule and three-seed confirmation."]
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
    for filename, data in (("per_image", images), ("metrics", [r for r in metrics if r["group"] == "all"]),
                           ("strata", [r for r in metrics if r["group"] != "all"]), ("paired_bootstrap", intervals),
                           ("resources", resources), ("epochs", epochs)):
        if data:
            table(DEST/f"{filename}.csv", data)
    complete = (run/"worker.exit").read_text().strip() == "0" and (run/"scope.json").exists()
    complete = complete and len(epochs) == 160 and len(images) == 498 and len(resources) == 4 and not errors
    status = "READY_FOR_REVIEW" if complete else "BLOCKED"
    training_lines = ["# LC-040A · Training", "", f"**{status}**. {len(epochs)} completed epochs archived.", ""]
    for ds in DATASETS:
        prefix = [r for r in epochs if r["dataset"] == ds.tag and r["epoch"] <= 40]
        if prefix:
            training_lines.append(f"- [{ds.tag} logs]({ds.tag}/training/) · E1–{len(prefix)} maximum absolute differences "
                                  f"against archived BJ loss {max(abs(r['prefix_loss_delta']) for r in prefix):.9g}, "
                                  f"gradient norm {max(abs(r['prefix_gradient_delta']) for r in prefix):.9g}.")
    (DEST/"training.md").write_text("\n".join(training_lines).rstrip()+"\n")
    if complete:
        outcome = report(metrics, frozen)
    else:
        errors.append((run/"worker.log").read_text(errors="replace")[-3000:])
        outcome = "# LC-040A · BLOCKED\n\nPartial evidence retained.\n\n```text\n" + "\n".join(errors).rstrip() + "\n```"
    (DEST/"results.md").write_text(outcome+"\n")
    write_json(DEST/"evidence.json", {"status": status, "files": {
        p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
        if p.is_file() and p != DEST/"evidence.json"}})
