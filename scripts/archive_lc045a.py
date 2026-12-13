"""Archive complete and interrupted LC-045A runs without rerunning models."""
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
from scripts.run_lc045a import ARM, DATASETS, DEST, FIELDS, FREEZE, REF, rows, DENSITY_FIELDS

CONTROLS = ("BJ", "BJ-P", "BD", "UJ", "UD")


def training(case, ds, target):
    archive_training(case, destination=target, train_images=ds.train_images, arms=(ARM,))
    source = case/"training"/ARM/"history.json"
    if not source.exists():
        return []
    updates, epochs = [], []
    weights = np.array([8]*(ds.steps-1)+[ds.train_images-8*(ds.steps-1)])
    for h in read(source):
        epoch = h["epoch"]
        terms = np.asarray(h["density_recovery_updates"])
        density = np.asarray(h["density_updates"])
        contribution = .1*(density[:,DENSITY_FIELDS.index("density_final_count")] +
                            .25*density[:,DENSITY_FIELDS.index("density_early_count")])
        for i,(values,step,rate) in enumerate(zip(terms,h["full_shb_updates"],h["learning_rates"],strict=True),1):
            updates.append(dict(epoch=epoch,batch=i,update=(epoch-1)*ds.steps+i,lr=rate,
                **dict(zip(FIELDS,values,strict=True)),count_contribution=contribution[i-1],
                total=step[0],gradient_norm=step[1]))
        t,p = [float(weights @ density[:,DENSITY_FIELDS.index(f"density_final_{k}_mass")])
               for k in ("target","predicted")]
        sums = dict(zip(FIELDS,terms.sum(0),strict=True))
        empty = int(sums["final_empty_crops"])
        pos = ds.train_images-empty
        error = sum(sums[f"final_{g}_absolute_error_sum"] for g in ("1_58","59_500","over_500"))
        epochs.append(dict(dataset=ds.tag,epoch=epoch,updates=h["optimizer_updates"],ema_step=h["ema_step"],
            loss=h["loss"],gradient_norm=h["gradient_l2"]["mean"],target=t,predicted=p,mass_ratio=p/t,
            empty_crops=empty,positive_crops=pos,empty_mass=sums["final_empty_predicted_mass"],
            positive_mass=p-sums["final_empty_predicted_mass"],positive_mae=error/pos if pos else None,
            empty_mae=sums["final_empty_absolute_error_sum"]/empty if empty else None,
            crop_sha256=h["crop_order_sha256"],image_sha256=h["image_order_sha256"]))
    if updates:
        table(target/"step_components.csv",updates)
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
    data["BJ-P"] = [json.loads(line) for line in (REF/ds.tag/"predictions.jsonl").read_text().splitlines()]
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
            score["abs_bias"] = abs(score["bias"]) if selected else None
            score["mass_ratio"] = score["pred_total"]/score["original_gt"] if score["original_gt"] else None
            score["under_fraction"] = np.mean([r["predicted"] < r["original_gt"] for r in arm_rows]) if selected else None
            for control in ("BJ", "BJ-P", "BD"):
                score[f"mae_contribution_vs_{control}"] = (
                    (score["mae"] - values[control]["mae"]) * len(selected) / len(keys) if selected else None)
            metrics.append({"dataset": ds.tag, "arm": name, "group": group, **score})
        if len(selected) >= 2:
            for name in ("BJ", "BJ-P"):
                for key, (lo, hi) in paired(grouped[ARM], grouped[name]).items():
                    intervals.append({"dataset": ds.tag, "contrast": f"{ARM} minus {name}", "group": group,
                        "metric": key, "n": len(selected), "delta": values[ARM][key]-values[name][key],
                        "low": lo, "high": hi, "draws": 2000, "seed": 2000})
    return per_image, metrics, intervals


def report(metrics, frozen):
    scores = {(r["dataset"], r["arm"], r["group"]): r for r in metrics}
    lines = ["# LC-045A · Log-count transfer", "", "**Technical execution · READY_FOR_REVIEW**", "",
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
        lines.append(f"- {ds} {group} BJ-L minus BJ. ΔMAE {new['mae']-old['mae']:+.5f}, "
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
    lines += ["","## Transfer by domain",""]
    for tag in ("SHB","SHA"):
        new,old,p = (scores[tag,a,"all"] for a in (ARM,"BJ","BJ-P"))
        signal = new["mae"] < frozen["datasets"][tag]["transfer_mae_strict"]
        domain_pass = all(c["pass"] for c in checks if c["dataset"] == tag)
        lines.append(f"- {tag} · Strict MAE improvement over BJ {signal}. Domain gates passed {domain_pass}. "
                     f"ΔNAE versus BJ {new['nae']-old['nae']:+.6f}, Δabsolute bias {new['abs_bias']-old['abs_bias']:+.5f}. "
                     f"Against BJ-P, ΔMAE {new['mae']-p['mae']:+.5f}, ΔRMSE {new['rmse']-p['rmse']:+.5f}, "
                     f"ΔGAME3 {new['game3']-p['game3']:+.5f}, ΔNAE {new['nae']-p['nae']:+.6f}, "
                     f"Δbias {new['bias']-p['bias']:+.5f}. Empty scenes {new['zero_n']}.")
        if signal and domain_pass:
            lines.append("  Review paired intervals and tradeoffs before any separately registered P+L factorial.")
        else:
            lines.append("  Defer fusion. Prioritize a matched U-Aux comparison and additional seeds for review.")
    contribution = scores["SHB",ARM,"high"]["mae_contribution_vs_BJ"]
    lines += ["",f"SHB high contributes {contribution:+.6f} to the overall MAE change versus BJ.",
              "Empty-image metrics are unavailable where no zero-count images exist. Empty crops cannot establish background safety. "
              "NWPU background errors remain a limitation. No architecture advantage or independent confirmation is claimed. "
              "Stop for review without fusion or model replacement."]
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
                           ("resources", resources), ("mass_trajectory", epochs),
                           ("paired_deltas",[dict(dataset=r["dataset"],image_id=r["image_id"],comparator=a,
                              signed=r[f"delta_count_vs_{a}"],absolute=r[f"delta_absolute_vs_{a}"])
                              for r in images for a in ("BJ","BJ-P")])):
        if data:
            table(DEST/f"{filename}.csv", data)
    complete = (run/"worker.exit").read_text().strip() == "0" and (run/"scope.json").exists()
    complete = complete and len(epochs) == 160 and len(images) == 498 and len(resources) == 4 and not errors
    status = "READY_FOR_REVIEW" if complete else "BLOCKED"
    training_lines = ["# LC-045A · Training", "", f"**{status}**. {len(epochs)} completed epochs archived.", ""]
    for ds in DATASETS:
        for r in epochs:
            if r["dataset"] == ds.tag and r["epoch"] in (40,80):
                training_lines.append(f"- [{ds.tag} logs]({ds.tag}/training/) · E{r['epoch']} mass ratio "
                                      f"{r['mass_ratio']:.6f}, empty crops {r['empty_crops']}, empty mass {r['empty_mass']:.5f}.")
    (DEST/"training.md").write_text("\n".join(training_lines).rstrip()+"\n")
    if complete:
        outcome = report(metrics, frozen)
    else:
        errors.append((run/"worker.log").read_text(errors="replace")[-3000:])
        outcome = "# LC-045A · BLOCKED\n\nPartial evidence retained.\n\n```text\n" + "\n".join(errors).rstrip() + "\n```"
    (DEST/"results.md").write_text(outcome+"\n")
    write_json(DEST/"evidence.json", {"status": status, "scope":dict(nwpu_model_images=0,hidden_access=0,
        submissions=0,downloads=0,retries=0,training_validation=0,images=len(images),updates=sum(r["updates"] for r in epochs)), "files": {
        p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
        if p.is_file() and p != DEST/"evidence.json"}})
