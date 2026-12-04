"""Seal all four endpoints before one official sweep per new density arm."""

import argparse
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.experiment import state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc021a import trained_models, verified_official as verified_shb
from scripts.eval_lc022a import verified_official as verified_sha
from scripts.eval_lc026a import density_ledger, gpu
from scripts.eval_lc028a import statistics
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc021a import check_binding
from scripts.run_lc029a import ARMS, CAP, DATASETS, DEST, baseline, inventory, phase


CONTRASTS = (("B", "P"), ("F", "P"), ("B", "F"))


def verifier(ds):
    return verified_sha if ds.tag == "SHA" else verified_shb


def freeze_eval(run):
    spend = read(run / "training_budget.json")
    remaining = CAP - spend["gpu_seconds_used"]
    need(spend["updates"] == 14080 and remaining > 0 and (run / "train.exit").read_text().strip() == "0",
         "all four arms must finish training within the shared budget")
    index = {}
    for ds in DATASETS:
        frozen_path = ds.destination / "freeze.json"
        evaluation = ds.destination / "evaluation_freeze.json"
        frozen = read(frozen_path)
        commit = check_binding(frozen, derived=ds.derived)
        case = run / ds.tag
        cohort, sources = verifier(ds)(ds.source, frozen)
        evidence = ds.destination / "training/evidence.json"
        need(len(cohort) == ds.test_images and read(evidence)["density_updates_archived"] == frozen["max_updates"]
             and baseline(ds) == frozen["baseline"] and not evaluation.exists(), f"{ds.tag}: official scope preflight differs")
        models = {}
        for arm, model, facts in trained_models(case, frozen, destination=ds.destination, arms=ARMS,
                                                train_images=ds.train_images):
            with torch.inference_mode(), torch.autocast("cpu", dtype=torch.bfloat16):
                out = model(torch.zeros(1, 3, 64, 64))
            need(set(out) == {"density"} and torch.isfinite(out["density"]).all()
                 and (out["density"] >= 0).all() and state_sha(model) == facts["model_state_sha256"],
                 f"{ds.tag}/{arm}: sealed synthetic probe failed")
            models[arm] = facts
        need(tuple(models) == ARMS, f"{ds.tag}: missing endpoint")
        index[ds.tag] = (evaluation, {"issue": 113, "training_archive_commit": commit,
            "training_freeze": evidence_ref(frozen_path), "training_evidence": evidence_ref(evidence),
            "source": evidence_ref(ds.source), "test_assets": sources, "models": models, "order": list(ARMS),
            "max_model_images": 2 * ds.test_images, "remaining_gpu_seconds": remaining,
            "tile": 512, "overlap": 128, "precision": "bf16",
            "GAME": "fractional owned valid stride-four cell area in exact global regions"})
    for path, data in index.values():
        write_json(path, data)
    write_json(DEST / "evaluation_freeze.json", {"datasets": {ds.tag: evidence_ref(p) for ds, (p, _) in
               zip(DATASETS, index.values(), strict=True)}, "remaining_gpu_seconds": remaining, "max_model_images": 996})
    inventory("EVALUATION FROZEN")
    print("Four E80 EMA+live BN endpoints and both official cohorts sealed.", flush=True)


def evaluate(run):
    top = read(DEST / "evaluation_freeze.json")
    need(all(evidence_ref(ds.destination / "evaluation_freeze.json") == top["datasets"][ds.tag] for ds in DATASETS)
         and top["max_model_images"] == 996, "both evaluation freezes required")
    remaining = top["remaining_gpu_seconds"]
    for ds in DATASETS:
        case = run / ds.tag
        phase(case, "eval", lambda: gpu(case, ds.source, destination=ds.destination, derived=ds.derived,
              verify=verifier(ds), train_images=ds.train_images, test_images=ds.test_images, arms=ARMS, max_seconds=remaining))
        remaining -= read(case / "official/scope.json")["gpu_seconds"]
    need(remaining >= 0, "combined GPU budget exceeded")


def collect(ds, case):
    target = ds.destination / "results"
    target.mkdir()
    output = case / "official"
    for name in ("eval.exit", "eval.started_at", "eval.ended_at", "eval.log"):
        copyfile(case / name, target / name)
    if (case / "eval.exit").read_text().strip() != "0":
        if output.exists():
            copytree(output, target / "partial_official")
        return [], []
    for name in ("binding.json", "scope.json"):
        copyfile(output / name, target / name)
    frozen = read(ds.destination / "freeze.json")
    path = ds.destination / "evaluation_freeze.json"
    seal, proof = read(path), read(output / "binding.json")
    scope = read(output / "scope.json")
    need(proof["freeze"] == evidence_ref(path) and scope["ordered_models"] == list(ARMS)
         and scope["model_images"] == 2 * ds.test_images and baseline(ds) == frozen["baseline"],
         f"{ds.tag}: sweeps or archival control differ")
    cohort, metadata = verifier(ds)(ds.source, frozen)
    need(metadata == seal["test_assets"], "official label or image hash differs")
    prior = ds.prior / ("results/D/density" if ds.tag == "SHA" else "results/D")
    data = {"B": density_ledger(prior, None, cohort, frozen)}
    resources = {"B": read(ds.prior / "results/D/resources.json") if ds.tag == "SHA" else
                 read(ds.prior / "results/resources.json")["D"]}
    for arm in ARMS:
        folder = output / arm
        need(not (folder / "point").exists() and len(list((folder / "density").glob("*.npz"))) == ds.test_images,
             f"{ds.tag}/{arm}: native output differs")
        data[arm] = density_ledger(folder / "density", target / arm, cohort, frozen)
        resources[arm] = read(folder / "resources.json")
    rows, pairs, image_rows = {}, [], {}
    for ref, arm in CONTRASTS:
        aggregate, diffs, images = statistics({ref: data[ref], arm: data[arm]}, labels=(ref, arm), total=ds.test_images)
        rows.update({(r["arm"], r["group"]): r for r in aggregate})
        image_rows.update({(r["arm"], r["image_id"]): r for r in images})
        pairs.extend({"contrast": f"{arm}-{ref}", **{k: v for k, v in r.items() if k != "j_minus_d"},
                      "delta": r["j_minus_d"]} for r in diffs)
    known = read(ds.prior / "results/evidence.json")
    old = known["point_estimates"]["D-density"] if ds.tag == "SHA" else next(
        r for r in known["metrics"] if r["arm"] == "D" and r["group"] == "all")
    ref_mae, ref_rmse = (old["original_mae"], old["original_rmse"]) if ds.tag == "SHA" else (old["mae"], old["rmse"])
    need(np.allclose([rows["B", "all"]["mae"], rows["B", "all"]["rmse"]],
                     [ref_mae, ref_rmse], atol=1e-12, rtol=0), f"{ds.tag}: archived B metric parity differs")
    for name, values in (("metrics.csv", list(rows.values())), ("paired_bootstrap.csv", pairs),
                         ("per_image.csv", list(image_rows.values()))):
        table(target / name, values)
    model_facts = {"B": read(ds.prior / "evaluation_freeze.json")["models"]["D"], **seal["models"]}
    for arm in resources:
        resources[arm].update(parameters=model_facts[arm]["parameters"],
                              nominal_final_tile_flops=model_facts[arm]["dense_final_only"])
    write_json(target / "resources.json", resources)
    return list(rows.values()), pairs


def report(totals, comparisons, status):
    lines = ["# LC-029A · Fixed versus progressive shared spatial residual", "", f"**{status}**.", "",
             "B uses archived predictions. F and P add one shared, zero-initialized depthwise kernel. They differ in dilation "
             "schedule. Results are separate by dataset.", ""]
    for ds in DATASETS:
        if ds.tag not in totals:
            continue
        lines.extend([f"## {ds.tag}", "", "| Arm | MAE | RMSE | MSE | Bias | GAME0 | GAME1 | GAME2 | GAME3 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in totals[ds.tag]:
            if r["group"] == "all":
                keys = ("mae", "rmse", "mse", "bias", "GAME0", "GAME1", "GAME2", "GAME3")
                lines.append(f"| {r['arm']} | " + " | ".join(f"{r[k]:.6f}" for k in keys) + " |")
        lines.extend(["", "| Contrast | Metric | Difference | Nominal 95% CI |", "|---|---|---:|---:|"])
        for r in comparisons[ds.tag]:
            if r["group"] == "all":
                lines.append(f"| {r['contrast']} | {r['metric']} | {r['delta']:+.6f} | [{r['ci025']:+.6f}, {r['ci975']:+.6f}] |")
        p = {r["arm"]: r for r in totals[ds.tag] if r["group"] == "all"}
        beats = [ref for ref in ("B", "F") if all(p["P"][k] < p[ref][k] for k in ("mae", "rmse"))]
        lines.extend(["", f"P improves both count point estimates versus **{', '.join(beats) or 'neither control'}**.",
                      "", f"[{ds.tag} strata](./{ds.tag}/results/metrics.csv) · [Per-image](./{ds.tag}/results/per_image.csv) · "
                      f"[Paired intervals](./{ds.tag}/results/paired_bootstrap.csv) · [Resources](./{ds.tag}/results/resources.json)", ""])
    lines.extend(["F and P have 1,639,233 parameters and 40,420,818,944 nominal dense FLOPs per final 512-pixel tile.",
                  "Intervals are conditional on one training seed and 2,000 paired image resamples at seed 2000.",
                  "Both official datasets have been observed. No follow-up run is launched.", "", "[Training](training.md) · "
                  "[Frozen protocol](freeze.json) · [SHA-256 inventory](evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def archive(run):
    totals, comparisons = {}, {}
    for name in ("eval.exit", "eval.started_at", "eval.ended_at", "eval.log"):
        copyfile(run / name, DEST / name)
    for ds in DATASETS:
        case = run / ds.tag
        if (case / "eval.exit").is_file():
            rows, diffs = collect(ds, case)
            if rows:
                totals[ds.tag], comparisons[ds.tag] = rows, diffs
    success = (run / "eval.exit").read_text().strip() == "0"
    need(not success or set(totals) == {ds.tag for ds in DATASETS}, "completed run lacks a dataset archive")
    if success:
        gpu_seconds = sum(read(run / ds.tag / "official/scope.json")["gpu_seconds"] for ds in DATASETS)
        train_seconds = read(run / "training_budget.json")["gpu_seconds_used"]
        need(train_seconds + gpu_seconds <= CAP, "published GPU budget exceeded")
    status = "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED"
    report(totals, comparisons, status)
    inventory(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    {"freeze": freeze_eval, "gpu": evaluate, "archive": archive}[args.phase](args.run)
