"""Strict unshared density export, once-only evaluation and paired factorial statistics."""

import argparse
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.experiment import state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc021a import trained_models
from scripts.eval_lc026a import density_ledger, gpu
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc021a import check_binding
from scripts.run_lc030a import BY_TAG, CAP, DATASETS, DEST, block_hashes, controls, inventory


CELLS = ("BD", "UD", "BJ", "UJ")
METRICS = ("mae", "rmse", "bias", "GAME0", "GAME1", "GAME2", "GAME3")
EFFECTS = {"BJ-UJ": {"BJ": 1, "UJ": -1}, "BD-UD": {"BD": 1, "UD": -1},
           "BJ-BD": {"BJ": 1, "BD": -1}, "UJ-UD": {"UJ": 1, "UD": -1},
           "BJ-UD": {"BJ": 1, "UD": -1}, "interaction": {"BJ": 1, "BD": -1, "UJ": -1, "UD": 1}}


def freeze_eval(run):
    need((run / "train.exit").read_text().strip() == "0", "all three E80 endpoints must complete")
    used = sum(read(run / ds.tag / "training/progress.json")["gpu_budget_seconds_used"] for ds in DATASETS)
    remaining = CAP - used
    need(remaining > 0, "no remaining official GPU budget")
    pending = {}
    for ds in DATASETS:
        dest, case = ds.destination, run / ds.tag
        f = read(dest / "freeze.json")
        revision = check_binding(f, derived=ds.derived)
        cohort, assets = ds.verify(ds.source, f)
        evidence = dest / "training/evidence.json"
        need(read(evidence)["density_updates_archived"] == f["max_updates"] and len(cohort) == ds.test_images,
             f"{ds.tag}: incomplete training or official cohort")
        models, deployments = {}, {}
        for arm, model, facts in trained_models(case, f, destination=dest, arms=ds.arms, train_images=ds.train_images):
            finished = block_hashes(model)
            need(len(set(finished)) == 4 and all(a != b for a, b in zip(
                finished, f["plans"][arm]["block_core_sha256"], strict=True)), f"{ds.tag}/{arm}: untrained cores")
            models[arm] = facts | {"trained_block_core_sha256": finished}
            if arm == "UD":
                need(not hasattr(model, "point_logits"), "UD contains a point head")
                continue
            cfg = f["deployment_config"]
            single = deploy(model, cfg)
            tests = parity(model, single, cfg)
            num = sum(p.numel() for p in single.parameters())
            cost = forward_costs(single, torch.zeros(1, 3, 512, 512))["dense_flops"]
            need((num, cost) == (2969793, 40364195840), "unexpected unshared deployment compute")
            file = case / "UJ-density.deploy.pt"
            with file.open("xb") as stream:
                torch.save(single.state_dict(), stream)
            deployments[arm] = {"parameters": num, "dense_final_only": cost, "local_file": file.name,
                "checkpoint": evidence_ref(file), "source_checkpoint": facts["checkpoint"],
                "source_state_sha256": facts["model_state_sha256"], "model_state_sha256": state_sha(single),
                "removed_keys": sorted(POINT_KEYS), "retained_keys": list(single.state_dict()), "parity": tests}
        need(tuple(models) == ds.arms and tuple(deployments) == ("UJ",), "missing sealed models or deployment")
        pending[ds.tag] = {"issue": 115, "training_archive_commit": revision, "training_freeze": evidence_ref(dest / "freeze.json"),
            "training_evidence": evidence_ref(evidence), "source": evidence_ref(ds.source), "models": models,
            "deployment": deployments, "order": list(ds.arms), "test_assets": assets, "remaining_gpu_seconds": remaining,
            "max_model_images": len(ds.arms) * ds.test_images, "tile": 512, "overlap": 128, "precision": "bf16"}
    for ds in DATASETS:
        write_json(ds.destination / "evaluation_freeze.json", pending[ds.tag])
    write_json(DEST / "evaluation_freeze.json", {"datasets": {
        ds.tag: evidence_ref(ds.destination / "evaluation_freeze.json") for ds in DATASETS},
        "remaining_gpu_seconds": remaining, "max_model_images": 814})
    inventory("EVALUATION FROZEN")


def evaluate(run, ds):
    root = run.parent
    top = read(DEST / "evaluation_freeze.json")
    need(top["max_model_images"] == 814 and all(evidence_ref(d.destination / "evaluation_freeze.json")
        == top["datasets"][d.tag] for d in DATASETS), "all three endpoints must seal before evaluation")
    cap = top["remaining_gpu_seconds"]
    if ds.tag == "SHB":
        cap -= read(root / "SHA/official/scope.json")["gpu_seconds"]
    need(cap > 0, "shared GPU budget exhausted")

    def load(case, models, recipes, official):
        mapping = official["deployment"]["UJ"]
        frozen = read(ds.destination / "freeze.json")
        path = case / mapping["local_file"]
        ud = frozen["deployment_config"]
        for arm in ds.arms:
            need(block_hashes(models[arm]) == official["models"][arm]["trained_block_core_sha256"], "sealed cores differ")
        need(evidence_ref(path) == mapping["checkpoint"] and state_sha(models["UJ"]) == mapping["source_state_sha256"],
             "export file or source differs")
        single = deploy(models["UJ"], ud)
        state = torch.load(path, map_location="cpu", weights_only=True)
        need(state.keys() == single.state_dict().keys() and all(torch.equal(v, state[k]) for k, v in single.state_dict().items())
             and state_sha(single) == mapping["model_state_sha256"], "saved UJ density export differs")
        single.load_state_dict(state, strict=True)
        return {arm: single if arm == "UJ" else models[arm] for arm in ds.arms}, dict.fromkeys(ds.arms, ud)

    gpu(run, ds.source, destination=ds.destination, derived=ds.derived, verify=ds.verify, train_images=ds.train_images,
        test_images=ds.test_images, load_models=load, arms=ds.arms, max_seconds=cap)


def statistics(data, total):
    summaries, contrasts, by_image = [], [], []
    fields = ("image_id", "group", "width", "height", "official_gt", "gt", "tiles")
    match = [tuple(r[k] for k in fields) for r in data["BD"]]
    need(len(match) == total and all(match == [tuple(r[k] for k in fields) for r in data[arm]] for arm in CELLS),
         "four factorial cohorts or GT differ")
    for arm in CELLS:
        by_image.extend({"arm": arm, **r, "signed_error": r["predicted"] - r["official_gt"],
                         "clean_error": r["predicted"] - r["gt"]} for r in data[arm])
    for group in ("all", "low", "mid", "high"):
        n = sum(group in ("all", r["group"]) for r in data["BD"])
        need(n > 0, "empty factorial density stratum")
        resamples = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
        draws = {}
        for arm in CELLS:
            rows = [r for r in data[arm] if group in ("all", r["group"])]
            pred, gt, clean = (np.asarray([r[k] for r in rows], dtype=float) for k in ("predicted", "official_gt", "gt"))
            error, cleaned = pred - gt, pred - clean
            game = np.array([[r[f"game{k}"] for k in range(4)] for r in rows])
            need(np.allclose(game[:, 0], np.abs(cleaned), atol=1e-10, rtol=0), "GAME0 parity failed")
            sampled = error[resamples]
            a = np.column_stack((np.abs(sampled).mean(1), np.sqrt((sampled**2).mean(1)), sampled.mean(1),
                                 game[resamples].mean(1)))
            draws[arm] = a
            sse = float((error**2).sum())
            summaries.append({"arm": arm, "group": group, "images": n, "predicted_total": float(pred.sum()),
                "original_gt": int(gt.sum()), "cleaned_gt": int(clean.sum()), "mse": sse/n, "sse": sse,
                "global_mse_contribution": sse/total, "clean_mae": float(np.abs(cleaned).mean()),
                "clean_rmse": float(np.sqrt((cleaned**2).mean())), "clean_bias": float(cleaned.mean()),
                **dict(zip(METRICS, map(float, a[0]), strict=True))})
        for name, weights in EFFECTS.items():
            effect = sum(weights[arm] * draws[arm] for arm in weights)
            lo, hi = np.quantile(effect[1:], (.025, .975), axis=0)
            for k, v, lower, upper in zip(METRICS, effect[0], lo, hi, strict=True):
                if name != "interaction" or k in ("mae", "rmse"):
                    contrasts.append({"contrast": name, "group": group, "images": n, "metric": k, "difference": float(v),
                                      "ci025": float(lower), "ci975": float(upper), "draws": 2000, "seed": 2000})
    return summaries, contrasts, by_image


def collect(run, ds):
    src, target = run / ds.tag, ds.destination / "results"
    target.mkdir()
    for name in ("eval.exit", "eval.log", "eval.started_at", "eval.ended_at"):
        copyfile(src / name, target / name)
    output = src / "official"
    if (src / "eval.exit").read_text().strip() != "0":
        if output.exists():
            copytree(output, target / "partial_official")
        return None
    frozen = read(ds.destination / "freeze.json")
    epath = ds.destination / "evaluation_freeze.json"
    official, scope, binding = read(epath), read(output / "scope.json"), read(output / "binding.json")
    cohort, assets = ds.verify(ds.source, frozen)
    need(tuple(scope["ordered_models"]) == ds.arms and scope["model_images"] == len(ds.arms) * ds.test_images
         and binding["freeze"] == evidence_ref(epath) and assets == official["test_assets"], "new sweep scope differs")
    for name in ("scope.json", "binding.json"):
        copyfile(output / name, target / name)
    data, bound, resources = controls(ds, cohort, frozen)
    need(bound == frozen["controls"], "archived controls differ from freeze")
    write_json(target / "archived_controls.json", bound)
    for arm in ds.arms:
        out = output / arm
        need(not (out / "point").is_dir() and len(list((out / "density").glob("*.npz"))) == ds.test_images,
             f"{ds.tag}/{arm} did not use density-only deployment")
        data[arm] = density_ledger(out / "density", target / arm, cohort, frozen)
        trained = official["models"][arm]
        scored = official["deployment"].get(arm, trained)
        resources[arm] = read(out / "resources.json") | {"trained_parameters": trained["parameters"],
                         "scored_parameters": scored["parameters"], "nominal_final_tile_flops": scored["dense_final_only"]}
    rows, pairs, images = statistics(data, ds.test_images)
    for name, values in (("metrics.csv", rows), ("paired_bootstrap.csv", pairs), ("per_image.csv", images)):
        table(target / name, values)
    write_json(target / "resources.json", resources)
    return rows, pairs, resources, scope["gpu_seconds"]


def report(results, status):
    lines = ["# LC-030A · Shared × auxiliary density factorial", "", f"**{status}**.", "",
             "The matrices use identical images within each dataset. SHA BJ is historical full-dual density output.",
             "Its strict pruning comparison is synthetic only. SHB BJ and the new UJ arms used pruned density-only scoring.",
             "SHA UD is hash-verified from draft PR #110, whose separate review remains pending.", ""]
    direction = []
    for tag, (rows, pairs, resources, _) in results.items():
        lines.extend([f"## {tag}", "", "| Arm | MAE | RMSE | MSE | Bias | GAME0 | GAME1 | GAME2 | GAME3 |",
                      "|---|---:|---:|---:|---:|---:|---:|---:|---:|"])
        for r in rows:
            if r["group"] == "all":
                keys = ("mae", "rmse", "mse", "bias", "GAME0", "GAME1", "GAME2", "GAME3")
                lines.append(f"| {r['arm']} | " + " | ".join(f"{r[k]:.6f}" for k in keys) + " |")
        lines.extend(["", "| Contrast | Metric | Estimate | Nominal 95% CI |", "|---|---|---:|---:|"])
        overall = [r for r in pairs if r["group"] == "all" and r["metric"] in ("mae", "rmse")]
        direction.append(all(r["difference"] < 0 for r in overall if r["contrast"] == "BJ-UJ"))
        for r in overall:
            lines.append(f"| {r['contrast']} | {r['metric']} | {r['difference']:+.6f} | [{r['ci025']:+.6f}, {r['ci975']:+.6f}] |")
        lines.extend(["", "| Arm | Training params | Scored params | Nominal final FLOPs/tile | Median ms/image | Peak reserved bytes |",
                      "|---|---:|---:|---:|---:|---:|"])
        for arm in CELLS:
            r = resources[arm]
            lines.append(f"| {arm} | {r['trained_parameters']:,} | {r['scored_parameters']:,} | "
                         f"{r['nominal_final_tile_flops']:,} | {r['ms_median']:.2f} | {r['peak_reserved_bytes']:,} |")
        lines.extend(["", f"[{tag} strata and totals]({tag}/results/metrics.csv) · "
                      f"[All paired intervals]({tag}/results/paired_bootstrap.csv) · [Per image]({tag}/results/per_image.csv)", ""])
    if len(direction) == 2:
        ok = "met" if all(direction) else "missed"
        lines.extend([f"The registered directional B-Aux criterion across both datasets was **{ok}**.", ""])
    lines.extend(["The interaction uses all four metrics recomputed on the same bootstrap draw, including each RMSE.",
                  "Nominal intervals use 2,000 paired resamples at seed 2000. The experiment compares independently initialized",
                  "recipes on previously observed official sets at one model seed. Adoption is reserved for owner review.",
                  "", "[Training](training.md) · [Hash inventory](evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")


def archive(run):
    results = {}
    for name in ("eval.exit", "eval.log", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, DEST / name)
    for ds in DATASETS:
        if (run / ds.tag / "eval.exit").exists():
            result = collect(run, ds)
            if result:
                results[ds.tag] = result
    success = (run / "eval.exit").read_text().strip() == "0"
    need(not success or (len(results) == 2 and sum(v[3] for v in results.values()) +
         sum(read(run / ds.tag / "training/progress.json")["gpu_budget_seconds_used"] for ds in DATASETS) <= CAP),
         "combined evaluation archive or budget differs")
    status = "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED"
    report(results, status)
    inventory(status)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--dataset", choices=BY_TAG)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "gpu":
        evaluate(args.run, BY_TAG[args.dataset])
    else:
        {"freeze": freeze_eval, "archive": archive}[args.phase](args.run)
