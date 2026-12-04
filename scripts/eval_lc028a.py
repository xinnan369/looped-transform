"""Export sealed J as a single-head model and score both SHB density deployments."""

import argparse
from pathlib import Path
from shutil import copyfile, copytree

import numpy as np
import torch

from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import make_model, state_sha, write_json
from loopcrowd.inference import predict_image
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc021a import trained_models, verified_official
from scripts.eval_lc026a import density_ledger, gpu
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc015b import read
from scripts.run_lc021a import check_binding
from scripts.run_lc028a import ARMS, BUDGET_SECONDS, DERIVED, DEST, FREEZE, SOURCE, TEST, TRAIN, UPDATES, sources


EVAL = DEST / "evaluation_freeze.json"
POINT_KEYS = {f"{layer}.{suffix}" for layer in ("point_logits", "point_offsets", "coordinate_update")
              for suffix in ("weight", "bias")}
METRICS = ("mae", "rmse", "bias", "GAME0", "GAME1", "GAME2", "GAME3")


def deploy(joint, config):
    with torch.random.fork_rng(devices=[]):
        model = make_model(config, initialize=False).eval()
    full, expected = joint.state_dict(), model.state_dict()
    need(set(full) - set(expected) == POINT_KEYS and expected.keys() <= full.keys(),
         "deployment may remove exactly the six point-only tensors")
    values = {k: full[k] for k in expected}
    need(all(values[k].shape == v.shape and values[k].dtype == v.dtype for k, v in expected.items()),
         "deployment tensor shape or dtype differs")
    model.load_state_dict(values, strict=True)
    need(all(torch.equal(v, values[k]) for k, v in model.state_dict().items()), "deployment mapping or live BN differs")
    return model


@torch.inference_mode()
def parity(joint, model, config):
    from PIL import Image

    before = state_sha(joint), state_sha(model)
    proof = []
    rng = torch.Generator().manual_seed(2000)
    for precision in ("fp32", "bf16"):
        for n, height, width in ((1, 64, 64), (2, 96, 128), (3, 80, 72)):
            image = torch.randn(n, 3, height, width, generator=rng)
            calls = []
            hooks = [layer.register_forward_hook(lambda _m, _a, _r, k=name: calls.append(k))
                     for name, layer in (("block", model.blocks[0]), ("decode", model.fuse), ("density", model.density))]
            try:
                with torch.autocast("cpu", dtype=torch.bfloat16, enabled=precision == "bf16"):
                    a = joint(image)["density"]
                    b = model(image)["density"]
            finally:
                for hook in hooks:
                    hook.remove()
            diff = (a.double() - b.double()).abs()
            need(torch.isfinite(a).all() and torch.isfinite(b).all() and torch.equal(a, b)
                 and calls == ["block"] * 4 + ["decode", "density"], "J density pruning parity or execution graph differs")
            proof.append({"precision": precision, "shape": list(image.shape), "max_abs": float(diff.max()),
                          "max_relative": float((diff / a.double().abs().clamp_min(1e-12)).max()), "calls": calls})
        synthetic = Image.fromarray(np.random.default_rng(42).integers(0, 256, (81, 110, 3), dtype=np.uint8))
        captured = []
        output = predict_image(model, synthetic, config | {"tile_size": 64, "tile_overlap": 16, "precision": precision},
                               torch.device("cpu"), require_finite=True, density_observer=lambda t, m: captured.append((t, m)))
        maps, boxes, bounds = [m for _, m in captured], [t["image_xyxy"] for t, _ in captured], [
            t["ownership_xyxy"] for t, _ in captured]
        totals = [float(integrate_tiles(maps, boxes, bounds, 110, 81, 2**k).sum()) for k in range(4)]
        need(output is None and np.allclose(totals, totals[0], atol=1e-9, rtol=0), "pruned synthetic tile conservation differs")
        proof.append({"precision": precision, "synthetic_tiles": len(maps), "mass_by_game_level": totals})
    need(before == (state_sha(joint), state_sha(model)), "synthetic deployment probe changed state")
    return proof


def compute(model):
    params = sum(p.numel() for p in model.parameters())
    cost = forward_costs(model, torch.zeros(1, 3, 512, 512))
    need(params == 1637505 and cost["dense_flops"] == 40364195840, "pruned graph parameter or FLOP count differs")
    return {"parameters": params, "dense_final_only": cost["dense_flops"]}


def freeze_eval(run, source):
    train = read(FREEZE)
    commit = check_binding(train, derived=DERIVED)
    progress = read(run / "training/progress.json")
    remaining = BUDGET_SECONDS - progress["gpu_budget_seconds_used"]
    need(not EVAL.exists() and remaining > 0 and train["fixed_sources"] == sources()
         and read(DEST / "training/evidence.json")["density_updates_archived"] == 8000, "SHB official preflight failed")
    cohort, assets = verified_official(source, train)
    sealed = {arm: (model, facts) for arm, model, facts in trained_models(
        run, train, destination=DEST, arms=ARMS, train_images=TRAIN)}
    need(tuple(sealed) == ARMS and len(cohort) == TEST and all(f["ema_step"] == UPDATES for _, f in sealed.values()),
         "both complete E80/4000 checkpoints are required")
    d, d_facts = sealed["D"]
    j, j_facts = sealed["J"]
    recipe = train["plans"]["D"]["config"]
    deployed = deploy(j, recipe)
    proof = parity(j, deployed, recipe)
    checkpoint = run / "J-density.deploy.pt"
    with checkpoint.open("xb") as stream:
        torch.save(deployed.state_dict(), stream)
    mapping = {"source_checkpoint": j_facts["checkpoint"], "source_model_state_sha256": j_facts["model_state_sha256"],
               "checkpoint": evidence_ref(checkpoint), "local_file": checkpoint.name, "config": recipe,
               "model_state_sha256": state_sha(deployed), "retained_keys": list(deployed.state_dict()),
               "removed_keys": sorted(POINT_KEYS), "parity": proof, **compute(deployed)}
    need(compute(d) == {k: mapping[k] for k in ("parameters", "dense_final_only")},
         "D and deployed J inference costs differ")
    write_json(EVAL, {"issue": 111, "training_archive_commit": commit, "training_freeze": evidence_ref(FREEZE),
        "training_evidence": evidence_ref(DEST / "training/evidence.json"), "source": evidence_ref(source),
        "models": {"D": d_facts, "J": j_facts}, "deployment": {"J": mapping}, "test_assets": assets,
        "order": list(ARMS), "max_model_images": 632, "remaining_gpu_seconds": remaining,
        "tile": 512, "overlap": 128, "precision": "bf16", "GAME": "valid-cell fractional ownership"})
    print("Both sealed E80 endpoints verified. Trained J and the strict density-only export matched exactly on CPU.", flush=True)


def load_deployment(run, models, recipes, official):
    facts = official["deployment"]["J"]
    j = models["J"]
    path = run / facts["local_file"]
    need(evidence_ref(path) == facts["checkpoint"] and state_sha(j) == facts["source_model_state_sha256"]
         and facts["config"] == recipes["D"] and facts["source_checkpoint"] == official["models"]["J"]["checkpoint"],
         "J deployment provenance differs")
    model = deploy(j, recipes["D"])
    exported = torch.load(path, map_location="cpu", weights_only=True)
    need(exported.keys() == model.state_dict().keys()
         and all(torch.equal(value, exported[k]) for k, value in model.state_dict().items())
         and state_sha(model) == facts["model_state_sha256"], "J deployment file differs from the sealed strict mapping")
    model.load_state_dict(exported, strict=True)
    return {"D": models["D"], "J": model}, {"D": recipes["D"], "J": recipes["D"]}


def statistics(data, *, labels=("D", "J"), total=TEST):
    rows, differences, per_image = [], [], []
    keys = ("image_id", "group", "width", "height", "official_gt", "gt", "tiles")
    reference, candidate = labels
    need([tuple(r[k] for k in keys) for r in data[reference]] == [tuple(r[k] for k in keys) for r in data[candidate]],
         "paired SHB IDs or labels differ")
    for arm, values in data.items():
        per_image.extend({"arm": arm, **r, "signed_error": r["predicted"] - r["official_gt"],
                          "absolute_error": abs(r["predicted"] - r["official_gt"])} for r in values)
    for group in ("all", "low", "mid", "high"):
        draws, point = {}, {}
        n = sum(group in ("all", r["group"]) for r in data[reference])
        need(n > 0, "empty SHB stratum")
        selected = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
        for arm, values in data.items():
            subset = [r for r in values if group in ("all", r["group"])]
            pred, gt, clean = (np.array([r[k] for r in subset], dtype=float) for k in ("predicted", "official_gt", "gt"))
            error, clean_error = pred - gt, pred - clean
            game = np.array([[r[f"game{k}"] for k in range(4)] for r in subset])
            need(np.allclose(game[:, 0], np.abs(clean_error), atol=1e-10, rtol=0), "GAME0 differs from clean MAE")
            sample = error[selected]
            draws[arm] = np.column_stack((np.abs(sample).mean(1), np.sqrt((sample**2).mean(1)),
                                         sample.mean(1), game[selected].mean(1)))
            point[arm] = draws[arm][0]
            sse = float((error**2).sum())
            rows.append({"arm": arm, "group": group, "images": n, "predicted_total": float(pred.sum()),
                         "original_gt": int(gt.sum()), "cleaned_gt": int(clean.sum()), "mse": sse/n,
                         "sse": sse, "global_mse_contribution": sse/total,
                         "clean_mae": float(np.abs(clean_error).mean()), "clean_rmse": float(np.sqrt((clean_error**2).mean())),
                         "clean_bias": float(clean_error.mean()), **dict(zip(METRICS, map(float, point[arm]), strict=True))})
        delta = point[candidate] - point[reference]
        lo, hi = np.quantile((draws[candidate] - draws[reference])[1:], (.025, .975), axis=0)
        differences.extend({"group": group, "images": n, "metric": key, "j_minus_d": float(v),
                            "relative_percent": float(100*v/base) if base else None,
                            "ci025": float(low), "ci975": float(high), "draws": 2000, "seed": 2000}
                           for key, v, base, low, high in zip(METRICS, delta, point[reference], lo, hi, strict=True))
    return rows, differences, per_image


def report(rows, contrasts, official, resources):
    pair = {r["metric"]: r for r in contrasts if r["group"] == "all"}
    improved = all(pair[k]["j_minus_d"] < 0 for k in ("mae", "rmse"))
    lines = ["# LC-028A · SHB density-only deployment with optional point supervision", "",
             "**COMPLETE / READY_FOR_REVIEW**.", "",
             "D and J trained from scratch on 400 SHB images for 4,000 updates each. D and pruned J each evaluated",
             "316 official images once. Both deployed graphs have 1,637,505 parameters and 40,364,195,840 nominal",
             "dense FLOPs per final 512-pixel tile. The J training graph retains the point auxiliary modules.",
             "The trained J and exported density maps agreed exactly on the frozen FP32/BF16 synthetic probes.", "",
             "| Arm | Original MAE | RMSE | MSE | Bias | Pred. total | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    keys = ("mae", "rmse", "mse", "bias", "predicted_total", "clean_mae", "clean_rmse", "GAME0", "GAME1", "GAME2", "GAME3")
    for r in rows:
        if r["group"] == "all":
            lines.append(f"| {r['arm']} | " + " | ".join(f"{r[k]:.6f}" for k in keys) + " |")
    lines.extend(["", "| J minus D | Difference | Relative % | Nominal 95% CI |", "|---|---:|---:|---:|"])
    for k, r in pair.items():
        pct = f"{r['relative_percent']:+.2f}%" if r["relative_percent"] is not None else "N/A"
        lines.append(f"| {k} | {r['j_minus_d']:+.6f} | {pct} | [{r['ci025']:+.6f}, {r['ci975']:+.6f}] |")
    lines.extend(["", f"The SHA direction of lower J MAE and RMSE {'replicated' if improved else 'did not replicate'} on SHB point estimates.",
                  "The nominal intervals use 2,000 paired images resamples at seed 2000, conditional on one seed.",
                  "The training cohorts were separate and both official benchmarks have been observed.",
                  "Historical SHB E40/B2 B point and U point MAE/RMSE/nAP were 16.667722/25.704935/.352932",
                  "and 17.142405/28.787689/.357209. These describe different schedules and outputs.", "",
                  "| Arm | Training parameters | Train staged FLOPs per tile | Eval median / p95 ms | Eval peak reserved bytes |",
                  "|---|---:|---:|---:|---:|"])
    for arm, model in official["models"].items():
        res = resources[arm]
        lines.append(f"| {arm} | {model['parameters']:,} | {model['dense_midpoint_final']:,} | "
                     f"{res['ms_median']:.2f} / {res['ms_p95']:.2f} | {res['peak_reserved_bytes']:,} |")
    lines.extend(["", "[Per-image and mass checks](results/per_image.csv) · [Density groups](results/metrics.csv) · "
                  "[Paired intervals](results/paired_bootstrap.csv) · [J export and parity](evaluation_freeze.json) · "
                  "[Training](training.md) · [Evidence](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    return improved


def archive(run, source):
    root, output = DEST / "results", run / "official"
    root.mkdir()
    for name in ("eval.exit", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, root / name)
    save_gzip(run / "eval.log", root / "eval.log.gz")
    for name in ("binding.json", "scope.json"):
        if (output / name).is_file():
            copyfile(output / name, root / name)
    success = (run / "eval.exit").read_text().strip() == "0"
    rows, improved = [], None
    if success:
        official, frozen = read(EVAL), read(FREEZE)
        scope, binding = read(output / "scope.json"), read(output / "binding.json")
        cohort, assets = verified_official(source, frozen)
        need(scope["model_images"] == binding["max_model_images"] == 632 and assets == official["test_assets"]
             and binding["freeze"] == evidence_ref(EVAL) and tuple(scope["ordered_models"]) == ARMS
             and scope["gpu_seconds"] <= official["remaining_gpu_seconds"], "SHB scope differs")
        data, resources = {}, {}
        for arm in ARMS:
            src = output / arm
            need(not (src / "point").exists() and len(list((src / "density").glob("*.npz"))) == TEST,
                 "official SHB native output differs")
            data[arm] = density_ledger(src / "density", root / arm, cohort, frozen)
            resources[arm] = read(src / "resources.json")
        rows, paired, images = statistics(data)
        for name, res in (("metrics.csv", rows), ("paired_bootstrap.csv", paired), ("per_image.csv", images)):
            table(root / name, res)
        write_json(root / "resources.json", resources)
        improved = report(rows, paired, official, resources)
    else:
        if output.exists():
            copytree(output, root / "partial_official")
        (DEST / "results.md").write_text("# LC-028A\n\n**BLOCKED**. See [evaluation log](results/eval.log.gz).\n")
    write_json(root / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED",
        "J_improves_both_count_point_estimates": improved, "metrics": rows,
        "files": {p.relative_to(root).as_posix(): evidence_ref(p) for p in sorted(root.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze_eval(args.run, args.source)
    elif args.phase == "gpu":
        gpu(args.run, args.source, destination=DEST, derived=DERIVED, verify=verified_official,
            train_images=TRAIN, test_images=TEST, load_models=load_deployment)
    else:
        archive(args.run, args.source)
