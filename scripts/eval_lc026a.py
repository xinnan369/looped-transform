"""Run one joint native traversal per arm and reproduce all outputs from the archive."""

import argparse
import csv
import json
from pathlib import Path
from shutil import copyfile, copytree
from time import perf_counter

import numpy as np
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.benchmark import image_metrics, point_grid
from loopcrowd.data import load_rgb
from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import state_sha, write_json
from loopcrowd.inference import predict_image, tile_axis
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.archive_lc015b import GROUPS, ledger, measured
from scripts.eval_lc021a import subtypes, trained_models
from scripts.eval_lc022a import verified_official
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_binding, check_headroom
from scripts.run_lc024a import DEST as B80_ROOT
from scripts.run_lc026a import (ARMS, BASE, BUDGET_SECONDS, DERIVED, DEST, FREEZE, IMAGES, MIN_GIB, QPC_ROOT,
                               SOURCE, UPDATES)


EVAL = DEST / "evaluation_freeze.json"
NAMES = {"D": "D-density", "J": "J-density"}
POINTS = ("J-point", "QPC-point", "U80-point")
COUNT_CONTRASTS = (("D-density", "QPC-point"), ("J-density", "D-density"), ("J-density", "QPC-point"),
                   ("J-point", "QPC-point"), ("J-point", "U80-point"), ("J-density", "J-point"))
POINT_CONTRASTS = {f"J-point-{ref}": {"J-point": 1, ref: -1} for ref in POINTS[1:]}


def freeze_eval(run, source):
    config = read(FREEZE)
    commit = check_binding(config, derived=DERIVED)
    evidence = read(DEST / "training/evidence.json")
    progress = read(run / "training/progress.json")
    remaining = BUDGET_SECONDS - progress["gpu_budget_seconds_used"]
    need(not EVAL.exists() and remaining > 0 and evidence["density_updates_archived"] == 6080,
         "complete D and J training updates and GPU budget required")
    cohort, assets = verified_official(source, config)
    models = {}
    for arm, model, facts in trained_models(run, config, destination=DEST, arms=ARMS, train_images=IMAGES):
        x = torch.zeros(1, 3, 64, 64)
        with torch.inference_mode():
            pred = model(x)
        need(set(pred) == ({"density"} if arm == "D" else {"density", "logits", "offsets"})
             and torch.isfinite(pred["density"]).all() and (pred["density"] >= 0).all()
             and state_sha(model) == facts["model_state_sha256"], f"{arm}: synthetic sealed checkpoint probe failed")
        models[arm] = facts
    need(tuple(models) == ARMS and len(cohort) == 182, "missing model or official asset")
    write_json(EVAL, {"issue": 107, "training_archive_commit": commit, "training_freeze": evidence_ref(FREEZE),
        "training_evidence": evidence_ref(DEST / "training/evidence.json"), "source": evidence_ref(source),
        "models": models, "test_assets": assets, "order": list(ARMS), "max_model_images": 364,
        "remaining_gpu_seconds": remaining, "tile": 512, "overlap": 128, "count_strict": .31, "raw_strict": .05,
        "precision": "bf16", "GAME": "fractional owned valid stride-four cell area in exact global regions"})


def mass_rows(record, original, maps, bounds, ownership, density_group):
    w, h = record.image_width, record.image_height
    tiles = [([x, y, min(x + 512, w), min(y + 512, h)], [x0, y0, x1, y1])
             for y, y0, y1 in tile_axis(h, 512, 128) for x, x0, x1 in tile_axis(w, 512, 128)]
    need(np.array_equal(bounds, [a for a, _ in tiles]) and np.array_equal(ownership, [o for _, o in tiles]),
         f"{record.image_id}: tile geometry mismatch")
    need(maps.shape == (len(tiles), 128, 128) and maps.dtype == np.float32, "density map shape or precision differs")
    grids = [integrate_tiles(maps, bounds, ownership, w, h, 2**l) for l in range(4)]
    predicted = float(grids[0].sum())
    mass_error = max(abs(float(grid.sum()) - predicted) for grid in grids)
    need(np.isclose(mass_error, 0, atol=1e-9 + 1e-12 * predicted), "GAME region sums differ from density count")
    points = np.asarray(record.points).reshape(-1, 2)
    return {"image_id": record.image_id, "group": density_group, "width": w, "height": h, "tiles": len(tiles),
            "official_gt": len(original), "gt": len(points), "predicted": predicted, "mass_error": mass_error,
            **{f"game{l}": float(np.abs(grid - point_grid(points, w, h, 2**l)).sum()) for l, grid in enumerate(grids)}}


def gpu(run, source, *, destination=DEST, derived=DERIVED, verify=verified_official,
        train_images=IMAGES, test_images=182, load_models=None, arms=ARMS, max_seconds=None):
    freeze, evaluation = destination / "freeze.json", destination / "evaluation_freeze.json"
    config, official = read(freeze), read(evaluation)
    commit = check_binding(config, derived=derived)
    git("merge-base", "--is-ancestor", official["training_archive_commit"], commit)
    cohort, assets = verify(source, config)
    need(official["training_freeze"] == evidence_ref(freeze) and official["source"] == evidence_ref(source)
         and official["training_evidence"] == evidence_ref(destination / "training/evidence.json")
         and assets == official["test_assets"] and official["order"] == list(arms)
         and len(cohort) == test_images and official["max_model_images"] == len(arms) * test_images
         and 0 < official["remaining_gpu_seconds"] <= config["gpu_seconds_cap_including_evaluation"],
         "official freeze binding differs")
    models = {}
    for arm, model, facts in trained_models(run, config, destination=destination, arms=arms, train_images=train_images):
        need(all(official["models"][arm][k] == v for k, v in facts.items()), "bound E80 checkpoint differs")
        models[arm] = model
    recipes = {arm: config["plans"][arm]["config"] for arm in arms}
    if load_models is not None:
        models, recipes = load_models(run, models, recipes, official)
    check_headroom(min_gib=MIN_GIB)
    started = perf_counter()
    device = torch.device("cuda:0")
    output = run / "official"
    output.mkdir()
    write_json(output / "binding.json", {"commit": commit, "freeze": evidence_ref(evaluation), "order": list(arms),
               "max_model_images": len(arms) * test_images, "downloads": 0, "training_updates": 0,
               "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda})

    budget = official["remaining_gpu_seconds"] if max_seconds is None else min(official["remaining_gpu_seconds"], max_seconds)

    def check():
        need(perf_counter() - started < budget, "official GPU budget reached")

    for arm, model in models.items():
        recipe = recipes[arm]
        dual = recipe["density_regression"] == "dual"
        check()
        torch.cuda.empty_cache()
        check_headroom(allow_self=True, min_gib=MIN_GIB)
        model.to(device)
        torch.cuda.reset_peak_memory_stats(device)
        t_arm = perf_counter()
        root = output / arm
        maps_root, points_root = root / "density", root / "point"
        maps_root.mkdir(parents=True)
        if dual:
            points_root.mkdir()
        density_rows, raw_rows, clean_rows, times = [], [], [], []
        with (maps_root / "predictions.jsonl").open("x") as density_log, (
                (points_root / "predictions.jsonl") if dual else (root / "no_point_output.txt")).open("x") as point_log:
            for i, (record, original) in enumerate(cohort, 1):
                check()
                maps, bounds, windows = [], [], []

                def observe(tile, mass):
                    check()
                    maps.append(mass)
                    bounds.append(tile["image_xyxy"])
                    windows.append(tile["ownership_xyxy"])

                t0 = perf_counter()
                with load_rgb(record, source.parent) as image:
                    need(image.size == (record.image_width, record.image_height), "official native dimensions changed")
                    point = predict_image(model, image, recipe, device,
                                          export_identity=dual, require_finite=True, density_observer=observe)
                torch.cuda.synchronize(device)
                check()
                times.append(1000 * (perf_counter() - t0))
                name = f"{i:03}.npz"
                path = maps_root / name
                np.savez_compressed(path, maps=maps, tile_bounds=bounds, ownership=windows,
                                    cleaned_gt=record.points, original_gt=original)
                density_log.write(json.dumps({"image_id": record.image_id, "file": name, **evidence_ref(path)}) + "\n")
                density_log.flush()
                group = density_bin(density(record), config["density_tertiles"])
                density_rows.append(mass_rows(record, original, np.asarray(maps), bounds, windows, group))
                if dual:
                    p = points_root / name
                    np.savez_compressed(p, final_xy_score=point.candidates, final_owned=point.owned,
                                        final_ids=point.candidate_ids, tile_ids=point.tile_ids, tile_bounds=bounds,
                                        cleaned_gt=record.points, original_gt=original)
                    point_log.write(json.dumps({"image_id": record.image_id, "file": name, **evidence_ref(p)}) + "\n")
                    point_log.flush()
                    owned = point.count_candidates()
                    active = owned[owned[:, 2] > .31, :2]
                    w, h = record.image_width, record.image_height
                    ref = {"image_id": record.image_id, "width": w, "height": h, "density_group": group}
                    raw_rows.append(ref | image_metrics(original, w, h, predictions=active, allow_ungriddable_gt=True))
                    clean_rows.append(ref | image_metrics(record.points, w, h, predictions=active))
                else:
                    need(point is None, "density-only produced a point output")
        table(maps_root / "per_image.csv", density_rows)
        if dual:
            table(points_root / "official_per_image.csv", raw_rows)
            table(points_root / "cleaned_per_image.csv", clean_rows)
        write_json(root / "resources.json", {"images": len(density_rows), "ms_median": float(np.median(times)),
            "ms_p95": float(np.quantile(times, .95)), "seconds": perf_counter() - t_arm,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device), "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        model.cpu()
        expected = official.get("deployment", {}).get(arm, official["models"][arm])
        need(state_sha(model) == expected["model_state_sha256"], "evaluation mutated trained state")
        print(f"{arm}: archived {len(density_rows)} official traversals", flush=True)
    check()
    write_json(output / "scope.json", {"model_images": len(models) * test_images, "ordered_models": list(models),
                                      "gpu_seconds": perf_counter() - started, "training_updates": 0})


def archived_point(label, root, arm, cohort, model):
    base = root / "results"
    source = base / arm
    evidence = read(base / "evidence.json")
    need(evidence["status"] == "COMPLETE / READY_FOR_REVIEW", f"{label}: archived control unavailable")
    for path in [source / s for s in ("predictions.jsonl", "official_per_image.csv", "cleaned_per_image.csv")] + sorted(
            (source / "native").glob("*.npz")):
        need(evidence_ref(path) == evidence["files"][path.relative_to(base).as_posix()], f"{label}: archive mismatch {path}")
    return ledger(label, source, None, cohort, {label: model}, native=source / "native",
                  reused=True, count_cutoff=.31, expected_images=182)


def density_ledger(src, dst, cohort, freeze):
    if dst is not None:
        dst.mkdir()
    index = [json.loads(line) for line in (src / "predictions.jsonl").read_text().splitlines()]
    with (src / "per_image.csv").open() as stream:
        prior = list(csv.DictReader(stream))
    rows = []
    for i, ((record, original), ref, old) in enumerate(zip(cohort, index, prior, strict=True), 1):
        path = src / f"{i:03}.npz"
        need(ref == {"image_id": record.image_id, "file": path.name, **evidence_ref(path)}, "density NPZ index mismatch")
        with np.load(path, allow_pickle=False) as f:
            need(np.array_equal(f["cleaned_gt"], record.points) and np.array_equal(f["original_gt"], original),
                 "archived density labels differ")
            row = mass_rows(record, original, f["maps"], f["tile_bounds"], f["ownership"],
                            density_bin(density(record), freeze["density_tertiles"]))
        need(all(old[k] == v if isinstance(v, str) else float(old[k]) == v for k, v in row.items()),
             "reintegrated archived density metric differs")
        rows.append(row)
        if dst is not None:
            copyfile(path, dst / path.name)
    if dst is not None:
        for name in ("predictions.jsonl", "per_image.csv"):
            copyfile(src / name, dst / name)
    return rows


def summarize(data, target):
    summaries, paired = [], []
    for group in GROUPS:
        draws = {}
        ids = None
        for arm, rows in data.items():
            rows = [r for r in rows if group in ("all", r["group"])]
            observed = [(r["image_id"], r["official_gt"], r["gt"]) for r in rows]
            ids = observed if ids is None else ids
            need(ids == observed and rows, "paired official cohort differs")
            n = len(rows)
            pred, orig, clean = (np.asarray([r[k] for r in rows], dtype=float) for k in ("predicted", "official_gt", "gt"))
            error, cleaned = pred - orig, pred - clean
            samples = np.random.default_rng(2000).integers(n, size=(2000, n))
            value = np.stack((np.abs(error[samples]).mean(1), np.sqrt((error[samples]**2).mean(1)),
                              error[samples].mean(1)), axis=1)
            summary = {"arm": arm, "group": group, "images": n, "original_mae": np.abs(error).mean(),
                       "original_rmse": np.sqrt((error**2).mean()), "original_mse": (error**2).mean(),
                       "bias": error.mean(), "cleaned_bias": cleaned.mean(), "cleaned_mae": np.abs(cleaned).mean(),
                       "cleaned_rmse": np.sqrt((cleaned**2).mean()), "predicted_total": pred.sum(),
                       "official_gt": orig.sum(), "cleaned_gt": clean.sum(), "sse": (error**2).sum(),
                       "mse_contribution_to_all_182": (error**2).sum() / 182,
                       **{f"game{l}": np.mean([r[f"game{l}"] for r in rows]) for l in range(4)}}
            summaries.append(summary)
            draws[arm] = np.asarray([summary[k] for k in ("original_mae", "original_rmse", "bias")]), value
        for a, b in COUNT_CONTRASTS:
            point_a, sample_a = draws[a]
            point_b, sample_b = draws[b]
            lo, hi = np.quantile(sample_a - sample_b, (.025, .975), axis=0)
            for k, v, low, high in zip(("MAE", "RMSE", "bias"), point_a-point_b, lo, hi, strict=True):
                paired.append({"contrast": f"{a} minus {b}", "group": group, "metric": k, "images": len(ids),
                               "estimate": v, "ci025": low, "ci975": high, "draws": 2000, "seed": 2000})
    table(target / "count_metrics.csv", summaries)
    table(target / "paired_counts.csv", paired)
    return {r["arm"]: r for r in summaries if r["group"] == "all"}


def archive(run, source):
    target, src = DEST / "results", run / "official"
    target.mkdir()
    for name in ("eval.exit", "eval.started_at", "eval.ended_at"):
        copyfile(run / name, target / name)
    save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "scope.json"):
        if (src / name).is_file():
            copyfile(src / name, target / name)
    success = (run / "eval.exit").read_text().strip() == "0"
    rows, decision = {}, {}
    if success:
        binding, scope = read(src / "binding.json"), read(src / "scope.json")
        frozen, training = read(EVAL), read(FREEZE)
        need(binding["freeze"] == evidence_ref(EVAL) and binding["order"] == scope["ordered_models"] == list(ARMS)
             and scope["model_images"] == 364 and scope["gpu_seconds"] <= frozen["remaining_gpu_seconds"], "official scope differs")
        cohort, assets = verified_official(source, training)
        need(assets == frozen["test_assets"], "evaluation assets differ")
        data = {}
        for arm in ARMS:
            (target / arm).mkdir()
            data[NAMES[arm]] = density_ledger(src / arm / "density", target / arm / "density", cohort, training)
            copyfile(src / arm / "resources.json", target / arm / "resources.json")
        models = {"J-point": frozen["models"]["J"],
                  "QPC-point": read(QPC_ROOT / "evaluation_freeze.json")["models"]["B"],
                  "U80-point": read(B80_ROOT / "evaluation_freeze.json")["models"]["U"]}
        point = {"J-point": ledger("J-point", src / "J/point", target / "J-point", cohort, models,
                                   reused=False, count_cutoff=.31, expected_images=182),
                 "QPC-point": archived_point("QPC-point", QPC_ROOT, "B", cohort, models["QPC-point"]),
                 "U80-point": archived_point("U80-point", B80_ROOT, "U", cohort, models["U80-point"])}
        subtypes(target, {"J-point": point["J-point"]}, cohort)
        ap = measured(point, models, target, arms=POINTS, contrasts=POINT_CONTRASTS, write_internal=False, count_details=True)
        data.update({arm: vals[0] for arm, vals in point.items()})
        rows = summarize(data, target)
        deltas = []
        for left, right in zip(data["J-density"], data["J-point"], strict=True):
            need(left["image_id"] == right["image_id"], "J output IDs differ")
            d = left["predicted"] - right["predicted"]
            deltas.append({"image_id": left["image_id"], "group": left["group"], "density_count": left["predicted"],
                           "point_count": right["predicted"], "signed": d, "absolute": abs(d)})
        table(target / "j_head_disagreement.csv", deltas)
        table(target / "j_head_disagreement_grouped.csv", [
            {"group": g, "images": len(group), "signed": np.mean([r["signed"] for r in group]),
             "absolute": np.mean([r["absolute"] for r in group])}
            for g in GROUPS for group in ([r for r in deltas if g in ("all", r["group"])],)])
        decision = report(rows, ap, frozen, target)
    else:
        if src.exists():
            copytree(src, target / "partial_official")
        (DEST / "results.md").write_text("# LC-026A\n\n**BLOCKED**. See [evaluation log](results/eval.log.gz).\n")
    write_json(target / "evidence.json", {"status": "COMPLETE / READY_FOR_REVIEW" if success else "BLOCKED",
        "point_estimates": rows, "decision": decision,
        "files": {p.relative_to(target).as_posix(): evidence_ref(p) for p in sorted(target.rglob("*")) if p.is_file()}})


def report(rows, point, frozen, target):
    decision = {
        "density_only_improves_both_count_metrics_vs_qpc": all(rows["D-density"][m] < rows["QPC-point"][m]
                                                               for m in ("original_mae", "original_rmse")),
        "dual_density_retains_or_improves_both_count_metrics": all(rows["J-density"][m] <= rows["D-density"][m]
                                                                 for m in ("original_mae", "original_rmse")),
        "dual_point_retains_or_improves_qpc_nap": point["J-point"]["local_nap"] >= point["QPC-point"]["local_nap"],
    }
    lines = ["# LC-026A · SHA density and dual-head comparison", "", "**COMPLETE / READY_FOR_REVIEW**.", "",
             "Both E80 models scored the same 182 previously observed official SHA images once. J emitted density and point",
             "outputs from the same tile forward. Continuous density mass is the primary count for D and J.",
             "Controls come from saved coordinates. D and J differ in head and supervision. U80 is a point-only control.",
             "", "| Output | Original MAE | Original RMSE | Original MSE | Clean MAE | Clean RMSE | GAME0 | GAME1 | GAME2 | GAME3 | Bias | Total | Local nAP |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for label, row in rows.items():
        metrics = ("original_mae", "original_rmse", "original_mse", "cleaned_mae", "cleaned_rmse",
                   "game0", "game1", "game2", "game3", "bias", "predicted_total")
        nap = f"{point[label]['local_nap']:.6f}" if label in point else "N/A"
        lines.append(f"| {label} | " + " | ".join(f"{row[key]:.6f}" for key in metrics) + f" | {nap} |")
    lines.extend(["", "| Arm | Parameters | Nominal FLOPs per final 512 tile | Midpoint + final |",
                  "|---|---:|---:|---:|"])
    for arm, model in frozen["models"].items():
        lines.append(f"| {arm} | {model['parameters']:,} | {model['dense_final_only']:,} | {model['dense_midpoint_final']:,} |")
    lines.extend(["", f"- D improves both count point estimates versus QPC: **{decision['density_only_improves_both_count_metrics_vs_qpc']}**.",
                  f"- J density retains or improves both D count point estimates: **{decision['dual_density_retains_or_improves_both_count_metrics']}**.",
                  f"- J point retains or improves QPC nAP: **{decision['dual_point_retains_or_improves_qpc_nap']}**.",
                  "", "Use both heads' point estimates and paired intervals in owner review before selecting any follow-up. F4-B + QPC",
                  "remains the existing point recipe under review. No further training was started.",
                  "The paired intervals are nominal single-seed image bootstrap intervals. They do not establish equivalence.",
                  "", "[Paired count intervals](results/paired_counts.csv) · [Point-only pooled AP intervals](results/paired_bootstrap.csv) · "
                  "[Density strata and SSE](results/count_metrics.csv) · [J-point FP subtypes](results/official_density_decomposition.csv) · "
                  "[J head disagreement](results/j_head_disagreement_grouped.csv) · [Training](training.md) · [Evidence](results/evidence.json)"])
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return decision


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu", "archive"))
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    {"freeze": freeze_eval, "gpu": gpu, "archive": archive}[args.phase](args.run, args.source)
