"""Run one post-seal validation pass and compare with frozen LC-032A controls."""

import argparse
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from loopcrowd.experiment import state_sha, write_json
from loopcrowd.inference import predict_image
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc032a import GROUPS, aggregate, calculate, labels, layout, verify_predictions
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc015b import read
from scripts.run_lc021a import check_headroom
from scripts.run_lc032a import ROOT, bound
from scripts.run_lc033a import ARM, CAP, DEST, EPOCHS, FREEZE, PREV, UPDATES, read_csv


def infer(run, *, freeze_path=FREEZE, arm=ARM, cap=CAP, prune=None):
    frozen = read(freeze_path)
    _, revision, assets = bound(frozen, ("val",))
    rows = assets["records"]["val"]
    assert len(rows) == 500 and len({r["id"] for r in rows}) == 500
    gt = labels(rows)
    meta = read(run / "training/sealed.json")[arm]
    assert read(run / "training/progress.json")["status"] == "completed" and meta["training_commit"] == revision
    endpoint = {"epoch": 80, "ema_step": UPDATES}
    cfg = frozen["plans"][arm]["config"]
    model, _ = reconstruct({"path": meta["checkpoint_path"], "config_sha256": meta["config_sha256"],
                            **meta["checkpoint"], **endpoint}, cfg, frozen["derived_manifest"]["sha256"],
                           revision, endpoint, require_validation=False)
    before = state_sha(model)
    plan = frozen["plans"][arm]
    assert before == meta["model_state_sha256"] and meta["parameters"] == plan["parameters"]
    assert meta["dense_final_only"] == plan["final_only"]["dense_flops"]
    if prune is not None:
        model, cfg = prune(run, model, plan)
        before = state_sha(model)
    assert (cfg["tile_size"], cfg["tile_overlap"], cfg["precision"]) == (512, 128, "bf16")
    check_headroom(min_gib=12)
    start = float((run / "budget.start").read_text())

    def check():
        if perf_counter() - start >= cap:
            raise TimeoutError(f"Combined {cap}-second training and validation limit reached")

    check()
    device = torch.device("cuda:0")
    case = run / "official"
    case.mkdir()
    write_json(case / "binding.json", {"commit": revision, "freeze": evidence_ref(freeze_path),
               "source_checkpoint": meta["checkpoint"], "source_state": before, "device": torch.cuda.get_device_name(0)})
    model.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    scores, times = [], []
    begin = perf_counter()
    with (case / "native_index.jsonl").open("x") as index:
        for i, row in enumerate(rows, 1):
            check()
            geometry = layout(row["width"], row["height"])
            maps = np.empty((len(geometry), 128, 128), dtype=np.float32)
            boxes, windows = [], []

            def capture(tile, mass):
                check()
                maps[len(boxes)] = mass
                boxes.append(tile["image_xyxy"])
                windows.append(tile["ownership_xyxy"])

            t = perf_counter()
            with Image.open(ROOT / row["path"]) as image:
                assert image.size == (row["width"], row["height"])
                with image.convert("RGB") as rgb:
                    out = predict_image(model, rgb, cfg, device, require_finite=True, density_observer=capture)
            torch.cuda.synchronize(device)
            times.append((perf_counter() - t) * 1000)
            assert out is None and len(boxes) == len(geometry)
            score = calculate(row, maps, boxes, windows, gt[row["id"]])
            file = case / f"{row['id']}.npz"
            np.savez(file, maps=maps, tile_bounds=boxes, ownership=windows)
            index.write(json.dumps({"id": row["id"], "file": file.name, **evidence_ref(file)}) + "\n")
            index.flush()
            scores.append(score | {"batch1_ms": times[-1]})
            if i % 50 == 0:
                print(f"{arm} public validation {i}/500", flush=True)
    check()
    table(case / "per_image.csv", scores)
    model.cpu()
    assert before == state_sha(model)
    write_json(case / "resources.json", {"images": len(scores), "tiles": sum(r["tiles"] for r in scores),
               "seconds": perf_counter() - begin, "median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
               "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
               "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "state_before": before, "state_after": state_sha(model)})
    write_json(case / "scope.json", {"combined_seconds": perf_counter()-start, "val_images": len(scores),
               "hidden_test_images": 0, "optimizer_updates": 0, "downloads": 0})


def intervals(current, historical):
    ids = [r["id"] for r in current]
    assert ids == [r["id"] for r in historical] and len(set(ids)) == len(ids) == 500
    counts = np.array([r["original_gt"] for r in current])
    assert np.array_equal(counts, [int(r["original_gt"]) for r in historical])
    error = np.array([[float(r["predicted"]) for r in rows] for rows in (current, historical)]) - counts
    indices = np.vstack((np.arange(500), np.random.default_rng(2000).integers(500, size=(2000, 500))))
    sample = error[:, indices]
    output = []
    for name, scores in (("MAE", np.abs(sample).mean(-1)), ("RMSE", np.sqrt(np.square(sample).mean(-1)))):
        diff = scores[0] - scores[1]
        lo, hi = np.quantile(diff[1:], [.025, .975])
        output.append({"contrast": "BD-R minus BD", "metric": name, "draws": 2000, "seed": 2000,
                       "delta": float(diff[0]), "ci95_low": float(lo), "ci95_high": float(hi)})
    return output


def trajectory():
    out = []
    archive = read_csv(DEST / "training/density_updates.csv")
    base = read_csv(PREV / "training/density_updates.csv")
    for e in EPOCHS:
        for arm, rows in (("BD", base), (ARM, archive)):
            group = [row for row in rows if row["arm"] == arm and int(row["epoch"]) == e]
            if group:
                assert [int(row["batch"]) for row in group] == list(range(1, 390))
                weights = [8] * 388 + [5]
                gt, pred = (sum(float(row[f"density_final_{kind}_mass"]) * n for row, n in zip(group, weights, strict=True))
                            for kind in ("target", "predicted"))
                out.append({"arm": arm, "epoch": e, "total_target": gt, "total_prediction": pred, "mass_ratio": pred/gt})
    return out


def archive(run):
    target = DEST / "inference"
    source = run / "official"
    target.mkdir()
    frozen = read(FREEZE)
    assert evidence_ref(PREV / "evidence.json") == frozen["control_archive"]
    control = read(PREV / "evidence.json")["files"]
    for name in ("training/epochs.csv", "training/density_updates.csv", "val_metrics.csv", "inference/BD/val/per_image.csv", "inference/BJ/val/per_image.csv"):
        assert evidence_ref(PREV / name) == control[name]
    for part in ("started_at", "ended_at", "exit"):
        name = f"eval.{part}"
        if (run / name).is_file():
            shutil.copyfile(run / name, target / name)
    if (run / "eval.log").is_file():
        save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "per_image.csv", "native_index.jsonl", "resources.json", "scope.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    train_ok = (run / "train.exit").read_text().strip() == "0"
    eval_ok = (run / "eval.exit").exists() and (run / "eval.exit").read_text().strip() == "0"
    status = "READY_FOR_REVIEW" if train_ok and eval_ok else "BLOCKED"
    lines = [f"# LC-033A · {status}", ""]
    if (DEST / "training/epochs.csv").is_file():
        motion = trajectory()
        table(DEST / "mass_trajectory.csv", motion)
    if status == "READY_FOR_REVIEW":
        binding = read(source / "binding.json")
        scope = read(source / "scope.json")
        assert binding["freeze"] == evidence_ref(FREEZE) and scope["combined_seconds"] < CAP
        assert scope["val_images"] == 500 and scope["optimizer_updates"] == scope["hidden_test_images"] == scope["downloads"] == 0
        assert evidence_ref(PREV / "assets.json") == frozen["assets"]
        rows = read(PREV / "assets.json")["records"]["val"]
        current = verify_predictions(source, rows, labels(rows))
        history = {a: read_csv(PREV / f"inference/{a}/val/per_image.csv") for a in ("BD", "BJ")}
        table(DEST / "paired_bootstrap.csv", intervals(current, history["BD"]))
        for a, old in history.items():
            assert [(s["id"], int(s["original_gt"])) for s in old] == [(r["id"], r["original_gt"]) for r in current], a
        metrics = [{"arm": ARM, "group": group, **aggregate(current if group == "all" else
                    [r for r in current if r["group"] == group], len(current))} for group in ("all", *GROUPS)]
        ref = [r for r in read_csv(PREV / "val_metrics.csv") if r["arm"] in ("BD", "BJ")]
        table(DEST / "validation.csv", metrics + ref)
        bd = next(m for m in ref if m["arm"] == "BD" and m["group"] == "all")
        new = metrics[0]
        e40, e80 = (next(r["mass_ratio"] for r in motion if r["arm"] == ARM and r["epoch"] == e) for e in (40, 80))
        achieved = e40 >= .60 and e80 >= .80 and new["mae"] < float(bd["mae"]) and new["rmse"] < float(bd["rmse"]) and abs(new["bias"]) < abs(float(bd["bias"]))
        lines += [f"Predeclared practical recovery criteria met: **{'yes' if achieved else 'no'}**.",
                  f"E40 mass ratio {e40:.4f} and E80 mass ratio {e80:.4f}.",
                  f"Combined duration {scope['combined_seconds']:.1f} seconds.",
                  "One previously observed development validation cohort, one training seed, no hidden-test evaluation. "
                  "The prior and count loss changed jointly.", "",
                  "| Arm | MAE | RMSE | Bias | GAME(3) | Empty mean prediction | Highest-stratum MAE |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        all_metrics = metrics + ref
        by_arm = {(r["arm"], r["group"]): r for r in all_metrics}
        for a in ("BD", ARM, "BJ"):
            m = by_arm[a, "all"]
            shown = [float(m[k]) for k in ("mae", "rmse", "bias", "game3", "zero_mean_pred")]
            shown.append(float(by_arm[a, ">5000"]["mae"]))
            lines.append("| " + " | ".join([a, *(f"{v:.4f}" for v in shown)]) + " |")
        lines += ["", "[Validation strata](validation.csv) · [Paired intervals](paired_bootstrap.csv) · [Mass trajectory](mass_trajectory.csv)"]
    else:
        failed = run / ("eval.log" if train_ok else "train.log")
        if failed.is_file():
            lines.extend(failed.read_text(errors="replace").splitlines()[-1:])
        lines += ["", "Partial evidence was preserved. No automatic retry or continuation."]
    lines += ["", "[Training](training.md) · [Diagnosis](diagnosis.md) · [Inference files](inference/)"]
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(DEST / "evidence.json", {"status": status, "run": str(run), "files": {
        p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
        if p.is_file() and p != DEST / "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    (infer if args.phase == "infer" else archive)(args.run)
