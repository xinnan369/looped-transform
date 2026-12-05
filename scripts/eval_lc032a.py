"""NWPU native prediction, hidden-test TXT export and paired validation archive."""

import argparse
import csv
import json
from pathlib import Path
import shutil
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
import torch

from loopcrowd.benchmark import in_frame, point_grid
from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import state_sha, write_json
from loopcrowd.inference import predict_image, tile_axis
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import save_gzip, table
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.nwpu_lc032a import ROOT, digest, need, points_for
from scripts.profile import forward_costs
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc015b import read
from scripts.run_lc021a import check_headroom
from scripts.run_lc032a import ARMS, CAP, DEST, FREEZE, UPDATES, bound


GROUPS = ("0", "1–100", "101–500", "501–5000", ">5000")
SPLIT_ORDER = ("test", "val")


def layout(w, h):
    return [([x, y, min(x + 512, w), min(y + 512, h)], [x0, y0, x1, y1])
            for y, y0, y1 in tile_axis(h, 512, 128) for x, x0, x1 in tile_axis(w, 512, 128)]


def calculate(row, maps, boxes, windows, points=None):
    w, h = row["width"], row["height"]
    geometry = layout(w, h)
    need(np.array_equal(boxes, [b for b, _ in geometry]) and np.array_equal(windows, [a for _, a in geometry])
         and maps.shape == (len(geometry), 128, 128) and maps.dtype == np.float32, f"{row['id']}: native tile geometry")
    grids = [integrate_tiles(maps, boxes, windows, w, h, 2**k) for k in range(4)]
    mass = float(grids[0].sum())
    err = max(abs(float(g.sum()) - mass) for g in grids)
    need(err <= 1e-9 + 1e-12 * mass, f"{row['id']}: GAME partition mass differs")
    value = {"id": row["id"], "width": w, "height": h, "tiles": len(maps), "predicted": mass, "mass_error": err}
    if points is not None:
        gt = row["original_gt"]
        value |= {"original_gt": gt, "cleaned_gt": len(points),
                  "group": GROUPS[np.searchsorted([0, 100, 500, 5000], gt, side="left")],
                  **{f"game{k}": float(np.abs(g - point_grid(points, w, h, 2**k)).sum())
                     for k, g in enumerate(grids)}}
    return value


def labels(rows):
    result = {}
    with ZipFile(ROOT / "jsons.zip") as archive:
        for row in rows:
            image_id = row["id"]
            payload = archive.read(f"{image_id}.json")
            points = points_for(payload, image_id)
            clean = points[in_frame(points, row["width"], row["height"])]
            need(digest(payload) == row["annotation"] and len(points) == row["original_gt"]
                 and len(clean) == row["cleaned_gt"], f"{image_id}: frozen validation labels differ")
            result[image_id] = clean
    return result


def submissions(rows, expected):
    need(len(rows) == len(expected) and len(set(expected)) == len(expected), "submission coverage")
    lines = []
    for row, expected_id in zip(rows, expected, strict=True):
        value = row["predicted"]
        need(row["id"] == expected_id and np.isfinite(value) and value >= 0, "submission identity or value")
        count = np.format_float_positional(value, unique=True, trim="-")
        need(float(count) == value, "submission count does not round trip")
        lines.append(f"{expected_id} {count}\n")
    return "".join(lines)


def deployments(run, frozen):
    seals = read(run / "training/sealed.json")
    need(tuple(seals) == ARMS and read(run / "training/progress.json")["status"] == "completed", "all four E80 seals required")
    models, proof = {}, {}
    for arm, seal in seals.items():
        cfg = frozen["plans"][arm]["config"]
        endpoint = {"epoch": 80, "ema_step": UPDATES}
        model, _ = reconstruct({"path": seal["checkpoint_path"], "config_sha256": seal["config_sha256"],
                                **seal["checkpoint"], **endpoint}, cfg, frozen["derived_manifest"]["sha256"],
                               seal["training_commit"], endpoint, require_validation=False)
        need(state_sha(model) == seal["model_state_sha256"], f"{arm}: source checkpoint state differs")
        evidence = {"source_checkpoint": seal["checkpoint"], "source_state": state_sha(model), "source_config": seal["config_sha256"]}
        if arm.endswith("J"):
            cfg = frozen["plans"][arm[0] + "D"]["config"]
            single = deploy(model, cfg)
            evidence |= {"synthetic_parity": parity(model, single, cfg), "removed_keys": sorted(POINT_KEYS)}
            model = single
            path = run / f"{arm}-density.pt"
            torch.save(model.state_dict(), path)
            evidence["local_export"] = evidence_ref(path)
        params = sum(p.numel() for p in model.parameters())
        flops = forward_costs(model, torch.zeros(1, 3, 512, 512))["dense_flops"]
        need(params == (1637505 if arm.startswith("B") else 2969793) and flops == 40364195840
             and not hasattr(model, "point_logits") and model.coordinate_update is None
             and (cfg["tile_size"], cfg["tile_overlap"], cfg["precision"]) == (512, 128, "bf16"),
             f"{arm}: deployed graph or evaluator recipe differs")
        proof[arm] = evidence | {"config": cfg, "deployed_state": state_sha(model), "parameters": params, "flops": flops}
        models[arm] = model, cfg
    return models, proof


def infer(run):
    frozen = read(FREEZE)
    _, commit, ledger = bound(frozen, SPLIT_ORDER)
    target = run / "official"
    target.mkdir()
    models, proof = deployments(run, frozen)
    write_json(target / "deployments.json", proof)
    known = labels(ledger["records"]["val"])
    start = float((run / "budget.start").read_text())
    device = torch.device("cuda:0")
    tiles = sum(len(layout(r["width"], r["height"])) for split in SPLIT_ORDER for r in ledger["records"][split])
    need(shutil.disk_usage(run).free > tiles * len(ARMS) * 65536 + 2**30, "insufficient disk for native density maps")
    check_headroom(min_gib=12)
    write_json(target / "binding.json", {"commit": commit, "freeze": evidence_ref(FREEZE), "order": list(ARMS),
               "max_test_images": 6000, "max_val_images": 2000, "optimizer_updates": 0, "downloads": 0,
               "device": torch.cuda.get_device_name(0)})
    def check():
        need(perf_counter() - start < CAP, "registered combined 43200-second GPU cap reached")

    for arm, (model, cfg) in models.items():
        check()
        torch.cuda.empty_cache()
        check_headroom(allow_self=True, min_gib=12)
        model.to(device)
        before = proof[arm]["deployed_state"]
        for split in SPLIT_ORDER:
            torch.cuda.reset_peak_memory_stats(device)
            case = target / arm / split
            case.mkdir(parents=True)
            scores, times = [], []
            begun = perf_counter()
            rows = ledger["records"][split]
            print(f"{arm} {split} started ({len(rows)} images)", flush=True)
            with (case / "native_index.jsonl").open("x") as index, (case / "per_image.csv").open("x", newline="") as stream:
                writer = None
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
                        need(image.size == (row["width"], row["height"]), "native image dimensions changed")
                        with image.convert("RGB") as rgb:
                            out = predict_image(model, rgb, cfg, device, require_finite=True, density_observer=capture)
                    torch.cuda.synchronize(device)
                    times.append((perf_counter() - t) * 1000)
                    need(out is None and len(boxes) == len(geometry), "unexpected point path or tile count")
                    score = calculate(row, maps, boxes, windows, known[row["id"]] if split == "val" else None)
                    file = case / f"{row['id']}.npz"
                    np.savez(file, maps=maps, tile_bounds=boxes, ownership=windows)
                    index.write(json.dumps({"id": row["id"], "file": file.name, **evidence_ref(file)}) + "\n")
                    index.flush()
                    scores.append(score)
                    if writer is None:
                        writer = csv.DictWriter(stream, [*score, "batch1_ms"], lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(score | {"batch1_ms": times[-1]})
                    stream.flush()
                    if i % 100 == 0:
                        print(f"{arm} {split} {i}/{len(rows)}", flush=True)
                check()
            if split == "test":
                (case / "submission.txt").write_text(submissions(scores, [r["id"] for r in rows]), encoding="ascii", newline="\n")
            write_json(case / "resources.json", {"images": len(scores), "tiles": sum(s["tiles"] for s in scores),
                       "seconds": perf_counter() - begun, "median_ms": float(np.median(times)),
                       "p95_ms": float(np.quantile(times, .95)), "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                       "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
        model.cpu()
        need(state_sha(model) == before, f"{arm}: inference altered the sealed state")
        write_json(target / arm / "state.json", {"before": before, "after": state_sha(model)})
    check()
    write_json(target / "scope.json", {"test_model_images": 6000, "val_model_images": 2000, "combined_seconds": perf_counter() - start,
                                       "optimizer_updates": 0, "official_scores": "PENDING_OWNER_SUBMISSION"})

CONTRASTS = (
    ("BD-UD", [1, -1, 0, 0], 1),
    ("BJ-UJ", [0, 0, 1, -1], 3),
    ("BJ-BD", [-1, 0, 1, 0], 0),
    ("UJ-UD", [0, -1, 0, 1], 1),
    ("interaction", [-1, 1, 1, -1], None),
)


def aggregate(rows, population):
    out = dict.fromkeys(("n", "mae", "rmse", "mse", "bias", "sse", "sse_per_cohort_image", "pred_total",
                        "original_gt", "cleaned_gt", "nae_n", "nae", "zero_n", "zero_mean_pred",
                        "zero_mae", "zero_fp_mass", "game0", "game1", "game2", "game3"))
    out["n"] = len(rows)
    if not rows:
        return out
    pred = np.array([r["predicted"] for r in rows])
    truth = np.array([r["original_gt"] for r in rows])
    error = pred - truth
    positive, zero = truth > 0, truth == 0
    mse = float((error**2).mean())
    sse = float((error**2).sum())
    out.update(mae=float(np.abs(error).mean()), rmse=float(np.sqrt(mse)), mse=mse, bias=float(error.mean()),
               sse=sse, sse_per_cohort_image=sse / population, pred_total=float(pred.sum()),
               original_gt=int(truth.sum()), cleaned_gt=sum(r["cleaned_gt"] for r in rows),
               nae_n=int(positive.sum()), nae=float((np.abs(error[positive]) / truth[positive]).mean()) if positive.any() else None,
               zero_n=int(zero.sum()), zero_mean_pred=float(pred[zero].mean()) if zero.any() else None,
               zero_mae=float(np.abs(error[zero]).mean()) if zero.any() else None, zero_fp_mass=float(pred[zero].sum()))
    out.update({f"game{k}": float(np.mean([r[f"game{k}"] for r in rows])) for k in range(4)})
    return out


def bootstrap(by_arm):
    keys = [(r["id"], r["original_gt"]) for r in by_arm["BD"]]
    n = len(keys)
    need(n and len({k for k, _ in keys}) == n and all([(r["id"], r["original_gt"]) for r in by_arm[a]] == keys for a in ARMS),
         "paired cohort ID/order/count differs")
    indices = np.vstack((np.arange(n), np.random.default_rng(2000).integers(n, size=(2000, n))))
    error = np.array([[r["predicted"] - r["original_gt"] for r in by_arm[a]] for a in ARMS])[:, indices]
    rows = []
    for metric, values in (("mae", np.abs(error).mean(axis=-1)), ("rmse", (error**2).mean(axis=-1)**.5)):
        for name, weights, denominator in CONTRASTS:
            delta = np.asarray(weights) @ values
            low, high = np.quantile(delta[1:], [.025, .975])
            reference = values[denominator, 0] if denominator is not None else 0
            rows.append({"contrast": name, "metric": metric, "n": n, "draws": 2000, "seed": 2000,
                         "delta": float(delta[0]), "relative_pct": float(100 * delta[0] / reference) if reference else None,
                         "ci95_low": float(low), "ci95_high": float(high)})
    return rows




def verify_predictions(folder, rows, points):
    with (folder / "per_image.csv").open(newline="", encoding="utf-8") as stream:
        expected = list(csv.DictReader(stream))
    refs = [json.loads(line) for line in (folder / "native_index.jsonl").read_text().splitlines()]
    need(len(rows) == len(expected) == len(refs), f"{folder}: incomplete native evaluation")
    predictions = []
    for row, old, ref in zip(rows, expected, refs, strict=True):
        file = folder / f"{row['id']}.npz"
        need(ref == {"id": row["id"], "file": file.name, **evidence_ref(file)}, f"{file}: prediction hash differs")
        with np.load(file, allow_pickle=False) as raw:
            score = calculate(row, raw["maps"], raw["tile_bounds"], raw["ownership"], None if points is None else points[row["id"]])
        need(all(str(v) == old[k] for k, v in score.items()) and float(old["batch1_ms"]) > 0, f"{file}: CPU recomputation differs")
        predictions.append(score)
    resources = read(folder / "resources.json")
    need(resources["images"] == len(rows) and resources["tiles"] == sum(r["tiles"] for r in predictions),
         f"{folder}: resource totals differ")
    if points is None:
        need((folder / "submission.txt").read_text(encoding="ascii") == submissions(predictions, [r["id"] for r in rows]),
             f"{folder}: submission bytes differ")
    return predictions


def archive(run):
    target = DEST / "inference"
    target.mkdir()
    source = run / "official"
    for name in ("eval.started_at", "eval.ended_at", "eval.exit"):
        shutil.copyfile(run / name, target / name)
    save_gzip(run / "eval.log", target / "eval.log.gz")
    for name in ("binding.json", "scope.json", "deployments.json"):
        if (source / name).is_file():
            shutil.copyfile(source / name, target / name)
    for arm in ARMS:
        for split in SPLIT_ORDER:
            here, there = source / arm / split, target / arm / split
            if here.exists():
                there.mkdir(parents=True)
                for name in ("native_index.jsonl", "per_image.csv", "resources.json", "submission.txt"):
                    if (here / name).is_file():
                        shutil.copyfile(here / name, there / name)
        if (source / arm / "state.json").is_file():
            shutil.copyfile(source / arm / "state.json", target / arm / "state.json")
    code = int((run / "eval.exit").read_text())
    if code:
        tail = (run / "eval.log").read_text(errors="replace").splitlines()[-1:]
        lines = ["# LC-032A · BLOCKED", "", *tail, "", "See [training evidence](training.md) and the [inference logs](inference/)."]
    else:
        scope, binding, proof = (read(source / n) for n in ("scope.json", "binding.json", "deployments.json"))
        need(binding["freeze"] == evidence_ref(FREEZE) and binding["order"] == list(ARMS)
             and scope["val_model_images"] == 2000 and scope["test_model_images"] == 6000
             and scope["combined_seconds"] < CAP and scope["optimizer_updates"] == binding["downloads"] == 0, "evaluation scope differs")
        frozen = read(FREEZE)
        asset = DEST / "assets.json"
        need(evidence_ref(asset) == frozen["assets"], "archived asset ledger differs")
        ledger = read(asset)["records"]
        known = labels(ledger["val"])
        val, summaries = {}, []
        for arm in ARMS:
            state = read(source / arm / "state.json")
            need(state["before"] == state["after"] == proof[arm]["deployed_state"], f"{arm}: state seal differs")
            verify_predictions(source / arm / "test", ledger["test"], None)
            val[arm] = verify_predictions(source / arm / "val", ledger["val"], known)
            for group in ("all", *GROUPS):
                selected = val[arm] if group == "all" else [r for r in val[arm] if r["group"] == group]
                summaries.append({"arm": arm, "group": group, **aggregate(selected, len(val[arm]))})
        table(DEST / "val_metrics.csv", summaries)
        table(DEST / "val_paired_bootstrap.csv", bootstrap(val))
        lines = ["# LC-032A · COMPLETE / READY_FOR_REVIEW", "",
                 "Hidden-test server metrics are **PENDING_OWNER_SUBMISSION**. The four submission TXT files are in the [inference archive](inference/).",
                 "Each file contains 1,500 predictions in official test order. The held-out public validation cohort contains 500 images per arm.",
                 "", f"Combined training and inference scope was {scope['combined_seconds']:.2f} seconds. One source seed, four fixed E80 checkpoints.",
                 "", "| Arm | MAE | RMSE | GAME(0) | GAME(1) | GAME(2) | GAME(3) |",
                 "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        for row in summaries:
            if row["group"] == "all":
                values = " | ".join(f"{row[k]:.4f}" for k in ("mae", "rmse", "game0", "game1", "game2", "game3"))
                lines.append(f"| {row['arm']} | {values} |")
        lines += ["", "[Validation metrics and strata](val_metrics.csv) · [Paired 95% intervals](val_paired_bootstrap.csv) · [Training](training.md)",
                  "The held-out validation estimates and intervals apply to this one seed and validation cohort."]
    (DEST / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    write_json(DEST / "evidence.json", {"status": "BLOCKED" if code else "READY_FOR_REVIEW", "run": str(run),
               "files": {p.relative_to(DEST).as_posix(): evidence_ref(p) for p in sorted(DEST.rglob("*"))
                         if p.is_file() and p != DEST / "evidence.json"}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    (infer if args.phase == "infer" else archive)(args.run)
