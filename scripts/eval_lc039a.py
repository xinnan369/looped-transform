"""Frozen native-resolution B-Aux tile comparison for Issue 133."""
import argparse
import csv
import platform
from pathlib import Path
from time import perf_counter

import numpy as np
import PIL
from PIL import Image
import torch
import torchvision

from loopcrowd.benchmark import point_grid
from loopcrowd.calibration import json_digest
from loopcrowd.data import image_tile
from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import state_sha, write_json
from loopcrowd.inference import autocast, tile_axis
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.eval_lc028a import POINT_KEYS, deploy
from scripts.eval_lc032a import GROUPS, layout as legacy_layout
from scripts.lc037a_registry import CAP, DATASETS, F30, FREEZE, NW, SEALS, historical_counts, local_cohorts
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_headroom
from scripts.run_lc037a import checked

BASE = "d01e513dc8b8095192139418129b75ddd82deeba"
ORIGIN = "ef1f66767d648ce8a893f826cb3efc9489c1e102"
DEST = Path("reports/LC-039A")
SIZES = (512, 768, 1024)
EXPECTED = {"SHA": [[790, 72], [314, 161], [182, 182]],
            "SHB": [[1896, 0], [632, 0], [316, 316]],
            "NWPU": [[30353, 3], [11758, 6], [6556, 20]]}
WARMUP = 5


def layout(w, h, size):
    return [([x, y, min(x + size, w), min(y + size, h)], [left, top, right, bottom])
            for y, top, bottom in tile_axis(h, size, 128)
            for x, left, right in tile_axis(w, size, 128)]


def calculate(w, h, size, maps, points):
    shape = layout(w, h, size)
    if maps.shape != (len(shape), size // 4, size // 4) or maps.dtype != np.float32:
        raise ValueError("Invalid native density map geometry")
    boxes, windows = zip(*shape, strict=True)
    grids = [integrate_tiles(maps, boxes, windows, w, h, 2**k) for k in range(4)]
    predicted = float(grids[0].sum())
    error = max(abs(float(g.sum()) - predicted) for g in grids)
    if not np.isfinite(predicted) or error > 1e-9 + 1e-12 * predicted:
        raise ValueError("GAME mass conservation failed")
    return {"predicted": predicted, "mass_error": error,
            **{f"game{k}": float(np.abs(g - point_grid(points, w, h, 2**k)).sum()) for k, g in enumerate(grids)}}


def model_for(ds, prior):
    root, label = SEALS[ds]["BJ"]
    source = read(root / "freeze.json")
    seal = read(root / "training/sealed.json")[label]
    archived = prior["checkpoints"][ds]["BJ"]
    cfg = source["plans"][label]["config"]
    assert all(archived[k] == v for k, v in seal.items())
    assert archived["freeze"] == evidence_ref(root / "freeze.json")
    assert archived["archive_seal"] == evidence_ref(root / "training/sealed.json")
    assert cfg == archived["recipe"] and json_digest(cfg) == seal["config_sha256"]
    assert (cfg["seed"], cfg["epochs"], cfg["variant"], cfg["precision"]) == (42, 80, "shared_4", "bf16")
    endpoint = {"epoch": 80, "ema_step": seal["ema_step"]}
    full, _ = reconstruct({"path": seal["checkpoint_path"], **seal["checkpoint"], **endpoint,
                           "config_sha256": seal["config_sha256"]}, cfg, source["derived_manifest"]["sha256"],
                          seal["training_commit"], endpoint, require_validation=False)
    ref = prior["deployments"][ds]["BJ"]
    assert state_sha(full) == ref["source"] == seal["model_state_sha256"]
    assert sorted(POINT_KEYS) == ref["removed"] and json_digest(ref["config"]) == ref["config_sha256"]
    model = deploy(full, ref["config"]).eval()
    assert state_sha(model) == ref["state"] and sum(p.numel() for p in model.parameters()) == 1637505
    assert model.loops == 4 and model.shared
    return model


def inputs():
    prior = read(FREEZE)
    assert evidence_ref(FREEZE) == read(FREEZE.parent / "evidence.json")["files"]["freeze.json"]
    models = {ds: model_for(ds, prior) for ds in DATASETS}
    cohorts = local_cohorts()
    reference = {}
    for ds in DATASETS:
        rows = checked(FREEZE.parent, f"inference/{ds}.csv")
        counts = historical_counts(ds)
        if ds == "NWPU":
            checked(NW, "inference/BJ/val/per_image.csv")
            groups = {}
        else:
            groups = {r["image_id"]: r["group"] for r in checked(F30, f"{ds}/results/per_image.csv") if r["arm"] == "BJ"}
        reference[ds] = {}
        for record, old, identity in zip(cohorts[ds], rows, prior["cohort"][ds], strict=True):
            key, path, w, h, gt, points = record
            assert [key, str(path), w, h, gt, len(points)] == identity
            assert old["id"] == key and [int(old[k]) for k in ("width", "height", "original_gt", "cleaned_gt")] == identity[2:]
            assert counts[key] == (gt, float(old["archived_final"])) and key not in reference[ds]
            assert layout(w, h, 512) == legacy_layout(w, h)
            reference[ds][key] = {"archived": counts[key][1], "density_group": groups[key] if groups else ""}
        totals = [[sum(len(layout(w, h, s)) for _, _, w, h, *_ in cohorts[ds]),
                   sum(min(w, h) < s for _, _, w, h, *_ in cohorts[ds])] for s in SIZES]
        assert totals == EXPECTED[ds], (ds, totals)
    assert sum(r["density_group"] == "high" for r in reference["SHB"].values()) == 107
    return models, cohorts, reference


def freeze():
    git("merge-base", "--is-ancestor", ORIGIN, BASE)
    git("merge-base", "--is-ancestor", BASE, "HEAD")
    assert not git("diff", "--name-only", BASE, "--", "src", "reports/LC-037A")
    models, cohorts, refs = inputs()
    paths = [Path(p) for p in git("ls-files", "src", "scripts").splitlines() if p.endswith(".py")]
    paths.extend([FREEZE, DEST / "protocol.md", Path("tests/test_lc039a.py")])
    paths.extend(FREEZE.parent / f"inference/{ds}.csv" for ds in DATASETS)
    write_json(DEST / "freeze.json", {"implementation_commit": git("rev-parse", "HEAD"), "base": BASE,
        "review": 6214785406, "origin": ORIGIN, "tests": evidence_ref(DEST / "tests.txt"),
        "sources": {str(p): evidence_ref(p) for p in paths}, "tiles_and_padded_images": EXPECTED,
        "order": [[size, ds] for size in SIZES for ds in DATASETS], "reference_sha256": json_digest(refs),
        "checkpoints": {ds: read(FREEZE)["checkpoints"][ds]["BJ"] for ds in DATASETS},
        "deployment": {ds: state_sha(models[ds]) for ds in DATASETS}, "gpu_seconds": CAP,
        "images": 2994, "tiles": 52797, "warmup_per_cell": WARMUP, "overlap": 128,
        "python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
        "cuda": torch.version.cuda, "torchvision": torchvision.__version__, "numpy": np.__version__, "pillow": PIL.__version__})
    print("PASS: verified all three pruned source states, archived cohorts and nine geometry totals.")


def append(stream, row):
    writer = csv.DictWriter(stream, list(row), lineterminator="\n")
    if stream.tell() == 0:
        writer.writeheader()
    writer.writerow(row)
    stream.flush()


def image_result(model, record, size, device, check):
    key, path, w, h, gt, points = record
    torch.cuda.synchronize()
    start = perf_counter()
    shape = layout(w, h, size)
    maps = np.empty((len(shape), size // 4, size // 4), dtype=np.float32)
    valid = 0
    with Image.open(path) as src, src.convert("RGB") as image:
        assert image.size == (w, h)
        for i, (box, _) in enumerate(shape):
            check()
            tile, dw, dh = image_tile(image, box[0], box[1], size)
            assert (dw, dh) == (box[2] - box[0], box[3] - box[1])
            valid += dw * dh
            with autocast(device, "bf16"):
                out = model(tile[None].to(device))
            assert set(out) == {"density"} and out["density"].shape == (1, 1, size // 4, size // 4)
            maps[i] = out["density"][0, 0].cpu().numpy()
    values = calculate(w, h, size, maps, points)
    torch.cuda.synchronize()
    elapsed = 1000 * (perf_counter() - start)
    pixels = len(shape) * size**2
    return {"id": key, "width": w, "height": h, "original_gt": gt, "cleaned_gt": len(points),
            "group": GROUPS[np.searchsorted([0, 100, 500, 5000], gt)], "tiles": len(shape), "pixels": pixels,
            "valid_pixels": valid, "valid_fraction": valid / pixels, "padding": (pixels - valid) / pixels,
            "ms": elapsed, **values}


@torch.inference_mode()
def gpu(run):
    frozen = read(DEST / "freeze.json")
    assert not git("status", "--porcelain") and torch.__version__ == frozen["torch"]
    assert all(evidence_ref(Path(k)) == v for k, v in frozen["sources"].items())
    models, cohorts, refs = inputs()
    assert json_digest(refs) == frozen["reference_sha256"]
    check_headroom(min_gib=12)
    start = perf_counter()
    device = torch.device("cuda:0")

    def check():
        if perf_counter() - start >= CAP:
            raise TimeoutError("Combined GPU budget exhausted")

    write_json(run / "binding.json", {"revision": git("rev-parse", "HEAD"), "freeze": evidence_ref(DEST / "freeze.json"),
               "gpu": torch.cuda.get_device_name(0), "cudnn": torch.backends.cudnn.version()})
    with (run / "per_image.csv").open("x", newline="") as images, (run / "resources.csv").open("x", newline="") as resources:
        for size, ds in frozen["order"]:
            check()
            torch.cuda.empty_cache()
            free = check_headroom(allow_self=True, min_gib=12)
            model = models[ds]
            before = state_sha(model)
            assert before == frozen["deployment"][ds]
            model.to(device)
            torch.cuda.reset_peak_memory_stats()
            warm = perf_counter()
            dummy = torch.zeros(1, 3, size, size, device=device)
            for _ in range(WARMUP):
                with autocast(device, "bf16"):
                    assert torch.isfinite(model(dummy)["density"]).all()
            torch.cuda.synchronize()
            warm_seconds = perf_counter() - warm
            begin = perf_counter()
            rows = []
            for record in cohorts[ds]:
                row = image_result(model, record, size, device, check)
                result = {"dataset": ds, "size": size, **row, **refs[ds][row["id"]]}
                append(images, result)
                rows.append(result)
                check()
            seconds = perf_counter() - begin
            model.cpu()
            assert state_sha(model) == before
            times = [r["ms"] for r in rows]
            pixels = sum(r["pixels"] for r in rows)
            valid = sum(r["valid_pixels"] for r in rows)
            stats = {"dataset": ds, "size": size, "images": len(rows), "tiles": sum(r["tiles"] for r in rows),
                     "pixels": pixels, "valid_pixels": valid, "valid_fraction": valid / pixels, "padding": 1 - valid / pixels,
                     "padded_images": sum(r["padding"] > 0 for r in rows), "warmup": WARMUP, "warmup_seconds": warm_seconds,
                     "seconds": seconds, "median_ms": np.median(times), "p95_ms": np.percentile(times, 95),
                     "free_before": free, "peak_allocated": torch.cuda.max_memory_allocated(),
                     "peak_reserved": torch.cuda.max_memory_reserved(), "state_before": before, "state_after": state_sha(model)}
            assert [stats["tiles"], stats["padded_images"]] == EXPECTED[ds][SIZES.index(size)]
            if size == 512:
                pred, old, gt = (np.array([r[k] for r in rows]) for k in ("predicted", "archived", "original_gt"))
                err, archived_err = pred - gt, old - gt
                proof = {"max_abs": float(abs(pred - old).max()), "bitwise_rate": float((pred.view("u8") == old.view("u8")).mean()),
                         "mae_delta": float(abs(err).mean() - abs(archived_err).mean()),
                         "rmse_delta": float(np.sqrt(np.mean(err**2)) - np.sqrt(np.mean(archived_err**2)))}
                write_json(run / f"{ds}_parity.json", proof)
                append(resources, stats)
                if proof["max_abs"] > 1e-4:
                    raise ValueError(f"{ds} baseline mismatch {proof}")
            else:
                append(resources, stats)
            print(ds, size, len(rows), stats["tiles"], flush=True)
    check()
    write_json(run / "scope.json", {"seconds": perf_counter() - start, "training_updates": 0, "downloads": 0,
               "hidden_test": 0, "images": 2994, "real_tiles": 52797, "synthetic_tiles": 9 * WARMUP})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.run:
        gpu(args.run)
    else:
        freeze()
