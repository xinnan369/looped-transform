"""LC-059A: local, no-network, two-model official hidden-image counting export. No training/GT."""
from __future__ import annotations

import argparse
import hashlib
import io
import itertools
import json
import os
import time
from pathlib import Path

from scripts.lc059a_export import BASE, ID_HASH, MODELS, N, digest_file, export, load_official, need, utc, verify_pair


def write_status(path, data):
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="ascii")
    os.replace(tmp, path)


def check_image_schema(rec):
    core = {"id", "path", "image", "width", "height", "format"}
    optional = {"native_archive"} if rec.get("format") != "JPEG" else set()
    need(set(rec) == core | optional, "unexpected test metadata")
    if optional:
        need(rec["native_archive"] == Path(rec["path"]).parts[0] + ".zip", "unexpected native-frame image archive")


def frozen_rows(root, ids):
    # Open only the public, archived test *image* ledger. Never touch annotation files.
    from scripts.eval_lc039a import layout
    ledger = json.loads(Path("reports/LC-032A/assets.json").read_bytes())
    need(ledger["splits"]["test"] == {"bytes": 13500, "sha256": ID_HASH}, "split anchor")
    rows = ledger["records"]["test"]
    need([r["id"] for r in rows] == ids and len(rows) == N, "test image ledger order/reference")
    bound = []
    for ident, rec in zip(ids, rows, strict=True):
        check_image_schema(rec)
        rel = Path(rec["path"])
        need(len(rel.parts) == 2 and rel.parts[0].startswith("images_part") and
             rel.stem == ident and rel.suffix.lower() in (".jpg", ".jpeg"), "invalid image binding")
        path = (root / rel).resolve(strict=True)
        need(path.is_relative_to(root.resolve()) and path.is_file(), "image outside approved data root")
        evidence = rec["image"]
        need(path.stat().st_size == evidence["bytes"] and digest_file(path) == evidence["sha256"],
             "official image digest/size mismatch for " + ident)
        w, h = rec["width"], rec["height"]
        need(w > 0 and h > 0, "invalid dimensions")
        bound.append((ident, path, w, h, evidence["sha256"], len(layout(w, h, 512))))
    return bound


def restore_both():
    import torch
    from scripts.eval_lc056a import deployed as shared
    from scripts.eval_lc057a import deployed as unshared
    from scripts.eval_lc028a import POINT_KEYS
    from loopcrowd.experiment import state_sha
    need(not torch.cuda.is_initialized(), "preflight must run on CPU")
    models, proofs = {}, {}
    need(torch.__version__ == "2.2.2+cu121" and torch.version.cuda == "12.1", "frozen PyTorch/CUDA install required")
    for arm, expected in MODELS.items():
        private_case = (Path.home() / ("loopcrowd-lc056a-run-01/NWPU_BJ-PLG-D" if arm == "BJ-PLG-D" else
                                       "loopcrowd-lc057a-run-01/NWPU_UJ-PLG-D_s42"))
        ckpt = private_case / "training" / arm / "last.pt"
        need(digest_file(ckpt) == expected["checkpoint"], "checkpoint does not match pinned checklist before loading")
        model, facts = shared("NWPU", arm) if arm == "BJ-PLG-D" else unshared("NWPU", arm, 42)
        # The original, strict reconstruction checks the loaded config/seed, training/data provenance,
        # every EMA tensor and every live buffer; deployment removes only the six named point tensors.
        need(set(facts["removed"]) == POINT_KEYS and len(POINT_KEYS) == 6 and
             facts["checkpoint"]["sha256"] == expected["checkpoint"] and
             facts["deployment"] == state_sha(model) == expected["deployment"] and
             facts["epoch"] == 80 and facts["ema_step"] == 31120 and facts["parameters"] == expected["params"] and
             sum(p.numel() for p in model.parameters()) == expected["params"] and model.loops == 4 and
             bool(model.shared) == (arm == "BJ-PLG-D") and not any(m.training for m in model.modules()),
             "sealed deployment or execution mode differs for " + arm)
        models[arm] = model
        proofs[arm] = {"checkpoint_sha256": expected["checkpoint"], "deployment_sha256": expected["deployment"],
                       "parameters": facts["parameters"], "joint_state_sha256": facts["joint"],
                       "removed": facts["removed"], "seed": 42, "epoch": 80, "ema_step": 31120}
    return models, proofs


def count_maps(w, h, maps):
    """Exact LC-057A count path, minus the separate labeled GAME calculation."""
    import numpy as np
    from scripts.eval_lc039a import layout
    from loopcrowd.density_regression import integrate_tiles
    geometry = layout(w, h, 512)
    need(maps.dtype == np.float32 and maps.shape == (len(geometry), 128, 128), "density geometry")
    boxes, windows = zip(*geometry, strict=True)
    sums = [float(integrate_tiles(maps, boxes, windows, w, h, 2**k).sum()) for k in range(4)]
    value = sums[0]
    need(np.isfinite(sums).all() and value >= 0 and max(abs(x - value) for x in sums) <= 1e-9 + 1e-12*value,
         "nonfinite, negative or inconsistent density integral")
    return value


def predict(model, row, device):
    import numpy as np
    import torch
    from PIL import Image
    from scripts.eval_lc039a import layout
    from loopcrowd.data import image_tile
    from loopcrowd.inference import autocast
    ident, path, w, h, sha, tile_count = row
    # Rebind bytes on each actual read to prevent changed inputs between the two arms.
    bits = path.read_bytes()
    need(hashlib.sha256(bits).hexdigest() == sha, "image changed after preflight: " + ident)
    geom = layout(w, h, 512)
    need(len(geom) == tile_count, "tile count changed")
    maps = np.empty((tile_count, 128, 128), dtype=np.float32)
    with Image.open(io.BytesIO(bits)) as src, src.convert("RGB") as im:
        need(im.size == (w, h), "official dimensions differ")
        for k, (box, _) in enumerate(geom):
            tile, dw, dh = image_tile(im, box[0], box[1], 512)
            need((dw, dh) == (box[2]-box[0], box[3]-box[1]), "tile crop differs")
            with autocast(device, "bf16"):
                out = model(tile[None].to(device))
            need(set(out) == {"density"} and out["density"].shape == (1, 1, 128, 128) and
                 out["density"].dtype == torch.float32, "final-only deployment output")
            density = out["density"][0, 0].cpu().numpy()
            need(np.isfinite(density).all() and (density >= 0).all(), "invalid density values")
            maps[k] = density
    return count_maps(w, h, maps)


def run(root, ids, out, preflight_only=False):
    import torch
    from loopcrowd.experiment import state_sha
    from scripts.run_lc054a import idle
    from loopcrowd.inference import autocast
    need(not out.is_relative_to(Path.cwd().resolve()), "private outputs must stay outside the checkout")
    out.mkdir(parents=True, exist_ok=False)
    start = time.monotonic()
    progress = {"stage": "CPU_BIND", "started_utc": utc(), "base": BASE, "no_training": True,
                "no_server_submission": True, "completed": {}}
    status = out / "status.json"
    write_status(status, progress)
    try:
        models, proofs = restore_both()
        progress.update(stage="CPU_IMAGE_HASHES", model_binding=proofs)
        write_status(status, progress)
        rows = frozen_rows(root, ids)
        tiles_total = sum(r[-1] for r in rows)
        binding = {"utc": utc(), "models": proofs, "images": N, "bytes": sum(r[1].stat().st_size for r in rows),
                   "split_sha256": ID_HASH, "individual_image_sha256_verified": N,
                   "reference_tiles_per_model": tiles_total, "tile_size": 512, "overlap": 128,
                   "precision": "bf16", "batch_size": 1, "no_hidden_gt": True}
        write_status(out / "binding.json", binding)
        if preflight_only:
            progress.update(stage="CPU_PASS", rows=N, elapsed_s=time.monotonic()-start)
            write_status(status, progress)
            return
        progress.update(stage="WAIT_IDLE_GPU", total_tiles_per_model=tiles_total)
        write_status(status, progress)
        # This only inspects nvidia-smi: it never initializes a busy GPU or evicts other processes.
        deadline = time.monotonic() + 4*3600
        while True:
            try:
                for k in range(3):
                    idle()
                    if k < 2:
                        time.sleep(3)
                break
            except ValueError:
                if time.monotonic() >= deadline:
                    raise TimeoutError("no idle GPU in four hours; no GPU work started")
                time.sleep(30)
        need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported() and
             "3090" in torch.cuda.get_device_name(0), "single BF16 3090 required")
        device = torch.device("cuda:0")
        with torch.inference_mode():
            for arm, model in models.items():
                torch.cuda.empty_cache()
                need(torch.cuda.mem_get_info()[0] >= 12*2**30, "12 GiB free before model required")
                t0 = time.monotonic()
                progress.update(stage="GPU_INFERENCE", arm=arm, arm_rows=0, arm_tiles=0, arm_total=N,
                                arm_started_utc=utc(), arm_elapsed_s=0, last_update_utc=utc())
                write_status(status, progress)
                model.to(device)
                torch.cuda.reset_peak_memory_stats()
                warm = torch.zeros(1, 3, 512, 512, device=device)
                for _ in range(5):
                    with autocast(device, "bf16"):
                        warm_out = model(warm)["density"]
                    need(torch.isfinite(warm_out).all(), "nonfinite warmup")
                torch.cuda.synchronize()
                del warm, warm_out
                processed_tiles = 0
                raw = out / (arm + ".raw.jsonl")
                with raw.open("x", encoding="ascii", newline="\n", buffering=1) as stream:
                    for number, row in enumerate(rows, 1):
                        val = predict(model, row, device)
                        stream.write(json.dumps(dict(id=row[0], model=arm, deployment=MODELS[arm]["deployment"],
                                                     count_hex=val.hex()), separators=(",", ":")) + "\n")
                        processed_tiles += row[-1]
                        if number == 1 or number % 10 == 0 or number == N:
                            progress.update(arm_rows=number, arm_tiles=processed_tiles,
                                            arm_elapsed_s=time.monotonic()-t0, last_update_utc=utc())
                            write_status(status, progress)
                torch.cuda.synchronize()
                model.cpu()
                need(state_sha(model) == MODELS[arm]["deployment"], "post-inference state mutation")
                need(processed_tiles == tiles_total, "incomplete physical forwards")
                target = out / MODELS[arm]["txt"]
                export(raw, target, ids, arm)
                progress["completed"][arm] = {"rows": N, "physical_tiles": processed_tiles, "warmup_forwards": 5, "finished_utc": utc(),
                                              "wall_seconds": time.monotonic()-t0,
                                              "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                                              "sha256": digest_file(target), "bytes": target.stat().st_size}
                write_status(status, progress)
        verified = verify_pair(out, ids)
        write_status(out / "verification.json", verified)
        progress.update(stage="READY_FOR_INDEPENDENT_REPLAY", finished_utc=utc(), elapsed_s=time.monotonic()-start)
        write_status(status, progress)
    except BaseException as exc:
        progress.update(stage="STOPPED", error_type=type(exc).__name__, error=str(exc),
                        stopped_utc=utc(), elapsed_s=time.monotonic()-start)
        write_status(status, progress)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "run", "verify"))
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root, out = args.dataset_root.resolve(strict=True), args.output.resolve()
    ids = load_official(root / "test.txt")
    if args.mode == "verify":
        need(not out.is_relative_to(Path.cwd().resolve()), "private outputs required")
        results = verify_pair(out, ids)
        recorded = json.loads((out / "verification.json").read_text())
        need(results["files"] == recorded["files"], "fresh readback differs from first verification")
        write_status(out / "independent-verification.json", results)
    else:
        run(root, ids, out, args.mode == "preflight")


if __name__ == "__main__":
    main()
