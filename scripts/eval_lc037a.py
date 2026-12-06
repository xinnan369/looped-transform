"""One serial paired native sweep and a uniform synthetic CUDA benchmark."""

import argparse
import csv
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image, ImageDraw, ImageFont
import torch

from loopcrowd.benchmark import point_grid
from loopcrowd.data import image_tile
from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import state_sha, write_json
from loopcrowd.inference import autocast
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc032a import GROUPS, calculate, layout
from scripts.lc037a_registry import CAP, DATASETS, FREEZE, historical_counts, local_cohorts, make_deployments, sealed_models
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_headroom


PROFILE = ("BJ-pruned", "UJ-pruned", "BJ-full")
PRECISIONS = ("bf16", "fp32")


def resource(memory_device):
    return {"peak_allocated_bytes": torch.cuda.max_memory_allocated(memory_device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(memory_device)}


def owned_diff(diff, geometry):
    maximum = 0.
    for mass, (box, own) in zip(diff, geometry, strict=True):
        weights = []
        for start, stop, left, right in ((box[0], box[2], own[0], own[2]), (box[1], box[3], own[1], own[3])):
            coord = start + 4*np.arange((stop-start+3)//4)
            end = np.minimum(coord+4, stop)
            weights.append(np.maximum(0, np.minimum(end, right)-np.maximum(coord, left))/(end-coord))
        x, y = weights
        maximum = max(maximum, float((mass[:len(y), :len(x)] * y[:, None] * x).max()))
    return maximum


def figure(path, image, row, gt_grid, early, final, group):
    panels = [(None, "Native image", row["original_gt"]),
              (gt_grid, "GT points", row["cleaned_gt"]),
              (early, "Iteration 2 / fixed K4", row["mid_predicted"]),
              (final, "Iteration 4 / fixed K4", row["final_predicted"])]
    scale = max(float(x.max()) for x in (gt_grid, early, final))
    palette = np.array([[10, 12, 38], [61, 34, 130], [155, 45, 126], [231, 89, 78], [253, 238, 145]])
    width, height = 305, 242
    canvas = Image.new("RGB", (4*width, height+100), "white")
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 14)
    except OSError:
        font = ImageFont.load_default()
    draw.text((12, 9), f"{row['dataset']} | {row['id']} | {group} count cohort", font=font, fill="black")
    thumbnail = image.copy()
    thumbnail.thumbnail((width-14, height), Image.Resampling.LANCZOS)
    for index, (panel, label, count) in enumerate(panels):
        if isinstance(panel, np.ndarray):
            normalized = np.clip(panel / scale, 0, 1) if scale else np.zeros_like(panel)
            pixels = np.stack([np.interp(normalized, np.linspace(0, 1, len(palette)), palette[:, c]) for c in range(3)], axis=-1)
            heat = Image.fromarray(pixels.astype(np.uint8)).resize(thumbnail.size, Image.Resampling.BILINEAR)
            panel = Image.blend(thumbnail, heat, .62)
        else:
            panel = thumbnail
        canvas.paste(panel, (index*width+(width-panel.width)//2, 32+(height-panel.height)//2))
        draw.text((index*width+8, height+35), label, font=font, fill="black")
        draw.text((index*width+8, height+49), str(count), font=font, fill="black")
    for i in range(330):
        color = tuple(int(np.interp(i/329, np.linspace(0, 1, len(palette)), palette[:, c])) for c in range(3))
        draw.line((14+i, height+65, 14+i, height+77), fill=color)
    draw.text((14, height+78), f"0 to {scale:.3f} people per grid cell", font=font, fill="black")
    canvas.save(path)


def native_dataset(ds, cohort, bundle, full, selection, result, device, check):
    model, recipe = bundle
    ref = historical_counts(ds)
    assert len(ref) == len(cohort)
    before = state_sha(model)
    full_before = state_sha(full) if full is not None else None
    model.to(device)
    if full is not None:
        full.to(device)
    torch.cuda.reset_peak_memory_stats(device)
    figures = result / "figures"
    elapsed, tile_n = [], 0
    for_i = {v: k for k, v in selection.items()}
    fig_index = []
    started = perf_counter()
    with (result / f"{ds}.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = None
        for i, (image_id, path, w, h, gt, points) in enumerate(cohort, 1):
            check()
            shape = layout(w, h)
            boxes, windows = zip(*shape, strict=True)
            records = ("mid", "final", "full") if full is not None else ("mid", "final")
            arrays = {k: np.empty((len(shape), 128, 128), dtype=np.float32) for k in records}
            step = perf_counter()
            pruned_ms = full_ms = 0.
            with Image.open(path) as src:
                assert src.size == (w, h)
                with src.convert("RGB") as image:
                    for t, (box, _) in enumerate(shape):
                        check()
                        tiled, dw, dh = image_tile(image, box[0], box[1], 512)
                        assert (dw, dh) == (box[2]-box[0], box[3]-box[1])
                        batch = tiled[None].to(device)
                        t0 = perf_counter()
                        with autocast(device, recipe["precision"]):
                            staged = model.forward_depth_stages(batch)
                        assert set(staged) == {"early", "final"} and all(set(d) == {"density"} for d in staged.values())
                        arrays["mid"][t] = staged["early"]["density"][0, 0].cpu().numpy()
                        arrays["final"][t] = staged["final"]["density"][0, 0].cpu().numpy()
                        pruned_ms += 1000*(perf_counter()-t0)
                        if full is not None:
                            t0 = perf_counter()
                            with autocast(device, recipe["precision"]):
                                scored = full(batch)
                            assert set(scored) == {"density", "logits", "offsets"}
                            arrays["full"][t] = scored["density"][0, 0].cpu().numpy()
                            full_ms += 1000*(perf_counter()-t0)
                    elapsed.append(1000*(perf_counter()-step))
                    id_row = {"id": image_id, "width": w, "height": h, "original_gt": gt}
                    computed = {k: calculate(id_row, mass, boxes, windows, points) for k, mass in arrays.items()}
                    archived_gt, archived = ref[image_id]
                    assert archived_gt == gt
                    group = GROUPS[np.searchsorted([0, 100, 500, 5000], gt, side="left")]
                    score = {"dataset": ds, "id": image_id, "group": group, "original_gt": gt, "cleaned_gt": len(points),
                             "width": w, "height": h, "tiles": len(shape), "archived_final": archived,
                             "final_archive_delta": computed["final"]["predicted"]-archived, "same_image_ms": elapsed[-1],
                             "staged_density_ms": pruned_ms}
                    for stage, d in computed.items():
                        score.update({f"{stage}_{k}": d[k] for k in ("predicted", "mass_error", "game0", "game1", "game2", "game3")})
                        error = d["predicted"] - gt
                        score |= {f"{stage}_signed_error": error, f"{stage}_absolute_error": abs(error),
                                  f"{stage}_squared_error": error**2}
                    if full is not None:
                        diff = np.abs(arrays["full"]-arrays["final"])
                        score |= {"full_density_ms": full_ms, "real_map_bitwise_equal": np.array_equal(arrays["full"], arrays["final"]),
                                  "map_max_abs": float(diff.max()), "owned_cell_max_abs": owned_diff(diff, shape),
                                  "pruned_full_count_delta": computed["final"]["predicted"]-computed["full"]["predicted"],
                                  "full_archive_delta": computed["full"]["predicted"]-archived}
                    if writer is None:
                        writer = csv.DictWriter(stream, list(score), lineterminator="\n")
                        writer.writeheader()
                    writer.writerow(score)
                    stream.flush()
                    tile_n += len(shape)
                    if image_id in for_i:
                        item = for_i[image_id]
                        grids = [integrate_tiles(arrays[key], boxes, windows, w, h, 64) for key in ("mid", "final")]
                        p = figures / f"{ds}-{item}.png"
                        figure(p, image, score, point_grid(points, w, h, 64), *grids, item)
                        fig_index.append({"dataset": ds, "id": image_id, "group": item,
                                         "local_path": str(p), **evidence_ref(p)})
                    if full is not None and (score["map_max_abs"] > 1e-6 or abs(score["pruned_full_count_delta"]) > 1e-4):
                        raise ValueError(f"SHA pruning parity missed frozen tolerance on {image_id}")
            if i % 50 == 0 or i == len(cohort):
                print(f"{ds} fixed-K4 staged {i}/{len(cohort)}", flush=True)
    model.cpu()
    if full is not None:
        full.cpu()
    assert state_sha(model) == before and (full is None or state_sha(full) == full_before)
    write_json(result / f"{ds}_resources.json", {"seconds": perf_counter()-started, "images": len(cohort),
               "staged_tiles": tile_n, "full_tiles": tile_n if full is not None else 0, "median_native_image_ms": np.median(elapsed).item(),
               "p95_native_image_ms": np.quantile(elapsed, .95).item(), "pruned_state": before, "full_state": full_before, **resource(device)})
    write_json(result / f"{ds}_figures.json", fig_index)
    return tile_n


def profile(models, device, result, check):
    sample = torch.rand(1, 3, 512, 512, generator=torch.Generator().manual_seed(2000)).to(device)
    output, records = [], []
    for precision_id, precision in enumerate(PRECISIONS):
        for repeat in range(3):
            offset = (precision_id+repeat) % 3
            for key in PROFILE[offset:]+PROFILE[:offset]:
                check()
                model = models[key]
                before = state_sha(model)
                torch.cuda.empty_cache()
                check_headroom(allow_self=True, min_gib=12)
                model.to(device)
                torch.cuda.reset_peak_memory_stats(device)
                def call():
                    with autocast(device, precision):
                        return model(sample)["density"]
                for _ in range(20):
                    check()
                    values = call()
                assert torch.isfinite(values).all()
                torch.cuda.synchronize(device)
                events = [(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)) for _ in range(100)]
                for a, b in events:
                    check()
                    a.record()
                    values = call()
                    b.record()
                torch.cuda.synchronize(device)
                assert torch.isfinite(values).all()
                times = [a.elapsed_time(b) for a,b in events]
                assert all(t >= 0 for t in times)
                total = sum(p.numel() for p in model.parameters())
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                output.append({"model": key, "precision": precision, "repeat": repeat+1,
                               "parameters": total, "trainable_parameters": trainable, "parameter_bytes_fp32": total*4,
                               "nominal_dense_flops": 54948315136 if key == "BJ-full" else 40364195840,
                               "median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
                               "warmup_forwards": 20, "timed_forwards": 100, **resource(device)})
                records.extend({"model": key, "precision": precision, "repeat": repeat+1, "index": j, "milliseconds": t}
                               for j,t in enumerate(times, 1))
                model.cpu()
                assert before == state_sha(model)
                print(f"Profile {precision} repeat {repeat+1} {key}", flush=True)
    table(result / "profile_repeats.csv", output)
    table(result / "profile_measurements.csv", records)
    return sum(r["warmup_forwards"]+r["timed_forwards"] for r in output)


@torch.inference_mode()
def gpu(run):
    frozen = read(FREEZE)
    commit = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], commit)
    assert not git("status", "--porcelain") and torch.__version__ == frozen["torch"]
    assert all(evidence_ref(Path(n)) == ref for n, ref in frozen["sources"].items())
    models, evidence = sealed_models()
    pruned, binding = make_deployments(models)
    assert frozen["checkpoints"] == evidence
    for ds in DATASETS:
        for arm, obj in binding[ds].items():
            assert all(frozen["deployments"][ds][arm][k] == v for k,v in obj.items())
    cohort = local_cohorts()
    assert all([[r[0], str(r[1]), r[2], r[3], r[4], len(r[5])] for r in cohort[ds]] == frozen["cohort"][ds] for ds in DATASETS)
    check_headroom(min_gib=12)
    device = torch.device("cuda:0")
    start = perf_counter()
    def check():
        if perf_counter()-start >= CAP:
            raise TimeoutError("LC-037A combined inference GPU cap reached")
    result = run / "official"
    result.mkdir()
    (result / "figures").mkdir()
    path = result / "SHA-BJ-density.deploy.pt"
    torch.save(pruned["SHA"]["BJ"][0].state_dict(), path)
    loaded = torch.load(path, weights_only=True, map_location="cpu")
    pruned["SHA"]["BJ"][0].load_state_dict(loaded, strict=True)
    assert state_sha(pruned["SHA"]["BJ"][0]) == frozen["deployments"]["SHA"]["BJ"]["state"]
    write_json(result / "binding.json", {"commit": commit, "freeze": evidence_ref(FREEZE), "torch": torch.__version__,
               "device": torch.cuda.get_device_name(0), "cuda": torch.version.cuda,
               "sha_export": evidence_ref(path), "sha_export_state": state_sha(pruned["SHA"]["BJ"][0])})
    totals = {}
    for ds in DATASETS:
        torch.cuda.empty_cache()
        check_headroom(allow_self=True, min_gib=12)
        totals[ds] = native_dataset(ds, cohort[ds], pruned[ds]["BJ"], models[ds]["BJ"][0] if ds == "SHA" else None,
                                    frozen["figures"][ds], result, device, check)
    bench = {"BJ-pruned": pruned["SHA"]["BJ"][0], "UJ-pruned": pruned["SHA"]["UJ"][0], "BJ-full": models["SHA"]["BJ"][0]}
    calls = profile(bench, device, result, check)
    check()
    assert calls == 2160
    write_json(result / "scope.json", {"gpu_seconds": perf_counter()-start, "real_model_images": 1180,
              "native_model_tile_forwards": sum(totals.values())+totals["SHA"], "native_tile_counts_by_dataset": totals,
              "synthetic_profile_forwards": calls, "optimizer_updates": 0, "hidden_test_images": 0, "downloads": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    gpu(args.run)
