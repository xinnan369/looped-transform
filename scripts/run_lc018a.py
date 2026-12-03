"""Provenance freeze and the single authorized LC-018A traversal."""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import numpy as np
from PIL import Image
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.calibration import count_match_metrics, rank_metrics
from loopcrowd.data import load_rgb
from loopcrowd.experiment import file_sha, state_sha, write_json
from loopcrowd.inference import predict_image, predict_image_depth
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.metrics import count_metrics, pooled_point_nap
from scripts.lc018a_trajectory import EPS, STRIDE, ImageTrajectory
from scripts.prepare_lc014a import need
from scripts.run_lc015b import MANIFEST, load_case, read
from scripts.run_lc016a_official import git
from scripts.run_lc017a import gpu_gate


BASE = "eef8fc2b37a33978590ee0f7f12b2837e60953d9"
DEST = Path("reports/LC-018A")
ARMS = ("F", "A", "U")
MODELS = {"F": ("F4", "dcdfca145a94c7944dfef5d36b9eb73eef313cbfc044ecae6fa402da92cca289",
                "0d685a15dc57ffde498805b3408f8698298c43051892973340c507ac4fb41466",
                "1580dfdfa3b1088daaa1b8cc25ca3a874b7095c04f198e9561c0091a01ad5d37"),
          "A": ("A", "236a6f71a920f3076e8ebaf49a18eb8b434cf9172cc49277df82f57e2e0f45a6",
                "1f6d76e386a133305133bda37063a639b2ca931f1c2619645968bfae5e4f16ab",
                "fd9e17af5cb625dcd31c65a8d4ab6ee3c517e7d2605b78a6aad777bcdbccedec"),
          "U": ("U", "aeb8771f1de6b8178e9217c3e427c968d698e583780db9aee7bee8f6292575f8",
                "c121222a3e315a41561ce49e0b0a079f194c08fe36f4de3ee63eae46fd29e03c",
                "9e34fc900c3c4ef3bda07be8a40cf3a9c078de77ee6111961347b2700a4b9fec")}
BOUNDARIES = (82.65177408854167, 180.98619249131943)
A_NATIVE = Path("reports/LC-016A/results/A/native")
FREEZE = DEST / "freeze.json"


def ordered_cohort(manifest):
    need(file_sha(manifest) == MANIFEST, "frozen SHB manifest differs")
    val = read_manifest(manifest, splits=("val",))
    dev = read(Path("reports/LC-016A/freeze.json"))
    prior = read(Path("reports/LC-017A/freeze.json"))
    ids = [r.image_id for r in val]
    need(ids == dev["ordered_validation"] == prior["val_order"] and len(set(ids)) == 40
         and sum(len(r.points) for r in val) == 4295
         and all(r.split == "val" and r.dataset == "shanghaitech_b" for r in val),
         "validation split differs from reviewed development cohort")
    ordered = []
    for record in val:
        image = Path(record.image_path)
        annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        actual = {"image_sha256": file_sha(image), "annotation_sha256": file_sha(annotation)}
        need(actual == dev["dev_assets"][record.image_id], f"{record.image_id}: SHA-256 mismatch")
        ordered.append({"id": record.image_id, "density_group": density_bin(density(record), BOUNDARIES),
                        "gt": len(record.points), "width": record.image_width, "height": record.image_height, **actual})
    need(Counter(r["density_group"] for r in ordered) == {"low": 13, "mid": 16, "high": 11},
         "frozen training-derived density groups differ")
    return val, ordered


def native_reference(order):
    seal = read(A_NATIVE / "progress.json")
    index = A_NATIVE / "images.jsonl"
    entries = [json.loads(line) for line in index.read_text().splitlines()]
    need((seal["status"], seal["epoch"], seal["ema_step"], seal["policy"]) == ("complete", 40, 7200, "ema")
         and seal["checkpoint"]["sha256"] == MODELS["A"][1]
         and seal["image_index"] == evidence_ref(index)
         and [r["image_id"] for r in entries] == [r["id"] for r in order], "A native provenance differs")
    for row in entries:
        need(evidence_ref(A_NATIVE / row["path"]) == {key: row[key] for key in ("sha256", "bytes")},
             f"{row['image_id']}: native A ledger differs")
    return entries


def load_models(order):
    registry = read(Path("reports/LC-017A-official/freeze.json"))["models"]
    for arm, (alias, checkpoint, state, digest) in MODELS.items():
        prior = registry[alias]
        folder = Path(prior["path"]).parent
        model, config, facts = load_case(folder, checkpoint)
        need(all(facts[key] == prior[key] for key in facts)
             and (facts["checkpoint_sha256"], facts["model_state_sha256"], facts["config_sha256"]) ==
             (checkpoint, state, digest) and (arm != "F" or facts["training_commit"] ==
             "f90d7e8fe5448d0cd50f895561e67a9002117bea"), f"{arm}: checkpoint differs from Issue #91")
        need(model.loops == 4 and model.shifted and (model.time_gates is not None) == (arm == "F")
             and model.hqr == (arm != "U") and (config["precision"], config["tile_size"], config["tile_overlap"],
             config["count_threshold"], config["localization_min_score"]) == ("bf16", 512, 128, .30, .05),
             f"{arm}: inference recipe differs")
        per_image = folder / "images/40.json"
        need(file_sha(per_image) == read(folder / "history.json")[-1]["image_metrics_sha256"],
             f"{arm}: E40 validation ledger differs")
        rows = [row for row in read(per_image) if (row["policy"], row["stage"]) == ("ema", "final")]
        need([(r["image_id"], r["gt"], r["density_group"]) for r in rows] ==
             [(r["id"], r["gt"], r["density_group"]) for r in order], f"{arm}: historical cohort differs")
        yield arm, model, config, facts | {"historical_e40_rows": rows, "historical_e40_image_ledger": evidence_ref(per_image)}


def check_observed(capture, stages):
    arrays = capture.arrays()
    for name, prediction in zip(("k1", "k2", "k3", "actual"), stages.values(), strict=True):
        valid = arrays[f"{name}_valid"]
        np.testing.assert_array_equal(arrays[f"{name}_native"][valid, :3], prediction.candidates)
        np.testing.assert_array_equal(arrays[f"{name}_ids"][valid], prediction.candidate_ids)
        np.testing.assert_array_equal(arrays[f"{name}_owned"][valid], prediction.owned)
    return arrays


def synthetic(model, config, arm, precision):
    prior = state_sha(model)
    sizes = (123, 77)
    image = Image.fromarray(np.random.default_rng(2000).integers(0, 256, (*sizes[::-1], 3), np.uint8))
    settings = config | {"tile_size": 64, "tile_overlap": 16, "precision": precision}
    dev = torch.device("cpu")
    capture = ImageTrajectory(timed=arm == "F")
    args = model, image, settings, dev
    baseline = predict_image(*args, require_finite=True, export_identity=True)
    observed, _ = predict_image_depth(*args, export_identity=True, tile_observer=capture.tile)
    arrays = check_observed(capture, observed)
    for key in ("candidates", "owned", "candidate_ids"):
        np.testing.assert_array_equal(getattr(baseline, key), getattr(observed["final"], key))
    np.testing.assert_array_equal(arrays["actual_ids"], arrays["k4_ids"])
    need(state_sha(model) == prior, f"{arm}: synthetic observer mutated model state")
    return {"precision": precision, "tiles": len(capture.tiles), "exact_point_parity": True, "state_sha256": prior}


def preflight(manifest, tests):
    implementation = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, implementation)
    need(not git("status", "--porcelain"), "CPU preflight requires a clean checkout")
    _, order = ordered_cohort(manifest)
    native_reference(order)
    models = {}
    for arm, model, config, info in load_models(order):
        proof = [synthetic(model, config, arm, dtype) for dtype in ("fp32", "bf16")]
        models[arm] = info | {"synthetic": proof}
        print(f"{arm}: exact synthetic final point/identity and checkpoint-state parity in FP32 and BF16", flush=True)
    write_json(FREEZE, {"issue": 91, "reviewed_base": BASE, "implementation_commit": implementation,
        "manifest_sha256": MANIFEST, "torch": torch.__version__, "tests": evidence_ref(tests), "order": list(ARMS),
        "images": order, "max_real_model_images": 120, "optimizer_updates": 0, "official_images": 0, "downloads": 0,
        "asset_scope": "SHB internal validation only", "tile": 512, "overlap": 128, "precision": "bf16",
        "count_strict": .30, "raw_strict": .05, "match_strict": .50, "token_stride": STRIDE, "token_offset": .5,
        "epsilon_norm": EPS, "density_boundaries": list(BOUNDARIES), "bootstrap": {"samples": 2000, "seed": 2000},
        "historic_tolerances": {"counts_ids_ownership_coordinates": "exact", "local_nap_abs": 1e-12},
        "native_A_index": evidence_ref(A_NATIVE / "images.jsonl"), "models": models})


def compare_a(path, actual, record):
    with np.load(path, allow_pickle=False) as saved:
        np.testing.assert_array_equal(saved["points"], np.asarray(record.points).reshape(-1, 2))
        for old, new in (("final_xy_score", "candidates"), ("final_ids", "candidate_ids"), ("final_owned", "owned")):
            np.testing.assert_array_equal(saved[old], getattr(actual, new))
        np.testing.assert_array_equal(saved["tile_bounds"], [t["image_xyxy"] for t in actual.tiles])


def execute(manifest, output):
    frozen = read(FREEZE)
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision)
    need(not git("status", "--porcelain") and torch.__version__ == frozen["torch"] and frozen["order"] == list(ARMS),
         "frozen execution checkout differs")
    val, order = ordered_cohort(manifest)
    need(order == frozen["images"], "validation binding differs")
    native = native_reference(order)
    device = gpu_gate()
    output.mkdir()
    start = perf_counter()
    write_json(output / "binding.json", {"commit": revision, "freeze_sha256": file_sha(FREEZE), "order": list(ARMS),
        "gpu": torch.cuda.get_device_name(0), "initial_free_bytes": torch.cuda.mem_get_info()[0],
        "max_real_model_images": 120, "optimizer_updates": 0, "official_images": 0})
    traversals, tile_total, completed = 0, 0, []
    for arm, model, config, info in load_models(order):
        need(info == {key: value for key, value in frozen["models"][arm].items() if key != "synthetic"},
             f"{arm}: frozen checkpoint binding changed")
        directory = output / arm
        directory.mkdir()
        model.to(device)
        begin = perf_counter()
        torch.cuda.reset_peak_memory_stats(device)
        ranked, observed, tiles = [], [], 0
        with (directory / "index.jsonl").open("x") as index:
            for i, (record, ref) in enumerate(zip(val, info["historical_e40_rows"], strict=True)):
                need(traversals < 120, "validation forward budget exhausted")
                traversals += 1
                capture = ImageTrajectory(timed=arm == "F")
                with load_rgb(record, manifest.parent) as image:
                    need(image.size == (record.image_width, record.image_height), "validation native dimensions changed")
                    stages, _ = predict_image_depth(model, image, config, device, export_identity=True,
                                                     tile_observer=capture.tile)
                arrays = check_observed(capture, stages)
                points = np.asarray(record.points, dtype=float).reshape(-1, 2)
                actual = stages["final"]
                metrics, = count_match_metrics(points, actual.count_candidates(), (.30,))
                need(all(metrics[key] == ref[key] for key in metrics), f"{arm}/{record.image_id}: historic final counts differ")
                if arm == "A":
                    compare_a(A_NATIVE / native[i]["path"], actual, record)
                ranked.append(rank_metrics(points, actual))
                observed.append(metrics["predicted"])
                dst = directory / f"{i:02}.npz"
                np.savez_compressed(dst, gt=points, **arrays)
                tile_path = directory / f"{i:02}.json"
                write_json(tile_path, {"image": order[i], "tiles": capture.tiles})
                entry = {"image_id": record.image_id, "predictions": evidence_ref(dst), "tile_reductions": evidence_ref(tile_path),
                         "tiles": len(capture.tiles), "number": i}
                index.write(json.dumps(entry) + "\n")
                index.flush()
                tiles += len(capture.tiles)
                tile_total += len(capture.tiles)
        endpoint = info["internal_e40"]
        aggregate = count_metrics(observed, [r["gt"] for r in order])
        need(all(abs(value - endpoint["count"][key]) <= 1e-12 for key, value in aggregate.items()),
             f"{arm}: aggregate counts differ")
        nap = pooled_point_nap(*zip(*ranked, strict=True), 4295)
        for key, value in nap["ap_by_delta"].items():
            need(abs(value - endpoint["nap_local_v1"]["ap_by_delta"][key]) <= 1e-12, f"{arm}: pooled local AP differs")
        torch.cuda.synchronize(device)
        resources = {"model": arm, "images": len(val), "tiles": tiles, "seconds": perf_counter() - begin,
                     "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
                     "peak_reserved_bytes": torch.cuda.max_memory_reserved(device), "historical_e40_match": True}
        model.cpu()
        need(state_sha(model) == info["model_state_sha256"], f"{arm}: model state mutated")
        completed.append(resources)
        write_json(directory / "resources.json", resources)
        print(f"{arm}: {len(val)} traversals, {tiles} tiles, historical E40 parity verified", flush=True)
    need(traversals == 120, "incomplete execution coverage")
    write_json(output / "execution.json", {"model_images": traversals, "tiles": tile_total,
        "seconds": perf_counter() - start, "completed": completed, "optimizer_updates": 0, "official_images": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        preflight(args.manifest, args.tests)
    else:
        execute(args.manifest, args.output)
