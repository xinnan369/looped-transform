"""Frozen, once-only SHA-trained density inference on public NWPU validation."""

import argparse
import hashlib
from io import BytesIO
import json
from pathlib import Path
import shutil
from time import perf_counter
from zipfile import ZipFile

import numpy as np
from PIL import Image
from scipy.io import loadmat
import torch

from loopcrowd.benchmark import in_frame, point_grid
from loopcrowd.datasets import _nwpu_split
from loopcrowd.density_regression import integrate_tiles
from loopcrowd.experiment import state_sha, write_json
from loopcrowd.inference import predict_image, tile_axis
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.archive_lc014a import table
from scripts.eval_lc028a import POINT_KEYS, deploy, parity
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc015b import read
from scripts.run_lc016a_official import git
from scripts.run_lc021a import check_headroom
from scripts.run_lc022a import DERIVED


BASE = "cc769b97e7a8b818fb9275050b5b6ce563a5160b"
SHA_BASE = "bb60a6c38f1d4e5a34cc055570af40cb48f3d044"
UD_BASE = "025809ec311d7fb4cd8c1227f63ed088115eaa14"
SHA = Path("reports/LC-026A")
UD_TREE = Path("../lc027a-worktree")
UD = UD_TREE / "reports/LC-027A"
UJ = Path("reports/LC-030A/SHA")
DEST = Path("reports/LC-031A")
FREEZE = DEST / "freeze.json"
CAP = 7200
ARMS = ("BD", "UD", "BJ", "UJ")
PINS = dict(zip(ARMS, (
    (SHA, "D", SHA_BASE, "4f5c2b350fcb0d79aac86244c8a115c331cdd783300e009ef95caf36f6529022",
     "b0d2557ce006f6afa149d31fbd18abd2b02844997e3a9f8ce05f9e707fe40090"),
    (UD, "UD", UD_BASE, "9b0951be677afbb964b1d76321134f2e378321b97b5db8f4c3c29ec3131ff4cf",
     "6de2229ccc4a2f23456b3afbd62cd0b9042634df460931da6d4de089f0c45799"),
    (SHA, "J", SHA_BASE, "260372d11e5617ba017b488b8d37034356b62c3309171a2b48724465e2989670",
     "366039fc8ae18f2c3a8079dab0a80e747c92fd8790af4e522060c1f3db4ba9be"),
    (UJ, "UJ", BASE, "3077de9e257e3767830070e6290368127a42b125ec9f5deaab2d8a814cd9f479",
     "8e458064175d5477db721fbed6858daad746cbafab62d539eb76f508410a9c02"),
), strict=True))
DATA = Path("/mnt/e/date/NWPU-Crowd")
MANIFEST_SHA = "2164e89204b8d76d724ff87921d342a1b1ce0a1b6d5633ea00a9e76c7c122d3b"
FILES = ("scripts/run_lc031a.py", "scripts/archive_lc031a.py", "scripts/eval_lc028a.py",
         "src/loopcrowd/inference.py", "src/loopcrowd/density_regression.py", "src/loopcrowd/data.py",
         "src/loopcrowd/model/__init__.py")
GROUPS = ("0", "1–100", "101–500", "501–5000", ">5000")


def digest(raw):
    return {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}


def parse_points(payload, image_id):
    data = json.loads(payload)
    need(isinstance(data, dict) and data.get("img_id") in (f"{image_id}.jpg", f"{image_id}.jpeg"),
         f"{image_id}: official annotation identity differs")
    raw = data.get("points")
    need(isinstance(raw, list) and type(data.get("human_num")) is int and data["human_num"] == len(raw)
         and all(isinstance(p, list) and len(p) == 2 and all(type(v) in (int, float) for v in p) for p in raw),
         f"{image_id}: invalid points or human_num")
    points = np.asarray(raw, dtype=np.float64).reshape(-1, 2)
    need(np.isfinite(points).all(), f"{image_id}: nonfinite coordinates")
    return points


def native_tiles(w, h, size=512, overlap=128):
    return [([x, y, min(x + size, w), min(y + size, h)], [x0, y0, x1, y1])
            for y, y0, y1 in tile_axis(h, size, overlap) for x, x0, x1 in tile_axis(w, size, overlap)]


def official_splits(root):
    splits, ordered = {}, None
    all_ids = set()
    for label in ("train", "val", "test"):
        path = root / f"{label}.txt"
        if label != "val" and not path.exists():
            continue
        ids = _nwpu_split(path, label)
        need(len(set(ids)) == len(ids) and not set(ids) & all_ids, f"{path}: duplicate or cross-split IDs")
        splits[label] = evidence_ref(path) | {"ids": len(ids)}
        all_ids.update(ids)
        if label == "val":
            ordered = ids
    need(len(ordered) == 500, "expected exactly 500 official validation IDs")
    return splits, ordered


def verify_image_format(root, file, format_name, reference):
    if format_name == "JPEG":
        return None
    need(format_name in ("PNG", "MPO"), f"{file}: unsupported native image format {format_name}")
    archive = root / f"{file.relative_to(root).parts[0]}.zip"
    with ZipFile(archive) as source:
        need(source.namelist().count(file.name) == 1 and digest(source.read(file.name)) == reference,
             f"{file}: {format_name} bytes differ from the original local image archive")
    return archive.name


def cohort(root, *, decode=False):
    splits, ordered = official_splits(root)
    by_id = {}
    for folder in sorted(root.glob("images*")):
        if not folder.is_dir():
            continue
        for p in folder.rglob("*"):
            if p.suffix.lower() in (".jpg", ".jpeg") and p.stem in ordered and p.is_file():
                need(p.stem not in by_id, f"duplicate validation JPEG {p.stem}: {p}")
                by_id[p.stem] = p
    missing = [i for i in ordered if i not in by_id]
    need(not missing, f"{root}: missing validation JPEG IDs {missing} in extracted image directories")
    original, cleaned, info, rejected = {}, {}, [], []
    sha_assets = read(SHA / "freeze.json")["assets"]
    sha_index = {split: {r["image_sha256"] for r in sha_assets[split]} for split in ("train", "test")}
    with ZipFile(root / "jsons.zip") as annotations, ZipFile(root / "mats.zip") as mats:
        for image_id in ordered:
            j, m = f"{image_id}.json", f"{image_id}.mat"
            need(annotations.namelist().count(j) == mats.namelist().count(m) == 1, f"missing or ambiguous {j}/{m}")
            raw, mat = annotations.read(j), mats.read(m)
            pts = parse_points(raw, image_id)
            other = loadmat(BytesIO(mat))["annPoints"].reshape(-1, 2)
            need(np.array_equal(pts, other), f"{image_id}: JSON and MAT points differ")
            file = by_id[image_id]
            with Image.open(file) as image:
                w, h = image.size
                format_name = image.format
                if decode:
                    image.load()
            valid = in_frame(pts, w, h)
            original[image_id], cleaned[image_id] = pts, pts[valid]
            ref = evidence_ref(file)
            container = verify_image_format(root, file, format_name, ref)
            rejected.extend({"image_id": image_id, "point_index": int(i), "point_xy": pts[i].tolist()}
                            for i in np.flatnonzero(~valid))
            info.append({"id": image_id, "image": file.relative_to(root).as_posix(), "image_file": ref,
                         "image_format": format_name, "verified_source_archive": container,
                         "json": digest(raw), "mat": digest(mat), "width": w, "height": h,
                         "original_gt": len(pts), "cleaned_gt": int(valid.sum()), "oob": int((~valid).sum()),
                         "tiles": len(native_tiles(w, h)), "sha_exact_overlap": [s for s, hsh in sha_index.items() if ref["sha256"] in hsh]})
    return splits, info, original, cleaned, rejected


def model_set(*, probes=False):
    need(git("-C", str(UD_TREE), "rev-parse", "HEAD") == UD_BASE
         and not git("-C", str(UD_TREE), "diff", "--name-only", UD_BASE, "--", "reports/LC-027A"),
         "pending-review SHA UD archive differs")
    manifest = evidence_ref(DERIVED)
    need(manifest["sha256"] == MANIFEST_SHA, "SHA source manifest hash differs")
    results, evidence = {}, {}
    for arm in ARMS:
        root, label, revision, checkpoint_hash, state = PINS[arm]
        fpath, epath = root / "freeze.json", root / "evaluation_freeze.json"
        f, e = read(fpath), read(epath)
        plan, meta = f["plans"][label], e["models"][label]
        cfg = plan["config"]
        sealed_path = root / "training/sealed.json"
        seal = read(sealed_path)[label]
        endpoint = {"epoch": 80, "ema_step": 3040}
        need(meta["checkpoint"]["sha256"] == checkpoint_hash and meta["model_state_sha256"] == state
             and all(meta[k] == v for k, v in endpoint.items()) and all(meta[k] == v for k, v in seal.items() if k in meta)
             and f["derived_manifest"] == manifest and len(f["assets"]["train"]) == 299 and len(f["assets"]["test"]) == 182
             and e["training_freeze"] == evidence_ref(fpath) and e["training_evidence"] == evidence_ref(root / "training/evidence.json")
             and cfg["variant"] == ("shared_4" if arm.startswith("B") else "unshared_4") and cfg["epochs"] == 80,
             f"{arm}: source checkpoint or recipe provenance differs")
        path = Path(meta["checkpoint_path"])
        need(path.is_file(), f"{arm}: missing local checkpoint {path}")
        model, _ = reconstruct({"path": str(path), "config_sha256": meta["config_sha256"], **meta["checkpoint"], **endpoint},
                               cfg, MANIFEST_SHA, meta["training_commit"], endpoint, require_validation=False)
        need(state_sha(model) == state, f"{arm}: source EMA+live BN state differs")
        deployment = {"removed_keys": [], "export_reused": False}
        config = cfg
        if arm.endswith("J"):
            config = read((SHA if arm == "BJ" else UD) / "freeze.json")["plans"]["D" if arm == "BJ" else "UD"]["config"]
            single = deploy(model, config)
            checked = parity(model, single, config) if probes else None
            export = e.get("deployment", {}).get(label)
            file = path.parents[2] / export["local_file"] if export else None
            if file and file.is_file():
                need(evidence_ref(file) == export["checkpoint"] and state_sha(single) == export["model_state_sha256"]
                     and export["source_checkpoint"] == meta["checkpoint"], f"{arm}: existing exact export differs")
                saved = torch.load(file, map_location="cpu", weights_only=True)
                need(saved.keys() == single.state_dict().keys()
                     and all(torch.equal(v, saved[k]) for k, v in single.state_dict().items()), f"{arm}: cached deployment tensor mismatch")
                single.load_state_dict(saved, strict=True)
            model = single
            deployment = {"removed_keys": sorted(POINT_KEYS), "retained_keys": list(model.state_dict()),
                          "export_reused": bool(file and file.is_file()),
                          "export_bytes": evidence_ref(file) if file and file.is_file() else None}
            if probes:
                deployment["synthetic_parity"] = checked
        params = sum(p.numel() for p in model.parameters())
        need(params == (1637505 if arm.startswith("B") else 2969793) and not hasattr(model, "point_logits")
             and not hasattr(model, "point_offsets") and model.coordinate_update is None
             and (config["tile_size"], config["tile_overlap"], config["precision"]) == (512, 128, "bf16"),
             f"{arm}: deployment graph or evaluator config differs")
        if probes:
            need(forward_costs(model, torch.zeros(1, 3, 512, 512))["dense_flops"] == 40364195840, "nominal FLOP scope differs")
        evidence[arm] = {"source_commit": revision, "source_freeze": evidence_ref(fpath), "source_eval": evidence_ref(epath),
                         "source_seal": evidence_ref(sealed_path), "checkpoint": meta["checkpoint"],
                         "checkpoint_path": str(path), "source_state_sha256": state, "deployed_state_sha256": state_sha(model),
                         "epoch": 80, "ema_step": 3040, "source_config_sha256": meta["config_sha256"],
                         "source_params": meta["parameters"], "deployed_parameters": params, "nominal_final_tile_flops": 40364195840,
                         "config": config, **deployment}
        results[arm] = (model, config)
    return results, evidence


def freeze(root, tests, oob_path):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not FREEZE.exists() and not git("status", "--porcelain"), "CPU freeze requires clean worktree")
    need(not git("diff", "--name-only", BASE, "--", "src", str(SHA), str(UJ)), "reviewed model source or artifacts changed")
    splits, records, _, _, rejected = cohort(root, decode=True)
    _, models = model_set(probes=True)
    with oob_path.open("x", encoding="utf-8") as stream:
        json.dump(rejected, stream)
        stream.write("\n")
    write_json(FREEZE, {"issue": 117, "base": BASE, "implementation_commit": revision, "device": "RTX 3090",
        "torch": torch.__version__, "tests": evidence_ref(tests), "sources": {name: evidence_ref(Path(name)) for name in FILES},
        "local_root": str(root), "splits": splits, "annotation_archives": {n: evidence_ref(root / n) for n in ("jsons.zip", "mats.zip")},
        "oob_local": evidence_ref(oob_path), "coordinate_base": 0, "records": records, "models": models, "order": list(ARMS),
        "max_model_images": 2000, "cap_seconds": CAP, "tile": 512, "overlap": 128, "precision": "bf16",
        "groups": GROUPS, "bootstrap": {"draws": 2000, "seed": 2000}, "training_updates": 0, "downloads": 0})
    print(f"Sealed 500 official NWPU validation images, {len(rejected)} OOB annotations and all four SHA models.", flush=True)


def verified_data(root, frozen):
    need(str(root) == frozen["local_root"] and all(evidence_ref(root / n) == r for n, r in frozen["annotation_archives"].items()),
         "NWPU root or annotation archives changed")
    splits, records, original, cleaned, _ = cohort(root)
    need(splits == frozen["splits"] and records == frozen["records"], "frozen NWPU val order, labels or native bytes changed")
    return records, original, cleaned


def metrics(record, points, maps, boxes, windows):
    w, h = record["width"], record["height"]
    geometry = native_tiles(w, h)
    need(np.array_equal(boxes, [b for b, _ in geometry]) and np.array_equal(windows, [a for _, a in geometry])
         and maps.shape == (len(geometry), 128, 128) and maps.dtype == np.float32, f"{record['id']}: frozen tile layout differs")
    grids = [integrate_tiles(maps, boxes, windows, w, h, 2**k) for k in range(4)]
    mass = float(grids[0].sum())
    err = max(abs(float(g.sum()) - mass) for g in grids)
    need(err <= 1e-9 + 1e-12 * mass, f"{record['id']}: GAME partition mass differs")
    truth = record["original_gt"]
    group = GROUPS[np.searchsorted([0, 100, 500, 5000], truth, side="left")]
    return {"id": record["id"], "width": w, "height": h, "group": group, "original_gt": truth,
            "cleaned_gt": len(points), "oob": record["oob"], "tiles": len(maps), "predicted": mass,
            "signed_error": mass - truth, "abs_error": abs(mass - truth), "sq_error": (mass - truth)**2,
            "max_partition_mass_error": err, "exact_sha_overlap": bool(record["sha_exact_overlap"]),
            **{f"game{k}": float(np.abs(g - point_grid(points, w, h, 2**k)).sum()) for k, g in enumerate(grids)}}


def gpu(root, run):
    frozen = read(FREEZE)
    commit = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], commit)
    need(not git("status", "--porcelain") and frozen["torch"] == torch.__version__
         and all(evidence_ref(Path(n)) == r for n, r in frozen["sources"].items()), "frozen inference source differs")
    records, _, cleaned = verified_data(root, frozen)
    models, observed = model_set()
    need(tuple(models) == ARMS and all(all(frozen["models"][a][k] == v for k, v in proof.items())
                                      for a, proof in observed.items()), "one of four deployment seals differs")
    estimate = sum(r["tiles"] for r in records) * 4 * 128**2 * len(ARMS)
    need(shutil.disk_usage(run).free > estimate + 2**30, "insufficient local space for native map archive")
    check_headroom(min_gib=12)
    device = torch.device("cuda:0")
    start = perf_counter()
    output = run / "official"
    output.mkdir()
    write_json(output / "binding.json", {"commit": commit, "freeze": evidence_ref(FREEZE), "order": list(ARMS),
        "device": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "max_model_images": 2000, "optimizer_updates": 0, "downloads": 0})

    def check():
        need(perf_counter() - start < CAP, "registered GPU inference cap reached")

    for arm, (model, config) in models.items():
        check()
        torch.cuda.empty_cache()
        check_headroom(allow_self=True, min_gib=12)
        before = state_sha(model)
        model.to(device)
        torch.cuda.reset_peak_memory_stats(device)
        folder = output / arm
        folder.mkdir()
        per_image, times = [], []
        started = perf_counter()
        print(f"{arm} started 500 frozen NWPU validation images", flush=True)
        with (folder / "native_index.jsonl").open("x") as index:
            for i, row in enumerate(records, 1):
                check()
                maps = np.empty((row["tiles"], 128, 128), dtype=np.float32)
                boxes, ownership = [], []

                def capture(tile, mass):
                    check()
                    maps[len(boxes)] = mass
                    boxes.append(tile["image_xyxy"])
                    ownership.append(tile["ownership_xyxy"])

                t = perf_counter()
                with Image.open(root / row["image"]) as image:
                    need(image.size == (row["width"], row["height"]), "native dimensions changed")
                    rgb = image.convert("RGB")
                result = predict_image(model, rgb, config, device, require_finite=True, density_observer=capture)
                rgb.close()
                torch.cuda.synchronize(device)
                times.append((perf_counter() - t) * 1000)
                check()
                need(result is None and len(boxes) == row["tiles"], "unexpected point path or tile count")
                score = metrics(row, cleaned[row["id"]], maps, boxes, ownership)
                p = folder / f"{i:03}.npz"
                np.savez(p, maps=maps, tile_bounds=boxes, ownership=ownership)
                index.write(json.dumps({"id": row["id"], "file": p.name, "tiles": len(maps), **evidence_ref(p)}) + "\n")
                index.flush()
                per_image.append(score | {"batch1_ms": times[-1]})
                if i % 50 == 0:
                    print(f"{arm} completed {i}/500", flush=True)
        table(folder / "per_image.csv", per_image)
        model.cpu()
        after = state_sha(model)
        need(before == after == frozen["models"][arm]["deployed_state_sha256"], "external evaluation mutated state")
        write_json(folder / "resources.json", {"model_images": len(per_image), "tiles": sum(r["tiles"] for r in per_image),
            "state_before": before, "state_after": after, "seconds_with_export": perf_counter() - started,
            "median_ms": float(np.median(times)), "p95_ms": float(np.quantile(times, .95)),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device), "peak_reserved_bytes": torch.cuda.max_memory_reserved(device)})
    check()
    write_json(output / "scope.json", {"model_images": 2000, "ordered_models": list(ARMS),
                                      "gpu_seconds": perf_counter() - start, "optimizer_updates": 0})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "gpu"))
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--tests", type=Path)
    parser.add_argument("--oob-path", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        freeze(args.root, args.tests, args.oob_path)
    else:
        gpu(args.root, args.run)
