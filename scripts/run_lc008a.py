"""Audit the frozen E40 sources on CPU or run one authorized CUDA replay."""

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import shutil
import signal

import numpy as np
import torch

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.calibration import count_match_metrics, rank_metrics
from loopcrowd.data import load_rgb
from loopcrowd.experiment import file_sha, state_sha, write_json
from loopcrowd.inference import predict_image_depth
from loopcrowd.manifest import read_manifest
from scripts.diagnose_lc007h import GROUPS
from scripts.lc008a_geometry import cell_capacity, tile_bounds
from scripts.run_lc007d import ScreenBudget, background_snapshot, git, read_json, require_authorization
from scripts.run_lc007h_e40 import e40_rows, group_parity, reconstruct, require_file, rng_digest

SCREEN = Path("configs/lc008a.json")
PREFLIGHT = Path("reports/LC-007I/training_results/preflight_cpu.json")
STAGES = ("stage1", "early", "stage3", "final")
CASES = ("S768", "U768", "S768-LN")
FLOOR, COUNT = .05, .30
LIMITS = dict(gpu_seconds=180, images_per_case=40, image_sweeps=120,
              total_updates=0, external_download_bytes=0, retries=0)


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def check_plan(plan):
    if tuple(plan["cases"]) != CASES or plan["limits_if_approved"] != LIMITS:
        raise ValueError("frozen case order or limits differ")


def require_owner(owner, plan, revision, tree):
    check_plan(plan)
    require_authorization(owner, plan, file_sha(SCREEN), revision)
    if owner["approval_scope"] != plan["scope"] or owner.get("source_tree") != tree:
        raise ValueError("authorization scope or source tree differs")
    if owner.get("reviewed_commit") != revision or not owner.get("independent_review_ref"):
        raise ValueError("independent review of this exact commit is required")


def data_inputs(manifest, plan, *, decode_images=False):
    require_file(PREFLIGHT, plan["historical_preflight_sha256"])
    audit = read_json(PREFLIGHT)["data"]
    require_file(manifest, plan["manifest_sha256"])
    records = read_manifest(manifest, splits=("val",))
    if (audit["manifest_sha256"] != plan["manifest_sha256"]
            or [r.image_id for r in records] != audit["ordered_val_ids"]
            or len(records) != 40 or sum(len(r.points) for r in records) != 4295):
        raise ValueError("frozen B validation data differs")
    if decode_images:
        for record in records:
            load_rgb(record, manifest.parent).close()
    return records, audit["train_only_density_tertiles"]


def case_inputs(case, plan, records, tertiles):
    meta = plan["cases"][case]
    archive = Path(meta["archive"])
    require_file(archive / "epoch_index.csv", meta["index_sha256"])
    require_file(archive / "run_evidence.json", meta["evidence_sha256"])
    tables = {}
    for row in read_csv(archive / "epoch_index.csv"):
        kind = row["kind"]
        path = archive / f"{kind}.csv"
        expected = {"training": 40, "metrics": 1280, "images": 12800}[kind]
        if kind in tables or path.name != row["path"] or int(row["rows"]) != expected:
            raise ValueError("invalid source index")
        require_file(path, row["sha256"], int(row["bytes"]))
        tables[kind] = read_csv(path)
        if len(tables[kind]) != expected:
            raise ValueError("source table row count differs")

    evidence = read_json(archive / "run_evidence.json")
    manifest = evidence["case"]["manifest"]
    checkpoint = Path(meta["path"])
    manifest_path = checkpoint.with_name("run_manifest.json")
    if manifest_path != Path(manifest["path"]):
        raise ValueError("unexpected run manifest location")
    require_file(manifest_path, manifest["sha256"], manifest["bytes"])
    run = read_json(manifest_path)
    config = run["config"]
    step, epoch = plan["ema_step"], plan["epoch"]
    if (evidence["execution"]["code_commit"] != meta["source_commit"]
            or run["git_commit"] != meta["source_commit"] or run["execution"] != "completed"
            or run["global_step"] != step or run["completed_epochs"] != epoch
            or run["data"]["sha256"] != plan["manifest_sha256"]
            or run["ema"]["density_tertiles"] != tertiles
            or tuple(config[key] for key in ("seed", "slots", "tile_size", "tile_overlap", "precision",
                                              "localization_min_score", "count_threshold"))
            != (42, 2, 512, 128, "bf16", FLOOR, COUNT)):
        raise ValueError(f"historical execution differs for {case}")
    last, = (row for row in tables["training"] if int(row["epoch"]) == epoch)
    raw_path = checkpoint.parent / "images" / f"{epoch:02}.json"
    require_file(raw_path, last["image_metrics_sha256"])
    if last["checkpoint_sha256"] != meta["sha256"]:
        raise ValueError("archived last checkpoint hash differs")
    images = e40_rows(tables["images"], epoch, ("stage", "image_id"))
    groups = e40_rows(tables["metrics"], epoch, ("stage", "density_group"))
    if (set(images) != {(stage, r.image_id) for stage in STAGES for r in records}
            or set(groups) != {(stage, group) for stage in STAGES for group in GROUPS}):
        raise ValueError("E40 archive row coverage differs")
    model, saved = reconstruct(meta | dict(epoch=epoch, ema_step=step, config_sha256=run["config_sha256"]),
                               config, plan["manifest_sha256"], meta["source_commit"], plan)
    if model.stride != 4 or tuple(model.depth_readout_stages(True).values()) != STAGES:
        raise ValueError("frozen stride or stage sequence differs")
    return model, config, saved, images, groups, run, raw_path


def verify_cpu(manifest, output, plan):
    check_plan(plan)
    rng = rng_digest(torch.device("cpu"))
    records, tertiles = data_inputs(manifest, plan, decode_images=True)
    geometry = {name: {group: Counter() for group in GROUPS} for name in ("visible", "owned")}
    for record in records:
        boxes, ownership = tile_bounds(record.image_width, record.image_height)
        group = density_bin(density(record), tertiles)
        for name, counts in cell_capacity(np.asarray(record.points).reshape(-1, 2), boxes, ownership).items():
            geometry[name]["all"].update(counts)
            geometry[name][group].update(counts)
    inventory = {}
    for case in CASES:
        model, _, _, images, groups, run, raw_path = case_inputs(case, plan, records, tertiles)
        historical_rows = read_json(raw_path)
        if len(historical_rows) != 320:
            raise ValueError("historical E40 image record coverage differs")
        inventory[case] = plan["cases"][case] | dict(
            config=run["config"], config_sha256=run["config_sha256"],
            model_state_sha256=state_sha(model), archived_image_rows=len(images), archived_group_rows=len(groups),
            archive_epoch_image_rows=len(historical_rows),
            archive_epoch_image_keys=sorted({key for row in historical_rows for key in row}),
            native_case_files=sorted(p.relative_to(raw_path.parent.parent).as_posix()
                                     for p in raw_path.parent.parent.rglob("*") if p.is_file()),
        )
    if rng_digest(torch.device("cpu")) != rng:
        raise ValueError("CPU reconstruction changed RNG")
    write_json(output, dict(status="cpu_verified", inference="not_run", config_sha256=file_sha(SCREEN),
                            manifest_sha256=plan["manifest_sha256"], ordered_val_ids=[r.image_id for r in records],
                            gt=4295, train_only_density_tertiles=tertiles, gt_slot_capacity=geometry,
                            cases=inventory))


def save_image(path, points, outputs, out_of_frame):
    tiles = outputs[STAGES[0]].tiles
    arrays = dict(points=np.asarray(points, dtype=float).reshape(-1, 2),
                  tile_bounds=np.asarray([tile["image_xyxy"] for tile in tiles]),
                  ownership_bounds=np.asarray([tile["ownership_xyxy"] for tile in tiles]))
    for stage, preds in outputs.items():
        arrays[f"{stage}_xy_score"] = preds.candidates
        arrays[f"{stage}_ids"] = preds.candidate_ids
        arrays[f"{stage}_owned"] = preds.owned
        arrays[f"{stage}_out_of_frame_ids"] = np.concatenate(out_of_frame[stage])
    with path.open("xb") as stream:
        np.savez(stream, **arrays)


def require_image_parity(row, archived):
    if (row["density_group"] != archived["density_group"] or row["gt"] != int(archived["gt"])
            or any(value != int(archived[key]) for key, value in row["matches"].items())):
        raise ValueError(f"archived E40 image parity failed at {row['image_id']}")


def replay(case, plan, manifest, records, tertiles, output, budget):
    before_rng = rng_digest(budget.device)
    model, config, saved, images, groups, _, _ = case_inputs(case, plan, records, tertiles)
    model.to(budget.device)
    before_state = state_sha(model)
    rows, ranked = {stage: [] for stage in STAGES}, {stage: [] for stage in STAGES}
    files = []
    for index, record in enumerate(records):
        budget.check("validation_image")
        out_of_frame = {}
        with load_rgb(record, manifest.parent) as image:
            outputs, _ = predict_image_depth(model, image, config, budget.device, export_identity=True,
                                             out_of_frame=out_of_frame)
        if tuple(outputs) != STAGES:
            raise ValueError("unexpected depth stages during replay")
        group = density_bin(density(record), tertiles)
        for stage, predictions in outputs.items():
            owned = predictions.count_candidates()
            counts, = count_match_metrics(record.points, owned[owned[:, 2] > COUNT], (COUNT,))
            row = dict(image_id=record.image_id, gt=len(record.points), density_group=group, matches=counts)
            require_image_parity(row, images.pop((stage, record.image_id)))
            rows[stage].append(row)
            ranked[stage].append(rank_metrics(record.points, predictions))
        path = output / f"{index:02}.npz"
        save_image(path, record.points, outputs, out_of_frame)
        artifact = dict(path=path.name, image_id=record.image_id, density_group=group,
                        sha256=file_sha(path), bytes=path.stat().st_size)
        with (output / "raw_index.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(artifact) + "\n")
        files.append(artifact)
    meta = plan["cases"][case]
    require_file(Path(meta["path"]), meta["sha256"], meta["bytes"])
    if images or rng_digest(budget.device) != before_rng or state_sha(model) != before_state:
        raise ValueError("image coverage, RNG or model-state parity failed")
    metrics = {}
    for stage in STAGES:
        metrics[stage] = {}
        for group in GROUPS:
            idx = [i for i, row in enumerate(rows[stage]) if group == "all" or row["density_group"] == group]
            saved_group = saved[stage] if group == "all" else saved[stage]["density_groups"][group]
            metrics[stage][group] = group_parity(
                [rows[stage][i] for i in idx], [ranked[stage][i] for i in idx],
                groups.pop((stage, group)), saved_group, plan["archive_float_absolute_tolerance"])
    if groups:
        raise ValueError("unchecked E40 metric groups")
    budget.check()
    write_json(output / "parity.json", dict(case=case, parity="pass", metrics=metrics, files=files,
                                             checkpoint_sha256=meta["sha256"], model_state_sha256=before_state,
                                             rng_sha256=before_rng))


def execute(manifest, output, plan, revision, tree):
    output.mkdir()
    budget = ScreenBudget(LIMITS, output / "gpu_phases.jsonl", torch.device("cuda:0"))
    budget.label = "LC-008A"
    progress = dict(status="running", completed={}, code_commit=revision, source_tree=tree,
                    config_sha256=file_sha(SCREEN), external_download_bytes=0)
    try:
        with budget.phase("cpu_preflight"):
            records, tertiles = data_inputs(manifest, plan)
            tiles = sum(len(tile_bounds(r.image_width, r.image_height)[0]) for r in records)
            # At most 128²×2 decoded slots per tile/stage, up to 57 bytes
            # each including identity and ownership, plus fixed metadata.
            worst_case = tiles * len(CASES) * len(STAGES) * 128**2 * 2 * 57 + 16 * 1024**2
            if shutil.disk_usage(output).free < worst_case:
                raise RuntimeError("insufficient disk space for native identity exports")
            progress["raw_disk_upper_bound_bytes"] = worst_case
        with budget.phase("device_preflight"):
            (output / "background_start.txt").write_text(background_snapshot(), encoding="utf-8")
            if (torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(budget.device)
                    or not torch.cuda.is_bf16_supported()):
                raise RuntimeError("original BF16 RTX 3090 environment unavailable")
            torch.backends.cudnn.benchmark = False
            budget.active = True
            free, total = torch.cuda.mem_get_info(budget.device)
            if free < 1024**3:
                raise RuntimeError("insufficient physical GPU headroom for the diagnostic")
            progress.update(device_free_bytes=free, device_total_bytes=total)
        for case in CASES:
            budget.case = case
            progress["current"] = case
            write_json(output / "progress.json", progress | budget.totals())
            case_output = output / case
            case_output.mkdir()
            with budget.phase("E40_ema"):
                replay(case, plan, manifest, records, tertiles, case_output, budget)
            progress["completed"][case] = file_sha(case_output / "parity.json")
        with budget.phase("cleanup"):
            (output / "background_end.txt").write_text(background_snapshot(), encoding="utf-8")
        budget.check()
        progress.update(status="completed", current=None)
    except BaseException as error:
        progress.update(status="blocked", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "progress.json", progress | budget.totals())


def deadline(signum, frame):
    raise TimeoutError("external LC-008A wall-clock deadline reached")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-verify-only", action="store_true")
    mode.add_argument("--authorization", type=Path)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    plan = read_json(SCREEN)
    if args.cpu_verify_only:
        verify_cpu(args.manifest, args.output, plan)
        return
    revision, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    require_owner(read_json(args.authorization), plan, revision, tree)
    git("merge-base", "--is-ancestor", plan["parent"], revision)
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError("a clean frozen worktree is required")
    if args.output.exists() or not args.output.parent.is_dir():
        raise ValueError("the replay requires a new output directory under an existing parent")
    marker = args.authorization.with_suffix(args.authorization.suffix + ".attempted")
    with marker.open("x", encoding="utf-8") as stream:
        stream.write(f"{revision}\n")
    signal.signal(signal.SIGTERM, deadline)
    execute(args.manifest, args.output, plan, revision, tree)


if __name__ == "__main__":
    main()
