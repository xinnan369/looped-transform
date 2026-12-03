"""Freeze and run the sole S3+U1 training arm against the exact F4 recipe."""

import argparse
import gzip
import json
from pathlib import Path
from shutil import copyfile
from time import perf_counter

import numpy as np
import torch
from torch import nn

from loopcrowd.accuracy_diagnosis import density, density_bin
from loopcrowd.calibration import count_match_metrics, json_digest, rank_metrics
from loopcrowd.data import load_rgb
from loopcrowd.experiment import file_sha, make_model, seed_all, state_sha, write_json
from loopcrowd.inference import predict_image
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.metrics import count_metrics, pooled_point_nap
from loopcrowd.model import pretrained_path
from loopcrowd.training import FINAL_UPDATE_FIELDS, fit
from scripts.archive_lc014a import save_gzip, table
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc014a import Guard
from scripts.run_lc015b import EXPOSURE, MANIFEST, WEIGHT, load_case, observed_trajectory, read
from scripts.run_lc016a_official import git
from scripts.run_lc017a import dev_assets, gpu_gate
from scripts.run_lc018a import MODELS, BOUNDARIES, synthetic


BASE = "f86b05423a722da32f184f57d0fa2ef8b2570167"
DEST = Path("reports/LC-019A")
FREEZE = DEST / "freeze.json"
ARM = "S3+U1"
UPDATES = 7200
F_FREEZE = Path("reports/LC-017A/freeze.json")
F_ARCHIVE = Path("reports/LC-017A/training/F")
ASSET = Path("reports/LC-016A/freeze.json")
ASSET_REF = {"sha256": "200d6c398b3bb2c4ae4d67ab86212fb3ad579523c633b770ed7885b9a36fb8d5", "bytes": 126348}
F_INITIAL = "45833b1e16bc61485cd47c1f7de2f9530b03655c609edcac09dbab9ec5006696"
F_TRAINING = "f90d7e8fe5448d0cd50f895561e67a9002117bea"


def read_gzip(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def verify_reference(manifest, *, compute_exposure):
    train, val, _ = dev_assets(manifest)
    f = read(F_FREEZE)
    old = read_gzip(F_ARCHIVE / "run_manifest.json.gz")
    history = read_gzip(F_ARCHIVE / "history.json.gz")
    observed = read(Path("reports/LC-017A/training/evidence.json"))["models"]["F"]
    _, checkpoint, state, config_sha = MODELS["F"]
    need(f["asset_binding"] == evidence_ref(ASSET) == ASSET_REF and file_sha(pretrained_path()) == WEIGHT
         and old["weight_initialization"]["sha256"] == WEIGHT and old["weight_initialization"]["loaded"] is True
         and old["weight_initialization"]["cache_path"] == str(pretrained_path())
         and old["weight_initialization"]["requested"] == "IMAGENET1K_V1" and old["data"]["sha256"] == MANIFEST,
         "accepted R18 asset binding, cache or manifest differs")
    need((old["execution"], old["completed_epochs"], old["global_step"], old["git_commit"]) ==
         ("completed", 40, UPDATES, F_TRAINING)
         and f["config"] == old["config"]
         and f["config_sha256"] == old["config_sha256"] == json_digest(old["config"]) == config_sha
         and f["initial_state_sha256"] == old["initial_state_sha256"] == F_INITIAL
         and observed["model_state_sha256"] == state
         and observed["checkpoint_sha256"] == old["checkpoints"]["last.pt"]["sha256"] == checkpoint,
         "F4 historical E40/config/initial archive differs")
    schedule = f["plans"]["F"]["depths"]
    need(schedule == [4] * UPDATES and json_digest(schedule) == old["continuous_time_schedule_sha256"],
         "historical F4 depth schedule differs")
    need(len(history) == len(f["sample_exposure"]) == 40, "historical exposure is incomplete")
    for epoch, (row, desired) in enumerate(zip(history, f["sample_exposure"], strict=True), 1):
        need((row["epoch"], row["global_step"], row["optimizer_updates"], row["amp_skipped_updates"], row["ema_step"]) ==
             (epoch, epoch*180, 180, 0, epoch*180)
             and all(row[key] == desired[key] for key in EXPOSURE)
             and json_digest(row["learning_rates"]) == desired["learning_rates_sha256"]
             and row["continuous_time"]["depths"] == [4] * 180, f"F4 exposure differs in E{epoch}")
    config = f["config"] | {"independent_final_block": True}
    if compute_exposure:
        need(list(exposure(train, manifest.parent, config)) == f["sample_exposure"], "S3+U1 exposure is not an exact replay")
    return config, f, val, old["weight_initialization"]


class WindowScope(nn.Module):
    """Measure just the WindowBlock dense operations for one synthetic call."""

    def __init__(self, block, shift, norms):
        super().__init__()
        self.block, self.shift, self.norms = block, shift, norms

    def forward(self, tokens):
        return self.block(tokens, self.shift, norms=self.norms)


def costs(model, control):
    tile = torch.zeros(1, 3, 512, 512)
    tokens = torch.zeros(1, 64, 64, 192)
    final = forward_costs(model, tile)
    stages = forward_costs(model, tile, depth_staged=True)
    need(final == forward_costs(control, tile) and stages == forward_costs(control, tile, depth_staged=True),
         "different nominal forward costs for same-scope F4 and S3+U1")
    anchors = model.loop_norm_layers()
    block_calls = [forward_costs(WindowScope(model.final_block if i == 3 else model.blocks[0],
        shift, anchors[i]), tokens)["dense_flops"] for i, shift in enumerate((0, 4, 0, 4))]
    return {"final_only": final, "all_four_readouts": stages, "per_call_windowblock_dense_flops": block_calls}


def preflight(manifest, tests):
    revision = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, revision)
    need(not FREEZE.exists() and not git("status", "--porcelain"), "preflight requires a clean checkout and a new freeze")
    config, f, val, weight_source = verify_reference(manifest, compute_exposure=True)
    seed_all(42)
    control = make_model(f["config"], initialize=True).eval()
    rng = torch.get_rng_state()
    seed_all(42)
    hybrid = make_model(config, initialize=True).eval()
    common = control.state_dict()
    need(state_sha(control) == F_INITIAL and state_sha(hybrid, prefixes=tuple(common)) == F_INITIAL
         and torch.equal(rng, torch.get_rng_state()), "common F4 initial tensors or global RNG differ")
    torch.testing.assert_close(common, {key: hybrid.state_dict()[key] for key in common}, atol=0, rtol=0)
    clone_sha = state_sha(hybrid.final_block)
    need(clone_sha == state_sha(control.blocks[0], prefixes=("attn.", "ffn."))
         and not any(k.startswith(("norm1.", "norm2.")) for k, _ in hybrid.final_block.named_parameters()),
         "W4 does not exactly clone the trainable attention/FFN without dormant norms")
    init = state_sha(hybrid)
    counts = {name: sum(p.numel() for p in m.parameters()) for name, m in
              (("F4", control), (ARM, hybrid), ("W4", hybrid.final_block))}
    need(counts[ARM] - counts["F4"] == counts["W4"] == 444096, "W4 parameter count differs")
    synthetic_dtype = [synthetic(hybrid, config, "F", precision) for precision in ("fp32", "bf16")]
    need(state_sha(hybrid) == init, "synthetic gate modified initialization")
    need(not FREEZE.exists(), "evaluation branch already has a training freeze")
    write_json(FREEZE, {"issue": 93, "reviewed_base": BASE, "implementation_commit": revision, "torch": torch.__version__,
        "config": config, "config_sha256": json_digest(config), "asset_binding": ASSET_REF, "cached_r18": evidence_ref(pretrained_path()),
        "cached_r18_source": weight_source, "manifest_sha256": MANIFEST, "tests": evidence_ref(tests), "synthetic": synthetic_dtype,
        "initial_state_sha256": init, "f4_common_initial_state_sha256": F_INITIAL, "shared_block_initial_sha256": state_sha(hybrid.blocks[0]),
        "w4_clone_initial_sha256": clone_sha, "params": counts, "flops_512": costs(hybrid, control),
        "f4_archived_manifest": evidence_ref(F_ARCHIVE / "run_manifest.json.gz"),
        "f4_archived_history": evidence_ref(F_ARCHIVE / "history.json.gz"), "exposure": f["sample_exposure"],
        "development_ids": [r.image_id for r in val], "arm": ARM, "training_depth": 4, "updates": UPDATES,
        "schedule_sha256": f["plans"]["F"]["sha256"], "updates_per_epoch": 180, "epochs": 40,
        "fresh_training_runs": 1, "downloads": 0, "sha_official": "sealed"})
    print(f"CPU freeze verified. {counts[ARM]:,} parameters, independent W4 {counts['W4']:,}, 7,200 replayed updates", flush=True)


def binding(frozen):
    current = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], current)
    need(not git("status", "--porcelain") and torch.__version__ == frozen["torch"], "frozen checkout or runtime differs")
    return current


def train(manifest, run):
    frozen = read(FREEZE)
    rev = binding(frozen)
    config, reference, _, _ = verify_reference(manifest, compute_exposure=False)
    need(frozen["config"] == config and frozen["exposure"] == reference["sample_exposure"]
         and frozen["f4_archived_manifest"] == evidence_ref(F_ARCHIVE / "run_manifest.json.gz")
         and frozen["f4_archived_history"] == evidence_ref(F_ARCHIVE / "history.json.gz")
         and frozen["schedule_sha256"] == json_digest([4] * UPDATES), "training freeze binding differs")
    device = gpu_gate()
    output = run / "training"
    output.mkdir()
    write_json(output / "binding.json", {"commit": rev, "freeze_sha256": file_sha(FREEZE), "arm": ARM, "max_updates": UPDATES,
        "downloads": 0, "official_images": 0, "gpu": torch.cuda.get_device_name(0), "initial_free_bytes": torch.cuda.mem_get_info()[0]})
    expected = {"initial_sha256": frozen["initial_state_sha256"], "trajectory": [
        (row["crop_order_sha256"], row["learning_rates_sha256"]) for row in frozen["exposure"]],
        "crop_exposure": [{k: row[k] for k in EXPOSURE if k != "crop_order_sha256"} for row in frozen["exposure"]]}
    print("S3+U1 started, one fresh 7,200-update run", flush=True)
    start = perf_counter()
    guard = Guard(UPDATES)
    outcome = fit(config, manifest, output / "model", device, guard=guard, expected=expected, loop_schedule=[4] * UPDATES)
    need((outcome["execution"], outcome["completed_epochs"], outcome["global_step"], guard.updates) ==
         ("completed", 40, UPDATES, UPDATES), "training update or epoch cap differs")
    write_json(output / "completed.json", {"successful_updates": UPDATES, "elapsed_seconds": perf_counter() - start})


def verify_training(run):
    frozen = read(FREEZE)
    output = run / "training"
    bound = read(output / "binding.json")
    folder = output / "model"
    native = read(folder / "run_manifest.json")
    history = read(folder / "history.json")
    need((run / "train.exit").read_text().strip() == "0" and bound["freeze_sha256"] == file_sha(FREEZE)
         and read(output / "completed.json")["successful_updates"] == UPDATES and native["execution"] == "completed"
         and native["continuous_time_schedule_sha256"] == frozen["schedule_sha256"] and bound["official_images"] == 0,
         "training did not finish within the frozen schedule")
    checkpoint = native["checkpoints"]["last.pt"]["sha256"]
    model, config, facts = load_case(folder, checkpoint)
    index = read(folder / "checkpoint_index.json")
    need(config == frozen["config"] and facts["training_commit"] == bound["commit"]
         and facts["initial_sha256"] == frozen["initial_state_sha256"]
         and len(index) == len(history) == 40 and index[-1]["sha256"] == checkpoint,
         "E40 EMA and run manifest do not bind")
    updates = []
    for i, row in enumerate(history, 1):
        series = np.asarray(row["independent_final_updates"])
        need(row["continuous_time"]["depths"] == [4] * 180 and row["amp_skipped_updates"] == 0
             and series.shape == (180, len(FINAL_UPDATE_FIELDS)) and np.isfinite(series).all()
             and row["image_metrics_sha256"] == file_sha(folder / "images" / f"{i:02}.json"),
             f"E{i}: observed depth, update or validation archive differs")
        for batch, (rate, values) in enumerate(zip(row["learning_rates"], series.tolist(), strict=True), 1):
            updates.append({"step": 180 * (i-1) + batch, "epoch": i, "batch": batch, "depth": 4,
                "learning_rate": rate, **dict(zip(FINAL_UPDATE_FIELDS, values, strict=True))})
    need(len(updates) == UPDATES and not torch.equal(model.blocks[0].attn.in_proj_weight,
                                                    model.final_block.attn.in_proj_weight),
         "missing updates or W4 did not become independent")
    late = observed_trajectory(folder, frozen["exposure"])
    fact = facts | {"epoch": 40, "ema_step": UPDATES, "internal_e36_40": late, "checkpoint": evidence_ref(folder / "last.pt"),
        "parameters": frozen["params"][ARM], **read(output / "completed.json"),
        "training_peak_allocated_bytes": max(row["peak_train_allocated_bytes"] for row in history),
        "training_peak_reserved_bytes": max(row["peak_train_reserved_bytes"] for row in history)}
    return model, config, fact, updates


def development(model, config, records, manifest, folder, endpoint, device):
    """One frozen post-training native pass over the historical internal cohort."""
    folder.mkdir()
    hits, counts = [], []
    with (folder / "predictions.jsonl").open("x") as index:
        for i, record in enumerate(records, 1):
            with load_rgb(record, manifest.parent) as image:
                need(image.size == (record.image_width, record.image_height), "dev image dimensions differ")
                predictions = predict_image(model, image, config, device, require_finite=True, export_identity=True)
            path = folder / f"{i:03}.npz"
            pts = np.asarray(record.points, dtype=float).reshape(-1, 2)
            np.savez_compressed(path, final_xy_score=predictions.candidates, final_owned=predictions.owned,
                final_ids=predictions.candidate_ids, tile_bounds=[t["image_xyxy"] for t in predictions.tiles], cleaned_gt=pts)
            metrics, = count_match_metrics(pts, predictions.count_candidates(), (.30,))
            counts.append(metrics["predicted"])
            hits.append(rank_metrics(pts, predictions))
            entry = {"image_id": record.image_id, "width": record.image_width, "height": record.image_height,
                "density_group": density_bin(density(record), BOUNDARIES), "file": path.name, **metrics, **evidence_ref(path)}
            index.write(json.dumps(entry) + "\n")
            index.flush()
    num_gt = sum(len(r.points) for r in records)
    result = count_metrics(counts, [len(r.points) for r in records])
    nap = pooled_point_nap(*zip(*hits, strict=True), num_gt)
    need(len(records) == 40 and num_gt == 4295
         and all(abs(result[k] - endpoint["count"][k]) <= 1e-12 for k in result)
         and abs(nap["nap"] - endpoint["nap_local_v1"]["nap"]) <= 1e-12, "sealed E40 development parity failed")
    write_json(folder / "results.json", {"images": 40, "gt": num_gt, **result, "local_nap": nap})


def archive(run):
    source = run / "training"
    target = DEST / "training"
    target.mkdir()
    for name in ("train.exit", "train.started_at", "train.ended_at"):
        copyfile(run / name, target / name)
    save_gzip(run / "train.log", target / "train.log.gz")
    for name in ("binding.json", "completed.json"):
        if (source / name).is_file():
            copyfile(source / name, target / name)
    folder = source / "model"
    if folder.is_dir():
        for name in ("run_manifest.json", "history.json", "checkpoint_index.json", "mismatched_epoch.json"):
            if (folder / name).is_file():
                save_gzip(folder / name, target / f"{name}.gz")
        if (folder / "images").is_dir():
            (target / "images").mkdir()
            for path in sorted((folder / "images").glob("*.json")):
                save_gzip(path, target / "images" / f"{path.name}.gz")
        for name in ("last.pt", "interrupted.pt"):
            if (folder / name).is_file():
                copyfile(folder / name, target / name)
    success = (run / "train.exit").read_text().strip() == "0"
    facts = {}
    if success:
        _, _, facts, updates = verify_training(run)
        need(evidence_ref(target / "last.pt") == facts["checkpoint"], "archived exact E40 checkpoint bytes differ")
        table(target / "updates.csv", updates)
        endpoint = facts["internal_e40"]
        (DEST / "training.md").write_text(
            "# LC-019A · Development training\n\n**COMPLETE**. One S3+U1 E40 EMA checkpoint, 7,200 successful updates.\n\n"
            f"Internal MAE {endpoint['count']['mae']:.6f}, RMSE {endpoint['count']['rmse']:.6f}, "
            f"Local nAP {endpoint['nap_local_v1']['nap']:.6f}.\n\n"
            "[Frozen exposure](freeze.json) · [Updates](training/updates.csv) · [Checkpoint and logs](training/evidence.json)\n",
            encoding="utf-8")
    else:
        (DEST / "training.md").write_text("# LC-019A · Development training\n\n**PARTIAL / STOP**. "
                                        "[Partial evidence](training/evidence.json)\n", encoding="utf-8")
    write_json(target / "evidence.json", {"status": "COMPLETE" if success else "PARTIAL / STOP", "model": facts,
        "run": str(run), "files": {p.relative_to(target).as_posix(): evidence_ref(p)
                                  for p in sorted(target.rglob("*")) if p.is_file()}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("freeze", "train", "archive"))
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--run", type=Path)
    parser.add_argument("--tests", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        preflight(args.manifest, args.tests)
    elif args.phase == "train":
        train(args.manifest, args.run)
    else:
        archive(args.run)
