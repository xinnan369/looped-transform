"""Freeze, train and seal the two LC-017A SHB development arms."""

import argparse
from collections import Counter
from pathlib import Path
from shutil import copyfile
import subprocess
from time import perf_counter

import numpy as np
import torch
from torch import nn

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, make_model, read_config, seed_all, state_sha, write_json
from loopcrowd.grouped_validation import grouped_validation
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.training import fit
from scripts.archive_lc014a import save_gzip, table
from scripts.lc017a_schedule import SAMPLER_SEED, UPDATES, schedules
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc014a import Guard
from scripts.run_lc015b import EXPOSURE, HISTORICAL, MANIFEST, load_case, observed_trajectory, read
from scripts.run_lc016a import A_CONFIG, verify_assets
from scripts.run_lc016a_official import git


DEST = Path("reports/LC-017A")
BASE = "4b62141ba5d4f52bb8b59178be15c4b95d962e29"
ARMS = ("F", "V")
PHASE_DIR = "training"


def gpu_gate():
    pids = subprocess.check_output(["/usr/lib/wsl/lib/nvidia-smi", "--query-compute-apps=pid",
                                    "--format=csv,noheader"], text=True).strip()
    need(not pids and torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
         and torch.cuda.mem_get_info()[0] >= 8 * 2**30 and "3090" in torch.cuda.get_device_name(0),
         f"RTX3090 compute idle/BF16/headroom gate failed: {pids}")
    return torch.device("cuda:0")


def case_config():
    return read_config(A_CONFIG) | {"continuous_time": True}


def dev_assets(manifest):
    verify_assets(manifest)
    a = read(Path("reports/LC-016A/freeze.json"))
    train, val = (read_manifest(manifest, splits=(split,)) for split in ("train", "val"))
    need((len(train), len(val), sum(len(r.points) for r in val)) == (360, 40, 4295)
         and [r.image_id for r in val] == a["ordered_validation"], "SHB development cohort differs")
    for record in (*train, *val):
        image = Path(record.image_path)
        annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        need(a["dev_assets"][record.image_id] == {"image_sha256": file_sha(image),
             "annotation_sha256": file_sha(annotation)}, f"development asset bytes changed: {record.image_id}")
    return train, val, a


def parity(model):
    with torch.inference_mode():
        x = torch.linspace(-1, 1, 3 * 64**2).reshape(1, 3, 64, 64)
        for depth in (2, 3, 4):
            final = model(x, loop_count=depth)
            staged = model.forward_depth_stages(x, diagnostic=True, loop_count=depth)
            torch.testing.assert_close(final, staged["final"], atol=0, rtol=0)
            need(len(staged) == depth, "unexpected readout count")


def costs(model):
    tile = torch.zeros(1, 3, 512, 512)
    return {str(k): {"final_only": forward_costs(model, tile, loop_count=k),
                    "midpoint_final": forward_costs(model, tile, depth_midpoint=True, loop_count=k),
                    "all_stage_readouts": forward_costs(model, tile, depth_staged=True, loop_count=k)}
            for k in (2, 3, 4)}


def preflight(manifest, output, proof_path):
    commit = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", BASE, commit)
    need(not git("status", "--porcelain"), "preflight requires a clean implementation checkout")
    proof = read(proof_path)
    need(proof["base"] == proof["current"], "legacy paths differ from reviewed PR #87")
    train, val, a = dev_assets(manifest)
    incumbent, config = read_config(A_CONFIG), case_config()
    trajectory = list(exposure(train, manifest.parent, config))
    need(trajectory == a["exposure"], "historical A crop/GT/LR exposure differs")
    seed_all(42)
    legacy = make_model(incumbent, initialize=True).eval()
    expected_rng = torch.get_rng_state()
    seed_all(42)
    fixed = make_model(config, initialize=True).eval()
    need(torch.equal(expected_rng, torch.get_rng_state()), "time-gate initialization moved the global RNG")
    seed_all(42)
    variable = make_model(config, initialize=True).eval()
    frozen_state = state_sha(fixed)
    need(state_sha(legacy) == a["historical_a"]["initial_sha256"] and state_sha(variable) == frozen_state,
         "historical A or F/V initialization differs")
    torch.testing.assert_close(legacy.state_dict(), {name: fixed.state_dict()[name] for name in legacy.state_dict()},
                               atol=0, rtol=0)
    parity(fixed)
    parameter_count = sum(v.numel() for v in fixed.parameters())
    need(parameter_count == sum(v.numel() for v in legacy.parameters()) + 39552, "unexpected time-gate size")
    depths = schedules()
    write_json(output, {"task": "LC-017A SHB development", "issue": 88, "implementation_commit": commit,
        "reviewed_base": BASE, "torch": torch.__version__, "numpy": np.__version__, "config": config,
        "config_sha256": json_digest(config), "initial_state_sha256": frozen_state, "a_initial_state_sha256": state_sha(legacy),
        "manifest_sha256": MANIFEST, "asset_binding": evidence_ref(Path("reports/LC-016A/freeze.json")),
        "sample_exposure": trajectory, "val_order": [r.image_id for r in val], "legacy_parity": proof["base"],
        "parameters": parameter_count, "flops_per_native_512": costs(fixed),
        "sampler": {"method": "NumPy Generator PCG64 float64 U; rint(2 + 2*sqrt(U)), inverse CDF Beta(2,1)",
                    "seed": SAMPLER_SEED, "theoretical_probabilities": {"2": .0625, "3": .5, "4": .4375}},
        "plans": {arm: {"depths": values, "sha256": json_digest(values), "total_block_calls": sum(values),
                        "epoch_histograms": [dict(Counter(values[i:i+180])) for i in range(0, UPDATES, 180)]}
                  for arm, values in depths.items()},
        "order": list(ARMS), "updates_per_arm": UPDATES, "downloads": 0, "official_test_used": False})


def train(manifest, frozen_path, run):
    frozen = read(frozen_path)
    rev = git("rev-parse", "HEAD")
    git("merge-base", "--is-ancestor", frozen["implementation_commit"], rev)
    need(not git("status", "--porcelain") and torch.__version__ == frozen["torch"] and np.__version__ == frozen["numpy"]
         and frozen["order"] == list(ARMS) and frozen["config"] == case_config()
         and all(frozen["plans"][arm]["depths"] == values
                 and frozen["plans"][arm]["sha256"] == json_digest(values) for arm, values in schedules().items()),
         "frozen execution checkout, config, or schedule differs")
    _, val, _ = dev_assets(manifest)
    device = gpu_gate()
    output = run / PHASE_DIR
    output.mkdir()
    write_json(output / "binding.json", {"revision": rev, "freeze_sha256": file_sha(frozen_path),
        "order": list(ARMS), "optimizer_updates_max": 2 * UPDATES, "official_test_used": False,
        "downloads": 0, "gpu": torch.cuda.get_device_name(0), "free_bytes_at_start": torch.cuda.mem_get_info()[0]})
    expected = {"initial_sha256": frozen["initial_state_sha256"], "trajectory": [
        (row["crop_order_sha256"], row["learning_rates_sha256"]) for row in frozen["sample_exposure"]],
        "crop_exposure": [{k: row[k] for k in EXPOSURE if k != "crop_order_sha256"} for row in frozen["sample_exposure"]]}
    completed = []
    for arm in ARMS:
        guard = Guard(UPDATES)
        start = perf_counter()
        write_json(output / "progress.json", {"status": "running", "arm": arm, "completed": completed})
        print(f"LC-017A {arm} started, {UPDATES} frozen optimizer updates", flush=True)
        result = fit(frozen["config"], manifest, output / arm, device, guard=guard, expected=expected,
                     loop_schedule=frozen["plans"][arm]["depths"])
        need((result["execution"], result["completed_epochs"], result["global_step"], guard.updates)
             == ("completed", 40, UPDATES, UPDATES), f"{arm}: frozen update count differs")
        completed.append({"arm": arm, "seconds": perf_counter() - start})
        torch.cuda.empty_cache()
    case = output / "V"
    model, config, _ = load_case(case, read(case / "run_manifest.json")["checkpoints"]["last.pt"]["sha256"])
    model.to(device)
    boundaries = read(case / "run_manifest.json")["ema"]["density_tertiles"]
    need([r.image_id for r in val] == frozen["val_order"], "secondary development cohort differs")
    for depth in (2, 3):
        metrics, rows = grouped_validation(model, val, manifest.parent, config, device, staged=True,
            boundaries=boundaries, check=lambda: None, depth_diagnostic=False, loop_count=depth)
        write_json(output / f"V{depth}_development.json", {"depth": depth, "images": len(val), "metrics": metrics})
        table(output / f"V{depth}_development_per_image.csv", rows)
    write_json(output / "progress.json", {"status": "completed", "completed": completed})


def verify_training(run, frozen_path):
    frozen = read(frozen_path)
    output = run / PHASE_DIR
    binding = read(output / "binding.json")
    need((run / "train.exit.status").read_text().strip() == "0"
         and read(output / "progress.json")["status"] == "completed"
         and binding["freeze_sha256"] == file_sha(frozen_path)
         and binding["official_test_used"] is False, "training is partial or freeze differs")
    for arm in ARMS:
        case = output / arm
        native = read(case / "run_manifest.json")
        history = read(case / "history.json")
        ref = native["checkpoints"]["last.pt"]["sha256"]
        index = read(case / "checkpoint_index.json")
        need(len(index) == len(history) == 40 and index[-1]["sha256"] == ref
             and native["execution"] == "completed"
             and native["continuous_time_schedule_sha256"] == frozen["plans"][arm]["sha256"],
             f"{arm}: incomplete training checkpoint binding")
        model, config, facts = load_case(case, ref)
        need(config == frozen["config"] and facts["training_commit"] == binding["revision"]
             and facts["initial_sha256"] == frozen["initial_state_sha256"], f"{arm}: model provenance differs")
        seen = []
        for epoch, row in enumerate(history, 1):
            recorded = row["continuous_time"]
            depths = recorded["depths"]
            need(recorded["sha256"] == json_digest(depths) and recorded["histogram"] == {str(
                 k): depths.count(k) for k in (2, 3, 4)}
                 and recorded["block_calls"] == sum(depths)
                 and row["amp_skipped_updates"] == 0
                 and row["image_metrics_sha256"] == file_sha(case / "images" / f"{epoch:02}.json"),
                 f"{arm}: E{epoch} executed schedule or archive differs")
            seen.extend(depths)
        need(seen == frozen["plans"][arm]["depths"], f"{arm}: actual depth trace differs")
        late = observed_trajectory(case, frozen["sample_exposure"])
        e40 = facts["internal_e40"]
        yield arm, model, config, facts | {"internal_e36_40": late, "parameters": frozen["parameters"],
            "checkpoint": evidence_ref(case / "last.pt"), "epochs": 40, "ema_step": UPDATES,
            "actual_training_block_calls": sum(seen),
            "e40": {"mae": e40["count"]["mae"], "rmse": e40["count"]["rmse"], "local_nap": e40["nap_local_v1"]["nap"]}}


def archive(run, frozen_path):
    source = run / PHASE_DIR
    output = DEST / PHASE_DIR
    output.mkdir()
    for name in ("train.exit.status", "train.started_at.txt", "train.ended_at.txt"):
        copyfile(run / name, output / name)
    save_gzip(run / "train.log", output / "train.log.gz")
    for name in ("binding.json", "progress.json", "V2_development.json", "V3_development.json",
                 "V2_development_per_image.csv", "V3_development_per_image.csv"):
        if (source / name).is_file():
            copyfile(source / name, output / name)
    for arm in ARMS:
        folder = source / arm
        if not folder.is_dir():
            continue
        out = output / arm
        out.mkdir()
        for name in ("run_manifest.json", "checkpoint_index.json", "history.json", "mismatched_epoch.json"):
            if (folder / name).is_file():
                save_gzip(folder / name, out / f"{name}.gz")
        write_json(out / "checkpoint_hashes.json", {p.name: evidence_ref(p) for p in sorted(folder.glob("*.pt"))})
        if (folder / "images").is_dir():
            (out / "images").mkdir()
            for file in sorted((folder / "images").glob("*.json")):
                save_gzip(file, out / "images" / f"{file.name}.gz")
    success = (run / "train.exit.status").read_text().strip() == "0"
    models = {a: model for a, _, _, model in verify_training(run, frozen_path)} if success else {}
    write_json(output / "evidence.json", {"status": "COMPLETE" if success else "PARTIAL / STOP",
        "run": str(run), "models": models, "files": {p.relative_to(output).as_posix(): evidence_ref(p)
                 for p in sorted(output.rglob("*")) if p.is_file()}})
    if success:
        lines = ["# LC-017A development results", "", "**COMPLETE**. Both E40 EMA endpoints at 7,200 updates.",
            "", "| Arm | E40 K4 MAE | RMSE | Local nAP | Actual training block calls |",
            "|---|---:|---:|---:|---:|"]
        for arm, result in models.items():
            m = result["e40"]
            lines.append(f"| {arm} | {m['mae']:.5f} | {m['rmse']:.5f} | {m['local_nap']:.6f} | {result['actual_training_block_calls']} |")
        lines.extend(["", "F and V have matched updates and exposure with different training compute. The official batch is separate.",
            "", "[E36–40 and checkpoint hashes](training/evidence.json) · [V K2](training/V2_development.json) · "
                "[V K3](training/V3_development.json) · [Training freeze](freeze.json)"])
        (DEST / "training.md").write_text("\n".join(lines) + "\n")
    else:
        (DEST / "training.md").write_text("# LC-017A development results\n\n**PARTIAL / STOP**. [Training evidence](training/evidence.json)\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("freeze", "train", "archive"))
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--freeze", type=Path, default=DEST / "freeze.json")
    p.add_argument("--proof", type=Path)
    p.add_argument("--run", type=Path)
    args = p.parse_args()
    torch.set_num_threads(2)
    if args.phase == "freeze":
        preflight(args.manifest, args.freeze, args.proof)
    elif args.phase == "train":
        train(args.manifest, args.freeze, args.run)
    else:
        archive(args.run, args.freeze)
