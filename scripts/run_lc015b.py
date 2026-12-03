"""Bind LC-015B history, train only missing M0 and run the frozen SHB sweeps."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np
import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, make_model, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.model import pretrained_path
from loopcrowd.targets import point_targets
from loopcrowd.training import fit, supervised_point_loss
from scripts.eval_lc012a_loopcrowd import evaluate_models, test_records
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.profile import forward_costs
from scripts.run_lc007h_e40 import reconstruct
from scripts.run_lc014a import Guard


MANIFEST = "de60892266c08bce96a3ea07e884c86eec8d05e0a9d31c0949bcff9e925fe482"
WEIGHT = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
FRESH_VIEWS = ("M0", "M1", "M2", "M3")
ALL = (*FRESH_VIEWS, "M4", "U")
E40 = {"epoch": 40, "ema_step": 7200}
REUSED = {"M4": "QP-LCU", "U": "U768"}
REUSE_ROOT = Path("/home/xinnan/loopcrowd-lc012a-official.TY6LTU/results")
ARCHIVED_REUSE = Path("reports/LC-012A/official_test")
EXPOSURE = ("crop_order_sha256", "image_order_sha256", "valid_crop_pixels", "sampled_gt",
            "overflow_gt", "positive_slots", "negative_slots")
HISTORICAL = {
    "M1": ("loopcrowd-lc007i-run-20261128", "S4-shift-768",
           "a8e5b0f0ba43014f4d19b189718cfb5d1c449eed488cde043fdcb5fe562a973f", {}),
    "M2": ("loopcrowd-lc007l-run-20261129", "S4-shift-768-LN",
           "b291e0e7c7ae38c7a28ba8da86ebfc65502cda3386fc1d5d0300931e42f4b600", {"loop_norm": True}),
    "M3": ("loopcrowd-lc009a-run.50ibIf", "S4-shift-768-LN-HQR",
           "ef93a0b0d0ae69000b3fe0e79dad59d09235f82189742e2f3a3ebeba4ba5619e", {"loop_norm": True, "hqr": True}),
    "M4": ("loopcrowd-lc009e-run.eGtire", "S4-shift-768-LN-HQR-QP-LCU",
           "236a6f71a920f3076e8ebaf49a18eb8b434cf9172cc49277df82f57e2e0f45a6",
           {"loop_norm": True, "hqr": True, "qp_lcu": True}),
    "U": ("loopcrowd-lc007k-run-20261128", "U4-shift-768",
          "aeb8771f1de6b8178e9217c3e427c968d698e583780db9aee7bee8f6292575f8", {"variant": "shifted_unshared_4"}),
}


def read(path):
    return json.loads(path.read_text())


def local_case(name):
    root, arm, _, _ = HISTORICAL[name]
    return Path.home() / root / "result/run/train/42" / arm


def fixture_metrics(model, config):
    size = 64
    x = torch.linspace(-1, 1, 3 * size**2).reshape(1, 3, size, size)
    with torch.inference_mode():
        a = model(x)
        b = model.forward_depth_stages(x, diagnostic=True)["final"]
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    tile = torch.zeros((1, 3, 512, 512))
    return {"parameters": sum(p.numel() for p in model.parameters()),
            "dense_final_only": forward_costs(model, tile)["dense_flops"],
            "dense_four_readout": forward_costs(model, tile, depth_staged=True)["dense_flops"]}


def load_case(folder, checkpoint_sha):
    manifest_path = folder / "run_manifest.json"
    run = read(manifest_path)
    path = folder / "last.pt"
    config = run["config"]
    need(run["data"]["sha256"] == MANIFEST and json_digest(config) == run["config_sha256"]
         and run["completed_epochs"] == 40 and run["global_step"] == 7200
         and run["checkpoints"]["last.pt"]["sha256"] == checkpoint_sha
         and run["weight_initialization"]["sha256"] == WEIGHT,
         f"{folder}: incompatible manifest, checkpoint or weight binding")
    model, endpoint = reconstruct({"path": str(path), "sha256": checkpoint_sha, "bytes": path.stat().st_size,
                                  "config_sha256": run["config_sha256"], **E40},
                                  config, MANIFEST, run["git_commit"], E40)
    return model, config, {"path": str(path), "checkpoint_sha256": checkpoint_sha,
                          "run_manifest_sha256": file_sha(manifest_path), "config_sha256": run["config_sha256"],
                          "model_state_sha256": state_sha(model), "initial_sha256": run["initial_state_sha256"],
                          "training_commit": run["git_commit"], "internal_e40": endpoint["final"]}


def observed_trajectory(folder, expected):
    history = read(folder / "history.json")
    need(len(history) == len(expected) == 40, f"{folder}: E40 trajectory incomplete")
    for epoch, (observed, desired) in enumerate(zip(history, expected, strict=True), 1):
        need((observed["epoch"], observed["global_step"], observed["optimizer_updates"], observed["ema_step"])
             == (epoch, epoch * 180, 180, epoch * 180)
             and all(observed[key] == desired[key] for key in EXPOSURE)
             and json_digest(observed["learning_rates"]) == desired["learning_rates_sha256"],
             f"{folder}: historical trajectory differs at E{epoch}")
    return {key: float(np.mean([row["ema_validation"]["final"]["count"][key] for row in history[-5:]]))
            for key in ("mae", "rmse")} | {"local_nap": float(np.mean([
                row["ema_validation"]["final"]["nap_local_v1"]["nap"] for row in history[-5:]]))}


def verify_reuse(cohort):
    execution = read(REUSE_ROOT / "execution.json")
    need(execution["commit"] == "b6d7dce22ed4088d853a0992595df1f28bd6d263"
         and evidence_ref(REUSE_ROOT / "execution.json") == evidence_ref(ARCHIVED_REUSE / "execution.json"),
         "LC-012A execution evidence differs")
    prior_freeze = REUSE_ROOT / "cpu_preflight.json"
    need(evidence_ref(prior_freeze) == evidence_ref(ARCHIVED_REUSE / "cpu_preflight.json"),
         "LC-012A pretrained checkpoint registry differs")
    prior_models = read(prior_freeze)
    result = {}
    for name, label in REUSED.items():
        local = REUSE_ROOT / label
        archived = ARCHIVED_REUSE / label
        path = local / "predictions.jsonl"
        need(evidence_ref(path) == evidence_ref(archived / "predictions.jsonl"), f"{label}: index differs")
        entries = [json.loads(line) for line in path.read_text().splitlines()]
        need(len(entries) == len(cohort) == 316, f"{label}: incomplete native test ledger")
        for i, (entry, (record, _)) in enumerate(zip(entries, cohort, strict=True), 1):
            need(entry["image_id"] == record.image_id and entry["file"] == f"{i:03}.npz"
                 and evidence_ref(local / entry["file"]) == {k: entry[k] for k in ("sha256", "bytes")},
                 f"{label}: sealed prediction differs for {record.image_id}")
        need(prior_models[label]["checkpoint_sha256"] == HISTORICAL[name][2], f"{label}: sealed checkpoint differs")
        result[name] = {"path": str(local), "index_sha256": file_sha(path), "images": len(entries),
                        "ema_model_state_sha256": prior_models[label]["ema_model_state_sha256"]}
    return result


def search_m0(reference):
    """Search native historical run manifests without reading model tensors."""
    candidates, exclusions = [], []
    for root in sorted(Path.home().glob("loopcrowd-*")):
        for case in sorted(root.glob("result/run/train/42/*/run_manifest.json")) + sorted(
                root.glob("run/train/42/*/run_manifest.json")):
            row = read(case)
            config = row.get("config", {})
            if config.get("variant") != "shared_4":
                continue
            if (config, row.get("data", {}).get("sha256"), row.get("completed_epochs"), row.get("global_step")) == (
                reference, MANIFEST, 40, 7200
            ) and (case.parent / "last.pt").is_file():
                candidates.append((case.parent, row["checkpoints"]["last.pt"]["sha256"]))
            else:
                exclusions.append({"manifest": str(case), "train_crop_size": config.get("train_crop_size", config.get("tile_size")),
                                   "epochs": row.get("completed_epochs")})
    need(len(candidates) <= 1, "multiple compatible M0 histories require a frozen choice")
    return candidates[0] if candidates else None, exclusions


def cpu(manifest, destination, commit):
    need(file_sha(manifest) == MANIFEST and file_sha(pretrained_path()) == WEIGHT, "local asset hash differs")
    train = read_manifest(manifest, splits=("train",))
    val = read_manifest(manifest, splits=("val",))
    need((len(train), len(val)) == (360, 40) and sum(len(row.points) for row in val) == 4295, "development split differs")
    base = read(local_case("M1") / "run_manifest.json")["config"]
    need((base["seed"], base["batch_size"], base["train_crop_size"], base["epochs"], base["precision"],
          base["tile_size"], base["tile_overlap"], base["count_threshold"], base["localization_min_score"])
         == (42, 2, 768, 40, "bf16", 512, 128, .30, .05), "historical base differs")
    expected = list(exposure(train, manifest.parent, base))
    historical, initial = {}, {}
    for name, (_, _, checkpoint, changes) in HISTORICAL.items():
        folder = local_case(name)
        model, config, facts = load_case(folder, checkpoint)
        need(config == base | changes, f"{name}: resolved configuration differs")
        torch.manual_seed(42)
        init = make_model(config, initialize=True)
        need(state_sha(init) == facts["initial_sha256"], f"{name}: historical initial state differs")
        initial[name] = state_sha(init, prefixes=("p2.", "p3.", "project.", "fuse.", "point_"))
        historical[name] = facts | fixture_metrics(model, config) | {"internal_e36_40": observed_trajectory(folder, expected)}
    need(len(set(initial.values())) == 1, f"common historical tensors differ: {initial}")
    m0_config = base | {"variant": "shared_4"}
    torch.manual_seed(42)
    m0 = make_model(m0_config, initialize=True)
    m0_initial = state_sha(m0)
    need(m0_initial == historical["M1"]["initial_sha256"], "M0→M1 must change shifting only")
    xs = torch.zeros((2, 3, 64, 64))
    target = {key: torch.stack([value, value]) for key, value in point_targets([[17., 14.]], 64, 64).items()}
    loss = supervised_point_loss(m0, xs, target, m0_config)
    loss.backward()
    need(torch.isfinite(loss).item() and all(p.grad is None or torch.isfinite(p.grad).all().item() for p in m0.parameters()),
         "nonfinite synthetic M0 backward")
    existing, excluded = search_m0(m0_config)
    if existing:
        model, config, facts = load_case(*existing)
        need(config == m0_config, "historical M0 config differs")
        historical["M0"] = facts | fixture_metrics(model, config) | {"internal_e36_40": observed_trajectory(existing[0], expected)}
    cohort = test_records(manifest)
    image_hashes = {record.image_id: file_sha(Path(record.image_path)) for record, _ in cohort}
    reused = verify_reuse(cohort)
    need(all(reused[name]["ema_model_state_sha256"] == historical[name]["model_state_sha256"] for name in REUSED),
         "historical EMA model differs from the source of the sealed predictions")
    write_json(destination, {"implementation_commit": commit, "torch": torch.__version__,
               "manifest_sha256": MANIFEST, "pretrained_sha256": WEIGHT, "historical": historical,
               "historical_shared_initialization": initial, "m0_config": m0_config,
               "m0_initial_sha256": m0_initial,
               "m0_compute": fixture_metrics(m0.eval(), m0_config), "m0_train_required": not bool(existing),
               "m0_local_scan_excluded": excluded, "trajectory": expected, "test_image_sha256": image_hashes,
               "official_test_order": [record.image_id for record, _ in cohort],
               "reused": reused, "max_new_test_images": 1264})


def execute(manifest, frozen, output, revision):
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    need(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain")
         and git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision) == ""
         and file_sha(manifest) == MANIFEST and file_sha(pretrained_path()) == WEIGHT
         and torch.__version__ == frozen["torch"], "execution checkout or assets differ")
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
         and torch.cuda.mem_get_info()[0] >= 8 * 2**30, "GPU BF16/headroom gate failed")
    output.mkdir()
    start = perf_counter()
    facts = dict(frozen["historical"])
    if frozen["m0_train_required"]:
        guard = Guard(7200)
        write_json(output / "progress.json", {"stage": "M0_SHB_TRAIN", "planned_updates": 7200})
        trajectory = frozen["trajectory"]
        outcome = fit(frozen["m0_config"], manifest, output / "M0_train", torch.device("cuda:0"), guard=guard,
                      expected={"initial_sha256": frozen["m0_initial_sha256"],
                                "trajectory": [(row["crop_order_sha256"], row["learning_rates_sha256"]) for row in trajectory],
                                "crop_exposure": [{k: row[k] for k in EXPOSURE if k != "crop_order_sha256"} for row in trajectory]},
                      capture_shb_ablation=True)
        need((outcome["execution"], outcome["global_step"], guard.updates) == ("completed", 7200, 7200),
             "M0 did not complete frozen updates")
        _, _, entry = load_case(output / "M0_train", outcome["checkpoints"]["last.pt"]["sha256"])
        facts["M0"] = entry | frozen["m0_compute"] | {
            "internal_e36_40": observed_trajectory(output / "M0_train", trajectory)}
    else:
        need("M0" in facts, "historical M0 not bound")
    cohort = test_records(manifest)
    need([r.image_id for r, _ in cohort] == frozen["official_test_order"]
         and all(file_sha(Path(r.image_path)) == frozen["test_image_sha256"][r.image_id] for r, _ in cohort)
         and verify_reuse(cohort) == frozen["reused"], "official cohort or sealed previous outputs differ")
    registry = {}
    for name in FRESH_VIEWS:
        entry = facts[name]
        model, config, now = load_case(Path(entry["path"]).parent, entry["checkpoint_sha256"])
        need(all(entry[key] == value for key, value in now.items()), f"{name}: pre-forward registry mismatch")
        registry[name] = model, config
    official = output / "official"
    official.mkdir()
    write_json(output / "official_binding.json", {"revision": revision, "models": facts, "reuse": frozen["reused"],
               "new_order": list(FRESH_VIEWS), "new_image_cap": frozen["max_new_test_images"],
               "m0_training_updates": 7200 if frozen["m0_train_required"] else 0})
    write_json(output / "progress.json", {"stage": "SHB_OFFICIAL_FIXED_SWEEPS"})
    torch.cuda.empty_cache()
    evaluate_models(official, manifest, revision, registry, cohort)
    write_json(output / "progress.json", {"stage": "COMPLETE", "elapsed_seconds": perf_counter() - start,
                                          "new_sweeps": list(FRESH_VIEWS), "new_images": 1264})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("cpu", "gpu"))
    p.add_argument("--manifest", required=True, type=Path)
    p.add_argument("--freeze", required=True, type=Path)
    p.add_argument("--revision", required=True)
    p.add_argument("--output", type=Path)
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.phase == "cpu":
        need(not a.freeze.exists(), "CPU freeze destination must be new")
        cpu(a.manifest, a.freeze, a.revision)
    elif a.output is None:
        p.error("GPU phase requires a fresh --output directory")
    else:
        execute(a.manifest, read(a.freeze), a.output, a.revision)
