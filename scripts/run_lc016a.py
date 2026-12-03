"""Freeze and execute the three supplemental LC-016A SHB development arms."""

import argparse
from pathlib import Path
import subprocess
from time import perf_counter

import torch
from PIL import Image

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, make_model, read_config, state_sha, write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from loopcrowd.manifest import read_manifest
from loopcrowd.model import pretrained_path
from scripts.prepare_lc007i import exposure
from scripts.prepare_lc014a import need
from scripts.run_lc014a import Guard
from scripts.run_lc015b import EXPOSURE, HISTORICAL, MANIFEST, WEIGHT, fixture_metrics, load_case, local_case, observed_trajectory, read
from loopcrowd.training import fit


ARMS = ("B", "C", "D")
A_CONFIG = Path("configs/lc009e_qp_lcu.json")
OLD = Path("reports/LC-009E/training_results")


def verify_a_ledger(records, checkpoint):
    source = local_case("M4") / "hqr_e40_ema"
    index = source / "images.jsonl"
    seal = read(source / "progress.json")
    need(evidence_ref(index) == evidence_ref(OLD / "e40_image_index.jsonl")
         and evidence_ref(source / "progress.json") == evidence_ref(OLD / "e40_seal.json")
         and seal["image_index"] == evidence_ref(index)
         and (seal["epoch"], seal["ema_step"], seal["status"], seal["policy"]) == (40, 7200, "complete", "ema")
         and seal["checkpoint"] == evidence_ref(checkpoint), "historical A native provenance differs")
    import json
    entries = [json.loads(line) for line in index.read_text().splitlines()]
    need(len(entries) == len(records) == 40, "historical A native cohort differs")
    for number, (entry, row) in enumerate(zip(entries, records, strict=True)):
        need((entry["image_id"], entry["gt"], entry["path"]) == (row.image_id, len(row.points), f"{number:02}.npz")
             and evidence_ref(source / entry["path"]) == {k: entry[k] for k in ("bytes", "sha256")},
             f"historical A native data failed integrity: {row.image_id}")
    return {"path": str(source), "seal": evidence_ref(source / "progress.json"), "index": evidence_ref(index)}


def verify_assets(manifest):
    need(file_sha(manifest) == MANIFEST and file_sha(pretrained_path()) == WEIGHT, "local manifest or weight hash differs")


def preflight(manifest, parity, revision, output):
    verify_assets(manifest)
    proof = read(parity)
    need(proof["base"] == proof["current"], "legacy synthetic evidence differs from PR #84")
    train = read_manifest(manifest, splits=("train",))
    val = read_manifest(manifest, splits=("val",))
    audit = read(Path("reports/LC-012A/data_audit.json"))
    need(([r.image_id for r in train], [r.image_id for r in val]) ==
         (audit["ordered_image_ids"]["train"], audit["ordered_image_ids"]["val"])
         and (len(train), len(val), sum(len(row.points) for row in val)) == (360, 40, 4295),
         "SHB development cohort differs")
    dev_assets = {}
    for record in (*train, *val):
        image = Path(record.image_path)
        annotation = image.parent.parent / "ground_truth" / f"GT_{image.stem}.mat"
        annotation_sha = file_sha(annotation)
        need(annotation_sha == audit["annotation_sha256"][record.image_id], f"annotation differs: {annotation}")
        with Image.open(image) as source:
            need(source.size == (record.image_width, record.image_height), f"native dimensions differ: {image}")
        dev_assets[record.image_id] = {"image_sha256": file_sha(image), "annotation_sha256": annotation_sha}
    historical = read(Path("reports/LC-015B/freeze.json"))
    a_model, a_config, a = load_case(local_case("M4"), HISTORICAL["M4"][2])
    need(a_config == read_config(A_CONFIG)
         and all(a[key] == historical["historical"]["M4"][key] for key in a), "historical A differs from LC-015B")
    trajectory = historical["trajectory"]
    a["internal_e36_40"] = observed_trajectory(local_case("M4"), trajectory)
    a["native"] = verify_a_ledger(val, Path(a["path"]))
    plans, initialized = {}, {}
    for arm in ("A", *ARMS):
        path = A_CONFIG if arm == "A" else Path(f"configs/lc016a_{arm.lower()}.json")
        config = read_config(path)
        desired = a_config.copy()
        if arm in "BD":
            desired["variant"] = "shared_4"
        if arm in "CD":
            desired.pop("hqr")
        need(config == desired and list(exposure(train, manifest.parent, config)) == trajectory,
             f"{arm}: recipe or planning trajectory differs")
        torch.manual_seed(42)
        model = make_model(config, initialize=True)
        initialized[arm] = model
        plans[arm] = {"config": config, "file": str(path), "sha256": file_sha(path),
                      "config_sha256": json_digest(config), "initial_sha256": state_sha(model),
                      "rng_sha256": json_digest(torch.get_rng_state().tolist()), **fixture_metrics(model.eval(), config)}
    need(plans["A"]["initial_sha256"] == a["initial_sha256"]
         and plans["A"]["initial_sha256"] == plans["B"]["initial_sha256"]
         and plans["C"]["initial_sha256"] == plans["D"]["initial_sha256"]
         and len({row["rng_sha256"] for row in plans.values()}) == 1, "initialization or RNG mismatch")
    first, dropped = (initialized[arm].state_dict() for arm in "AC")
    need(first.keys() - dropped.keys() == {"coordinate_update.weight", "coordinate_update.bias"},
         "HQR removal changed unrelated state keys")
    torch.testing.assert_close({key: first[key] for key in dropped}, dropped, atol=0, rtol=0)
    write_json(output, {"implementation_commit": revision, "torch": torch.__version__,
               "manifest_sha256": MANIFEST, "weight_sha256": WEIGHT, "order": list(ARMS),
               "steps_per_epoch": 180, "epochs": 40, "updates_per_arm": 7200, "plans": plans,
               "historical_a": a, "historical_u": historical["historical"]["U"]["internal_e40"],
               "historical_a_history_sha256": file_sha(local_case("M4") / "history.json"),
               "legacy_parity": proof["base"], "exposure": trajectory, "dev_assets": dev_assets,
               "ordered_validation": [row.image_id for row in val]})


def train(manifest, freeze_path, revision, output):
    frozen = read(freeze_path)
    verify_assets(manifest)
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    need(revision == git("rev-parse", "HEAD") and not git("status", "--porcelain")
         and git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision) == ""
         and torch.__version__ == frozen["torch"]
         and (frozen["order"], frozen["steps_per_epoch"], frozen["epochs"], frozen["updates_per_arm"])
         == (list(ARMS), 180, 40, 7200), "invalid execution freeze")
    jobs = {}
    for arm in ARMS:
        plan = frozen["plans"][arm]
        path = Path(plan["file"])
        config = read_config(path)
        need(file_sha(path) == plan["sha256"] and config == plan["config"]
             and json_digest(config) == plan["config_sha256"], f"{arm}: config differs")
        jobs[arm] = config
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported()
         and torch.cuda.mem_get_info()[0] >= 8 * 2**30, "GPU BF16/headroom gate failed")
    output.mkdir()
    started = perf_counter()
    write_json(output / "binding.json", {"revision": revision, "freeze_sha256": file_sha(freeze_path),
               "order": list(ARMS), "downloads": 0, "technical_review": "after training",
               "directive": "https://github.com/xinnan369/looped-transform/issues/85", "official_test_used": False})
    completed, exposure_rows = [], frozen["exposure"]
    for arm, config in jobs.items():
        begin = perf_counter()
        guard = Guard(7200)
        write_json(output / "progress.json", {"status": "running", "arm": arm, "completed": completed})
        print(f"LC-016A {arm} started", flush=True)
        try:
            outcome = fit(config, manifest, output / arm, torch.device("cuda:0"), guard=guard,
                expected={"initial_sha256": frozen["plans"][arm]["initial_sha256"],
                          "trajectory": [(row["crop_order_sha256"], row["learning_rates_sha256"]) for row in exposure_rows],
                          "crop_exposure": [{k: row[k] for k in EXPOSURE if k != "crop_order_sha256"} for row in exposure_rows]},
                capture_shb_factorial=True)
            need((outcome["execution"], outcome["completed_epochs"], outcome["global_step"], guard.updates)
                 == ("completed", 40, 7200, 7200), f"{arm}: frozen update budget did not complete")
        except Exception as error:
            write_json(output / "progress.json", {"status": "stopped", "arm": arm, "completed": completed,
                                                   "reason": str(error), "elapsed_seconds": perf_counter() - started})
            raise
        completed.append({"arm": arm, "elapsed_seconds": perf_counter() - begin})
        torch.cuda.empty_cache()
    write_json(output / "progress.json", {"status": "completed", "completed": completed,
                                           "elapsed_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("cpu", "gpu"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--freeze", type=Path, required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--parity", type=Path)
    a = parser.parse_args()
    torch.set_num_threads(2)
    if a.phase == "cpu":
        need(a.parity is not None and not a.freeze.exists(), "CPU preflight requires parity evidence and a new freeze file")
        preflight(a.manifest, a.parity, a.revision, a.freeze)
    else:
        need(a.output is not None, "GPU execution requires a fresh output directory")
        train(a.manifest, a.freeze, a.revision, a.output)
