"""Execute only the frozen, independently seeded four-arm SHA development screen."""

import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, read_config, write_json
from loopcrowd.model import pretrained_path
from loopcrowd.training import fit
from scripts.prepare_lc014a import ARMS, EXPOSURE, MANIFEST, WEIGHT, need


class Guard:
    def __init__(self, cap):
        self.cap, self.updates = cap, 0

    def check(self, operation=None):
        if operation == "train_batch" and self.updates >= self.cap:
            raise RuntimeError("frozen update limit reached")

    def record_update(self):
        self.check("train_batch")
        self.updates += 1

    @contextmanager
    def phase(self, name):
        yield


def plans(frozen, manifest):
    need(frozen["order"] == list(ARMS) and frozen["updates_per_arm"] == 5400
         and len(frozen["exposure"]) == len(frozen["augmentation"]) == 40
         and file_sha(manifest) == frozen["manifest_sha256"] == MANIFEST
         and file_sha(pretrained_path()) == frozen["pretrained_sha256"] == WEIGHT
         and torch.__version__ == frozen["torch"], "invalid frozen data, assets, or sequence")
    for arm in ARMS:
        recipe = frozen["arm"][arm]
        path = Path(f"configs/lc014a_{arm.lower()}.json")
        config = read_config(path)
        need(file_sha(path) == recipe["file_sha256"] and json_digest(config) == recipe["config_sha256"]
             and config == recipe["config"]
             and (config["seed"], config["batch_size"], config["epochs"], config["precision"]) == (43, 2, 40, "bf16")
             and bool(config.get("photometric")) == (arm in "CD"), f"{arm}: frozen config mismatch")
        yield arm, config, {"initial_sha256": recipe["initial_sha256"], "trajectory": [
            (row["crop_order_sha256"], row["learning_rates_sha256"]) for row in frozen["exposure"]],
            "crop_exposure": [{key: row[key] for key in EXPOSURE} | (aug if arm in "CD" else {})
                              for row, aug in zip(frozen["exposure"], frozen["augmentation"], strict=True)]}


def run(freeze_file, manifest, output, revision, *, cpu_check=False):
    frozen = json.loads(freeze_file.read_text())
    jobs = list(plans(frozen, manifest))
    if cpu_check:
        print("Verified 4 ordered curricula, 160 epoch bindings, SHA manifest, weights and runtime.", flush=True)
        return
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    need(revision == git("rev-parse", "HEAD") and not git("status", "--porcelain"), "execution checkout differs")
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "one BF16-capable GPU required")
    free, total = torch.cuda.mem_get_info()
    need(free >= 8 * 2**30, "insufficient free GPU memory for frozen batch-2 screen")
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    write_json(output / "binding.json", {"commit": revision, "freeze_sha256": file_sha(freeze_file),
               "directive": "https://github.com/xinnan369/looped-transform/issues/78#issuecomment-7350942233",
               "review_after_training": True, "downloads": 0, "gpu_free_at_start": free, "gpu_total": total})
    completed = []
    for arm, config, expected in jobs:
        guard = Guard(5400)
        arm_started = perf_counter()
        write_json(output / "progress.json", {"status": "running", "arm": arm, "completed": completed})
        print(f"LC-014A {arm} started", flush=True)
        try:
            result = fit(config, manifest, output / arm, torch.device("cuda:0"), guard=guard,
                         expected=expected, capture_sha_development=True)
            need((result["execution"], result["completed_epochs"], result["global_step"], guard.updates)
                 == ("completed", 40, 5400, 5400), f"{arm} did not reach frozen endpoint")
        except Exception as error:
            write_json(output / "progress.json", {"status": "stopped", "arm": arm, "completed": completed,
                                                   "error": str(error), "elapsed_seconds": perf_counter() - started})
            raise
        completed.append({"arm": arm, "elapsed_seconds": perf_counter() - arm_started})
        torch.cuda.empty_cache()
    write_json(output / "progress.json", {"status": "completed", "completed": completed,
                                           "elapsed_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=Path("reports/LC-014A/freeze.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if not args.cpu_check and (args.output is None or not args.revision):
        parser.error("training requires --output and --revision")
    run(args.freeze, args.manifest, args.output, args.revision, cpu_check=args.cpu_check)
