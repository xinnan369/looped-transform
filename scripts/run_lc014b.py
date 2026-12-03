"""Execute only the frozen LC-014B S then U training pair."""

import argparse
import json
from pathlib import Path
import subprocess
from time import perf_counter

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, read_config, write_json
from loopcrowd.model import pretrained_path
from loopcrowd.scale_diversity import POLICY
from loopcrowd.training import fit
from scripts.prepare_lc014a import MANIFEST, WEIGHT, need
from scripts.prepare_lc014b import ARMS, EXPOSURE
from scripts.run_lc014a import Guard


def plans(frozen, manifest):
    need(frozen["order"] == list(ARMS) and frozen["epoch_updates"] == 135
         and frozen["updates_per_arm"] == 5400 and len(frozen["exposure"]) == 40
         and file_sha(manifest) == frozen["manifest_sha256"] == MANIFEST
         and file_sha(pretrained_path()) == frozen["weight_sha256"] == WEIGHT
         and torch.__version__ == frozen["torch"], "invalid paired freeze or local assets")
    for arm in ARMS:
        recipe = frozen["plans"][arm]
        config_path = Path(f"configs/lc014b_{arm.lower()}.json")
        config = read_config(config_path)
        need(file_sha(config_path) == recipe["file_sha256"] and json_digest(config) == recipe["config_sha256"]
             and (config["seed"], config["batch_size"], config["epochs"], config["precision"], config["scale_diversity"])
             == (43, 2, 40, "bf16", POLICY), f"{arm}: frozen execution recipe differs")
        trajectory = frozen["exposure"]
        yield arm, config, {"initial_sha256": recipe["initial_sha256"],
            "trajectory": [(row["crop_order_sha256"], row["learning_rates_sha256"]) for row in trajectory],
            "crop_exposure": [{key: row[key] for key in EXPOSURE} for row in trajectory]}


def run(freeze_file, manifest, output, revision, *, cpu_check=False):
    frozen = json.loads(freeze_file.read_text())
    jobs = list(plans(frozen, manifest))
    if cpu_check:
        print("Verified SHA assets, 2 configurations and 80 epoch bindings.")
        return

    def git(*args):
        return subprocess.check_output(["git", *args], text=True).strip()

    need(git("rev-parse", "HEAD") == revision and not git("status", "--porcelain")
         and git("merge-base", "--is-ancestor", frozen["implementation_commit"], revision) == "",
         "execution checkout differs from the freeze")
    need(torch.cuda.device_count() == 1 and torch.cuda.is_bf16_supported(), "one BF16-capable GPU required")
    free, total = torch.cuda.mem_get_info()
    need(free >= 8 * 2**30, "less than 8 GiB of GPU memory free")
    output.mkdir(parents=True, exist_ok=False)
    started = perf_counter()
    write_json(output / "binding.json", {"commit": revision, "freeze_sha256": file_sha(freeze_file),
               "directive": "https://github.com/xinnan369/looped-transform/issues/80",
               "review_after_training": True, "downloads": 0, "gpu_free_at_start": free, "gpu_total": total,
               "device": torch.cuda.get_device_name()})
    complete = []
    for arm, config, expected in jobs:
        guard = Guard(5400)
        arm_started = perf_counter()
        write_json(output / "progress.json", {"status": "running", "arm": arm, "completed": complete})
        print(f"LC-014B {arm} started", flush=True)
        try:
            outcome = fit(config, manifest, output / arm, torch.device("cuda:0"), guard=guard,
                          expected=expected, capture_sha_development=True)
            need((outcome["execution"], outcome["completed_epochs"], outcome["global_step"], guard.updates)
                 == ("completed", 40, 5400, 5400), "incomplete frozen training")
        except Exception as error:
            write_json(output / "progress.json", {"status": "stopped", "arm": arm, "completed": complete,
                       "reason": str(error), "elapsed_seconds": perf_counter() - started})
            raise
        complete.append({"arm": arm, "elapsed_seconds": perf_counter() - arm_started})
        torch.cuda.empty_cache()
    write_json(output / "progress.json", {"status": "completed", "completed": complete,
               "elapsed_seconds": perf_counter() - started})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--freeze", type=Path, default=Path("reports/LC-014B/freeze.json"))
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--revision")
    parser.add_argument("--cpu-check", action="store_true")
    args = parser.parse_args()
    if not args.cpu_check and (args.output is None or not args.revision):
        parser.error("training requires --output and --revision")
    run(args.freeze, args.manifest, args.output, args.revision, cpu_check=args.cpu_check)
