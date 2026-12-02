"""Start both frozen LC-013A arms in sequence in an existing WSL Git checkout."""

from contextlib import contextmanager
from datetime import datetime
import json
from pathlib import Path
import subprocess
import sys

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, read_config, write_json
from loopcrowd.model import pretrained_path
from loopcrowd.training import fit


REVISION = "a0ca4a3c2e942714b59c877100282805ecd62f68"
EXPOSURE = ("image_order_sha256", "valid_crop_pixels", "sampled_gt", "overflow_gt",
            "positive_slots", "negative_slots")


class ArmGuard:
    def __init__(self, limit):
        self.limit = limit
        self.updates = 0

    def check(self, operation=None):
        if operation == "train_batch" and self.updates >= self.limit:
            raise RuntimeError("frozen optimizer-update limit reached")

    def record_update(self):
        self.check("train_batch")
        self.updates += 1

    @contextmanager
    def phase(self, name):
        yield


def bound_plans(root, manifest):
    freeze_file = Path("reports/LC-013A/freeze.json")
    frozen = json.loads(freeze_file.read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    if (revision != REVISION or subprocess.check_output(["git", "status", "--porcelain"], text=True).strip()
            or file_sha(manifest) != frozen["dataset_manifest_sha256"]
            or file_sha(pretrained_path()) != frozen["pretrained_weight_sha256"]
            or frozen["order"] != ["shared", "unshared"] or frozen["updates_per_arm"] != 7200
            or torch.__version__ != frozen["torch"]):
        raise ValueError("checkout, runtime, paired order or cached assets differ from frozen plan")
    exposure = frozen["planned_paired_exposure"]
    if len(exposure) != 40 or json_digest(exposure) != frozen["planned_paired_exposure_sha256"]:
        raise ValueError("frozen update trajectory mismatch")
    plans = {}
    for arm in frozen["order"]:
        source = frozen["arms"][arm]
        config_path = Path(source["config_path"])
        config = read_config(config_path)
        if (file_sha(config_path) != source["file_sha256"] or json_digest(config) != source["config_sha256"]
                or (config["seed"], config["batch_size"], config["epochs"], config["precision"]) != (42, 2, 40, "bf16")):
            raise ValueError(f"{arm}: frozen config differs")
        plans[arm] = (config, {"initial_sha256": source["full_initial_state_sha256"],
                              "trajectory": [(row["crop_order_sha256"], row["learning_rates_sha256"]) for row in exposure],
                              "crop_exposure": [{key: row[key] for key in EXPOSURE} for row in exposure]})
    write_json(root / "binding.json", {"git_commit": revision, "freeze_sha256": file_sha(freeze_file),
                                       "launcher_sha256": file_sha(Path(__file__)), "order": list(plans),
                                       "updates_per_arm": frozen["updates_per_arm"],
                                       "external_download_bytes": 0,
                                       "authorization": "Owner repeated the start command after the review hold was explained",
                                       "independent_review_recorded_at_launch": False})
    return plans


def main(root, manifest):
    plans = bound_plans(root, manifest)
    completed = []
    for arm, (config, expected) in plans.items():
        print(f"{datetime.now().astimezone().isoformat()} starting {arm}, 40 epochs, 7200 updates", flush=True)
        write_json(root / "progress.json", {"status": "running", "current": arm, "completed": completed})
        guard = ArmGuard(7200)
        try:
            run = fit(config, manifest, root / arm, torch.device("cuda:0"), guard=guard, expected=expected)
            if (run["execution"], run["completed_epochs"], run["global_step"], guard.updates) != (
                "completed", 40, 7200, 7200
            ):
                raise RuntimeError(f"{arm}: optimizer or checkpoint completion does not match freeze")
        except Exception as error:
            write_json(root / "progress.json", {"status": "stopped", "current": arm,
                                                "completed": completed, "error": str(error)})
            raise
        completed.append(arm)
        torch.cuda.empty_cache()
    write_json(root / "progress.json", {"status": "completed", "completed": completed})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
