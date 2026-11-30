"""CPU preflight and separately authorized single-attempt LC-008B2 launcher."""

import argparse
import json
from pathlib import Path
import shutil
import signal

import torch

from loopcrowd.calibration import json_digest
from loopcrowd.experiment import file_sha, read_config, write_json
from loopcrowd.training import fit
from scripts.prepare_lc007k import crop_control
from scripts.prepare_lc007l import ARM as LN_ARM, CASE as LN_CASE, SCREEN as LN_SCREEN, controls, recipe
from scripts.prepare_lc008b1 import CONFIG, HISTORY, LN_HASHES, initialize, train_metadata
from scripts.run_lc007d import background_snapshot, git, read_json
from scripts.run_lc007h_training import TrainingBudget, require_training_authorization
from scripts.run_lc007h_e40 import require_file
from scripts.run_lc007i import expected_trajectory

SCREEN = Path("configs/lc008b2_launch.json")
FREEZE = Path("reports/LC-008B2/freeze_manifest.json")
AUDIT = Path("reports/LC-008B1/initialization_audit.json")
ARM = "S4-shift-768-LN-LCSR"
CASE = f"42/{ARM}"


def authorize(owner, plan, digest, revision, tree, freeze_digest, *, direct_instruction="直接启动训练"):
    require_training_authorization(owner, plan, digest, revision, tree)
    review = owner.get("independent_review")
    reviewed = isinstance(review, str) and bool(review.strip()) and owner.get("reviewed_commit") == revision
    direct = (owner.get("owner_direct_launch") == direct_instruction
              and owner.get("direct_launch_commit") == revision
              and not review and not owner.get("reviewed_commit"))
    if (not (reviewed or direct) or owner.get("freeze_manifest_sha256") != freeze_digest
            or any(owner.get(key) != plan[key] for key in (
                "recipe_file_sha256", "recipe_sha256", "manifest_sha256", "weight_sha256", "initial_sha256"))):
        raise ValueError("review or owner record does not bind this exact recipe, freeze and reviewed commit")


def require_clean_checkout():
    if git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError("use a clean frozen checkout with no untracked files")


def verify_source(plan, freeze, revision, *, report_dir="reports/LC-008B2/"):
    git("merge-base", "--is-ancestor", plan["parent"], freeze["source_commit"])
    git("merge-base", "--is-ancestor", freeze["source_commit"], revision)
    if git("rev-parse", f"{freeze['source_commit']}^{{tree}}") != freeze["source_tree"]:
        raise ValueError("source freeze tree differs")
    if any(not path.startswith(report_dir) for path in git(
            "diff", "--name-only", freeze["source_commit"], revision).splitlines()):
        raise ValueError("source changed after its recorded freeze")
    require_clean_checkout()
    for path, digest in freeze["files"].items():
        require_file(Path(path), digest)


def preflight(manifest, plan):
    require_file(AUDIT, plan["accepted_audit_sha256"])
    require_file(CONFIG, plan["recipe_file_sha256"])
    accepted = read_json(AUDIT)
    prior = read_json(LN_SCREEN)
    baseline, candidate = recipe(prior), read_config(CONFIG)
    if candidate != baseline | {"lcsr": True} or json_digest(candidate) != plan["recipe_sha256"]:
        raise ValueError("candidate recipe differs from the accepted LCSR plan")
    (shared, _), (unshared, _) = controls(prior)
    ln, _ = crop_control(HISTORY, LN_HASHES, LN_ARM)
    historical = read_json(HISTORY / "preflight_cpu.json")
    data = train_metadata(manifest, historical["data"], candidate, (shared, unshared, ln))
    if (data["manifest_sha256"] != plan["manifest_sha256"] or data["cached_resnet18_sha256"] != plan["weight_sha256"]
            or data != accepted["data"]
            or tuple(candidate[key] for key in ("seed", "epochs", "batch_size", "precision", "tile_size", "tile_overlap",
                                                "train_crop_size", "ema_decay", "early_loss_weight"))
            != (42, 40, 2, "bf16", 512, 128, 768, .99, .25)):
        raise ValueError("training exposure, cache or recipe differs from the review")
    _, _, initialized = initialize(baseline, candidate, historical["planned_starts"][LN_CASE])
    if initialized != accepted["initialization"] or initialized["candidate"]["initial_sha256"] != plan["initial_sha256"]:
        raise ValueError("LCSR initialization, parameter or RNG parity differs")
    reference = Path(plan["reference_ln_path"])
    require_file(reference / "parity.json", plan["reference_parity_sha256"])
    refs = read_json(reference / "parity.json")
    if (refs["case"] != "S768-LN" or refs["parity"] != "pass"
            or [item["image_id"] for item in refs["files"]] != historical["data"]["ordered_val_ids"]):
        raise ValueError("local historical LN comparator differs")
    for item in refs["files"]:
        if Path(item["path"]).name != item["path"]:
            raise ValueError("invalid historical candidate artifact path")
        require_file(reference / item["path"], item["sha256"], item["bytes"])
    return {
        "plan_sha256": file_sha(SCREEN), "data": historical["data"] | data,
        "planned_starts": {CASE: initialized["candidate"] | {"config_sha256": plan["recipe_sha256"]}},
        "exposure": data["epochs"], "historical_ln_verified_files": len(refs["files"]),
        "reference_parity_sha256": plan["reference_parity_sha256"],
        "decoded_dataset_images": 0, "gpu_seconds": 0,
    }


def claim_attempt(marker, owner, output):
    marker.parent.mkdir(parents=True, exist_ok=True)
    with marker.open("x", encoding="utf-8") as stream:
        json.dump({"code_commit": owner["code_commit"], "output": str(output.resolve()),
                   "authorization": owner["owner_message_ref"]}, stream)
        stream.write("\n")


class LCSRBudget(TrainingBudget):
    label = "LC-008B2 LCSR"


def stop_at_deadline(signum, frame):
    raise TimeoutError("LC-008B2 external wall-clock limit reached")


def execute(manifest, output, plan, revision, tree, owner, *, screen=SCREEN, preflight_check=preflight,
            recipe_path=CONFIG, case_label=CASE, attempt_name="lc008b2-seed42.attempt.json",
            ledger_name="lcsr_e40_ema", capture="capture_lcsr"):
    output.mkdir()
    budget = LCSRBudget(plan["limits_if_approved"], output / "gpu_phases.jsonl", torch.device("cuda:0"))
    if case_label != CASE:
        budget.label = case_label
    progress = dict(execution="in_progress", code_commit=revision, source_tree=tree, current=None,
                    config_sha256=file_sha(screen), completed=[], external_download_bytes=0)
    try:
        with budget.phase("cpu_preflight"):
            if shutil.disk_usage(output).free < 3 * 1024**3:
                raise RuntimeError("insufficient local disk for checkpoint and diagnostic evidence")
            evidence = preflight_check(manifest, plan)
            write_json(output / "preflight_cpu.json", evidence)
        with budget.phase("device_preflight"):
            claim_attempt(Path.home() / ".local/state/loopcrowd" / attempt_name, owner, output)
            (output / "background_start.txt").write_text(background_snapshot(), encoding="utf-8")
            device = budget.device
            if (torch.cuda.device_count() != 1 or "3090" not in torch.cuda.get_device_name(device)
                    or not torch.cuda.is_bf16_supported()):
                raise RuntimeError("the frozen RTX 3090 BF16 environment is unavailable")
            free, total = torch.cuda.mem_get_info(device)
            write_json(output / "device_memory_start.json", {"free_bytes": free, "total_bytes": total})
            if free < plan["headroom_bytes"]:
                raise RuntimeError("insufficient actual headroom; other jobs were left running")
            budget.active = True
        budget.case = progress["current"] = case_label
        write_json(output / "queue_progress.json", progress | budget.totals())
        case = output / "train" / case_label
        config = read_config(recipe_path)
        expected = expected_trajectory(evidence, 768, case_label)
        require_clean_checkout()
        run = fit(config, manifest, case, device, guard=budget, expected=expected, **{capture: True})
        ledger = read_json(case / ledger_name / "progress.json")
        if (run["execution"] != "completed" or run["completed_epochs"] != 40 or run["global_step"] != 7200
                or budget.updates != 7200 or ledger["status"] != "complete"
                or ledger["collected_images"] != 40 or ledger["checkpoint"]["sha256"] != run["checkpoints"]["last.pt"]["sha256"]):
            raise ValueError("run denominators or sealed E40 diagnostics differ")
        with budget.phase("cleanup"):
            (output / "background_end.txt").write_text(background_snapshot(), encoding="utf-8")
            free, total = torch.cuda.mem_get_info(device)
            write_json(output / "device_memory_end.json", {"free_bytes": free, "total_bytes": total})
        if budget.totals()["charged_seconds"] > plan["limits_if_approved"]["gpu_seconds"]:
            raise TimeoutError("LC-008B2 measured runtime exceeded the authorized limit")
        progress.update(execution="completed", current=None, completed=[case_label])
    except BaseException as error:
        progress.update(execution="stopped", reason=f"{type(error).__name__}: {error}")
        raise
    finally:
        write_json(output / "queue_progress.json", progress | budget.totals())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--cpu-verify-only", action="store_true")
    mode.add_argument("--authorization", type=Path)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = read_json(SCREEN)
    if args.output.exists():
        parser.error("use a fresh output path")
    if args.cpu_verify_only:
        torch.set_num_threads(2)
        write_json(args.output, preflight(args.manifest, plan))
        return
    revision, tree = git("rev-parse", "HEAD"), git("rev-parse", "HEAD^{tree}")
    owner = read_json(args.authorization)
    authorize(owner, plan, file_sha(SCREEN), revision, tree, file_sha(FREEZE))
    verify_source(plan, read_json(FREEZE), revision)
    signal.signal(signal.SIGTERM, stop_at_deadline)
    execute(args.manifest, args.output, plan, revision, tree, owner)


if __name__ == "__main__":
    main()
