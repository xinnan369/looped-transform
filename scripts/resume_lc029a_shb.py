"""Continue only the SHB arms after the SHA process tripped the next GPU gate."""

import argparse
from pathlib import Path

import torch

from loopcrowd.experiment import write_json
from loopcrowd.lcsr_diagnostic import evidence_ref
from scripts.eval_lc021a import trained_models
from scripts.prepare_lc014a import need
from scripts.run_lc015b import read
from scripts.run_lc021a import check_binding, check_headroom, run_arms
from scripts.run_lc029a import ARMS, CAP, DATASETS, DEST, MIN_GIB, archive, baseline, data, phase


def preflight(run):
    sha, shb = DATASETS
    original = run / "SHB"
    need((run / "train.exit").read_text().strip() == "1" and (original / "train.exit").read_text().strip() == "1"
         and not (original / "training").exists() and not (run / "eval.started_at").exists()
         and not (run / "blocked_preflight").exists(), "SHB continuation only supports the untouched preflight stop")
    need("idle BF16/headroom gate failed" in (original / "train.log").read_text(), "unexpected cause for the prior stop")
    top = read(DEST / "freeze.json")
    need(all(evidence_ref(ds.destination / "freeze.json") == top["datasets"][ds.tag] for ds in DATASETS)
         and all(evidence_ref(Path(name)) == ref for name, ref in top["sources"].items()), "frozen source or plans changed")
    completed = list(trained_models(run / "SHA", read(sha.destination / "freeze.json"),
                                    destination=sha.destination, arms=ARMS, train_images=sha.train_images))
    need([arm for arm, _, _ in completed] == list(ARMS)
         and all(seal["epoch"] == 80 and seal["ema_step"] == 3040 for _, _, seal in completed), "SHA seals incomplete")
    consumed = read(run / "SHA/training/progress.json")["gpu_budget_seconds_used"]
    frozen = read(shb.destination / "freeze.json")
    prior = read(shb.prior / "freeze.json")
    revision = check_binding(frozen, derived=shb.derived)
    need(baseline(shb) == frozen["baseline"] and frozen["train_exposure"] == prior["train_exposure"]
         and 0 < consumed < CAP, "SHB baseline, exposure or remaining budget differs")
    data(shb, prior)
    return shb, frozen, revision, consumed


def resume(run):
    shb, frozen, revision, consumed = preflight(run)
    check_headroom(min_gib=MIN_GIB)
    previous = run / "blocked_preflight"
    previous.mkdir()
    for name in ("SHB", "train.log", "train.started_at", "train.ended_at", "train.exit"):
        (run / name).rename(previous / name)

    def finish_shb():
        print("SHA F and P preserved. Starting SHB F then P in a fresh process.", flush=True)
        phase(run / "SHB", "train", lambda: run_arms(
            run / "SHB", frozen, revision, arms=ARMS, derived=shb.derived,
            train_images=shb.train_images, dataset=shb.name, min_gib=MIN_GIB,
            freeze_path=shb.destination / "freeze.json", budget_seconds=CAP - consumed))
        elapsed = read(run / "SHB/training/progress.json")["gpu_budget_seconds_used"]
        write_json(run / "training_budget.json", {"gpu_seconds_used": consumed + elapsed,
                                                "gpu_seconds_cap": CAP, "updates": 14080})

    phase(run, "train", finish_shb)


def archive_resumed(run):
    need((run / "blocked_preflight/train.exit").is_file() and (run / "SHB/train.exit").is_file(),
         "no resumed SHB attempt to archive")
    previous = Path.cwd().parent / "lc029a-pre-resume-archive"
    previous.mkdir()
    take = ("SHA/training", "SHB/training", "SHA/training.md", "SHB/training.md",
            "train.log", "train.started_at", "train.ended_at", "train.exit", "training.md", "spatial_epochs.csv",
            "evidence.json")
    for name in take:
        source, target = DEST / name, previous / name
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    archive(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("preflight", "train", "archive"))
    parser.add_argument("--run", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    {"preflight": preflight, "train": resume, "archive": archive_resumed}[args.phase](args.run)
