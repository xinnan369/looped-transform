"""One post-seal development validation sweep, with archive-only controls."""

import argparse
from pathlib import Path

import torch

from scripts.eval_lc033a import infer
from scripts.eval_lc034a import archive
from scripts.run_lc035a import ARM, CAP, DEST, FREEZE


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("infer", "archive"))
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.phase == "infer":
        infer(args.run, freeze_path=FREEZE, arm=ARM, cap=CAP)
    else:
        archive(args.run, destination=DEST, arm=ARM, freeze_path=FREEZE, cap=CAP)
