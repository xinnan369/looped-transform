#!/usr/bin/env bash
set -euo pipefail
repo=$PWD
cache=$1
archive=$2
run=$3
python=$4

export CUDA_VISIBLE_DEVICES=-1
export TORCH_HOME="$cache/torch"
export PYTHONPATH="$repo/src:$repo:$cache/deps:$cache/p2pnet/deps"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
archive_sha=d4c8207d4bdf25ac51169bf10c7b4cb943149cde7dc347dd1db2f6a4b05cfc97
vgg_sha=6c64b3138f2f4fcb3bcc4cafde11619c4f440eb1631787e93a682fd88305888a
vgg="$TORCH_HOME/hub/checkpoints/vgg16_bn-6c64b313.pth"
printf '%s  %s\n%s  %s\n' "$archive_sha" "$archive" "$vgg_sha" "$vgg" | sha256sum --check
mkdir "$run/source" "$run/train_logs" "$run/checkpoints" "$run/tensorboard"
tar -xzf "$archive" -C "$run/source" --strip-components=1 --exclude='*/weights/*'
"$python" -m scripts.prepare_p2pnet --manifest "$cache/shanghaitech_b.jsonl" \
    --output "$run/shb-val" --evaluation-split val
cp reports/LC-012A/data_audit.json "$run/data_audit.json"
"$python" -m pip freeze --all > "$run/environment.txt"
cd "$run/source"
"$python" - "$run" "$vgg" <<'PY'
import difflib
from pathlib import Path
import sys

run, vgg = sys.argv[1:]
edits = {
    "util/misc.py": ("float(torchvision.__version__[:3]) < 0.7",
                    "tuple(map(int, torchvision.__version__.split('.')[:2])) < (0, 7)", 2),
    "models/vgg_.py": ("/apdcephfs/private_changanwang/checkpoints/vgg16_bn-6c64b313.pth", vgg, 1),
}
with (Path(run) / "upstream_compat.diff").open("x") as report:
    for name, (old, new, count) in edits.items():
        path = Path(name)
        before = path.read_text()
        if before.count(old) != count:
            raise ValueError(f"{path}: unexpected upstream content")
        after = before.replace(old, new)
        path.write_text(after)
        report.writelines(difflib.unified_diff(before.splitlines(True), after.splitlines(True),
                                               f"a/{name}", f"b/{name}"))
PY
sha256sum LICENSE "$run/upstream_compat.diff" "$run/shb-val"/*.list
"$python" train.py --help > "$run/train_help.txt"
"$python" - "$run/shb-val" <<'PY'
import sys
import random
import cv2
import easydict
import torch
import torchvision
import numpy as np
import tensorboardX
from crowd_datasets.SHHA.loading_data import loading_data
from models import build_model
from train import get_args_parser
from util.misc import collate_fn_crowd

random.seed(42)
torch.manual_seed(42)
torch.set_num_threads(2)
train, valid = loading_data(sys.argv[1])
assert (len(train), len(valid)) == (360, 40)
for dataset in (train, valid):
    assert all(row["point"].shape[-1] == 2 for row in dataset[0][1])
model = build_model(get_args_parser().parse_args([]), training=False).eval()
samples, targets = collate_fn_crowd([valid[0]])
with torch.inference_mode():
    outputs = model(samples)
assert torch.isfinite(outputs["pred_points"]).all() and torch.isfinite(outputs["pred_logits"]).all()
assert outputs["pred_points"].shape[:2] == outputs["pred_logits"].shape[:2]
print("CPU loader and forward passed:", 360, 40, tuple(outputs["pred_points"].shape))
print("Runtime:", sys.version.split()[0], torch.__version__, torchvision.__version__,
      np.__version__, cv2.__version__, tensorboardX.__version__)
PY
