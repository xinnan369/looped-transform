#!/usr/bin/env bash
set -euo pipefail
repo=$PWD
cache=$1
run=$2
python=$3
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=0
export TORCH_HOME="$cache/torch"
export PYTHONPATH="$repo/src:$repo:$cache/deps:$cache/p2pnet/deps"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export PYTHONUNBUFFERED=1

test -s "$run/preflight.log"
grep -q 'CPU loader and forward passed' "$run/preflight.log"
set -o noclobber
printf '%s\n' "$$" > "$run/supervisor.pid"
set +o noclobber
trap 'status=$?; printf "%s\n" "$status" > "$run/exit.status.tmp"; mv "$run/exit.status.tmp" "$run/exit.status"; date --iso-8601=seconds > "$run/ended_at.txt"' EXIT
date --iso-8601=seconds > "$run/started_at.txt"
args=(train.py --data_root "$run/shb-val" --dataset_file SHHA --epochs 3500 --lr_drop 3500
    --output_dir "$run/train_logs" --checkpoints_dir "$run/checkpoints" --tensorboard_dir "$run/tensorboard"
    --lr 0.0001 --lr_backbone 0.00001 --batch_size 8 --eval_freq 1 --gpu_id 0 --seed 42)
printf '%q ' "$python" "${args[@]}" > "$run/train_command.txt"
printf '\n' >> "$run/train_command.txt"
cd "$run/source"
"$python" "${args[@]}" > "$run/train.log" 2>&1
cd "$repo"
"$python" -m scripts.eval_lc012a_p2pnet --run "$run" --manifest "$cache/shanghaitech_b.jsonl" \
    > "$run/evaluation.log" 2>&1
(
    cd "$run"
    sha256sum checkpoints/*.pth selection.json *_prediction_index.json *_metrics.json *_per_image.csv \
        train.log evaluation.log data_audit.json environment.txt upstream_compat.diff
) > "$run/results.sha256"
