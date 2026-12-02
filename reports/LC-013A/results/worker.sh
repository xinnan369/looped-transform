#!/usr/bin/env bash
set -euo pipefail
root=$1
exec >"$root/training.log" 2>&1
trap 'status=$?; date --iso-8601=seconds > "$root/ended_at.txt"; printf "%s\n" "$status" > "$root/exit.status"' EXIT
export TZ=Asia/Shanghai
printf '%s\n' "$$" > "$root/supervisor.pid"
date --iso-8601=seconds > "$root/started_at.txt"
cd "$root/repo"
export CUDA_VISIBLE_DEVICES=0 PYTHONPATH="$PWD/src"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
apps=$(/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
    printf 'GPU already has compute processes: %s\n' "$apps"
    exit 1
fi
"$HOME/.venvs/sigma-r1-cu121/bin/python" -u "$root/train_pair.py" "$root" \
    "$HOME/loopcrowd-lc002/shanghaitech_b.jsonl"
