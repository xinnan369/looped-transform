#!/usr/bin/env bash
set -euo pipefail
run=$1
revision=$2
exec >"$run/training.log" 2>&1
trap 'code=$?; date --iso-8601=seconds > "$run/ended_at.txt"; printf "%s\n" "$code" > "$run/exit.status"' EXIT
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
cd "$run/repo"
export PYTHONPATH="$PWD/src"
printf '%s\n' "$$" > "$run/supervisor.pid"
date --iso-8601=seconds > "$run/started_at.txt"
apps=$(/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
    printf 'GPU already has compute processes: %s\n' "$apps"
    exit 1
fi
"$HOME/.venvs/sigma-r1-cu121/bin/python" -u -m scripts.run_lc014a \
    --manifest "$HOME/loopcrowd-lc002/shanghaitech_a.jsonl" --output "$run/results" --revision "$revision"
