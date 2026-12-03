#!/usr/bin/env bash
set -euo pipefail
run=$1
revision=$2
exec >"$run/execution.log" 2>&1
trap 'code=$?; date --iso-8601=seconds > "$run/ended_at.txt"; printf "%s\n" "$code" > "$run/exit.status"' EXIT
export TZ=Asia/Shanghai CUDA_VISIBLE_DEVICES=0
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
cd "$run/repo"
export PYTHONPATH="$PWD/src"
date --iso-8601=seconds > "$run/started_at.txt"
printf '%s\n' "$$" > "$run/supervisor.pid"
apps=$(/usr/lib/wsl/lib/nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ -n "$apps" ]]; then
    printf 'Active GPU compute processes: %s\n' "$apps"
    exit 1
fi
python="$HOME/.venvs/sigma-r1-cu121/bin/python"
manifest="$HOME/loopcrowd-lc002/shanghaitech_b.jsonl"
status=0
"$python" -u -m scripts.run_lc015b gpu --manifest "$manifest" --freeze reports/LC-015B/freeze.json \
    --output "$run/results" --revision "$revision" || status=$?
date --iso-8601=seconds > "$run/ended_at.txt"
printf '%s\n' "$status" > "$run/exit.status"
trap - EXIT
archive_status=0
CUDA_VISIBLE_DEVICES=-1 "$python" -u -m scripts.archive_lc015b --manifest "$manifest" --run "$run" \
    --output "$run/archive" > "$run/archive.log" 2>&1 || archive_status=$?
printf '%s\n' "$archive_status" > "$run/archive-exit.status"
exit "$status"
