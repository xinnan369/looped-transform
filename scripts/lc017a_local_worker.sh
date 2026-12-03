#!/usr/bin/env bash
set -euo pipefail

export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
python="$HOME/.venvs/sigma-r1-cu121/bin/python"
manifest="$HOME/loopcrowd-lc002/shanghaitech_b.jsonl"
phase="$1"
run="$2"
case "$phase" in
    train) module=scripts.run_lc017a; command=train ;;
    eval) module=scripts.eval_lc017a; command=gpu ;;
    *) exit 2 ;;
esac
# Acquire the per-phase attempt directory before either job starts.
mkdir "$run/$phase.attempt"
date -Is > "$run/$phase.started_at.txt"
status=0
CUDA_VISIBLE_DEVICES=0 "$python" -m "$module" "$command" --manifest "$manifest" --run "$run" \
    > "$run/$phase.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$run/$phase.exit.status"
date -Is > "$run/$phase.ended_at.txt"
cat "$run/$phase.log"
exit "$status"
