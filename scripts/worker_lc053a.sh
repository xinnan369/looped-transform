#!/usr/bin/env bash
set -euo pipefail
export PATH="$PWD/../lc019a-tools:$PATH"
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src:.
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
run="$1"
mkdir "$run/attempt"
date -Is > "$run/worker.started_at"
status=0
timeout --signal=TERM --kill-after=5s 12000s "$HOME/.venvs/sigma-r1-cu121/bin/python" -u -m scripts.run_lc053a execute "$run" > "$run/worker.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$run/worker.exit"
date -Is > "$run/worker.ended_at"
if ((status)); then
    printf 'Worker exited with status %s\n' "$status" >> "$run/worker.log"
    for dataset in SHB-UJ-P43 SHB-UJ-P44 SHA-UJ-P43 SHA-UJ-P44; do
        case="$run/$dataset"
        if [[ -f "$case/train.started_at" && ! -e "$case/train.exit" ]]; then
            printf '%s\n' "$status" > "$case/train.exit"
            date -Is > "$case/train.ended_at"
        fi
    done
fi
export CUDA_VISIBLE_DEVICES=-1
"$HOME/.venvs/sigma-r1-cu121/bin/python" -u -m scripts.run_lc053a archive "$run"
