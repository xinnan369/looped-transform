#!/usr/bin/env bash
# One run per fresh, private local directory. Never retry failed phases.
set -euo pipefail
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONPATH=src:. CUDA_VISIBLE_DEVICES=0
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
python="$HOME/.venvs/sigma-r1-cu121/bin/python"
run="${1:?fresh run directory required}"
mkdir "$run/attempt"
printf '%s\n' "$$" > "$run/worker.pid"
trap 'echo "$?" > "$run/worker.exit"' EXIT
start=$SECONDS
for phase in train eval; do
    mkdir "$run/$phase.attempt"
    date -Is > "$run/$phase.started_at"
    status=0
    left=$((10800 - SECONDS + start))
    if ((left > 0)); then
        timeout --signal=TERM --kill-after=5s "${left}s" "$python" -u -m scripts.run_lc041a "$phase" "$run" > "$run/$phase.log" 2>&1 || status=$?
    else
        echo 'Combined deadline reached' > "$run/$phase.log"
        status=124
    fi
    printf '%s\n' "$status" > "$run/$phase.exit"
    date -Is > "$run/$phase.ended_at"
    if ((status)); then break; fi
done
export CUDA_VISIBLE_DEVICES=-1
"$python" -u -m scripts.archive_lc041a "$run"
