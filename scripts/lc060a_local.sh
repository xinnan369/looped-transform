#!/bin/bash
# Entrypoint for the single pre-registered WSL CUDA context.
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/../lc019a-tools:$PATH"
export TORCH_HOME="${TORCH_HOME:-$HOME/loopcrowd-lc002/torch}"
export LC060A_COMPAT_SITE="${LC060A_COMPAT_SITE:-$HOME/anaconda3/envs/yolov12/lib/python3.11/site-packages}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TORCH_FORCE_WEIGHTS_ONLY_LOAD=1
py="${LC060A_PYTHON:-$HOME/.venvs/blackwell-cu128-20261231/bin/python}"
exec "$py" -u -m scripts.lc060a_entry "$@"
