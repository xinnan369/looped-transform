#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/../lc019a-tools:$PATH" PYTHONPATH="src:." TORCH_HOME="$HOME/loopcrowd-lc002/torch"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=$HOME/.venvs/sigma-r1-cu121/bin/python
case "${1:-}" in
 bind|freeze) export CUDA_VISIBLE_DEVICES=-1; exec "$PY" -u -m scripts.prepare_lc056a "$1";;
 qa) export CUDA_VISIBLE_DEVICES=-1; { echo "LC-056A R2 CPU tests only"; "$PY" -m pytest -q tests/test_lc056a*.py tests/test_lc055a*.py tests/test_lc054a.py --disable-warnings --maxfail=2; } | tee reports/LC-056A/tests.txt;;
 ready|archive) export CUDA_VISIBLE_DEVICES=-1; exec "$PY" -u -m scripts.run_lc056a "--$1";;
 run|continue-after-sha) unset CUDA_VISIBLE_DEVICES; exec "$PY" -u -m scripts.run_lc056a "--$1";;
 *) exit 64;;
esac
