#!/usr/bin/env bash
# Run on the same attached local WSL Ubuntu-22.04. No git downloads.
set -euo pipefail
cd "$(dirname "$0")/.."
export PATH="$PWD/../lc019a-tools:$PATH"
export PYTHONPATH="src:."
export TORCH_HOME="$HOME/loopcrowd-lc002/torch"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
PY=$HOME/.venvs/sigma-r1-cu121/bin/python
case "${1:-}" in
  qa)
    export CUDA_VISIBLE_DEVICES=-1
    {
      echo "LC-055A CPU-only tests; no benchmark optimizer updates or CUDA workloads."
      echo "pytest tests/test_lc055a*.py tests/test_lc040a.py tests/test_lc045a.py tests/test_lc047a.py tests/test_lc054a.py"
      "$PY" -c 'import torch,numpy; print("torch",torch.__version__,"CUDA build",torch.version.cuda,"numpy",numpy.__version__,"CUDA initialized",torch.cuda.is_initialized()); assert not torch.cuda.is_initialized()'
      "$PY" -m pytest -q tests/test_lc055a*.py tests/test_lc040a.py tests/test_lc045a.py tests/test_lc047a.py tests/test_lc054a.py --disable-warnings --maxfail=2 || exit $?
      "$PY" -c 'import scripts.run_lc055a,scripts.eval_lc055a,scripts.archive_lc055a,scripts.stats_lc055a,torch; assert not torch.cuda.is_initialized();print("PASS: native scheduler, archive, inference and statistics imported on CPU.")'
      if [[ -f "$HOME/loopcrowd-lc055a-cpu-bind.txt" ]]; then cat "$HOME/loopcrowd-lc055a-cpu-bind.txt"; fi
    } | tee reports/LC-055A/tests.txt
    ;;
  ready) export CUDA_VISIBLE_DEVICES=-1; exec "$PY" -u -m scripts.run_lc055a --ready;;
  run) unset CUDA_VISIBLE_DEVICES; exec "$PY" -u -m scripts.run_lc055a --run;;
  archive) export CUDA_VISIBLE_DEVICES=-1; exec "$PY" -u -m scripts.run_lc055a --archive;;
  *) echo 'usage: bash scripts/lc055a_worker.sh {qa|ready|run|archive}' >&2; exit 64;;
esac
