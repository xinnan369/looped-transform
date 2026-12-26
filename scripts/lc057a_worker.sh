#!/bin/bash
set -eu
cd "$(dirname "$0")/.."
export PATH="$PWD/../lc019a-tools:$PATH" PYTHONPATH="src:." TORCH_HOME="$HOME/loopcrowd-lc002/torch" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
py="$HOME/.venvs/sigma-r1-cu121/bin/python"
case "$1" in
 bind|freeze) exec "$py" -u -m scripts.prepare_lc057a "$1" ;;
 test) exec "$py" -m pytest -q -p no:cacheprovider tests/test_lc056a_r2.py tests/test_lc057a.py ;;
 run) exec "$py" -u -m scripts.run_lc057a --run ;;
 archive) exec "$py" -u -m scripts.archive_lc057a ;;
 *) exit 2 ;;
esac
