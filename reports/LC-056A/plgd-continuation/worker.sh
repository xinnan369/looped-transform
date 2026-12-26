#!/usr/bin/env bash
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
pub="$(cd "$here/../../.." && pwd)"
cd "$pub/../lc056a-worktree"
export PATH="$PWD/../lc019a-tools:$PATH" PYTHONPATH="src:." TORCH_HOME="$HOME/loopcrowd-lc002/torch"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
case "${1:-}" in
  check) export CUDA_VISIBLE_DEVICES=-1;;
  run) unset CUDA_VISIBLE_DEVICES;;
  *) exit 64;;
esac
exec "$HOME/.venvs/sigma-r1-cu121/bin/python" -u "$here/selected.py" "$@"
