#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    printf 'usage: run_lc008b2.sh AUTHORIZATION MANIFEST NEW_OUTPUT_ROOT\n' >&2
    exit 64
fi
root=$(realpath -m -- "$3")
exec bash scripts/lc008b2_timed_attempt.sh "$root" "$1" 1795 5 \
    python -u -m scripts.run_lc008b2 --authorization "$root/authorization.json" --manifest "$2" --output "$root/run"
