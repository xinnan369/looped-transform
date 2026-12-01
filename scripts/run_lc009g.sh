#!/usr/bin/env bash
set -euo pipefail
if (( $# != 3 )); then
    printf 'usage: run_lc009g.sh AUTHORIZATION MANIFEST OUTPUT_ROOT\n' >&2
    exit 64
fi
authorization=$(realpath -- "$1")
manifest=$(realpath -- "$2")
root=$(realpath -- "$3")
state="$HOME/.local/state/loopcrowd"
mkdir -p "$state"
exec 9>"$state/lc009g-execution.lock"
flock -n 9
marker="$state/lc009g-seed43-batch8.attempt"
(set -o noclobber; printf '%s\n' "$root" > "$marker")
finalize() {
    code=$?
    printf '%s\n' "$code" > "$root/exit_status.txt"
    date --iso-8601=seconds > "$root/exit_time.txt"
}
trap finalize EXIT
date --iso-8601=seconds > "$root/launch_time.txt"
cp -- "$authorization" "$root/authorization.json"
for arm in QPR Unshared; do
    dest="$root/$arm"
    mkdir -- "$dest"
    date --iso-8601=seconds > "$dest/launch_time.txt"
    code=0
    python -u -m scripts.run_lc009g --arm "$arm" --authorization "$root/authorization.json" \
        --manifest "$manifest" --paired-root "$root" --output "$dest/run" > "$dest/runner.log" 2>&1 || code=$?
    printf '%s\n' "$code" > "$dest/exit_status.txt"
    date --iso-8601=seconds > "$dest/exit_time.txt"
    if (( code != 0 )); then
        exit "$code"
    fi
done
