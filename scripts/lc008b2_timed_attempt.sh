#!/usr/bin/env bash
set -euo pipefail
if (( $# < 5 )); then
    printf 'usage: timed_attempt.sh ROOT AUTH TERM_SECONDS GRACE_SECONDS COMMAND...\n' >&2
    exit 64
fi
root=$1 auth=$2 duration=$3 grace=$4
shift 4
mkdir -- "$root"
date --iso-8601=seconds > "$root/launch_time.txt"
code=0
if cp -- "$auth" "$root/authorization.json"; then
    timeout --kill-after="${grace}s" "${duration}s" "$@" > "$root/runner.log" 2>&1 || code=$?
else
    code=$?
fi
printf '%s\n' "$code" > "$root/exit_status.txt"
date --iso-8601=seconds > "$root/exit_time.txt"
exit "$code"
