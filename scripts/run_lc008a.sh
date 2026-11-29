#!/usr/bin/env bash
set -euo pipefail
# Charge imports and hard-stop a stalled kernel as part of the same wall cap.
exec timeout --signal=TERM --kill-after=5s 175s python -u -m scripts.run_lc008a "$@"
