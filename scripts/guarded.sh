#!/usr/bin/env bash
set -euo pipefail
if [[ ${1:-} != --inside ]]; then
  exec systemd-run --user --quiet --scope -p MemoryMax=29G -p MemoryHigh=28G -p MemorySwapMax=0 bash "$0" --inside "$@"
fi
shift
exec 9>"${XDG_RUNTIME_DIR:?}/cordite-validation.lock"
flock -n 9 || { echo "Validation already running" >&2; exit 1; }
exec bash "$(dirname "$0")/idle.sh" "$@"
