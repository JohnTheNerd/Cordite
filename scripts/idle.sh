#!/usr/bin/env bash
# Keep this lock across exec, including model loading before a CUDA context exists.
set -euo pipefail
refuse() {
    echo "Refusing to start: $1" >&2
    exit 75
}
exec 8<"$0"
flock -n 8 || refuse 'another process has this checkout reserved'
cg="/sys/fs/cgroup$(cut -d: -f3 /proc/self/cgroup)"
[[ $(cat "$cg/memory.max") == 31138512896 &&
   $(cat "$cg/memory.high") == 30064771072 &&
   $(cat "$cg/memory.swap.max") == 0 ]] || refuse 'memory guard unavailable'
# systemctl sends EXIT_STATUS to inherited notify sockets. Only the
# engine, running as the service's main PID, should notify systemd.
# During a migration also check the previous unit, including restart delays.
units=(sglang.service qwen4.service cordite.service)
if [[ -n ${CORDITE_PREVIOUS_UNIT:-} ]]; then
    units+=("$CORDITE_PREVIOUS_UNIT")
fi
for unit in "${units[@]}"; do
    state=$(env -u NOTIFY_SOCKET systemctl show "$unit" -p LoadState -p ActiveState -p MainPID) ||
        refuse "cannot check $unit"
    grep -qx 'LoadState=not-found' <<<"$state" && continue
    # For Type=exec and Type=notify this shell is the main PID until exec.
    if [[ $unit == cordite.service || $unit == qwen4.service ]] &&
       grep -qx "MainPID=$$" <<<"$state"; then
        continue
    fi
    grep -qx 'MainPID=0' <<<"$state" &&
        grep -Eq '^ActiveState=(inactive|failed)$' <<<"$state" || refuse "$unit running or restarting"
done
users=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader) || refuse 'cannot check GPUs'
[[ -z $users ]] || refuse 'GPUs busy'
if [[ ${2:-} == serve ]]; then
    echo 'Startup checks passed. Loading the model on two GPUs.' >&2
    for arg in "$@"; do
        if [[ $arg == --warm ]]; then
            echo 'Engram cache warmup enabled. Cold startup can take several minutes before the server is ready.' >&2
            break
        fi
    done
fi
exec "$@"
