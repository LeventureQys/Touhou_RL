#!/usr/bin/env bash
# .tmp_v433_repair/exec.sh <label> [args...]
# Runs `python tools/rl/v432_fork_arm.py <args...>` under the AGENTS.md §9.3
# audio contract, records exit code + wall clock into commands.tsv, and tails the
# log.  Never kills anything; the engine processes are started/stopped by the
# runner itself (SPAWN -> CHILD QUIT) and each run closes its parents.
set -uo pipefail
label="$1"; shift
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v433_repair/logs
log=".tmp_v433_repair/logs/${label}.log"
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
start=$(date +%s.%N)
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py "$@" > "$log" 2>&1
rc=$?
end=$(date +%s.%N)
wall=$(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.3f", e-s}')
printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$wall" "$*" >> .tmp_v433_repair/commands.tsv
echo "=== label=$label rc=$rc wall_s=$wall log=$log"
echo "--- cmd: v432_fork_arm.py $*"
tail -n 12 "$log"
echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
