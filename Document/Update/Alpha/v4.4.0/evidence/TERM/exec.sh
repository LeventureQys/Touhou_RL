#!/usr/bin/env bash
# .tmp_v440_term/exec.sh <label> [args...]
# Runs `python tools/rl/v432_fork_arm.py <args...>` under the AGENTS.md §9.3
# audio contract, records exit code + wall clock into commands.tsv, tails the log.
# Never kills anything: the runner starts/stops its own engine processes
# (SPAWN -> CHILD QUIT) and closes every parked parent in a finally block.
set -uo pipefail
label="$1"; shift
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v440_term/logs
log=".tmp_v440_term/logs/${label}.log"
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
start=$(date +%s.%N)
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py "$@" > "$log" 2>&1
rc=$?
end=$(date +%s.%N)
wall=$(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.3f", e-s}')
printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$wall" "$*" >> .tmp_v440_term/commands.tsv
echo "=== label=$label rc=$rc wall_s=$wall log=$log"
echo "--- cmd: v432_fork_arm.py $*"
tail -n 10 "$log"
echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
