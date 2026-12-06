#!/usr/bin/env bash
# .tmp_v470_bcrl/exec.sh <label> [args...]
# Runs `python tools/rl/v432_fork_arm.py <args...>` for v4.7.0 BCRL-001.
#
# AGENTS.md §9.3 audio contract applied here (belt and braces; the runner also
# regenerates a muted th08.cfg per private data dir and pops DISPLAY itself):
#   * SDL_AUDIODRIVER=dummy
#   * DISPLAY / WAYLAND_DISPLAY unset
#   * the private data dir's th08.cfg is written by tools/rl/v400_make_cfg.py
#     inside the runner (build_private_data_dir, fail-closed) and auditor-verified
#     afterwards by .tmp_v470_bcrl/audit_audio_self.py
# Records exit code + wall clock into .tmp_v470_bcrl/commands.tsv.
# Never kills anything: the runner SPAWNs/QUITs its own engine children and
# closes every parked parent in a finally block.
set -uo pipefail
label="$1"; shift
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v470_bcrl/logs
log=".tmp_v470_bcrl/logs/${label}.log"
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
start=$(date +%s.%N)
/root/v400-venv/bin/python tools/rl/v432_fork_arm.py "$@" > "$log" 2>&1
rc=$?
end=$(date +%s.%N)
wall=$(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.3f", e-s}')
printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$wall" "$*" >> .tmp_v470_bcrl/commands.tsv
echo "=== label=$label rc=$rc wall_s=$wall log=$log"
echo "--- cmd: v432_fork_arm.py $*"
tail -n 12 "$log"
echo "=== pgrep th08-modern (mine): $(pgrep -af th08-modern | grep -c '\.tmp_v470_bcrl' || true)"
