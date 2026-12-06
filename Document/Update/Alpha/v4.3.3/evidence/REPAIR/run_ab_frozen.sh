#!/usr/bin/env bash
# Requirement 1 of the task: "--learner frozen (the default) must behave exactly
# as the file does today — same seed/window => identical return / frames /
# first_death_offset".
#
# The pre-change file is copied to `.tmp_v433_repair/before_run/v432_fork_arm.py`
# so that its `REPO = Path(__file__).resolve().parents[2]` still resolves to the
# repository root (`.tmp_v433_repair/before_run/x.py` -> parents[2] = repo root),
# then both files run the SAME command with the SAME seed and windows, and the
# three scored fields are compared record by record.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v433_repair/before_run
cp -f .tmp_v433_repair/v432_fork_arm.before.py .tmp_v433_repair/before_run/v432_fork_arm.py

run_one() {  # $1=label $2=script
  local label="$1" script="$2"
  export SDL_AUDIODRIVER=dummy
  unset DISPLAY WAYLAND_DISPLAY
  local log=".tmp_v433_repair/logs/${label}.log"
  local start end wall rc
  start=$(date +%s.%N)
  /root/v400-venv/bin/python "$script" \
    --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300 \
    --work-dir .tmp_v433_repair/work \
    --ckpt ".tmp_v433_repair/${label}.pt" \
    --out ".tmp_v433_repair/${label}.jsonl" \
    --tag "v433-ab-${label}" > "$log" 2>&1
  rc=$?
  end=$(date +%s.%N)
  wall=$(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.3f", e-s}')
  printf '%s\t%s\t%s\t%s\n' "$label" "$rc" "$wall" \
    "$script --mode train --seeds 13,14 --policy-seed 0 --episodes 60 --learner(default=frozen)" \
    >> .tmp_v433_repair/commands.tsv
  echo "=== $label rc=$rc wall_s=$wall"
  tail -n 3 "$log"
}

run_one ab_before .tmp_v433_repair/before_run/v432_fork_arm.py
run_one ab_after  tools/rl/v432_fork_arm.py
echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
