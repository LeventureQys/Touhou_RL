#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 — extra smoke controls (same 4 episodes / window 12 / seed 0
# as the prereg's L1 smoke), run because the L1 rule did not fire:
#   L2 (lethal5, 5 px)  — does the wider lethal threshold fire?
#   L3 (r80, 80 px)     — positive control: the bomb path still fires under the
#                         modified runner (v8.0.0's A3 rule).
set -u
REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v820_bomb
PY=/root/v400-venv/bin/python
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

run() {
  local label=$1; shift
  local start started_iso end finished_iso rc wall
  start=$(date +%s.%N); started_iso=$(date -Is)
  "$@" > "$WORK/logs/${label}.out" 2>&1
  rc=$?
  end=$(date +%s.%N); finished_iso=$(date -Is)
  wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$rc" "$wall" \
    "$started_iso" "$finished_iso" "$*" >> "$TSV"
  echo "[$label] rc=$rc wall=${wall}s"
  return $rc
}

rc=0
run smoke-l2 "$PY" "$REPO/tools/rl/v800_bomb.py" --mode smoke --bomb-rule lethal5 \
  --policy-seed 0 --windows 12 --episodes 4 \
  --out "$WORK/smoke/bomb_smoke_L2.json" --work-dir "$WORK/work" \
  --tag v820-smoke-l2 || rc=1
run smoke-l3 "$PY" "$REPO/tools/rl/v800_bomb.py" --mode smoke --bomb-rule r80 \
  --arm L3 --policy-seed 0 --windows 12 --episodes 4 \
  --out "$WORK/smoke/bomb_smoke_L3.json" --work-dir "$WORK/work" \
  --tag v820-smoke-l3 || rc=1
run smoke-l1-rerun "$PY" "$REPO/tools/rl/v800_bomb.py" --mode smoke \
  --bomb-rule lethal3 --policy-seed 0 --windows 12 --episodes 4 \
  --out "$WORK/smoke/bomb_smoke_L1_rerun.json" --work-dir "$WORK/work" \
  --tag v820-smoke-l1-rerun || rc=1
echo "EXTRA_RC=$rc"
exit $rc
