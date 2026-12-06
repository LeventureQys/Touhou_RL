#!/usr/bin/env bash
# v8.2.0 — enlarged L1 (lethal3) smoke control.
# The prereg's 4-episode smoke found 0 lethal triggers (measured, see
# smoke/bomb_smoke_L1.json); the grid then showed lethal3 does fire (bombs_used
# > 0 in every L1 cell).  This run is the *enlarged positive control* for L1:
# 60 episodes of window 12, seed 0, with the full per-decision trace, so the
# firing decisions can be read straight out of the JSON (nearest_lethal_px <= 3
# and bombs_remaining > 0 at the emitting decisions).
set -u
REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v820_bomb
PY=/root/v400-venv/bin/python
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1
TSV=$WORK/commands.tsv

start=$(date +%s.%N); started_iso=$(date -Is)
"$PY" "$REPO/tools/rl/v800_bomb.py" --mode smoke --bomb-rule lethal3 \
  --policy-seed 0 --windows 12 --episodes 60 \
  --out "$WORK/smoke/bomb_smoke_L1_60ep.json" --work-dir "$WORK/work" \
  --tag v820-smoke-l1-60ep > "$WORK/logs/smoke-l1-60ep.out" 2>&1
rc=$?
end=$(date +%s.%N); finished_iso=$(date -Is)
wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
printf 'smoke-l1-60ep\t%s\t%s\t%s\t%s\t%s\n' "$rc" "$wall" "$started_iso" \
  "$finished_iso" "smoke lethal3 w12 60ep" >> "$TSV"
echo "smoke-l1-60ep rc=$rc wall=${wall}s"
exit 0
