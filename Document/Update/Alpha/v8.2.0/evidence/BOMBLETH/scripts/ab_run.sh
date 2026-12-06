#!/usr/bin/env bash
# v8.2.0 checklist item 2 — compare the A/B pair and record the producers' shas.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
PY=/root/v400-venv/bin/python
BEFORE_SHA=$(sha256sum "$W/publish/v800_bomb_BEFORE.py.bak" | cut -d' ' -f1)
AFTER_SHA=$(sha256sum tools/rl/v800_bomb.py | cut -d' ' -f1)
echo "before_producer=$BEFORE_SHA"
echo "after_producer =$AFTER_SHA"
"$PY" "$W/scripts/ab_check.py" \
  --before "$W/ab/before/eval_r80_seed0.jsonl" \
  --after  "$W/ab/after/eval_r80_seed0.jsonl" \
  --out "$W/ab_check.json" \
  --before-producer-sha256 "$BEFORE_SHA" \
  --after-producer-sha256 "$AFTER_SHA"
echo "ab_check rc=$?"
