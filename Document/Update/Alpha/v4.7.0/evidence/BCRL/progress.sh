#!/usr/bin/env bash
# .tmp_v470_bcrl/progress.sh — non-destructive training/eval progress snapshot
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
now=$(date -Is)
echo "now=$now"
for k in 0 1 2; do
  f=".tmp_v470_bcrl/logs/train-seed${k}.log"
  n=$(wc -l < ".tmp_v470_bcrl/train_seed${k}.jsonl" 2>/dev/null || echo 0)
  last=$(grep -E '^\[' "$f" 2>/dev/null | grep ' ep ' | tail -1)
  echo "train-seed${k}: records=${n}  last=${last}"
done
for k in 0 1 2; do
  f=".tmp_v470_bcrl/logs/eval-armA-seed${k}.log"
  [ -f "$f" ] || continue
  n=$(wc -l < ".tmp_v470_bcrl/eval_armA_seed${k}.jsonl" 2>/dev/null || echo 0)
  last=$(grep -E '^\[' "$f" 2>/dev/null | grep ' ep ' | tail -1)
  echo "eval-armA-seed${k}: records=${n}  last=${last}"
done
echo "engines(mine)=$(pgrep -af th08-modern | grep -c '\.tmp_v470_bcrl' || true)"
