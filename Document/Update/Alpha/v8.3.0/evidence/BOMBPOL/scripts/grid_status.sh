#!/usr/bin/env bash
# Eval-grid progress: one line per cell, plus the tail of each running cell.
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
echo "now $(date -Is)  load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "== running cells: $(pgrep -f 'v830_bombpol.py --mode eval' | wc -l)"
for budget in 300 600 900; do
  for seed in 0 1 2; do
    out="logs/eval-d${budget}-s${seed}.out"
    if [ -f "$out" ]; then
      last=$(grep -E 'episodes, survived|survived [0-9]+/' "$out" | tail -1)
      printf '  d%-3s s%s  %s\n' "$budget" "$seed" "${last:-starting}"
    fi
  done
done
echo "== done rows: $(cat eval/eval_d*_seed*.jsonl 2>/dev/null | wc -l)"
