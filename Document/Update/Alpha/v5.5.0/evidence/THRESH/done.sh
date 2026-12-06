#!/usr/bin/env bash
# v5.5.0 THRESH-001 — tail the DONE / saved-policy lines of the train/eval logs.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 90
for k in 0 1 2; do
  for kind in train eval; do
    log=".tmp_v550_th/logs/log_${kind}-seed${k}.out"
    [ -f "$log" ] || continue
    echo "--- ${kind}-seed${k} ---"
    grep -E 'DONE |saved policy|RUN VOID|INVALID' "$log" | tail -3
  done
done
echo "--- ckpt ---"
ls -la .tmp_v550_th/thresh_seed0.pt .tmp_v550_th/thresh_seed1.pt \
       .tmp_v550_th/thresh_seed2.pt 2>/dev/null
echo "--- engines ---"
pgrep -c th08-modern 2>/dev/null || echo 0
