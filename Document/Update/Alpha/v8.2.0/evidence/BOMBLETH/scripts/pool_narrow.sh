#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 — the narrowed grid (parent's 09:16 re-scope):
#   arms L1 (lethal3) and L2 (lethal5) x budgets {600, 1200} x seeds {0,1,2}
# = 12 cells; 900 and 1500 are dropped, L3 (80 px) is cited from v8.1.0.
# Resume: a cell whose summary.json says status=complete is skipped.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
MAX_PAR=${MAX_PAR:-10}
mkdir -p "$W/arms" "$W/logs"

cells=(L1:600:0 L1:600:1 L1:600:2
       L2:600:0 L2:600:1 L2:600:2
       L1:1200:0 L1:1200:1 L1:1200:2
       L2:1200:0 L2:1200:1 L2:1200:2)

echo "narrow pool: max=$MAX_PAR cells=${#cells[@]} start=$(date -Is)"
for spec in "${cells[@]}"; do
  IFS=: read -r arm budget seed <<< "$spec"
  sum=$W/arms/eval_${arm}_d${budget}_seed${seed}.summary.json
  if [ -f "$sum" ] && grep -q '"status": "complete"' "$sum"; then
    echo "skip (already complete): $spec"
    continue
  fi
  while [ "$(jobs -rp | wc -l)" -ge "$MAX_PAR" ]; do
    sleep 5
  done
  bash .tmp_v820_bomb/scripts/exec.sh cell "$arm" "$budget" "$seed" \
    >> "$W/logs/pool.out" 2>&1 &
  echo "launch $spec active=$(jobs -rp | wc -l) $(date -Is)" >> "$W/logs/pool.out"
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
  wait -n 2>/dev/null || true
done
echo "narrow pool done $(date -Is)"
