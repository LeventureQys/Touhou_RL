#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 grid driver: bounded pool (default 16 concurrent cells).
#
# Why bounded: every eval cell is a python process holding torch (~0.5 GB RSS);
# 36 at once pushed the host to its memory ceiling (the v8.1.0 round's 12 cells
# were already resident).  The pool keeps this round's footprint ~8 GB.
#
# Order: budgets ascending 600 -> 900 -> 1200 -> 1500, and inside a budget the
# cheap lethal arms (L1, L2) before the 80 px control (L3), so whole
# (arm, budget) tiers finish in budget order: the primary endpoint (1,200) is
# complete before the 1,500 tier starts.
#
# Resume: a cell whose summary.json says status=complete is skipped, so the
# driver can be restarted without re-running finished cells.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
MAX_PAR=${MAX_PAR:-16}
mkdir -p "$W/arms" "$W/logs"

cells=()
for b in 600 900 1200 1500; do
  for a in L1 L2 L3; do
    for s in 0 1 2; do
      cells+=("$a:$b:$s")
    done
  done
done

running=0
echo "pool: max=$MAX_PAR cells=${#cells[@]} start=$(date -Is)"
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
  echo "launch $spec  active=$(jobs -rp | wc -l)  $(date -Is)" >> "$W/logs/pool.out"
done
while [ "$(jobs -rp | wc -l)" -gt 0 ]; do
  wait -n 2>/dev/null || true
done
echo "pool done $(date -Is)"
