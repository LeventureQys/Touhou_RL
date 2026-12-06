#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 — start every (arm, budget, seed) cell, ordered so the
# cheapest budgets are scheduled alongside the expensive ones, then wait.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
specs=()
for b in 1500 1200 1350 900 600; do
  for a in L3 L2 L1; do
    for s in 0 1 2; do
      if [ "$b" = "1350" ]; then continue; fi
      specs+=("$a:$b:$s")
    done
  done
done
echo "cells: ${#specs[@]} at $(date -Is)"
.tmp_v820_bomb/scripts/exec.sh wave "${specs[@]}"
rc=$?
echo "WAVE_RC=$rc at $(date -Is)"
exit $rc
