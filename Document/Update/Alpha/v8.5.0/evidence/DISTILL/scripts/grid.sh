#!/usr/bin/env bash
# v8.5.0 DISTILL-001 phase B: the 3 budgets x 3 seeds eval grid, 9 cells in
# parallel.  Every cell is one exec.sh row (exit code + wall time in
# commands.tsv).  No pkill, no signal: the cells are waited for, and their PIDs
# are written to .tmp_v850_distill/grid_pids.txt so a stop (if ever needed) is by
# exact PID.
set -u
cd /mnt/d/WorkShop/Touhou_RL
PY=/root/v400-venv/bin/python
WD=/mnt/d/WorkShop/Touhou_RL/.tmp_v850_distill
EX="$WD/scripts/exec.sh"
VT="$WD/../tools/rl/v850_distill.py"
ENG=/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern
mkdir -p "$WD/eval" "$WD/runs"
: > "$WD/grid_pids.txt"

for D in 300 600 900; do
  for S in 0 1 2; do
    bash "$EX" "eval-d$D-s$S" "$PY" "$VT" --mode eval --decisions "$D" \
      --policy-seed "$S" --windows 11,12,17,18 --episodes 300 \
      --engine "$ENG" --work-dir "$WD" \
      --out "$WD/eval/eval_d${D}_seed${S}.jsonl" --tag "v850-eval-d$D-s$S" &
    echo "$! eval_d${D}_seed${S}" >> "$WD/grid_pids.txt"
  done
done

echo "launched $(wc -l < "$WD/grid_pids.txt") cells"
wait
echo "GRID COMPLETE"
