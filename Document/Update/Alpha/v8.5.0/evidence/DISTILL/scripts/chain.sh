#!/usr/bin/env bash
# v8.5.0 DISTILL-001 phase A: preflight, ckpt assertion, D3 fidelity, rule
# targets, three training runs.  Every step is fail closed: the chain stops on
# the first non-zero exit and says which step it was.
set -u
cd /mnt/d/WorkShop/Touhou_RL
PY=/root/v400-venv/bin/python
WD=/mnt/d/WorkShop/Touhou_RL/.tmp_v850_distill
EX="$WD/scripts/exec.sh"
VT="$WD/../tools/rl/v850_distill.py"
chmod +x "$EX"

: > "$WD/commands.tsv"
printf 'label\texit\twall_s\tstarted\tfinished\targv\n' >> "$WD/commands.tsv"

step() {  # step LABEL CMD...
  bash "$EX" "$@" || { echo "CHAIN STOP at $1 (rc=$?)"; exit 1; }
}

step preflight "$PY" "$VT" --mode preflight \
  --work-dir "$WD" --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern

step assert-start "$PY" "$VT" --mode assert-ckpt --phase start --work-dir "$WD"

step d3-fidelity "$PY" tools/rl/v432_fork_arm.py --mode fidelity --seeds 12 \
  --learner frozen --work-dir "$WD" --out "$WD/fidelity_d3.json" --tag v850-fidelity

step targets "$PY" "$VT" --mode targets --work-dir "$WD"

for S in 0 1 2; do
  step "train-s$S" "$PY" "$VT" --mode train --seed "$S" --work-dir "$WD"
done

step train-summary "$PY" "$VT" --mode train-summary --work-dir "$WD"
step ckpt-manifest "$PY" "$VT" --mode ckpt-manifest --work-dir "$WD"

echo "PHASE A COMPLETE"
