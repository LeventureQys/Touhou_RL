#!/usr/bin/env bash
# v8.5.0 DISTILL-001 phase C: diagnostics, AGENTS.md §9.3 audio audit on this
# round's own data dirs, process residue, final checkpoint assertion, publish.
set -u
cd /mnt/d/WorkShop/Touhou_RL
PY=/root/v400-venv/bin/python
WD=/mnt/d/WorkShop/Touhou_RL/.tmp_v850_distill
EX="$WD/scripts/exec.sh"
VT="$WD/../tools/rl/v850_distill.py"

step() { bash "$EX" "$@" || { echo "CHAIN STOP at $1"; exit 1; }; }

step diagnostics "$PY" "$VT" --mode diagnostics --work-dir "$WD"
step audio-audit "$PY" "$VT" --mode audio-audit --work-dir "$WD"
step process-audit "$PY" "$VT" --mode process-audit --work-dir "$WD" \
  --data-dir-filter .tmp_v850_distill --out "$WD/process_residue.json"
step ckpt-manifest-final "$PY" "$VT" --mode ckpt-manifest --work-dir "$WD"
step assert-final "$PY" "$VT" --mode assert-ckpt --phase final --work-dir "$WD" \
  --out "$WD/ckpt_assertions_final.json"
step publish "$PY" "$VT" --mode publish --work-dir "$WD"
echo "PHASE C COMPLETE"
