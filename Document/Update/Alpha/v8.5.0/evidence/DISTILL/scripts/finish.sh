#!/usr/bin/env bash
# v8.5.0 DISTILL-001 phase D: RUN.md is in place -> regenerate the manifest over
# the published directory (so it covers RUN.md itself) and re-ver EVERY file.
set -u
cd /mnt/d/WorkShop/Touhou_RL
PY=/root/v400-venv/bin/python
WD=/mnt/d/WorkShop/Touhou_RL/.tmp_v850_distill
DEST=/mnt/d/WorkShop/Touhou_RL/Document/Update/Alpha/v8.5.0/evidence/DISTILL
EX="$WD/scripts/exec.sh"
VT="$WD/../tools/rl/v850_distill.py"

step() { bash "$EX" "$@" || { echo "CHAIN STOP at $1"; exit 1; }; }

cp "$WD/publish.json" "$DEST/publish.json"
cp "$WD/verify.py" "$DEST/scripts/verify.py" 2>/dev/null || true
step manifest-final "$PY" "$VT" --mode manifest --dir "$DEST" \
  --out "$DEST/manifest.json"
step verify "$PY" "$WD/scripts/verify.py" "$DEST"
step process-audit-final "$PY" "$VT" --mode process-audit --work-dir "$WD" \
  --data-dir-filter .tmp_v850_distill --out "$WD/process_residue_final.json"
cp "$WD/process_residue_final.json" "$DEST/process_residue_final.json"
cp "$WD/verify.json" "$DEST/verify.json"
step manifest-close "$PY" "$VT" --mode manifest --dir "$DEST" \
  --out "$DEST/manifest.json"
echo "PHASE D COMPLETE"
