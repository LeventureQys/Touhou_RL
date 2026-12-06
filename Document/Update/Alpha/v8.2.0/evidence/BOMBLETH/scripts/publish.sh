#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 — publish this round's raw evidence.
# Only this round's own new directory is written:
#   Document/Update/Alpha/v8.2.0/evidence/BOMBLETH/
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
EVID=$PWD/Document/Update/Alpha/v8.2.0/evidence/BOMBLETH
PY=/root/v400-venv/bin/python
rc=0

mkdir -p "$EVID/logs" "$EVID/scripts" "$EVID/smoke" "$EVID/ab" || exit 1

cp -f "$W"/arms/eval_L*_d*_seed*.jsonl "$EVID"/ || rc=1
cp -f "$W"/arms/eval_L*_d*_seed*.summary.json "$EVID"/ || rc=1
cp -f "$W"/bomb_audit.json "$W"/diagnostics.json \
      "$W"/ckpt_assertions_start.json "$W"/ckpt_assertions_final.json \
      "$W"/fidelity_d3.json "$W"/audio_audit.json "$W"/process_residue.json \
      "$W"/ab_check.json "$W"/commands.tsv "$EVID"/ || rc=1
cp -f "$W"/smoke/*.json "$EVID"/smoke/ || rc=1
cp -f "$W"/ab/before/eval_r80_seed0.jsonl "$EVID"/ab/ab_before_r80_seed0.jsonl || rc=1
cp -f "$W"/ab/after/eval_r80_seed0.jsonl "$EVID"/ab/ab_after_r80_seed0.jsonl || rc=1
cp -f "$W"/ab/before/eval_r80_seed0.summary.json "$EVID"/ab/ab_before_r80_seed0.summary.json || rc=1
cp -f "$W"/ab/after/eval_r80_seed0.summary.json "$EVID"/ab/ab_after_r80_seed0.summary.json || rc=1
cp -f "$W"/logs/*.out "$EVID"/logs/ || rc=1
cp -f "$W"/scripts/*.sh "$W"/scripts/*.py "$EVID"/scripts/ || rc=1
cp -f "$W"/publish/v800_bomb_BEFORE.py.bak "$EVID"/scripts/v800_bomb_BEFORE.py.txt || rc=1

"$PY" tools/rl/v800_bomb.py --mode manifest --dir "$EVID" \
  --out "$EVID/manifest.json" > "$W/logs/manifest.out" 2>&1 || rc=1
echo "publish rc=$rc -> $EVID"
tail -1 "$W/logs/manifest.out"
exit $rc
