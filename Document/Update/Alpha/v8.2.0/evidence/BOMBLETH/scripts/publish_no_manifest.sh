#!/usr/bin/env bash
# v8.2.0 — copy this round's artefacts into the evidence directory (no manifest:
# that is written last, after RUN.md exists).
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
EVID=$PWD/Document/Update/Alpha/v8.2.0/evidence/BOMBLETH
rc=0
mkdir -p "$EVID/logs" "$EVID/scripts" "$EVID/smoke" "$EVID/ab" "$EVID/tables" || exit 1

cp -f "$W"/arms/eval_L[12]_d600_seed*.jsonl "$EVID"/ || rc=1
cp -f "$W"/arms/eval_L[12]_d1200_seed*.jsonl "$EVID"/ || rc=1
cp -f "$W"/arms/eval_L[12]_d600_seed*.summary.json "$EVID"/ || rc=1
cp -f "$W"/arms/eval_L[12]_d1200_seed*.summary.json "$EVID"/ || rc=1
cp -f "$W"/bomb_audit.json "$W"/diagnostics.json "$W"/l3_reference.json \
      "$W"/ckpt_assertions_start.json "$W"/ckpt_assertions_final.json \
      "$W"/fidelity_d3.json "$W"/audio_audit.json "$W"/process_residue.json \
      "$W"/ab_check.json "$EVID"/ || rc=1
cp -f "$W"/smoke/*.json "$EVID"/smoke/ || rc=1
cp -f "$W"/ab/before/eval_r80_seed0.jsonl "$EVID"/ab/ab_before_r80_seed0.jsonl || rc=1
cp -f "$W"/ab/after/eval_r80_seed0.jsonl "$EVID"/ab/ab_after_r80_seed0.jsonl || rc=1
cp -f "$W"/ab/before/eval_r80_seed0.summary.json "$EVID"/ab/ab_before_r80_seed0.summary.json || rc=1
cp -f "$W"/ab/after/eval_r80_seed0.summary.json "$EVID"/ab/ab_after_r80_seed0.summary.json || rc=1
cp -f "$W"/tables/tables.md "$EVID"/tables/tables.md || rc=1
cp -f "$W"/logs/*.out "$EVID"/logs/ || rc=1
cp -f "$W"/scripts/*.sh "$W"/scripts/*.py "$EVID"/scripts/ || rc=1
cp -f "$W"/publish/v800_bomb_BEFORE.py.bak "$EVID"/scripts/v800_bomb_BEFORE.py.txt || rc=1
# the commands record: the surviving main TSV + one row per cell
{ cat "$W"/commands.tsv; cat "$W"/commands-L*-d*-s*.tsv 2>/dev/null | grep -v '^label' ; } \
  > "$EVID"/commands.tsv
echo "publish(no manifest) rc=$rc -> $EVID"
exit $rc
