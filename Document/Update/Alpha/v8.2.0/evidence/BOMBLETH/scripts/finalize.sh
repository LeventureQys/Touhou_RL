#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 — close-out: final assertions, process residue, offline
# analysis, then publish the raw evidence.  No engine is started here.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
PY=/root/v400-venv/bin/python
TSV=$W/commands.tsv
rc=0

run() {
  local label=$1; shift
  local start started_iso end finished_iso r wall
  start=$(date +%s.%N); started_iso=$(date -Is)
  "$@" > "$W/logs/${label}.out" 2>&1
  r=$?
  end=$(date +%s.%N); finished_iso=$(date -Is)
  wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$r" "$wall" "$started_iso" \
    "$finished_iso" "$*" >> "$TSV"
  echo "[$label] rc=$r wall=${wall}s"
  return $r
}

run assert-final "$PY" tools/rl/v800_bomb.py --mode assert-ckpt --phase final \
  --out "$W/ckpt_assertions_final.json" || rc=1
run process-audit "$PY" tools/rl/v800_bomb.py --mode process-audit \
  --data-dir-filter "$W/work/data/" --out "$W/process_residue.json" || rc=1
run audio-audit "$PY" tools/rl/v800_bomb.py --mode audio-audit \
  --work-dir "$W/work" --out "$W/audio_audit.json" || rc=1
run analysis bash "$W/scripts/run_analysis.sh" || rc=1
run publish bash "$W/scripts/publish_no_manifest.sh" || rc=1
echo "FINALIZE_RC=$rc"
exit $rc
