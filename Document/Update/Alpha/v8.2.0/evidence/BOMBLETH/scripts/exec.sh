#!/usr/bin/env bash
# v8.2.0 BOMBLETH-001 execution harness.
# Prereg: Document/Update/Alpha/v8.2.0/PREREGISTRATION_BOMBLETH_001.md (FROZEN).
# One factor: the bomb trigger — L1 lethal<=3px / L2 lethal<=5px / L3 80px (control).
#
# Audio (AGENTS.md 9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own file).
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v820_bomb
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V800=$REPO/tools/rl/v800_bomb.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/arms" "$WORK/smoke" "$WORK/logs" "$WORK/work" "$WORK/publish" \
         "$WORK/ab/before" "$WORK/ab/after"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

run() {
  local label=$1; shift
  local start started_iso end finished_iso rc wall
  start=$(date +%s.%N)
  started_iso=$(date -Is)
  "$@" > "$WORK/logs/${label}.out" 2>&1
  rc=$?
  end=$(date +%s.%N)
  finished_iso=$(date -Is)
  wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$rc" "$wall" "$started_iso" "$finished_iso" "$*" >> "$TSV"
  echo "[$label] rc=$rc wall=${wall}s"
  return $rc
}

collect() {
  local rc=0 job
  for job in $(jobs -p); do wait "$job" || rc=1; done
  return $rc
}

arm_rule() {
  case "$1" in
    L1) echo "lethal3";;
    L2) echo "lethal5";;
    L3) echo "r80";;
    *) echo "?"; return 1;;
  esac
}

cmd=${1:-}
case "$cmd" in
  preflight)
    rc=0
    run assert-start "$PY" "$V800" --mode assert-ckpt --phase start \
      --out "$WORK/ckpt_assertions_start.json" || rc=1
    exit $rc
    ;;
  fidelity)
    run d3-fidelity "$PY" "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v820-fidelity
    ;;
  ab-before)
    run ab-before "$PY" "$V800" --mode eval --bomb-rule r80 \
      --policy-seed 0 --windows 11,12,17,18 --episodes 15 --decisions 300 \
      --out "$WORK/ab/before/eval_r80_seed0.jsonl" \
      --work-dir "$WORK/work" --tag v820-ab-before
    ;;
  ab-after)
    run ab-after "$PY" "$V800" --mode eval --bomb-rule r80 \
      --policy-seed 0 --windows 11,12,17,18 --episodes 15 --decisions 300 \
      --out "$WORK/ab/after/eval_r80_seed0.jsonl" \
      --work-dir "$WORK/work" --tag v820-ab-after
    ;;
  smoke)
    run smoke-l1 "$PY" "$V800" --mode smoke --bomb-rule lethal3 \
      --policy-seed 0 --windows 12 --episodes 4 \
      --out "$WORK/smoke/bomb_smoke_L1.json" \
      --work-dir "$WORK/work" --tag v820-smoke-l1
    ;;
  cell)
    arm=${2:?arm}; budget=${3:?budget}; seed=${4:?seed}
    rule=$(arm_rule "$arm") || exit 64
    # one commands file per cell: 36 concurrent appends to one file would race
    TSV=$WORK/commands-${arm}-d${budget}-s${seed}.tsv
    printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"
    run "eval-${arm}-d${budget}-s${seed}" "$PY" "$V800" --mode eval \
      --bomb-rule "$rule" --arm "$arm" --policy-seed "$seed" \
      --windows 11,12,17,18 \
      --episodes 300 --decisions "$budget" \
      --out "$WORK/arms/eval_${arm}_d${budget}_seed${seed}.jsonl" \
      --work-dir "$WORK/work" --tag "v820-${arm}-d${budget}-s${seed}"
    ;;
  wave)
    shift
    for spec in "$@"; do
      ( IFS=: read -r arm budget seed <<< "$spec"
        exec "$0" cell "$arm" "$budget" "$seed" ) &
    done
    collect
    exit $?
    ;;
  audit)
    rc=0
    run audio-audit "$PY" "$V800" --mode audio-audit --work-dir "$WORK/work" \
      --out "$WORK/audio_audit.json" || rc=1
    run process-audit "$PY" "$V800" --mode process-audit \
      --data-dir-filter "$WORK/work/data/" --out "$WORK/process_residue.json" || rc=1
    exit $rc
    ;;
  final)
    run assert-final "$PY" "$V800" --mode assert-ckpt --phase final \
      --out "$WORK/ckpt_assertions_final.json"
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|ab-before|ab-after|smoke|cell A# budget seed|wave spec...|audit|final}" >&2
    exit 64
    ;;
esac
