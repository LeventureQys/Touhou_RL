#!/usr/bin/env bash
# v8.4.0 BOMBRULE2-001 execution harness.
# Prereg: Document/Update/Alpha/v8.4.0/PREREGISTRATION_BOMBRULE2_001.md (FROZEN).
# One factor: the bomb rule at a fixed 600-decision budget (R0 control + R1..R5).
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
WORK=$REPO/.tmp_v840_bomb
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V800=$REPO/tools/rl/v800_bomb.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/arms" "$WORK/smoke" "$WORK/logs" "$WORK/work" "$WORK/ab/before" \
         "$WORK/ab/after" "$WORK/d900"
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
    R0) echo "r80";;
    R1) echo "conserve";;
    R2) echo "delay200";;
    R3) echo "double60";;
    R4) echo "wall";;
    R5) echo "staged";;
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
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v840-fidelity
    ;;
  ab-before)
    run ab-before "$PY" "$V800" --mode eval --bomb-rule r80 \
      --policy-seed 0 --windows 11,12,17,18 --episodes 15 --decisions 600 \
      --out "$WORK/ab/before/eval_r80_d600_seed0.jsonl" \
      --work-dir "$WORK/work" --tag v840-ab-before
    ;;
  ab-after)
    run ab-after "$PY" "$V800" --mode eval --bomb-rule r80 \
      --policy-seed 0 --windows 11,12,17,18 --episodes 15 --decisions 600 \
      --out "$WORK/ab/after/eval_r80_d600_seed0.jsonl" \
      --work-dir "$WORK/work" --tag v840-ab-after
    ;;
  smoke)
    arm=${2:?arm}
    rule=$(arm_rule "$arm") || exit 64
    TSV=$WORK/commands-smoke-${arm}.tsv
    printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"
    run "smoke-${arm}" "$PY" "$V800" --mode smoke --bomb-rule "$rule" --arm "$arm" \
      --policy-seed 0 --windows 12 --episodes 4 --decisions 600 \
      --out "$WORK/smoke/bomb_smoke_${arm}.json" \
      --work-dir "$WORK/work" --tag "v840-smoke-${arm}"
    ;;
  cell)
    arm=${2:?arm}; seed=${3:?seed}; budget=${4:-600}
    rule=$(arm_rule "$arm") || exit 64
    # one commands file per cell: 18 concurrent appends to one file would race
    TSV=$WORK/commands-${arm}-d${budget}-s${seed}.tsv
    printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"
    run "eval-${arm}-d${budget}-s${seed}" "$PY" "$V800" --mode eval \
      --bomb-rule "$rule" --arm "$arm" --policy-seed "$seed" \
      --windows 11,12,17,18 --episodes 300 --decisions "$budget" \
      --out "$WORK/arms/eval_${arm}_d${budget}_seed${seed}.jsonl" \
      --work-dir "$WORK/work" --tag "v840-${arm}-d${budget}-s${seed}"
    ;;
  d900)
    arm=${2:?arm}; seed=${3:?seed}
    rule=$(arm_rule "$arm") || exit 64
    TSV=$WORK/commands-${arm}-d900-s${seed}.tsv
    printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"
    run "eval-${arm}-d900-s${seed}" "$PY" "$V800" --mode eval \
      --bomb-rule "$rule" --arm "$arm" --policy-seed "$seed" \
      --windows 11,12,17,18 --episodes 300 --decisions 900 \
      --out "$WORK/arms/eval_${arm}_d900_seed${seed}.jsonl" \
      --work-dir "$WORK/work" --tag "v840-${arm}-d900-s${seed}"
    ;;
  wave)
    shift
    for spec in "$@"; do
      ( IFS=: read -r arm seed budget <<< "$spec"
        exec "$0" cell "$arm" "$seed" "${budget:-600}" ) &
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
    echo "usage: $0 {preflight|fidelity|ab-before|ab-after|smoke R#|cell R# seed [budget]|d900 R# seed|wave spec...|audit|final}" >&2
    exit 64
    ;;
esac
