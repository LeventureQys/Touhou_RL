#!/usr/bin/env bash
# v8.10.0 HAZFIX-001 execution harness.
# Prereg (FROZEN): Document/Update/Alpha/v8.10.0/PREREGISTRATION_HAZFIX_001.md
#
# Replay the v8.6.0 trajectories (same seeds / windows / prefix / behaviour
# policy / stop rule) and record the hazard fields v8.6.0 never stored, then
# reconcile state by state and apply R5's rule to the recovered nearest distance.
# The v8.6.0 36-way labels are REUSED; nothing is relabelled.
#
# Audio (AGENTS.md 9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own file).
#
#   ./exec.sh preflight   (pins + engine + the frozen design)
#   ./exec.sh start       (assert-ckpt phase start)
#   ./exec.sh fidelity    (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh replay      (12 (seed, window) cells in parallel, hazard fields only)
#   ./exec.sh reconcile   (P0 #1: features_sha256_k12 hit rate)
#   ./exec.sh rule-stats  (P0 #2: R5 three-segment positive/negative counts)
#   ./exec.sh p0          (both conditions -> go / S-data)
#   ./exec.sh audit       (own audio cfgs + own process residue)
#   ./exec.sh final       (assert-ckpt phase final)
#   ./exec.sh publish     (raw evidence -> Document/.../evidence/HAZFIX)
#   ./exec.sh merge       (concat the 12 cell files into hazard_fields.jsonl)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v8a0_hazfix
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V8A0=$REPO/tools/rl/v8a0_hazfix.py
ENGINE=/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs" "$WORK/replay" "$WORK/data" "$WORK/runs" "$WORK/work" \
        "$WORK/evidence"

TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

QUOTA=${QUOTA:-420}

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
  echo "[exec] $label rc=$rc wall=${wall}s"
  return $rc
}

launch() {
  local label=$1; shift
  local start started_iso
  start=$(date +%s.%N)
  started_iso=$(date -Is)
  ( "$@" > "$WORK/logs/${label}.out" 2>&1 ) &
  echo "$label $start $started_iso $! $*" >> "$WORK/logs/pids.txt"
}

wait_all() {
  local labels=("$@") label pid start started_iso rc end finished_iso wall
  local line
  local failed=0
  for label in "${labels[@]}"; do
    line=$(grep -m1 "^$label " "$WORK/logs/pids.txt" || true)
    start=$(echo "$line" | awk '{print $2}')
    started_iso=$(echo "$line" | awk '{print $3}')
    pid=$(echo "$line" | awk '{print $4}')
    wait "$pid"
    rc=$?
    end=$(date +%s.%N)
    finished_iso=$(date -Is)
    wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$label" "$rc" "$wall" "$started_iso" "$finished_iso" \
      "$(grep -m1 "^$label " "$WORK/logs/pids.txt" | cut -d' ' -f5-)" >> "$TSV"
    echo "[exec] $label rc=$rc wall=${wall}s"
    if [ "$rc" -ne 0 ]; then failed=$((failed+1)); fi
  done
  rm -f "$WORK/logs/pids.txt"
  return $failed
}

step_preflight() {
  run preflight $PY "$V8A0" --mode preflight --engine "$ENGINE" \
      --work-dir "$WORK"
}

step_start() {
  run assert-start $PY "$V8A0" --mode assert-ckpt --phase start --engine "$ENGINE" \
      --work-dir "$WORK" --out "$WORK/ckpt_assertions.json"
}

step_fidelity() {
  run d3-fidelity $PY "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v8a0-fidelity
}

step_replay() {
  local labels=() s w
  for s in 0 1 2; do
    for w in 13 14 15 16; do
      labels+=("replay-s${s}-w${w}")
      launch "replay-s${s}-w${w}" $PY "$V8A0" --mode replay --seed "$s" \
        --windows "$w" --quota "$QUOTA" --decisions 300 --engine "$ENGINE" \
        --work-dir "$WORK" --tag "v8a0-replay-s${s}-w${w}"
    done
  done
  wait_all "${labels[@]}"
}

step_merge() {
  run merge bash -c "cat $WORK/replay/seed0_w13.jsonl $WORK/replay/seed0_w14.jsonl \
$WORK/replay/seed0_w15.jsonl $WORK/replay/seed0_w16.jsonl \
$WORK/replay/seed1_w13.jsonl $WORK/replay/seed1_w14.jsonl \
$WORK/replay/seed1_w15.jsonl $WORK/replay/seed1_w16.jsonl \
$WORK/replay/seed2_w13.jsonl $WORK/replay/seed2_w14.jsonl \
$WORK/replay/seed2_w15.jsonl $WORK/replay/seed2_w16.jsonl \
> $WORK/evidence/hazard_fields.jsonl"
}

step_reconcile() {
  run reconcile $PY "$V8A0" --mode reconcile --work-dir "$WORK"
}

step_rule_stats() {
  run rule-stats $PY "$V8A0" --mode rule-stats --work-dir "$WORK"
}

step_p0() {
  run p0 $PY "$V8A0" --mode p0 --work-dir "$WORK"
}

step_audit() {
  run audio-audit $PY "$V8A0" --mode audio-audit --work-dir "$WORK"
  run process-audit $PY "$V8A0" --mode process-audit --work-dir "$WORK" \
      --data-dir-filter "$WORK"
}

step_final() {
  run assert-final $PY "$V8A0" --mode assert-ckpt --phase final --engine "$ENGINE" \
      --work-dir "$WORK" --out "$WORK/ckpt_assertions_final.json"
}

step_publish() {
  run publish $PY "$V8A0" --mode publish --work-dir "$WORK" \
      --dir "$REPO/Document/Update/Alpha/v8.10.0/evidence/HAZFIX"
}

case "${1:-}" in
  preflight) step_preflight ;;
  start) step_start ;;
  fidelity) step_fidelity ;;
  replay) step_replay ;;
  merge) step_merge ;;
  reconcile) step_reconcile ;;
  rule-stats) step_rule_stats ;;
  p0) step_p0 ;;
  audit) step_audit ;;
  final) step_final ;;
  publish) step_publish ;;
  *) echo "usage: $0 {preflight|start|fidelity|replay|merge|reconcile|rule-stats|p0|audit|final|publish}" >&2
     exit 2 ;;
esac
rc=$?
echo "[exec] stage ${1:-} rc=$rc"
exit $rc
