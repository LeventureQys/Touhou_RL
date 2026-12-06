#!/usr/bin/env bash
# v8.11.0 EVENTSAMPLE-001 execution harness.
# Prereg (FROZEN): Document/Update/Alpha/v8.11.0/PREREGISTRATION_EVENTSAMPLE_001.md
# One factor: the sampling distribution — every decision (uniform, v8.6.0/v8.10.0)
# -> the R5 trigger decisions +/- 10 decisions, plus 1/10 of the rest (this round).
#
# Two arms (prereg §1): A = BCE(36) + 0.5 * BCE_bomb(rule); B = BCE(36) only.
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own files).
#
#   ./exec.sh preflight      (pins + engine + the frozen design)
#   ./exec.sh start          (assert-ckpt phase start)
#   ./exec.sh fidelity       (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh project        (design sizing on the v8.6.0 traces; NO engine)
#   ./exec.sh smoke          (20 states, seed0 w13: nearest_all_px/rule_bomb/36 labels)
#   ./exec.sh collect        (12 (seed, window) cells in parallel, 36 labels/state)
#   ./exec.sh stats          (pool + P0 per-segment positive rates; rc 4 if P0 fails)
#   ./exec.sh train          (A/B x 3 seeds + summary)
#   ./exec.sh eval-a         (arm A: 300/600/900 x 3 seeds)
#   ./exec.sh eval-b         (arm B: 600 x 3 seeds)
#   ./exec.sh diagnostics    (offline counts and the bomb-usage table; no test)
#   ./exec.sh audit          (own audio cfgs + own process residue)
#   ./exec.sh final          (assert-ckpt phase final)
#   ./exec.sh publish        (raw evidence -> Document/.../evidence/EVENTSAMPLE)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v8b0_eventsample
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V8B0=$REPO/tools/rl/v8b0_eventsample.py
ENGINE=/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs" "$WORK/eval" "$WORK/ckpt" "$WORK/train" "$WORK/labels" \
        "$WORK/collect" "$WORK/data" "$WORK/runs" "$WORK/work"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

QUOTA=${QUOTA:-834}
MAX_EPISODES=${MAX_EPISODES:-50}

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
  (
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
    echo "$rc" > "$WORK/logs/${label}.rc"
  ) &
}

wait_all() {
  wait
  local bad=0
  for f in "$@"; do
    rc=$(cat "$WORK/logs/${f}.rc" 2>/dev/null || echo 99)
    echo "[exec] $f rc=$rc"
    [ "$rc" = "0" ] || bad=1
  done
  return $bad
}

step_preflight() {
  run preflight $PY "$V8B0" --mode preflight --engine "$ENGINE" \
      --out "$WORK/preflight.json"
}

step_start() {
  run assert-start $PY "$V8B0" --mode assert-ckpt --phase start --engine "$ENGINE" \
      --out "$WORK/ckpt_assertions.json"
}

step_fidelity() {
  run d3-fidelity $PY "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v8b0-fidelity
}

step_project() {
  run project $PY "$V8B0" --mode project --out "$WORK/projection.json"
}

step_smoke() {
  # 20 labelled states of seed0/w13 in their own work dir (never mixed with the
  # 12-cell collect); the stats call is expected to return 4 (P0 cannot pass on
  # 20 states) and is run only to print the per-segment counts.
  run smoke-collect $PY "$V8B0" --mode collect --seed 0 --windows 13 \
      --quota 20 --max-episodes 3 --decisions 300 --engine "$ENGINE" \
      --work-dir "$WORK/smoke_work" --tag v8b0-smoke
  run smoke-stats $PY "$V8B0" --mode stats --work-dir "$WORK/smoke_work" || true
  return 0
}

step_collect() {
  local labels=()
  for s in 0 1 2; do
    for w in 13 14 15 16; do
      label="collect-s${s}-w${w}"
      labels+=("$label")
      launch "$label" $PY "$V8B0" --mode collect --seed "$s" --windows "$w" \
        --quota "$QUOTA" --max-episodes "$MAX_EPISODES" --decisions 300 \
        --engine "$ENGINE" --tag "v8b0-collect-s${s}-w${w}"
    done
  done
  wait_all "${labels[@]}"
}

step_stats() {
  run stats $PY "$V8B0" --mode stats
}

step_train() {
  for arm in A B; do
    for s in 0 1 2; do
      run "train-${arm}-s${s}" $PY "$V8B0" --mode train --arm "$arm" \
          --seed "$s" || return $?
    done
  done
  run train-summary $PY "$V8B0" --mode train-summary
}

step_eval_a() {
  local labels=()
  for d in 300 600 900; do
    for s in 0 1 2; do
      label="eval-A-d${d}-s${s}"
      labels+=("$label")
      launch "$label" $PY "$V8B0" --mode eval --arm A --decisions "$d" \
        --policy-seed "$s" --windows 11,12,17,18 --episodes 300 \
        --engine "$ENGINE" --tag "v8b0-eval-A-d${d}-s${s}"
    done
  done
  wait_all "${labels[@]}"
}

step_eval_b() {
  local labels=()
  for s in 0 1 2; do
    label="eval-B-d600-s${s}"
    labels+=("$label")
    launch "$label" $PY "$V8B0" --mode eval --arm B --decisions 600 \
      --policy-seed "$s" --windows 11,12,17,18 --episodes 300 \
      --engine "$ENGINE" --tag "v8b0-eval-B-d600-s${s}"
  done
  wait_all "${labels[@]}"
}

step_diagnostics() {
  run diagnostics $PY "$V8B0" --mode diagnostics
}

step_audit() {
  run audio-audit $PY "$V8B0" --mode audio-audit
  run process-audit $PY "$V8B0" --mode process-audit
}

step_final() {
  run assert-final $PY "$V8B0" --mode assert-ckpt --phase final \
      --engine "$ENGINE" --out "$WORK/ckpt_assertions_final.json"
}

step_publish() {
  run manifest $PY "$V8B0" --mode manifest --dir "$WORK" \
      --out "$WORK/work_manifest.json"
  run publish $PY "$V8B0" --mode publish
}

case "${1:-}" in
  preflight)   step_preflight ;;
  start)       step_start ;;
  fidelity)    step_fidelity ;;
  project)     step_project ;;
  smoke)       step_smoke ;;
  collect)     step_collect ;;
  stats)       step_stats ;;
  train)       step_train ;;
  eval-a)      step_eval_a ;;
  eval-b)      step_eval_b ;;
  diagnostics) step_diagnostics ;;
  audit)       step_audit ;;
  final)       step_final ;;
  publish)     step_publish ;;
  *) echo "usage: $0 {preflight|start|fidelity|project|smoke|collect|stats|train|eval-a|eval-b|diagnostics|audit|final|publish}" >&2
     exit 2 ;;
esac
