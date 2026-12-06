#!/usr/bin/env bash
# v8.16.0 DEATHADJ-001 execution harness.
# Prereg (FROZEN): Document/Update/Alpha/v8.16.0/PREREGISTRATION_DEATHADJ_001.md
# One factor: WHERE the states come from — the R5 trigger neighbourhood of a live
# trajectory (v8.11.0) -> the last N = 20 decisions before a death (this round).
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
#   ./exec.sh recount        (v8.15's critical = 0 / 10,008, recomputed; NO engine)
#   ./exec.sh smoke          (1 death episode + its 3 last states, seed0 w13)
#   ./exec.sh collect        (12 (seed, window) cells in parallel, 20 states/episode)
#   ./exec.sh stats          (pool + P0 critical/diff; rc 4 if P0 fails)
#   ./exec.sh train          (A/B x 3 seeds + summary)
#   ./exec.sh eval-a         (arm A: 300/600/900 x 3 seeds)
#   ./exec.sh eval-b         (arm B: 300/600/900 x 3 seeds)
#   ./exec.sh diagnostics    (offline counts and the bomb-usage table; no test)
#   ./exec.sh audit          (own audio cfgs + own process residue)
#   ./exec.sh final          (assert-ckpt phase final)
#   ./exec.sh publish        (raw evidence -> Document/.../evidence/DEATHADJ)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v8g0_deathadj
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V8G0=$REPO/tools/rl/v8g0_deathadj.py
ENGINE=/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs" "$WORK/eval" "$WORK/ckpt" "$WORK/train" "$WORK/labels" \
        "$WORK/collect" "$WORK/data" "$WORK/runs" "$WORK/work"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

QUOTA=${QUOTA:-167}
MAX_EPISODES=${MAX_EPISODES:-40}
DECISIONS=${DECISIONS:-600}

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
  run preflight $PY "$V8G0" --mode preflight --engine "$ENGINE" \
      --out "$WORK/preflight.json"
}

step_start() {
  run assert-start $PY "$V8G0" --mode assert-ckpt --phase start --engine "$ENGINE" \
      --out "$WORK/ckpt_assertions.json"
}

step_fidelity() {
  run d3-fidelity $PY "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v8g0-fidelity
}

step_recount() {
  run recount-v811 $PY "$V8G0" --mode recount-v811 --out "$WORK/recount_v811.json"
}

step_smoke() {
  # 1 death episode and its last 3 decisions, in their own work dir (never mixed
  # with the 12-cell collect); the stats call is expected to return 4 (P0 cannot
  # pass on 3 states) and is run only to print the P0 numbers.
  run smoke-collect $PY "$V8G0" --mode collect --seed 0 --windows 13 \
      --quota 3 --max-episodes "$MAX_EPISODES" --decisions "$DECISIONS" \
      --engine "$ENGINE" --work-dir "$WORK/smoke_work" --tag v8g0-smoke
  run smoke-stats $PY "$V8G0" --mode stats --work-dir "$WORK/smoke_work" || true
  return 0
}

step_collect() {
  local labels=()
  for s in 0 1 2; do
    for w in 13 14 15 16; do
      label="collect-s${s}-w${w}"
      labels+=("$label")
      launch "$label" $PY "$V8G0" --mode collect --seed "$s" --windows "$w" \
        --quota "$QUOTA" --max-episodes "$MAX_EPISODES" --decisions "$DECISIONS" \
        --engine "$ENGINE" --tag "v8g0-collect-s${s}-w${w}"
    done
  done
  wait_all "${labels[@]}"
}

step_stats() {
  run stats $PY "$V8G0" --mode stats
}

step_train() {
  for arm in A B; do
    for s in 0 1 2; do
      run "train-${arm}-s${s}" $PY "$V8G0" --mode train --arm "$arm" \
          --seed "$s" || return $?
    done
  done
  run train-summary $PY "$V8G0" --mode train-summary
}

step_eval_a() {
  local labels=()
  for d in 300 600 900; do
    for s in 0 1 2; do
      label="eval-A-d${d}-s${s}"
      labels+=("$label")
      launch "$label" $PY "$V8G0" --mode eval --arm A --decisions "$d" \
        --policy-seed "$s" --windows 11,12,17,18 --episodes 300 \
        --engine "$ENGINE" --tag "v8g0-eval-A-d${d}-s${s}"
    done
  done
  wait_all "${labels[@]}"
}

step_eval_b() {
  local labels=()
  for d in 300 600 900; do
    for s in 0 1 2; do
      label="eval-B-d${d}-s${s}"
      labels+=("$label")
      launch "$label" $PY "$V8G0" --mode eval --arm B --decisions "$d" \
        --policy-seed "$s" --windows 11,12,17,18 --episodes 300 \
        --engine "$ENGINE" --tag "v8g0-eval-B-d${d}-s${s}"
    done
  done
  wait_all "${labels[@]}"
}

step_diagnostics() {
  run diagnostics $PY "$V8G0" --mode diagnostics
}

step_audit() {
  run audio-audit $PY "$V8G0" --mode audio-audit
  run process-audit $PY "$V8G0" --mode process-audit
}

step_final() {
  run assert-final $PY "$V8G0" --mode assert-ckpt --phase final \
      --engine "$ENGINE" --out "$WORK/ckpt_assertions_final.json"
}

step_publish() {
  run manifest $PY "$V8G0" --mode manifest --dir "$WORK" \
      --out "$WORK/work_manifest.json"
  run publish $PY "$V8G0" --mode publish
}

case "${1:-}" in
  preflight)   step_preflight ;;
  start)       step_start ;;
  fidelity)    step_fidelity ;;
  recount)     step_recount ;;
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
  *) echo "usage: $0 {preflight|start|fidelity|recount|smoke|collect|stats|train|eval-a|eval-b|diagnostics|audit|final|publish}" >&2
     exit 2 ;;
esac
