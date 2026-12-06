#!/usr/bin/env bash
# v8.16.0 DEATHADJ-001 **REDO (v8g0r2)** execution harness.
#
#   trajectory budget = 900 decisions (1,800 frames, 30 s)   <- the redo's fix
#   label horizons    = H = 120 / 240 / 600 for every state   <- the H sweep
#   loop              = seed(0,1,2) x window(11,12,17,18) x episode(0..199)
#   window skip       = after 10 consecutive non-death episodes
#   target            = >= 600 states per horizon (12 cells x 50)
#
# Audio (AGENTS.md §9.3), three layers:
#   1. this script: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec2.sh audit` decodes every th08.cfg this round created.
#
#   ./exec2.sh preflight      pins + engine + the frozen design
#   ./exec2.sh start          assert-ckpt phase start (4abee069/a93746bb/c69960fc)
#   ./exec2.sh fidelity       D3 gate: v432 --mode fidelity --seeds 12 (5 gates)
#   ./exec2.sh recount        v8.15's critical = 0 / 10,008, recomputed; NO engine
#   ./exec2.sh smoke          1 death episode + 3 states + the H-nesting check
#   ./exec2.sh collect        12 (seed, window) cells in parallel, 50 states each
#   ./exec2.sh stats          pool + the P0 numbers per horizon (rc 4 = S-nodiff)
#   ./exec2.sh train          A/B x 3 seeds + summary (only if a horizon passes)
#   ./exec2.sh eval-a|eval-b  300/600/900 x 3 seeds x 4 windows x 300 episodes
#   ./exec2.sh diagnostics    offline counts and the bomb-usage table; no test
#   ./exec2.sh audit          own audio cfgs + own process residue
#   ./exec2.sh final          assert-ckpt phase final
#   ./exec2.sh publish        raw evidence -> Document/.../evidence/DEATHADJ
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

QUOTA=${QUOTA:-50}
MAX_EPISODES=${MAX_EPISODES:-200}
DECISIONS=${DECISIONS:-900}
VERIFY_H=${VERIFY_H:-1}
RUNPREFIX=${RUNPREFIX:-2}
TAGPREFIX=${TAGPREFIX:-v8g0r2}
CELLS=${CELLS:-"0:11 0:12 0:17 0:18 1:11 1:12 1:17 1:18 2:11 2:12 2:17 2:18"}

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
  run preflight2 $PY "$V8G0" --mode preflight --engine "$ENGINE" \
      --out "$WORK/preflight.json"
}

step_start() {
  run assert-start2 $PY "$V8G0" --mode assert-ckpt --phase start \
      --engine "$ENGINE" --out "$WORK/ckpt_assertions.json"
}

step_fidelity() {
  run d3-fidelity2 $PY "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v8g0r2-fidelity
}

step_recount() {
  run recount-v811-2 $PY "$V8G0" --mode recount-v811 \
      --out "$WORK/recount_v811.json"
}

step_smoke() {
  # exactly one death episode's worth of states (quota 3 of the 20 sampled
  # decisions) + the direct H=120 / H=240 comparison of the first state.
  # stats is expected to return 4 (3 states cannot pass P0); run only to print.
  local rc=0
  run smoke2-collect $PY "$V8G0" --mode collect --seed 0 --windows 11 \
      --quota 3 --max-episodes "$MAX_EPISODES" --decisions "$DECISIONS" \
      --verify-h 1 --engine "$ENGINE" --work-dir "$WORK/smoke2_work" \
      --tag v8g0r2-smoke || rc=$?
  run smoke2-stats $PY "$V8G0" --mode stats --work-dir "$WORK/smoke2_work" || true
  return $rc
}

step_collect() {
  local labels=() pair s w label
  for pair in $CELLS; do
    s=${pair%%:*}
    w=${pair##*:}
    label="collect${RUNPREFIX}-s${s}-w${w}"
    labels+=("$label")
    launch "$label" $PY "$V8G0" --mode collect --seed "$s" --windows "$w" \
      --quota "$QUOTA" --max-episodes "$MAX_EPISODES" --decisions "$DECISIONS" \
      --verify-h "$VERIFY_H" --engine "$ENGINE" \
      --tag "${TAGPREFIX}-collect-s${s}-w${w}"
  done
  wait_all "${labels[@]}"
}

step_stats() {
  run stats${RUNPREFIX} $PY "$V8G0" --mode stats
}

step_train() {
  local h=${1:-0}
  for arm in A B; do
    for s in 0 1 2; do
      run "train2-${arm}-s${s}" $PY "$V8G0" --mode train --arm "$arm" \
          --seed "$s" --horizon "$h" || return $?
    done
  done
  run train2-summary $PY "$V8G0" --mode train-summary
}

eval_grid() {
  local arm=$1
  local labels=() d s label
  for d in 300 600 900; do
    for s in 0 1 2; do
      label="eval2-${arm}-d${d}-s${s}"
      labels+=("$label")
      launch "$label" $PY "$V8G0" --mode eval --arm "$arm" --decisions "$d" \
        --policy-seed "$s" --windows 11,12,17,18 --episodes 300 \
        --engine "$ENGINE" --tag "v8g0r2-eval-${arm}-d${d}-s${s}"
    done
  done
  wait_all "${labels[@]}"
}

step_eval_a() { eval_grid A; }
step_eval_b() { eval_grid B; }

step_diagnostics() {
  run diagnostics2 $PY "$V8G0" --mode diagnostics
}

step_audit() {
  run audio-audit2 $PY "$V8G0" --mode audio-audit
  run process-audit2 $PY "$V8G0" --mode process-audit
}

step_final() {
  run assert-final2 $PY "$V8G0" --mode assert-ckpt --phase final \
      --engine "$ENGINE" --out "$WORK/ckpt_assertions_final.json"
}

step_publish() {
  run manifest2 $PY "$V8G0" --mode manifest --dir "$WORK" \
      --out "$WORK/work_manifest.json"
  run publish2 $PY "$V8G0" --mode publish
}

case "${1:-}" in
  preflight)   step_preflight ;;
  start)       step_start ;;
  fidelity)    step_fidelity ;;
  recount)     step_recount ;;
  smoke)       step_smoke ;;
  collect)     step_collect ;;
  stats)       step_stats ;;
  train)       step_train "${2:-0}" ;;
  eval-a)      step_eval_a ;;
  eval-b)      step_eval_b ;;
  diagnostics) step_diagnostics ;;
  audit)       step_audit ;;
  final)       step_final ;;
  publish)     step_publish ;;
  *) echo "usage: $0 {preflight|start|fidelity|recount|smoke|collect|stats|train [H]|eval-a|eval-b|diagnostics|audit|final|publish}" >&2
     exit 2 ;;
esac
