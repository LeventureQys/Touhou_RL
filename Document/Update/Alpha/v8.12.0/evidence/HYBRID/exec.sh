#!/usr/bin/env bash
# v8.12.0 HYBRID-001 execution harness.
# Prereg (FROZEN): Document/Update/Alpha/v8.12.0/PREREGISTRATION_HYBRID_001.md
# One factor: where the bomb bit comes from.
#   H1 = the v8.6.0 36-action policy's own bomb head          (control)
#   H2 = the SAME policy's candidate head + the external R5 rule  (main arm)
#   H3 = the v8.3.0 36-action policy      + the external R5 rule
# Zero training, zero collection.
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own file).
#
#   ./exec.sh preflight    (pins + engine + checkpoints + R5 thresholds)
#   ./exec.sh start        (assert-ckpt phase start)
#   ./exec.sh fidelity     (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh smoke        (ONE episode of H2, seed0/w13, 300 decisions)
#   ./exec.sh crosscheck   (H1's code path must reproduce v8.6.0's rows)
#   ./exec.sh adopt-h1     (H1 = the completed v8.6.0 eval grid)
#   ./exec.sh w1           (H2 d600 x 3 seeds + H3 d600 x 3 seeds)
#   ./exec.sh w2           (H2 d300 x 3 + H3 d300 x 3)
#   ./exec.sh w3           (H2 d900 x 3 + H3 d900 x 3)
#   ./exec.sh diag         (offline counts/means/medians + bomb usage)
#   ./exec.sh verdict      (P1-P5: Clopper-Pearson + one-sided Fisher)
#   ./exec.sh audit        (own audio cfgs + own process residue)
#   ./exec.sh final        (assert-ckpt phase final)
#   ./exec.sh publish      (raw evidence -> Document/.../v8.12.0/evidence/HYBRID)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v8c0_hybrid
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V8C0=$REPO/tools/rl/v8c0_hybrid.py
ENGINE=${ENGINE:-/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern}

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs" "$WORK/eval" "$WORK/data" "$WORK/runs" "$WORK/work"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"
CONT=$WORK/contention.tsv
[ -f "$CONT" ] || printf 'iso\tengines_total\tengines_own\tnote\n' > "$CONT"

contention() {
  local iso total own
  iso=$(date -Is)
  total=$(ps -eo args | grep -c '[t]h08-modern' || true)
  own=$(ps -eo args | grep '[t]h08-modern' | grep -c "v8c0" || true)
  printf '%s\t%s\t%s\t%s\n' "$iso" "$total" "$own" "$1" >> "$CONT"
}

run() {
  local label=$1; shift
  local start started_iso end finished_iso rc wall
  contention "start:$label"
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
  run preflight $PY "$V8C0" --mode preflight --engine "$ENGINE" \
      --out "$WORK/preflight.json"
}

step_start() {
  run assert-start $PY "$V8C0" --mode assert-ckpt --phase start \
      --engine "$ENGINE" --out "$WORK/ckpt_assertions.json"
}

step_fidelity() {
  run d3-fidelity $PY "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v8c0-fidelity
}

step_smoke() {
  run smoke $PY "$V8C0" --mode smoke --arm H2 --policy-seed 0 --windows 13 \
      --decisions 300 --episodes 1 --engine "$ENGINE" \
      --out "$WORK/smoke.json" --tag v8c0-smoke-H2-s0-w13
}

step_crosscheck() {
  run crosscheck $PY "$V8C0" --mode crosscheck --arm H1 --policy-seed 0 \
      --decisions 600 --windows 11 --episodes 20 --engine "$ENGINE" \
      --out "$WORK/crosscheck.json" --tag v8c0-crosscheck-H1-s0-d600-w11
}

step_adopt_h1() {
  run adopt-h1 $PY "$V8C0" --mode adopt-h1 --out "$WORK/h1_adoption.json"
}

step_eval_wave() {
  local budgets=$1
  local labels=()
  for d in $budgets; do
    for arm in H2 H3; do
      for s in 0 1 2; do
        label="eval-${arm}-d${d}-s${s}"
        labels+=("$label")
        launch "$label" $PY "$V8C0" --mode eval --arm "$arm" --decisions "$d" \
          --policy-seed "$s" --windows 11,12,17,18 --episodes "$EPISODES" \
          --engine "$ENGINE" --out "$WORK/eval/eval_${arm}_d${d}_seed${s}.jsonl" \
          --tag "v8c0-eval-${arm}-d${d}-s${s}"
      done
    done
  done
  wait_all "${labels[@]}"
}

step_w1() { EPISODES=${EPISODES:-6} step_eval_wave "600"; }
step_w2() { EPISODES=${EPISODES:-6} step_eval_wave "300"; }
step_w3() { EPISODES=${EPISODES:-6} step_eval_wave "900"; }
step_all() { EPISODES=${EPISODES:-6} step_eval_wave "600 300 900"; }

# H2s: the supervising agent's stochastic arm (P1's verdict arm).  The episode
# cap is the protocol's 300; the run is stopped by wall clock if it needs the
# machine back, and mode_eval flushes a partial summary after every window.
step_h2s() {
  local d=${BUDGETS_OVERRIDE:-600}
  local labels=()
  for s in 0 1 2; do
    label="eval-H2s-d${d}-s${s}"
    labels+=("$label")
    launch "$label" $PY "$V8C0" --mode eval --arm H2s --decisions "$d" \
      --policy-seed "$s" --windows 11,12,17,18 --episodes "${EPISODES:-300}" \
      --engine "$ENGINE" --out "$WORK/eval/eval_H2s_d${d}_seed${s}.jsonl" \
      --tag "v8c0-eval-H2s-d${d}-s${s}"
  done
  wait_all "${labels[@]}"
}

step_diag() {
  run diagnostics $PY "$V8C0" --mode diagnostics --out "$WORK/diagnostics.json" \
      --usage-out "$WORK/bomb_usage.json"
}

step_verdict() {
  run verdict $PY "$V8C0" --mode verdict --out "$WORK/verdict.json"
}

step_audit() {
  run audio-audit $PY "$V8C0" --mode audio-audit --work-dir "$WORK" \
      --out "$WORK/audio_audit.json"
  run process-audit $PY "$V8C0" --mode process-audit --out "$WORK/process_residue.json"
}

step_final() {
  run assert-final $PY "$V8C0" --mode assert-ckpt --phase final \
      --engine "$ENGINE" --out "$WORK/ckpt_assertions_final.json"
}

step_publish() {
  run publish $PY "$V8C0" --mode publish --out ""
}

contention "session-start"
case "${1:-}" in
  preflight) step_preflight ;;
  start) step_start ;;
  fidelity) step_fidelity ;;
  smoke) step_smoke ;;
  crosscheck) step_crosscheck ;;
  adopt-h1) step_adopt_h1 ;;
  w1) step_w1 ;;
  w2) step_w2 ;;
  w3) step_w3 ;;
  all) step_all ;;
  h2s) step_h2s ;;
  diag) step_diag ;;
  verdict) step_verdict ;;
  audit) step_audit ;;
  final) step_final ;;
  publish) step_publish ;;
  *) echo "usage: $0 {preflight|start|fidelity|smoke|crosscheck|adopt-h1|w1|w2|w3|all|diag|verdict|audit|final|publish}" >&2
     exit 2 ;;
esac
rc=$?
echo "[exec] stage ${1:-} rc=$rc"
exit $rc
