#!/usr/bin/env bash
# v8.3.0 BOMBPOL-001 execution harness.
# Prereg (FROZEN): Document/Update/Alpha/v8.3.0/PREREGISTRATION_BOMBPOL_001.md
# One factor: the action space 18 -> 36 (18 candidates x bomb / no bomb), with
# counterfactual labels on all 36 actions of the SAME 5,166 states.
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own file).
#
#   ./exec.sh preflight     (pins + the 5,166-state recount + engine gate)
#   ./exec.sh start         (assert-ckpt phase start)
#   ./exec.sh fidelity      (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh selfcheck     (S-label: 18/18 at H=600 + 36/36 on a live state)
#   ./exec.sh equiv         (run_episode36 == v800_bomb's loop, on the engine)
#   ./exec.sh collect       (9 DAgger groups in parallel: 36 labels per state)
#   ./exec.sh group S R     (one (seed, round) group, 4 windows)
#   ./exec.sh merge         (pool -> labels_bomb36.jsonl + stats)
#   ./exec.sh train         (3 seeds)
#   ./exec.sh smoke         (a few live episodes before a grid)
#   ./exec.sh cell D S      (one budget x seed eval cell)
#   ./exec.sh grid          (9 cells in parallel)
#   ./exec.sh audit         (own audio cfgs + own process residue)
#   ./exec.sh diagnostics   (offline counts/means/medians; no statistics)
#   ./exec.sh final         (assert-ckpt phase final)
#   ./exec.sh publish       (raw evidence -> Document/.../evidence/BOMBPOL)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v830_bombpol
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V830=$REPO/tools/rl/v830_bombpol.py
EVID=$REPO/Document/Update/Alpha/v8.3.0/evidence/BOMBPOL

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs" "$WORK/eval" "$WORK/ckpt" "$WORK/data"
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

await() {
  local rc=0 job
  for job in $(jobs -p); do wait "$job" || rc=1; done
  return $rc
}

cmd=${1:-}
case "$cmd" in
  preflight)
    run preflight "$PY" "$V830" --mode preflight --out "$WORK/preflight.json"
    ;;
  start)
    run assert-start "$PY" "$V830" --mode assert-ckpt --phase start \
      --out "$WORK/ckpt_assertions.json"
    ;;
  fidelity)
    run d3-fidelity "$PY" "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v830-fidelity
    ;;
  selfcheck)
    run selfcheck "$PY" "$V830" --mode selfcheck \
      --out "$WORK/labeller_selfcheck.json" --tag v830-selfcheck
    ;;
  equiv)
    run equiv "$PY" "$V830" --mode equiv --policy-seed 0 --windows 12 \
      --episodes 4 --decisions 300 --out "$WORK/equiv_check.json" \
      --tag v830-equiv
    ;;
  group)
    seed=${2:?seed}; rnd=${3:?round}
    run "collect-s${seed}-r${rnd}" "$PY" "$V830" --mode collect \
      --seed "$seed" --round "$rnd" --windows 13,14,15,16 \
      --tag "v830-collect-s${seed}-r${rnd}"
    ;;
  collect)
    for seed in 0 1 2; do
      for rnd in 0 1 2; do
        ( run "collect-s${seed}-r${rnd}" "$PY" "$V830" --mode collect \
            --seed "$seed" --round "$rnd" --windows 13,14,15,16 \
            --tag "v830-collect-s${seed}-r${rnd}" ) &
      done
    done
    await
    exit $?
    ;;
  merge)
    run merge "$PY" "$V830" --mode merge --out "$WORK/merge.json"
    ;;
  train)
    rc=0
    for seed in 0 1 2; do
      run "train-s${seed}" "$PY" "$V830" --mode train --seed "$seed" || rc=1
    done
    run train-summary "$PY" "$V830" --mode train-summary \
      --out "$WORK/train_summary.json" || rc=1
    exit $rc
    ;;
  smoke)
    run smoke "$PY" "$V830" --mode smoke --policy-seed 0 --windows 11 \
      --episodes 4 --decisions 300 --out "$WORK/smoke.json" --tag v830-smoke
    ;;
  cell)
    budget=${2:?budget}; seed=${3:?seed}
    run "eval-d${budget}-s${seed}" "$PY" "$V830" --mode eval \
      --decisions "$budget" --policy-seed "$seed" --windows 11,12,17,18 \
      --episodes 300 --out "$WORK/eval/eval_d${budget}_seed${seed}.jsonl" \
      --tag "v830-eval-d${budget}-s${seed}"
    ;;
  grid)
    for budget in 300 600 900; do
      for seed in 0 1 2; do
        ( run "eval-d${budget}-s${seed}" "$PY" "$V830" --mode eval \
            --decisions "$budget" --policy-seed "$seed" --windows 11,12,17,18 \
            --episodes 300 --out "$WORK/eval/eval_d${budget}_seed${seed}.jsonl" \
            --tag "v830-eval-d${budget}-s${seed}" ) &
      done
    done
    await
    exit $?
    ;;
  audit)
    rc=0
    run audio-audit "$PY" "$V830" --mode audio-audit --work-dir "$WORK" \
      --out "$WORK/audio_audit.json" || rc=1
    run process-audit "$PY" "$V830" --mode process-audit \
      --data-dir-filter "$WORK/data/" --out "$WORK/process_residue.json" || rc=1
    exit $rc
    ;;
  diagnostics)
    run diagnostics "$PY" "$V830" --mode diagnostics --work-dir "$WORK" \
      --out "$WORK/diagnostics.json" --usage-out "$WORK/bomb_usage.json"
    ;;
  final)
    run assert-final "$PY" "$V830" --mode assert-ckpt --phase final \
      --out "$WORK/ckpt_assertions_final.json"
    ;;
  publish)
    run publish "$PY" "$V830" --mode publish --work-dir "$WORK" --dir "$EVID"
    ;;
  *)
    echo "usage: $0 {preflight|start|fidelity|selfcheck|equiv|collect|group S R|merge|train|smoke|cell D S|grid|audit|diagnostics|final|publish}" >&2
    exit 64
    ;;
esac
