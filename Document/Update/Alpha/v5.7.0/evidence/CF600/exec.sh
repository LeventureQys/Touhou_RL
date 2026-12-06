#!/usr/bin/env bash
# v5.7.0 CF600-001 execution harness.
#
# Every runner call goes through `run`, which records label / exit code / wall
# clock / start / finish / argv into commands.tsv.
#
# Audio (AGENTS.md §9.3) is handled in three places:
#   1. here: SDL_AUDIODRIVER=dummy and DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runners: tools/rl/v432_fork_arm.py::build_private_data_dir
#      regenerates th08.cfg with tools/rl/v400_make_cfg.py, --inspect's the four
#      fields and refuses to start the engine unless all four are 0;
#   3. post-run: `./exec.sh audit` decodes every th08.cfg this run created and
#      counts this run's own engine processes (residue must be 0).
#
#   ./exec.sh preflight        (hashes of the frozen inputs, v5.2.0 S recount)
#   ./exec.sh fidelity         (D3 gate: v432 --mode fidelity --seeds 12)
#   ./exec.sh selfcheck        (S-label: v570 --mode selfcheck, H = 600)
#   ./exec.sh smoke            (1 state per cell on window 13, cost measurement)
#   ./exec.sh collect          (3 behaviour seeds in parallel, 4 windows each)
#   ./exec.sh train            (3 main seeds + the 2 prereg internal controls)
#   ./exec.sh eval             (3 seeds x greedy/stochastic, 600-decision cap)
#   ./exec.sh merge            (pool per-seed files + label statistics)
#   ./exec.sh diagnostics      (descriptive table, side by side with v5.2.0 S)
#   ./exec.sh audit            (audio cfg self-audit + process count)
#   ./exec.sh publish          (evidence copy + manifest + controls)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v570_cf600
PY=/root/v400-venv/bin/python
RUNNER=$REPO/tools/rl/v432_fork_arm.py
V570=$REPO/tools/rl/v570_cf600.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO

mkdir -p "$WORK/work" "$WORK/logs" "$WORK/labels" "$WORK/ckpt" "$WORK/train" "$WORK/eval"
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

cmd=${1:-}
case "$cmd" in
  preflight)
    run preflight "$PY" "$WORK/py/preflight.py"
    ;;
  fidelity)
    run d3-fidelity "$PY" "$RUNNER" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v570-fidelity
    ;;
  selfcheck)
    run labeller-selfcheck "$PY" "$V570" --mode selfcheck \
      --out "$WORK/labeller_selfcheck.json" \
      --work-dir "$WORK/work" --tag v570-selfcheck
    ;;
  smoke)
    # 1 labelled state per (window, seed=0) cell on window 13; writes to a
    # diagnostic path so it can never be mistaken for production labels.
    run smoke-collect "$PY" "$V570" --mode collect --seed 0 --windows 13 \
      --limit-states 1 --max-episodes-per-cell 4 --horizon 240 \
      --labels-out "$WORK/smoke/labels_smoke.jsonl" \
      --summary-out "$WORK/smoke/collect_smoke.json" \
      --work-dir "$WORK/work" --tag v570-smoke
    ;;
  collect)
    rc=0
    for k in 0 1 2; do
      run "collect-seed$k" "$PY" "$V570" --mode collect --seed "$k" \
        --windows 13,14,15,16 --states-per-cell 200 \
        --max-episodes-per-cell 400 --max-seconds 5400 --horizon 240 \
        --labels-out "$WORK/labels/seed$k/labels_extension.jsonl" \
        --summary-out "$WORK/collect/seed$k.json" \
        --work-dir "$WORK/work" --tag "v570-collect-s$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  train)
    rc=0
    for k in 0 1 2; do
      run "train-seed$k" "$PY" "$V570" --mode train --seed "$k" --pools mixed \
        --new-labels "$WORK/labels_extension.jsonl" \
        --ckpt "$WORK/ckpt/seed$k/round_extension.pt" \
        --out "$WORK/train/seed$k.json" --work-dir "$WORK" || rc=1
    done
    run train-control-base "$PY" "$V570" --mode train --seed 0 --pools base \
      --ckpt "$WORK/ckpt/control_base/round_extension.pt" \
      --out "$WORK/train/control_base.json" --work-dir "$WORK" || rc=1
    run train-control-new "$PY" "$V570" --mode train --seed 0 --pools new \
      --new-labels "$WORK/labels_extension.jsonl" \
      --ckpt "$WORK/ckpt/control_new/round_extension.pt" \
      --out "$WORK/train/control_new.json" --work-dir "$WORK" || rc=1
    exit $rc
    ;;
  eval)
    rc=0
    for kind in stochastic greedy; do
      for k in 0 1 2; do
        run "eval-$kind-seed$k" "$PY" "$V570" --mode eval --mode-kind "$kind" \
          --seed "$k" --episodes 300 --split dev --decisions 600 \
          --ckpt "$WORK/ckpt/seed$k/round_extension.pt" \
          --out "$WORK/eval/eval_${kind}_seed$k.jsonl" \
          --work-dir "$WORK/work" --tag "v570-eval-$kind-seed$k" &
      done
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  control-eval)
    # DESCRIPTIVE ONLY (prereg §1: the two internal controls do not enter P1-P4).
    # Added after the main evaluation because the main arm's endpoint moved a lot;
    # it separates "the base pool is different" from "the new labels changed it".
    rc=0
    for kind in stochastic greedy; do
      for pool in base new; do
        run "controleval-$kind-$pool" "$PY" "$V570" --mode eval --mode-kind "$kind" \
          --seed 0 --episodes 300 --split dev --decisions 600 \
          --ckpt "$WORK/ckpt/control_$pool/round_extension.pt" \
          --out "$WORK/control_eval/eval_${kind}_control_${pool}.jsonl" \
          --work-dir "$WORK/work" --tag "v570-controleval-$kind-$pool" &
      done
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  merge)
    run merge "$PY" "$V570" --mode merge --work-dir "$WORK"
    ;;
  diagnostics)
    run diagnostics "$PY" "$V570" --mode diagnostics --work-dir "$WORK" \
      --decisions 600 --episodes 300 \
      --baseline-work-dir "$REPO/.tmp_v520_x" --out "$WORK/diagnostics.json"
    ;;
  audit)
    run audio-audit "$PY" "$V570" --mode audit --work-dir "$WORK/work" \
      --out "$WORK/audio_audit.json"
    ;;
  publish)
    run publish "$PY" "$V570" --mode publish --work-dir "$WORK"
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|selfcheck|smoke|collect|train|eval|control-eval|merge|diagnostics|audit|publish}" >&2
    exit 64
    ;;
esac
