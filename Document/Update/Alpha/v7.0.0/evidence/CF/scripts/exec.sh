#!/usr/bin/env bash
# v7.0.0 CTRLFREQ-001 execution harness.
#
# Prereg: Document/Update/Alpha/v7.0.0/PREREGISTRATION_CTRLFREQ_001.md
# One factor: --decision-frames in {1,2,4}; the v4.5.0 `S` checkpoints are frozen.
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runners: tools/rl/v432_fork_arm.py::build_private_data_dir
#      regenerates th08.cfg with tools/rl/v400_make_cfg.py, --inspect's the four
#      fields and refuses to start the engine unless all four are 0;
#   3. post-run `./exec.sh audit` decodes every th08.cfg this run created.
#
#   ./exec.sh preflight    (frozen inputs: engine + 3 ckpts + runner hashes before)
#   ./exec.sh fidelity     (D3 gate: v432 --mode fidelity --seeds 12)
#   ./exec.sh ab-before    (both runners, default path, before the change)
#   ./exec.sh ab-after     (both runners, default path, after the change)
#   ./exec.sh eval         (3 frames levels x 3 seeds x 4 dev windows x 300 eps)
#   ./exec.sh audit        (own audio cfgs + own engine process residue)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v700_cf
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V450=$REPO/tools/rl/v450_cf_label.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO

mkdir -p "$WORK/work" "$WORK/logs" "$WORK/ab" "$WORK/eval" "$WORK/publish"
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
    run preflight "$PY" "$WORK/py/assertions.py" --phase start \
      --out "$WORK/ckpt_assertions.json" \
      --expect-v432 c018758b0ecdb8510067bcedb2d0dd543d0e89cf19476d560dfbd3fedb1fb10d \
      --expect-v450 978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420 \
      --work-dir "$WORK"
    ;;
  fidelity)
    run d3-fidelity "$PY" "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v700-fidelity
    ;;
  ab-before|ab-after)
    tag=${cmd#ab-}
    rc=0
    run "ab-v432-$tag" "$PY" "$V432" --mode cfair --policy-seed 0 \
      --seeds 11,12,17,18 --episodes 60 --decisions 300 \
      --out "$WORK/ab/v432_$tag.jsonl" \
      --work-dir "$WORK/work" --tag "v700-ab-v432-$tag" &
    run "ab-v450-$tag" "$PY" "$V450" --mode eval --mode-kind stochastic \
      --seed 0 --episodes 60 --split dev --decisions 300 \
      --ckpt "$REPO/.tmp_v450_cf/ckpt/seed0/round2.pt" \
      --out "$WORK/ab/v450_$tag.jsonl" \
      --work-dir "$WORK/work" --tag "v700-ab-v450-$tag" &
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  eval)
    rc=0
    for frames in 1 2 4; do
      for seed in 0 1 2; do
        decisions=$((600 / frames))
        run "eval-f${frames}-s${seed}" "$PY" "$V450" --mode eval \
          --mode-kind stochastic --seed "$seed" --episodes 300 --split dev \
          --decisions "$decisions" --decision-frames "$frames" \
          --ckpt "$REPO/.tmp_v450_cf/ckpt/seed$seed/round2.pt" \
          --out "$WORK/eval/eval_frames${frames}_seed${seed}.jsonl" \
          --work-dir "$WORK/work" --tag "v700-eval-f${frames}-s${seed}" &
      done
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  audit)
    run audio-audit "$PY" "$V450" --mode audit --work-dir "$WORK/work" \
      --out "$WORK/audio_audit.json"
    ;;
  final-assertions)
    run final-assertions "$PY" "$WORK/py/assertions.py" --phase final \
      --out "$WORK/ckpt_assertions.json" \
      --expect-v432 33235506077308549f7657e359381d8c38b1bf45ba4ede0d802448f2dbf0cede \
      --expect-v450 b7ab0ebeee38df4fcbb5bbbdf5e453edc8e5547abb702473b0c09cb4e90d9947 \
      --work-dir "$WORK"
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|ab-before|ab-after|eval|audit|final-assertions}" >&2
    exit 64
    ;;
esac
