#!/usr/bin/env bash
# v5.6.0 CURR-001 execution harness.
#
# Every runner call goes through `run`, which records label / exit code / wall
# clock / start / finish / argv into commands.tsv.
#
# Audio (AGENTS.md §9.3) is handled in three places: here (SDL_AUDIODRIVER=dummy,
# DISPLAY/WAYLAND_DISPLAY unset), in the runner itself (same three lines in
# main(), plus build_private_data_dir regenerating and --inspect-ing th08.cfg
# before every engine start, fail-closed), and in the post-run audit
# (.tmp_v560_curr/audit_audio_self.py, which writes only
# .tmp_v560_curr/audio_cfg_audit_self.json and touches no existing audit JSON).
#
#   ./exec.sh ab-before  A/B reference side: frozen/repair/terminal/thresh on the
#                        UNMODIFIED runner snapshot (.tmp_v560_curr/before_run/)
#   ./exec.sh ab-after   the same four commands on the modified tools/ runner
#   ./exec.sh fidelity   D3 gate (--mode fidelity --seeds 12 --learner frozen)
#   ./exec.sh train      policy seeds 0,1,2 in parallel, --learner curr
#   ./exec.sh eval       policy seeds 0,1,2 in parallel, --learner curr
#   ./exec.sh status     dump commands.tsv
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v560_curr
PY=/root/v400-venv/bin/python
RUNNER=$REPO/tools/rl/v432_fork_arm.py
BEFORE=$WORK/before_run/v432_fork_arm.py
LEARNERS_AB="frozen repair terminal thresh"

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO

mkdir -p "$WORK/work" "$WORK/logs" "$WORK/ab"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

run() {
  local label=$1; shift
  local start started_iso end finished_iso rc wall
  start=$(date +%s.%N)
  started_iso=$(date -Is)
  "$@" > "$WORK/logs/log_${label}.out" 2>&1
  rc=$?
  end=$(date +%s.%N)
  finished_iso=$(date -Is)
  wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$rc" "$wall" "$started_iso" "$finished_iso" "$*" >> "$TSV"
  echo "[$label] rc=$rc wall=${wall}s"
  return $rc
}

# one A/B half for one learner: identical argv on both sides, only the file moves
ab_one() {
  local learner=$1 side=$2 runner=$3
  local tag="v560-ab-${side}-${learner}"
  run "ab-${side}-${learner}" "$PY" "$runner" \
    --learner "$learner" --mode train \
    --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 \
    --work-dir "$WORK/work" \
    --out "$WORK/ab/ab_${side}_${learner}.jsonl" \
    --ckpt "$WORK/ab/ab_${side}_${learner}.pt" \
    --tag "$tag"
}

ab_side() {
  local side=$1 runner=$2 rc=0
  for learner in $LEARNERS_AB; do
    ab_one "$learner" "$side" "$runner" || rc=1
  done
  return $rc
}

cmd=${1:-}
case "$cmd" in
  ab-before) ab_side before "$BEFORE" ;;
  ab-after)  ab_side after  "$RUNNER" ;;
  fidelity)
    run d3-fidelity "$PY" "$RUNNER" --mode fidelity --seeds 12 --learner frozen \
      --decisions 600 --work-dir "$WORK/work" --out "$WORK/fidelity_v560.json" \
      --tag v560-fidelity
    ;;
  train)
    rc=0
    for k in 0 1 2; do
      run "train-seed$k" "$PY" "$RUNNER" --learner curr --mode train \
        --seeds 13,14,15,16 --policy-seed "$k" --episodes 4000 --decisions 600 \
        --work-dir "$WORK/work" --out "$WORK/train_seed$k.jsonl" \
        --ckpt "$WORK/curr_seed$k.pt" --tag "v560-train-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  eval)
    rc=0
    for k in 0 1 2; do
      run "eval-seed$k" "$PY" "$RUNNER" --learner curr --mode eval \
        --seeds 11,12,17,18 --policy-seed "$k" --episodes 1200 --decisions 600 \
        --load-policy "$WORK/curr_seed$k.pt" \
        --work-dir "$WORK/work" --out "$WORK/eval_armA_seed$k.jsonl" \
        --tag "v560-eval-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  status)
    cat "$TSV"
    ;;
  *)
    echo "usage: $0 {ab-before|ab-after|fidelity|train|eval|status}" >&2
    exit 64
    ;;
esac
