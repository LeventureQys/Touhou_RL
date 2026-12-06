#!/usr/bin/env bash
# v5.5.0 THRESH-001 execution harness.
#
# Every runner call goes through `run`, which records label / exit code / wall
# clock / start / finish / argv into commands.tsv.
#
# Audio (AGENTS.md §9.3) is handled in three places: here (SDL_AUDIODRIVER=dummy,
# DISPLAY/WAYLAND_DISPLAY unset), in the runner itself (same three lines in
# main(), plus build_private_data_dir regenerating and --inspect-ing th08.cfg
# before every engine start, fail-closed), and in the post-run audit
# (.tmp_v550_th/audit_audio_self.py, which writes only
# .tmp_v550_th/audio_cfg_audit_self.json and touches no existing audit JSON).
#
#   ./exec.sh ab          A/B equivalence: frozen/repair/terminal, before vs after
#   ./exec.sh fidelity    D3 gate (--mode fidelity --seeds 12 --learner frozen)
#   ./exec.sh train       policy seeds 0,1,2 in parallel, --learner thresh
#   ./exec.sh eval        policy seeds 0,1,2 in parallel, --learner thresh
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v550_th
PY=/root/v400-venv/bin/python
RUNNER=$REPO/tools/rl/v432_fork_arm.py
BEFORE=$WORK/before_run/v432_fork_arm.py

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

# one A/B pair for one learner: identical argv on both sides, only the file moves
ab_one() {
  local learner=$1 side=$2 runner=$3
  local tag="v550-ab-${side}-${learner}"
  run "ab-${side}-${learner}" "$PY" "$runner" \
    --learner "$learner" --mode train \
    --seeds 13,14,15,16 --policy-seed 0 --episodes 60 --decisions 600 \
    --work-dir "$WORK/work" \
    --out "$WORK/ab/ab_${side}_${learner}.jsonl" \
    --ckpt "$WORK/ab/ab_${side}_${learner}.pt" \
    --tag "$tag"
}

cmd=${1:-}
case "$cmd" in
  ab)
    rc=0
    for learner in frozen repair terminal; do
      ab_one "$learner" before "$BEFORE" || rc=1
      ab_one "$learner" after  "$RUNNER" || rc=1
    done
    exit $rc
    ;;
  fidelity)
    run d3-fidelity "$PY" "$RUNNER" --mode fidelity --seeds 12 --learner frozen \
      --decisions 600 --work-dir "$WORK/work" --out "$WORK/fidelity_v550.json" \
      --tag v550-fidelity
    ;;
  train)
    rc=0
    for k in 0 1 2; do
      run "train-seed$k" "$PY" "$RUNNER" --learner thresh --mode train \
        --seeds 13,14,15,16 --policy-seed "$k" --episodes 4000 --decisions 600 \
        --work-dir "$WORK/work" --out "$WORK/train_seed$k.jsonl" \
        --ckpt "$WORK/thresh_seed$k.pt" --tag "v550-train-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  eval)
    rc=0
    for k in 0 1 2; do
      run "eval-seed$k" "$PY" "$RUNNER" --learner thresh --mode eval \
        --seeds 11,12,17,18 --policy-seed "$k" --episodes 1200 --decisions 600 \
        --load-policy "$WORK/thresh_seed$k.pt" \
        --work-dir "$WORK/work" --out "$WORK/eval_armA_seed$k.jsonl" \
        --tag "v550-eval-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  status)
    cat "$TSV"
    ;;
  *)
    echo "usage: $0 {ab|fidelity|train|eval|status}" >&2
    exit 64
    ;;
esac
