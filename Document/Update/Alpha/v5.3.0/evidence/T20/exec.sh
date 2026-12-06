#!/usr/bin/env bash
# v5.3.0 T20-001 execution harness.
#
# Every runner call goes through `run`, which records label / exit code / wall
# clock / start / finish / argv into commands.tsv.  Audio (AGENTS.md §9.3) is
# handled in three places: here (SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY
# unset), in the runner itself (same three lines, plus build_private_data_dir
# regenerating + inspecting th08.cfg before every engine start, fail-closed), and
# in the post-run audit (.tmp_v530_t20/audit_audio_self.py, which writes only
# .tmp_v530_t20/audio_cfg_audit_self.json).
#
#   ./exec.sh preflight
#   ./exec.sh fidelity
#   ./exec.sh train        (policy seeds 0,1,2 in parallel)
#   ./exec.sh eval         (policy seeds 0,1,2 in parallel)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v530_t20
PY=/root/v400-venv/bin/python
RUNNER=$REPO/tools/rl/v432_fork_arm.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO

mkdir -p "$WORK/work" "$WORK/logs"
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

cmd=${1:-}
case "$cmd" in
  preflight)
    run preflight "$PY" "$WORK/preflight.py"
    ;;
  fidelity)
    run d3-fidelity "$PY" "$RUNNER" --mode fidelity --seeds 12 --learner frozen \
      --decisions 600 --work-dir "$WORK/work" --out "$WORK/fidelity_v530.json" \
      --tag v530-fidelity
    ;;
  train)
    rc=0
    for k in 0 1 2; do
      run "train-seed$k" "$PY" "$RUNNER" --learner repair --mode train \
        --seeds 13,14,15,16 --policy-seed "$k" --episodes 4000 --decisions 600 \
        --work-dir "$WORK/work" --out "$WORK/train_seed$k.jsonl" \
        --ckpt "$WORK/t20_seed$k.pt" --tag "v530-train-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  eval)
    rc=0
    for k in 0 1 2; do
      run "eval-seed$k" "$PY" "$RUNNER" --learner repair --mode eval \
        --seeds 11,12,17,18 --policy-seed "$k" --episodes 1200 --decisions 600 \
        --load-policy "$WORK/t20_seed$k.pt" \
        --work-dir "$WORK/work" --out "$WORK/eval_armA_seed$k.jsonl" \
        --tag "v530-eval-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  status)
    cat "$TSV"
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|train|eval|status}" >&2
    exit 64
    ;;
esac
