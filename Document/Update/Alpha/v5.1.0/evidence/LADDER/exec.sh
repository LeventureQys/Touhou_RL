#!/usr/bin/env bash
# v5.1.0 LADDER-001 execution harness.
#
# Every runner call goes through `run`, which records label / exit code / wall
# clock / start / finish / argv into commands.tsv.  Audio (AGENTS.md §9.3) is
# handled in three places: here (SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY
# unset), in the runner itself (same three lines, plus build_private_data_dir
# regenerating + inspecting th08.cfg before every engine start, fail-closed), and
# in the post-run audit (.tmp_v510_ladder/audit_audio_self.py).
#
#   ./exec.sh fidelity
#   ./exec.sh cfair
#   ./exec.sh constants
#   ./exec.sh train        (3 policy seeds in parallel)
#   ./exec.sh eval         (3 policy seeds in parallel)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v510_ladder
PY=/root/v400-venv/bin/python
RUNNER=$REPO/tools/rl/v432_fork_arm.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO

mkdir -p "$WORK/work"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

run() {
  local label=$1; shift
  local start started_iso end finished_iso rc wall
  start=$(date +%s.%N)
  started_iso=$(date -Is)
  "$@" > "$WORK/log_${label}.out" 2>&1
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
      --work-dir "$WORK/work" --out "$WORK/fidelity_v510.json" --tag v510-fidelity
    ;;
  cfair)
    run cfair-1200 "$PY" "$RUNNER" --mode cfair --seeds 11,12,17,18 \
      --episodes 1200 --decisions 600 \
      --work-dir "$WORK/work" --out "$WORK/cfair_1200.jsonl" --tag v510-cfair
    ;;
  cfair-n)
    # Only for an explicitly authorised expansion of the S-floor baseline
    # (prereg §2.3: "expand C-fair's n or switch baseline").  Not run this round.
    n=${2:-12000}
    run "cfair-${n}" "$PY" "$RUNNER" --mode cfair --seeds 11,12,17,18 \
      --episodes "$n" --decisions 600 \
      --work-dir "$WORK/work" --out "$WORK/cfair_${n}.jsonl" \
      --tag "v510-cfair-${n}"
    ;;
  constants)
    run constants-train "$PY" "$RUNNER" --learner frozen --mode constant \
      --sweep-constants --episodes 1 --decisions 600 --seeds 13,14,15,16 \
      --work-dir "$WORK/work" --out "$WORK/constants_train.jsonl" \
      --tag v510-constants-train &
    p1=$!
    run constants-dev "$PY" "$RUNNER" --learner frozen --mode constant \
      --sweep-constants --episodes 1 --decisions 600 --seeds 11,12,17,18 \
      --work-dir "$WORK/work" --out "$WORK/constants_dev.jsonl" \
      --tag v510-constants-dev &
    p2=$!
    wait $p1; r1=$?
    wait $p2; r2=$?
    exit $(( r1 != 0 || r2 != 0 ))
    ;;
  train)
    rc=0
    for k in 0 1 2; do
      run "train-seed$k" "$PY" "$RUNNER" --learner terminal --mode train \
        --seeds 13,14,15,16 --policy-seed "$k" --episodes 4000 --decisions 600 \
        --work-dir "$WORK/work" --out "$WORK/train_seed$k.jsonl" \
        --ckpt "$WORK/ladder_seed$k.pt" --tag "v510-train-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  eval)
    rc=0
    for k in 0 1 2; do
      run "eval-seed$k" "$PY" "$RUNNER" --learner terminal --mode eval \
        --seeds 11,12,17,18 --policy-seed "$k" --episodes 1200 --decisions 600 \
        --load-policy "$WORK/ladder_seed$k.pt" \
        --work-dir "$WORK/work" --out "$WORK/eval_armA_seed$k.jsonl" \
        --tag "v510-eval-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|cfair|constants|train|eval}" >&2
    exit 64
    ;;
esac
