#!/usr/bin/env bash
# v4.4.0 TERM-001 — A/B equivalence of the *unchanged* learners.
#
# For each of `frozen` (v4.3.2's verbatim block, the default) and `repair`
# (v4.3.3 REPAIR-001), the same 60-episode command is run twice: once with the
# pre-change runner copied to .tmp_v440_term/before_run/v432_fork_arm.py (that
# depth keeps its own `REPO = __file__.parents[2]` pointing at the repo root, so
# it loads the identical observation/model), once with the changed
# tools/rl/v432_fork_arm.py.  Both sides of a pair share one --tag, so the parked
# parents and their private data dirs are the same directories; the only variable
# is the file.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v440_term/logs .tmp_v440_term/ab
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
: > .tmp_v440_term/ab.tsv

run() {  # run <label> <runner> <args...>
  local label="$1"; shift
  local runner="$1"; shift
  local log=".tmp_v440_term/logs/${label}.log"
  local start end wall rc sha
  sha=$(sha256sum "$runner" | cut -d' ' -f1)
  start=$(date +%s.%N)
  /root/v400-venv/bin/python "$runner" "$@" > "$log" 2>&1
  rc=$?
  end=$(date +%s.%N)
  wall=$(awk -v s="$start" -v e="$end" 'BEGIN{printf "%.3f", e-s}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$runner" "$rc" "$wall" "$sha" "$*" >> .tmp_v440_term/ab.tsv
  echo "=== label=$label rc=$rc wall_s=$wall runner=$runner sha=${sha:0:16}"
  grep -E '^\[v432\] (DONE|loaded policy)' "$log" | tail -2
  echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
}

for learner in frozen repair; do
  for side in before after; do
    if [ "$side" = before ]; then
      runner=".tmp_v440_term/before_run/v432_fork_arm.py"
    else
      runner="tools/rl/v432_fork_arm.py"
    fi
    run "ab-${side}-${learner}" "$runner" \
      --learner "$learner" --mode train \
      --seeds 13,14 --policy-seed 0 --episodes 60 --decisions 300 \
      --work-dir .tmp_v440_term/work \
      --out ".tmp_v440_term/ab/ab_${side}_${learner}.jsonl" \
      --ckpt ".tmp_v440_term/ab/ab_${side}_${learner}.pt" \
      --tag "v440-ab-${learner}"
  done
done
echo "=== ab.tsv"
cat .tmp_v440_term/ab.tsv
echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
