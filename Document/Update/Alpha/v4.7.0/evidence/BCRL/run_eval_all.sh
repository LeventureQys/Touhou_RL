#!/usr/bin/env bash
# .tmp_v470_bcrl/run_eval_all.sh
# v4.7.0 BCRL-001 dev evaluation: 3 RL seeds x 4 dev windows x 300 = 1,200/seed
# (--episodes is the TOTAL; the schedule rotates over the 4 windows).
# Identical to v4.4.0's eval commands except --load-policy now points at this
# round's own fine-tuned checkpoint.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v470_bcrl/logs

overall_start=$(date +%s.%N)
pids=()
labels=()
for k in 0 1 2; do
  label="eval-armA-seed${k}"
  labels+=("$label")
  ( ./.tmp_v470_bcrl/exec.sh "$label" \
      --learner terminal --mode eval --seeds 11,12,17,18 \
      --policy-seed "$k" --episodes 1200 --decisions 300 \
      --load-policy ".tmp_v470_bcrl/bcrl_seed${k}.pt" \
      --work-dir .tmp_v470_bcrl/work \
      --out ".tmp_v470_bcrl/eval_armA_seed${k}.jsonl" \
      --tag "v470-eval-armA-seed${k}" ) \
    > ".tmp_v470_bcrl/logs/exec-eval-armA-seed${k}.log" 2>&1 &
  pids+=($!)
  echo "launched ${label} pid=$! at $(date -Is)"
done

fail=0
for index in "${!pids[@]}"; do
  wait "${pids[$index]}"
  rc=$?
  echo "waited ${labels[$index]} wrapper_rc=$rc at $(date -Is)"
  [ "$rc" -ne 0 ] && fail=1
done

overall_end=$(date +%s.%N)
overall_wall=$(awk -v s="$overall_start" -v e="$overall_end" \
  'BEGIN{printf "%.3f", e-s}')
echo "EVAL_ALL done overall_wall_s=$overall_wall fail=$fail"
grep '^eval-armA' .tmp_v470_bcrl/commands.tsv | awk -F'\t' \
  '{printf "%-18s rc=%s wall_s=%s\n", $1, $2, $3}'
echo "pgrep th08-modern (mine): $(pgrep -af th08-modern | grep -c '\.tmp_v470_bcrl' || true)"
exit "$fail"
