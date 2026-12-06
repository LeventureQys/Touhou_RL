#!/usr/bin/env bash
# .tmp_v470_bcrl/run_train_all.sh
# v4.7.0 BCRL-001 §2: 3 RL seeds x 4,000 episodes x 300 decisions, each seed
# starting from v4.5.0's supervision checkpoint seed<k>/round2.pt.
# Only the initialisation differs from v4.4.0: --learner terminal, lr 3e-3
# (runner default, no --lr flag) and every other flag are identical to
# v4.4.0's train commands.
# The three seeds run as three independent processes, exactly as in v4.4.0;
# each has its own --tag (own private data dirs, own runs/<tag>/summary.json).
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v470_bcrl/logs

overall_start=$(date +%s.%N)
pids=()
labels=()
for k in 0 1 2; do
  label="train-seed${k}"
  labels+=("$label")
  ( ./.tmp_v470_bcrl/exec.sh "$label" \
      --learner terminal --mode train --seeds 13,14,15,16 \
      --policy-seed "$k" --episodes 4000 --decisions 300 \
      --load-policy ".tmp_v450_cf/ckpt/seed${k}/round2.pt" \
      --work-dir .tmp_v470_bcrl/work \
      --out ".tmp_v470_bcrl/train_seed${k}.jsonl" \
      --ckpt ".tmp_v470_bcrl/bcrl_seed${k}.pt" \
      --tag "v470-train-seed${k}" ) \
    > ".tmp_v470_bcrl/logs/exec-train-seed${k}.log" 2>&1 &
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
echo "TRAIN_ALL done overall_wall_s=$overall_wall fail=$fail"
grep '^train-seed' .tmp_v470_bcrl/commands.tsv | awk -F'\t' \
  '{printf "%-14s rc=%s wall_s=%s\n", $1, $2, $3}'
echo "pgrep th08-modern (mine): $(pgrep -af th08-modern | grep -c '\.tmp_v470_bcrl' || true)"
exit "$fail"
