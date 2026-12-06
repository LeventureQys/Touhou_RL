#!/usr/bin/env bash
# v4.3.3 REPAIR-001 training: 3 policy seeds x 4,000 episodes x 300 decisions.
# The three seeds run as three independent processes (4 parked parents each), so
# the machine sees at most 12 engine processes; every run has its own --tag,
# its own private data dirs under .tmp_v433_repair/work/data/ and its own JSONL.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v433_repair/logs
: > .tmp_v433_repair/logs/train_parallel.stdout
for k in 0 1 2; do
  (
    bash .tmp_v433_repair/exec.sh "train-seed$k" \
      --learner repair --mode train \
      --seeds 13,14,15,16 --policy-seed "$k" \
      --episodes 4000 --decisions 300 \
      --work-dir .tmp_v433_repair/work \
      --out ".tmp_v433_repair/train_seed$k.jsonl" \
      --ckpt ".tmp_v433_repair/armA_repair_seed$k.pt" \
      --tag "v433-train-seed$k"
  ) > ".tmp_v433_repair/logs/train-seed$k.stdout" 2>&1 &
done
wait
echo "=== all three training runs returned"
for k in 0 1 2; do
  echo "----- train-seed$k -----"
  grep -E '^(=== label|\[v432\] DONE|\[v432\] cost|\[v432\] saved policy)' \
    ".tmp_v433_repair/logs/train-seed$k.stdout" || true
done
echo "=== commands.tsv (train rows)"
grep -P '\ttrain-seed' .tmp_v433_repair/commands.tsv || true
echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
