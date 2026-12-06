#!/usr/bin/env bash
# v4.4.0 TERM-001 training: 3 policy seeds x 4,000 episodes x 300 decisions.
# The three seeds run as three independent processes (4 parked parents each, so at
# most 12 engine processes of mine); every run has its own --tag, its own private
# data dirs under .tmp_v440_term/work/data/ and its own JSONL.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v440_term/logs
for k in 0 1 2; do
  (
    bash .tmp_v440_term/exec.sh "train-seed$k" \
      --learner terminal --mode train \
      --seeds 13,14,15,16 --policy-seed "$k" \
      --episodes 4000 --decisions 300 \
      --work-dir .tmp_v440_term/work \
      --out ".tmp_v440_term/train_seed$k.jsonl" \
      --ckpt ".tmp_v440_term/term_seed$k.pt" \
      --tag "v440-train-seed$k"
  ) > ".tmp_v440_term/logs/train-seed$k.stdout" 2>&1 &
done
wait
echo "=== all three training runs returned"
for k in 0 1 2; do
  echo "----- train-seed$k -----"
  grep -E '^(=== label|\[v432\] DONE|\[v432\] cost|\[v432\] saved policy)' \
    ".tmp_v440_term/logs/train-seed$k.stdout" || true
done
echo "=== commands.tsv (train rows)"
grep -P '\ttrain-seed' .tmp_v440_term/commands.tsv || true
echo "=== my engine processes: $(pgrep -af th08-modern | grep -c '\.tmp_v440_term' || true)"
