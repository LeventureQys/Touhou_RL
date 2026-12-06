#!/usr/bin/env bash
# v4.4.0 TERM-001 dev evaluation: 3 policy seeds x 4 dev windows x 300 = 1,200
# episodes per seed (--episodes is the TOTAL, 4 windows x 300 = 1,200), each seed
# its own process, --tag, private data dirs and JSONL.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v440_term/logs
for k in 0 1 2; do
  (
    bash .tmp_v440_term/exec.sh "eval-seed$k" \
      --learner terminal --mode eval \
      --seeds 11,12,17,18 --policy-seed "$k" \
      --episodes 1200 --decisions 300 \
      --load-policy ".tmp_v440_term/term_seed$k.pt" \
      --work-dir .tmp_v440_term/work \
      --out ".tmp_v440_term/eval_armA_seed$k.jsonl" \
      --tag "v440-eval-seed$k"
  ) > ".tmp_v440_term/logs/eval-seed$k.stdout" 2>&1 &
done
wait
echo "=== all three evaluation runs returned"
for k in 0 1 2; do
  echo "----- eval-seed$k -----"
  grep -E '^(=== label|\[v432\] (DONE|cost|loaded policy))' \
    ".tmp_v440_term/logs/eval-seed$k.stdout" || true
done
echo "=== commands.tsv (eval rows)"
grep -P '\teval-seed' .tmp_v440_term/commands.tsv || true
echo "=== my engine processes: $(pgrep -af th08-modern | grep -c '\.tmp_v440_term' || true)"
