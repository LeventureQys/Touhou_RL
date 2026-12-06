#!/usr/bin/env bash
# v4.3.3 REPAIR-001 dev evaluation: 3 policy seeds x 4 dev windows x 300 episodes
# (= 1,200 records per seed; the runner's --episodes is the TOTAL over the rotated
# windows, as v4.3.2 confirmed).  Each seed loads its own trained checkpoint.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v433_repair/logs
for k in 0 1 2; do
  (
    bash .tmp_v433_repair/exec.sh "eval-seed$k" \
      --learner repair --mode eval \
      --seeds 11,12,17,18 --policy-seed "$k" \
      --episodes 1200 --decisions 300 \
      --work-dir .tmp_v433_repair/work \
      --load-policy ".tmp_v433_repair/armA_repair_seed$k.pt" \
      --out ".tmp_v433_repair/eval_armA_seed$k.jsonl" \
      --tag "v433-eval-seed$k"
  ) > ".tmp_v433_repair/logs/eval-seed$k.stdout" 2>&1 &
done
wait
echo "=== all three eval runs returned"
for k in 0 1 2; do
  echo "----- eval-seed$k -----"
  grep -E '^(=== label|\[v432\] loaded policy|\[v432\] DONE|\[v432\] cost)' \
    ".tmp_v433_repair/logs/eval-seed$k.stdout" || true
done
echo "=== commands.tsv (eval rows)"
grep -P '\teval-seed' .tmp_v433_repair/commands.tsv || true
echo "=== pgrep th08-modern: $(pgrep -c th08-modern || true)"
