#!/usr/bin/env bash
# .tmp_v470_bcrl/run_controls.sh
# Two validity controls for the surprising dev result (1/3,600).  Neither is a
# judged arm; both exist so the dev numbers can be read without guessing.
#
#  (1) zero-step control: evaluate v4.5.0's supervision checkpoint with THIS
#      round's runner and no learning at all (--episodes 1200, mode eval).
#      If this reproduces v4.5.0's own stochastic dev rate (~13.44%), the harness
#      is fine and the difference is caused by the RL fine-tuning; if it does
#      not, the harness itself differs from v4.5.0's eval script.
#  (2) determinism recompute: rerun the 300 dev-window-17 episodes of RL seed 1
#      and compare them record by record with eval_armA_seed1.jsonl.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v470_bcrl/logs

pids=()

for k in 0 1 2; do
  ( ./.tmp_v470_bcrl/exec.sh "zerostep-seed${k}" \
      --learner terminal --mode eval --seeds 11,12,17,18 \
      --policy-seed "$k" --episodes 1200 --decisions 300 \
      --load-policy ".tmp_v450_cf/ckpt/seed${k}/round2.pt" \
      --work-dir .tmp_v470_bcrl/work \
      --out ".tmp_v470_bcrl/zerostep_eval_seed${k}.jsonl" \
      --tag "v470-zerostep-seed${k}" ) \
    > ".tmp_v470_bcrl/logs/exec-zerostep-seed${k}.log" 2>&1 &
  pids+=($!)
  echo "launched zerostep-seed${k} pid=$! at $(date -Is)"
done

( ./.tmp_v470_bcrl/exec.sh detcheck-seed1-w17 \
    --learner terminal --mode eval --seeds 17 \
    --policy-seed 1 --episodes 300 --decisions 300 \
    --load-policy .tmp_v470_bcrl/bcrl_seed1.pt \
    --work-dir .tmp_v470_bcrl/work \
    --out .tmp_v470_bcrl/detcheck_seed1_w17.jsonl \
    --tag v470-detcheck-seed1w17 ) \
  > .tmp_v470_bcrl/logs/exec-detcheck-seed1-w17.log 2>&1 &
pids+=($!)
echo "launched detcheck-seed1-w17 pid=$! at $(date -Is)"

fail=0
for pid in "${pids[@]}"; do
  wait "$pid"
  rc=$?
  echo "waited pid=$pid rc=$rc at $(date -Is)"
  [ "$rc" -ne 0 ] && fail=1
done
echo "CONTROLS done fail=$fail"
grep -E '^(zerostep|detcheck)' .tmp_v470_bcrl/commands.tsv | awk -F'\t' \
  '{printf "%-20s rc=%s wall_s=%s\n", $1, $2, $3}'
echo "pgrep th08-modern (mine): $(pgrep -af th08-modern | grep -c '\.tmp_v470_bcrl' || true)"
exit "$fail"
