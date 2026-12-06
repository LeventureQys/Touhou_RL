#!/usr/bin/env bash
# .tmp_v470_bcrl/run_e2e_init.sh
# End-to-end form of the §2 init assertion: run the *real* runner CLI with
# --load-policy <v4.5.0 ckpt> and --episodes 0, then dump the policy it would
# have trained on (--ckpt).  0 episodes => no update => the dumped state_dict is
# the runner's initial policy verbatim.  v470_init_assert.py --e2e-dir compares it
# per tensor against the source checkpoint (max|dparam| must be 0.0).
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
mkdir -p .tmp_v470_bcrl/e2e_init
for k in 0 1 2; do
  ./.tmp_v470_bcrl/exec.sh "e2e-init-seed${k}" \
    --learner terminal --mode eval --seeds 11,12,17,18 --policy-seed "$k" \
    --episodes 0 --decisions 300 \
    --load-policy ".tmp_v450_cf/ckpt/seed${k}/round2.pt" \
    --ckpt ".tmp_v470_bcrl/e2e_init/ep0_seed${k}.pt" \
    --work-dir .tmp_v470_bcrl/work \
    --out ".tmp_v470_bcrl/e2e_init/ep0_seed${k}.jsonl" \
    --tag v470-e2e-init
  echo "rc=$? for seed${k}"
done
