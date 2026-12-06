#!/usr/bin/env bash
# .tmp_v470_bcrl/run_negctl.sh
# S-init negative controls: the runner must exit non-zero (never fall back to a
# random init) when --load-policy is missing or shape-mismatched.
# `set +e` on purpose: a non-zero exit here is the *expected* result, and the
# exit code is recorded by exec.sh into commands.tsv.
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90

./.tmp_v470_bcrl/exec.sh negctl-missing-ckpt \
  --learner terminal --mode eval --seeds 11 --policy-seed 0 --episodes 0 \
  --decisions 300 \
  --load-policy .tmp_v470_bcrl/negctl/does_not_exist.pt \
  --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/negctl/missing.jsonl \
  --tag v470-negctl

./.tmp_v470_bcrl/exec.sh negctl-bad-shape \
  --learner terminal --mode eval --seeds 11 --policy-seed 0 --episodes 0 \
  --decisions 300 \
  --load-policy .tmp_v470_bcrl/negctl/bad_shape.pt \
  --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/negctl/bad_shape.jsonl \
  --tag v470-negctl

./.tmp_v470_bcrl/exec.sh negctl-extra-key \
  --learner terminal --mode eval --seeds 11 --policy-seed 0 --episodes 0 \
  --decisions 300 \
  --load-policy .tmp_v470_bcrl/negctl/extra_key.pt \
  --work-dir .tmp_v470_bcrl/work --out .tmp_v470_bcrl/negctl/extra_key.jsonl \
  --tag v470-negctl
