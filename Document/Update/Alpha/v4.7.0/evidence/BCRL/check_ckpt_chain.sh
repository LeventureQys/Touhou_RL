#!/usr/bin/env bash
# .tmp_v470_bcrl/check_ckpt_chain.sh — the sha256 chain train -> eval
set -uo pipefail
cd /mnt/d/WorkShop/Touhou_RL || exit 90
echo "=== train logs: saved policy sha256 (first 16 hex, as the runner prints it)"
for k in 0 1 2; do
  line=$(grep -o 'saved policy -> .*' ".tmp_v470_bcrl/logs/train-seed${k}.log" | tail -1)
  echo "seed${k}: ${line}"
done
echo
echo "=== files on disk"
sha256sum .tmp_v470_bcrl/bcrl_seed0.pt .tmp_v470_bcrl/bcrl_seed1.pt \
          .tmp_v470_bcrl/bcrl_seed2.pt
echo
echo "=== eval logs: loaded policy line (path + sha256 prefix)"
for k in 0 1 2; do
  line=$(grep -o 'loaded policy .*' ".tmp_v470_bcrl/logs/eval-armA-seed${k}.log" | tail -1)
  echo "seed${k}: ${line}"
done
echo
echo "=== training summaries: arm.loaded_policy.sha256 (full)"
/root/v400-venv/bin/python - <<'PY'
import json
import pathlib
work = pathlib.Path(".tmp_v470_bcrl/work/runs")
for k in range(3):
    for tag in (f"v470-train-seed{k}", f"v470-eval-armA-seed{k}"):
        p = work / tag / "summary.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        loaded = (d.get("arm") or {}).get("loaded_policy") or {}
        print(f"{tag}: path={loaded.get('path')} sha256={loaded.get('sha256')}")
PY
