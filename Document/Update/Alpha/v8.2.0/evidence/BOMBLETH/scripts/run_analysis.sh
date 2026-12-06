#!/usr/bin/env bash
# v8.2.0 — offline analysis chain (no engine): L3 citation, per-(arm,budget)
# audit/diagnostics, markdown tables.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb
PY=/root/v400-venv/bin/python
EVID=$PWD/Document/Update/Alpha/v8.2.0/evidence/BOMBLETH

echo "== 1. L3 (80 px) citation from the v8.1.0 work dir =="
"$PY" "$W/scripts/make_l3_reference.py" || exit 1

echo "== 2. per (arm, budget) audit + diagnostics =="
"$PY" "$W/scripts/analyze.py" --arms-dir "$W/arms" --out-dir "$W" \
  --smoke-dir "$W/smoke" --reference-arm "$W/l3_reference.json" || exit 1

echo "== 3. tables =="
mkdir -p "$W/tables"
"$PY" "$W/scripts/tables.py" --dir "$W" > "$W/tables/tables.md" || exit 1
wc -l "$W/tables/tables.md"
echo done
