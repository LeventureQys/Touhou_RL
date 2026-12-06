#!/usr/bin/env bash
# one-line status of the eval grid: finished cells, episodes so far, own engines
set -u
cd /mnt/d/WorkShop/Touhou_RL
WD=.tmp_v850_distill
echo "== $(date -Is) =="
echo "cells with summary: $(ls "$WD"/eval/*.summary.json 2>/dev/null | wc -l)/9"
for f in "$WD"/eval/*.summary.json; do
  [ -e "$f" ] || continue
  /root/v400-venv/bin/python - "$f" <<'PY'
import json,sys
d=json.load(open(sys.argv[1]))
print(f"  {sys.argv[1].split('/')[-1]}: status={d['status']} survived={d.get('survived_total')}/{d.get('episodes_total')} wall={d.get('wall_s')}s")
PY
done
echo "-- per-cell progress (episodes written) --"
for f in "$WD"/eval/*.jsonl; do
  [ -e "$f" ] || continue
  printf "  %-28s %5s episodes\n" "$(basename "$f")" "$(wc -l < "$f")"
done
echo "-- own engine processes: $(pgrep -af th08-modern | grep -c "$WD") (all on box: $(pgrep -c th08-modern)) --"
tail -n 2 "$WD"/logs/eval-*.out 2>/dev/null | tail -20
uptime
