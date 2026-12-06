#!/usr/bin/env bash
# v8.2.0 read-only status: grid progress rate, memory, residue.
set -u
W=/mnt/d/WorkShop/Touhou_RL/.tmp_v820_bomb
echo "== $(date -Is) =="
echo "load: $(cut -d' ' -f1-3 /proc/loadavg)"
free -g | awk 'NR==2{print "mem: used="$3"G avail="$7"G"}'
swapon --show 2>/dev/null | tail -2
echo "my engines: $(ps -eo args | grep '[t]h08-modern' | grep -c .tmp_v820_bomb || true)"
echo "my cells  : $(ps -eo pid,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb | grep -c 'mode eval' || true)"
echo "other engines: $(ps -eo args | grep '[t]h08-modern' | grep -vc .tmp_v820_bomb || true)"
ps -eo rss,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb \
  | awk '{s+=$1; n++} END {if(n>0) printf "my python: n=%d avg_mb=%.0f total_gb=%.1f\n", n, s/n/1024, s/1024/1024}'
echo "jsonl files: $(ls -1 "$W"/arms/*.jsonl 2>/dev/null | wc -l) / 36 complete: $(grep -l 'status=complete' "$W"/logs/eval-L*.out 2>/dev/null | wc -l)"
echo "-- per-cell progress (episodes done / 1200 total) --"
tot=0
for f in "$W"/logs/eval-L*.out; do
  [ -f "$f" ] || continue
  base=$(basename "$f" .out)
  n=$(grep -o 'episodes, survived=' "$f" | wc -l)
  ep=$(grep -oE '^\[v800\]   L[123] s[0-9] w[0-9]+: [0-9]+/[0-9]+ episodes' "$f" | tail -1 | grep -oE '[0-9]+/[0-9]+ episodes' || true)
  done_flag=$(grep -c 'status=complete' "$f" || true)
  [ "$done_flag" != "0" ] && ep="COMPLETE"
  printf '  %-18s %s\n' "$base" "${ep:-starting}"
done
