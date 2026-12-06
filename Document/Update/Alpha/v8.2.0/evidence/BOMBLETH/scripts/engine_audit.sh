#!/usr/bin/env bash
# v8.2.0: engine process accounting (per data dir, state) — residue diagnosis.
set -u
echo "== $(date -Is) =="
ps -eo pid,stat,etimes,rss,args | grep '[t]h08-modern' | grep .tmp_v820_bomb \
 | awk '{print $2, $3, $4, $NF}' | sort | uniq -c | sort -rn | head -20
echo "-- by state --"
ps -eo stat,args | grep '[t]h08-modern' | grep .tmp_v820_bomb \
 | awk '{print substr($1,1,1)}' | sort | uniq -c
echo "-- by data dir --"
ps -eo args | grep '[t]h08-modern' | grep .tmp_v820_bomb \
 | sed 's/.*--data-dir //' | awk '{print $1}' | sort | uniq -c | sort -rn | head -20
echo "-- total --"
ps -eo args | grep '[t]h08-modern' | grep -c .tmp_v820_bomb || true
echo "-- my cells --"
ps -eo pid,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb | grep 'mode eval' | sed 's/.*--tag //' | sort
