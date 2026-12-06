#!/usr/bin/env bash
# v8.3.0 BOMBPOL-001 — per-minute contention/progress record.
# The round runs beside other Alpha rounds on the same 20-core box; this file is
# the raw record of what the machine was doing while the labels were collected.
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
OUT=contention.tsv
if [ ! -f "$OUT" ]; then
  printf 'timestamp\tstates_collected\tload1\tload5\tn_engine_procs\tn_my_engine_procs\n' > "$OUT"
fi
while true; do
  ts=$(date -Is)
  partial=$(cat labels/seed*/labels_round*.jsonl.partial 2>/dev/null | wc -l)
  done_states=$(cat labels/seed*/labels_round*.jsonl 2>/dev/null | wc -l)
  total=$((partial + done_states))
  read -r l1 l5 _ < /proc/loadavg
  n_eng=$(pgrep -c -f 'th08-modern' 2>/dev/null || true)
  n_mine=$(pgrep -af 'th08-modern' 2>/dev/null | grep -c 'tmp_v830_bombpol')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$ts" "$total" "$l1" "$l5" \
    "${n_eng:-0}" "${n_mine:-0}" >> "$OUT"
  sleep 60
done
