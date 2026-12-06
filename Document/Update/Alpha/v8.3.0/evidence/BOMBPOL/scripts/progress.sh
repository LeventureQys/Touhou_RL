#!/usr/bin/env bash
# Which collect groups are done, how many states, and how fast.
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
echo "now $(date -Is)"
done_rows=$(cat labels/seed*/labels_round*.jsonl 2>/dev/null | wc -l)
part_rows=$(cat labels/seed*/labels_round*.jsonl.partial 2>/dev/null | wc -l)
echo "done rows   : $done_rows"
echo "partial rows: $part_rows"
echo "total       : $((done_rows + part_rows)) / 5166"
echo "== per group:"
for f in labels/seed0/labels_round0.jsonl labels/seed0/labels_round1.jsonl \
         labels/seed0/labels_round2.jsonl labels/seed1/labels_round0.jsonl \
         labels/seed1/labels_round1.jsonl labels/seed1/labels_round2.jsonl \
         labels/seed2/labels_round0.jsonl labels/seed2/labels_round1.jsonl \
         labels/seed2/labels_round2.jsonl; do
  if [ -f "$f" ]; then
    echo "  done    $f $(wc -l < "$f")"
  elif [ -f "$f.partial" ]; then
    echo "  RUNNING $f.partial $(wc -l < "$f.partial")"
  else
    echo "  missing $f"
  fi
done
echo "== collect processes:"
pgrep -af 'tools/rl/v830_bombpol.py --mode collect' | sed 's#.*v830_bombpol.py#v830_bombpol.py#'
echo "== load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "== last labels line in each running group:"
grep -h 'w1[3-6] d' logs/collect-s*-r*.out 2>/dev/null | tail -4
