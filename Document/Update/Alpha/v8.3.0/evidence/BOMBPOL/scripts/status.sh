#!/usr/bin/env bash
# Read-only status of the v8.3.0 round: processes, logs, labels.
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
echo "== now $(date -Is) load $(cut -d' ' -f1-3 /proc/loadavg)"
echo "== my collect pythons: $(pgrep -f 'tools/rl/v830_bombpol.py --mode collect' | wc -l)"
echo "== my engines: $(pgrep -af th08-modern | grep -c tmp_v830_bombpol)"
echo "== chain: $(pgrep -f 'bash chain.sh' | wc -l)"
echo "== labels rows: $(cat labels/seed*/labels_round*.jsonl.partial 2>/dev/null | wc -l)"
echo "== driver log:"
tail -6 logs/collect-driver.log
echo "== per group (last 2 lines):"
for f in logs/collect-s0-r0.out logs/collect-s0-r1.out logs/collect-s0-r2.out \
         logs/collect-s1-r0.out logs/collect-s1-r1.out logs/collect-s1-r2.out \
         logs/collect-s2-r0.out logs/collect-s2-r1.out logs/collect-s2-r2.out; do
  if [ -f "$f" ]; then
    echo "-- $f"
    tail -2 "$f"
  fi
done
echo "== data dirs:"
ls -d data/v830-collect-* 2>/dev/null | head -12
echo "== score.dat shas in my data dirs (first 4):"
for d in $(ls -d data/v830-collect-*/w13 2>/dev/null | head -4); do
  sha256sum "$d/score.dat" 2>/dev/null
done
