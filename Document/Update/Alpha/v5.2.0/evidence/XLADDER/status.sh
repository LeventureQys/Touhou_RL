#!/usr/bin/env bash
# v5.2.0 XLADDER-001 progress / closing snapshot.
# Prints (a) the tail of every runner log, (b) the artifact sizes, (c) the engine
# process census split into "mine" (--data-dir inside .tmp_v520_x) and "others".
# Read-only; never kills anything.
set -u
REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v520_x
cd "$REPO" || exit 1

echo "=== now: $(date -Is)"
echo "=== 1. commands.tsv"
cat "$WORK/commands.tsv"
echo
echo "=== 2. log tails"
for f in "$WORK"/logs/*.out; do
  [ -f "$f" ] || continue
  echo "--- ${f##*/}"
  tail -n 4 "$f"
done
echo
echo "=== 3. artifacts"
ls -l "$WORK"/*.jsonl "$WORK"/*.json 2>/dev/null
echo
echo "=== 4. engine processes"
total=$(pgrep -af th08-modern 2>/dev/null | grep -c . || true)
mine=$(pgrep -af th08-modern 2>/dev/null | grep -F -- "--data-dir $WORK" | grep -c . || true)
echo "th08-modern_total=$total"
echo "th08-modern_mine=$mine   (assertion: mine == 0 when the round is over)"
pgrep -af th08-modern 2>/dev/null | grep -vF -- "--data-dir $WORK" | sed -n '1,40p'
