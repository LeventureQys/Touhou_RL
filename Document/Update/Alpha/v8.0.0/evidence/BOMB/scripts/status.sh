#!/usr/bin/env bash
# Progress of the v8.0.0 BOMB-001 arm grid (read-only).
cd /mnt/d/WorkShop/Touhou_RL || exit 1
echo "--- files"
ls -la .tmp_v800_bomb/arms/ | tail -n +2 | awk '{print $5, $9}'
echo "--- engine processes (all)"
pgrep -c -f th08-modern || echo 0
echo "--- python runners"
pgrep -af 'v800_bomb.py --mode eval' | grep -c 'mode eval' || echo 0
echo "--- ticks per cell (each tick = 50 episodes done)"
for f in .tmp_v800_bomb/logs/eval-A*-s*.out; do
  [ -f "$f" ] || continue
  printf '%s %s\n' "$(basename "$f" .out)" "$(grep -c 'episodes,' "$f" 2>/dev/null || true)"
done
echo "--- windows finished per cell"
for f in .tmp_v800_bomb/logs/eval-A*-s*.out; do
  [ -f "$f" ] || continue
  printf '%s %s\n' "$(basename "$f" .out)" "$(grep -c 'survived [0-9]*/' "$f" 2>/dev/null || true)"
done
echo "--- errors so far"
grep -l -e FAILED -e Traceback .tmp_v800_bomb/logs/eval-A*-s*.out 2>/dev/null || echo none
