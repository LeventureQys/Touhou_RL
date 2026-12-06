#!/usr/bin/env bash
# Stop only THIS round's collect processes and their engines, by exact PID.
# (`pkill -f` is forbidden in this round: it can hit another agent's run.)
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
echo "[stop] $(date -Is) collecting PIDs"
pids=$(pgrep -f 'tools/rl/v830_bombpol.py --mode collect' | tr '\n' ' ')
echo "[stop] python: $pids"
for pid in $pids; do
  kill -TERM "$pid" 2>/dev/null
done
sleep 3
for pid in $(pgrep -f 'tools/rl/v830_bombpol.py --mode collect'); do
  kill -9 "$pid" 2>/dev/null
done
sleep 2
engines=$(pgrep -af 'th08-modern' | grep 'tmp_v830_bombpol' | awk '{print $1}')
echo "[stop] engines of this round: $engines"
for pid in $engines; do
  kill -TERM "$pid" 2>/dev/null
done
sleep 3
for pid in $(pgrep -af 'th08-modern' | grep 'tmp_v830_bombpol' | awk '{print $1}'); do
  kill -9 "$pid" 2>/dev/null
done
sleep 2
echo "[stop] left: python=$(pgrep -f 'tools/rl/v830_bombpol.py --mode collect' | wc -l) engines=$(pgrep -af 'th08-modern' | grep -c tmp_v830_bombpol)"
