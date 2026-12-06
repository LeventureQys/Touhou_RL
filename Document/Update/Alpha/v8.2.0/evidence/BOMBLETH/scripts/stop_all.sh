#!/usr/bin/env bash
# v8.2.0 — stop EVERYTHING this round has in flight (driver, cells, engines),
# then leave the host to this round's narrowed 12-cell set.
# Only `.tmp_v820_bomb` processes are selected; no `pkill -f`.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
W=$PWD/.tmp_v820_bomb

for round in 1 2 3 4 5; do
  drv=$(ps -eo pid,args | grep '[p]ool_grid.sh' | awk '{print $1}')
  [ -n "$drv" ] && kill -TERM $drv 2>/dev/null
  eng=$(ps -eo pid,args | grep '[t]h08-modern' | grep tmp_v820_bomb | awk '{print $1}')
  [ -n "$eng" ] && kill -TERM $eng 2>/dev/null
  py=$(ps -eo pid,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb \
       | grep 'mode eval' | awk '{print $1}')
  [ -n "$py" ] && kill -TERM $py 2>/dev/null
  sleep 2
  ncell=$(ps -eo args | grep '[v]800_bomb.py' | grep tmp_v820_bomb | grep -c 'mode eval' || true)
  neng=$(ps -eo args | grep '[t]h08-modern' | grep -c .tmp_v820_bomb || true)
  echo "round $round: cells=$ncell engines=$neng"
  [ "$ncell" = "0" ] && [ "$neng" = "0" ] && break
done
echo "--- after ---"
ps -eo args | grep '[v]800_bomb.py' | grep -c tmp_v820_bomb || true
ps -eo args | grep '[t]h08-modern' | grep -c .tmp_v820_bomb || true
echo "other round engines: $(ps -eo args | grep '[t]h08-modern' | grep -vc .tmp_v820_bomb || true)"
echo "--- complete cells kept ---"
for f in "$W"/arms/*.summary.json; do
  [ -f "$f" ] || continue
  grep -q '"status": "complete"' "$f" && basename "$f" .summary.json
done
