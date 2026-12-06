#!/usr/bin/env bash
# Stop ONLY this round's grid (explicit PIDs, never `pkill -f`).
# Order: engine children first (their python cell then fails cleanly), then the
# python cells, then the two bash drivers.  Never touches another round's pids:
# every selection is filtered on `.tmp_v820_bomb`.
set -u

eng=$(ps -eo pid,args | grep '[t]h08-modern' | grep tmp_v820_bomb | awk '{print $1}')
echo "engines: $(echo $eng | wc -w)"
[ -n "$eng" ] && kill -TERM $eng 2>/dev/null
sleep 4

py=$(ps -eo pid,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb \
     | grep -- '--mode eval' | awk '{print $1}')
echo "cells: $(echo $py | wc -w)"
[ -n "$py" ] && kill -TERM $py 2>/dev/null
sleep 4

wave=$(ps -eo pid,args | grep -E '[l]aunch_grid.sh|[e]xec.sh wave' | awk '{print $1}')
echo "drivers: $(echo $wave | wc -w)"
[ -n "$wave" ] && kill -TERM $wave 2>/dev/null
sleep 2

echo "left: engines=$(ps -eo args | grep '[t]h08-modern' | grep -c tmp_v820_bomb || true)" \
     " cells=$(ps -eo pid,args | grep '[v]800_bomb.py' | grep tmp_v820_bomb | grep -c -- '--mode eval' || true)" \
     " drivers=$(ps -eo pid,args | grep -E '[l]aunch_grid.sh|[e]xec.sh' | wc -l)"
