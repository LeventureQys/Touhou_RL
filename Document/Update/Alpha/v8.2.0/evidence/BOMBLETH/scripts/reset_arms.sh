#!/usr/bin/env bash
# v8.2.0: remove the partial arm files of the aborted first launch (this
# round's own outputs only, `.tmp_v820_bomb/arms`), then relaunch the grid.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
WORK=$PWD/.tmp_v820_bomb
[ -d "$WORK/arms" ] || { echo "no arms dir"; exit 1; }
n=$(ls -1 "$WORK/arms" | wc -l)
rm -f "$WORK"/arms/eval_L*_d*_seed*.jsonl "$WORK"/arms/eval_L*_d*_seed*.summary.json
echo "removed $n partial files from $WORK/arms; left: $(ls -1 "$WORK/arms" | wc -l)"
mv -f "$WORK/logs" "$WORK/logs-aborted-run1" 2>/dev/null
mkdir -p "$WORK/logs"
echo "logs of the aborted first launch kept in $WORK/logs-aborted-run1"
