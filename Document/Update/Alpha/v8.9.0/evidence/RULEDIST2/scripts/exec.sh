#!/usr/bin/env bash
# v8.9.0 RULEDIST2-001: run one command, time it, append one row to commands.tsv.
# usage: exec.sh LABEL command [args...]
set -u
cd /mnt/d/WorkShop/Touhou_RL
LABEL="$1"; shift
LOG_DIR=.tmp_v890_ruledist/logs
mkdir -p "$LOG_DIR"
T0=$(date +%s.%N)
STARTED=$(date -Is)
"$@" > "$LOG_DIR/$LABEL.out" 2>&1
RC=$?
T1=$(date +%s.%N)
FINISHED=$(date -Is)
WALL=$(awk -v a="$T0" -v b="$T1" 'BEGIN{printf "%.3f", b-a}')
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$LABEL" "$RC" "$WALL" "$STARTED" "$FINISHED" "$*" >> .tmp_v890_ruledist/commands.tsv
echo "[exec] $LABEL rc=$RC wall=${WALL}s"
exit "$RC"
