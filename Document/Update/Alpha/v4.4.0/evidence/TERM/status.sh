#!/usr/bin/env bash
# .tmp_v440_term/status.sh — process/audio/CPU bookkeeping for v4.4.0 TERM-001.
# Prints only counts and paths so nothing depends on shell quoting.
cd /mnt/d/WorkShop/Touhou_RL || exit 90
echo "nproc=$(nproc)"
echo "loadavg=$(cat /proc/loadavg)"
all=$(pgrep -af th08-modern | wc -l)
mine=$(pgrep -af th08-modern | grep -c '\.tmp_v440_term')
echo "th08-modern_total=$all"
echo "th08-modern_mine=$mine"
echo "--- other agents' data dirs (not mine, must not be touched):"
pgrep -af th08-modern | grep -v '\.tmp_v440_term' | sed -e 's/.*--data-dir *//' -e 's/ .*//'
echo "--- my data dirs currently in use (should be none after a run):"
pgrep -af th08-modern | grep '\.tmp_v440_term' | sed -e 's/.*--data-dir *//' -e 's/ .*//'
echo "--- cfg audit of my own private data dirs:"
/root/v400-venv/bin/python .tmp_v440_term/audit_audio_self.py --quiet 2>/dev/null | tail -3
