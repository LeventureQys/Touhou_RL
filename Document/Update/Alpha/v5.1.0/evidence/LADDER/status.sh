#!/usr/bin/env bash
# v5.1.0 LADDER-001 process snapshot.
#
# The assertion this round can actually verify is "no engine process of MINE":
# the machine also carries another agent's v5.0.0 run (.tmp_v500_reg), so the
# global count is not 0 and must not be touched.  The match is on `--data-dir`
# under this round's directory, not on the bare directory name, because the
# `bash -lc` wrapper that runs this script also contains the string.
set -u
cd /mnt/d/WorkShop/Touhou_RL || exit 1
MINE=$(pgrep -af th08-modern | grep -F -- '--data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v510_ladder' | wc -l)
TOTAL=$(pgrep -af th08-modern | grep -c . || true)
{
  echo "checked_at: $(date -Is)"
  echo "th08-modern_total: $TOTAL"
  echo "th08-modern_mine: $MINE"
  echo "--- mine (must be empty) ---"
  pgrep -af th08-modern | grep -F -- '--data-dir /mnt/d/WorkShop/Touhou_RL/.tmp_v510_ladder' || true
  echo "--- all th08-modern command lines ---"
  pgrep -af th08-modern || true
  echo "--- data dirs of mine that exist ---"
  find .tmp_v510_ladder -name th08.cfg 2>/dev/null | sort
} > .tmp_v510_ladder/status.txt 2>&1
echo "mine=$MINE total=$TOTAL -> .tmp_v510_ladder/status.txt"
exit $(( MINE != 0 ))
