#!/usr/bin/env bash
# Rebuild the labelled unified diffs and the combined runner.diff of
# v7.0.0 CTRLFREQ-001 (the round's only code change: --decision-frames).
set -eu
REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v700_cf
OUT=$REPO/Document/Update/Alpha/v7.0.0/evidence/CF
mkdir -p "$OUT"

diff -u --label a/tools/rl/v432_fork_arm.py --label b/tools/rl/v432_fork_arm.py \
  "$WORK/py/v432_fork_arm.py.orig" "$REPO/tools/rl/v432_fork_arm.py" \
  > "$OUT/runner_v432.diff" || true
diff -u --label a/tools/rl/v450_cf_label.py --label b/tools/rl/v450_cf_label.py \
  "$WORK/py/v450_cf_label.py.orig" "$REPO/tools/rl/v450_cf_label.py" \
  > "$OUT/runner_v450.diff" || true
cp "$OUT/runner_v432.diff" "$WORK/py/v432.diff"
cp "$OUT/runner_v450.diff" "$WORK/py/v450.diff"

B432=$(sha256sum "$WORK/py/v432_fork_arm.py.orig" | cut -d' ' -f1)
A432=$(sha256sum "$REPO/tools/rl/v432_fork_arm.py" | cut -d' ' -f1)
B450=$(sha256sum "$WORK/py/v450_cf_label.py.orig" | cut -d' ' -f1)
A450=$(sha256sum "$REPO/tools/rl/v450_cf_label.py" | cut -d' ' -f1)
S432=$(wc -c < "$REPO/tools/rl/v432_fork_arm.py")
S450=$(wc -c < "$REPO/tools/rl/v450_cf_label.py")

{
  echo "# v7.0.0 CTRLFREQ-001 — the round's only code change: --decision-frames"
  echo "#"
  echo "# Two runners, one new switch each (type=int, default 2 = DECISION_FRAMES)."
  echo "# Additive only: every hunk below either adds the flag / its help, threads the"
  echo "# value through run_episode's per-decision frame loop, or records it in the"
  echo "# summary.  The default path was A/B'd at 60/60 (v432) and 240/240 (v450)"
  echo "# episode records after normalising wall_s / spawn_ms / engine pid."
  echo "#"
  echo "# tools/rl/v432_fork_arm.py"
  echo "#   before sha256 $B432"
  echo "#   after  sha256 $A432"
  echo "#   after  bytes  $S432"
  echo "#"
  echo "# tools/rl/v450_cf_label.py"
  echo "#   before sha256 $B450"
  echo "#   after  sha256 $A450"
  echo "#   after  bytes  $S450"
  echo "#"
  echo "# Diff summary (lines added/removed, per file):"
  echo "#   v432: +$(grep -c '^+' "$OUT/runner_v432.diff") -$(grep -c '^-' "$OUT/runner_v432.diff") (incl. +++/--- headers)"
  echo "#   v450: +$(grep -c '^+' "$OUT/runner_v450.diff") -$(grep -c '^-' "$OUT/runner_v450.diff") (incl. +++/--- headers)"
  echo "#   removed lines are docstring/signature lines that were replaced in place;"
  echo "#   no pre-existing executable line lost its behaviour."
  echo
  cat "$OUT/runner_v432.diff"
  echo
  cat "$OUT/runner_v450.diff"
} > "$OUT/runner.diff"

echo "runner.diff written: $(wc -c < "$OUT/runner.diff") bytes"
