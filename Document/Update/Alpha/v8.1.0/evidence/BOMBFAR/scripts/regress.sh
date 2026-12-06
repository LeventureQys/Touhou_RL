#!/usr/bin/env bash
# Default-path regression for tools/rl/v800_bomb.py (v8.1.0's only change to it is
# the ``--decisions`` pass-through, default 300).  ``before.jsonl`` was produced
# before the patch with the frozen default arguments; ``after.jsonl`` is produced
# now with the *same* default arguments.  Every episode field except the timing
# fields must be identical.
set -u
REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v810_bomb
PY=/root/v400-venv/bin/python
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO PYTHONUNBUFFERED=1
"$PY" "$REPO/tools/rl/v800_bomb.py" --mode eval --bomb-rule r80 --policy-seed 0 \
  --windows 12 --episodes 3 \
  --out "$WORK/regress/after.jsonl" --work-dir "$WORK/work" \
  --tag v810-regress-after
rc=$?
"$PY" "$WORK/scripts/regress_check.py" \
  --before "$WORK/regress/before.jsonl" --after "$WORK/regress/after.jsonl" \
  --out "$WORK/regress/default_path_equivalence.json"
rc2=$?
echo "eval_rc=$rc check_rc=$rc2"
[ "$rc" -eq 0 ] && [ "$rc2" -eq 0 ]
