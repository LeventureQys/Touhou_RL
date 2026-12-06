#!/usr/bin/env bash
# Re-run one collect group on a brand-new private data dir.
#
# Why: `build_private_data_dir` never overwrites a file that is already there, so
# a data dir reused from an aborted attempt keeps the `score.dat` that attempt's
# engine wrote.  The (seed, window) RESET hash of such a dir no longer equals the
# recorded one and `walk_prefix` refuses to start (FidelityError, §2.3 first
# checkpoint).  A fresh tag = a fresh dir seeded from the read-only source.
#
#   ./retry_group.sh SEED ROUND
set -u
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
seed=${1:?seed}
rnd=${2:?round}
PY=/root/v400-venv/bin/python
export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=/mnt/d/WorkShop/Touhou_RL
export PYTHONUNBUFFERED=1
tag="v830-collect-s${seed}-r${rnd}-retry1"
tsv=commands.tsv
start=$(date +%s.%N)
started_iso=$(date -Is)
"$PY" /mnt/d/WorkShop/Touhou_RL/tools/rl/v830_bombpol.py --mode collect \
  --seed "$seed" --round "$rnd" --windows 13,14,15,16 \
  --tag "$tag" \
  --labels-out "labels/seed${seed}/labels_round${rnd}.jsonl" \
  --summary-out "collect/seed${seed}/round${rnd}.json" \
  > "logs/collect-s${seed}-r${rnd}-retry1.out" 2>&1
rc=$?
end=$(date +%s.%N)
finished_iso=$(date -Is)
wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
printf '%s\t%s\t%s\t%s\t%s\t%s\n' "collect-s${seed}-r${rnd}-retry1" "$rc" \
  "$wall" "$started_iso" "$finished_iso" \
  "v830_bombpol.py --mode collect --seed $seed --round $rnd --tag $tag" >> "$tsv"
echo "[collect-s${seed}-r${rnd}-retry1] rc=$rc wall=${wall}s"
