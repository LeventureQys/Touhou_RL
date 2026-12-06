#!/usr/bin/env bash
# v8.3.0 BOMBPOL-001 — the rest of the pipeline, chained so it starts the moment
# the last label group exits (the box is shared with other Alpha rounds, so every
# minute of slack matters).  Fail closed: any non-zero step stops the chain.
#
#   merge -> train (3 seeds) -> smoke -> eval grid (9 cells) -> diagnostics
#         -> audit -> assert-ckpt final
#
# The publish step is deliberately NOT here: RUN.md has to be reviewed first.
cd /mnt/d/WorkShop/Touhou_RL/.tmp_v830_bombpol || exit 1
echo "[chain] $(date -Is) waiting for the collect groups"
while pgrep -f 'v830_bombpol.py --mode collect' > /dev/null; do sleep 15; done
echo "[chain] $(date -Is) collect done, states=$(cat labels/seed*/labels_round*.jsonl 2>/dev/null | wc -l)"

bash exec.sh merge || { echo "[chain] merge failed"; exit 1; }
echo "[chain] $(date -Is) merge ok"

bash exec.sh train || { echo "[chain] train failed"; exit 1; }
echo "[chain] $(date -Is) train ok"

bash exec.sh smoke || { echo "[chain] smoke failed"; exit 1; }
echo "[chain] $(date -Is) smoke ok"

bash exec.sh grid || { echo "[chain] grid failed"; exit 1; }
echo "[chain] $(date -Is) grid ok"

bash exec.sh diagnostics || { echo "[chain] diagnostics failed"; exit 1; }
echo "[chain] $(date -Is) diagnostics ok"

bash exec.sh audit || { echo "[chain] audit failed"; exit 1; }
echo "[chain] $(date -Is) audit ok"

bash exec.sh final || { echo "[chain] final assert failed"; exit 1; }
echo "[chain] $(date -Is) all chained steps ok"
