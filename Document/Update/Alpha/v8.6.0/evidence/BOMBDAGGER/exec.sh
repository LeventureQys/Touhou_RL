#!/usr/bin/env bash
# v8.6.0 BOMBDAGGER-001 execution harness.
# Prereg (FROZEN): Document/Update/Alpha/v8.6.0/PREREGISTRATION_BOMBDAGGER_001.md
# One factor: the behaviour policy that decides which states are labelled —
# v4.5.0 `S` alone (bombs always 3, v8.3.0) -> v4.5.0 `S` + R5 staged rule
# (bombs 3/2/1, this round).
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own file).
#
#   ./exec.sh preflight      (pins + engine + the frozen design)
#   ./exec.sh start          (assert-ckpt phase start)
#   ./exec.sh fidelity       (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh pilot          (12 cells, behaviour roll-out, NO labels)
#   ./exec.sh pilot-merge    (pool the 12 pilot files into pilot.json)
#   ./exec.sh collect        (12 (seed, window) cells in parallel, 36 labels/state)
#   ./exec.sh stats          (pool + bombs_remaining distribution + P0)
#   ./exec.sh train          (3 seeds)
#   ./exec.sh eval-smoke     (4 episodes, budget 300, seed 0, window 11)
#   ./exec.sh grid           (9 budget x seed cells in parallel)
#   ./exec.sh diagnostics    (offline counts/means/medians; no statistics)
#   ./exec.sh audit          (own audio cfgs + own process residue)
#   ./exec.sh final          (assert-ckpt phase final)
#   ./exec.sh publish        (raw evidence -> Document/.../evidence/BOMBDAGGER)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v860_bombdag
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V860=$REPO/tools/rl/v860_bombdag.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/logs" "$WORK/eval" "$WORK/ckpt" "$WORK/train" "$WORK/labels" \
        "$WORK/collect" "$WORK/data" "$WORK/runs" "$WORK/work" "$WORK/pilot"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

QUOTA=${QUOTA:-420}

run() {
  local label=$1; shift
  local start started_iso end finished_iso rc wall
  start=$(date +%s.%N)
  started_iso=$(date -Is)
  "$@" > "$WORK/logs/${label}.out" 2>&1
  rc=$?
  end=$(date +%s.%N)
  finished_iso=$(date -Is)
  wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    "$label" "$rc" "$wall" "$started_iso" "$finished_iso" "$*" >> "$TSV"
  echo "[exec] $label rc=$rc wall=${wall}s"
  return $rc
}

launch() {
  local label=$1; shift
  (
    local start started_iso end finished_iso rc wall
    start=$(date +%s.%N)
    started_iso=$(date -Is)
    "$@" > "$WORK/logs/${label}.out" 2>&1
    rc=$?
    end=$(date +%s.%N)
    finished_iso=$(date -Is)
    wall=$(awk -v a="$start" -v b="$end" 'BEGIN{printf "%.3f", b-a}')
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
      "$label" "$rc" "$wall" "$started_iso" "$finished_iso" "$*" >> "$TSV"
    echo "$rc" > "$WORK/logs/${label}.rc"
  ) &
}

wait_all() {
  wait
  local bad=0
  for f in "$@"; do
    rc=$(cat "$WORK/logs/${f}.rc" 2>/dev/null || echo 99)
    echo "[exec] $f rc=$rc"
    [ "$rc" = "0" ] || bad=1
  done
  return $bad
}

step_preflight() {
  run preflight $PY "$V860" --mode preflight --engine "$ENGINE" \
      --out "$WORK/preflight.json"
}

step_start() {
  run assert-start $PY "$V860" --mode assert-ckpt --phase start --engine "$ENGINE" \
      --out "$WORK/ckpt_assertions.json"
}

step_fidelity() {
  run d3-fidelity $PY "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v860-fidelity
}

step_pilot() {
  local labels=()
  for s in 0 1 2; do
    for w in 13 14 15 16; do
      label="pilot-s${s}-w${w}"
      labels+=("$label")
      launch "$label" $PY "$V860" --mode pilot --seed "$s" --windows "$w" \
        --episodes 1 --decisions 300 --engine "$ENGINE" \
        --out "$WORK/pilot/s${s}_w${w}.json" --tag "v860-pilot-s${s}-w${w}"
    done
  done
  wait_all "${labels[@]}"
}

step_pilot_merge() {
  run pilot-merge $PY - "$WORK" <<'PYEOF'
import json, pathlib, sys
work = pathlib.Path(sys.argv[1])
files = sorted((work / "pilot").glob("s*_w*.json"))
total = {}
pr = {}
for path in files:
    rec = json.loads(path.read_text(encoding="utf-8"))
    for key, value in rec.get("bombs_remaining_counts", {}).items():
        total[key] = total.get(key, 0) + int(value)
    for key, value in rec.get("projection", {}).get("per_1000_states", {}).items():
        pr[key] = pr.get(key, 0.0) + float(value)
cells = {}
for path in files:
    rec = json.loads(path.read_text(encoding="utf-8"))
    cells[path.stem] = {"seed": rec.get("seed"), "windows": rec.get("windows"),
                        "bombs_remaining_counts": rec.get("bombs_remaining_counts"),
                        "cells": {k: {"decisions": v.get("decisions"),
                                      "bomb_emits": v.get("bomb_emits"),
                                      "deaths": v.get("deaths"),
                                      "bombs_remaining_counts":
                                          v.get("bombs_remaining_counts")}
                                  for k, v in rec.get("cells", {}).items()},
                        "wall_s": rec.get("wall_s"), "status": rec.get("status")}
states = sum(total.values())
out = {"schema": "v860-bombdag-pilot-merged/1",
       "sources": [str(p) for p in files],
       "cells": cells,
       "bombs_remaining_counts": total,
       "states_total": states,
       "fractions": {k: round(v / states, 6) for k, v in total.items()} if states else {},
       "per_1000_states": {k: round(1000.0 * v / states, 1)
                           for k, v in total.items()} if states else {},
       "states_for_200_each": ({k: int(__import__("math").ceil(200.0 / max(v, 1e-9)))
                                for k, v in
                                ({"2": total.get("2", 0) / states,
                                  "1": total.get("1", 0) / states}.items())}
                               if states else {})}
(work / "pilot.json").write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n",
                                 encoding="utf-8")
print(json.dumps({"states_total": states, "bombs": total,
                  "per_1000": out["per_1000_states"],
                  "states_for_200_each": out["states_for_200_each"]},
                 ensure_ascii=False))
PYEOF
}

step_collect() {
  local labels=()
  for s in 0 1 2; do
    for w in 13 14 15 16; do
      label="collect-s${s}-w${w}"
      labels+=("$label")
      launch "$label" $PY "$V860" --mode collect --seed "$s" --windows "$w" \
        --quota "$QUOTA" --decisions 300 --engine "$ENGINE" \
        --tag "v860-collect-s${s}-w${w}"
    done
  done
  wait_all "${labels[@]}"
}

step_stats() {
  run stats $PY "$V860" --mode stats --out "$WORK/labels_stats.json"
}

step_train() {
  run train-s0 $PY "$V860" --mode train --seed 0 || return $?
  run train-s1 $PY "$V860" --mode train --seed 1 || return $?
  run train-s2 $PY "$V860" --mode train --seed 2 || return $?
  run train-summary $PY "$V860" --mode train-summary \
      --out "$WORK/train_summary.json"
}

step_eval_smoke() {
  run eval-smoke $PY "$V860" --mode eval --decisions 300 --policy-seed 0 \
      --windows 11 --episodes 4 --engine "$ENGINE" \
      --out "$WORK/eval/smoke.jsonl" --tag v860-eval-smoke
}

step_grid() {
  local labels=()
  for d in 300 600 900; do
    for s in 0 1 2; do
      label="eval-d${d}-s${s}"
      labels+=("$label")
      launch "$label" $PY "$V860" --mode eval --decisions "$d" \
        --policy-seed "$s" --windows 11,12,17,18 --episodes 300 \
        --engine "$ENGINE" --out "$WORK/eval/eval_d${d}_seed${s}.jsonl" \
        --tag "v860-eval-d${d}-s${s}"
    done
  done
  wait_all "${labels[@]}"
}

step_diagnostics() {
  run diagnostics $PY "$V860" --mode diagnostics \
      --out "$WORK/diagnostics.json" --usage-out "$WORK/bomb_usage.json"
}

step_audit() {
  run audio-audit $PY "$V860" --mode audio-audit \
      --out "$WORK/audio_audit.json" || return $?
  run process-audit $PY "$V860" --mode process-audit \
      --data-dir-filter "$WORK" --out "$WORK/process_residue.json"
}

step_final() {
  run assert-final $PY "$V860" --mode assert-ckpt --phase final --engine "$ENGINE" \
      --out "$WORK/ckpt_assertions_final.json"
}

step_publish() {
  run publish $PY "$V860" --mode publish --work-dir "$WORK" \
      --dir "$REPO/Document/Update/Alpha/v8.6.0/evidence/BOMBDAGGER"
}

ENGINE=${ENGINE:-/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern}

case "${1:-}" in
  preflight) step_preflight ;;
  start) step_start ;;
  fidelity) step_fidelity ;;
  pilot) step_pilot ;;
  pilot-merge) step_pilot_merge ;;
  collect) step_collect ;;
  stats) step_stats ;;
  train) step_train ;;
  eval-smoke) step_eval_smoke ;;
  grid) step_grid ;;
  diagnostics) step_diagnostics ;;
  audit) step_audit ;;
  final) step_final ;;
  publish) step_publish ;;
  *) echo "usage: $0 {preflight|start|fidelity|pilot|pilot-merge|collect|stats|train|eval-smoke|grid|diagnostics|audit|final|publish}" >&2
     exit 2 ;;
esac
rc=$?
echo "[exec] stage ${1:-} rc=$rc"
exit $rc
