#!/usr/bin/env bash
# v8.0.0 BOMB-001 execution harness (prereg: Document/Update/Alpha/v8.0.0/
# PREREGISTRATION_BOMB_001.md, FROZEN).  One factor: the bomb rule
# A0 none / A1 40 px / A2 60 px / A3 80 px — a SCRIPT rule, not learning.
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this round created (own file).
#
#   ./exec.sh preflight    (engine + the three frozen v4.5.0 ckpts)
#   ./exec.sh fidelity     (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh smoke        (A3 x 4 episodes: does the bomb path really fire?)
#   ./exec.sh equiv        (A0's loop == v432_fork_arm.run_episode, on the engine)
#   ./exec.sh arms         (A0/A1/A2/A3 x 3 seeds x 4 windows x 300 episodes)
#   ./exec.sh arm A1 2     (one (arm, seed) cell)
#   ./exec.sh audit        (bomb audit + own audio cfgs + own process residue)
#   ./exec.sh diagnostics  (offline counts/means/medians; no statistics)
#   ./exec.sh final        (ckpt assertions again: nothing moved)
#   ./exec.sh publish      (raw evidence -> Document/.../evidence/BOMB)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v800_bomb
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V800=$REPO/tools/rl/v800_bomb.py
EVID=$REPO/Document/Update/Alpha/v8.0.0/evidence/BOMB
RULE_A0=none
RULE_A1=r40
RULE_A2=r60
RULE_A3=r80

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/arms" "$WORK/smoke" "$WORK/logs" "$WORK/work" "$WORK/publish"
TSV=$WORK/commands.tsv
[ -f "$TSV" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$TSV"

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
  echo "[$label] rc=$rc wall=${wall}s"
  return $rc
}

collect() {
  local rc=0 job
  for job in $(jobs -p); do wait "$job" || rc=1; done
  return $rc
}

arm_rule() {
  case "$1" in
    A0) echo "$RULE_A0";;
    A1) echo "$RULE_A1";;
    A2) echo "$RULE_A2";;
    A3) echo "$RULE_A3";;
    *) echo "?"; return 1;;
  esac
}

cmd=${1:-}
case "$cmd" in
  preflight)
    rc=0
    run assert-start "$PY" "$V800" --mode assert-ckpt --phase start \
      --out "$WORK/ckpt_assertions.json" || rc=1
    exit $rc
    ;;
  fidelity)
    run d3-fidelity "$PY" "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v800-fidelity
    ;;
  smoke)
    run smoke-a3 "$PY" "$V800" --mode smoke --bomb-rule "$RULE_A3" \
      --policy-seed 0 --windows 12 --episodes 4 \
      --out "$WORK/bomb_audit.json" --work-dir "$WORK/work" --tag v800-smoke-a3
    ;;
  smoke-rerun)
    # the same smoke, re-run after the full grid: its JSON is the block that ends
    # up in bomb_audit.json (the pre-run one is kept in logs/smoke-a3.out)
    run smoke-a3-rerun "$PY" "$V800" --mode smoke --bomb-rule "$RULE_A3" \
      --policy-seed 0 --windows 12 --episodes 4 \
      --out "$WORK/smoke/bomb_smoke.json" --work-dir "$WORK/work" \
      --tag v800-smoke-a3-rerun
    ;;
  equiv)
    run equiv-a0 "$PY" "$V800" --mode equiv --bomb-rule "$RULE_A0" \
      --policy-seed 0 --windows 12 --episodes 4 \
      --out "$WORK/equiv_check.json" --work-dir "$WORK/work" --tag v800-equiv-a0
    ;;
  arm)
    arm=${2:?arm}; seed=${3:?seed}
    rule=$(arm_rule "$arm") || exit 64
    run "eval-${arm}-s${seed}" "$PY" "$V800" --mode eval --bomb-rule "$rule" \
      --policy-seed "$seed" --windows 11,12,17,18 --episodes 300 \
      --out "$WORK/arms/eval_${arm}_seed${seed}.jsonl" \
      --work-dir "$WORK/work" --tag "v800-eval-${arm}-s${seed}"
    ;;
  arms)
    for arm in A0 A1 A2 A3; do
      for seed in 0 1 2; do
        (
          # a subshell so each cell gets its own row in commands.tsv
          arm_rule "$arm" > /dev/null || exit 64
          rule=$(arm_rule "$arm")
          run "eval-${arm}-s${seed}" "$PY" "$V800" --mode eval --bomb-rule "$rule" \
            --policy-seed "$seed" --windows 11,12,17,18 --episodes 300 \
            --out "$WORK/arms/eval_${arm}_seed${seed}.jsonl" \
            --work-dir "$WORK/work" --tag "v800-eval-${arm}-s${seed}"
        ) &
      done
    done
    collect
    exit $?
    ;;
  audit)
    rc=0
    run bomb-audit "$PY" "$V800" --mode audit --work-dir "$WORK/arms" \
      --out "$WORK/bomb_audit.json" || rc=1
    run audio-audit "$PY" "$V800" --mode audio-audit --work-dir "$WORK/work" \
      --out "$WORK/audio_audit.json" || rc=1
    run process-audit "$PY" "$V800" --mode process-audit \
      --data-dir-filter "$WORK/work/data/" --out "$WORK/process_residue.json" || rc=1
    exit $rc
    ;;
  diagnostics)
    run diagnostics "$PY" "$V800" --mode diagnostics --work-dir "$WORK/arms" \
      --out "$WORK/diagnostics.json"
    ;;
  final)
    run assert-final "$PY" "$V800" --mode assert-ckpt --phase final \
      --out "$WORK/ckpt_assertions.json"
    ;;
  publish)
    rc=0
    mkdir -p "$EVID"
    cp -f "$WORK"/arms/eval_A*_seed*.jsonl "$EVID"/ || rc=1
    cp -f "$WORK"/arms/eval_A*_seed*.summary.json "$EVID"/ || rc=1
    cp -f "$WORK"/bomb_audit.json "$WORK"/diagnostics.json \
          "$WORK"/ckpt_assertions.json "$WORK"/fidelity_d3.json \
          "$WORK"/audio_audit.json "$WORK"/process_residue.json \
          "$WORK"/equiv_check.json "$WORK"/commands.tsv "$EVID"/ || rc=1
    mkdir -p "$EVID/logs" && cp -f "$WORK"/logs/*.out "$EVID/logs/" || rc=1
    "$PY" "$V800" --mode manifest --dir "$EVID" --out "$EVID/manifest.json" \
      > "$WORK/logs/manifest.out" 2>&1 || rc=1
    exit $rc
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|smoke|equiv|arms|arm A# seed|audit|diagnostics|final|publish}" >&2
    exit 64
    ;;
esac
