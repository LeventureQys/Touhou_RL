#!/usr/bin/env bash
# v8.1.0 BOMBFAR-001 execution harness (prereg:
# Document/Update/Alpha/v8.1.0/PREREGISTRATION_BOMBFAR_001.md, FROZEN).
# Single factor: the decision budget 600 / 900 / 1200 decisions (= 1200/1800/2400
# frames), with prereg §1's A3 (80 px) bomb rule fixed, plus the 1200-decision
# no-bomb baseline (A0).
#
# Reuses tools/rl/v800_bomb.py unchanged except for one added pass-through:
# ``--decisions`` (default 300 = the frozen v8.0.0 cap, so the default path is the
# same code path).
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py --out, --inspect's the four audio fields and
#      refuses to start the engine unless all four are 0;
#   3. ``./exec.sh audits`` decodes every th08.cfg this round created (own file,
#      own --out: never another round's audit).
#
#   ./exec.sh preflight   (ckpt assertions + D3 fidelity gate -> 5 PASS)
#   ./exec.sh probe       (1 episode each at 600 / 1200 decisions: new path works)
#   ./exec.sh cells 600|900|1200   (3 seeds x 4 windows x 300 episodes)
#   ./exec.sh a0          (A0 no-bomb x 1200 decisions x seed 0)
#   ./exec.sh all         (900 + 1200 + a0 in parallel; 600 already ran first)
#   ./exec.sh status      (read-only progress)
#   ./exec.sh audits      (audio + process residue + final ckpt assertions)
#   ./exec.sh diagnostics (offline, descriptive only)
#   ./exec.sh publish     (raw evidence -> Document/.../v8.1.0/evidence/BOMBFAR)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v810_bomb
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V800=$REPO/tools/rl/v800_bomb.py
EVID=$REPO/Document/Update/Alpha/v8.1.0/evidence/BOMBFAR
ARMS=$WORK/arms

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$ARMS" "$WORK/logs" "$WORK/work" "$WORK/publish" "$WORK/regress"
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

rule_of() {
  case "$1" in
    A0) echo none;;
    A3) echo r80;;
    *) echo "?"; return 1;;
  esac
}

# one (arm, decisions, seed) cell
cell() {
  local arm=$1 dec=$2 seed=$3 rule tag
  rule=$(rule_of "$arm") || return 64
  tag="v810-eval-${arm}-d${dec}-s${seed}"
  run "eval-${arm}-d${dec}-s${seed}" "$PY" "$V800" --mode eval \
    --bomb-rule "$rule" --policy-seed "$seed" --windows 11,12,17,18 \
    --episodes 300 --decisions "$dec" \
    --out "$ARMS/eval_${arm}_d${dec}_seed${seed}.jsonl" \
    --work-dir "$WORK/work" --tag "$tag"
}

case "${1:-}" in
  preflight)
    rc=0
    run assert-start "$PY" "$V800" --mode assert-ckpt --phase start \
      --out "$WORK/ckpt_assertions.json" || rc=1
    run d3-fidelity "$PY" "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" \
      --tag v810-fidelity || rc=1
    exit $rc
    ;;
  probe)
    rc=0
    run probe-d600 "$PY" "$V800" --mode eval --bomb-rule r80 --policy-seed 0 \
      --windows 12 --episodes 1 --decisions 600 \
      --out "$WORK/regress/d600_probe.jsonl" --work-dir "$WORK/work" \
      --tag v810-probe-d600 || rc=1
    run probe-d1200 "$PY" "$V800" --mode eval --bomb-rule r80 --policy-seed 0 \
      --windows 12 --episodes 1 --decisions 1200 \
      --out "$WORK/regress/d1200_probe.jsonl" --work-dir "$WORK/work" \
      --tag v810-probe-d1200 || rc=1
    run probe-a0d1200 "$PY" "$V800" --mode eval --bomb-rule none --policy-seed 0 \
      --windows 12 --episodes 1 --decisions 1200 \
      --out "$WORK/regress/a0d1200_probe.jsonl" --work-dir "$WORK/work" \
      --tag v810-probe-a0d1200 || rc=1
    exit $rc
    ;;
  cells)
    dec=${2:?decision budget}
    rc=0
    for seed in 0 1 2; do
      ( cell A3 "$dec" "$seed" ) &
    done
    collect || rc=1
    exit $rc
    ;;
  a0)
    cell A0 1200 0
    exit $?
    ;;
  all)
    # 900 + 1200 + the A0 baseline in parallel (the 600 tier runs first, see RUN.md)
    rc=0
    for seed in 0 1 2; do
      ( cell A3 900 "$seed" ) &
      ( cell A3 1200 "$seed" ) &
    done
    ( cell A0 1200 0 ) &
    collect || rc=1
    exit $rc
    ;;
  full)
    # the whole grid in one pass: A3 x {600,900,1200} x 3 seeds + A0 x 1200 x seed0
    rc=0
    for seed in 0 1 2; do
      ( cell A3 600 "$seed" ) &
      ( cell A3 900 "$seed" ) &
      ( cell A3 1200 "$seed" ) &
    done
    ( cell A0 1200 0 ) &
    collect || rc=1
    exit $rc
    ;;
  status)
    echo "--- arms"
    ls -la "$ARMS" | awk '{print $5, $9}'
    echo "--- engine processes (all)"
    pgrep -c -f th08-modern || echo 0
    echo "--- runners"
    pgrep -af 'v800_bomb.py --mode eval' | wc -l
    echo "--- ticks (each = 50 episodes)"
    for f in "$WORK"/logs/eval-*.out; do
      [ -f "$f" ] || continue
      printf '%s %s\n' "$(basename "$f" .out)" "$(grep -c 'episodes,' "$f" 2>/dev/null || true)"
    done
    echo "--- windows finished"
    for f in "$WORK"/logs/eval-*.out; do
      [ -f "$f" ] || continue
      printf '%s %s\n' "$(basename "$f" .out)" "$(grep -c 'survived [0-9]*/' "$f" 2>/dev/null || true)"
    done
    echo "--- errors"
    grep -l -e FAILED -e Traceback "$WORK"/logs/eval-*.out 2>/dev/null || echo none
    exit 0
    ;;
  audits)
    rc=0
    run audio-audit "$PY" "$V800" --mode audio-audit --work-dir "$WORK/work" \
      --out "$WORK/audio_audit.json" || rc=1
    run process-audit "$PY" "$V800" --mode process-audit \
      --data-dir-filter "$WORK/work/data/" \
      --out "$WORK/process_residue.json" || rc=1
    run assert-final "$PY" "$V800" --mode assert-ckpt --phase final \
      --out "$WORK/ckpt_assertions_final.json" || rc=1
    exit $rc
    ;;
  diagnostics)
    run diagnostics "$PY" "$WORK/scripts/diagnose.py" \
      --arms "$ARMS" --out "$WORK/diagnostics.json" \
      --audit-out "$WORK/bomb_audit.json" \
      --v800-arms "$REPO/.tmp_v800_bomb/arms"
    ;;
  manifest)
    run manifest "$PY" "$V800" --mode manifest --dir "$EVID" \
      --out "$EVID/manifest.json"
    ;;
  publish)
    rc=0
    mkdir -p "$EVID"
    cp -f "$ARMS"/eval_*.jsonl "$EVID"/ || rc=1
    cp -f "$ARMS"/eval_*.summary.json "$EVID"/ || rc=1
    cp -f "$WORK"/diagnostics.json "$WORK"/bomb_audit.json \
          "$WORK"/ckpt_assertions.json \
          "$WORK"/ckpt_assertions_final.json "$WORK"/fidelity_d3.json \
          "$WORK"/audio_audit.json "$WORK"/process_residue.json \
          "$WORK"/repro_v800.json \
          "$WORK"/regress/default_path_equivalence.json \
          "$WORK"/RUN.md \
          "$WORK"/commands.tsv "$EVID"/ || rc=1
    cp -f "$WORK"/v800_bomb.used.py "$EVID"/v800_bomb.used.py || rc=1
    cp -f "$WORK"/v800_bomb.snapshot_0838.py \
          "$EVID"/v800_bomb.pre_v810_patch.py || rc=1
    mkdir -p "$EVID/scripts" && cp -f "$WORK"/scripts/exec.sh \
      "$WORK"/scripts/diagnose.py "$WORK"/scripts/repro_v800.py \
      "$WORK"/scripts/reconstruct.py "$WORK"/scripts/regress_check.py \
      "$WORK"/scripts/regress.sh "$WORK"/scripts/show.py "$EVID/scripts/" || rc=1
    mkdir -p "$EVID/logs" && cp -f "$WORK"/logs/*.out "$EVID/logs/" || rc=1
    mkdir -p "$EVID/logs" && { cp -f "$WORK"/regress/*.out "$EVID/logs/" 2>/dev/null || true; }
    "$PY" "$V800" --mode manifest --dir "$EVID" --out "$EVID/manifest.json" \
      > "$WORK/logs/manifest.out" 2>&1 || rc=1
    exit $rc
    ;;
  *)
    echo "usage: $0 {preflight|probe|cells 600|900|1200|a0|all|full|status|audits|diagnostics|manifest|publish}" >&2
    exit 64
    ;;
esac
