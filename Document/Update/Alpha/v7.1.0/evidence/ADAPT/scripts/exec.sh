#!/usr/bin/env bash
# v7.1.0 ADAPT-001 execution harness.
#
# Prereg: Document/Update/Alpha/v7.1.0/PREREGISTRATION_ADAPT_001.md (FROZEN).
# One factor: 200 label-free online-adaptation episodes per (seed, dev window),
# between a 100-episode zero-sample block and a 100-episode post block.
#
# Audio (AGENTS.md §9.3), three places:
#   1. here: SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY unset;
#   2. inside the runner: v450_cf_label.start_parent ->
#      v432_fork_arm.build_private_data_dir regenerates th08.cfg with
#      tools/rl/v400_make_cfg.py, --inspect's the four audio fields and refuses
#      to start the engine unless all four are 0;
#   3. `./exec.sh audit` decodes every th08.cfg this run created (its own file).
#
#   ./exec.sh preflight   (selftest + engine + 3 frozen ckpts + protected sources)
#   ./exec.sh fidelity    (D3 gate: v432 --mode fidelity --seeds 12 -> 5 PASS)
#   ./exec.sh zero        (block 1: 3 seeds x 4 windows x 100 episodes)
#   ./exec.sh adapt       (block 2: 3 seeds x 4 windows x 200 episodes + updates)
#   ./exec.sh post        (block 3: 3 seeds x 4 windows x 100 episodes)
#   ./exec.sh audit       (own audio cfgs + own engine process residue)
#   ./exec.sh diagnostics (offline: counts/means/medians/curve, no tests)
#   ./exec.sh final       (assertions again: nothing moved)
#   ./exec.sh publish     (copy the raw evidence into Document/.../evidence/ADAPT)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v710_adapt
PY=/root/v400-venv/bin/python
V432=$REPO/tools/rl/v432_fork_arm.py
V450=$REPO/tools/rl/v450_cf_label.py
V710=$REPO/tools/rl/v710_adapt.py
EVID=$REPO/Document/Update/Alpha/v7.1.0/evidence/ADAPT

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO
export PYTHONUNBUFFERED=1

mkdir -p "$WORK/zero" "$WORK/adapt" "$WORK/post" "$WORK/ckpt" "$WORK/logs" \
         "$WORK/work" "$WORK/publish" "$WORK/repro" "$WORK/control"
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

cmd=${1:-}
case "$cmd" in
  preflight)
    rc=0
    run selftest "$PY" "$V710" --mode selftest --out "$WORK/selftest_update.json" || rc=1
    run assert-start "$PY" "$V710" --mode assert-ckpt --phase start \
      --out "$WORK/ckpt_assertions.json" || rc=1
    exit $rc
    ;;
  fidelity)
    run d3-fidelity "$PY" "$V432" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_d3.json" --tag v710-fidelity
    ;;
  zero)
    for seed in 0 1 2; do
      run "zero-s${seed}" "$PY" "$V710" --mode eval --stage zero \
        --seed "$seed" --windows 11,12,17,18 --episodes 100 \
        --ckpt "$REPO/.tmp_v450_cf/ckpt/seed$seed/round2.pt" \
        --out "$WORK/zero/eval_zero_seed$seed.jsonl" \
        --work-dir "$WORK/work" --tag "v710-zero-s$seed" &
    done
    collect
    exit $?
    ;;
  adapt)
    for seed in 0 1 2; do
      run "adapt-s${seed}" "$PY" "$V710" --mode adapt \
        --seed "$seed" --windows 11,12,17,18 --episodes 200 \
        --ckpt-out-dir "$WORK/ckpt" \
        --out "$WORK/adapt/adapt_seed$seed.jsonl" \
        --work-dir "$WORK/work" --tag "v710-adapt-s$seed" &
    done
    collect
    exit $?
    ;;
  post)
    for seed in 0 1 2; do
      run "post-s${seed}" "$PY" "$V710" --mode eval --stage post \
        --seed "$seed" --windows 11,12,17,18 --episodes 100 \
        --ckpt-dir "$WORK/ckpt/seed$seed" \
        --out "$WORK/post/eval_post_seed$seed.jsonl" \
        --work-dir "$WORK/work" --tag "v710-post-s$seed" &
    done
    collect
    exit $?
    ;;
  repro)
    # control 1 (outside prereg §1): the zero block again, byte-identical args
    for seed in 0 1 2; do
      run "repro-s${seed}" "$PY" "$V710" --mode eval --stage zero \
        --seed "$seed" --windows 11,12,17,18 --episodes 100 \
        --ckpt "$REPO/.tmp_v450_cf/ckpt/seed$seed/round2.pt" \
        --out "$WORK/repro/eval_zero_seed$seed.jsonl" \
        --work-dir "$WORK/work" --tag "v710-repro-s$seed" &
    done
    collect
    exit $?
    ;;
  control)
    # control 2 (outside prereg §1): the post block's protocol on the FROZEN ckpt
    for seed in 0 1 2; do
      run "control-s${seed}" "$PY" "$V710" --mode eval --stage post \
        --seed "$seed" --windows 11,12,17,18 --episodes 100 \
        --ckpt "$REPO/.tmp_v450_cf/ckpt/seed$seed/round2.pt" \
        --out "$WORK/control/eval_postfrozen_seed$seed.jsonl" \
        --work-dir "$WORK/work" --tag "v710-control-s$seed" &
    done
    collect
    exit $?
    ;;
  control-report)
    run control-report "$PY" "$V710" --mode control-report --work-dir "$WORK" \
      --out "$WORK/control_checks.json"
    ;;
  audit)
    rc=0
    run audio-audit "$PY" "$V450" --mode audit --work-dir "$WORK/work" \
      --out "$WORK/audio_audit.json" || rc=1
    run process-audit "$PY" "$V710" --mode process-audit \
      --data-dir-filter "$WORK/work/data/" --out "$WORK/process_residue.json" || rc=1
    exit $rc
    ;;
  diagnostics)
    run diagnostics "$PY" "$V710" --mode diagnostics --work-dir "$WORK" \
      --out "$WORK/diagnostics.json"
    ;;
  final)
    run assert-final "$PY" "$V710" --mode assert-ckpt --phase final \
      --out "$WORK/ckpt_assertions.json"
    ;;
  publish)
    rc=0
    cp -f "$WORK"/zero/eval_zero_seed*.jsonl "$EVID"/ || rc=1
    cp -f "$WORK"/adapt/adapt_seed*.jsonl "$EVID"/ || rc=1
    cp -f "$WORK"/adapt/adapt_seed*.summary.json "$EVID"/ || rc=1
    cp -f "$WORK"/post/eval_post_seed*.jsonl "$EVID"/ || rc=1
    cp -f "$WORK"/zero/eval_zero_seed*.summary.json "$EVID"/ || rc=1
    cp -f "$WORK"/post/eval_post_seed*.summary.json "$EVID"/ || rc=1
    cp -f "$WORK"/ckpt_assertions.json "$WORK"/diagnostics.json \
          "$WORK"/fidelity_d3.json "$WORK"/audio_audit.json \
          "$WORK"/process_residue.json "$WORK"/selftest_update.json \
          "$WORK"/control_checks.json "$EVID"/ || rc=1
    for seed in 0 1 2; do
      cp -f "$WORK/repro/eval_zero_seed$seed.jsonl" \
            "$EVID/repro_zero_seed$seed.jsonl" || rc=1
      cp -f "$WORK/control/eval_postfrozen_seed$seed.jsonl" \
            "$EVID/control_postfrozen_seed$seed.jsonl" || rc=1
    done
    cp -f "$WORK"/ckpt_manifest.json "$EVID"/ || rc=1
    cp -f "$WORK"/commands.tsv "$EVID"/ || rc=1
    mkdir -p "$EVID/logs" && cp -f "$WORK"/logs/*.out "$EVID/logs/" || rc=1
    cp -f "$WORK"/make_tables.py "$EVID/scripts/" || rc=1
    # bookkeeping only: not a run of the experiment, so it adds no commands.tsv row
    "$PY" "$V710" --mode manifest --dir "$EVID" --out "$EVID/manifest.json" \
      > "$WORK/logs/manifest.out" 2>&1 || rc=1
    exit $rc
    ;;
  *)
    echo "usage: $0 {fidelity|zero|adapt|post|repro|control|control-report|audit|diagnostics|final|publish}" >&2
    exit 64
    ;;
esac
