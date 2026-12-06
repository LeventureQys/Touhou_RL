#!/usr/bin/env bash
# v5.2.0 XLADDER-001 execution harness.
#
# Every runner call goes through `run`, which records label / exit code / wall
# clock / start / finish / argv into commands.tsv.  Audio (AGENTS.md §9.3) is
# handled in three places: here (SDL_AUDIODRIVER=dummy, DISPLAY/WAYLAND_DISPLAY
# unset), inside both runners (build_private_data_dir regenerates + inspects
# th08.cfg before every engine start, fail-closed), and in the post-run audit
# (.tmp_v520_x/py/audit_audio_self.py, scoped to this round's own data dirs).
#
#   ./exec.sh preflight
#   ./exec.sh fidelity           (D3 gate: --mode fidelity --seeds 12)
#   ./exec.sh ab                 (v450 --decisions default A/B: before vs after)
#   ./exec.sh t                  (T arm: 3 policy seeds in parallel, 600 decisions)
#   ./exec.sh s-stochastic       (S arm stochastic, 600 decisions)
#   ./exec.sh s-greedy           (S arm greedy, descriptive, 600 decisions)
#   ./exec.sh audit              (audio cfg self-audit + process snapshot)
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
WORK=$REPO/.tmp_v520_x
PY=/root/v400-venv/bin/python
RUNNER=$REPO/tools/rl/v432_fork_arm.py
V450=$REPO/tools/rl/v450_cf_label.py
V450_BEFORE=$WORK/before_run/v450_cf_label.py

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY
export PYTHONPATH=$REPO

mkdir -p "$WORK/work" "$WORK/logs" "$WORK/ab"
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

cmd=${1:-}
case "$cmd" in
  preflight)
    run preflight "$PY" "$WORK/py/preflight.py"
    ;;
  fidelity)
    run d3-fidelity "$PY" "$RUNNER" --mode fidelity --seeds 12 --learner frozen \
      --work-dir "$WORK/work" --out "$WORK/fidelity_v520.json" --tag v520-fidelity
    ;;
  ab)
    # The one new switch (--decisions) must be behaviour-neutral at its default.
    # Same tag on both sides => same private data dirs; the only variable is the
    # file.  Both sides run 300 decisions (the default) x 10 episodes x 4 windows.
    run ab-before-stochastic "$PY" "$V450_BEFORE" --mode eval --mode-kind stochastic \
      --seed 0 --episodes 10 --split dev \
      --ckpt "$REPO/.tmp_v450_cf/ckpt/seed0/round2.pt" \
      --out "$WORK/ab/ab_before_s0.jsonl" \
      --work-dir "$WORK/abwork" --tag v520-ab-s0
    run ab-after-stochastic "$PY" "$V450" --mode eval --mode-kind stochastic \
      --seed 0 --episodes 10 --split dev \
      --ckpt "$REPO/.tmp_v450_cf/ckpt/seed0/round2.pt" \
      --out "$WORK/ab/ab_after_s0.jsonl" \
      --work-dir "$WORK/abwork" --tag v520-ab-s0
    ;;
  t)
    rc=0
    for k in 0 1 2; do
      run "t-eval-seed$k" "$PY" "$RUNNER" --learner terminal --mode eval \
        --seeds 11,12,17,18 --policy-seed "$k" --episodes 1200 --decisions 600 \
        --load-policy "$REPO/.tmp_v440_term/term_seed$k.pt" \
        --work-dir "$WORK/work" --out "$WORK/t_T_seed$k.jsonl" \
        --tag "v520-t-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  s-stochastic)
    rc=0
    for k in 0 1 2; do
      run "s-stochastic-seed$k" "$PY" "$V450" --mode eval --mode-kind stochastic \
        --seed "$k" --episodes 300 --split dev --decisions 600 \
        --ckpt "$REPO/.tmp_v450_cf/ckpt/seed$k/round2.pt" \
        --work-dir "$WORK/work" --out "$WORK/eval_S_stochastic_seed$k.jsonl" \
        --tag "v520-s-stochastic-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  s-greedy)
    rc=0
    for k in 0 1 2; do
      run "s-greedy-seed$k" "$PY" "$V450" --mode eval --mode-kind greedy \
        --seed "$k" --episodes 300 --split dev --decisions 600 \
        --ckpt "$REPO/.tmp_v450_cf/ckpt/seed$k/round2.pt" \
        --work-dir "$WORK/work" --out "$WORK/eval_S_greedy_seed$k.jsonl" \
        --tag "v520-s-greedy-seed$k" &
    done
    for job in $(jobs -p); do wait "$job" || rc=1; done
    exit $rc
    ;;
  audit)
    run audio-audit-self "$PY" "$WORK/py/audit_audio_self.py" \
      --root "$WORK" --out "$WORK/audio_cfg_audit_self.json"
    run process-status "$PY" "$WORK/py/audit_audio_self.py" --processes-only \
      --root "$WORK" --out "$WORK/status.json"
    ;;
  *)
    echo "usage: $0 {preflight|fidelity|ab|t|s-stochastic|s-greedy|audit}" >&2
    exit 64
    ;;
esac
