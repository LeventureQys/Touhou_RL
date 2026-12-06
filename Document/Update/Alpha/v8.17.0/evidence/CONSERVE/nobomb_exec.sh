#!/usr/bin/env bash
# v8.17.0 CONSERVE-001 **`none` branch** (NOBOMB) runner — WSL side.
#
# One step per invocation:  bash nobomb.sh <step>
#
# Audio (AGENTS.md §9.3): SDL_AUDIODRIVER=dummy, DISPLAY / WAYLAND_DISPLAY unset,
# and every data dir gets a freshly generated muted th08.cfg through
# v450_cf_label.prepare_data_dir (which also inspects the four fields).
#
# No `pkill`/`killall` anywhere: engines are closed by their own parent handle.
set -u

REPO=/mnt/d/WorkShop/Touhou_RL
PY=/root/v400-venv/bin/python
ENGINE=/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern
WORK=$REPO/.tmp_v8i0_nobomb
S=$REPO/tools/rl/v8i0_nobomb.py
LOGS=$WORK/logs
CMD=$WORK/commands.tsv

export SDL_AUDIODRIVER=dummy
unset DISPLAY WAYLAND_DISPLAY

mkdir -p "$LOGS"

log_cmd() {  # label exit wall_s started finished argv
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' "$6" "$2" "$3" "$4" "$5" "$1" >> "$CMD"
}

run_step() {  # label argv...
    local label=$1; shift
    local started finished t0 t1 rc argv
    started=$(date +%Y-%m-%dT%H:%M:%S%:z)
    t0=$(date +%s)
    printf '[%s] %s\n' "$label" "$*" >> "$LOGS/argv.log"
    "$@" > "$LOGS/$label.out" 2>&1
    rc=$?
    t1=$(date +%s)
    finished=$(date +%Y-%m-%dT%H:%M:%S%:z)
    argv="$*"
    log_cmd "$argv" "$rc" "$((t1 - t0))" "$started" "$finished" "$label"
    printf '%-16s rc=%s wall=%ss  -> %s\n' "$label" "$rc" "$((t1 - t0))" "$LOGS/$label.out"
    return $rc
}

case "${1:-}" in

engines)
    ps -eo args | grep -c '[t]h08-modern'
    ;;

preflight)
    [ -f "$CMD" ] || printf 'label\texit\twall_s\tstarted\tfinished\targv\n' > "$CMD"
    run_step preflight "$PY" "$S" --mode preflight --engine "$ENGINE" \
        --out "$WORK/preflight.json"
    ;;

assert-start|assert-final)
    phase=${1#assert-}
    out=$WORK/ckpt_assertions.json
    [ "$phase" = final ] && out=$WORK/ckpt_assertions_final.json
    run_step "$1" "$PY" "$S" --mode assert-ckpt --phase "$phase" \
        --engine "$ENGINE" --out "$out"
    ;;

recall)
    run_step recall "$PY" "$S" --mode recall-v816 --out "$WORK/recall_v816.json"
    ;;

fidelity)
    run_step fidelity "$PY" "$REPO/tools/rl/v432_fork_arm.py" --mode fidelity \
        --seeds 12 --learner frozen --work-dir "$WORK/work" \
        --out "$WORK/fidelity_d3.json" --tag v8i0-nobomb-fidelity
    ;;

smoke)
    run_step smoke "$PY" "$S" --mode collect --bomb-rule none --seed 0 \
        --windows 11 --quota 20 --max-episodes 1 --decisions 900 --verify-h 1 \
        --engine "$ENGINE" --work-dir "$WORK/smoke_work" \
        --tag v8i0-nobomb-smoke
    ;;

smoke-stats)
    run_step smoke-stats "$PY" "$S" --mode stats --work-dir "$WORK/smoke_work"
    ;;

collect)
    # 3 seeds x 4 windows = 12 cells, one process per cell, all at once
    pids=()
    labels=()
    for seed in 0 1 2; do
        for window in 11 12 17 18; do
            label="collect-s${seed}-w${window}"
            started=$(date +%Y-%m-%dT%H:%M:%S%:z)
            t0=$(date +%s)
            ( "$PY" "$S" --mode collect --bomb-rule none --seed "$seed" \
                --windows "$window" --quota 50 --max-episodes 200 \
                --decisions 900 --engine "$ENGINE" \
                --tag "v8i0-nobomb-collect-s${seed}-w${window}" \
                > "$LOGS/$label.out" 2>&1
              echo "$? $seed $window $started $t0" > "$LOGS/$label.rc" ) &
            pids+=($!)
            labels+=("$label")
        done
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    for label in "${labels[@]}"; do
        read -r erc seed window started t0 < "$LOGS/$label.rc"
        t1=$(date +%s)
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$label" "$erc" "$((t1 - t0))" "$started" \
            "$(date -d @"$t1" +%Y-%m-%dT%H:%M:%S%:z)" \
            "collect seed=$seed window=$window quota=50" >> "$CMD"
        printf '%-20s seed=%s window=%s rc=%s wall=%ss\n' \
            "$label" "$seed" "$window" "$erc" "$((t1 - t0))"
        [ "$erc" = "0" ] || rc=1
    done
    exit $rc
    ;;

stats)
    run_step stats "$PY" "$S" --mode stats --work-dir "$WORK"
    ;;

train)
    pids=()
    labels=()
    for arm in A B; do
        for seed in 0 1 2; do
            label="train-${arm}-s${seed}"
            started=$(date +%Y-%m-%dT%H:%M:%S%:z)
            t0=$(date +%s)
            ( "$PY" "$S" --mode train --arm "$arm" --seed "$seed" \
                --work-dir "$WORK" > "$LOGS/$label.out" 2>&1
              echo "$? $arm $seed $started $t0" > "$LOGS/$label.rc" ) &
            pids+=($!)
            labels+=("$label")
        done
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    for label in "${labels[@]}"; do
        read -r erc arm seed started t0 < "$LOGS/$label.rc"
        t1=$(date +%s)
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$label" "$erc" "$((t1 - t0))" "$started" \
            "$(date -d @"$t1" +%Y-%m-%dT%H:%M:%S%:z)" \
            "train arm=$arm seed=$seed" >> "$CMD"
        printf '%-16s arm=%s seed=%s rc=%s wall=%ss\n' \
            "$label" "$arm" "$seed" "$erc" "$((t1 - t0))"
        [ "$erc" = "0" ] || rc=1
    done
    exit $rc
    ;;

train-summary)
    run_step train-summary "$PY" "$S" --mode train-summary --work-dir "$WORK"
    ;;

eval)
    pids=()
    labels=()
    for arm in A B; do
        for budget in 300 600 900; do
            for seed in 0 1 2; do
                label="eval-${arm}-d${budget}-s${seed}"
                started=$(date +%Y-%m-%dT%H:%M:%S%:z)
                t0=$(date +%s)
                ( "$PY" "$S" --mode eval --arm "$arm" --decisions "$budget" \
                    --policy-seed "$seed" --episodes 300 \
                    --windows 11,12,17,18 --kind stochastic --engine "$ENGINE" \
                    --tag "v8i0-nobomb-eval-${arm}-d${budget}-s${seed}" \
                    --work-dir "$WORK" > "$LOGS/$label.out" 2>&1
                  echo "$? $arm $budget $seed $started $t0" > "$LOGS/$label.rc" ) &
                pids+=($!)
                labels+=("$label")
            done
        done
    done
    rc=0
    for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
    for label in "${labels[@]}"; do
        read -r erc arm budget seed started t0 < "$LOGS/$label.rc"
        t1=$(date +%s)
        printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
            "$label" "$erc" "$((t1 - t0))" "$started" \
            "$(date -d @"$t1" +%Y-%m-%dT%H:%M:%S%:z)" \
            "eval arm=$arm decisions=$budget policy_seed=$seed episodes=300" >> "$CMD"
        printf '%-18s arm=%s d=%s seed=%s rc=%s wall=%ss\n' \
            "$label" "$arm" "$budget" "$seed" "$erc" "$((t1 - t0))"
        [ "$erc" = "0" ] || rc=1
    done
    exit $rc
    ;;

eval-smoke)
    # one cell, 5 episodes per window, its own tag AND its own --out, so the real
    # 18-cell artifacts are never touched by the smoke
    mkdir -p "$WORK/smoke_work/eval"
    run_step eval-smoke "$PY" "$S" --mode eval --arm A --decisions 300 \
        --policy-seed 0 --episodes 5 --windows 11 --kind stochastic \
        --engine "$ENGINE" --tag v8i0-nobomb-eval-smoke \
        --out "$WORK/smoke_work/eval/eval_A_nobomb_d300_seed0.smoke.jsonl" \
        --work-dir "$WORK"
    ;;

diagnostics)
    run_step diagnostics "$PY" "$S" --mode diagnostics --work-dir "$WORK"
    ;;

audio)
    run_step audio "$PY" "$S" --mode audio-audit --work-dir "$WORK"
    ;;

process)
    run_step process "$PY" "$S" --mode process-audit --work-dir "$WORK"
    ;;

manifest-work)
    run_step manifest-work "$PY" "$S" --mode manifest --dir "$WORK" \
        --out "$WORK/work_manifest.json"
    ;;

publish)
    run_step publish "$PY" "$S" --mode publish --work-dir "$WORK"
    ;;

*)
    echo "unknown step: ${1:-}" >&2
    exit 2
    ;;
esac
