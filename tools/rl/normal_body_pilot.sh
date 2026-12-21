#!/usr/bin/env bash
# NS12 follow-up. Run from the WSL checkout with the migrated assets.
set -euo pipefail

pilot="$PWD/.tmp_normal_body_jobs/body-001"
script=$(realpath "${BASH_SOURCE[0]}")
runner="$(dirname "$script")/normal_training_job.sh"
py=/root/v400-mig-norm02-cpu-venv/bin/python
phi=.tmp_v1008_phase_feature_training_20261130/masked/policy.ts
engine=.tmp_v1004_phase_release_20261130/th08-sim
game=/root/v400-data/game
export PYTHONPATH="$PWD" SDL_AUDIODRIVER=dummy OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
unset PYTHONOPTIMIZE

preflight() {
    test -w /dev/shm && test -x "$engine" || return 1
    "$py" -B - "$engine" "$phi" "$game" <<'PY'
import json, sys
from pathlib import Path
from tools.rl.l01_seeds import check
from touhou_rl.training_arena.logic import sha256

engine, phi, game = map(Path, sys.argv[1:])
pin = json.loads(Path("configs/normal/phase_masked_development.json").read_bytes())
files = {engine: pin["binary_sha256"], phi: pin["checkpoint_sha256"]}
files.update({game / name: digest for name, digest in pin["game_assets"].items()})
registry = Path(".tmp_v955_acceptance_registry_20261130/panel-000.json")
files[registry] = "c44f2511bb92f410a541f6b1e873cf5f511e5989370d3c074a9313abef3d5d91"
for path, expected in files.items():
    assert sha256(path) == expected, path
check([40080], "training")
print("verified frozen assets and training seed 40080")
PY
}

# normal_training_job.sh invokes its frozen copy without arguments.
if [[ $# == 0 && -n ${ATTEMPT_DIR:-} && -n ${JOB_DIR:-} ]]; then
    preflight
    git rev-parse HEAD
    sha256sum tools/rl/{v985_fast_campaign,v990_fast_rollout_audit,l01_seeds}.py \
        touhou_rl/training_arena/{logic,fast_logic,phase_logic}.py > "$ATTEMPT_DIR/sources.sha256"
    case "$JOB_DIR" in
        "$pilot/collect")
            "$py" -B tools/rl/v985_fast_campaign.py --binary "$engine" --game "$game" \
                --checkpoint "$phi" --out "$ATTEMPT_DIR/sample" --backend phase522 \
                --purpose training --mode sample --sample-from-stage 3 --temperature 0.1 \
                --batch 1 --seeds 40080 --cap 180000
            episode="$ATTEMPT_DIR/sample/campaign-40080"
            "$py" -B - "$episode" "$phi" <<'PY'
import json, sys
from pathlib import Path
from touhou_rl.training_arena.logic import require_muted, sha256

folder, phi = map(Path, sys.argv[1:])
row = json.loads((folder / "episode.json").read_bytes())
assert row["seed"] == 40080 and row["observation_features"] == 522
assert row["checkpoint_sha256"] == sha256(phi) and row["trajectory_sha256"] == sha256(folder / "trajectory.npz")
assert row["mode"] == "sample" and row["decision_frames"] == 2
require_muted(folder / "game")
print(row["end"], row["decisions"], row["stochastic_decisions"])
PY
            printf '%s\n' "$episode" > "$ATTEMPT_DIR/source.path"
            ;;
        "$pilot/audit")
            # Only one collecting attempt can have exited successfully.
            sources=()
            for code in "$pilot"/collect/attempt-*/exit.code; do
                if [[ -f $code && $(cat "$code") == 0 ]]; then
                    sources+=("$(cat "$(dirname "$code")/source.path")")
                fi
            done
            [[ ${#sources[@]} == 1 ]] || { echo 'Expected one completed collection.' >&2; exit 2; }
            "$py" -B tools/rl/v990_fast_rollout_audit.py --checkpoint "$phi" \
                --sources "${sources[0]}" --out "$ATTEMPT_DIR/action_audit" --draws 180000
            "$py" -B - "$ATTEMPT_DIR/action_audit/verification.json" <<'PY'
import json, sys
from pathlib import Path
proof, = json.loads(Path(sys.argv[1]).read_bytes())["episodes"]
record = json.loads((Path(proof["source"]) / "episode.json").read_bytes())
assert proof["seed"] == 40080 and proof["reward_recomputed"] and proof["native_flags_valid"]
draws = proof["stochastic_probabilities_checked"]
assert draws == proof["sampling_draws_exact"] and draws + proof["deterministic_actions_checked"] == record["decisions"]
print("verified decisions", record["decisions"], "stochastic", draws, "end", record["end"])
PY
            ;;
        *) echo "Unexpected job directory: $JOB_DIR" >&2; exit 2 ;;
    esac
    exit 0
fi

case "${1:-}" in
    check) preflight ;;
    status)
        for step in collect audit; do
            echo "$step"
            if [[ -f $pilot/$step/work.sh ]]; then
                bash "$runner" status "$pilot/$step"
            else
                echo 'state=pending (uninitialized)'
            fi
        done ;;
    run)
        root=$(dirname "$pilot")
        mkdir -p "$root"
        if [[ ! -e $root/NEXT.md ]]; then
            note=$(mktemp "$root/.next.XXXXXXXX")
            cat > "$note" <<'NOTE'
当前单元 body-001，使用冻结 Phi，在训练根 40080 采集一局并审计。
WSL 仓库根执行 bash /mnt/e/Github/Touhou_RL/tools/rl/normal_body_pilot.sh status
每个尝试的 exit.code、output.log 和业务产物位于 .tmp_normal_body_jobs/body-001/{collect,audit}。
运行中续查状态；两项成功后检查 action_audit/verification.json、随机决策数及终局，再接工单 §4 的 CPU 策略本体更新。
技术失败时先读日志和退出码，按工单 §3 重试相应单元。
NOTE
            ln "$note" "$root/NEXT.md" || test -f "$root/NEXT.md"
            rm -- "$note"
        fi
        for step in collect audit; do
            job="$pilot/$step"
            mkdir -p "$job"
            # The runner freezes the file before its first attempt.
            if [[ ! -e $job/work.sh ]]; then ln -s "$script" "$job/work.sh" || test -f "$job/work.sh"; fi
            cmp -s "$job/work.sh" "$script" || { echo "Conflicting work.sh in $job" >&2; exit 2; }
            bash "$runner" run "$job"
        done ;;
    retry)
        case "${2:-}" in collect|audit) ;; *) echo 'Specify collect or audit.' >&2; exit 2 ;; esac
        bash "$runner" retry "$pilot/$2"
        bash "$script" run ;;
    *) echo 'Usage: normal_body_pilot.sh {check|status|run|retry collect|retry audit}' >&2; exit 2 ;;
esac
