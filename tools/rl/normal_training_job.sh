#!/usr/bin/env bash
# From the WSL repository root: bash normal_training_job.sh {run|status|retry} JOBDIR
# Supply JOBDIR/work.sh. It runs in the caller's cwd and writes under ATTEMPT_DIR.
set -eu
export LC_ALL=C
if [[ $# != 2 || ! -d $2 || ! -f $2/work.sh ]]; then
    echo 'Usage: bash normal_training_job.sh {run|status|retry} JOBDIR (with work.sh)' >&2
    exit 2
fi
operation=$1
case "$operation" in run|retry|status) ;; *) echo "Unknown command: $operation" >&2; exit 2 ;; esac
JOB_DIR=$(cd -- "$2" && pwd -P)
export JOB_DIR

# A live owner holds this lock for the entire execution. The file persists after exit.
exec 9>>"$JOB_DIR/worker.lock"
locked=0
lock_args=(-w 1)
if [[ $operation == status ]]; then lock_args=(-s -n); fi
if flock "${lock_args[@]}" -E 75 9; then locked=1; else
    lock_exit=$?
    [[ $lock_exit == 75 ]] || exit "$lock_exit"
fi
shopt -s nullglob
attempts=("$JOB_DIR"/attempt-[0-9][0-9][0-9][0-9][0-9][0-9])
state=pending
result_code=-
attempt=-
log=-
if (( ${#attempts[@]} )); then
    attempt=${attempts[-1]}
    log="$attempt/output.log"
    state=interrupted
    if [[ -f $attempt/exit.code ]]; then
        read -r result_code < "$attempt/exit.code"
        if [[ $result_code == 0 ]]; then state=succeeded; else state=failed; fi
    fi
fi
if (( ! locked )); then state=running; result_code=-; fi
report() {
    printf 'state=%s\nexit=%s\nattempt=%s\nlog=%s\n' "$state" "$result_code" "$attempt" "$log"
}
if [[ $operation == status ]]; then report; exit 0; fi
if (( ! locked )); then report; exit 75; fi

frozen="$JOB_DIR/frozen-work.sh"
if [[ ! -f $frozen ]]; then
    snapshot=$(mktemp "$JOB_DIR/.work.XXXXXXXX")
    cp -- "$JOB_DIR/work.sh" "$snapshot"
    mv -T -- "$snapshot" "$frozen"
fi
if ! cmp -s -- "$JOB_DIR/work.sh" "$frozen"; then
    echo 'work.sh changed since the first launch; use a new JOBDIR.' >&2
    exit 2
fi
if [[ $state == succeeded ]]; then report; exit 0; fi
if [[ $operation == run && $state != pending || $operation == retry && $state == pending ]]; then
    report
    echo 'Use run for a pending job, retry for a failed or interrupted job.' >&2
    exit 2
fi

number=1
if [[ $attempt != - ]]; then number=$((10#${attempt##*-} + 1)); fi
if (( number > 999999 )); then echo 'Attempt numbers exhausted.' >&2; exit 2; fi
printf -v attempt '%s/attempt-%06d' "$JOB_DIR" "$number"
mkdir -- "$attempt"
export ATTEMPT_DIR="$attempt" SDL_AUDIODRIVER=dummy PYTHONUNBUFFERED=1
unset PYTHONOPTIMIZE
log="$attempt/output.log"
cp -- "$frozen" "$attempt/work.sh"
sha256sum "$attempt/work.sh" > "$attempt/work.sha256"
pwd -P > "$attempt/workdir"
date -u +%FT%TZ > "$attempt/start.utc"
result_code=0
bash -e -o pipefail "$attempt/work.sh" >"$log" 2>&1 || result_code=$?
date -u +%FT%TZ > "$attempt/end.utc"
printf '%s\n' "$result_code" > "$attempt/.exit.tmp"
mv -T -- "$attempt/.exit.tmp" "$attempt/exit.code"
if [[ $result_code == 0 ]]; then state=succeeded; else state=failed; fi
report
exit "$result_code"
