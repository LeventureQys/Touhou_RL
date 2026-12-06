"""WP02.2: does the ``fast`` teacher clear Stage 1 on the 20 Stage-1 dev seeds?

This is the *measurement* the v4.1.0 teacher-collection decision asks for: before
paying for a data run with the expensive teacher profile, run the cheap one on the
same 20 development seeds (``1000..1019``), the same Stage-1 face, the same
``--max-frames 19887`` cap (``ceil(1.5 * 13258)`` human frames) and the same
engine build the G1 ``v2h`` round used, and count how many runs actually clear.

    python tools/rl/v410_teacher_fast20.py \
        --engine /root/Touhou_RL/third_party/th08-rl/build/rl_laser/th08-modern \
        --expected-sha 1462829b... --seeds 1000-1019 --mode fast

The tool only *drives* :mod:`tools.rl.v400_teacher` as a subprocess, one engine
process per run, and turns each run's own report into one JSONL line.  It never
re-implements, tunes or overrides the teacher policy: every flag is the one the
WP02.2 task states.  ``fast`` is *not* swapped for ``v2h`` if it loses -- a losing
batch is the answer, and the summary says so in words.

Two things are deliberately strict:

``stage_clear``
    the report's own ``stage_clear`` (the engine's stage index moved).  A run
    that is merely alive at the frame cap is ``stop_reason=max_frames`` and is
    **not** a clear.
``fast_gate``
    ``clear_count >= 18`` of the 20 declared seeds **and** no execution or
    verification inconsistency (non-zero exit, non-``ok`` status, engine SHA
    mismatch, a report whose ``mode`` is not the requested one, or a decision
    count that does not match ``decisions * verify_k`` verified plans).  A gate
    that is *almost* met is still not met; the threshold is never rewritten.

Workers and game data
    The engine rewrites ``score.dat`` / ``th08.cfg`` on every run, so two workers
    must never share a data directory.  Every worker slot owns exactly one
    ``inst<k>`` directory for the whole batch; a slot is reused only after its
    previous run finished.

Artefacts (nothing outside the two paths given on the command line, plus the
``--tmp-dir`` run directory, is written):

``--out-jsonl``
    one line per seed: frames, deaths, stage_clear, stop_reason, exit_code,
    wall_s, engine SHA, mode, data_dir, worker and the flags the gate uses.
``--out-summary``
    schema ``v410-fast20/1``: ``runs``, ``summary``, ``comparison_v2h``,
    ``fast_gate``, ``status``/``pass``.

Exit codes
    ``0`` the declared batch finished completely (the gate passed, or the batch is
    a slice smaller than the threshold -- a one-seed smoke run is reported as
    ``status=smoke`` and is never a gate pass); ``1`` every declared seed
    finished but the 18/20 gate did not pass; ``2`` a seed is missing/failed, or
    the command was rejected before starting (bad seeds/data dirs, engine SHA
    mismatch).

The batch is resumable: a seed already recorded in ``--out-jsonl`` with the same
mode, engine SHA and a zero exit code is skipped (``--force`` re-runs it), so a
killed batch can be continued without re-buying finished episodes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import sys
import time
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

SCHEMA = "v410-fast20/1"

REPO_ROOT = Path(__file__).resolve().parents[2]

#: The engine build the G1 ``v2h`` round measured (G1 v2h, 2026-11-09).
DEFAULT_ENGINE = "/root/Touhou_RL/third_party/th08-rl/build/rl_laser/th08-modern"
DEFAULT_ENGINE_SHA = "1462829ba756bab49aae0878686988687dbaa109ea1750729d1202b555340d2f"

#: ``S1N``: the 20 Stage-1 development seeds.
DEFAULT_SEEDS = "1000-1019"
S1N_SEEDS = tuple(range(1000, 1020))

DEFAULT_STAGE = 0
DEFAULT_DIFFICULTY = "normal"
#: ``ceil(1.5 * Stage1_normal_human_frames = 13258)`` -- the G1 cap, unchanged.
DEFAULT_MAX_FRAMES = 19887
DEFAULT_DECISIONS = 10000
DEFAULT_WORKERS = 6
DEFAULT_DATA_ROOT = "/root/v400-data/g1"
DEFAULT_TMP_DIR = "/tmp/v410_fast20"

DEFAULT_OUT_JSONL = "Document/Update/Alpha/v4.1.0/evidence/WP02/fast20.jsonl"
DEFAULT_OUT_SUMMARY = "Document/Update/Alpha/v4.1.0/evidence/WP02/fast20_summary.json"

#: Read-only reference: the G1 ``v2h`` 20-episode round (20/20, mean 13,532 frames).
DEFAULT_V2H_RUNS = ".tmp_v400_laser/s1n/round1-v2h/runs.jsonl"

TEACHER = "tools/rl/v400_teacher.py"
ENGINE_BINARY_NAME = "th08-modern"

#: The WP02.2 decision threshold: at least 18 of the 20 seeds must clear.
MIN_CLEARS = 18

EXIT_PASS = 0
EXIT_GATE_FAILED = 1
EXIT_NOT_RUN = 2


# ---------------------------------------------------------------------------
# seeds and game data directories
# ---------------------------------------------------------------------------
def parse_seeds(text) -> list[int]:
    """``"1000-1019"`` / ``"1000,1003,1005-1007"`` -> ``[1000, ..., 1019]``.

    A range is inclusive on both ends and never silently reversed: ``1019-1000``
    is an error, not an empty batch.  Duplicates are dropped, order is preserved.
    """

    if text is None:
        text = DEFAULT_SEEDS
    if isinstance(text, (list, tuple)):
        chunks = [str(item) for item in text]
    else:
        chunks = str(text).split(",")
    seeds: list[int] = []
    for chunk in chunks:
        chunk = chunk.strip()
        if not chunk:
            continue
        for part in chunk.split():
            part = part.strip()
            if not part:
                continue
            if "-" in part[1:]:  # keep a leading '-' impossible; seeds are positive
                low_text, high_text = part.split("-", 1)
                low, high = int(low_text), int(high_text)
                if high < low:
                    raise ValueError(f"seed range {part!r} is reversed (high < low)")
                seeds.extend(range(low, high + 1))
            else:
                seeds.append(int(part))
    if not seeds:
        raise ValueError("no seeds given")
    unique: list[int] = []
    seen: set[int] = set()
    for seed in seeds:
        if seed not in seen:
            seen.add(seed)
            unique.append(seed)
    return unique


def data_dirs(data_root: str, workers: int, override: str | None = None) -> list[str]:
    """One game data directory per worker slot (never shared by two workers).

    ``--data-dirs a,b,c`` overrides the ``<data-root>/inst<k>`` convention; the
    caller must then supply at least one directory per worker.
    """

    workers = int(workers)
    if workers < 1:
        raise ValueError(f"workers must be >= 1, got {workers}")
    if override:
        dirs = [item.strip() for item in str(override).split(",") if item.strip()]
    else:
        root = str(data_root).rstrip("/")
        dirs = [f"{root}/inst{index}" for index in range(workers)]
    if len(dirs) < workers:
        raise ValueError(
            f"{workers} workers need {workers} data dirs, only {len(dirs)} given"
        )
    dirs = dirs[:workers]
    # When the root is visible on this host, a missing inst dir is a typo, not a
    # surprise 20 runs later: fail here.  From Windows the WSL path is invisible,
    # so the check is skipped rather than guessed.
    if os.path.isdir(str(data_root)):
        missing = [directory for directory in dirs if not os.path.isdir(directory)]
        if missing:
            raise ValueError(f"game data dirs do not exist: {', '.join(missing)}")
    return dirs


# ---------------------------------------------------------------------------
# engine resolution
# ---------------------------------------------------------------------------
def _join_path(directory: str, name: str) -> str:
    """Join with ``/`` for a POSIX path (this tool's engine lives in WSL)."""

    text = str(directory)
    if text.startswith("/"):
        return text.rstrip("/") + "/" + name
    return str(Path(text) / name)


def _parent_dir(path: str) -> str:
    """Parent of a POSIX or Windows path, without ``pathlib``'s host rewrite.

    ``pathlib.Path("/root/build/th08-modern").parent`` is ``\\root\\build`` when
    this module is imported on Windows; the engine argument is a WSL path and
    must be reported exactly as the task spells it.
    """

    text = str(path).rstrip("/\\")
    cut = max(text.rfind("/"), text.rfind("\\"))
    if cut > 0:
        return text[:cut]
    return "/" if cut == 0 else ""


def resolve_engine(engine: str) -> dict:
    """``{arg, kind, dir, binary}`` for ``--engine`` pointing at a dir *or* a file.

    :mod:`tools.rl.v400_teacher` takes ``--engine <build dir>`` and appends
    ``th08-modern``.  WP02.2's command line names the *binary* instead
    (``.../rl_laser/th08-modern``), so the wrapper keeps the user's argument in
    ``--engine`` verbatim (evidence stays literal) **and** passes
    ``--binary <same path>``: the teacher then hashes exactly the file the task
    names, not ``<file>/th08-modern``.  A directory argument is passed through as
    ``--engine`` with no ``--binary``.
    """

    text = str(engine)
    name = Path(text).name
    if os.path.isfile(text) or (not os.path.isdir(text) and name == ENGINE_BINARY_NAME):
        return {"arg": text, "kind": "binary", "dir": _parent_dir(text), "binary": text}
    return {"arg": text, "kind": "dir", "dir": text, "binary": _join_path(text, ENGINE_BINARY_NAME)}


def sha256_file(path: str | os.PathLike[str], *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def preflight_engine(engine: dict, expected_sha: str) -> dict:
    """Hash the engine locally when it is visible on this host.

    Inside WSL (and on any host that can see the build) this rejects a wrong
    build before 20 teacher processes each pay start-up to reject it.  When the
    path is not visible (a Windows-side invocation of a WSL path), the check is
    recorded as ``checked=false`` and the teacher's own SHA gate still applies.
    """

    binary = str(engine["binary"])
    if not os.path.isfile(binary):
        return {"checked": False, "binary": binary, "reason": "engine binary not visible from this host"}
    actual = sha256_file(binary)
    return {
        "checked": True,
        "binary": binary,
        "sha256": actual,
        "expected": str(expected_sha),
        "match": actual.lower() == str(expected_sha).lower(),
    }


# ---------------------------------------------------------------------------
# teacher invocation
# ---------------------------------------------------------------------------
@dataclass
class Options:
    """Everything one teacher run needs, resolved once for the whole batch."""

    engine: dict
    expected_sha: str
    mode: str = "fast"
    stage: int = DEFAULT_STAGE
    difficulty: str = DEFAULT_DIFFICULTY
    max_frames: int = DEFAULT_MAX_FRAMES
    decisions: int = DEFAULT_DECISIONS
    python: str = field(default_factory=lambda: sys.executable or "python3")
    teacher: str = TEACHER
    repo_root: Path = REPO_ROOT
    tmp_dir: Path = Path(DEFAULT_TMP_DIR)
    timeout_s: float = 3600.0


def teacher_command(
    *,
    seed: int,
    out_path: str,
    data_dir: str,
    options: Options,
) -> list[str]:
    """The exact teacher CLI WP02.2 states, one seed at a time."""

    command = [
        str(options.python),
        str(options.teacher),
        "--decisions",
        str(int(options.decisions)),
        "--max-frames",
        str(int(options.max_frames)),
        "--stop-on-death",
        "--stage",
        str(int(options.stage)),
        "--difficulty",
        str(options.difficulty),
        "--seed",
        str(int(seed)),
        "--mode",
        str(options.mode),
        "--quiet",
        "--out",
        str(out_path),
        "--data-dir",
        str(data_dir),
        "--engine",
        str(options.engine["arg"]),
    ]
    if options.engine.get("kind") == "binary":
        # ``--engine`` keeps the literal WP02.2 argument; ``--binary`` tells the
        # teacher the same string is the file to hash (its ``--engine`` expects a
        # build directory and would otherwise look for ``<file>/th08-modern``).
        command.extend(["--binary", str(options.engine["binary"])])
    command.extend(["--expected-sha", str(options.expected_sha)])
    return command


# ---------------------------------------------------------------------------
# report parsing
# ---------------------------------------------------------------------------
def read_report(jsonl_path: str | os.PathLike[str]) -> tuple[dict, str, int]:
    """``(report, source, lines)`` from one teacher JSONL.

    The teacher writes the ``kind=report`` line *first* and the decision rows
    after it.  The report line is preferred (it is the run summary); if a file
    somehow lacks it, the last JSON object is accepted only when it carries the
    summary fields, and ``source`` records which path was used.
    """

    report = None
    last = None
    lines = 0
    with open(jsonl_path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            lines += 1
            payload = json.loads(line)
            last = payload
            if report is None and isinstance(payload, dict) and payload.get("kind") == "report":
                report = payload
    if report is not None:
        return report, "kind=report", lines
    if isinstance(last, dict) and ("frames_committed" in last or "stop_reason" in last):
        return last, "last_line", lines
    raise ValueError(f"no report line in {jsonl_path}")


def _as_int(value):
    if value is None or isinstance(value, bool):
        return None if value is None else int(value)
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def extract_report(report: dict) -> dict:
    """The per-run fields the gate and the tables use, straight from the report."""

    engine = report.get("engine") or {}
    consistency = report.get("consistency") or {}
    config = report.get("config") or {}
    return {
        "status": report.get("status"),
        "stop_reason": report.get("stop_reason"),
        "stage": _as_int(report.get("stage")),
        "stage_at_stop": _as_int(report.get("stage_at_stop")),
        "stage_clear": bool(report.get("stage_clear")),
        "frames": _as_int(report.get("frames_committed")),
        "survival_frames": _as_int(report.get("survival_frames")),
        "deaths": _as_int(report.get("deaths_observed")),
        "decisions": _as_int(report.get("decisions")),
        "bombs_spent": report.get("bombs_spent"),
        "realtime_multiple": report.get("realtime_multiple"),
        "report_mode": report.get("mode"),
        "report_seed": _as_int(report.get("seed")),
        "engine_sha256": engine.get("sha256"),
        "engine_sha_match": engine.get("match"),
        "engine_path": engine.get("path"),
        "consistency": consistency,
        "plans_verified": _as_int(consistency.get("plans_verified")),
        "verify_k": _as_int(config.get("verify_k")),
    }


def classify_run(run: dict, *, mode: str) -> dict:
    """Execution/verification consistency for one recorded run.

    ``execution_ok`` asks whether the run finished the way the teacher's own
    contract says a complete run finishes: zero exit, ``status=ok`` and a report.
    ``verification_ok`` asks whether the record proves the run was the one that
    was ordered: the report's ``mode`` is the requested profile, the engine hash
    matched, and ``decisions * verify_k`` plans were engine-verified (a partial
    verification would make the clear count a different claim).
    """

    report_mode = run.get("report_mode")
    decisions = _as_int(run.get("decisions")) or 0
    verify_k = _as_int(run.get("verify_k")) or 0
    expected_plans = decisions * verify_k
    plans_verified = _as_int(run.get("plans_verified")) or 0
    return {
        "completed": bool(run.get("completed")),
        "exit_code": run.get("exit_code"),
        "mode_ok": report_mode == mode,
        "engine_sha_match": run.get("engine_sha_match") is True,
        "plans_verified": plans_verified,
        "plans_verified_expected": expected_plans,
        "plans_verified_ok": expected_plans > 0 and plans_verified == expected_plans,
        "execution_ok": bool(run.get("completed"))
        and run.get("exit_code") == 0
        and run.get("status") == "ok",
        "verification_ok": report_mode == mode
        and run.get("engine_sha_match") is True
        and expected_plans > 0
        and plans_verified == expected_plans,
    }


# ---------------------------------------------------------------------------
# one run
# ---------------------------------------------------------------------------
def timestamp() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def run_one(
    seed: int,
    slot: int,
    data_dir: str,
    *,
    options: Options,
    spawn=subprocess.run,
) -> dict:
    """Run one seed and return its JSONL record (never raises for a failed run)."""

    tmp_dir = Path(options.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    out_jsonl = tmp_dir / f"{seed}.jsonl"
    log_path = tmp_dir / f"{seed}.log"
    command = teacher_command(seed=seed, out_path=str(out_jsonl), data_dir=data_dir, options=options)
    record = {
        "schema": SCHEMA,
        "seed": int(seed),
        "mode": str(options.mode),
        "stage": int(options.stage),
        "difficulty": str(options.difficulty),
        "max_frames": int(options.max_frames),
        "decisions_requested": int(options.decisions),
        "worker": int(slot),
        "data_dir": str(data_dir),
        "command": command,
        "started_at": timestamp(),
        "finished_at": None,
        "wall_s": None,
        "exit_code": None,
        "completed": False,
        "error": None,
        "jsonl": str(out_jsonl),
        "log": str(log_path),
        "report_source": None,
        "jsonl_lines": None,
    }
    started = time.perf_counter()
    try:
        proc = spawn(
            command,
            cwd=str(options.repo_root),
            capture_output=True,
            text=True,
            timeout=float(options.timeout_s),
        )
        record["wall_s"] = round(time.perf_counter() - started, 3)
        record["exit_code"] = int(proc.returncode)
        log_text = proc.stdout or ""
        if proc.stderr:
            log_text = f"{log_text}\n[stderr]\n{proc.stderr}"
        log_path.write_text(log_text, encoding="utf-8")
        if not out_jsonl.is_file():
            record["error"] = "teacher wrote no JSONL"
        else:
            try:
                report, source, lines = read_report(out_jsonl)
                record.update(extract_report(report))
                record["report_source"] = source
                record["jsonl_lines"] = lines
                record["completed"] = True
                if record.get("report_seed") is not None and int(record["report_seed"]) != int(seed):
                    record["error"] = f"report seed {record['report_seed']} != requested {seed}"
            except Exception as error:  # a truncated JSONL must not look like a run
                record["error"] = f"{type(error).__name__}: {error}"
    except subprocess.TimeoutExpired as error:
        record["wall_s"] = round(time.perf_counter() - started, 3)
        record["exit_code"] = -9
        record["error"] = f"timeout after {options.timeout_s}s"
        log_text = ""
        if error.stdout:
            log_text += error.stdout if isinstance(error.stdout, str) else error.stdout.decode("utf-8", "replace")
        if error.stderr:
            log_text += "\n[stderr]\n" + (
                error.stderr if isinstance(error.stderr, str) else error.stderr.decode("utf-8", "replace")
            )
        log_path.write_text(log_text, encoding="utf-8")
    except Exception as error:  # pragma: no cover - subprocess/env failure
        record["wall_s"] = round(time.perf_counter() - started, 3)
        record["exit_code"] = -1
        record["error"] = f"{type(error).__name__}: {error}"
        log_path.write_text(record["error"], encoding="utf-8")
    record["finished_at"] = timestamp()
    classification = classify_run(record, mode=str(options.mode))
    record.update(
        {
            "execution_ok": classification["execution_ok"],
            "verification_ok": classification["verification_ok"],
            "plans_verified_expected": classification["plans_verified_expected"],
        }
    )
    return record


# ---------------------------------------------------------------------------
# batch execution (one worker slot == one game data dir)
# ---------------------------------------------------------------------------
def execute(
    seeds: list[int],
    *,
    workers: int,
    dirs: list[str],
    runner,
    emit=None,
    on_record=None,
) -> list[dict]:
    """Run ``seeds`` with at most ``workers`` in flight, one slot per data dir.

    ``runner(seed, slot, data_dir) -> record``.  A slot is only handed a new seed
    after its previous run returned, so ``dirs[slot]`` is never used by two
    processes at once.  With ``workers == 1`` this is a plain loop.  ``on_record``
    is called as soon as a record lands (the caller appends it to the evidence
    JSONL, which is what makes a killed batch resumable).
    """

    seeds = list(seeds)
    workers = max(1, int(workers))
    if len(dirs) < workers:
        raise ValueError(f"{workers} workers but {len(dirs)} data dirs")
    records: list[dict] = []
    if not seeds:
        return records

    def keep(record: dict) -> None:
        records.append(record)
        if on_record is not None:
            on_record(record)

    if workers == 1 or len(seeds) == 1:
        for seed in seeds:
            record = runner(int(seed), 0, dirs[0])
            keep(record)
            if emit:
                emit(record, len(records), len(seeds))
        return records

    free = list(range(workers))
    queue = [int(seed) for seed in seeds]
    running: dict = {}

    def submit_one() -> bool:
        if not queue or not free:
            return False
        seed = queue.pop(0)
        slot = free.pop(0)
        future = pool.submit(runner, seed, slot, dirs[slot])
        running[future] = (seed, slot)
        return True

    with ThreadPoolExecutor(max_workers=workers) as pool:
        while len(running) < workers and submit_one():
            pass
        while running:
            finished, _ = wait(list(running), return_when=FIRST_COMPLETED)
            for future in finished:
                _seed, slot = running.pop(future)
                free.append(slot)
                free.sort()
                record = future.result()
                keep(record)
                if emit:
                    emit(record, len(records), len(seeds))
                submit_one()
    return records


# ---------------------------------------------------------------------------
# statistics + the gate
# ---------------------------------------------------------------------------
def _median(values: list[int]) -> float | None:
    return float(statistics.median(values)) if values else None


def _histogram(values) -> dict:
    out: dict = {}
    for value in values:
        key = str(value)
        out[key] = out.get(key, 0) + 1
    return out


def summarize_runs(runs: list[dict], declared_seeds: list[int]) -> dict:
    """Aggregate the batch: coverage, clears, frames, deaths, wall clock."""

    by_seed = {int(run["seed"]): run for run in runs if run.get("seed") is not None}
    declared = [int(seed) for seed in declared_seeds]
    recorded = [seed for seed in declared if seed in by_seed]
    missing = [seed for seed in declared if seed not in by_seed]
    completed_runs = [by_seed[seed] for seed in recorded if by_seed[seed].get("completed")]
    completed_seeds = {int(run["seed"]) for run in completed_runs}
    clears = [run for run in completed_runs if run.get("stage_clear")]
    frames = [int(run["frames"]) for run in completed_runs if run.get("frames") is not None]
    deaths = [int(run["deaths"]) for run in completed_runs if run.get("deaths") is not None]
    walls = [float(run["wall_s"]) for run in completed_runs if run.get("wall_s") is not None]
    clear_seeds = [int(run["seed"]) for run in clears]
    not_cleared = [seed for seed in declared if seed in completed_seeds and seed not in clear_seeds]
    failed = [
        int(run["seed"])
        for run in (by_seed[seed] for seed in recorded)
        if not run.get("completed") or run.get("exit_code") != 0
    ]
    return {
        "declared": len(declared),
        "recorded": len(recorded),
        "completed": len(completed_runs),
        "missing": missing,
        "failed": failed,
        "clears": len(clears),
        "clear_seeds": clear_seeds,
        "not_cleared_seeds": not_cleared,
        "clear_rate_declared": (len(clears) / len(declared)) if declared else None,
        "clear_rate_completed": (len(clears) / len(completed_runs)) if completed_runs else None,
        "frames_mean": (sum(frames) / len(frames)) if frames else None,
        "frames_median": _median(frames),
        "frames_min": min(frames) if frames else None,
        "frames_max": max(frames) if frames else None,
        "frames_total": sum(frames) if frames else 0,
        "deaths_total": sum(deaths) if deaths else 0,
        "deaths_mean_per_episode": (sum(deaths) / len(deaths)) if deaths else None,
        "episodes_with_death": sum(1 for value in deaths if value > 0),
        "wall_total_s": round(sum(walls), 3) if walls else 0.0,
        "wall_mean_s": round(sum(walls) / len(walls), 3) if walls else None,
        "wall_max_s": max(walls) if walls else None,
        "stop_reasons": _histogram([run.get("stop_reason") for run in completed_runs]),
        "exit_codes": _histogram([run.get("exit_code") for run in completed_runs]),
        "modes": _histogram([run.get("report_mode") for run in completed_runs]),
        "per_seed": [
            {
                "seed": seed,
                "stage_clear": bool(by_seed[seed].get("stage_clear")) if seed in by_seed else None,
                "frames": by_seed[seed].get("frames") if seed in by_seed else None,
                "deaths": by_seed[seed].get("deaths") if seed in by_seed else None,
                "stop_reason": by_seed[seed].get("stop_reason") if seed in by_seed else None,
                "exit_code": by_seed[seed].get("exit_code") if seed in by_seed else None,
                "wall_s": by_seed[seed].get("wall_s") if seed in by_seed else None,
                "worker": by_seed[seed].get("worker") if seed in by_seed else None,
                "data_dir": by_seed[seed].get("data_dir") if seed in by_seed else None,
                "status": "missing" if seed not in by_seed else ("ok" if by_seed[seed].get("completed") else "failed"),
            }
            for seed in declared
        ],
    }


def fast_gate(runs: list[dict], summary: dict, *, mode: str, min_clears: int = MIN_CLEARS) -> dict:
    """``clear_count >= 18`` **and** no execution/verification inconsistency.

    A batch smaller than the threshold (a one-seed smoke run) cannot *be* the
    18/20 gate: it is reported as ``applicable=false`` and never counts as a
    pass, so a smoke slice cannot be mistaken for the WP02.2 verdict.
    """

    execution_bad = [
        int(run["seed"])
        for run in runs
        if run.get("seed") is not None and not classify_run(run, mode=mode)["execution_ok"]
    ]
    verification_bad = [
        int(run["seed"])
        for run in runs
        if run.get("seed") is not None and not classify_run(run, mode=mode)["verification_ok"]
    ]
    execution_ok = not execution_bad
    verification_ok = not verification_bad
    complete = summary["missing"] == [] and summary["completed"] == summary["declared"]
    applicable = summary["declared"] >= int(min_clears)
    required = min(int(min_clears), summary["declared"])
    passed = bool(
        complete and applicable and summary["clears"] >= required and execution_ok and verification_ok
    )
    if summary["missing"]:
        note = (
            f"批次未跑完：{len(summary['missing'])} 个种子没有结果，"
            "fast_gate 不能在缺局的情况下判定"
        )
        recommendation = "hold"
    elif not applicable:
        note = (
            f"smoke 切片（{summary['declared']} 个种子 < 阈值 {min_clears}），"
            "fast_gate 不构成 WP02.2 的 18/20 判定"
        )
        recommendation = "hold"
    elif summary["clears"] < int(min_clears):
        note = "fast 未达 18/20，后续应使用完整/v2h 教师"
        recommendation = "full/v2h"
    elif not execution_ok or not verification_ok:
        note = (
            f"clear_count {summary['clears']}/{summary['declared']} 达标，但存在执行/验证不一致"
            f"（执行 {len(execution_bad)} 局、验证 {len(verification_bad)} 局），fast_gate 不通过"
        )
        recommendation = "hold"
    else:
        note = (
            f"fast 达到 18/20 过面门（{summary['clears']}/{summary['declared']}），"
            "执行与验证一致：后续教师采集可用 fast"
        )
        recommendation = "fast"
    return {
        "rule": f"clear_count >= {min_clears} of {summary['declared']} AND no execution/verification inconsistency",
        "min_clears": int(min_clears),
        "required_clears": required,
        "applicable": applicable,
        "declared": summary["declared"],
        "completed": summary["completed"],
        "clears": summary["clears"],
        "clear_rate": summary["clear_rate_declared"],
        "all_seeds_recorded": summary["missing"] == [],
        "complete": complete,
        "execution_ok": execution_ok,
        "verification_ok": verification_ok,
        "execution_inconsistent_seeds": execution_bad,
        "verification_inconsistent_seeds": verification_bad,
        "passed": passed,
        "note": note,
        "recommendation": recommendation,
    }


# ---------------------------------------------------------------------------
# the read-only ``v2h`` comparison
# ---------------------------------------------------------------------------
def load_jsonl(path: str | os.PathLike[str]) -> list[dict]:
    """Read a JSONL file, skipping a torn trailing line (resume after a kill)."""

    path = Path(path)
    if not path.is_file():
        return []
    records = []
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return records


def compare_v2h(path: str | os.PathLike[str], runs: list[dict], declared_seeds: list[int]) -> dict:
    """Compare the batch with the G1 ``v2h`` 20-episode round (read only).

    ``v2h``'s ``runs.jsonl`` is opened, never written: the only thing this
    function produces is a descriptive delta table.  A missing file is reported
    as ``available=false`` instead of failing the batch.
    """

    path = Path(path)
    declared = [int(seed) for seed in declared_seeds]
    if not path.is_file():
        return {
            "available": False,
            "source": str(path),
            "reason": "v2h reference JSONL not found; no comparison computed",
            "declared": len(declared),
        }
    v2h_records = load_jsonl(path)
    v2h_by_seed = {
        int(record["seed"]): record
        for record in v2h_records
        if record.get("seed") is not None and record.get("completed", True)
    }
    fast_by_seed = {int(run["seed"]): run for run in runs if run.get("seed") is not None}
    pairs = []
    for seed in declared:
        fast = fast_by_seed.get(seed)
        baseline = v2h_by_seed.get(seed)
        if fast is None or baseline is None:
            continue
        fast_frames = _as_int(fast.get("frames"))
        v2h_frames = _as_int(baseline.get("frames"))
        pairs.append(
            {
                "seed": seed,
                "fast_frames": fast_frames,
                "v2h_frames": v2h_frames,
                "delta_frames": (fast_frames - v2h_frames)
                if fast_frames is not None and v2h_frames is not None
                else None,
                "fast_clear": bool(fast.get("stage_clear")),
                "v2h_clear": bool(baseline.get("stage_clear")),
                "fast_deaths": _as_int(fast.get("deaths")),
                "v2h_deaths": _as_int(baseline.get("deaths")),
            }
        )
    v2h_frames = [int(record["frames"]) for record in v2h_by_seed.values() if record.get("frames") is not None]
    v2h_walls = [float(record["wall_s"]) for record in v2h_by_seed.values() if record.get("wall_s") is not None]
    fast_frames = [pair["fast_frames"] for pair in pairs if pair["fast_frames"] is not None]
    deltas = [pair["delta_frames"] for pair in pairs if pair["delta_frames"] is not None]
    fast_mean = (sum(fast_frames) / len(fast_frames)) if fast_frames else None
    v2h_mean = (sum(v2h_frames) / len(v2h_frames)) if v2h_frames else None
    return {
        "available": True,
        "source": str(path),
        "source_sha256": sha256_file(path),
        "reference_profile": "v2h",
        "reference_note": (
            "G1 v2h round 1 (20/20 clears); same engine SHA, same stage/difficulty, "
            "same 19887 frame cap; the recorded command used --decisions 4979, which "
            "is above the frame cap / 4 and therefore equivalent coverage"
        ),
        "declared": len(declared),
        "found": len(pairs),
        "missing_in_v2h": [seed for seed in declared if seed not in v2h_by_seed],
        "missing_in_fast": [seed for seed in declared if seed not in fast_by_seed],
        "v2h_clears": sum(1 for record in v2h_by_seed.values() if record.get("stage_clear")),
        "v2h_clear_rate": (
            sum(1 for record in v2h_by_seed.values() if record.get("stage_clear")) / len(v2h_by_seed)
        )
        if v2h_by_seed
        else None,
        "v2h_frames_mean": v2h_mean,
        "v2h_frames_median": _median(v2h_frames),
        "v2h_wall_mean_s": round(sum(v2h_walls) / len(v2h_walls), 3) if v2h_walls else None,
        "fast_frames_mean": fast_mean,
        "fast_frames_median": _median(fast_frames),
        "deltas": {
            "frames_mean": (fast_mean - v2h_mean) if fast_mean is not None and v2h_mean is not None else None,
            "frames_mean_ratio": (fast_mean / v2h_mean) if fast_mean is not None and v2h_mean else None,
            "frames_total": sum(deltas) if deltas else None,
            "clears": (sum(1 for pair in pairs if pair["fast_clear"]) - sum(1 for pair in pairs if pair["v2h_clear"])),
            "seeds_faster": sum(1 for value in deltas if value < 0),
            "seeds_slower": sum(1 for value in deltas if value > 0),
            "seeds_equal": sum(1 for value in deltas if value == 0),
        },
        "paired": pairs,
    }


# ---------------------------------------------------------------------------
# summary assembly + files
# ---------------------------------------------------------------------------
def build_summary(
    *,
    runs: list[dict],
    seeds: list[int],
    options: Options,
    comparison: dict,
    preflight: dict,
    generated_at: str | None = None,
    min_clears: int = MIN_CLEARS,
) -> dict:
    """The ``v410-fast20/1`` payload written to ``--out-summary``."""

    summary = summarize_runs(runs, seeds)
    gate = fast_gate(runs, summary, mode=str(options.mode), min_clears=min_clears)
    sha_values = sorted({str(run.get("engine_sha256")) for run in runs if run.get("engine_sha256")})
    complete = summary["missing"] == [] and summary["completed"] == summary["declared"]
    if not complete:
        status = "partial"
    elif not gate["applicable"]:
        status = "smoke"
    elif gate["passed"]:
        status = "passed"
    else:
        status = "failed"
    return {
        "schema": SCHEMA,
        "generated_at": generated_at or timestamp(),
        "status": status,
        "pass": bool(gate["passed"]),
        "mode": str(options.mode),
        "engine": {
            "arg": options.engine["arg"],
            "kind": options.engine["kind"],
            "dir": options.engine["dir"],
            "binary": options.engine["binary"],
            "expected_sha256": str(options.expected_sha),
            "sha256_seen": sha_values,
            "sha_match_all": bool(runs) and all(run.get("engine_sha_match") is True for run in runs),
            "preflight": preflight,
        },
        "params": {
            "stage": int(options.stage),
            "difficulty": str(options.difficulty),
            "max_frames": int(options.max_frames),
            "decisions": int(options.decisions),
            "teacher": str(options.teacher),
            "python": str(options.python),
            "tmp_dir": str(options.tmp_dir),
            "timeout_s": float(options.timeout_s),
        },
        "seeds": [int(seed) for seed in seeds],
        "runs": runs,
        "summary": summary,
        "comparison_v2h": comparison,
        "fast_gate": gate,
    }


def append_jsonl(path: str | os.PathLike[str], record: dict) -> Path:
    """Append one finished run immediately, so a killed batch stays resumable."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
        handle.flush()
    return path


def write_jsonl(path: str | os.PathLike[str], runs: list[dict], seeds: list[int]) -> Path:
    """One line per declared seed, in seed order (last record wins).

    The evidence file is written directly (no sibling ``.tmp`` file): WP02.2's
    write whitelist names exactly ``fast20.jsonl`` / ``fast20_summary.json``, and
    a transient extra file in that directory would be outside it.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    by_seed = {int(run["seed"]): run for run in runs if run.get("seed") is not None}
    lines = []
    for seed in seeds:
        record = by_seed.get(int(seed))
        if record is not None:
            lines.append(json.dumps(record, ensure_ascii=False))
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def write_summary(path: str | os.PathLike[str], payload: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# cli
# ---------------------------------------------------------------------------
def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--engine", default=DEFAULT_ENGINE,
                        help="engine build dir or the th08-modern binary (default: the G1 v2h build)")
    parser.add_argument("--expected-sha", default=DEFAULT_ENGINE_SHA,
                        help="required SHA-256 of the engine binary")
    parser.add_argument("--seeds", nargs="+", default=[DEFAULT_SEEDS],
                        help="seeds as 1000-1019 or a list (default: 1000-1019)")
    parser.add_argument("--mode", default="fast", help="teacher profile (default: fast)")
    parser.add_argument("--stage", type=int, default=DEFAULT_STAGE,
                        help="0-based engine stage index (default: 0 = Stage 1)")
    parser.add_argument("--difficulty", default=DEFAULT_DIFFICULTY)
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS)
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS,
                        help="parallel teacher processes, one game data dir each (default: 6)")
    parser.add_argument("--data-root", default=DEFAULT_DATA_ROOT,
                        help="root of the per-worker inst<k> game dirs (default: /root/v400-data/g1)")
    parser.add_argument("--data-dirs", default=None,
                        help="comma-separated game dirs, one per worker (overrides --data-root)")
    parser.add_argument("--tmp-dir", default=DEFAULT_TMP_DIR,
                        help="per-run teacher JSONL/logs (default: /tmp/v410_fast20)")
    parser.add_argument("--out-jsonl", default=str(REPO_ROOT / DEFAULT_OUT_JSONL))
    parser.add_argument("--out-summary", default=str(REPO_ROOT / DEFAULT_OUT_SUMMARY))
    parser.add_argument("--v2h-runs", default=str(REPO_ROOT / DEFAULT_V2H_RUNS),
                        help="read-only G1 v2h reference JSONL")
    parser.add_argument("--python", default=sys.executable or "python3",
                        help="interpreter for the teacher CLI")
    parser.add_argument("--teacher", default=TEACHER, help="teacher CLI path (repo-relative)")
    parser.add_argument("--timeout", type=float, default=3600.0, help="per-run hard timeout (s)")
    parser.add_argument("--min-clears", type=int, default=MIN_CLEARS,
                        help="WP02.2 threshold (default 18; do not lower it to pass)")
    parser.add_argument("--force", action="store_true", help="re-run seeds already in --out-jsonl")
    parser.add_argument("--no-preflight", action="store_true",
                        help="skip the local engine SHA hash (the teacher still gates it)")
    parser.add_argument("--quiet", action="store_true", help="only print the final verdict")
    return parser.parse_args(argv)


def _progress_line(record: dict, done: int, total: int) -> str:
    return (
        "[fast20] seed={seed} clear={clear} frames={frames} deaths={deaths} stop={stop} "
        "exit={code} wall={wall}s worker={worker} ({done}/{total})"
    ).format(
        seed=record.get("seed"),
        clear=record.get("stage_clear"),
        frames=record.get("frames"),
        deaths=record.get("deaths"),
        stop=record.get("stop_reason") if record.get("completed") else record.get("error"),
        code=record.get("exit_code"),
        wall=record.get("wall_s"),
        worker=record.get("worker"),
        done=done,
        total=total,
    )


def _done_seeds(records: list[dict], *, mode: str, expected_sha: str) -> set[int]:
    """Seeds a previous, identical batch already finished (resume support)."""

    done = set()
    for record in records:
        if not record.get("completed") or record.get("exit_code") != 0:
            continue
        if str(record.get("mode")) != str(mode):
            continue
        sha = str(record.get("engine_sha256") or "").lower()
        if sha != str(expected_sha).lower():
            continue
        if record.get("seed") is not None:
            done.add(int(record["seed"]))
    return done


def main(argv=None, *, runner=None, spawn=subprocess.run) -> int:
    args = parse_args(argv)
    try:
        seeds = parse_seeds(args.seeds)
    except (TypeError, ValueError) as error:
        print(f"[fast20] bad --seeds: {error}", file=sys.stderr, flush=True)
        return EXIT_NOT_RUN
    if args.min_clears < 1:
        print(f"[fast20] --min-clears must be >= 1, got {args.min_clears}", file=sys.stderr, flush=True)
        return EXIT_NOT_RUN
    workers = max(1, int(args.workers))
    try:
        dirs = data_dirs(args.data_root, workers, args.data_dirs)
    except ValueError as error:
        print(f"[fast20] bad data dirs: {error}", file=sys.stderr, flush=True)
        return EXIT_NOT_RUN
    engine = resolve_engine(args.engine)
    options = Options(
        engine=engine,
        expected_sha=str(args.expected_sha),
        mode=str(args.mode),
        stage=int(args.stage),
        difficulty=str(args.difficulty),
        max_frames=int(args.max_frames),
        decisions=int(args.decisions),
        python=str(args.python),
        teacher=str(args.teacher),
        repo_root=REPO_ROOT,
        tmp_dir=Path(args.tmp_dir),
        timeout_s=float(args.timeout),
    )
    preflight = (
        {"checked": False, "reason": "--no-preflight"}
        if args.no_preflight
        else preflight_engine(engine, options.expected_sha)
    )
    if preflight.get("checked") and not preflight.get("match"):
        print(
            f"[fast20] engine SHA mismatch: {preflight.get('sha256')} != {options.expected_sha}",
            file=sys.stderr,
            flush=True,
        )
        return EXIT_NOT_RUN
    if not args.quiet:
        print(
            f"[fast20] mode={options.mode} stage={options.stage} difficulty={options.difficulty} "
            f"max_frames={options.max_frames} seeds={seeds[0]}..{seeds[-1]} ({len(seeds)}) "
            f"workers={workers} engine={engine['arg']}",
            flush=True,
        )

    existing = [] if args.force else load_jsonl(args.out_jsonl)
    done = _done_seeds(existing, mode=options.mode, expected_sha=options.expected_sha)
    pending = [seed for seed in seeds if seed not in done]
    skipped = [seed for seed in seeds if seed in done]
    if skipped and not args.quiet:
        print(f"[fast20] already recorded (same mode+engine+exit 0): {skipped}", flush=True)

    if runner is None:
        def runner(seed, slot, data_dir):  # type: ignore[misc]
            return run_one(seed, slot, data_dir, options=options, spawn=spawn)

    emit = None if args.quiet else (lambda record, done_n, total: print(_progress_line(record, done_n, total), flush=True))
    new_records = execute(
        pending,
        workers=workers,
        dirs=dirs,
        runner=runner,
        emit=emit,
        # Each finished run is appended immediately: a killed batch keeps every
        # number it already earned, and the next invocation skips those seeds.
        on_record=lambda record: append_jsonl(args.out_jsonl, record),
    )

    merged: dict[int, dict] = {
        int(record["seed"]): record for record in existing if record.get("seed") is not None
    }
    for record in new_records:
        merged[int(record["seed"])] = record
    records = [merged[seed] for seed in seeds if seed in merged]

    comparison = compare_v2h(args.v2h_runs, records, seeds)
    summary = build_summary(
        runs=records,
        seeds=seeds,
        options=options,
        comparison=comparison,
        preflight=preflight,
        min_clears=int(args.min_clears),
    )
    jsonl_path = write_jsonl(args.out_jsonl, records, seeds)
    summary_path = write_summary(args.out_summary, summary)
    gate = summary["fast_gate"]
    batch = summary["summary"]
    # ``passed`` is False for a slice smaller than the threshold; printing FAIL
    # there would misread a healthy smoke run as a lost gate.
    if gate["passed"]:
        gate_label = "PASS"
    elif not gate["applicable"]:
        gate_label = "N/A (slice < threshold)"
    else:
        gate_label = "FAIL"
    print(
        "[fast20] {status}: clears={clears}/{declared} frames_mean={mean} frames_median={median} "
        "missing={missing} failed={failed} fast_gate={gate}".format(
            status=summary["status"].upper(),
            clears=batch["clears"],
            declared=batch["declared"],
            mean=None if batch["frames_mean"] is None else round(batch["frames_mean"], 1),
            median=batch["frames_median"],
            missing=batch["missing"],
            failed=batch["failed"],
            gate=gate_label,
        ),
        flush=True,
    )
    print(f"[fast20] {gate['note']}", flush=True)
    if not args.quiet:
        print(f"[fast20] jsonl={jsonl_path} summary={summary_path}", flush=True)
        print(markdown_table(summary), flush=True)
    if not gate["complete"]:
        return EXIT_NOT_RUN
    if gate["applicable"] and not gate["passed"]:
        return EXIT_GATE_FAILED
    return EXIT_PASS


def markdown_table(summary: dict) -> str:
    """The per-seed table ``FAST20.md`` reuses verbatim."""

    batch = summary["summary"]
    lines = [
        "| # | seed | clear | frames | deaths | stop_reason | wall_s | exit | worker | data_dir |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for index, row in enumerate(batch["per_seed"], start=1):
        lines.append(
            "| {i} | {seed} | {clear} | {frames} | {deaths} | {stop} | {wall} | {code} | {worker} | {data} |".format(
                i=index,
                seed=row["seed"],
                clear=("**true**" if row["stage_clear"] else "false") if row["status"] == "ok" else "n/a",
                frames=row["frames"] if row["status"] == "ok" else "n/a",
                deaths=row["deaths"] if row["status"] == "ok" else "n/a",
                stop=row["stop_reason"] if row["status"] == "ok" else row["status"],
                wall=row["wall_s"],
                code=row["exit_code"],
                worker=row["worker"],
                data=row["data_dir"],
            )
        )
    lines.append("")
    lines.append(
        "clears {clears}/{declared} = {rate}; frames mean {mean} / median {median}; "
        "deaths total {deaths}".format(
            clears=batch["clears"],
            declared=batch["declared"],
            rate="n/a" if batch["clear_rate_declared"] is None else f"{100.0 * batch['clear_rate_declared']:.1f}%",
            mean="n/a" if batch["frames_mean"] is None else f"{batch['frames_mean']:.1f}",
            median="n/a" if batch["frames_median"] is None else f"{batch['frames_median']:.1f}",
            deaths=batch["deaths_total"],
        )
    )
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
