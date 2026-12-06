"""v4.1.0 WP02.5 — one real teacher death run, so ``verified_dead`` has a real sample.

Why this tool exists
--------------------
WP02.4 (:mod:`touhou_rl.v410.teacher_calibration`) calibrated the survival label
to model consistency and re-labelled the existing seed-1000 ``fast`` stage-0
teacher JSONL.  That corpus contains **no death at all**: the run observed 0
deaths, so ``verified_dead`` stayed 0 and the death branch of the label
(:func:`teacher_calibration.classify_plan`'s ``died=True`` -> ``verified_dead``)
was only covered by synthetic tests.  WP02.4's own summary says so in its
``limits`` block.  This tool answers exactly that gap and nothing else:

    does a *real* engine run of the v4.0 teacher produce at least one verified
    plan whose engine verdict is ``died=True``, and does the WP02.4 label then
    read ``verified_dead`` for it?

It drives :mod:`tools.rl.v400_teacher` as one subprocess (fixed ``argv``, no
shell, no re-implementation of the policy), parses the JSONL the teacher writes,
converts every decision row with :func:`teacher_calibration.convert_teacher_row_calibrated`
and writes:

``--summary``
    schema ``v410-teacher-death-probe/1``: the engine SHA, stage/seed, exit code,
    frames, ``died_true`` / ``verified_dead`` / ``verified_alive`` / ``unknown`` /
    ``model_mismatch``, the first death, the calibration that produced the
    verdicts, the attempt list and ``no_dead_sample``.
``--sample``
    up to ``--sample-limit`` (default 100) **verified plans with ``died=True``**,
    one JSON object per line, schema ``v410-teacher-dead-sample/1``.  When the run
    dies nowhere the file is written empty and the summary says
    ``no_dead_sample=true`` — an empty sample is a measurement, never padded with
    a ``died=False`` plan.

Stage and seed
--------------
The v4.0 D1 shards are the reason the target is stage 7 / seed 1: in
``.tmp_v400_d1`` the shard ``d1-s7d1-n3218-seed1-shard`` ended with
``stop_reason=death`` and ``deaths=1``, i.e. the ``fast`` teacher really dies on
engine stage index 7 (the player-visible Stage 6B), difficulty 1, seed 1.
``--stage`` is the teacher's **0-based** engine index (``--stage 7``), the same
convention as :mod:`tools.rl.v400_teacher`.  A run that does not die is *not*
retried inside this tool: stage/seed are evidence inputs, and the caller decides
whether to buy another attempt.

Fail-closed rules
-----------------
Nothing is written as evidence unless the run is the one that was ordered:

* a non-zero teacher exit code, a missing ``kind=report`` line, a report whose
  ``status`` is not ``ok``, zero decision rows, or **any** malformed/blank JSONL
  line aborts with exit 1 and writes neither the summary nor the sample;
* a report that disagrees with the request (stage, seed, mode, difficulty, engine
  SHA) aborts the same way — a run that is not the ordered run cannot be the
  sample;
* the engine binary is hashed **before** the teacher starts and a mismatch aborts
  with exit 1 (the teacher's own SHA gate stays the second line of defence);
* the model-consistency tolerance is never hand-written: it is
  :data:`teacher_calibration.MODEL_MATCH_TOLERANCE`, derived from the WP02.4
  reference corpus, and an unavailable constant aborts instead of falling back to
  a number typed into this file;
* every invocation appends one truthful attempt record (stage, seed, exit code,
  stop reason, counts when they exist, error when they do not) to
  ``--attempts-log``, so a failed attempt is recorded rather than silently
  replaced by a later one.

What this evidence is not
-------------------------
**Not** a G410-1 result, not a dataset, not a trained policy, not a survival rate,
and not a claim that the teacher clears or loses stage 7 in general: it is one
real run whose death makes the ``verified_dead`` branch of WP02.4's label appear
on the real engine instead of only in a synthetic test.  One stage, one seed, one
difficulty — see the ``limits`` block of the summary.

Usage (inside WSL, where the engine and the game data live)::

    /root/v400-venv/bin/python tools/rl/v410_teacher_death_probe.py \\
        --engine /root/Touhou_RL/third_party/th08-rl/build/rl_laser/th08-modern \\
        --expected-sha 1462829b... --data-dir /root/v400-data/g1/inst0 \\
        --stage 7 --seed 1 --difficulty normal --mode fast \\
        --max-frames 54605 --decisions 20000 \\
        --out-jsonl /tmp/v410_death_probe/teacher_stage7_seed1.jsonl \\
        --summary <evidence>/dead_sample_summary.json \\
        --sample <evidence>/dead_sample.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # ``python tools/rl/v410_teacher_death_probe.py``
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v410 import teacher_calibration as tc  # noqa: E402  (path bootstrap first)

__all__ = [
    "ATTEMPT_SCHEMA",
    "DEFAULT_DECISIONS",
    "DEFAULT_DIFFICULTY",
    "DEFAULT_ENGINE",
    "DEFAULT_ENGINE_SHA",
    "DEFAULT_MAX_FRAMES",
    "DEFAULT_MODE",
    "DEFAULT_OUT_JSONL",
    "DEFAULT_SAMPLE",
    "DEFAULT_SAMPLE_LIMIT",
    "DEFAULT_STAGE",
    "DEFAULT_SUMMARY",
    "DEFAULT_TEACHER",
    "EXIT_FAILED",
    "EXIT_OK",
    "ProbeError",
    "SAMPLE_SCHEMA",
    "SCHEMA",
    "append_attempt",
    "build_dead_rows",
    "build_summary",
    "classify_rows",
    "difficulty_index",
    "extract_report",
    "first_death",
    "main",
    "normalise_engine",
    "parse_args",
    "plan_counts",
    "preflight_engine",
    "read_attempts",
    "read_teacher_jsonl",
    "request_mismatches",
    "require_tolerance",
    "sha256_file",
    "teacher_command",
    "write_json",
    "write_jsonl",
]

#: Schema tag of the probe summary.
SCHEMA = "v410-teacher-death-probe/1"
#: Schema tag of one line of the dead-plan sample.
SAMPLE_SCHEMA = "v410-teacher-dead-sample/1"
#: Schema tag of one attempt record.
ATTEMPT_SCHEMA = "v410-teacher-death-attempt/1"

#: The G1 ``rl_laser`` build the D1 / WP02.2 / WP02.4 runs used, byte for byte.
DEFAULT_ENGINE = "/root/Touhou_RL/third_party/th08-rl/build/rl_laser/th08-modern"
DEFAULT_ENGINE_SHA = (
    "1462829ba756bab49aae0878686988687dbaa109ea1750729d1202b555340d2f"
)
#: The teacher CLI, relative to the repository root.
DEFAULT_TEACHER = "tools/rl/v400_teacher.py"

#: Engine stage index 7 = the player-visible Stage 6B (``--stage`` is 0-based).
DEFAULT_STAGE = 7
DEFAULT_SEED = 1
DEFAULT_DIFFICULTY = "normal"
DEFAULT_MODE = "fast"
#: ``54605`` frames = the WP02.5 task's cap (4 frames per decision in ``fast``).
DEFAULT_MAX_FRAMES = 54605
DEFAULT_DECISIONS = 20000

#: Run directory (never committed): the teacher JSONL, its log and the attempts.
DEFAULT_OUT_JSONL = "/tmp/v410_death_probe/teacher_stage7_seed1.jsonl"
DEFAULT_SUMMARY = "/tmp/v410_death_probe/dead_sample_summary.json"
DEFAULT_SAMPLE = "/tmp/v410_death_probe/dead_sample.jsonl"
#: At most this many ``died=True`` verified plans are written to ``--sample``.
DEFAULT_SAMPLE_LIMIT = 100

EXIT_OK = 0
EXIT_FAILED = 1

#: Rows keep at most this many malformed-line records in the error message.
MAX_RECORDED_ERRORS = 10


class ProbeError(RuntimeError):
    """One probe run cannot be turned into evidence without guessing."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def timestamp() -> str:
    """Local wall-clock timestamp, the format the other WSL tools record."""
    return time.strftime("%Y-%m-%dT%H:%M:%S%z")


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | os.PathLike[str], *, chunk: int = 1 << 20) -> str:
    """SHA-256 of a file, read in blocks (the engine binary is a few MiB)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _as_int(value: Any) -> int | None:
    """``int`` for an int-like value, ``None`` for anything else (never guesses)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


#: The teacher's ``--difficulty`` names and the 0..3 index its report writes.
DIFFICULTIES: dict[str, int] = {"easy": 0, "normal": 1, "hard": 2, "lunatic": 3}


def difficulty_index(value: Any) -> int:
    """``--difficulty`` as the 0..3 index ``report.difficulty`` carries."""
    text = str(value).strip().lower()
    if text in DIFFICULTIES:
        return DIFFICULTIES[text]
    number = _as_int(text)
    if number is None or not 0 <= number <= 3:
        raise ProbeError(f"--difficulty {value!r} is not one of {sorted(DIFFICULTIES)} or 0..3")
    return number


def request_mismatches(
    report: Mapping[str, Any], request: Mapping[str, Any]
) -> list[str]:
    """Every field where the parsed report disagrees with the ordered run.

    ``report.difficulty`` is the 0..3 index, so the requested name is mapped
    through :func:`difficulty_index` before the comparison; everything else is
    compared as the teacher wrote it.  A non-empty list means the JSONL is not the
    run that was asked for, and no evidence may be written from it.
    """
    expected = {
        "stage": int(request["stage"]),
        "seed": int(request["seed"]),
        "mode": str(request["mode"]),
        "difficulty": int(request["difficulty_index"]),
    }
    problems: list[str] = []
    for field, want in expected.items():
        got = report.get(field)
        if got is None:
            problems.append(f"report.{field} is missing (requested {want!r})")
        elif str(got) != str(want):
            problems.append(f"report.{field}={got!r} != requested {want!r}")
    return problems


def _parent_dir(path: str) -> str:
    """Parent of a POSIX or Windows path, without ``pathlib``'s host rewrite."""
    text = str(path).rstrip("/\\")
    cut = max(text.rfind("/"), text.rfind("\\"))
    if cut > 0:
        return text[:cut]
    return "/" if cut == 0 else ""


def normalise_engine(engine: str) -> dict[str, str]:
    """``{arg, kind, dir, binary}`` for ``--engine`` naming a build dir *or* a file.

    :mod:`tools.rl.v400_teacher` takes ``--engine <build dir>`` and appends
    ``th08-modern``, but the WP02.5 command line names the *binary*.  The probe
    keeps the argument literal in ``--engine`` (evidence stays reproducible) and
    passes ``--binary <same path>`` when it points at a file, so the teacher hashes
    exactly the file the task names.
    """
    text = str(engine)
    name = Path(text).name
    is_file = os.path.isfile(text)
    if is_file or (not os.path.isdir(text) and name == "th08-modern"):
        return {"arg": text, "kind": "binary", "dir": _parent_dir(text), "binary": text}
    return {"arg": text, "kind": "dir", "dir": text, "binary": text.rstrip("/\\") + "/th08-modern"}


def teacher_command(
    *,
    python: str,
    teacher: str,
    engine: Mapping[str, str],
    expected_sha: str,
    data_dir: str,
    stage: int,
    seed: int,
    difficulty: str,
    max_frames: int,
    decisions: int,
    mode: str,
    out_jsonl: str,
) -> list[str]:
    """The teacher argv, fixed field by field: a list, never a shell string.

    The order is the WP02.5 command line's order, so the recorded ``argv`` can be
    diffed against the task text character by character.
    """
    command = [
        str(python),
        str(teacher),
        "--decisions",
        str(int(decisions)),
        "--max-frames",
        str(int(max_frames)),
        "--stop-on-death",
        "--stage",
        str(int(stage)),
        "--difficulty",
        str(difficulty),
        "--seed",
        str(int(seed)),
        "--mode",
        str(mode),
        "--quiet",
        "--out",
        str(out_jsonl),
        "--data-dir",
        str(data_dir),
        "--engine",
        str(engine["arg"]),
    ]
    if engine.get("kind") == "binary":
        command.extend(["--binary", str(engine["binary"])])
    command.extend(["--expected-sha", str(expected_sha)])
    return command


# ---------------------------------------------------------------------------
# teacher JSONL -> report + decision rows
# ---------------------------------------------------------------------------


def read_teacher_jsonl(
    path: str | os.PathLike[str],
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    """``(report, decision_rows, meta)`` from one teacher JSONL, fail-closed.

    The teacher writes ``{"kind": "report", ...}`` first and one
    ``{"kind": "decision", ...}`` per decision after it.  A blank line, a bad JSON
    line, a row that is not an object, or a ``kind`` that is neither ``report`` nor
    ``decision`` raises :class:`ProbeError`: a holed JSONL must never be summarised
    as if it were complete.  A missing report line or an empty decision list also
    raises, because neither can produce a sample.
    """
    source = Path(path)
    if not source.is_file():
        raise ProbeError(f"{source}: teacher JSONL is missing")
    report: dict[str, Any] | None = None
    rows: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "path": str(source),
        "lines": 0,
        "report_lines": 0,
        "decision_rows": 0,
        "blank_lines": 0,
        "bad_json": 0,
        "bad_rows": 0,
        "errors": [],
    }

    def record(line_no: int, message: str) -> None:
        if len(meta["errors"]) < MAX_RECORDED_ERRORS:
            meta["errors"].append({"line": line_no, "error": message})

    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            meta["lines"] = line_no
            text = line.strip()
            if not text:
                meta["blank_lines"] += 1
                record(line_no, "blank line")
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                meta["bad_json"] += 1
                record(line_no, f"bad JSON: {exc.msg}")
                continue
            if not isinstance(payload, Mapping):
                meta["bad_rows"] += 1
                record(line_no, f"row is {type(payload).__name__}, not an object")
                continue
            kind = payload.get("kind")
            if kind == "report":
                meta["report_lines"] += 1
                if report is None:
                    report = dict(payload)
                continue
            if kind != "decision":
                meta["bad_rows"] += 1
                record(line_no, f"kind={kind!r}; expected 'report' or 'decision'")
                continue
            rows.append(dict(payload))
    meta["decision_rows"] = len(rows)

    broken = meta["blank_lines"] + meta["bad_json"] + meta["bad_rows"]
    if broken:
        raise ProbeError(
            f"{source}: {broken} malformed line(s) (blank={meta['blank_lines']}, "
            f"bad_json={meta['bad_json']}, bad_row={meta['bad_rows']}); first: "
            f"{meta['errors'][:5]}"
        )
    if report is None:
        raise ProbeError(f"{source}: no kind=report line, so the run has no summary")
    if not rows:
        raise ProbeError(f"{source}: no decision row, so there is nothing to label")
    return report, rows, meta


def extract_report(report: Mapping[str, Any]) -> dict[str, Any]:
    """The report fields this evidence needs, and nothing heavier.

    ``frames`` is the report's ``frames_committed`` (the authoritative length of
    the played segment), ``deaths_observed`` is the engine's own committed-death
    count, and ``status``/``stop_reason`` are the run's verdict.
    """
    engine = report.get("engine") if isinstance(report.get("engine"), Mapping) else {}
    consistency = (
        report.get("consistency")
        if isinstance(report.get("consistency"), Mapping)
        else {}
    )
    config = report.get("config") if isinstance(report.get("config"), Mapping) else {}
    return {
        "status": report.get("status"),
        "stop_reason": report.get("stop_reason"),
        "record_source": report.get("record_source"),
        "stage": _as_int(report.get("stage")),
        "stage_at_stop": _as_int(report.get("stage_at_stop")),
        "stage_clear": bool(report.get("stage_clear")),
        "difficulty": report.get("difficulty"),
        "seed": _as_int(report.get("seed")),
        "mode": report.get("mode"),
        "decisions": _as_int(report.get("decisions")),
        "requested_decisions": _as_int(report.get("requested_decisions")),
        "frames": _as_int(report.get("frames_committed")),
        "survival_frames": _as_int(report.get("survival_frames")),
        "deaths_observed": _as_int(report.get("deaths_observed")),
        "deaths_final": report.get("deaths_final"),
        "realtime_multiple": report.get("realtime_multiple"),
        "decisions_per_second": report.get("decisions_per_second"),
        "decisions_per_decision_frames": _as_int(
            report.get("decisions_per_decision_frames")
        ),
        "committed_frames_per_decision": _as_int(
            report.get("committed_frames_per_decision")
        ),
        "engine_path": engine.get("path"),
        "engine_sha256": engine.get("sha256"),
        "engine_sha_expected": engine.get("expected"),
        "engine_sha_match": engine.get("match"),
        "verify_k": _as_int(config.get("verify_k")),
        "horizon": _as_int(config.get("horizon")),
        "beam": _as_int(config.get("beam")),
        "plans_verified": _as_int(consistency.get("plans_verified")),
        "consistency": dict(consistency),
    }


# ---------------------------------------------------------------------------
# decision rows -> calibrated per-plan verdicts
# ---------------------------------------------------------------------------


def require_tolerance(explicit: float | None = None) -> float:
    """The WP02.4 tolerance: the caller's, else the data-derived module constant.

    Fail-closed: when :data:`teacher_calibration.MODEL_MATCH_TOLERANCE` is
    unavailable (the reference corpus was missing or did not satisfy the rule)
    this raises instead of inventing a number.
    """
    if explicit is not None:
        return float(explicit)
    try:
        return float(tc.require_model_match_tolerance())
    except tc.TeacherCalibrationError as exc:  # pragma: no cover - corpus missing
        raise ProbeError(
            f"model-match tolerance unavailable, refusing to guess: {exc}"
        ) from exc


def classify_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    tolerance: float,
    decision_frames: int = tc.DEFAULT_DECISION_FRAMES,
    horizon: int = tc.DEFAULT_HORIZON,
) -> list[dict[str, Any]]:
    """Every verified plan of every decision row, with its calibrated verdict.

    The conversion is WP02.4's own :func:`teacher_calibration.convert_teacher_row_calibrated`
    — this tool does not re-implement the survival rule.  A row the calibration
    rejects raises :class:`ProbeError`: an unlabelable row means the run's label
    is not trustworthy, so no sample is produced from it.
    """
    plans: list[dict[str, Any]] = []
    for row in rows:
        try:
            label = tc.convert_teacher_row_calibrated(
                row, tolerance=tolerance, decision_frames=decision_frames, horizon=horizon
            )
        except tc.TeacherCalibrationError as exc:
            raise ProbeError(
                f"decision {row.get('decision')!r}: calibration rejected the row: {exc}"
            ) from exc
        if label is None:  # pragma: no cover - report rows never reach here
            continue
        decision = int(label["decision"])
        frame = _as_int(label.get("frame"))
        for plan in label["verified"]:
            plans.append(
                {
                    "decision": decision,
                    "frame": frame,
                    "plan_index": int(plan["plan_index"]),
                    "first_action": int(plan["first_action"]),
                    "duration": _as_int(plan.get("duration")),
                    "died": bool(plan["died"]),
                    "death_frame": _as_int(plan.get("death_frame")),
                    "frames_advanced": _as_int(plan.get("frames_advanced")),
                    "trajectory_matches": plan.get("trajectory_matches"),
                    "max_position_error": plan.get("max_position_error"),
                    "survival_status": str(plan["survival_status"]),
                    "survival_reason": str(plan["survival_reason"]),
                    "survival_detail": str(plan.get("survival_detail")),
                    "conservative_survival_status": plan.get(
                        "conservative_survival_status"
                    ),
                    "required_frames": _as_int(plan.get("required_frames")),
                    "model_match": plan.get("model_match"),
                    "model_match_tolerance": plan.get("model_match_tolerance"),
                }
            )
    return plans


def _stats(values: Sequence[float | int | None]) -> dict[str, Any] | None:
    """``{count, min, max, median}`` over the non-null values, or ``None``."""
    numbers = [float(value) for value in values if value is not None]
    if not numbers:
        return None
    return {
        "count": len(numbers),
        "min": min(numbers),
        "max": max(numbers),
        "median": round(statistics.median(numbers), 6),
    }


def plan_counts(
    plans: Sequence[Mapping[str, Any]],
    *,
    decisions: int,
) -> dict[str, Any]:
    """Count the calibrated verdicts, the raw engine verdicts and the signals.

    ``died_true`` is the engine's verdict on the plan (``died`` in the teacher
    row); ``verified_dead`` is the calibrated label status.  They must be the
    same number — ``died=True`` is ``verified_dead`` under every rule — and the
    count block records both so the equality is checkable instead of asserted.
    """
    statuses = [str(plan["survival_status"]) for plan in plans]
    reasons = [str(plan["survival_reason"]) for plan in plans]
    died_true = sum(1 for plan in plans if plan["died"] is True)
    died_false = sum(1 for plan in plans if plan["died"] is False)
    matches = {
        "true": sum(1 for plan in plans if plan["trajectory_matches"] is True),
        "false": sum(1 for plan in plans if plan["trajectory_matches"] is False),
        "missing": sum(1 for plan in plans if plan["trajectory_matches"] is None),
    }
    dead_plans = [plan for plan in plans if plan["died"] is True]
    return {
        "decisions": int(decisions),
        "verified_plans": len(plans),
        "died_true": died_true,
        "died_false": died_false,
        "verified_dead": statuses.count(tc.SURVIVAL_STATUSES[1]),
        "verified_alive": statuses.count(tc.SURVIVAL_STATUSES[0]),
        "unknown": statuses.count(tc.SURVIVAL_STATUSES[2]),
        "model_mismatch": reasons.count(tc.REASON_MODEL_MISMATCH),
        "incomplete": reasons.count(tc.REASON_INCOMPLETE),
        "died_true_verified_dead_agree": died_true == statuses.count(tc.SURVIVAL_STATUSES[1]),
        "conservative_alive": sum(
            1 for plan in plans if plan["conservative_survival_status"] == tc.SURVIVAL_STATUSES[0]
        ),
        "conservative_dead": sum(
            1 for plan in plans if plan["conservative_survival_status"] == tc.SURVIVAL_STATUSES[1]
        ),
        "conservative_unknown": sum(
            1 for plan in plans if plan["conservative_survival_status"] == tc.SURVIVAL_STATUSES[2]
        ),
        "trajectory_matches": matches,
        "max_position_error": _stats([plan["max_position_error"] for plan in plans]),
        "frames_advanced": _stats([plan["frames_advanced"] for plan in plans]),
        "dead_plans": len(dead_plans),
        "first_action_of_dead_plans": sorted(
            {int(plan["first_action"]) for plan in dead_plans}
        ),
    }


def first_death(
    plans: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """The earliest ``died=True`` plan, and the frame it died on when derivable.

    ``verify.py`` records ``death_frame`` as the offset *inside* the verified
    horizon (``2 * slot + 1``), while a decision row's ``frame`` is the game frame
    at the decision point; the absolute frame is therefore
    ``decision.frame + death_frame`` and is reported as ``frame``.  When either
    part is missing the absolute frame is ``None`` — it is never estimated.
    """
    dead = [plan for plan in plans if plan["died"] is True]
    if not dead:
        return {
            "present": False,
            "decision": None,
            "frame": None,
            "decision_frame": None,
            "plan_death_frame": None,
            "plan_index": None,
            "first_action": None,
            "source": None,
        }
    dead.sort(key=lambda plan: (plan["decision"], plan["plan_index"]))
    plan = dead[0]
    decision_frame = plan.get("frame")
    offset = plan.get("death_frame")
    absolute = (
        int(decision_frame) + int(offset)
        if decision_frame is not None and offset is not None
        else None
    )
    return {
        "present": True,
        "decision": int(plan["decision"]),
        "frame": absolute,
        "decision_frame": decision_frame,
        "plan_death_frame": offset,
        "plan_index": int(plan["plan_index"]),
        "first_action": int(plan["first_action"]),
        "source": (
            "decision.frame + plan.death_frame"
            if absolute is not None
            else "decision.frame only (plan.death_frame missing)"
        ),
    }


# ---------------------------------------------------------------------------
# sample
# ---------------------------------------------------------------------------


def build_dead_rows(
    plans: Sequence[Mapping[str, Any]],
    *,
    limit: int = DEFAULT_SAMPLE_LIMIT,
    stage: int,
    seed: int,
    mode: str,
    difficulty: str,
    engine_sha256: str | None,
    decision_frames: int = tc.DEFAULT_DECISION_FRAMES,
    horizon: int = tc.DEFAULT_HORIZON,
) -> list[dict[str, Any]]:
    """Up to ``limit`` ``died=True`` verified plans, deterministically ordered.

    Ordering is ``(decision, plan_index)`` and the selection is the first
    ``limit`` of that order, so re-running the same JSONL reproduces the same
    bytes.  A ``died=False`` plan is never substituted for a missing death: when
    there is no death the result is ``[]``.
    """
    dead = [plan for plan in plans if plan["died"] is True]
    dead.sort(key=lambda plan: (int(plan["decision"]), int(plan["plan_index"])))
    rows: list[dict[str, Any]] = []
    for plan in dead[: max(0, int(limit))]:
        rows.append(
            {
                "schema": SAMPLE_SCHEMA,
                "stage": int(stage),
                "seed": int(seed),
                "mode": str(mode),
                "difficulty": str(difficulty),
                "engine_sha256": engine_sha256,
                "decision": int(plan["decision"]),
                "frame": _as_int(plan.get("frame")),
                "plan_index": int(plan["plan_index"]),
                "first_action": int(plan["first_action"]),
                "duration": _as_int(plan.get("duration")),
                "died": True,
                "death_frame": _as_int(plan.get("death_frame")),
                "frames_advanced": _as_int(plan.get("frames_advanced")),
                "trajectory_matches": plan.get("trajectory_matches"),
                "max_position_error": plan.get("max_position_error"),
                "survival_status": str(plan["survival_status"]),
                "survival_reason": str(plan["survival_reason"]),
                "survival_detail": str(plan.get("survival_detail")),
                "conservative_survival_status": plan.get(
                    "conservative_survival_status"
                ),
                "model_match": plan.get("model_match"),
                "model_match_tolerance": plan.get("model_match_tolerance"),
                "required_frames": _as_int(plan.get("required_frames")),
                "decision_frames": int(decision_frames),
                "horizon": int(horizon),
                "horizon_source": tc.HORIZON_SOURCE,
            }
        )
    return rows


def write_jsonl(path: str | os.PathLike[str], rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Write ``rows`` as JSONL, always creating the file (an empty sample too)."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    return {
        "path": str(destination),
        "rows": len(rows),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
    }


def write_json(path: str | os.PathLike[str], payload: Mapping[str, Any]) -> dict[str, Any]:
    """Write one indented JSON document, always creating the file."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2, sort_keys=False)
        handle.write("\n")
    return {
        "path": str(destination),
        "bytes": destination.stat().st_size,
        "sha256": sha256_file(destination),
    }


# ---------------------------------------------------------------------------
# attempt log
# ---------------------------------------------------------------------------


def read_attempts(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """Every attempt record in ``path``; a missing file is an empty list.

    A malformed line raises :class:`ProbeError` rather than being dropped: the
    attempt list is the only record of a run that produced no evidence.
    """
    source = Path(path)
    if not source.is_file():
        return []
    records: list[dict[str, Any]] = []
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ProbeError(
                    f"{source}:{line_no}: bad JSON in the attempt log: {exc.msg}"
                ) from exc
            if not isinstance(payload, Mapping):
                raise ProbeError(
                    f"{source}:{line_no}: attempt record is {type(payload).__name__}, "
                    "not an object"
                )
            records.append(dict(payload))
    return records


def append_attempt(
    path: str | os.PathLike[str], record: Mapping[str, Any]
) -> dict[str, Any]:
    """Append one attempt record and return it with its 1-based ``index``."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    existing = read_attempts(destination)
    payload = dict(record)
    payload["schema"] = ATTEMPT_SCHEMA
    payload["index"] = len(existing) + 1
    with destination.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return payload


# ---------------------------------------------------------------------------
# summary
# ---------------------------------------------------------------------------


def _not_claimed() -> list[str]:
    return [
        "not a G410-1 result: this is one real teacher run used to put a "
        "verified_dead sample on disk; no gate, threshold or release check is "
        "evaluated or satisfied here",
        "not a dataset: one stage, one seed, one difficulty and the teacher's own "
        "run; nothing was trained, collected, augmented or replayed into a shard",
        "not a survival rate: a single death says the teacher lost this episode, "
        "not how often it loses stage 7",
        "not a rewrite of WP02.4: the calibration, its tolerance and the "
        "seed-1000 corpus are read-only here; only the new death sample is written",
    ]


def _limits_note(
    *, report: Mapping[str, Any], counts: Mapping[str, Any]
) -> list[str]:
    limits = [
        "single run scope: one stage/seed/difficulty. Another stage or mode may "
        "never die, and that would be a different measurement, not a broader claim",
        "verified_dead is the engine's died=True verdict passed through WP02.4's "
        "classify_plan; the death proves the label branch is reachable on the real "
        "engine, not that every died plan is labelled correctly",
        "the position tolerance is WP02.4's fitted 8.0 px model-consistency "
        "threshold; for a died plan it is informational only, the verdict does not "
        "depend on it",
        "stop_reason=death is the teacher's own stop-on-death rule (a committed "
        "STATE f6 increase); a run at the frame cap is alive, not a death",
    ]
    status = report.get("status")
    if status not in (None, "ok"):
        limits.append(f"report.status={status!r}: the run is not a complete run")
    if counts.get("died_true") and counts.get("unknown"):
        limits.append(
            f"{counts['unknown']} plan(s) are 'unknown' under the calibrated rule and "
            "are not negative samples; only died=True plans become verified_dead"
        )
    if counts.get("died_true") and counts.get("verified_alive") == 0:
        limits.append(
            "no verified_alive plan in this run: the run ends at the first committed "
            "death, so the alive branch is not exercised here either"
        )
    return limits


def build_summary(
    *,
    command: Sequence[str],
    engine: Mapping[str, Any],
    request: Mapping[str, Any],
    report: Mapping[str, Any],
    plans: Sequence[Mapping[str, Any]],
    counts: Mapping[str, Any],
    tolerance: float,
    teacher: Mapping[str, Any],
    attempts: Sequence[Mapping[str, Any]],
    sample: Mapping[str, Any] | None,
    no_dead_sample: bool,
) -> dict[str, Any]:
    """Assemble the ``v410-teacher-death-probe/1`` payload.

    The numbers are the parsed run's, not this tool's opinion: ``run`` copies the
    report, ``counts`` counts the calibrated plans, and ``first_death_frame`` is
    that same ``first_death.frame`` (``None`` when the run has no death).
    """
    death = first_death(plans)
    decided = int(counts["decisions"]) * int(report.get("verify_k") or 1)
    return {
        "schema": SCHEMA,
        "generated_at": utc_now(),
        "status": "no_dead_sample" if no_dead_sample else "verified_dead_sample",
        "tool": {
            "module": "tools.rl.v410_teacher_death_probe",
            "python": platform.python_version(),
            "executable": sys.executable,
            "host": platform.platform(),
            "command": list(command),
            "calibration_module": "touhou_rl.v410.teacher_calibration",
        },
        "engine": {
            "path": engine.get("path"),
            "expected_sha256": engine.get("expected_sha256"),
            "sha256": engine.get("sha256"),
            "match": engine.get("match"),
            "checked": engine.get("checked"),
        },
        "request": dict(request),
        "teacher": dict(teacher),
        "run": {
            "stage": report.get("stage"),
            "seed": report.get("seed"),
            "difficulty": report.get("difficulty"),
            "mode": report.get("mode"),
            "status": report.get("status"),
            "stop_reason": report.get("stop_reason"),
            "stage_clear": report.get("stage_clear"),
            "stage_at_stop": report.get("stage_at_stop"),
            "decisions": report.get("decisions"),
            "requested_decisions": report.get("requested_decisions"),
            "frames": report.get("frames"),
            "survival_frames": report.get("survival_frames"),
            "deaths_observed": report.get("deaths_observed"),
            "realtime_multiple": report.get("realtime_multiple"),
            "decisions_per_second": report.get("decisions_per_second"),
            "verify_k": report.get("verify_k"),
            "horizon": report.get("horizon"),
            "beam": report.get("beam"),
            "record_source": report.get("record_source"),
        },
        "counts": dict(counts),
        "first_death_frame": death["frame"],
        "first_death": death,
        "signals": {
            "trajectory_matches": counts["trajectory_matches"],
            "max_position_error_px": counts["max_position_error"],
            "frames_advanced": counts["frames_advanced"],
            "note": (
                "max_position_error is the engine-versus-model drift WP02.4 "
                "calibrated; frames_advanced is the horizon verified_alive rests on"
            ),
        },
        "calibration": {
            "module": "touhou_rl.v410.teacher_calibration",
            "tolerance": float(tolerance),
            "tolerance_status": tc.MODEL_MATCH_TOLERANCE_STATUS,
            "tolerance_source": tc.MODEL_MATCH_TOLERANCE_SOURCE,
            "rule": tc.MODEL_MATCH_RULE,
            "coverage_target": tc.COVERAGE_TARGET,
            "error_grid": [float(value) for value in tc.ERROR_GRID],
            "cap": float(tc.ERROR_GRID_CAP),
            "decision_frames": int(tc.DEFAULT_DECISION_FRAMES),
            "horizon": int(tc.DEFAULT_HORIZON),
            "horizon_source": tc.HORIZON_SOURCE,
            "applied_to": (
                "every decision row's verified plans via "
                "convert_teacher_row_calibrated; the probe does not re-implement the rule"
            ),
        },
        "consistency": {
            "report_decisions": report.get("decisions"),
            "labelled_decisions": int(counts["decisions"]),
            "decisions_match_report": report.get("decisions") == int(counts["decisions"]),
            "report_plans_verified": report.get("plans_verified"),
            "labelled_verified_plans": int(counts["verified_plans"]),
            "plans_verified_expected": decided,
            "plans_verified_ok": report.get("plans_verified") == int(counts["verified_plans"]),
            "report_deaths_observed": report.get("deaths_observed"),
            "died_true_plans": int(counts["died_true"]),
            "death_observed_at_least_one_plan": (
                None
                if report.get("deaths_observed") is None
                else (int(report["deaths_observed"]) > 0)
                == (int(counts["died_true"]) > 0)
            ),
            "died_true_verified_dead_agree": bool(
                counts.get("died_true_verified_dead_agree")
            ),
            "note": (
                "deaths_observed counts committed deaths (STATE f6 increases); "
                "died_true counts verified plans whose replay died. They are "
                "different measurements and are reported side by side"
            ),
        },
        "sample": None if sample is None else dict(sample),
        "attempts": len(attempts),
        "attempt_records": [dict(record) for record in attempts],
        "no_dead_sample": bool(no_dead_sample),
        "not_claimed": _not_claimed(),
        "limits": _limits_note(report=report, counts=counts),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python tools/rl/v410_teacher_death_probe.py",
        description=(
            "WP02.5: run the v4.0 teacher once on a stage/seed where it dies, parse "
            "the run's JSONL, and write a verified_dead sample under WP02.4's "
            "calibrated label. Never trains, never collects, never rewrites WP02.4."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "exit 0 = summary (and sample) written, whether or not the run died;\n"
            "exit 1 = fail-closed: nothing was written as evidence."
        ),
    )
    parser.add_argument("--engine", required=True, help="engine build dir or binary path")
    parser.add_argument(
        "--expected-sha",
        default=DEFAULT_ENGINE_SHA,
        help=f"required SHA-256 of the engine binary (default: {DEFAULT_ENGINE_SHA})",
    )
    parser.add_argument("--data-dir", required=True, help="game data dir (inst<k>)")
    parser.add_argument("--stage", type=int, default=DEFAULT_STAGE, help="0-based stage index")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--difficulty", default=DEFAULT_DIFFICULTY, help="easy/normal/hard/lunatic or 0..3")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    parser.add_argument("--decisions", type=int, default=DEFAULT_DECISIONS)
    parser.add_argument("--mode", default=DEFAULT_MODE, help="teacher profile (default: fast)")
    parser.add_argument("--out-jsonl", default=DEFAULT_OUT_JSONL, help="the teacher JSONL path")
    parser.add_argument("--summary", default=DEFAULT_SUMMARY, help="write the probe summary here")
    parser.add_argument("--sample", default=DEFAULT_SAMPLE, help="write the died=True sample here")
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=DEFAULT_SAMPLE_LIMIT,
        metavar="N",
        help=f"maximum died=True plans written to --sample (default: {DEFAULT_SAMPLE_LIMIT})",
    )
    parser.add_argument(
        "--attempts-log",
        default=None,
        help="JSONL of every attempt (default: <out-jsonl dir>/attempts.jsonl)",
    )
    parser.add_argument(
        "--teacher",
        default=DEFAULT_TEACHER,
        help=f"the teacher CLI, relative to the repository root (default: {DEFAULT_TEACHER})",
    )
    parser.add_argument(
        "--python",
        default=sys.executable or "python3",
        help="interpreter that runs the teacher (default: this interpreter)",
    )
    parser.add_argument(
        "--timeout-s",
        type=float,
        default=7200.0,
        metavar="S",
        help="kill the teacher after this many seconds (default: 7200)",
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        help=(
            "override the model-consistency tolerance; by default WP02.4's "
            "data-derived constant is used and an unavailable one fails closed"
        ),
    )
    parser.add_argument("--quiet", action="store_true", help="only print failures and one line")
    return parser.parse_args(argv)


def _resolve_teacher(teacher: str) -> Path:
    path = Path(teacher)
    if not path.is_absolute():
        path = REPO_ROOT / path
    if not path.is_file():
        raise ProbeError(f"{path}: teacher CLI not found")
    return path


def _log_path(out_jsonl: Path) -> Path:
    return out_jsonl.with_suffix(out_jsonl.suffix + ".log")


def preflight_engine(binary: str, expected_sha: str) -> dict[str, Any]:
    """Hash the engine before the teacher starts; a mismatch is fatal."""
    if not os.path.isfile(binary):
        raise ProbeError(f"{binary}: engine binary not found")
    actual = sha256_file(binary)
    return {
        "checked": True,
        "path": binary,
        "expected_sha256": str(expected_sha),
        "sha256": actual,
        "match": actual.lower() == str(expected_sha).lower(),
    }


def _tail(text: str | None, limit: int = 4000) -> str | None:
    if not text:
        return None
    return text if len(text) <= limit else "..." + text[-limit:]


def main(
    argv: Sequence[str] | None = None,
    *,
    spawn=subprocess.run,
) -> int:
    """Run one probe: 0 when the summary was written, 1 on every fail-closed path."""
    args = parse_args(argv)
    command = list(argv) if argv is not None else list(sys.argv[1:])
    try:
        out_jsonl = Path(args.out_jsonl)
        summary_path = Path(args.summary)
        sample_path = Path(args.sample)
        attempts_log = (
            Path(args.attempts_log)
            if args.attempts_log
            else out_jsonl.with_name("attempts.jsonl")
        )
        if int(args.sample_limit) < 0:
            raise ProbeError("--sample-limit must be >= 0")
        if int(args.max_frames) < 0 or int(args.decisions) < 1:
            raise ProbeError("--max-frames must be >= 0 and --decisions >= 1")
        if float(args.timeout_s) <= 0:
            raise ProbeError("--timeout-s must be > 0")
        teacher_index = difficulty_index(args.difficulty)
        teacher = _resolve_teacher(args.teacher)
        engine = normalise_engine(args.engine)
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    except ProbeError as exc:
        print(f"v410_teacher_death_probe: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_FAILED

    argv_teacher = teacher_command(
        python=args.python,
        # The literal ``--teacher`` text, so the recorded argv is diffable against
        # the task's command line; the existence check above used the resolved path.
        teacher=str(args.teacher),
        engine=engine,
        expected_sha=args.expected_sha,
        data_dir=args.data_dir,
        stage=args.stage,
        seed=args.seed,
        difficulty=args.difficulty,
        max_frames=args.max_frames,
        decisions=args.decisions,
        mode=args.mode,
        out_jsonl=str(out_jsonl),
    )
    request = {
        "stage": int(args.stage),
        "seed": int(args.seed),
        "difficulty": str(args.difficulty),
        "difficulty_index": teacher_index,
        "mode": str(args.mode),
        "max_frames": int(args.max_frames),
        "decisions": int(args.decisions),
        "data_dir": str(args.data_dir),
        "engine_arg": str(args.engine),
        "expected_sha256": str(args.expected_sha),
        "out_jsonl": str(out_jsonl),
        "teacher": str(teacher),
        "tolerance": None,
    }
    teacher_block: dict[str, Any] = {
        "argv": argv_teacher,
        "exit_code": None,
        "wall_s": None,
        "log": str(_log_path(out_jsonl)),
        "stdout_tail": None,
        "stderr_tail": None,
    }
    attempt: dict[str, Any] = {
        "started_at": timestamp(),
        "finished_at": None,
        "wall_s": None,
        "stage": request["stage"],
        "seed": request["seed"],
        "difficulty": request["difficulty"],
        "mode": request["mode"],
        "max_frames": request["max_frames"],
        "decisions_requested": request["decisions"],
        "data_dir": request["data_dir"],
        "engine": str(args.engine),
        "engine_sha256": None,
        "expected_sha256": request["expected_sha256"],
        "out_jsonl": str(out_jsonl),
        "command": argv_teacher,
        "teacher_exit_code": None,
        "teacher_status": None,
        "stop_reason": None,
        "frames": None,
        "decisions": None,
        "verified_plans": None,
        "died_true": None,
        "verified_dead": None,
        "ok": False,
        "error": None,
    }
    attempts: list[dict[str, Any]] = []

    def refresh_attempts() -> None:
        """Reload the attempt series, so ``attempts`` counts every recorded run."""
        try:
            attempts[:] = read_attempts(attempts_log)
        except ProbeError as exc:  # pragma: no cover - attempt log unreadable
            print(f"v410_teacher_death_probe: WARNING: {exc}", file=sys.stderr)

    def fail(message: str) -> int:
        """Record the failed attempt (truthfully) and refuse to write evidence."""
        attempt["finished_at"] = timestamp()
        attempt["error"] = message
        try:
            append_attempt(attempts_log, attempt)
            refresh_attempts()
        except ProbeError as exc:  # pragma: no cover - attempt log unwritable
            print(f"v410_teacher_death_probe: WARNING: {exc}", file=sys.stderr)
        print(f"v410_teacher_death_probe: FAILED (fail-closed): {message}", file=sys.stderr)
        return EXIT_FAILED

    try:
        tolerance = require_tolerance(args.tolerance)
        request["tolerance"] = tolerance
        preflight = preflight_engine(engine["binary"], args.expected_sha)
        attempt["engine_sha256"] = preflight["sha256"]
        if not preflight["match"]:
            raise ProbeError(
                "engine SHA mismatch before launch: "
                f"sha256={preflight['sha256']} expected={preflight['expected_sha256']} "
                f"({engine['binary']})"
            )
    except ProbeError as exc:
        return fail(str(exc))

    started = time.perf_counter()
    try:
        proc = spawn(
            argv_teacher,
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=float(args.timeout_s),
        )
        teacher_block["wall_s"] = round(time.perf_counter() - started, 3)
        teacher_block["exit_code"] = int(proc.returncode)
        log_text = proc.stdout or ""
        if proc.stderr:
            log_text = f"{log_text}\n[stderr]\n{proc.stderr}"
        attempts_log.parent.mkdir(parents=True, exist_ok=True)
        _log_path(out_jsonl).write_text(log_text, encoding="utf-8")
        teacher_block["stdout_tail"] = _tail(proc.stdout)
        teacher_block["stderr_tail"] = _tail(proc.stderr)
    except subprocess.TimeoutExpired as exc:
        teacher_block["wall_s"] = round(time.perf_counter() - started, 3)
        teacher_block["exit_code"] = -9
        attempt["wall_s"] = teacher_block["wall_s"]
        attempt["teacher_exit_code"] = -9
        return fail(f"teacher timed out after {args.timeout_s}s")
    except OSError as exc:  # pragma: no cover - spawn failure
        teacher_block["wall_s"] = round(time.perf_counter() - started, 3)
        teacher_block["exit_code"] = -1
        attempt["teacher_exit_code"] = -1
        return fail(f"teacher could not be started: {type(exc).__name__}: {exc}")

    attempt["wall_s"] = teacher_block["wall_s"]
    attempt["teacher_exit_code"] = teacher_block["exit_code"]
    if teacher_block["exit_code"] != 0:
        return fail(
            "teacher exited {code} (status != 0); stderr tail: {err}".format(
                code=teacher_block["exit_code"],
                err=(teacher_block["stderr_tail"] or "")[-800:],
            )
        )

    try:
        report, rows, meta = read_teacher_jsonl(out_jsonl)
        parsed = extract_report(report)
        if parsed["status"] != "ok":
            raise ProbeError(
                f"report.status={parsed['status']!r} (stop_reason={parsed['stop_reason']!r}); "
                "only a complete run can be evidence"
            )
        for problem in request_mismatches(parsed, request):
            raise ProbeError(problem + "; the JSONL is not the ordered run")
        if parsed.get("engine_sha_match") is not True:
            raise ProbeError(
                f"report.engine.match={parsed.get('engine_sha_match')!r}; the teacher did "
                "not confirm the expected engine"
            )
        plans = classify_rows(
            rows,
            tolerance=tolerance,
            decision_frames=tc.DEFAULT_DECISION_FRAMES,
            horizon=tc.DEFAULT_HORIZON,
        )
        counts = plan_counts(plans, decisions=len(rows))
        expected_plans = len(rows) * int(parsed.get("verify_k") or 1)
        if counts["verified_plans"] != expected_plans:
            raise ProbeError(
                "verified plan count {got} != decisions*verify_k ({want}); the record is "
                "partial and cannot be a sample".format(
                    got=counts["verified_plans"], want=expected_plans
                )
            )
        dead_rows = build_dead_rows(
            plans,
            limit=int(args.sample_limit),
            stage=request["stage"],
            seed=request["seed"],
            mode=request["mode"],
            difficulty=request["difficulty"],
            engine_sha256=preflight["sha256"],
        )
        no_dead_sample = counts["died_true"] == 0
    except ProbeError as exc:
        return fail(str(exc))

    attempt.update(
        {
            "finished_at": timestamp(),
            "teacher_status": parsed["status"],
            "stop_reason": parsed["stop_reason"],
            "frames": parsed["frames"],
            "decisions": parsed["decisions"],
            "verified_plans": counts["verified_plans"],
            "died_true": counts["died_true"],
            "verified_dead": counts["verified_dead"],
            "ok": True,
        }
    )
    try:
        append_attempt(attempts_log, attempt)
        refresh_attempts()
    except ProbeError as exc:  # pragma: no cover - attempt log unwritable
        print(f"v410_teacher_death_probe: WARNING: {exc}", file=sys.stderr)

    try:
        sample = write_jsonl(sample_path, dead_rows)
        sample["limit"] = int(args.sample_limit)
        sample["selection"] = (
            "deterministic: every died=True verified plan, ordered by "
            "(decision, plan_index), first --sample-limit rows"
        )
        summary = build_summary(
            command=command,
            engine=preflight,
            request=request,
            report=parsed,
            plans=plans,
            counts=counts,
            tolerance=tolerance,
            teacher=teacher_block,
            attempts=attempts,
            sample=sample,
            no_dead_sample=no_dead_sample,
        )
        summary["source_jsonl"] = {
            "path": str(out_jsonl),
            "lines": meta["lines"],
            "report_lines": meta["report_lines"],
            "decision_rows": meta["decision_rows"],
            "bytes": out_jsonl.stat().st_size,
            "sha256": sha256_file(out_jsonl),
        }
        write_json(summary_path, summary)
    except (OSError, ProbeError) as exc:
        print(
            f"v410_teacher_death_probe: FAILED (fail-closed): could not write the "
            f"evidence: {type(exc).__name__}: {exc}",
            file=sys.stderr,
        )
        return EXIT_FAILED

    if not args.quiet:
        print(
            "v410_teacher_death_probe: stage={stage} seed={seed} difficulty={diff} "
            "mode={mode} exit={code} stop_reason={stop} frames={frames} "
            "decisions={decisions} verified_plans={plans} died_true={dead} "
            "verified_dead={vdead} verified_alive={alive} unknown={unknown} "
            "model_mismatch={mismatch} first_death_frame={first} "
            "no_dead_sample={nodead} sample_rows={rows}".format(
                stage=request["stage"],
                seed=request["seed"],
                diff=request["difficulty"],
                mode=request["mode"],
                code=teacher_block["exit_code"],
                stop=parsed["stop_reason"],
                frames=parsed["frames"],
                decisions=counts["decisions"],
                plans=counts["verified_plans"],
                dead=counts["died_true"],
                vdead=counts["verified_dead"],
                alive=counts["verified_alive"],
                unknown=counts["unknown"],
                mismatch=counts["model_mismatch"],
                first=summary["first_death_frame"],
                nodead=no_dead_sample,
                rows=sample["rows"],
            )
        )
        print(f"v410_teacher_death_probe: summary -> {summary_path}")
        print(f"v410_teacher_death_probe: sample -> {sample_path} ({sample['rows']} rows)")
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
