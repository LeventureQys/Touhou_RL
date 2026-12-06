"""v4.1.0 WP02.4 — calibrate the teacher survival label to model consistency.

Why this module exists
----------------------
``touhou_rl/v400/teacher/verify.py`` decides ``trajectory_matches`` with
``POSITION_TOLERANCE = 1e-3`` px: the replayed engine trajectory has to
reproduce the search model's positions almost bit for bit.  Measured on the
existing seed-1000 teacher JSONL
(``.tmp_v410_wp02_audit/teacher1000.jsonl``) the rolling model owns a *median*
``max_position_error`` of 3.414 px and a maximum of 139.58 px, so that tolerance
marks only 795 of 3,251 verified plans as matching — and all 795 are
``first_action=0`` (idle) plans.  Read as a survival label that is useless:
WP02.3 correctly refused to call a mismatch "dead", so 2,456 plans became
``unknown`` and every moving action carried no positive label at all.

The defect WP02.4 fixes is a *unit* mistake, not a missing threshold: 1e-3 px
answers "did the engine replay the model bit for bit?", while the label needs
"did the engine stay alive while this plan ran?".  The engine's own ``died``
flag is the survival ground truth; ``max_position_error`` only measures how far
the engine drifted from the model.  Calibrating that drift against the
model-consistency distribution lets a drifting-but-alive plan be labelled alive
without ever turning a death into a survival:

* :data:`ERROR_GRID` / :data:`MODEL_MATCH_RULE` — the pre-registered rule.  The
  smallest grid threshold whose coverage of the ``died=False`` verified plans
  reaches 99% wins, capped at 16.0 px; when no threshold in the grid reaches the
  target the calibration **fails closed** instead of relaxing;
* :data:`MODEL_MATCH_TOLERANCE` — that threshold, computed from the reference
  corpus at import time, never typed in by hand (8.0 px on the current corpus);
* :func:`calibrate` — the coverage table and the selected threshold, with the
  rule and the reason for the selection;
* :func:`classify_plan` — ``verified_alive`` / ``verified_dead`` / ``unknown``
  under the calibrated rule.  The engine verdict always wins: ``died=True`` is
  ``verified_dead`` whatever the position error is, and an ``unknown`` is never
  a negative sample;
* :func:`convert_teacher_row_calibrated` / :func:`stream_convert_calibrated` —
  the WP02.3 label row plus the calibrated verdict, carrying *both* the old
  conservative and the calibrated counts, so the earlier evidence stays readable
  and is never overwritten;
* :func:`summarize` / ``python -m touhou_rl.v410.teacher_calibration`` — the
  offline re-label of the existing teacher JSONL and its evidence summary.

What a calibrated label says
----------------------------
``query_status`` (18 entries)
    unchanged from WP02.3: ``"verified"`` when some verified plan has that
    ``first_action``, ``"unknown"`` otherwise.  An unverified candidate is never
    ``"dead"``.

``survival_status`` (one entry per verified plan, in ``plan_index`` order)
    ``"verified_dead"``   ``died`` is ``True``.  The engine killed the plan;
                          nothing about the position error can override this;
    ``"verified_alive"``  ``died`` is ``False``, ``max_position_error`` is
                          present and ``<= tolerance``, and ``frames_advanced >=
                          max(horizon, duration * decision_frames)``;
    ``"unknown"``         anything else, with ``survival_reason`` one of
                          ``"model_mismatch"`` (error above the tolerance, or no
                          error recorded) or ``"incomplete_execution"`` (no
                          duration / no ``frames_advanced`` / too few frames).

``survival_reason`` / ``survival_detail``
    ``survival_reason`` is the stable class (``died_true`` / ``model_mismatch``
    / ``incomplete_execution`` / ``model_match_frames_advanced_ge_required``);
    ``survival_detail`` names the exact branch that fired
    (``error_exceeds_tolerance`` / ``max_position_error_missing`` /
    ``frames_advanced_below_required`` / ...).

``model_match`` / ``model_match_tolerance`` / ``horizon_source``
    per plan: whether ``max_position_error <= tolerance`` (``None`` when the
    engine recorded no error), the tolerance used, and the constant
    ``"frames_advanced"`` — the horizon that the ``verified_alive`` claim rests
    on.  ``horizon_source`` is deliberately *not* ``"verification_horizon"``:
    the teacher JSONL writes no such field, so the frame count actually advanced
    is the only horizon the row can prove.

``conservative_survival_status`` / ``conservative_survival_counts``
    the WP02.3 verdict on the same plan, kept next to the calibrated one so the
    "795 vs 3,226" difference is auditable per row and not just in a report.

Fail-closed rules
-----------------
* a row that is not a mapping, or whose ``kind`` is neither ``decision`` nor
  ``report``, raises :class:`TeacherCalibrationError` (``report`` returns
  ``None`` so the stream can skip it);
* ``died`` must be a bool, ``max_position_error`` a finite non-negative number
  or ``None``, ``frames_advanced`` an int >= 0 or ``None``, ``duration`` an
  int >= 1 or ``None``, ``first_action`` an int in ``0..17``; ``tolerance`` must
  be a finite positive number; a malformed plan raises instead of being guessed
  at;
* :func:`calibrate` raises when no grid threshold up to the 16.0 px cap reaches
  the 99% coverage target.  It never widens the grid or lowers the target;
* in the stream, a blank line, a bad JSON line, or a row that fails the rules is
  counted in ``skipped`` and recorded in ``errors``; the CLI exits non-zero when
  anything was skipped, so a holed corpus cannot pass as a calibrated one;
* :data:`MODEL_MATCH_TOLERANCE` is derived from the reference corpus at import
  time.  When that corpus is missing or does not satisfy the rule the constant
  stays ``None`` with a recorded status/reason, and every consumer that needs it
  raises — the module never falls back to a hand-written value.

Nothing here launches the game, trains, collects or rewrites the old evidence.
See the ``not_claimed`` block the CLI writes: this is a re-label of one existing
teacher JSONL under a pre-registered model-consistency tolerance, not a G410-1
pass, not a new dataset, and the tolerance is not survival ground truth — the
engine's ``died`` flag is.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from touhou_rl.v410 import __version__ as PACKAGE_VERSION
from touhou_rl.v410 import teacher_labels as tl

__all__ = [
    "CALIBRATED_LABEL_SCHEMA",
    "CALIBRATED_SUMMARY_SCHEMA",
    "COVERAGE_TARGET",
    "DEFAULT_DECISION_FRAMES",
    "DEFAULT_HORIZON",
    "DEFAULT_SAMPLE_LIMIT",
    "DEFAULT_TEACHER_JSONL",
    "ERROR_GRID",
    "ERROR_GRID_CAP",
    "EXIT_CONVERT_FAILED",
    "EXIT_INPUT_MISSING",
    "EXIT_OK",
    "HORIZON_SOURCE",
    "MODEL_MATCH_RULE",
    "MODEL_MATCH_TOLERANCE",
    "MODEL_MATCH_TOLERANCE_ERROR",
    "MODEL_MATCH_TOLERANCE_SOURCE",
    "MODEL_MATCH_TOLERANCE_STATUS",
    "TeacherCalibrationError",
    "build_summary",
    "calibrate",
    "calibrate_teacher_file",
    "classify_plan",
    "collect_verified_plans",
    "convert_teacher_row_calibrated",
    "main",
    "require_model_match_tolerance",
    "stream_convert_calibrated",
    "summarize",
]

#: Schema tag of one calibrated label row.
CALIBRATED_LABEL_SCHEMA = "v410-teacher-label-calibrated/1"
#: Schema tag of the summary written by :func:`build_summary`.
CALIBRATED_SUMMARY_SCHEMA = "v410-teacher-calibration-summary/1"
#: Schema tag of :func:`calibrate`'s payload.
CALIBRATION_SCHEMA = "v410-teacher-calibration/1"

#: The pre-registered candidate tolerances, in px, ascending.
ERROR_GRID: tuple[float, ...] = (0.001, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
#: Fraction of ``died=False`` verified plans a threshold must cover.
COVERAGE_TARGET = 0.99
#: ``ERROR_GRID`` is capped here: no threshold above this is ever selected.
ERROR_GRID_CAP = 16.0
#: The pre-registered selection rule, verbatim (and quoted in the summary).
MODEL_MATCH_RULE = (
    "smallest grid threshold with coverage >= 0.99 of died=false verified plans, "
    "capped at 16.0 px"
)

#: Where a ``verified_alive`` horizon comes from: the frames the plan advanced.
HORIZON_SOURCE = "frames_advanced"
#: ``report.config.horizon`` of the reference run; the lower bound of the horizon.
DEFAULT_HORIZON = 32
#: Frames one decision slot advances (report: 4 committed / 2 slots).
DEFAULT_DECISION_FRAMES = 2
#: Default number of calibrated label rows written to ``--sample``.
DEFAULT_SAMPLE_LIMIT = 100

#: The WP02.3 rule the calibrated rule is compared against, in one line.
CONSERVATIVE_RULE = (
    "WP02.3: died=False AND trajectory_matches=True "
    "(verify.py POSITION_TOLERANCE=1e-3) AND frames_advanced >= "
    "duration*frames_per_decision"
)

#: Repository root, resolved from this file (``touhou_rl/v410/<here>``).
REPO_ROOT = Path(__file__).resolve().parents[2]
#: The teacher JSONL the model-consistency tolerance is calibrated on.
DEFAULT_TEACHER_JSONL = REPO_ROOT / ".tmp_v410_wp02_audit" / "teacher1000.jsonl"
#: The WP02.3 summary the calibrated counts are cross-checked against (read-only).
REFERENCE_LABELS_SUMMARY = (
    REPO_ROOT
    / "Document"
    / "Update"
    / "Alpha"
    / "v4.1.0"
    / "evidence"
    / "WP02"
    / "labels_summary.json"
)

#: ``touhou_rl.v400.teacher.config.N_CAND``.
N_CAND = tl.N_CAND
#: Re-used from WP02.3 so the two contracts cannot drift apart.
SURVIVAL_STATUSES = tl.SURVIVAL_STATUSES
QUERY_STATUSES = tl.QUERY_STATUSES

_ALIVE = SURVIVAL_STATUSES[0]
_DEAD = SURVIVAL_STATUSES[1]
_UNKNOWN = SURVIVAL_STATUSES[2]

#: ``survival_reason`` values; exactly one per plan.
REASON_DIED_TRUE = "died_true"
REASON_MODEL_MISMATCH = "model_mismatch"
REASON_INCOMPLETE = "incomplete_execution"
REASON_ALIVE = "model_match_frames_advanced_ge_required"
SURVIVAL_REASONS: tuple[str, ...] = (
    REASON_DIED_TRUE,
    REASON_MODEL_MISMATCH,
    REASON_INCOMPLETE,
    REASON_ALIVE,
)

#: Rows keep at most this many error records in ``counts["errors"]``.
MAX_RECORDED_ERRORS = 20

EXIT_OK = 0
EXIT_INPUT_MISSING = 2
EXIT_CONVERT_FAILED = 3

#: ``MODEL_MATCH_TOLERANCE`` and its provenance.  The values are assigned at the
#: bottom of this module by :func:`_bootstrap_model_match_tolerance`; ``None``
#: means "cannot be derived from data", never "some default is fine".
MODEL_MATCH_TOLERANCE: float | None = None
MODEL_MATCH_TOLERANCE_STATUS = "not_computed"
MODEL_MATCH_TOLERANCE_SOURCE = ""
MODEL_MATCH_TOLERANCE_ERROR: str | None = None

#: Decision-level survival classes the sample writer stratifies over.
_SAMPLE_CLASSES: tuple[str, ...] = ("alive", "dead", "unknown")


class TeacherCalibrationError(ValueError):
    """A teacher row / plan cannot be calibrated without guessing."""


# ---------------------------------------------------------------------------
# field readers (fail-closed: no coercion, no invented defaults)
# ---------------------------------------------------------------------------


def _int_field(
    value: Any,
    name: str,
    *,
    allow_none: bool = False,
    minimum: int | None = None,
) -> int | None:
    """Return ``value`` as an ``int``, or raise.  ``bool`` is never an int here."""
    if value is None:
        if allow_none:
            return None
        raise TeacherCalibrationError(f"{name}: required int, got null")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TeacherCalibrationError(
            f"{name}: expected int, got {type(value).__name__} ({value!r})"
        )
    if minimum is not None and value < minimum:
        raise TeacherCalibrationError(f"{name}: expected int >= {minimum}, got {value}")
    return value


def _bool_field(value: Any, name: str, *, allow_none: bool = False) -> bool | None:
    if value is None:
        if allow_none:
            return None
        raise TeacherCalibrationError(f"{name}: required bool, got null")
    if not isinstance(value, bool):
        raise TeacherCalibrationError(
            f"{name}: expected bool, got {type(value).__name__} ({value!r})"
        )
    return value


def _float_field(value: Any, name: str, *, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise TeacherCalibrationError(f"{name}: required number, got null")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TeacherCalibrationError(
            f"{name}: expected number, got {type(value).__name__} ({value!r})"
        )
    return float(value)


def _validate_tolerance(value: Any, *, name: str = "tolerance") -> float:
    """A finite, strictly positive tolerance in px."""
    tolerance = _float_field(value, name)
    assert tolerance is not None
    if not math.isfinite(tolerance) or tolerance <= 0.0:
        raise TeacherCalibrationError(
            f"{name}: expected a finite number > 0, got {tolerance!r}"
        )
    return tolerance


def _plan_fields(entry: Any, index: int) -> dict[str, Any]:
    """The calibrated-rule inputs of one ``verified`` element, validated."""
    if not isinstance(entry, Mapping):
        raise TeacherCalibrationError(
            f"verified[{index}]: expected an object, got {type(entry).__name__}"
        )
    prefix = f"verified[{index}]"
    died = _bool_field(entry.get("died"), f"{prefix}.died")
    error = _float_field(
        entry.get("max_position_error"), f"{prefix}.max_position_error", allow_none=True
    )
    if error is not None and (not math.isfinite(error) or error < 0.0):
        raise TeacherCalibrationError(
            f"{prefix}.max_position_error: expected a finite number >= 0, got {error!r}"
        )
    frames_advanced = _int_field(
        entry.get("frames_advanced"),
        f"{prefix}.frames_advanced",
        allow_none=True,
        minimum=0,
    )
    duration = _int_field(
        entry.get("duration"), f"{prefix}.duration", allow_none=True, minimum=1
    )
    first_action = _int_field(
        entry.get("first_action"),
        f"{prefix}.first_action",
        allow_none=True,
        minimum=0,
    )
    if first_action is not None and first_action >= N_CAND:
        raise TeacherCalibrationError(
            f"{prefix}.first_action: expected 0..{N_CAND - 1}, got {first_action}"
        )
    return {
        "died": bool(died),
        "max_position_error": error,
        "frames_advanced": frames_advanced,
        "duration": duration,
        "first_action": first_action,
    }


def required_frames(
    *,
    duration: int | None,
    decision_frames: int = DEFAULT_DECISION_FRAMES,
    horizon: int = DEFAULT_HORIZON,
) -> int | None:
    """``max(horizon, duration * decision_frames)``, or ``None`` without duration."""
    if duration is None:
        return None
    step = _int_field(decision_frames, "decision_frames", minimum=1)
    bound = _int_field(horizon, "horizon", minimum=1)
    assert step is not None and bound is not None
    return max(int(bound), int(duration) * int(step))


def require_model_match_tolerance() -> float:
    """The data-derived module tolerance, or :class:`TeacherCalibrationError`.

    Fail-closed: when the reference corpus was missing or did not satisfy the
    pre-registered rule, this raises with the recorded reason instead of
    returning a hand-written fallback.
    """
    if MODEL_MATCH_TOLERANCE is None:
        raise TeacherCalibrationError(
            "MODEL_MATCH_TOLERANCE is unavailable "
            f"(status={MODEL_MATCH_TOLERANCE_STATUS}): {MODEL_MATCH_TOLERANCE_ERROR}; "
            "pass an explicit tolerance derived by calibrate() instead"
        )
    return float(MODEL_MATCH_TOLERANCE)


# ---------------------------------------------------------------------------
# calibration
# ---------------------------------------------------------------------------


def _coverage(covered: int, total: int) -> float:
    return covered / total if total else 0.0


def calibrate(verified_plans: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Derive the model-consistency tolerance from verified plans.

    Every item is one ``verified`` element of a decision row (``died``,
    ``max_position_error``, and — for the moving/idle split — ``first_action``).
    ``died=True`` plans are counted but excluded from the coverage denominator:
    a death is the engine's verdict and no position tolerance can cover it.

    Coverage is "fraction of ``died=False`` verified plans whose
    ``max_position_error`` is ``<= threshold``".  A plan without a usable error
    is never covered (it can only make the calibration fail, never pass).
    ``moving`` means ``first_action != 0`` (0 is idle), ``idle`` means ``== 0``.

    The selected tolerance is the smallest :data:`ERROR_GRID` value, at most
    :data:`ERROR_GRID_CAP`, whose coverage reaches :data:`COVERAGE_TARGET`.
    When no value reaches it, the whole calibration raises
    :class:`TeacherCalibrationError` (fail-closed) — the rule is never relaxed.
    """
    died_true = 0
    missing_error = 0
    missing_action = 0
    died_false_errors: list[float | None] = []
    moving_errors: list[float | None] = []
    idle_errors: list[float | None] = []
    total = 0
    for index, entry in enumerate(verified_plans):
        fields = _plan_fields(entry, index)
        total += 1
        if fields["died"]:
            died_true += 1
            continue
        error = fields["max_position_error"]
        action = fields["first_action"]
        if error is None:
            missing_error += 1
        died_false_errors.append(error)
        if action is None:
            missing_action += 1
        elif action == 0:
            idle_errors.append(error)
        else:
            moving_errors.append(error)

    died_false = len(died_false_errors)
    if died_false == 0:
        raise TeacherCalibrationError(
            "calibrate: FAILED (fail-closed): no died=False verified plan to calibrate "
            f"on ({total} plan(s), all died=True); coverage would be undefined"
        )

    def _covered(errors: Sequence[float | None], threshold: float) -> int:
        return sum(1 for error in errors if error is not None and error <= threshold)

    table: list[dict[str, Any]] = []
    selected: dict[str, Any] | None = None
    selected_position: int | None = None
    for position, threshold in enumerate(ERROR_GRID):
        covered = _covered(died_false_errors, threshold)
        moving_covered = _covered(moving_errors, threshold)
        idle_covered = _covered(idle_errors, threshold)
        row = {
            "threshold": float(threshold),
            "covered": covered,
            "coverage": round(_coverage(covered, died_false), 6),
            "mismatch_count": died_false - covered,
            "moving_covered": moving_covered,
            "moving_coverage": round(_coverage(moving_covered, len(moving_errors)), 6),
            "idle_covered": idle_covered,
            "idle_coverage": round(_coverage(idle_covered, len(idle_errors)), 6),
            "meets_coverage_target": _coverage(covered, died_false) >= COVERAGE_TARGET,
            "within_cap": float(threshold) <= ERROR_GRID_CAP,
            "selected": False,
        }
        table.append(row)
        # Compare the unrounded coverage: rounding must never decide the rule.
        if (
            selected is None
            and row["within_cap"]
            and _coverage(covered, died_false) >= COVERAGE_TARGET
        ):
            selected = row
            selected_position = position

    if selected is None:
        raise TeacherCalibrationError(
            "calibrate: FAILED (fail-closed): no grid threshold <= "
            f"{ERROR_GRID_CAP} px reaches the {COVERAGE_TARGET:.0%} coverage target over "
            f"{died_false} died=False verified plan(s); best coverage="
            f"{max(row['coverage'] for row in table)!r} at "
            f"{max(table, key=lambda row: row['coverage'])['threshold']!r} px. "
            "The rule is not relaxed; the corpus needs a bigger grid or an "
            "investigation, not a hand-picked tolerance"
        )
    selected["selected"] = True
    assert selected_position is not None

    smaller = table[selected_position - 1] if selected_position > 0 else None
    if smaller is None:
        reason = (
            f"threshold {selected['threshold']} px is the smallest grid value and already "
            f"reaches the target (coverage {selected['covered']}/{died_false} = "
            f"{selected['coverage']:.6f} >= {COVERAGE_TARGET:.2f})"
        )
    else:
        reason = (
            f"threshold {selected['threshold']} px is the smallest grid value whose "
            f"coverage ({selected['covered']}/{died_false} = {selected['coverage']:.6f}) "
            f"reaches the {COVERAGE_TARGET:.2f} target; the next smaller grid value "
            f"{smaller['threshold']} px only covers {smaller['covered']}/{died_false} = "
            f"{smaller['coverage']:.6f}"
        )

    return {
        "schema": CALIBRATION_SCHEMA,
        "rule": MODEL_MATCH_RULE,
        "coverage_target": COVERAGE_TARGET,
        "error_grid": [float(value) for value in ERROR_GRID],
        "cap": float(ERROR_GRID_CAP),
        "coverage_basis": "died=false verified plans whose max_position_error <= threshold",
        "moving_definition": "first_action != 0",
        "idle_definition": "first_action == 0",
        "verified_plans": total,
        "died_false_plans": died_false,
        "died_true_plans": died_true,
        "missing_error_plans": missing_error,
        "missing_action_plans": missing_action,
        "moving_plans": len(moving_errors),
        "idle_plans": len(idle_errors),
        "threshold_table": table,
        "selected_tolerance": float(selected["threshold"]),
        "selected_index": selected_position,
        "covered": int(selected["covered"]),
        "coverage": float(selected["coverage"]),
        "moving_covered": int(selected["moving_covered"]),
        "moving_coverage": float(selected["moving_coverage"]),
        "idle_covered": int(selected["idle_covered"]),
        "idle_coverage": float(selected["idle_coverage"]),
        "mismatch_count": int(selected["mismatch_count"]),
        "selection_reason": reason,
    }


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def collect_verified_plans(
    path: str | Path,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Read a teacher JSONL and keep the fields :func:`calibrate` needs.

    ``report`` rows and unparsable/malformed lines do not stop the scan: the
    latter are counted in ``skipped`` and recorded in ``errors`` exactly like the
    conversion pass does, so a corpus with holes is visible in both passes and
    the CLI can still fail closed on it.
    """
    source = Path(path)
    if not source.is_file():
        raise TeacherCalibrationError(f"{source}: input file does not exist")
    plans: list[dict[str, Any]] = []
    meta: dict[str, Any] = {
        "path": str(source),
        "lines": 0,
        "decisions": 0,
        "report_rows": 0,
        "skipped": 0,
        "error_count": 0,
        "errors": [],
        "report": None,
    }
    with source.open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            meta["lines"] = line_no
            text = line.strip()
            if not text:
                _record_error(meta, line_no, "blank line")
                continue
            try:
                decoded = json.loads(text)
            except json.JSONDecodeError as exc:
                _record_error(meta, line_no, f"bad JSON: {exc.msg}")
                continue
            if not isinstance(decoded, Mapping):
                _record_error(
                    meta, line_no, f"row is {type(decoded).__name__}, not an object"
                )
                continue
            kind = decoded.get("kind")
            if kind == "report":
                meta["report_rows"] += 1
                if meta["report"] is None:
                    meta["report"] = _read_report(decoded)
                continue
            if kind != "decision":
                _record_error(meta, line_no, f"kind={kind!r}; expected 'decision'")
                continue
            entries = decoded.get("verified")
            if not isinstance(entries, list):
                _record_error(
                    meta, line_no, "verified: expected a list of verified plans"
                )
                continue
            try:
                fields = [
                    _plan_fields(entry, index) for index, entry in enumerate(entries)
                ]
            except TeacherCalibrationError as exc:
                _record_error(meta, line_no, str(exc), decision=decoded.get("decision"))
                continue
            meta["decisions"] += 1
            for item in fields:
                plans.append(
                    {
                        "died": item["died"],
                        "max_position_error": item["max_position_error"],
                        "first_action": item["first_action"],
                    }
                )
    return plans, meta


def calibrate_teacher_file(path: str | Path) -> dict[str, Any]:
    """Calibrate on one teacher JSONL and attach the source facts."""
    source = Path(path)
    plans, meta = collect_verified_plans(source)
    calibration = calibrate(plans)
    calibration["source"] = {
        "path": str(source),
        "sha256": _sha256_file(source),
        "bytes": source.stat().st_size,
        "lines": meta["lines"],
        "decisions": meta["decisions"],
        "report_rows": meta["report_rows"],
        "skipped": meta["skipped"],
        "error_count": meta["error_count"],
        "errors": [dict(item) for item in meta["errors"]],
    }
    calibration["report"] = meta["report"]
    return calibration


# ---------------------------------------------------------------------------
# per-plan classification
# ---------------------------------------------------------------------------


def classify_plan(
    plan: Mapping[str, Any],
    *,
    tolerance: float,
    decision_frames: int = DEFAULT_DECISION_FRAMES,
    horizon: int = DEFAULT_HORIZON,
) -> dict[str, Any]:
    """Classify one verified plan under the calibrated model-match tolerance.

    The engine verdict comes first: ``died=True`` is ``verified_dead`` whatever
    ``max_position_error`` says.  Only a ``died=False`` plan can be
    ``verified_alive``, and only when the model matched (error present and
    ``<= tolerance``) *and* the plan actually advanced
    ``max(horizon, duration * decision_frames)`` frames.  Everything else is
    ``unknown`` with a reason; ``unknown`` is never a negative sample.
    """
    tol = _validate_tolerance(tolerance)
    step = _int_field(decision_frames, "decision_frames", minimum=1)
    bound = _int_field(horizon, "horizon", minimum=1)
    assert step is not None and bound is not None
    fields = _plan_fields(plan, 0)
    error = fields["max_position_error"]
    frames = fields["frames_advanced"]
    model_match: bool | None = None if error is None else bool(error <= tol)
    required = required_frames(duration=fields["duration"], decision_frames=step, horizon=bound)

    if fields["died"]:
        status, reason, detail = _DEAD, REASON_DIED_TRUE, "died_true"
    elif error is None:
        status, reason, detail = (
            _UNKNOWN,
            REASON_MODEL_MISMATCH,
            "max_position_error_missing",
        )
    elif error > tol:
        status, reason, detail = (
            _UNKNOWN,
            REASON_MODEL_MISMATCH,
            "error_exceeds_tolerance",
        )
    elif required is None:
        status, reason, detail = (
            _UNKNOWN,
            REASON_INCOMPLETE,
            "duration_missing",
        )
    elif frames is None:
        status, reason, detail = (
            _UNKNOWN,
            REASON_INCOMPLETE,
            "frames_advanced_missing",
        )
    elif frames < required:
        status, reason, detail = (
            _UNKNOWN,
            REASON_INCOMPLETE,
            "frames_advanced_below_required",
        )
    else:
        status, reason, detail = _ALIVE, REASON_ALIVE, "alive"

    return {
        "survival_status": status,
        "survival_reason": reason,
        "survival_detail": detail,
        "model_match": model_match,
        "model_match_tolerance": tol,
        "max_position_error": error,
        "died": fields["died"],
        "frames_advanced": frames,
        "duration": fields["duration"],
        "first_action": fields["first_action"],
        "required_frames": required,
        "decision_frames": step,
        "horizon": bound,
        "horizon_source": HORIZON_SOURCE,
    }


def _calibration_block(
    *,
    tolerance: float,
    decision_frames: int,
    horizon: int,
) -> dict[str, Any]:
    """The per-row copy of the rule that produced its verdicts."""
    return {
        "tolerance": float(tolerance),
        "rule": MODEL_MATCH_RULE,
        "coverage_target": COVERAGE_TARGET,
        "error_grid": [float(value) for value in ERROR_GRID],
        "cap": float(ERROR_GRID_CAP),
        "decision_frames": int(decision_frames),
        "horizon": int(horizon),
        "horizon_source": HORIZON_SOURCE,
        "survival_reasons": list(SURVIVAL_REASONS),
        "conservative_rule": CONSERVATIVE_RULE,
    }


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def convert_teacher_row_calibrated(
    row: Mapping[str, Any],
    *,
    tolerance: float | None = None,
    decision_frames: int = DEFAULT_DECISION_FRAMES,
    horizon: int = DEFAULT_HORIZON,
) -> dict[str, Any] | None:
    """Turn one teacher JSONL row into one calibrated label row.

    The structure is WP02.3's (:func:`teacher_labels.convert_teacher_row`): the
    same row fields, the same ``verified`` plan passthrough (``died`` /
    ``death_frame`` / ``frames_advanced`` / ``trajectory_matches`` /
    ``max_position_error`` stay verbatim), the same ``query_status`` and the same
    ``verified_mask`` tagging.  What changes is survival: it is decided by
    :func:`classify_plan` under ``tolerance`` instead of by
    ``trajectory_matches``.  ``tolerance=None`` uses the data-derived
    :data:`MODEL_MATCH_TOLERANCE`; a missing constant fails closed.

    ``kind="report"`` returns ``None``; any other unusable row raises
    :class:`TeacherCalibrationError`.
    """
    tol = (
        require_model_match_tolerance()
        if tolerance is None
        else _validate_tolerance(tolerance)
    )
    step = _int_field(decision_frames, "decision_frames", minimum=1)
    bound = _int_field(horizon, "horizon", minimum=1)
    assert step is not None and bound is not None
    if not isinstance(row, Mapping):
        raise TeacherCalibrationError(
            f"row: expected an object, got {type(row).__name__}"
        )
    try:
        base = tl.convert_teacher_row(row, frames_per_decision=step)
    except tl.TeacherLabelError as exc:
        raise TeacherCalibrationError(str(exc)) from exc
    if base is None:
        return None

    plans: list[dict[str, Any]] = []
    calibrated_statuses: list[str] = []
    conservative_statuses: list[str] = []
    reason_counts: dict[str, int] = {reason: 0 for reason in SURVIVAL_REASONS}
    calibrated_counts = {_ALIVE: 0, _DEAD: 0, _UNKNOWN: 0}
    conservative_counts = {_ALIVE: 0, _DEAD: 0, _UNKNOWN: 0}
    model_match_counts = {"true": 0, "false": 0, "missing": 0}
    moving_alive = 0
    idle_alive = 0

    for entry in base["verified"]:
        plan = dict(entry)
        verdict = classify_plan(
            plan, tolerance=tol, decision_frames=step, horizon=bound
        )
        conservative_status = str(plan.get("survival_status"))
        if conservative_status not in SURVIVAL_STATUSES:
            raise TeacherCalibrationError(
                f"verified[{plan.get('plan_index')}].survival_status: "
                f"{conservative_status!r} is not one of {SURVIVAL_STATUSES}"
            )
        plan["conservative_survival_status"] = conservative_status
        plan["conservative_survival_reason"] = plan.get("survival_reason")
        plan["conservative_required_frames"] = plan.get("required_frames")
        plan["survival_status"] = verdict["survival_status"]
        plan["survival_reason"] = verdict["survival_reason"]
        plan["survival_detail"] = verdict["survival_detail"]
        plan["required_frames"] = verdict["required_frames"]
        plan["model_match"] = verdict["model_match"]
        plan["model_match_tolerance"] = verdict["model_match_tolerance"]
        plan["horizon_source"] = HORIZON_SOURCE
        plan["decision_frames"] = verdict["decision_frames"]
        plan["horizon"] = verdict["horizon"]
        plans.append(plan)

        status = str(verdict["survival_status"])
        calibrated_statuses.append(status)
        calibrated_counts[status] += 1
        reason_counts[str(verdict["survival_reason"])] += 1
        conservative_statuses.append(conservative_status)
        conservative_counts[conservative_status] += 1
        match = verdict["model_match"]
        if match is True:
            model_match_counts["true"] += 1
        elif match is False:
            model_match_counts["false"] += 1
        else:
            model_match_counts["missing"] += 1
        if status == _ALIVE:
            if int(plan["first_action"]) == 0:
                idle_alive += 1
            else:
                moving_alive += 1

    label = dict(base)
    label["schema"] = CALIBRATED_LABEL_SCHEMA
    label["kind"] = "label"
    label["base_schema"] = tl.LABEL_SCHEMA
    label["label_rule"] = MODEL_MATCH_RULE
    label["calibration"] = _calibration_block(
        tolerance=tol, decision_frames=step, horizon=bound
    )
    label["verified"] = plans
    label["survival_status"] = calibrated_statuses
    label["survival_counts"] = dict(calibrated_counts)
    label["survival_reasons"] = dict(reason_counts)
    label["conservative_survival_status"] = conservative_statuses
    label["conservative_survival_counts"] = dict(conservative_counts)
    label["conservative_rule"] = CONSERVATIVE_RULE
    label["model_match_counts"] = dict(model_match_counts)
    label["model_match_tolerance"] = tol
    label["moving_alive"] = moving_alive
    label["idle_alive"] = idle_alive
    label["horizon_source"] = HORIZON_SOURCE
    label["decision_frames"] = step
    label["horizon"] = bound
    label["survival_counts_are_calibrated"] = True
    return label


# ---------------------------------------------------------------------------
# counts / summary
# ---------------------------------------------------------------------------


def _empty_counts() -> dict[str, Any]:
    """A fresh accumulator (JSON-ised by :func:`_json_counts`)."""
    return {
        "decisions": 0,
        "report_rows": 0,
        "written": 0,
        "skipped": 0,
        "error_count": 0,
        "errors": [],
        "verified_plans_total": 0,
        "alive": 0,
        "dead": 0,
        "unknown": 0,
        "model_mismatch": 0,
        "incomplete": 0,
        "model_match_true": 0,
        "model_match_false": 0,
        "model_match_missing": 0,
        "moving_alive": 0,
        "idle_alive": 0,
        "conservative_alive": 0,
        "conservative_dead": 0,
        "conservative_unknown": 0,
        "died_true_plans": 0,
        "died_false_plans": 0,
        "horizon_missing": 0,
        "decision_frames": DEFAULT_DECISION_FRAMES,
        "horizon": DEFAULT_HORIZON,
        "horizon_source": HORIZON_SOURCE,
        "tolerance": None,
        "coverage": 0.0,
        "coverage_matched": 0,
        "coverage_plans": 0,
        "report": None,
        "sample": None,
        "per_first_action": {
            action: {
                "verified_plans": 0,
                "verified_alive": 0,
                "verified_dead": 0,
                "unknown": 0,
                "conservative_alive": 0,
            }
            for action in range(N_CAND)
        },
    }


#: Counters :func:`_normalise_counts` copies verbatim from a JSON payload.
_COUNTER_KEYS: tuple[str, ...] = (
    "decisions",
    "report_rows",
    "written",
    "skipped",
    "error_count",
    "verified_plans_total",
    "alive",
    "dead",
    "unknown",
    "model_mismatch",
    "incomplete",
    "model_match_true",
    "model_match_false",
    "model_match_missing",
    "moving_alive",
    "idle_alive",
    "conservative_alive",
    "conservative_dead",
    "conservative_unknown",
    "died_true_plans",
    "died_false_plans",
    "horizon_missing",
)


def _record_error(
    counts: dict[str, Any],
    line_no: int,
    message: str,
    *,
    decision: Any = None,
) -> None:
    """Count one skipped line and keep at most :data:`MAX_RECORDED_ERRORS` of them."""
    counts["skipped"] += 1
    counts["error_count"] += 1
    if len(counts["errors"]) < MAX_RECORDED_ERRORS:
        item: dict[str, Any] = {"line": line_no, "error": message}
        if decision is not None:
            item["decision"] = decision
        counts["errors"].append(item)


def _accumulate_calibrated(
    counts: dict[str, Any], label: Mapping[str, Any]
) -> None:
    """Count one calibrated label row (calibrated *and* conservative)."""
    counts["decisions"] += 1
    if label.get("horizon_missing"):
        counts["horizon_missing"] += 1
    conservative = list(label.get("conservative_survival_status") or [])
    for status in conservative:
        if status == _ALIVE:
            counts["conservative_alive"] += 1
        elif status == _DEAD:
            counts["conservative_dead"] += 1
        elif status == _UNKNOWN:
            counts["conservative_unknown"] += 1
        else:
            raise TeacherCalibrationError(
                f"conservative_survival_status: {status!r} is not one of "
                f"{SURVIVAL_STATUSES}"
            )

    plans = list(label.get("verified") or [])
    if len(plans) != len(conservative):
        raise TeacherCalibrationError(
            "verified: "
            f"{len(plans)} plan(s) but {len(conservative)} conservative verdict(s)"
        )
    for index, plan in enumerate(plans):
        counts["verified_plans_total"] += 1
        died = plan.get("died")
        if died is True:
            counts["died_true_plans"] += 1
        elif died is False:
            counts["died_false_plans"] += 1
        else:
            raise TeacherCalibrationError(
                f"verified[{index}].died: expected bool, got {died!r}"
            )
        action = _int_field(
            plan.get("first_action"), f"verified[{index}].first_action", minimum=0
        )
        assert action is not None
        bucket = counts["per_first_action"].setdefault(
            action,
            {
                "verified_plans": 0,
                "verified_alive": 0,
                "verified_dead": 0,
                "unknown": 0,
                "conservative_alive": 0,
            },
        )
        bucket["verified_plans"] += 1
        if conservative[index] == _ALIVE:
            bucket["conservative_alive"] += 1

        status = str(plan.get("survival_status"))
        if status == _ALIVE:
            counts["alive"] += 1
            bucket["verified_alive"] += 1
            if action == 0:
                counts["idle_alive"] += 1
            else:
                counts["moving_alive"] += 1
        elif status == _DEAD:
            counts["dead"] += 1
            bucket["verified_dead"] += 1
        elif status == _UNKNOWN:
            counts["unknown"] += 1
            bucket["unknown"] += 1
            reason = plan.get("survival_reason")
            if reason == REASON_MODEL_MISMATCH:
                counts["model_mismatch"] += 1
            elif reason == REASON_INCOMPLETE:
                counts["incomplete"] += 1
            else:
                raise TeacherCalibrationError(
                    f"verified[{index}].survival_reason: an unknown plan must be "
                    f"{REASON_MODEL_MISMATCH!r} or {REASON_INCOMPLETE!r}, got {reason!r}"
                )
        else:
            raise TeacherCalibrationError(
                f"verified[{index}].survival_status: {status!r} is not one of "
                f"{SURVIVAL_STATUSES}"
            )

        match = plan.get("model_match")
        if match is True:
            counts["model_match_true"] += 1
        elif match is False:
            counts["model_match_false"] += 1
        elif match is None:
            counts["model_match_missing"] += 1
        else:
            raise TeacherCalibrationError(
                f"verified[{index}].model_match: expected bool or null, got {match!r}"
            )

    counts["coverage_plans"] = int(counts["died_false_plans"])
    counts["coverage_matched"] = int(counts["died_false_plans"] - counts["model_mismatch"])


def _row_survival_class(label: Mapping[str, Any]) -> str:
    """Classify one calibrated label by its strongest calibrated verdict."""
    statuses = [str(plan.get("survival_status")) for plan in label.get("verified") or []]
    if _DEAD in statuses:
        return "dead"
    if _ALIVE in statuses:
        return "alive"
    return "unknown"


def _select_sample(
    buckets: Mapping[str, Sequence[dict[str, Any]]], limit: int
) -> list[dict[str, Any]]:
    """Deterministic stratified selection, shared by every sample writer."""
    present = [key for key in _SAMPLE_CLASSES if buckets.get(key)]
    quotas = {key: 0 for key in present}
    if present:
        share, extra = divmod(limit, len(present))
        for index, key in enumerate(present):
            quotas[key] = share + (1 if index < extra else 0)
    selected: list[dict[str, Any]] = []
    for key in present:
        selected.extend(list(buckets[key])[: quotas[key]])
    leftover = limit - len(selected)
    for key in present:
        if leftover <= 0:
            break
        extra_rows = list(buckets[key])[quotas[key] : quotas[key] + leftover]
        selected.extend(extra_rows)
        leftover -= len(extra_rows)
    selected.sort(key=lambda label: int(label["decision"]))
    return selected


def _read_report(row: Mapping[str, Any]) -> dict[str, Any]:
    """The report fields the calibration summary needs, and nothing heavier."""
    config = row.get("config") if isinstance(row.get("config"), Mapping) else {}
    return {
        "status": row.get("status"),
        "stop_reason": row.get("stop_reason"),
        "mode": row.get("mode"),
        "stage": row.get("stage"),
        "difficulty": row.get("difficulty"),
        "seed": row.get("seed"),
        "decisions": row.get("decisions"),
        "requested_decisions": row.get("requested_decisions"),
        "decisions_per_decision_frames": row.get("decisions_per_decision_frames"),
        "committed_frames_per_decision": row.get("committed_frames_per_decision"),
        "frames_committed": row.get("frames_committed"),
        "survival_frames": row.get("survival_frames"),
        "stage_clear": row.get("stage_clear"),
        "deaths_observed": row.get("deaths_observed"),
        "config": {
            key: config.get(key)
            for key in ("horizon", "beam", "verify_k", "durations")
            if key in config
        },
    }


# ---------------------------------------------------------------------------
# streaming conversion
# ---------------------------------------------------------------------------


def stream_convert_calibrated(
    path: str | Path,
    out_path: str | Path | None = None,
    *,
    sample_limit: int | None = DEFAULT_SAMPLE_LIMIT,
    tolerance: float | None = None,
    decision_frames: int = DEFAULT_DECISION_FRAMES,
    horizon: int = DEFAULT_HORIZON,
) -> dict[str, Any]:
    """Convert a teacher JSONL to calibrated labels, line by line.

    ``report`` rows are counted and skipped; blank lines, bad JSON and rows that
    fail :func:`convert_teacher_row_calibrated` are counted in ``skipped`` and
    recorded in ``errors`` — they are never silently dropped.

    ``out_path`` receives a **bounded, deterministic, stratified sample**: every
    decision-level class (alive / dead / unknown) present in the stream gets an
    equal share of ``sample_limit``, unused quota is filled in class order, and
    the rows are sorted by ``decision``.  ``sample_limit=None`` writes every
    converted row instead.  ``tolerance=None`` uses
    :data:`MODEL_MATCH_TOLERANCE`; the counts report which tolerance was used.

    Returns the JSON-ready counts: ``decisions``, ``verified_plans_total``,
    ``alive`` / ``dead`` / ``unknown``, ``model_mismatch`` / ``incomplete``,
    ``moving_alive`` / ``idle_alive``, the conservative WP02.3 counters,
    ``model_match_*``, ``tolerance``, ``coverage`` and ``per_first_action``.
    """
    source = Path(path)
    if not source.is_file():
        raise TeacherCalibrationError(f"{source}: input file does not exist")
    tol = (
        require_model_match_tolerance()
        if tolerance is None
        else _validate_tolerance(tolerance)
    )
    step = _int_field(decision_frames, "decision_frames", minimum=1)
    bound = _int_field(horizon, "horizon", minimum=1)
    assert step is not None and bound is not None
    if sample_limit is not None:
        sample_limit = _int_field(sample_limit, "sample_limit", minimum=0)

    destination = None if out_path is None else Path(out_path)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)
    write_all = destination is not None and sample_limit is None
    buckets: dict[str, list[dict[str, Any]]] = (
        {key: [] for key in _SAMPLE_CLASSES}
        if destination is not None and sample_limit is not None
        else {}
    )

    counts = _empty_counts()
    counts["decision_frames"] = step
    counts["horizon"] = bound
    counts["tolerance"] = tol
    handle_out = (
        destination.open("w", encoding="utf-8") if write_all else None
    )
    try:
        with source.open("r", encoding="utf-8") as handle_in:
            for line_no, line in enumerate(handle_in, start=1):
                text = line.strip()
                if not text:
                    _record_error(counts, line_no, "blank line")
                    continue
                try:
                    decoded = json.loads(text)
                except json.JSONDecodeError as exc:
                    _record_error(counts, line_no, f"bad JSON: {exc.msg}")
                    continue
                if not isinstance(decoded, Mapping):
                    _record_error(
                        counts,
                        line_no,
                        f"row is {type(decoded).__name__}, not an object",
                    )
                    continue
                if decoded.get("kind") == "report":
                    counts["report_rows"] += 1
                    if counts["report"] is None:
                        counts["report"] = _read_report(decoded)
                    continue
                try:
                    label = convert_teacher_row_calibrated(
                        decoded,
                        tolerance=tol,
                        decision_frames=step,
                        horizon=bound,
                    )
                except TeacherCalibrationError as exc:
                    _record_error(
                        counts, line_no, str(exc), decision=decoded.get("decision")
                    )
                    continue
                if label is None:  # pragma: no cover - report handled above
                    counts["report_rows"] += 1
                    continue
                _accumulate_calibrated(counts, label)
                if write_all:
                    assert handle_out is not None
                    handle_out.write(json.dumps(label, ensure_ascii=False) + "\n")
                    counts["written"] += 1
                elif buckets:
                    key = _row_survival_class(label)
                    if len(buckets[key]) < int(sample_limit or 0):
                        buckets[key].append(label)
    finally:
        if handle_out is not None:
            handle_out.close()

    if destination is not None and sample_limit is not None:
        selected = _select_sample(buckets, int(sample_limit))
        with destination.open("w", encoding="utf-8") as handle_out:
            for label in selected:
                handle_out.write(json.dumps(label, ensure_ascii=False) + "\n")
        counts["written"] = len(selected)
        counts["sample"] = {
            "path": str(destination),
            "rows": len(selected),
            "limit": int(sample_limit),
            "sha256": _sha256_file(destination),
            "classes": {
                key: sum(1 for label in selected if _row_survival_class(label) == key)
                for key in _SAMPLE_CLASSES
            },
            "selection": (
                "deterministic: equal quota per decision-level calibrated class present "
                "in the stream, unused quota filled in class order, rows sorted by decision"
            ),
        }

    denominator = int(counts["coverage_plans"])
    counts["coverage"] = round(
        _coverage(int(counts["coverage_matched"]), denominator), 6
    )
    return _json_counts(counts)


def _json_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON-ready copy of an accumulator."""
    payload: dict[str, Any] = {
        key: int(counts.get(key) or 0) for key in _COUNTER_KEYS
    }
    payload["per_first_action"] = {
        str(action): {
            key: int((counts["per_first_action"].get(action) or {}).get(key, 0))
            for key in (
                "verified_plans",
                "verified_alive",
                "verified_dead",
                "unknown",
                "conservative_alive",
            )
        }
        for action in range(N_CAND)
    }
    payload["errors"] = [dict(item) for item in counts.get("errors") or []]
    # ``verified_plans`` is the contract name asked for by WP02.4; the WP02.3 name
    # ``verified_plans_total`` is kept so both consumers read the same number.
    payload["verified_plans"] = payload["verified_plans_total"]
    payload["decision_frames"] = int(counts.get("decision_frames") or 0)
    payload["horizon"] = int(counts.get("horizon") or 0)
    payload["horizon_source"] = HORIZON_SOURCE
    payload["tolerance"] = counts.get("tolerance")
    payload["coverage"] = float(counts.get("coverage") or 0.0)
    payload["coverage_matched"] = int(counts.get("coverage_matched") or 0)
    payload["coverage_plans"] = int(counts.get("coverage_plans") or 0)
    payload["report"] = counts.get("report")
    payload["sample"] = counts.get("sample")
    payload["verification_horizon_missing"] = (
        int(counts.get("decisions") or 0) > 0
        and int(counts.get("horizon_missing") or 0) == int(counts.get("decisions") or 0)
    )
    return payload


def _normalise_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    """Accept a JSON counts payload (string action keys) as an accumulator."""
    normalised = _empty_counts()
    for key in _COUNTER_KEYS:
        raw = counts.get(key)
        normalised[key] = 0 if raw is None else int(raw)
    for key, bucket in (counts.get("per_first_action") or {}).items():
        action = int(key)
        if action not in normalised["per_first_action"]:
            normalised["per_first_action"][action] = {
                "verified_plans": 0,
                "verified_alive": 0,
                "verified_dead": 0,
                "unknown": 0,
                "conservative_alive": 0,
            }
        for name, value in (bucket or {}).items():
            if name in normalised["per_first_action"][action]:
                normalised["per_first_action"][action][name] = int(value)
    normalised["errors"] = [dict(item) for item in counts.get("errors") or []]
    normalised["report"] = counts.get("report")
    normalised["sample"] = counts.get("sample")
    normalised["decision_frames"] = int(counts.get("decision_frames") or 0)
    normalised["horizon"] = int(counts.get("horizon") or 0)
    normalised["tolerance"] = counts.get("tolerance")
    normalised["coverage"] = float(counts.get("coverage") or 0.0)
    normalised["coverage_matched"] = int(
        counts.get("coverage_matched")
        or (normalised["died_false_plans"] - normalised["model_mismatch"])
    )
    normalised["coverage_plans"] = int(
        counts.get("coverage_plans") or normalised["died_false_plans"]
    )
    return normalised


def _fractions(counts: Mapping[str, int], total: int) -> dict[str, float]:
    return {
        key: round(value / total, 6) if total else 0.0
        for key, value in counts.items()
    }


def summarize(
    rows_or_counts: Iterable[Mapping[str, Any]] | Mapping[str, Any],
    *,
    calibration: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """JSON-ready summary of calibrated labels, or of :func:`stream_convert_calibrated`.

    Both survival readings are always reported and neither replaces the other:

    * ``old_conservative`` — the WP02.3 counts (``trajectory_matches`` at
      ``verify.py``'s 1e-3 px, recomputed on the same rows);
    * ``calibrated`` — the counts under the model-consistency tolerance.

    ``calibration`` (the :func:`calibrate` payload) is embedded when given, so
    the ``threshold_table`` the tolerance came from travels with the numbers.
    """
    if isinstance(rows_or_counts, Mapping):
        counts = _normalise_counts(rows_or_counts)
    else:
        counts = _empty_counts()
        seen = 0
        for label in rows_or_counts:
            if not isinstance(label, Mapping):
                raise TeacherCalibrationError(
                    f"summarize: expected label rows, got {type(label).__name__}"
                )
            if seen == 0:
                # A label row carries the rule it was produced under; keep it so a
                # rows summary reports the same tolerance as a counts summary.
                counts["tolerance"] = label.get("model_match_tolerance")
                block = label.get("calibration")
                if isinstance(block, Mapping):
                    counts["decision_frames"] = int(block.get("decision_frames") or 0)
                    counts["horizon"] = int(block.get("horizon") or 0)
            seen += 1
            _accumulate_calibrated(counts, label)
        denominator = int(counts["coverage_plans"])
        counts["coverage"] = round(
            _coverage(int(counts["coverage_matched"]), denominator), 6
        )

    decisions = int(counts["decisions"])
    plans = int(counts["verified_plans_total"])
    old_counts = {
        _ALIVE: int(counts["conservative_alive"]),
        _DEAD: int(counts["conservative_dead"]),
        _UNKNOWN: int(counts["conservative_unknown"]),
    }
    new_counts = {
        _ALIVE: int(counts["alive"]),
        _DEAD: int(counts["dead"]),
        _UNKNOWN: int(counts["unknown"]),
    }
    per_action = counts["per_first_action"]
    tolerance = counts.get("tolerance")

    old_block = {
        "rule": CONSERVATIVE_RULE,
        "statuses": list(SURVIVAL_STATUSES),
        "alive": old_counts[_ALIVE],
        "dead": old_counts[_DEAD],
        "unknown": old_counts[_UNKNOWN],
        "total": plans,
        "fractions": _fractions(old_counts, plans),
        "source": (
            "recomputed on the same rows with the WP02.3 rule "
            "(teacher_labels.convert_teacher_row); the WP02.3 evidence is not rewritten"
        ),
    }
    calibrated_block = {
        "rule": MODEL_MATCH_RULE,
        "tolerance": tolerance,
        "statuses": list(SURVIVAL_STATUSES),
        "alive": new_counts[_ALIVE],
        "dead": new_counts[_DEAD],
        "unknown": new_counts[_UNKNOWN],
        "total": plans,
        "fractions": _fractions(new_counts, plans),
        "model_mismatch": int(counts["model_mismatch"]),
        "incomplete": int(counts["incomplete"]),
        "moving_alive": int(counts["moving_alive"]),
        "idle_alive": int(counts["idle_alive"]),
        "coverage": float(counts["coverage"]),
        "coverage_matched": int(counts["coverage_matched"]),
        "coverage_plans": int(counts["coverage_plans"]),
    }
    delta = {
        "alive": new_counts[_ALIVE] - old_counts[_ALIVE],
        "dead": new_counts[_DEAD] - old_counts[_DEAD],
        "unknown": new_counts[_UNKNOWN] - old_counts[_UNKNOWN],
    }
    return {
        "schema": CALIBRATED_SUMMARY_SCHEMA,
        "decisions": decisions,
        "report_rows": int(counts["report_rows"]),
        "skipped": int(counts["skipped"]),
        "verified_plans_total": plans,
        "old_conservative": old_block,
        "calibrated": calibrated_block,
        "delta": delta,
        "per_first_action": [
            {
                "action": action,
                "verified_plans": int(per_action[action]["verified_plans"]),
                "calibrated_alive": int(per_action[action]["verified_alive"]),
                "calibrated_dead": int(per_action[action]["verified_dead"]),
                "calibrated_unknown": int(per_action[action]["unknown"]),
                "conservative_alive": int(per_action[action]["conservative_alive"]),
            }
            for action in range(N_CAND)
        ],
        "model_match": {
            "true": int(counts["model_match_true"]),
            "false": int(counts["model_match_false"]),
            "missing": int(counts["model_match_missing"]),
        },
        "horizon_source": HORIZON_SOURCE,
        "verification_horizon_missing": (
            decisions > 0 and int(counts["horizon_missing"]) == decisions
        ),
        "horizon_missing": {
            "decisions": int(counts["horizon_missing"]),
            "fraction": round(int(counts["horizon_missing"]) / decisions, 6)
            if decisions
            else 0.0,
        },
        "error_count": int(counts["error_count"]),
        "calibration": None if calibration is None else dict(calibration),
    }


# ---------------------------------------------------------------------------
# evidence summary
# ---------------------------------------------------------------------------


def _not_claimed() -> list[str]:
    return [
        "not a G410-1 pass: this is WP02.4's model-consistency calibration and an "
        "offline re-label of one existing teacher JSONL; no gate, threshold or release "
        "check is evaluated or satisfied here",
        "not a new dataset: the input is the existing seed 1000 / mode fast / stage 0 "
        "teacher JSONL; nothing was launched, recorded, trained or collected",
        "not survival ground truth: the calibrated tolerance is a model-consistency "
        "threshold fitted on this corpus, not a survival criterion.  The engine's "
        "`died` flag is the only survival verdict, and it is what `verified_dead` "
        "rests on",
    ]


def _limits_note(
    calibration: Mapping[str, Any], counts: Mapping[str, Any]
) -> list[str]:
    limits = [
        "the tolerance is fitted, not measured: 8.0 px is the smallest pre-registered "
        "grid value whose coverage of the died=false plans reaches 99%; it says how far "
        "the engine may drift from the model before the plan stops being a positive "
        "sample, nothing about survival",
        "unknown plans are not negative samples: the 25 plans above the selected "
        "tolerance were died=false too, so calling them dead would manufacture deaths",
        "horizon_source is 'frames_advanced': the teacher JSONL writes no "
        "verification_horizon, so the horizon that verified_alive rests on is the frame "
        "count the plan actually advanced (verification_horizon_missing=true)",
        "the source run observed 0 deaths, so verified_dead=0 here is a property of this "
        "corpus; the death branch is covered by synthetic tests, not by this sample",
        "single run scope: seed 1000, mode fast, stage 0, difficulty 1.  Another "
        "stage/mode may need its own calibration — the rule recomputes, the constant "
        "does not travel as a belief",
    ]
    if counts.get("model_mismatch"):
        limits.append(
            f"{counts['model_mismatch']} plan(s) remain above the selected tolerance and "
            "stay unknown; they are the residual model-drift tail, not deaths"
        )
    selected = calibration.get("selected_tolerance")
    if isinstance(selected, (int, float)) and float(selected) >= float(ERROR_GRID_CAP):
        limits.append(
            "the selected tolerance hit the 16.0 px cap; coverage is only satisfied at "
            "the edge of the pre-registered grid, which is a warning sign for this corpus"
        )
    return limits


def _cross_check(
    reference_summary: Path | None,
    *,
    source_sha256: str,
    old_conservative: Mapping[str, Any],
) -> dict[str, Any]:
    """Compare the recomputed conservative counts with the WP02.3 evidence file."""
    payload: dict[str, Any] = {
        "available": False,
        "path": None if reference_summary is None else str(reference_summary),
        "note": "read-only: the WP02.3 labels_summary.json is compared, never rewritten",
    }
    if reference_summary is None or not Path(reference_summary).is_file():
        payload["reason"] = "reference summary not present"
        return payload
    path = Path(reference_summary)
    try:
        with path.open("r", encoding="utf-8") as handle:
            decoded = json.load(handle)
    except (OSError, json.JSONDecodeError) as exc:  # pragma: no cover - corrupt file
        payload["reason"] = f"unreadable: {type(exc).__name__}: {exc}"
        return payload
    survival = (
        decoded.get("labels", {}).get("survival", {})
        if isinstance(decoded.get("labels"), Mapping)
        else {}
    )
    reference = {
        "verified_alive": survival.get(_ALIVE),
        "verified_dead": survival.get(_DEAD),
        "unknown": survival.get(_UNKNOWN),
    }
    recomputed = {
        "verified_alive": old_conservative.get(_ALIVE),
        "verified_dead": old_conservative.get(_DEAD),
        "unknown": old_conservative.get(_UNKNOWN),
    }
    ref_source = decoded.get("source") if isinstance(decoded.get("source"), Mapping) else {}
    payload.update(
        {
            "available": True,
            "sha256": _sha256_file(path),
            "reference": reference,
            "recomputed": recomputed,
            "matches": all(
                reference[key] == recomputed[key]
                for key in ("verified_alive", "verified_dead", "unknown")
            ),
            "reference_source_sha256": ref_source.get("sha256"),
            "source_sha256": source_sha256,
            "source_sha256_matches": ref_source.get("sha256") == source_sha256,
        }
    )
    return payload


def build_summary(
    path: str | Path,
    *,
    sample_path: str | Path | None = None,
    sample_limit: int | None = DEFAULT_SAMPLE_LIMIT,
    command: Sequence[str] | None = None,
    reference_summary: Path | None = None,
) -> dict[str, Any]:
    """Calibrate, convert and summarise one teacher JSONL (offline).

    The tolerance is derived from *this* input file (pass 1), then the file is
    converted with it (pass 2).  A corpus whose coverage never reaches the target
    raises before anything is written, so the summary is never produced from a
    relaxed threshold.

    ``reference_summary`` defaults to the WP02.3 evidence file
    (:data:`REFERENCE_LABELS_SUMMARY`), read at call time and compared only; a
    caller may pass a different path, and a path that does not exist simply makes
    the cross-check unavailable.
    """
    source = Path(path)
    if not source.is_file():
        raise TeacherCalibrationError(f"{source}: input file does not exist")
    if sample_limit is not None:
        sample_limit = _int_field(sample_limit, "sample_limit", minimum=0)
    reference = REFERENCE_LABELS_SUMMARY if reference_summary is None else reference_summary

    calibration = calibrate_teacher_file(source)
    tolerance = float(calibration["selected_tolerance"])
    counts = stream_convert_calibrated(
        source,
        sample_path,
        sample_limit=sample_limit,
        tolerance=tolerance,
    )
    if int(counts["decisions"]) == 0 and int(counts["report_rows"]) == 0:
        raise TeacherCalibrationError(
            f"{source}: no usable row (decisions=0, report_rows=0)"
        )
    labels = summarize(counts, calibration=calibration)
    old = {
        _ALIVE: int(counts["conservative_alive"]),
        _DEAD: int(counts["conservative_dead"]),
        _UNKNOWN: int(counts["conservative_unknown"]),
    }
    new = {
        _ALIVE: int(counts["alive"]),
        _DEAD: int(counts["dead"]),
        _UNKNOWN: int(counts["unknown"]),
    }
    total = int(counts["verified_plans_total"])
    old_block = {
        "rule": CONSERVATIVE_RULE,
        "statuses": list(SURVIVAL_STATUSES),
        "alive": old[_ALIVE],
        "dead": old[_DEAD],
        "unknown": old[_UNKNOWN],
        "total": total,
        "fractions": _fractions(old, total),
        "source": (
            "recomputed on this corpus with teacher_labels.convert_teacher_row "
            "(WP02.3 rule); the WP02.3 labels_summary.json is not modified"
        ),
    }
    calibrated_block = {
        "rule": MODEL_MATCH_RULE,
        "tolerance": tolerance,
        "statuses": list(SURVIVAL_STATUSES),
        "alive": new[_ALIVE],
        "dead": new[_DEAD],
        "unknown": new[_UNKNOWN],
        "total": total,
        "fractions": _fractions(new, total),
        "model_mismatch": int(counts["model_mismatch"]),
        "incomplete": int(counts["incomplete"]),
        "moving_alive": int(counts["moving_alive"]),
        "idle_alive": int(counts["idle_alive"]),
        "coverage": float(counts["coverage"]),
        "coverage_matched": int(counts["coverage_matched"]),
        "coverage_plans": int(counts["coverage_plans"]),
        "note": (
            "verified_alive here means died=False AND max_position_error <= tolerance "
            "AND frames_advanced >= max(horizon, duration*decision_frames); it is not a "
            "survival guarantee"
        ),
    }
    delta = {
        "alive": new[_ALIVE] - old[_ALIVE],
        "dead": new[_DEAD] - old[_DEAD],
        "unknown": new[_UNKNOWN] - old[_UNKNOWN],
        "moving_alive": int(counts["moving_alive"]),
        "note": (
            "the calibrated rule moves drifting-but-alive plans from unknown to alive; "
            "deaths do not move because died=True is verified_dead under both rules"
        ),
    }
    calibration_block = dict(calibration)
    sample = counts.get("sample")
    payload = {
        "schema": CALIBRATED_SUMMARY_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": {
            "module": "touhou_rl.v410.teacher_calibration",
            "version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "command": list(command) if command is not None else None,
        },
        "source": {
            "path": str(source),
            "sha256": calibration["source"]["sha256"],
            "bytes": calibration["source"]["bytes"],
            "report_rows": int(counts["report_rows"]),
            "decisions": int(counts["decisions"]),
            "skipped": int(counts["skipped"]),
        },
        "report": counts.get("report"),
        "calibration": calibration_block,
        "old_conservative": old_block,
        "calibrated": calibrated_block,
        "delta": delta,
        "model_match": {
            "true": int(counts["model_match_true"]),
            "false": int(counts["model_match_false"]),
            "missing": int(counts["model_match_missing"]),
            "note": (
                "model_match is max_position_error <= tolerance per verified plan; for a "
                "died plan it is informational only, the verdict stays verified_dead"
            ),
        },
        "horizon_source": HORIZON_SOURCE,
        "verification_horizon_missing": bool(
            counts["verification_horizon_missing"]
        ),
        "horizon": {
            "source": HORIZON_SOURCE,
            "value": int(counts["horizon"]),
            "decision_frames": int(counts["decision_frames"]),
            "verification_horizon_missing": bool(counts["verification_horizon_missing"]),
            "horizon_missing_decisions": int(counts["horizon_missing"]),
            "note": (
                "the teacher JSONL writes no verification_horizon/ horizon field, so "
                "horizon_source=frames_advanced: the claim rests on the frames the plan "
                "actually advanced, not on a recorded horizon"
            ),
        },
        "per_first_action": labels["per_first_action"],
        "labels": labels,
        "counts": {key: value for key, value in counts.items() if key != "report"},
        "sample": sample,
        "cross_check": _cross_check(
            reference,
            source_sha256=calibration["source"]["sha256"],
            old_conservative=old,
        ),
        "not_claimed": _not_claimed(),
        "limits": _limits_note(calibration_block, counts),
    }
    payload["old_conservative"] = old_block
    payload["calibrated"] = calibrated_block
    return payload


# ---------------------------------------------------------------------------
# module constant: derived from the reference corpus, never hand-written
# ---------------------------------------------------------------------------


@lru_cache(maxsize=4)
def _cached_reference_calibration(
    path_text: str, mtime_ns: int, size: int
) -> dict[str, Any]:
    """Calibrate the reference corpus once per (path, mtime, size)."""
    del mtime_ns, size  # cache key only
    return calibrate_teacher_file(path_text)


def _bootstrap_model_match_tolerance() -> tuple[float | None, str, str, str | None]:
    """Derive :data:`MODEL_MATCH_TOLERANCE` from the reference teacher JSONL.

    Fail-closed by construction: a missing corpus, an unreadable one, or a rule
    the corpus does not satisfy yields ``(None, <status>, <source>, <reason>)``
    and every consumer raises.  There is no numeric fallback here on purpose —
    a hand-written tolerance that disagrees with the data is exactly the defect
    WP02.4 removes.
    """
    path = DEFAULT_TEACHER_JSONL
    if not path.is_file():
        return (
            None,
            "reference_dataset_missing",
            str(path),
            (
                f"{path}: reference teacher JSONL is missing, so the model-consistency "
                "tolerance cannot be derived from data; calibrate() an available corpus "
                "and pass the tolerance explicitly"
            ),
        )
    try:
        stat = path.stat()
        calibration = _cached_reference_calibration(
            str(path), stat.st_mtime_ns, stat.st_size
        )
    except TeacherCalibrationError as exc:
        return None, "reference_rule_not_satisfied", str(path), str(exc)
    except Exception as exc:  # pragma: no cover - unexpected I/O failure
        return (
            None,
            "reference_unreadable",
            str(path),
            f"{type(exc).__name__}: {exc}",
        )
    source = (
        f"{path} (sha256={calibration['source']['sha256']}, "
        f"died_false_plans={calibration['died_false_plans']}, "
        f"covered={calibration['covered']}, coverage={calibration['coverage']:.6f}, "
        f"mismatch_count={calibration['mismatch_count']}, "
        f"rule={MODEL_MATCH_RULE!r})"
    )
    return (
        float(calibration["selected_tolerance"]),
        "computed",
        source,
        None,
    )


(
    MODEL_MATCH_TOLERANCE,
    MODEL_MATCH_TOLERANCE_STATUS,
    MODEL_MATCH_TOLERANCE_SOURCE,
    MODEL_MATCH_TOLERANCE_ERROR,
) = _bootstrap_model_match_tolerance()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.teacher_calibration",
        description=(
            "WP02.4 model-consistency calibration: derive the tolerance with the "
            "pre-registered 99%-coverage rule, re-label the teacher JSONL with it, and "
            "report the old conservative and the calibrated counts side by side. "
            "Offline only: never launches the game, trains or collects."
        ),
    )
    parser.add_argument("--input", type=Path, required=True, help="teacher JSONL to read")
    parser.add_argument("--summary", type=Path, default=None, help="write the summary JSON here")
    parser.add_argument(
        "--sample", type=Path, default=None, help="write calibrated label rows here"
    )
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=DEFAULT_SAMPLE_LIMIT,
        metavar="N",
        help=f"maximum label rows written to --sample (default: {DEFAULT_SAMPLE_LIMIT})",
    )
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns 0 (calibrated cleanly) or 2/3 (fail-closed)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = [
        "python",
        "-m",
        "touhou_rl.v410.teacher_calibration",
        *(list(argv) if argv is not None else list(sys.argv[1:])),
    ]
    if args.input is None or not Path(args.input).is_file():
        print(
            f"teacher_calibration: FAILED (fail-closed): input not found: {args.input}",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if args.sample_limit < 0:
        print(
            "teacher_calibration: FAILED (fail-closed): --sample-limit must be >= 0",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if args.sample is not None and args.sample_limit == 0:
        print(
            "teacher_calibration: FAILED (fail-closed): --sample given with "
            "--sample-limit 0",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    try:
        payload = build_summary(
            args.input,
            sample_path=args.sample,
            sample_limit=args.sample_limit,
            command=command,
        )
    except TeacherCalibrationError as exc:
        print(f"teacher_calibration: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_CONVERT_FAILED

    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    calibrated = payload["calibrated"]
    old = payload["old_conservative"]
    if not args.quiet:
        print(
            "teacher_calibration: decisions={decisions} report_rows={reports} "
            "skipped={skipped} tolerance={tolerance} coverage={coverage} "
            "alive={alive} dead={dead} unknown={unknown} model_mismatch={mismatch} "
            "incomplete={incomplete} moving_alive={moving} idle_alive={idle}".format(
                decisions=payload["source"]["decisions"],
                reports=payload["source"]["report_rows"],
                skipped=payload["source"]["skipped"],
                tolerance=calibrated["tolerance"],
                coverage=calibrated["coverage"],
                alive=calibrated["alive"],
                dead=calibrated["dead"],
                unknown=calibrated["unknown"],
                mismatch=calibrated["model_mismatch"],
                incomplete=calibrated["incomplete"],
                moving=calibrated["moving_alive"],
                idle=calibrated["idle_alive"],
            )
        )
        print(
            "teacher_calibration: old conservative alive={alive} dead={dead} "
            "unknown={unknown} (WP02.3, not rewritten)".format(
                alive=old["alive"], dead=old["dead"], unknown=old["unknown"]
            )
        )
        if args.summary is not None:
            print(f"teacher_calibration: summary -> {args.summary}")
        if payload.get("sample"):
            print(
                "teacher_calibration: sample -> {path} ({rows} rows, sha256={sha})".format(
                    path=payload["sample"]["path"],
                    rows=payload["sample"]["rows"],
                    sha=payload["sample"]["sha256"],
                )
            )
    if payload["source"]["skipped"] > 0:
        examples = payload["counts"]["errors"][:5]
        print(
            "teacher_calibration: FAILED (fail-closed): {skipped} line(s) skipped, "
            "first: {examples}".format(
                skipped=payload["source"]["skipped"], examples=examples
            ),
            file=sys.stderr,
        )
        return EXIT_CONVERT_FAILED
    if int(payload["source"]["decisions"]) == 0:
        print(
            "teacher_calibration: FAILED (fail-closed): no decision row was converted",
            file=sys.stderr,
        )
        return EXIT_CONVERT_FAILED
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
