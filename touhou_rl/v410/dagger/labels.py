"""WP05.2 -- adapt v4.1.0 DAgger shard rows into calibrated ``labels_v410`` rows.

A WP05.0 DAgger shard (``v410-dagger-shard/1``) keeps the *raw* teacher label of
every decision: ``query_status[18]`` written straight from ``verified_mask``,
``verified[]`` with ``died`` / ``frames_advanced`` / ``max_position_error`` /
``duration`` / ``first_action``, ``raw_geo_score[18]``, ``chosen_plan``,
``bomb``, ``frame_event_flags``, and an explicitly *deferred*
``survival_status`` (``null``).  This module is the adapter that turns each such
row into one calibrated label row (``v410-dagger-labels-v410/1``) under the
WP02.4 rule already implemented by
:func:`touhou_rl.v410.teacher_calibration.classify_plan`:

    died = true                                              -> verified_dead
    died = false, max_position_error <= tolerance,
      and frames_advanced >= max(horizon, duration * 2)      -> verified_alive
    anything else                                            -> unknown

``unknown`` is never a negative sample.  A row carries ``negative_mask`` (only
engine-verified deaths) and ``unknown_mask`` separately, and the audit counts
the three channels apart.

What this module refuses to do:

* it does not fabricate a D1 work-row -- every row is tagged
  ``d1_work_row=False`` and keeps the raw teacher fields verbatim next to the
  calibrated ones (the raw row's own sha256 travels with it);
* it does not re-derive the WP02.4 tolerance -- the value is recorded together
  with its provenance, never re-fitted here;
* it does not write a partial shard -- every structural check is fail-closed and
  the output file is only put in place after a full re-read reproduces the
  conversion counts;
* it never trains, never collects and never launches the game.

CLI (``python -m touhou_rl.v410.dagger.labels --shard DIR --out DIR``): exit 0 on
success, 2 when the input is missing, 3 when a row/shard cannot be calibrated
without guessing.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from touhou_rl.v410 import teacher_calibration as tc
from touhou_rl.v410 import teacher_labels as tl
from touhou_rl.v410.protocol import (
    ACTION_HISTORY,
    DECISION_FRAMES,
    FRAME_STACK,
    HUD_SHAPE,
    N_MOVE_FOCUS,
    PLAY_SHAPE,
    canonical_json,
)

__all__ = [
    "AUDIT_SCHEMA",
    "DaggerLabelError",
    "LABELS_FILE",
    "LABELS_SCHEMA",
    "RAW_LABEL_SCHEMA",
    "SHARD_SCHEMA",
    "SUMMARY_FILE",
    "SUMMARY_SCHEMA",
    "audit_payload",
    "convert_dagger_row",
    "convert_shard",
    "main",
]

# ---------------------------------------------------------------------------
# schema tags / paths
# ---------------------------------------------------------------------------

#: Schema tag of one calibrated ``labels_v410`` row written by this adapter.
LABELS_SCHEMA = "v410-dagger-labels-v410/1"
#: Schema tag of the summary :func:`convert_shard` writes next to the labels.
SUMMARY_SCHEMA = "v410-dagger-labels-v410-summary/1"
#: Schema tag of the audit payload derived from that summary.
AUDIT_SCHEMA = "v410-dagger-labels-audit/1"
#: The shard schema this adapter reads (WP05.0).
SHARD_SCHEMA = "v410-dagger-shard/1"
#: The raw per-decision label schema this adapter reads (WP05.0).
RAW_LABEL_SCHEMA = "v410-dagger-label/1"

#: File name of the calibrated labels inside ``--out``.
LABELS_FILE = "labels_v410.jsonl"
#: File name of the conversion summary inside ``--out``.
SUMMARY_FILE = "labels_v410.summary.json"

# ---------------------------------------------------------------------------
# rule constants (WP02.4 is the authority; nothing is re-fitted here)
# ---------------------------------------------------------------------------

#: WP02.4's data-derived model-match tolerance, in px.  ``classify_plan`` was
#: bootstrapped with exactly this value (``MODEL_MATCH_TOLERANCE``).
DEFAULT_TOLERANCE = 8.0
#: The reference teacher horizon; a DAgger row itself carries no horizon.
DEFAULT_HORIZON = 32
#: ``touhou_rl.v410.protocol.DECISION_FRAMES``; a DAgger shard rejects any other.
N_CAND = N_MOVE_FOCUS
#: Vocabulary re-used from WP02.3/WP02.4 so the three contracts cannot drift.
SURVIVAL_STATUSES: tuple[str, ...] = tl.SURVIVAL_STATUSES
QUERY_STATUSES: tuple[str, ...] = tl.QUERY_STATUSES

_ALIVE = SURVIVAL_STATUSES[0]
_DEAD = SURVIVAL_STATUSES[1]
_UNKNOWN = SURVIVAL_STATUSES[2]

REASON_MODEL_MISMATCH = tc.REASON_MODEL_MISMATCH
REASON_INCOMPLETE = tc.REASON_INCOMPLETE
#: Only produced when the shard does not state a horizon (fail-closed downgrade).
REASON_HORIZON_MISSING = "horizon_missing"

#: Where a row's horizon came from.
HORIZON_SOURCE_SHARD = "shard.json:teacher.horizon"
HORIZON_SOURCE_ARGUMENT = "argument"
HORIZON_SOURCE_DEFAULT = "default (shard states no teacher.horizon)"

#: The rule, verbatim, quoted in every label row and in the summary.
LABEL_RULE = (
    "WP02.4 calibrated rule: died=true -> verified_dead; died=false AND "
    "max_position_error <= tolerance AND frames_advanced >= max(horizon, "
    "duration*decision_frames) -> verified_alive; everything else -> unknown"
)

#: The negative-sample contract, verbatim.
NEGATIVE_MASK_RULE = (
    "negative_mask is the set of candidates whose verified plan the engine "
    "verified as dead; an unknown candidate is never a negative sample"
)

#: ``survival_status`` provenance written into every converted row.
SURVIVAL_STATUS_SOURCE = (
    "calibrated by touhou_rl.v410.dagger.labels with "
    "touhou_rl.v410.teacher_calibration.classify_plan (WP02.4 rule); the raw "
    "DAgger row defers survival and never supplies it"
)

#: ``query_status`` provenance written into every converted row.
QUERY_STATUS_SOURCE = (
    "carried verbatim from the DAgger row (written from verified_mask); "
    "cross-checked against verified_mask and against verified[].first_action"
)

#: Raw row keys the adapter replaces with its own calibrated values.
_OVERRIDDEN_KEYS = frozenset(
    {"schema", "survival_status", "survival_status_source", "query_status_source"}
)

#: Rows keep at most this many error records.
MAX_RECORDED_ERRORS = 20

EXIT_OK = 0
EXIT_INPUT_MISSING = 2
EXIT_CONVERT_FAILED = 3

#: The three observation planes and the per-row shape each must have
#: (channel/stack dimension included, exactly as ``shard.json.obs.shapes`` states).
OBS_PLANES: tuple[tuple[str, tuple[int, ...]], ...] = (
    ("play96x112", (FRAME_STACK, *PLAY_SHAPE)),
    ("hud", (1, *HUD_SHAPE)),
    ("act_hist", (ACTION_HISTORY, N_CAND)),
)

if tl.N_CAND != N_CAND:  # pragma: no cover - a contract drift guard
    raise RuntimeError(
        f"teacher_labels.N_CAND={tl.N_CAND} != protocol.N_MOVE_FOCUS={N_CAND}"
    )


class DaggerLabelError(ValueError):
    """A DAgger row / shard cannot be calibrated without guessing."""


# ---------------------------------------------------------------------------
# field readers (fail-closed: no coercion, no invented defaults)
# ---------------------------------------------------------------------------


def _int_field(
    value: Any,
    name: str,
    *,
    allow_none: bool = False,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int | None:
    """Return ``value`` as an ``int``, or raise.  ``bool`` is never an int here."""
    if value is None:
        if allow_none:
            return None
        raise DaggerLabelError(f"{name}: required int, got null")
    if isinstance(value, bool) or not isinstance(value, int):
        raise DaggerLabelError(
            f"{name}: expected int, got {type(value).__name__} ({value!r})"
        )
    if minimum is not None and value < minimum:
        raise DaggerLabelError(f"{name}: expected int >= {minimum}, got {value}")
    if maximum is not None and value > maximum:
        raise DaggerLabelError(f"{name}: expected int <= {maximum}, got {value}")
    return value


def _bool_field(value: Any, name: str, *, allow_none: bool = False) -> bool | None:
    if value is None:
        if allow_none:
            return None
        raise DaggerLabelError(f"{name}: required bool, got null")
    if not isinstance(value, bool):
        raise DaggerLabelError(
            f"{name}: expected bool, got {type(value).__name__} ({value!r})"
        )
    return value


def _float_field(value: Any, name: str, *, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise DaggerLabelError(f"{name}: required number, got null")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise DaggerLabelError(
            f"{name}: expected number, got {type(value).__name__} ({value!r})"
        )
    number = float(value)
    if not math.isfinite(number):
        raise DaggerLabelError(f"{name}: expected a finite number, got {value!r}")
    return number


def _mapping_field(
    value: Any, name: str, *, allow_none: bool = False
) -> dict[str, Any] | None:
    if value is None:
        if allow_none:
            return None
        raise DaggerLabelError(f"{name}: required object, got null")
    if not isinstance(value, Mapping):
        raise DaggerLabelError(
            f"{name}: expected an object, got {type(value).__name__} ({value!r})"
        )
    return dict(value)


def _bool_list(value: Any, name: str, length: int) -> list[bool]:
    if not isinstance(value, list):
        raise DaggerLabelError(
            f"{name}: expected a list of {length} bools, got {type(value).__name__}"
        )
    if len(value) != length:
        raise DaggerLabelError(
            f"{name}: expected {length} entries, got {len(value)}"
        )
    flags: list[bool] = []
    for index, item in enumerate(value):
        if not isinstance(item, bool):
            raise DaggerLabelError(
                f"{name}[{index}]: expected bool, got {type(item).__name__} ({item!r})"
            )
        flags.append(item)
    return flags


def _status_list(
    value: Any, name: str, length: int, allowed: Sequence[str]
) -> list[str]:
    if not isinstance(value, list):
        raise DaggerLabelError(
            f"{name}: expected a list of {length} strings, got {type(value).__name__}"
        )
    if len(value) != length:
        raise DaggerLabelError(
            f"{name}: expected {length} entries, got {len(value)}"
        )
    statuses: list[str] = []
    for index, item in enumerate(value):
        if item not in allowed:
            raise DaggerLabelError(
                f"{name}[{index}]: {item!r} is not one of {tuple(allowed)}"
            )
        statuses.append(str(item))
    return statuses


def _number_list(value: Any, name: str, length: int) -> list[float]:
    if not isinstance(value, list):
        raise DaggerLabelError(
            f"{name}: expected a list of {length} numbers, got {type(value).__name__}"
        )
    if len(value) != length:
        raise DaggerLabelError(
            f"{name}: expected {length} entries, got {len(value)}"
        )
    numbers: list[float] = []
    for index, item in enumerate(value):
        number = _float_field(item, f"{name}[{index}]")
        assert number is not None
        numbers.append(number)
    return numbers


def _validate_tolerance(value: Any) -> float:
    tolerance = _float_field(value, "tolerance")
    assert tolerance is not None
    if tolerance <= 0.0:
        raise DaggerLabelError(
            f"tolerance: expected a finite number > 0, got {tolerance!r}"
        )
    return tolerance


def _canonical_sha256(payload: Any, name: str) -> str:
    try:
        text = canonical_json(payload)
    except (TypeError, ValueError) as exc:  # NaN / non-serialisable raw row
        raise DaggerLabelError(f"{name}: row cannot be canonicalised ({exc})") from exc
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iso_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ---------------------------------------------------------------------------
# row conversion
# ---------------------------------------------------------------------------


def _plan_label(
    entry: Any,
    index: int,
    *,
    mask: Sequence[bool],
    tolerance: float,
    horizon: int,
    source_horizon: str,
    horizon_missing: bool,
) -> dict[str, Any]:
    """One calibrated ``verified`` plan (raw fields stay verbatim)."""
    if not isinstance(entry, Mapping):
        raise DaggerLabelError(
            f"verified[{index}]: expected an object, got {type(entry).__name__}"
        )
    plan = dict(entry)
    action = _int_field(
        plan.get("first_action"),
        f"verified[{index}].first_action",
        minimum=0,
        maximum=N_CAND - 1,
    )
    assert action is not None
    if not mask[action]:
        raise DaggerLabelError(
            f"verified[{index}].first_action={action}: candidate {action} is not "
            f"queried (verified_mask[{action}] is false), so the plan cannot be "
            "attached to it"
        )
    try:
        verdict = tc.classify_plan(
            plan,
            tolerance=tolerance,
            decision_frames=DECISION_FRAMES,
            horizon=horizon,
        )
    except tc.TeacherCalibrationError as exc:
        raise DaggerLabelError(f"verified[{index}]: {exc}") from exc

    status = str(verdict["survival_status"])
    reason = str(verdict["survival_reason"])
    detail = str(verdict["survival_detail"])
    if horizon_missing and status == _ALIVE:
        # Fail-closed: without the shard's horizon the full-horizon condition
        # cannot be checked, so a non-dead plan is never called alive.
        status = _UNKNOWN
        reason = REASON_HORIZON_MISSING
        detail = "horizon_missing"

    plan.update(
        {
            "plan_index": index,
            "survival_status": status,
            "survival_reason": reason,
            "survival_detail": detail,
            "model_match": verdict["model_match"],
            "model_match_tolerance": verdict["model_match_tolerance"],
            "max_position_error": verdict["max_position_error"],
            "died": verdict["died"],
            "frames_advanced": verdict["frames_advanced"],
            "duration": verdict["duration"],
            "required_frames": verdict["required_frames"],
            "decision_frames": verdict["decision_frames"],
            "horizon": verdict["horizon"],
            "horizon_source": source_horizon,
        }
    )
    return plan


def _convert_row(
    row: Mapping[str, Any],
    *,
    tolerance: float,
    horizon: int,
    source_horizon: str,
    horizon_missing: bool,
) -> dict[str, Any]:
    """The shared converter behind :func:`convert_dagger_row`.

    ``source_horizon`` / ``horizon_missing`` describe where the shard-level
    horizon came from; :func:`convert_dagger_row` passes the argument values.
    """
    if not isinstance(row, Mapping):
        raise DaggerLabelError(
            f"row: expected an object, got {type(row).__name__}"
        )
    schema = row.get("schema")
    if schema != RAW_LABEL_SCHEMA:
        raise DaggerLabelError(
            f"row.schema: expected {RAW_LABEL_SCHEMA!r} (a WP05.0 DAgger label "
            f"row), got {schema!r}"
        )
    decision = _int_field(row.get("decision"), "decision", minimum=0)
    frame = _int_field(row.get("frame"), "frame", minimum=0)
    obs_row = _int_field(row.get("obs_row"), "obs_row", minimum=0)
    assert decision is not None and frame is not None and obs_row is not None

    query_status = _status_list(
        row.get("query_status"), "query_status", N_CAND, QUERY_STATUSES
    )
    mask = _bool_list(row.get("verified_mask"), "verified_mask", N_CAND)
    mask_count = _int_field(
        row.get("verified_mask_count"), "verified_mask_count", minimum=0
    )
    assert mask_count is not None
    if mask_count != sum(1 for flag in mask if flag):
        raise DaggerLabelError(
            "verified_mask_count: "
            f"{mask_count} does not match verified_mask ({sum(1 for flag in mask if flag)})"
        )
    for action in range(N_CAND):
        queried = query_status[action] == QUERY_STATUSES[0]
        if queried != mask[action]:
            raise DaggerLabelError(
                f"query_status/verified_mask: candidate {action} is "
                f"{query_status[action]!r} but verified_mask[{action}]="
                f"{mask[action]!r}; a DAgger row writes query_status directly "
                "from verified_mask"
            )
    geo_scores = _number_list(row.get("raw_geo_score"), "raw_geo_score", N_CAND)

    entries = row.get("verified")
    if not isinstance(entries, list):
        raise DaggerLabelError(
            f"verified: expected a list of verified plans, got {type(entries).__name__}"
        )
    verified_count = _int_field(
        row.get("verified_count"), "verified_count", minimum=0
    )
    assert verified_count is not None
    if verified_count != len(entries):
        raise DaggerLabelError(
            f"verified_count: {verified_count} does not match verified ({len(entries)})"
        )

    plans = [
        _plan_label(
            entry,
            index,
            mask=mask,
            tolerance=tolerance,
            horizon=horizon,
            source_horizon=source_horizon,
            horizon_missing=horizon_missing,
        )
        for index, entry in enumerate(entries)
    ]

    statuses = [str(plan["survival_status"]) for plan in plans]
    for status in statuses:
        if status not in SURVIVAL_STATUSES:  # pragma: no cover - guarded above
            raise DaggerLabelError(
                f"survival_status: {status!r} is not one of {SURVIVAL_STATUSES}"
            )
    survival_counts = {
        _ALIVE: statuses.count(_ALIVE),
        _DEAD: statuses.count(_DEAD),
        _UNKNOWN: statuses.count(_UNKNOWN),
    }
    reason_counts: dict[str, int] = {reason: 0 for reason in tc.SURVIVAL_REASONS}
    reason_counts[REASON_HORIZON_MISSING] = 0
    for plan in plans:
        reason = str(plan["survival_reason"])
        reason_counts[reason] = reason_counts.get(reason, 0) + 1

    alive_mask = [False] * N_CAND
    dead_mask = [False] * N_CAND
    for plan in plans:
        action = int(plan["first_action"])
        if plan["survival_status"] == _ALIVE:
            if dead_mask[action]:
                raise DaggerLabelError(
                    f"verified: candidate {action} has both an alive and a dead "
                    "plan; the decision's survival channel is contradictory"
                )
            alive_mask[action] = True
        elif plan["survival_status"] == _DEAD:
            if alive_mask[action]:
                raise DaggerLabelError(
                    f"verified: candidate {action} has both an alive and a dead "
                    "plan; the decision's survival channel is contradictory"
                )
            dead_mask[action] = True
    unknown_mask = [
        not (alive_mask[action] or dead_mask[action]) for action in range(N_CAND)
    ]
    if any(alive_mask[action] and dead_mask[action] for action in range(N_CAND)):
        raise DaggerLabelError(  # pragma: no cover - defended above
            "alive_mask/dead_mask: a candidate cannot be both alive and dead"
        )
    negative_mask = list(dead_mask)
    positive_mask = list(alive_mask)

    if _DEAD in statuses:
        decision_class = "dead"
    elif _ALIVE in statuses:
        decision_class = "alive"
    else:
        decision_class = "unknown"

    raw_survival = row.get("survival_status")
    if raw_survival is not None:
        if not isinstance(raw_survival, list) or len(raw_survival) != len(plans):
            raise DaggerLabelError(
                "survival_status: a DAgger row must defer survival (null) or "
                f"list {len(plans)} per-plan value(s), got {raw_survival!r}"
            )
        for index, value in enumerate(raw_survival):
            if value not in SURVIVAL_STATUSES:
                raise DaggerLabelError(
                    f"survival_status[{index}]: {value!r} is not one of "
                    f"{SURVIVAL_STATUSES}"
                )
            if value != _UNKNOWN and value != statuses[index]:
                raise DaggerLabelError(
                    f"survival_status[{index}]: raw {value!r} contradicts the "
                    f"calibrated {statuses[index]!r}"
                )

    plan_actions = sorted({int(plan["first_action"]) for plan in plans})
    queried_actions = [action for action in range(N_CAND) if mask[action]]
    query_status_matches_plan_actions = plan_actions == queried_actions

    chosen_plan = _mapping_field(
        row.get("chosen_plan"), "chosen_plan", allow_none=True
    )
    chosen = _int_field(
        row.get("chosen"), "chosen", allow_none=True, minimum=0, maximum=N_CAND - 1
    )
    chosen_plan_matches_chosen: bool | None = None
    chosen_plan_first_action: int | None = None
    if chosen_plan is not None and "first_action" in chosen_plan:
        chosen_plan_first_action = _int_field(
            chosen_plan.get("first_action"),
            "chosen_plan.first_action",
            minimum=0,
            maximum=N_CAND - 1,
        )
        if chosen is not None:
            chosen_plan_matches_chosen = chosen_plan_first_action == chosen
    bomb = _int_field(row.get("bomb"), "bomb", allow_none=True, minimum=0)
    bomb_death_available = _bool_field(
        row.get("bomb_death_available"), "bomb_death_available", allow_none=True
    )
    frame_event_flags = _int_field(
        row.get("frame_event_flags"), "frame_event_flags", allow_none=True, minimum=0
    )
    margin = _float_field(row.get("margin"), "margin", allow_none=True)

    injected = _bool_field(row.get("injected"), "injected")
    assert injected is not None
    teacher_available = _bool_field(
        row.get("teacher_available"), "teacher_available", allow_none=True
    )
    student_cand = _int_field(
        row.get("student_cand"), "student_cand", minimum=0, maximum=N_CAND - 1
    )
    teacher_cand = _int_field(
        row.get("teacher_cand"),
        "teacher_cand",
        allow_none=True,
        minimum=0,
        maximum=N_CAND - 1,
    )
    executed_cand = _int_field(
        row.get("executed_cand"), "executed_cand", minimum=0, maximum=N_CAND - 1
    )
    executed_bomb = _int_field(
        row.get("executed_bomb"), "executed_bomb", allow_none=True, minimum=0
    )
    draw = _float_field(row.get("draw"), "draw")
    assert draw is not None and student_cand is not None and executed_cand is not None
    if not 0.0 <= draw <= 1.0:
        raise DaggerLabelError(f"draw: expected 0 <= draw <= 1, got {draw!r}")
    agreement = _bool_field(row.get("agreement"), "agreement", allow_none=True)
    if injected:
        if teacher_cand is None:
            raise DaggerLabelError(
                "teacher_cand: an injected decision must record the teacher candidate"
            )
        if executed_cand != teacher_cand:
            raise DaggerLabelError(
                "executed_cand: an injected decision must execute the teacher "
                f"candidate ({teacher_cand}), got {executed_cand}"
            )
    elif executed_cand != student_cand:
        raise DaggerLabelError(
            "executed_cand: a non-injected decision must execute the student "
            f"candidate ({student_cand}), got {executed_cand}"
        )

    label: dict[str, Any] = {
        key: value for key, value in row.items() if key not in _OVERRIDDEN_KEYS
    }
    label.update(
        {
            "schema": LABELS_SCHEMA,
            "base_schema": RAW_LABEL_SCHEMA,
            "kind": "dagger-label",
            "decision": decision,
            "frame": frame,
            "obs_row": obs_row,
            "query_status": list(query_status),
            "query_status_source": QUERY_STATUS_SOURCE,
            "query_verified_actions": queried_actions,
            "query_status_matches_plan_actions": query_status_matches_plan_actions,
            "verified_mask": list(mask),
            "verified_mask_means": "verification_ran_not_survival",
            "verified_mask_count": mask_count,
            "raw_geo_score": list(geo_scores),
            "verified": plans,
            "verified_count": len(plans),
            "survival_status": list(statuses),
            "survival_status_source": SURVIVAL_STATUS_SOURCE,
            "survival_counts": dict(survival_counts),
            "survival_reasons": dict(reason_counts),
            "survival_details": [str(plan["survival_detail"]) for plan in plans],
            "decision_survival_class": decision_class,
            "alive_mask": alive_mask,
            "dead_mask": dead_mask,
            "unknown_mask": unknown_mask,
            "positive_mask": positive_mask,
            "negative_mask": negative_mask,
            "negative_mask_rule": NEGATIVE_MASK_RULE,
            "label_rule": LABEL_RULE,
            "calibration": {
                "tolerance": float(tolerance),
                "rule": LABEL_RULE,
                "wp024_rule": tc.MODEL_MATCH_RULE,
                "coverage_target": tc.COVERAGE_TARGET,
                "error_grid": [float(value) for value in tc.ERROR_GRID],
                "cap": float(tc.ERROR_GRID_CAP),
                "decision_frames": DECISION_FRAMES,
                "horizon": int(horizon),
                "horizon_source": source_horizon,
                "survival_reasons": list(tc.SURVIVAL_REASONS),
            },
            "model_match_tolerance": float(tolerance),
            "horizon": int(horizon),
            "horizon_source": source_horizon,
            "horizon_missing": bool(horizon_missing),
            "decision_frames": DECISION_FRAMES,
            "chosen_plan": chosen_plan,
            "chosen_plan_first_action": chosen_plan_first_action,
            "chosen_plan_matches_chosen": chosen_plan_matches_chosen,
            "bomb": bomb,
            "bomb_death_available": bomb_death_available,
            "frame_event_flags": frame_event_flags,
            "margin": margin,
            "injected": injected,
            "teacher_available": teacher_available,
            "student_cand": student_cand,
            "teacher_cand": teacher_cand,
            "executed_cand": executed_cand,
            "executed_bomb": executed_bomb,
            "draw": draw,
            "agreement": agreement,
            "raw_row_sha256": _canonical_sha256(dict(row), "row"),
            # Never pretend this is a D1 work-row: DAgger rows have no D1
            # model_match channel, so the channel is calibrated, not duplicated.
            "d1_work_row": False,
            "work_row_schema": None,
            "provenance": {
                "adapter": "touhou_rl.v410.dagger.labels",
                "raw_schema": RAW_LABEL_SCHEMA,
                "raw_survival_status": raw_survival,
                "raw_survival_status_source": row.get("survival_status_source"),
                "raw_query_status_source": row.get("query_status_source"),
                "d1_work_row": False,
                "note": (
                    "a DAgger row has no D1 model_match channel; survival_status "
                    "here is calibrated from died / frames_advanced / "
                    "max_position_error and is not a D1 work-row field"
                ),
            },
        }
    )
    return label


def convert_dagger_row(
    row: Mapping[str, Any],
    *,
    tolerance: float = DEFAULT_TOLERANCE,
    horizon: int = DEFAULT_HORIZON,
) -> dict[str, Any]:
    """Turn one raw DAgger label row into one calibrated ``labels_v410`` row.

    ``tolerance`` is WP02.4's model-match tolerance in px (default
    :data:`DEFAULT_TOLERANCE`); ``horizon`` is the teacher horizon the freshness
    condition is checked against.  Every structural violation raises
    :class:`DaggerLabelError` -- nothing is coerced and nothing is invented.

    The row this returns keeps the whole raw row verbatim (``raw_row_sha256``
    pins it), adds the per-plan calibrated verdicts under ``verified``, the
    per-plan ``survival_status`` / reasons, the candidate masks, and tags itself
    ``d1_work_row=False``.  ``unknown`` lands in ``unknown_mask`` only; it is
    never part of ``negative_mask``.
    """
    tol = _validate_tolerance(tolerance)
    bound = _int_field(horizon, "horizon", minimum=1)
    assert bound is not None
    return _convert_row(
        row,
        tolerance=tol,
        horizon=bound,
        source_horizon=HORIZON_SOURCE_ARGUMENT,
        horizon_missing=False,
    )


# ---------------------------------------------------------------------------
# shard loading / validation
# ---------------------------------------------------------------------------


def _read_json_object(path: Path, name: str) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise DaggerLabelError(f"{name}: cannot read {path} ({exc})") from exc
    except json.JSONDecodeError as exc:
        raise DaggerLabelError(f"{name}: invalid JSON in {path} ({exc})") from exc
    if not isinstance(payload, Mapping):
        raise DaggerLabelError(
            f"{name}: expected a JSON object, got {type(payload).__name__}"
        )
    return dict(payload)


def _load_source(shard_dir: str | Path, *, verify_sha: bool) -> dict[str, Any]:
    """Read and validate ``shard.json`` + the observation planes of one shard."""
    root = Path(shard_dir)
    if not root.is_dir():
        raise DaggerLabelError(f"shard: directory not found: {root}")
    shard_path = root / "shard.json"
    labels_path = root / "labels.jsonl"
    for path in (shard_path, labels_path):
        if not path.is_file():
            raise DaggerLabelError(f"shard: required file not found: {path}")

    shard = _read_json_object(shard_path, "shard.json")
    if shard.get("schema") != SHARD_SCHEMA:
        raise DaggerLabelError(
            f"shard.json: schema expected {SHARD_SCHEMA!r}, got {shard.get('schema')!r}"
        )
    if shard.get("complete") is not True:
        raise DaggerLabelError(
            "shard.json: complete is not true; an incomplete shard cannot be "
            "relabelled wholesale"
        )
    decisions = _int_field(shard.get("decisions"), "shard.decisions", minimum=1)
    assert decisions is not None

    alignment = shard.get("alignment")
    if isinstance(alignment, Mapping):
        mismatched = alignment.get("checkpoints_mismatched")
        if mismatched not in (None, 0):
            raise DaggerLabelError(
                "shard.json: alignment.checkpoints_mismatched is "
                f"{mismatched!r}; env/shadow disagree, the labels cannot be trusted"
            )
        if alignment.get("all_equal") is False:
            raise DaggerLabelError(
                "shard.json: alignment.all_equal is false; env/shadow disagree"
            )

    teacher = shard.get("teacher")
    teacher = dict(teacher) if isinstance(teacher, Mapping) else {}
    teacher_horizon = _int_field(
        teacher.get("horizon"), "shard.teacher.horizon", allow_none=True, minimum=1
    )
    declared_dt = teacher.get("decision_frames")
    if declared_dt is not None:
        value = _int_field(
            declared_dt, "shard.teacher.decision_frames", minimum=1
        )
        if value != DECISION_FRAMES:
            raise DaggerLabelError(
                "shard.teacher.decision_frames: expected "
                f"{DECISION_FRAMES}, got {value}"
            )
    declared_fpd = shard.get("frames_per_decision")
    if declared_fpd is not None:
        value = _int_field(declared_fpd, "shard.frames_per_decision", minimum=1)
        if value != DECISION_FRAMES:
            raise DaggerLabelError(
                f"shard.frames_per_decision: expected {DECISION_FRAMES}, got {value}"
            )

    obs = shard.get("obs")
    obs = dict(obs) if isinstance(obs, Mapping) else {}
    declared_shapes = obs.get("shapes")
    declared_shapes = dict(declared_shapes) if isinstance(declared_shapes, Mapping) else {}
    declared_files = obs.get("files")
    declared_files = dict(declared_files) if isinstance(declared_files, Mapping) else {}
    declared_dtype = obs.get("dtype")

    obs_dir = root / "obs"
    obs_files: dict[str, dict[str, Any]] = {}
    obs_rows: int | None = None
    act_hist_binary = True
    for name, per_shape in OBS_PLANES:
        path = obs_dir / f"{name}.npy"
        if not path.is_file():
            raise DaggerLabelError(f"obs: required plane not found: {path}")
        try:
            array = np.load(path, mmap_mode="r")
        except (OSError, ValueError) as exc:
            raise DaggerLabelError(f"obs/{name}.npy: cannot be loaded ({exc})") from exc
        try:
            if array.dtype != np.uint8:
                raise DaggerLabelError(
                    f"obs/{name}.npy: dtype expected uint8, got {array.dtype}"
                )
            if tuple(array.shape[1:]) != per_shape:
                raise DaggerLabelError(
                    f"obs/{name}.npy: per-row shape expected {per_shape}, got "
                    f"{tuple(array.shape[1:])}"
                )
            if int(array.shape[0]) != int(decisions):
                raise DaggerLabelError(
                    f"obs/{name}.npy: {int(array.shape[0])} row(s) but shard.json "
                    f"declares {int(decisions)} decision(s)"
                )
            declared = declared_shapes.get(name)
            if declared is not None and tuple(declared) != per_shape:
                raise DaggerLabelError(
                    f"shard.obs.shapes.{name}: expected {per_shape}, got {tuple(declared)}"
                )
            if declared_dtype is not None and str(declared_dtype) != "uint8":
                raise DaggerLabelError(
                    f"shard.obs.dtype: expected 'uint8', got {declared_dtype!r}"
                )
            entry = declared_files.get(name)
            entry = dict(entry) if isinstance(entry, Mapping) else {}
            declared_row_shape = entry.get("shape")
            if declared_row_shape is not None and tuple(declared_row_shape) != tuple(
                array.shape
            ):
                raise DaggerLabelError(
                    f"shard.obs.files.{name}.shape: expected {tuple(array.shape)}, "
                    f"got {tuple(declared_row_shape)}"
                )
            if name == "act_hist":
                values = np.unique(np.asarray(array))
                act_hist_binary = bool(np.all((values == 0) | (values == 1)))
                if not act_hist_binary:
                    raise DaggerLabelError(
                        "obs/act_hist.npy: expected a one-hot history (0/1), got "
                        f"values {values.tolist()[:8]}"
                    )
            sha_verified = False
            declared_sha = entry.get("sha256")
            if declared_sha is not None:
                if not isinstance(declared_sha, str) or len(declared_sha) != 64:
                    raise DaggerLabelError(
                        f"shard.obs.files.{name}.sha256: expected a 64-char hex "
                        f"string, got {declared_sha!r}"
                    )
                if verify_sha:
                    if _sha256_file(path) != declared_sha:
                        raise DaggerLabelError(
                            f"obs/{name}.npy: sha256 does not match "
                            f"shard.json ({declared_sha})"
                        )
                    sha_verified = True
            obs_files[name] = {
                "path": str(path),
                "shape": [int(value) for value in array.shape],
                "dtype": str(array.dtype),
                "sha256": declared_sha,
                "sha256_verified": sha_verified,
            }
            if obs_rows is None:
                obs_rows = int(array.shape[0])
        finally:
            del array

    labels_block = shard.get("labels")
    labels_block = dict(labels_block) if isinstance(labels_block, Mapping) else {}
    declared_labels_rows = _int_field(
        labels_block.get("rows"), "shard.labels.rows", allow_none=True, minimum=0
    )
    labels_sha = labels_block.get("sha256")
    labels_sha_verified = False
    if labels_sha is not None:
        if not isinstance(labels_sha, str) or len(labels_sha) != 64:
            raise DaggerLabelError(
                f"shard.labels.sha256: expected a 64-char hex string, got {labels_sha!r}"
            )
        if verify_sha:
            if _sha256_file(labels_path) != labels_sha:
                raise DaggerLabelError(
                    f"labels.jsonl: sha256 does not match shard.json ({labels_sha})"
                )
            labels_sha_verified = True

    if obs_rows is not None and int(obs_rows) != int(decisions):
        raise DaggerLabelError(  # pragma: no cover - guarded per plane above
            f"obs: {obs_rows} row(s) but shard.json declares {decisions} decision(s)"
        )

    return {
        "shard_dir": str(root),
        "shard_path": shard_path,
        "labels_path": labels_path,
        "shard": shard.get("shard"),
        "seed": shard.get("seed"),
        "stage": shard.get("stage"),
        "difficulty": shard.get("difficulty"),
        "rng_seed": shard.get("rng_seed"),
        "beta": shard.get("beta"),
        "frames": shard.get("frames"),
        "decisions": int(decisions),
        "obs_rows": int(obs_rows if obs_rows is not None else decisions),
        "obs_files": obs_files,
        "obs_sha_verified": bool(
            verify_sha and all(item["sha256_verified"] for item in obs_files.values())
        ),
        "labels_sha256": labels_sha,
        "labels_sha_verified": labels_sha_verified,
        "labels_rows_declared": declared_labels_rows,
        "teacher_horizon": teacher_horizon,
        "teacher": teacher,
        "checkpoint": shard.get("checkpoint"),
        "engine": shard.get("engine"),
    }


def _iter_lines(path: Path) -> Iterable[str]:
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            yield line


# ---------------------------------------------------------------------------
# counts / checks
# ---------------------------------------------------------------------------


def _empty_counts() -> dict[str, Any]:
    """A fresh accumulator over converted label rows."""
    return {
        "decisions": 0,
        "written": 0,
        "verified_plans_total": 0,
        "alive": 0,
        "dead": 0,
        "unknown": 0,
        "model_mismatch": 0,
        "incomplete": 0,
        "horizon_missing_plans": 0,
        "model_match_true": 0,
        "model_match_false": 0,
        "model_match_missing": 0,
        "died_true_plans": 0,
        "died_false_plans": 0,
        "moving_alive": 0,
        "idle_alive": 0,
        "decision_alive": 0,
        "decision_dead": 0,
        "decision_unknown": 0,
        "rows_with_plan": 0,
        "rows_with_query": 0,
        "query_verified_candidates": 0,
        "query_unknown_candidates": 0,
        "alive_candidates": 0,
        "dead_candidates": 0,
        "unknown_candidates": 0,
        "negative_candidates": 0,
        "injected_decisions": 0,
        "teacher_executed": 0,
        "student_executed": 0,
        "teacher_student_agreement": 0,
        "teacher_student_disagreement": 0,
        "bombs_executed": 0,
        "per_first_action": {
            action: {
                "verified_plans": 0,
                "verified_alive": 0,
                "verified_dead": 0,
                "unknown": 0,
            }
            for action in range(N_CAND)
        },
    }


def _empty_checks(source: Mapping[str, Any]) -> dict[str, Any]:
    """The structural / cross-check ledger of one conversion."""
    return {
        "labels_rows": 0,
        "shard_decisions": int(source["decisions"]),
        "obs_rows": int(source["obs_rows"]),
        "labels_rows_declared": source["labels_rows_declared"],
        "obs_sha256_verified": source["obs_sha_verified"],
        "labels_sha256_verified": source["labels_sha_verified"],
        "decision_aligned": 0,
        "obs_row_aligned": 0,
        "frame_aligned": 0,
        "seed_aligned": 0,
        "shard_name_aligned": 0,
        "stage_aligned": 0,
        "query_status_mask_inverse": 0,
        "query_status_plan_consistent": 0,
        "verified_first_action_in_mask": 0,
        "injection_executed_consistent": 0,
        "agreement_matches_candidates": 0,
        "agreement_mismatched": 0,
        "chosen_plan_present": 0,
        "chosen_plan_matches_chosen": 0,
        "chosen_plan_mismatched": 0,
        "teacher_unavailable_rows": 0,
        "teacher_available_rows": 0,
        "bombs_executed": 0,
        "raw_survival_present": 0,
        "horizon_missing_rows": 0,
    }


def _accumulate(
    counts: dict[str, Any], checks: dict[str, Any], label: Mapping[str, Any]
) -> None:
    """Count one converted label row (plans, masks, query and injection)."""
    counts["decisions"] += 1
    counts["written"] += 1
    checks["labels_rows"] += 1

    if label.get("horizon_missing"):
        checks["horizon_missing_rows"] += 1
    if label.get("provenance", {}).get("raw_survival_status") is not None:
        checks["raw_survival_present"] += 1

    plans = list(label.get("verified") or [])
    statuses = list(label.get("survival_status") or [])
    if len(plans) != len(statuses):
        raise DaggerLabelError(
            f"survival_status: {len(statuses)} verdict(s) for {len(plans)} plan(s)"
        )
    if plans:
        counts["rows_with_plan"] += 1

    query_status = list(label.get("query_status") or [])
    verified_queries = sum(1 for status in query_status if status == QUERY_STATUSES[0])
    if verified_queries:
        counts["rows_with_query"] += 1
    counts["query_verified_candidates"] += verified_queries
    counts["query_unknown_candidates"] += len(query_status) - verified_queries
    checks["query_status_mask_inverse"] += 1  # fatal in the row converter
    if label.get("query_status_matches_plan_actions") is True:
        checks["query_status_plan_consistent"] += 1

    if label.get("injected"):
        counts["injected_decisions"] += 1
        counts["teacher_executed"] += 1
        if int(label["executed_cand"]) == int(label["teacher_cand"]):
            checks["injection_executed_consistent"] += 1
    else:
        counts["student_executed"] += 1
        if int(label["executed_cand"]) == int(label["student_cand"]):
            checks["injection_executed_consistent"] += 1

    teacher_cand = label.get("teacher_cand")
    if teacher_cand is None:
        checks["teacher_unavailable_rows"] += 1
    else:
        checks["teacher_available_rows"] += 1
        same = int(label["student_cand"]) == int(teacher_cand)
        if same:
            counts["teacher_student_agreement"] += 1
        else:
            counts["teacher_student_disagreement"] += 1
        agreement = label.get("agreement")
        if agreement is not None:
            if agreement is same:
                checks["agreement_matches_candidates"] += 1
            else:
                checks["agreement_mismatched"] += 1

    if label.get("chosen_plan") is not None:
        checks["chosen_plan_present"] += 1
    match = label.get("chosen_plan_matches_chosen")
    if match is True:
        checks["chosen_plan_matches_chosen"] += 1
    elif match is False:
        checks["chosen_plan_mismatched"] += 1

    if label.get("executed_bomb"):
        counts["bombs_executed"] += 1
        checks["bombs_executed"] += 1

    for index, plan in enumerate(plans):
        counts["verified_plans_total"] += 1
        action = _int_field(
            plan.get("first_action"), f"verified[{index}].first_action", minimum=0
        )
        assert action is not None
        bucket = counts["per_first_action"][action]
        bucket["verified_plans"] += 1
        status = str(plan.get("survival_status"))
        reason = str(plan.get("survival_reason"))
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
            if reason == REASON_MODEL_MISMATCH:
                counts["model_mismatch"] += 1
            elif reason == REASON_INCOMPLETE:
                counts["incomplete"] += 1
            elif reason == REASON_HORIZON_MISSING:
                counts["horizon_missing_plans"] += 1
            else:
                raise DaggerLabelError(
                    f"verified[{index}].survival_reason: an unknown plan must be "
                    f"{REASON_MODEL_MISMATCH!r}, {REASON_INCOMPLETE!r} or "
                    f"{REASON_HORIZON_MISSING!r}, got {reason!r}"
                )
        else:
            raise DaggerLabelError(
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
            raise DaggerLabelError(
                f"verified[{index}].model_match: expected bool or null, got {match!r}"
            )
        died = plan.get("died")
        if died is True:
            counts["died_true_plans"] += 1
        elif died is False:
            counts["died_false_plans"] += 1
        else:
            raise DaggerLabelError(
                f"verified[{index}].died: expected bool, got {died!r}"
            )

    choice = label.get("decision_survival_class")
    if choice == "alive":
        counts["decision_alive"] += 1
    elif choice == "dead":
        counts["decision_dead"] += 1
    elif choice == "unknown":
        counts["decision_unknown"] += 1
    else:  # pragma: no cover - produced by the row converter
        raise DaggerLabelError(
            f"decision_survival_class: {choice!r} is not alive/dead/unknown"
        )

    mask = label.get("verified_mask") or []
    for plan in plans:
        action = int(plan["first_action"])
        if action < len(mask) and mask[action]:
            checks["verified_first_action_in_mask"] += 1
        else:  # pragma: no cover - fatal in the row converter
            raise DaggerLabelError(
                f"verified[{plan.get('plan_index')}].first_action={action} is "
                "outside verified_mask"
            )

    counts["alive_candidates"] += sum(1 for flag in label.get("alive_mask") or [] if flag)
    counts["dead_candidates"] += sum(1 for flag in label.get("dead_mask") or [] if flag)
    counts["negative_candidates"] += sum(
        1 for flag in label.get("negative_mask") or [] if flag
    )
    counts["unknown_candidates"] += sum(
        1 for flag in label.get("unknown_mask") or [] if flag
    )


def _check_alignment(
    label: Mapping[str, Any],
    *,
    line_no: int,
    index: int,
    source: Mapping[str, Any],
    checks: dict[str, Any],
) -> None:
    """Fail-closed alignment between a label row, its line and the shard."""
    decision = int(label["decision"])
    if decision != index:
        raise DaggerLabelError(
            f"labels.jsonl line {line_no}: decision {decision} but the row is the "
            f"{index}th decision"
        )
    checks["decision_aligned"] += 1
    obs_row = int(label["obs_row"])
    if obs_row != index:
        raise DaggerLabelError(
            f"labels.jsonl line {line_no}: obs_row {obs_row} but the row is the "
            f"{index}th decision"
        )
    checks["obs_row_aligned"] += 1
    if int(label["frame"]) != index * DECISION_FRAMES:
        raise DaggerLabelError(
            f"labels.jsonl line {line_no}: frame {label['frame']} is not decision "
            f"{index} x {DECISION_FRAMES} frames"
        )
    checks["frame_aligned"] += 1

    if source["seed"] is not None and label.get("seed") != source["seed"]:
        raise DaggerLabelError(
            f"labels.jsonl line {line_no}: seed {label.get('seed')!r} but shard.json "
            f"declares {source['seed']!r}"
        )
    checks["seed_aligned"] += 1
    if source["shard"] is not None and label.get("shard") != source["shard"]:
        raise DaggerLabelError(
            f"labels.jsonl line {line_no}: shard {label.get('shard')!r} but "
            f"shard.json declares {source['shard']!r}"
        )
    checks["shard_name_aligned"] += 1
    if source["stage"] is not None and label.get("stage") != source["stage"]:
        raise DaggerLabelError(
            f"labels.jsonl line {line_no}: stage {label.get('stage')!r} but "
            f"shard.json declares {source['stage']!r}"
        )
    checks["stage_aligned"] += 1


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def _resolve_tolerance(tolerance: Any) -> tuple[float, str]:
    if tolerance is None:
        try:
            value = tc.require_model_match_tolerance()
        except tc.TeacherCalibrationError as exc:
            raise DaggerLabelError(f"tolerance: {exc}") from exc
        return _validate_tolerance(value), "WP02.4 MODEL_MATCH_TOLERANCE"
    return _validate_tolerance(tolerance), "argument"


def _resolve_horizon(
    horizon: Any, source: Mapping[str, Any]
) -> tuple[int, str, bool]:
    if horizon is not None:
        value = _int_field(horizon, "horizon", minimum=1)
        assert value is not None
        return value, HORIZON_SOURCE_ARGUMENT, False
    declared = source.get("teacher_horizon")
    if isinstance(declared, int) and not isinstance(declared, bool) and declared >= 1:
        return int(declared), HORIZON_SOURCE_SHARD, False
    return DEFAULT_HORIZON, HORIZON_SOURCE_DEFAULT, True


def _verify_written_file(
    path: Path, counts: Mapping[str, Any]
) -> dict[str, Any]:
    """Re-read the converted file and reproduce the counts from scratch."""
    digest = hashlib.sha256()
    size = 0
    rows = 0
    alive = dead = unknown = 0
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            size += len(line)
            try:
                label = json.loads(line)
            except json.JSONDecodeError as exc:  # pragma: no cover - we wrote it
                raise DaggerLabelError(
                    f"{path}: written row {rows + 1} is not valid JSON ({exc})"
                ) from exc
            rows += 1
            if label.get("schema") != LABELS_SCHEMA:
                raise DaggerLabelError(
                    f"{path}: row {rows} schema {label.get('schema')!r} is not "
                    f"{LABELS_SCHEMA!r}"
                )
            if label.get("d1_work_row") is not False:
                raise DaggerLabelError(
                    f"{path}: row {rows} claims to be a D1 work-row; a DAgger row "
                    "must stay d1_work_row=False"
                )
            for plan in label.get("verified") or []:
                status = plan.get("survival_status")
                if status == _ALIVE:
                    alive += 1
                elif status == _DEAD:
                    dead += 1
                elif status == _UNKNOWN:
                    unknown += 1
                else:  # pragma: no cover - written by the row converter
                    raise DaggerLabelError(
                        f"{path}: row {rows} has an unknown survival_status {status!r}"
                    )
    expected = {
        "rows": int(counts["decisions"]),
        "alive": int(counts["alive"]),
        "dead": int(counts["dead"]),
        "unknown": int(counts["unknown"]),
    }
    actual = {"rows": rows, "alive": alive, "dead": dead, "unknown": unknown}
    if actual != expected:
        raise DaggerLabelError(
            f"{path}: the re-read did not reproduce the conversion counts "
            f"(expected {expected}, got {actual})"
        )
    return {
        "rows": rows,
        "bytes": size,
        "sha256": digest.hexdigest(),
        "alive": alive,
        "dead": dead,
        "unknown": unknown,
        "matches": True,
    }


def _not_claimed() -> list[str]:
    return [
        "G410-2 (the v4.1.0 acceptance gate) -- not measured, not attempted",
        "any training run or learner update -- this stage only relabels rows",
        "any new collection or engine run -- only the shard given on the CLI is read",
        "a D1 work-row -- a DAgger row has no D1 model_match channel, so every row "
        "is tagged d1_work_row=false",
        "a re-derivation of the WP02.4 tolerance -- the value and its provenance are "
        "recorded, never re-fitted here",
        "student quality -- alive/dead are teacher-plan verdicts, not student skill",
        "a clear rate or a death rate of a policy -- only the labelled rows exist here",
    ]


def convert_shard(
    shard_dir: str | Path,
    out_dir: str | Path,
    *,
    tolerance: float | None = None,
    horizon: int | None = None,
    verify_sha: bool = True,
    command: Sequence[str] | None = None,
    write_summary: bool = True,
) -> dict[str, Any]:
    """Convert one WP05.0 DAgger shard into ``labels_v410.jsonl`` + summary.

    Fail-closed end to end: the shard is validated (schema, ``complete``,
    env/shadow alignment, three obs planes' shape/dtype/rows/sha256, the label
    count, ``act_hist`` one-hot), every row is converted through
    :func:`convert_dagger_row`'s rule, row/decision/frame/seed alignment is
    enforced, the output is written to a temporary file, re-read and recounted,
    and only then put in place.  A failure leaves no ``labels_v410.jsonl``
    behind.

    ``tolerance=None`` uses WP02.4's data-derived
    ``teacher_calibration.MODEL_MATCH_TOLERANCE`` (and fails closed if that
    cannot be derived); ``horizon=None`` uses ``shard.json:teacher.horizon`` and
    downgrades every non-dead plan to ``unknown`` when the shard states none.
    """
    source = _load_source(shard_dir, verify_sha=verify_sha)
    tol, tol_source = _resolve_tolerance(tolerance)
    bound, horizon_source, horizon_missing = _resolve_horizon(horizon, source)

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    labels_path = out_root / LABELS_FILE
    summary_path = out_root / SUMMARY_FILE
    temp_path = out_root / (LABELS_FILE + ".tmp")

    counts = _empty_counts()
    checks = _empty_checks(source)
    try:
        with temp_path.open("w", encoding="utf-8") as handle:
            for index, raw_line in enumerate(_iter_lines(source["labels_path"])):
                line_no = index + 1
                if not raw_line.strip():
                    raise DaggerLabelError(
                        f"labels.jsonl line {line_no}: blank line; every line must be "
                        "one decision row"
                    )
                try:
                    payload = json.loads(raw_line)
                except json.JSONDecodeError as exc:
                    raise DaggerLabelError(
                        f"labels.jsonl line {line_no}: invalid JSON ({exc})"
                    ) from exc
                if not isinstance(payload, Mapping):
                    raise DaggerLabelError(
                        f"labels.jsonl line {line_no}: expected an object, got "
                        f"{type(payload).__name__}"
                    )
                try:
                    label = _convert_row(
                        payload,
                        tolerance=tol,
                        horizon=bound,
                        source_horizon=horizon_source,
                        horizon_missing=horizon_missing,
                    )
                except DaggerLabelError as exc:
                    raise DaggerLabelError(
                        f"labels.jsonl line {line_no}: {exc}"
                    ) from exc
                _check_alignment(
                    label, line_no=line_no, index=index, source=source, checks=checks
                )
                _accumulate(counts, checks, label)
                try:
                    text = json.dumps(
                        label,
                        ensure_ascii=False,
                        sort_keys=True,
                        separators=(",", ":"),
                        allow_nan=False,
                    )
                except (TypeError, ValueError) as exc:
                    raise DaggerLabelError(
                        f"labels.jsonl line {line_no}: the calibrated row cannot be "
                        f"serialised ({exc})"
                    ) from exc
                handle.write(text)
                handle.write("\n")

        if int(counts["decisions"]) != int(source["decisions"]):
            raise DaggerLabelError(
                f"labels.jsonl: {counts['decisions']} row(s) but shard.json declares "
                f"{source['decisions']} decision(s)"
            )
        declared = source["labels_rows_declared"]
        if declared is not None and int(counts["decisions"]) != int(declared):
            raise DaggerLabelError(
                f"labels.jsonl: {counts['decisions']} row(s) but shard.labels.rows "
                f"declares {declared}"
            )
        verification = _verify_written_file(temp_path, counts)
        os.replace(temp_path, labels_path)
    except Exception:
        temp_path.unlink(missing_ok=True)
        raise
    finally:
        temp_path.unlink(missing_ok=True)

    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "generated_at": _iso_now(),
        "command": list(command) if command is not None else [],
        "converter": {
            "module": "touhou_rl.v410.dagger.labels",
            "label_schema": LABELS_SCHEMA,
            "raw_schema": RAW_LABEL_SCHEMA,
            "decision_frames": DECISION_FRAMES,
            "d1_work_row": False,
            "label_rule": LABEL_RULE,
            "negative_mask_rule": NEGATIVE_MASK_RULE,
        },
        "source": {
            "shard_dir": source["shard_dir"],
            "shard": source["shard"],
            "shard_schema": SHARD_SCHEMA,
            "seed": source["seed"],
            "rng_seed": source["rng_seed"],
            "stage": source["stage"],
            "difficulty": source["difficulty"],
            "beta": source["beta"],
            "decisions": source["decisions"],
            "frames": source["frames"],
            "labels": {
                "path": str(source["labels_path"]),
                "rows_declared": source["labels_rows_declared"],
                "sha256": source["labels_sha256"],
                "sha256_verified": source["labels_sha_verified"],
            },
            "obs": {
                "rows": source["obs_rows"],
                "files": source["obs_files"],
                "sha256_verified": source["obs_sha_verified"],
            },
            "teacher_horizon": source["teacher_horizon"],
            "teacher": source["teacher"],
            "checkpoint": source["checkpoint"],
            "engine": source["engine"],
        },
        "calibration": {
            "tolerance": tol,
            "tolerance_source": tol_source,
            "module_tolerance": {
                "value": tc.MODEL_MATCH_TOLERANCE,
                "status": tc.MODEL_MATCH_TOLERANCE_STATUS,
                "source": tc.MODEL_MATCH_TOLERANCE_SOURCE,
                "rule": tc.MODEL_MATCH_RULE,
                "coverage_target": tc.COVERAGE_TARGET,
                "error_grid": [float(value) for value in tc.ERROR_GRID],
                "cap": float(tc.ERROR_GRID_CAP),
            },
            "rule": LABEL_RULE,
            "decision_frames": DECISION_FRAMES,
            "horizon": bound,
            "horizon_source": horizon_source,
            "horizon_missing": horizon_missing,
            "default_horizon": DEFAULT_HORIZON,
            "survival_reasons": list(tc.SURVIVAL_REASONS) + [REASON_HORIZON_MISSING],
        },
        "counts": counts,
        "query": {
            "verified_candidates": counts["query_verified_candidates"],
            "unknown_candidates": counts["query_unknown_candidates"],
            "candidate_grid": int(counts["decisions"]) * N_CAND,
            "candidate_coverage": (
                counts["query_verified_candidates"]
                / (int(counts["decisions"]) * N_CAND)
                if counts["decisions"]
                else 0.0
            ),
            "rows_with_query": counts["rows_with_query"],
            "rows_with_query_rate": (
                counts["rows_with_query"] / counts["decisions"]
                if counts["decisions"]
                else 0.0
            ),
            "rows_with_plan": counts["rows_with_plan"],
            "rows_with_plan_rate": (
                counts["rows_with_plan"] / counts["decisions"]
                if counts["decisions"]
                else 0.0
            ),
        },
        "survival": {
            "plans": counts["verified_plans_total"],
            "alive": counts["alive"],
            "dead": counts["dead"],
            "unknown": counts["unknown"],
            "model_mismatch": counts["model_mismatch"],
            "incomplete": counts["incomplete"],
            "horizon_missing_plans": counts["horizon_missing_plans"],
            "decisions_alive": counts["decision_alive"],
            "decisions_dead": counts["decision_dead"],
            "decisions_unknown": counts["decision_unknown"],
            "candidates_alive": counts["alive_candidates"],
            "candidates_dead": counts["dead_candidates"],
            "candidates_unknown": counts["unknown_candidates"],
            "candidates_negative": counts["negative_candidates"],
        },
        "injection": {
            "injected": counts["injected_decisions"],
            "teacher_executed": counts["teacher_executed"],
            "student_executed": counts["student_executed"],
            "agreement": counts["teacher_student_agreement"],
            "disagreement": counts["teacher_student_disagreement"],
            "bombs_executed": counts["bombs_executed"],
        },
        "checks": checks,
        "verification": verification,
        "output": {
            "labels": {
                "path": str(labels_path),
                "rows": verification["rows"],
                "bytes": verification["bytes"],
                "sha256": verification["sha256"],
            },
            "summary": {"path": str(summary_path) if write_summary else None},
        },
        "errors": [],
        "not_claimed": _not_claimed(),
    }

    if write_summary:
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=False) + "\n",
            encoding="utf-8",
        )
    return summary


def audit_payload(summary: Mapping[str, Any]) -> dict[str, Any]:
    """The evidence payload derived from a conversion summary."""
    payload = dict(summary)
    payload["schema"] = AUDIT_SCHEMA
    payload["summary_schema"] = SUMMARY_SCHEMA
    return payload


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.dagger.labels",
        description=(
            "WP05.2 DAgger relabel stage: convert one v410 DAgger shard's raw "
            "teacher rows into calibrated labels_v410 rows. "
            "Offline only: never launches the game, trains or collects."
        ),
    )
    parser.add_argument(
        "--shard", type=Path, required=True, help="DAgger shard directory to read"
    )
    parser.add_argument(
        "--out", type=Path, required=True, help="directory for labels_v410.jsonl"
    )
    parser.add_argument(
        "--tolerance",
        type=float,
        default=None,
        metavar="PX",
        help="WP02.4 model-match tolerance in px (default: the data-derived module value)",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=None,
        metavar="N",
        help="teacher horizon (default: shard.json teacher.horizon)",
    )
    parser.add_argument(
        "--no-sha",
        action="store_true",
        help="skip the sha256 verification of labels.jsonl and the obs planes",
    )
    parser.add_argument(
        "--audit-json",
        type=Path,
        default=None,
        help="also write the audit payload (summary + verification) here",
    )
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns 0 (clean) or 2/3 (fail-closed)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = [
        "python",
        "-m",
        "touhou_rl.v410.dagger.labels",
        *(list(argv) if argv is not None else list(sys.argv[1:])),
    ]
    if args.shard is None or not Path(args.shard).is_dir():
        print(
            f"dagger_labels: FAILED (fail-closed): shard directory not found: {args.shard}",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if not (Path(args.shard) / "labels.jsonl").is_file():
        print(
            f"dagger_labels: FAILED (fail-closed): no labels.jsonl in {args.shard}",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if args.tolerance is not None and (
        not math.isfinite(args.tolerance) or args.tolerance <= 0.0
    ):
        print(
            "dagger_labels: FAILED (fail-closed): --tolerance must be a finite "
            f"number > 0, got {args.tolerance!r}",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if args.horizon is not None and args.horizon < 1:
        print(
            f"dagger_labels: FAILED (fail-closed): --horizon must be >= 1, got {args.horizon!r}",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    try:
        summary = convert_shard(
            args.shard,
            args.out,
            tolerance=args.tolerance,
            horizon=args.horizon,
            verify_sha=not args.no_sha,
            command=command,
        )
    except DaggerLabelError as exc:
        print(f"dagger_labels: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_CONVERT_FAILED

    if args.audit_json is not None:
        args.audit_json.parent.mkdir(parents=True, exist_ok=True)
        args.audit_json.write_text(
            json.dumps(audit_payload(summary), ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    if not args.quiet:
        survival = summary["survival"]
        query = summary["query"]
        injection = summary["injection"]
        print(
            "dagger_labels: decisions={decisions} plans={plans} alive={alive} "
            "dead={dead} unknown={unknown} model_mismatch={mismatch} "
            "incomplete={incomplete} query_verified={qv}/{grid} "
            "query_coverage={coverage:.6f} injected={injected} "
            "disagreement={disagreement} tolerance={tol} horizon={horizon}".format(
                decisions=summary["counts"]["decisions"],
                plans=survival["plans"],
                alive=survival["alive"],
                dead=survival["dead"],
                unknown=survival["unknown"],
                mismatch=survival["model_mismatch"],
                incomplete=survival["incomplete"],
                qv=query["verified_candidates"],
                grid=query["candidate_grid"],
                coverage=query["candidate_coverage"],
                injected=injection["injected"],
                disagreement=injection["disagreement"],
                tol=summary["calibration"]["tolerance"],
                horizon=summary["calibration"]["horizon"],
            )
        )
        print(
            "dagger_labels: labels -> {path} ({rows} rows, sha256={sha})".format(
                path=summary["output"]["labels"]["path"],
                rows=summary["output"]["labels"]["rows"],
                sha=summary["output"]["labels"]["sha256"],
            )
        )
    if summary["counts"]["decisions"] == 0:
        print(
            "dagger_labels: FAILED (fail-closed): no decision row was converted",
            file=sys.stderr,
        )
        return EXIT_CONVERT_FAILED
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
