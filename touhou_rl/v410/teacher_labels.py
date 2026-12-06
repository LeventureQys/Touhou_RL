"""v4.1.0 WP02.3 — teacher label write contract and offline conversion.

What this module is for
-----------------------
WP02.1 (:mod:`touhou_rl.v410.teacher_audit`) measured the D1 defect: the rows
written by the v4.0 shard writer keep only ``chosen_plan``, a ``search.Plan``
that carries no ``died`` / ``frames_advanced`` / ``trajectory_matches`` /
``death_frame``, and ``verified_mask[cand] = True`` only means "verification
returned a plan whose first action is ``cand``" — it is *not* survival.  This
module defines the replacement contract for rows that carry the engine verdict
and converts the existing teacher JSONL into it, offline:

* :func:`convert_teacher_row` — one decision row -> one label row (or ``None``
  for the ``kind="report"`` line).  It never invents a status: a plan whose
  survival cannot be decided from the row is ``unknown``;
* :func:`stream_convert` — JSONL in, JSONL out, line by line, with counts;
* :func:`summarize` — JSON-ready summary of converted rows or of the counts;
* :func:`build_summary` / ``python -m touhou_rl.v410.teacher_labels`` — the CLI
  that writes ``labels_summary.json`` plus a bounded sample.

What a label says
-----------------
``query_status`` (18 entries, one per first action)
    ``"verified"`` when some plan returned by verification has that
    ``first_action``; ``"unknown"`` otherwise.  An unverified candidate is
    *never* labelled ``"dead"`` — verification never asked about it.

``survival_status`` (one entry per plan, in ``plan_index`` order)
    ``"verified_dead"``   the engine killed the plan (``died`` is ``True``);
    ``"verified_alive"``  ``died`` is ``False``, ``trajectory_matches`` is
                          ``True``, and ``frames_advanced >= duration *
                          frames_per_decision``;
    ``"unknown"``         anything else, including a missing horizon, a
                          missing ``frames_advanced``, a trajectory mismatch, or
                          a missing ``duration``.  ``died=False`` alone is not
                          enough and is never upgraded to ``"verified_alive"``.

``verified_mask``
    kept (it is the row's own field, 18 booleans) but tagged with
    ``verified_mask_means="verification_ran_not_survival"`` so no consumer can
    read it as survivorship.  ``verified_mask_matches_verified_actions`` records
    whether the mask and the verified plans' ``first_action`` set agree.

``verified``
    the row's ``verified`` list, verbatim per element — every key
    (``died``/``frames_advanced``/``trajectory_matches``/``max_position_error``/
    ``death_frame``/``events``/``end_xy``/...) is preserved — plus
    ``plan_index``, ``survival_status``, ``survival_reason``, and
    ``required_frames``.  Two verified plans with the same ``first_action`` stay
    two plans: nothing is merged into "this action is safe".

Scores
------
``raw_geo_score`` is the row's ``geo_score`` array, verbatim (18 floats; the
name is the contract's name for that row field, it is not recomputed here).
``post_verify_scores`` is ``None`` unless the row itself states the unverified
discount: only then can the verified/unverified split of that array be derived,
and it is emitted with the discount, its source key and the implied pre-discount
scores.  The code default is :data:`UNVERIFIED_DISCOUNT` (5.0, from
``touhou_rl.v400.teacher.config.Weights.unverified_discount``) — it is a config
constant, not a row field, so nothing is assumed per row on its strength.

``source_horizon`` is the row's ``verification_horizon`` (or ``horizon``) when
present; the current teacher JSONL writes neither, so every converted label has
``source_horizon=None`` and ``horizon_missing=True``.  ``horizon_missing`` does
not by itself block ``verified_alive``: that claim rests on
``duration * frames_per_decision`` frames actually advanced, which the row can
prove on its own.  ``frames_per_decision`` is resolved from the call argument,
then ``row["frames_per_decision"]``, then ``row["decision_frames"]``; when none
of them is available every non-dead plan is ``unknown``
(``survival_reason="frames_per_decision_missing"``).

Fail-closed rules
-----------------
* a row that is not a mapping, or whose ``kind`` is neither ``decision`` nor
  ``report``, raises :class:`TeacherLabelError`;
* ``geo_score``/``scores`` must hold exactly 18 numbers, ``verified_mask``
  exactly 18 booleans, ``first_action`` an int in ``0..17``, ``died`` a bool,
  ``frames_advanced`` an int or ``None``; a malformed row raises
  :class:`TeacherLabelError` and is never guessed at;
* in :func:`stream_convert` a blank line, a bad JSON line, or a row that fails
  the rules is counted in ``skipped`` and recorded in ``errors``; the CLI exits
  non-zero when anything was skipped, so a silently holed corpus cannot pass as
  a converted one.

Nothing here launches the game, trains, collects, or rewrites a D1 shard.  See
the ``not_claimed`` block the CLI writes: this is a label contract, not a
G410-1 pass, not a new dataset, and not a capability result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

from touhou_rl.v410 import __version__ as PACKAGE_VERSION

__all__ = [
    "EXIT_CONVERT_FAILED",
    "EXIT_INPUT_MISSING",
    "EXIT_OK",
    "LABEL_SCHEMA",
    "N_CAND",
    "QUERY_STATUSES",
    "SUMMARY_SCHEMA",
    "SURVIVAL_STATUSES",
    "TeacherLabelError",
    "UNVERIFIED_DISCOUNT",
    "VERIFIED_MASK_MEANS",
    "build_summary",
    "convert_teacher_row",
    "main",
    "stream_convert",
    "summarize",
]

#: Schema tag of one converted label row.
LABEL_SCHEMA = "v410-teacher-label/1"
#: Schema tag of the summary written by :func:`build_summary`.
SUMMARY_SCHEMA = "v410-teacher-label-summary/1"

#: The only two values ``query_status`` may take.
QUERY_STATUSES: tuple[str, ...] = ("verified", "unknown")
#: The only three values ``survival_status`` may take.
SURVIVAL_STATUSES: tuple[str, ...] = ("verified_alive", "verified_dead", "unknown")

#: What ``verified_mask`` is allowed to mean (it is *not* survivorship).
VERIFIED_MASK_MEANS = "verification_ran_not_survival"

#: ``touhou_rl.v400.teacher.config.N_CAND``: first actions / candidates per decision.
N_CAND = 18

#: ``touhou_rl.v400.teacher.config.Weights.unverified_discount``: subtracted from
#: every unverified finite score before the row is written.  It is NOT assumed
#: per row; see ``post_verify_scores``.
UNVERIFIED_DISCOUNT = 5.0

EXIT_OK = 0
EXIT_INPUT_MISSING = 2
EXIT_CONVERT_FAILED = 3

#: Internal status names (the three :data:`SURVIVAL_STATUSES` values).
_ALIVE = "verified_alive"
_DEAD = "verified_dead"
_UNKNOWN = "unknown"

#: Rows keep at most this many error records in ``counts["errors"]``.
MAX_RECORDED_ERRORS = 20


class TeacherLabelError(ValueError):
    """A teacher row cannot be turned into a label without guessing."""


# ---------------------------------------------------------------------------
# field readers (fail-closed: no coercion, no defaults for required fields)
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
        raise TeacherLabelError(f"{name}: required int, got null")
    if isinstance(value, bool) or not isinstance(value, int):
        raise TeacherLabelError(
            f"{name}: expected int, got {type(value).__name__} ({value!r})"
        )
    if minimum is not None and value < minimum:
        raise TeacherLabelError(f"{name}: expected int >= {minimum}, got {value}")
    return value


def _bool_field(value: Any, name: str, *, allow_none: bool = False) -> bool | None:
    if value is None:
        if allow_none:
            return None
        raise TeacherLabelError(f"{name}: required bool, got null")
    if not isinstance(value, bool):
        raise TeacherLabelError(
            f"{name}: expected bool, got {type(value).__name__} ({value!r})"
        )
    return value


def _float_field(value: Any, name: str, *, allow_none: bool = False) -> float | None:
    if value is None:
        if allow_none:
            return None
        raise TeacherLabelError(f"{name}: required number, got null")
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TeacherLabelError(
            f"{name}: expected number, got {type(value).__name__} ({value!r})"
        )
    return float(value)


def _mapping_field(
    value: Any, name: str, *, allow_none: bool = False
) -> dict[str, Any] | None:
    if value is None:
        if allow_none:
            return None
        raise TeacherLabelError(f"{name}: required object, got null")
    if not isinstance(value, Mapping):
        raise TeacherLabelError(
            f"{name}: expected object, got {type(value).__name__}"
        )
    return dict(value)


def _geo_scores(row: Mapping[str, Any]) -> list[float]:
    """The 18 candidate scores of ``row`` (``geo_score``, else D1's ``scores``)."""
    key = "geo_score" if row.get("geo_score") is not None else "scores"
    raw = row.get(key)
    if raw is None:
        raise TeacherLabelError(
            "geo_score: required 18-element score array (no 'geo_score' or 'scores' key)"
        )
    if not isinstance(raw, (list, tuple)):
        raise TeacherLabelError(
            f"geo_score: expected a list of {N_CAND} numbers, got {type(raw).__name__}"
        )
    if len(raw) != N_CAND:
        raise TeacherLabelError(
            f"geo_score: expected {N_CAND} entries, got {len(raw)}"
        )
    return [
        float(_float_field(item, f"geo_score[{index}]"))
        for index, item in enumerate(raw)
    ]


def _verified_mask(row: Mapping[str, Any]) -> list[bool]:
    raw = row.get("verified_mask")
    if raw is None:
        raise TeacherLabelError(f"verified_mask: required {N_CAND}-element bool array")
    if not isinstance(raw, (list, tuple)):
        raise TeacherLabelError(
            f"verified_mask: expected a list of {N_CAND} bools, got {type(raw).__name__}"
        )
    if len(raw) != N_CAND:
        raise TeacherLabelError(
            f"verified_mask: expected {N_CAND} entries, got {len(raw)}"
        )
    return [
        bool(_bool_field(item, f"verified_mask[{index}]"))
        for index, item in enumerate(raw)
    ]


def _resolve_frames_per_decision(
    row: Mapping[str, Any], override: int | None
) -> tuple[int | None, str]:
    """Frames one decision slot advances, and where the value came from."""
    if override is not None:
        value = _int_field(override, "frames_per_decision", minimum=1)
        return value, "argument"
    for key in ("frames_per_decision", "decision_frames"):
        if row.get(key) is not None:
            value = _int_field(row[key], f"row.{key}", minimum=1)
            return value, f"row.{key}"
    return None, "not_found"


def _stated_discount(row: Mapping[str, Any]) -> tuple[float | None, str | None]:
    """The unverified discount *the row itself states*, with its key path."""
    candidates: list[tuple[str, Any]] = [("row.unverified_discount", row.get("unverified_discount"))]
    for block_key in ("weights", "config"):
        block = row.get(block_key)
        if isinstance(block, Mapping):
            candidates.append(
                (f"row.{block_key}.unverified_discount", block.get("unverified_discount"))
            )
            weights = block.get("weights")
            if isinstance(weights, Mapping):
                candidates.append(
                    (
                        f"row.{block_key}.weights.unverified_discount",
                        weights.get("unverified_discount"),
                    )
                )
    for path, value in candidates:
        if value is None:
            continue
        return float(_float_field(value, path)), path
    return None, None


def _post_verify_scores(
    row: Mapping[str, Any], geo_scores: Sequence[float], verified_actions: set[int]
) -> dict[str, Any] | None:
    """The verified/unverified split of ``geo_score``, when the row states it."""
    discount, source = _stated_discount(row)
    if discount is None:
        return None
    unverified = [action for action in range(N_CAND) if action not in verified_actions]
    implied = list(geo_scores)
    for action in unverified:
        implied[action] = float(geo_scores[action]) + discount
    return {
        "unverified_discount": discount,
        "source": source,
        "verified_actions": sorted(verified_actions),
        "unverified_actions": unverified,
        "implied_raw_geo_score": implied,
        "note": (
            "the row's geo_score already carries the post-verification scores: verified "
            "candidates keep their plan score, unverified candidates were reduced by the "
            "discount; implied_raw_geo_score adds it back for the unverified actions"
        ),
    }


def _survival_status(
    *,
    index: int,
    died: bool,
    trajectory_matches: bool | None,
    frames_advanced: int | None,
    duration: int | None,
    frames_per_decision: int | None,
) -> tuple[str, str, int | None]:
    """``(status, reason, required_frames)`` for one verified plan."""
    required = (
        None
        if (duration is None or frames_per_decision is None)
        else int(duration) * int(frames_per_decision)
    )
    if died:
        return _DEAD, "died_true", required
    if trajectory_matches is None:
        return _UNKNOWN, "trajectory_matches_missing", required
    if not trajectory_matches:
        return _UNKNOWN, "trajectory_matches_false", required
    if duration is None:
        return _UNKNOWN, "duration_missing", required
    if frames_per_decision is None:
        return _UNKNOWN, "frames_per_decision_missing", required
    if frames_advanced is None:
        return _UNKNOWN, "frames_advanced_missing", required
    if frames_advanced < required:
        return _UNKNOWN, "frames_advanced_below_required", required
    return _ALIVE, "died_false_trajectory_matches_true_frames_advanced_ge_required", required


def _plan_label(
    entry: Any, index: int, frames_per_decision: int | None
) -> dict[str, Any]:
    """One ``verified`` element: every original key, plus the survival verdict."""
    if not isinstance(entry, Mapping):
        raise TeacherLabelError(
            f"verified[{index}]: expected an object, got {type(entry).__name__}"
        )
    plan = dict(entry)
    first_action = _int_field(plan.get("first_action"), f"verified[{index}].first_action", minimum=0)
    if first_action >= N_CAND:
        raise TeacherLabelError(
            f"verified[{index}].first_action: expected 0..{N_CAND - 1}, got {first_action}"
        )
    died = _bool_field(plan.get("died"), f"verified[{index}].died")
    frames_advanced = _int_field(
        plan.get("frames_advanced"),
        f"verified[{index}].frames_advanced",
        allow_none=True,
        minimum=0,
    )
    trajectory_matches = _bool_field(
        plan.get("trajectory_matches"),
        f"verified[{index}].trajectory_matches",
        allow_none=True,
    )
    duration = _int_field(
        plan.get("duration"), f"verified[{index}].duration", allow_none=True, minimum=1
    )
    # Presence/type only: ``death_frame`` is kept verbatim, never inferred.
    _int_field(
        plan.get("death_frame"),
        f"verified[{index}].death_frame",
        allow_none=True,
        minimum=0,
    )
    status, reason, required = _survival_status(
        index=index,
        died=bool(died),
        trajectory_matches=None if trajectory_matches is None else bool(trajectory_matches),
        frames_advanced=frames_advanced,
        duration=duration,
        frames_per_decision=frames_per_decision,
    )
    plan["plan_index"] = index
    plan["survival_status"] = status
    plan["survival_reason"] = reason
    plan["required_frames"] = required
    return plan


# ---------------------------------------------------------------------------
# conversion
# ---------------------------------------------------------------------------


def convert_teacher_row(
    row: Mapping[str, Any], *, frames_per_decision: int | None = None
) -> dict[str, Any] | None:
    """Turn one teacher JSONL row into one label row.

    ``kind="report"`` returns ``None`` (the caller skips it); any other ``kind``
    raises.  ``frames_per_decision`` is the number of frames one decision slot
    advances; when neither the argument nor the row supplies it, no non-dead
    plan can be called alive and every one of them is ``"unknown"``.
    """
    if not isinstance(row, Mapping):
        raise TeacherLabelError(
            f"row: expected an object, got {type(row).__name__}"
        )
    kind = row.get("kind")
    if kind is None:
        raise TeacherLabelError("row: no 'kind' field; expected kind='decision'")
    if kind == "report":
        return None
    if kind != "decision":
        raise TeacherLabelError(
            f"row: kind={kind!r}; only 'decision' rows become labels"
        )

    decision = _int_field(row.get("decision"), "decision", minimum=0)
    frame = _int_field(row.get("frame"), "frame", allow_none=True, minimum=0)
    mask = _verified_mask(row)
    geo_scores = _geo_scores(row)

    entries = row.get("verified")
    if entries is None:
        raise TeacherLabelError(
            "verified: required list; a decision row must record the plans verification "
            "returned (use [] when it returned none)"
        )
    if not isinstance(entries, list):
        raise TeacherLabelError(
            f"verified: expected a list, got {type(entries).__name__}"
        )

    frames_per_decision, fps_source = _resolve_frames_per_decision(
        row, frames_per_decision
    )
    plans = [
        _plan_label(entry, index, frames_per_decision)
        for index, entry in enumerate(entries)
    ]

    verified_actions = {int(plan["first_action"]) for plan in plans}
    query_status = [
        QUERY_STATUSES[0] if action in verified_actions else QUERY_STATUSES[1]
        for action in range(N_CAND)
    ]
    statuses = [str(plan["survival_status"]) for plan in plans]
    survival_counts = {
        _ALIVE: statuses.count(_ALIVE),
        _DEAD: statuses.count(_DEAD),
        _UNKNOWN: statuses.count(_UNKNOWN),
    }
    mask_actions = {action for action, flag in enumerate(mask) if flag}

    horizon_key: str | None = None
    horizon_value: int | None = None
    for key in ("verification_horizon", "horizon"):
        if row.get(key) is not None:
            horizon_key = key
            horizon_value = _int_field(row[key], f"row.{key}", minimum=1)
            break

    events = row.get("events")
    if events is not None and not isinstance(events, list):
        raise TeacherLabelError(
            f"events: expected a list, got {type(events).__name__}"
        )

    return {
        "schema": LABEL_SCHEMA,
        "kind": "label",
        "decision": decision,
        "frame": frame,
        "source_horizon": horizon_value,
        "source_horizon_key": horizon_key,
        "horizon_missing": horizon_value is None,
        "verified_mask": mask,
        "verified_mask_means": VERIFIED_MASK_MEANS,
        "query_status": query_status,
        "verified": plans,
        "survival_status": statuses,
        "survival_counts": survival_counts,
        "raw_geo_score": geo_scores,
        "post_verify_scores": _post_verify_scores(row, geo_scores, verified_actions),
        "chosen_plan": _mapping_field(row.get("chosen_plan"), "chosen_plan", allow_none=True),
        "margin": _float_field(row.get("margin"), "margin", allow_none=True),
        "bomb": _int_field(row.get("bomb"), "bomb", allow_none=True, minimum=0),
        "frame_event_flags": _int_field(
            row.get("frame_event_flags"), "frame_event_flags", allow_none=True, minimum=0
        ),
        "events": None if events is None else list(events),
        "timing_ms": _mapping_field(row.get("timing_ms"), "timing_ms", allow_none=True),
        "frames_per_decision": frames_per_decision,
        "frames_per_decision_source": fps_source,
        "plan_count": len(plans),
        "verified_mask_matches_verified_actions": mask_actions == verified_actions,
    }


# ---------------------------------------------------------------------------
# counts / summary
# ---------------------------------------------------------------------------


def _empty_counts() -> dict[str, Any]:
    """A fresh accumulator (JSON-ised by :func:`_json_counts`)."""
    return {
        "decisions": 0,
        "report_rows": 0,
        "skipped": 0,
        "written": 0,
        "alive": 0,
        "dead": 0,
        "unknown": 0,
        "horizon_missing": 0,
        "verified_plans_total": 0,
        "query_verified": 0,
        "query_unknown": 0,
        "per_first_action": {
            action: {
                "verified_plans": 0,
                _ALIVE: 0,
                _DEAD: 0,
                _UNKNOWN: 0,
            }
            for action in range(N_CAND)
        },
        "mask_mismatch_decisions": 0,
        "decisions_without_verified_plans": 0,
        "post_verify_scores_present": 0,
        "died_true_plans": 0,
        "died_false_plans": 0,
        "trajectory_matches_true": 0,
        "trajectory_matches_false": 0,
        "trajectory_matches_missing": 0,
        "frames_per_decision_values": set(),
        "frames_per_decision_source": "not_found",
        "errors": [],
        "error_count": 0,
    }


def _accumulate_label(counts: dict[str, Any], label: Mapping[str, Any]) -> None:
    counts["decisions"] += 1
    if label.get("horizon_missing"):
        counts["horizon_missing"] += 1
    if not label.get("verified_mask_matches_verified_actions", True):
        counts["mask_mismatch_decisions"] += 1
    if label.get("post_verify_scores") is not None:
        counts["post_verify_scores_present"] += 1
    fps = label.get("frames_per_decision")
    if fps is not None:
        counts["frames_per_decision_values"].add(int(fps))
        source = label.get("frames_per_decision_source")
        if source:
            current = counts["frames_per_decision_source"]
            if current == "not_found":
                counts["frames_per_decision_source"] = str(source)
            elif current != str(source):
                counts["frames_per_decision_source"] = "mixed"
    for status in label.get("query_status") or []:
        if status == QUERY_STATUSES[0]:
            counts["query_verified"] += 1
        elif status == QUERY_STATUSES[1]:
            counts["query_unknown"] += 1
        else:
            raise TeacherLabelError(f"query_status: unknown value {status!r}")
    plans = label.get("verified") or []
    if not plans:
        counts["decisions_without_verified_plans"] += 1
    for plan in plans:
        counts["verified_plans_total"] += 1
        if plan.get("died") is True:
            counts["died_true_plans"] += 1
        elif plan.get("died") is False:
            counts["died_false_plans"] += 1
        matches = plan.get("trajectory_matches")
        if matches is True:
            counts["trajectory_matches_true"] += 1
        elif matches is False:
            counts["trajectory_matches_false"] += 1
        else:
            counts["trajectory_matches_missing"] += 1
        action = int(plan["first_action"])
        bucket = counts["per_first_action"].setdefault(
            action, {"verified_plans": 0, _ALIVE: 0, _DEAD: 0, _UNKNOWN: 0}
        )
        bucket["verified_plans"] += 1
        status = str(plan.get("survival_status"))
        if status == _ALIVE:
            counts["alive"] += 1
            bucket[_ALIVE] += 1
        elif status == _DEAD:
            counts["dead"] += 1
            bucket[_DEAD] += 1
        elif status == _UNKNOWN:
            counts["unknown"] += 1
            bucket[_UNKNOWN] += 1
        else:
            raise TeacherLabelError(
                f"survival_status: {status!r} is not one of {SURVIVAL_STATUSES}"
            )


def _json_counts(counts: Mapping[str, Any]) -> dict[str, Any]:
    """A JSON-ready copy of an accumulator."""
    payload = {
        key: value
        for key, value in counts.items()
        if key in {
            "decisions",
            "report_rows",
            "skipped",
            "written",
            "alive",
            "dead",
            "unknown",
            "horizon_missing",
            "verified_plans_total",
            "query_verified",
            "query_unknown",
            "mask_mismatch_decisions",
            "decisions_without_verified_plans",
            "post_verify_scores_present",
            "died_true_plans",
            "died_false_plans",
            "trajectory_matches_true",
            "trajectory_matches_false",
            "trajectory_matches_missing",
            "frames_per_decision_source",
            "error_count",
        }
    }
    payload["frames_per_decision_values"] = sorted(
        int(value) for value in counts.get("frames_per_decision_values") or ()
    )
    payload["per_first_action"] = {
        str(action): dict(counts["per_first_action"][action])
        for action in sorted(counts["per_first_action"])
    }
    payload["errors"] = [dict(item) for item in counts.get("errors") or []]
    return payload


def summarize(rows_or_counts: Iterable[Mapping[str, Any]] | Mapping[str, Any]) -> dict[str, Any]:
    """JSON-ready summary of converted labels, or of :func:`stream_convert`'s counts.

    Pass an *iterable of label rows*, or the counts mapping returned by
    :func:`stream_convert`.  A single label row must be wrapped in a list — a
    mapping argument is read as counts.
    """
    if isinstance(rows_or_counts, Mapping):
        counts = dict(rows_or_counts)
        per_action_counts = counts.get("per_first_action") or {}
        if isinstance(per_action_counts, Mapping):
            normalised: dict[int, dict[str, int]] = {}
            for key, bucket in per_action_counts.items():
                action = int(key)
                normalised[action] = {
                    "verified_plans": int((bucket or {}).get("verified_plans", 0)),
                    _ALIVE: int((bucket or {}).get(_ALIVE, 0)),
                    _DEAD: int((bucket or {}).get(_DEAD, 0)),
                    _UNKNOWN: int((bucket or {}).get(_UNKNOWN, 0)),
                }
            counts["per_first_action"] = normalised
        else:
            counts["per_first_action"] = _empty_counts()["per_first_action"]
        counts.setdefault("error_count", len(counts.get("errors") or []))
        counts["frames_per_decision_values"] = set(
            int(value) for value in counts.get("frames_per_decision_values") or ()
        )
    else:
        counts = _empty_counts()
        for label in rows_or_counts:
            if not isinstance(label, Mapping):
                raise TeacherLabelError(
                    f"summarize: expected label rows, got {type(label).__name__}"
                )
            _accumulate_label(counts, label)

    decisions = int(counts.get("decisions") or 0)
    plans_total = int(counts.get("verified_plans_total") or 0)
    query_entries = decisions * N_CAND
    query_verified = int(counts.get("query_verified") or 0)
    query_unknown = int(counts.get("query_unknown") or 0)
    alive = int(counts.get("alive") or 0)
    dead = int(counts.get("dead") or 0)
    unknown = int(counts.get("unknown") or 0)
    horizon_missing = int(counts.get("horizon_missing") or 0)
    per_action = counts.get("per_first_action") or {}
    fps_values = sorted(int(value) for value in counts.get("frames_per_decision_values") or ())

    return {
        "schema": SUMMARY_SCHEMA,
        "decisions": decisions,
        "report_rows": int(counts.get("report_rows") or 0),
        "skipped": int(counts.get("skipped") or 0),
        "verified_plans_total": plans_total,
        "query": {
            "statuses": list(QUERY_STATUSES),
            "candidates_per_decision": N_CAND,
            "entries": query_entries,
            "verified": query_verified,
            "unknown": query_unknown,
            "verified_fraction": round(query_verified / query_entries, 6)
            if query_entries
            else 0.0,
            "note": (
                "an entry is 'verified' only when verification returned a plan with that "
                "first action; every other candidate stays 'unknown' and is never 'dead'"
            ),
        },
        "survival": {
            "statuses": list(SURVIVAL_STATUSES),
            "total": plans_total,
            _ALIVE: alive,
            _DEAD: dead,
            _UNKNOWN: unknown,
            "fractions": {
                _ALIVE: round(alive / plans_total, 6) if plans_total else 0.0,
                _DEAD: round(dead / plans_total, 6) if plans_total else 0.0,
                _UNKNOWN: round(unknown / plans_total, 6) if plans_total else 0.0,
            },
            "note": (
                "counted per verified plan, not per decision: one decision can carry several "
                "verified plans (verify_k>1) and each keeps its own verdict"
            ),
        },
        "horizon_missing": {
            "decisions": horizon_missing,
            "fraction": round(horizon_missing / decisions, 6) if decisions else 0.0,
            "note": (
                "a decision whose row has no verification_horizon; recorded as missing, "
                "never as a pass, but it does not block verified_alive by itself"
            ),
        },
        "frames_per_decision": {
            "values": fps_values,
            "source": str(counts.get("frames_per_decision_source") or "not_found"),
        },
        "per_first_action": [
            {
                "action": action,
                "verified_plans": int(per_action.get(action, {}).get("verified_plans", 0)),
                _ALIVE: int(per_action.get(action, {}).get(_ALIVE, 0)),
                _DEAD: int(per_action.get(action, {}).get(_DEAD, 0)),
                _UNKNOWN: int(per_action.get(action, {}).get(_UNKNOWN, 0)),
            }
            for action in range(N_CAND)
        ],
        "mask_mismatch_decisions": int(counts.get("mask_mismatch_decisions") or 0),
        "decisions_without_verified_plans": int(
            counts.get("decisions_without_verified_plans") or 0
        ),
        "post_verify_scores_present": int(counts.get("post_verify_scores_present") or 0),
        "plan_signals": {
            "died_true": int(counts.get("died_true_plans") or 0),
            "died_false": int(counts.get("died_false_plans") or 0),
            "trajectory_matches_true": int(counts.get("trajectory_matches_true") or 0),
            "trajectory_matches_false": int(counts.get("trajectory_matches_false") or 0),
            "trajectory_matches_missing": int(
                counts.get("trajectory_matches_missing") or 0
            ),
            "note": (
                "died=False alone is not survival: only the plans that also advanced "
                "duration*frames_per_decision frames with trajectory_matches=True become "
                "verified_alive, so died_false can be larger than verified_alive"
            ),
        },
        "error_count": int(counts.get("error_count") or 0),
    }


# ---------------------------------------------------------------------------
# streaming conversion
# ---------------------------------------------------------------------------


def _read_report(row: Mapping[str, Any]) -> dict[str, Any]:
    """The report fields a label summary needs, and nothing heavier."""
    config = row.get("config") if isinstance(row.get("config"), Mapping) else {}
    picked = {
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
    return picked


def _frames_per_decision_from_report(report: Mapping[str, Any]) -> tuple[int | None, str]:
    """Derive the per-decision frame budget of the tape from the report.

    The v4.0 CLI writes ``decisions_per_decision_frames`` (``replan_decisions``,
    decision slots per commit) and ``committed_frames_per_decision``
    (``replan_decisions * decision_frames``), so their quotient is
    ``config.decision_frames`` — the number of frames one decision slot
    advances, which is what ``VerifiedPlan.frames_advanced`` is measured in
    (``verify.py`` steps two frames per slot).
    """
    slots = report.get("decisions_per_decision_frames")
    committed = report.get("committed_frames_per_decision")
    if isinstance(slots, int) and not isinstance(slots, bool) and slots > 0:
        if isinstance(committed, int) and not isinstance(committed, bool):
            if committed > 0 and committed % slots == 0:
                return committed // slots, (
                    "report.committed_frames_per_decision/report.decisions_per_decision_frames"
                )
    config = report.get("config")
    if isinstance(config, Mapping):
        frames = config.get("decision_frames")
        if isinstance(frames, int) and not isinstance(frames, bool) and frames > 0:
            return frames, "report.config.decision_frames"
    return None, "not_found_from_report"


def _iter_labels(
    path: str | Path,
    *,
    limit: int | None = None,
    frames_per_decision: int | None = None,
    counts: dict[str, Any] | None = None,
    meta: dict[str, Any] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield converted labels from a teacher JSONL, recording skips in ``counts``.

    This is the single conversion path shared by :func:`stream_convert` and the
    sample writer, so a sample can never be produced by different rules than the
    counts.  ``meta`` receives the report row (and the ``frames_per_decision``
    derived from it) once it has been seen.
    """
    source = Path(path)
    if not source.is_file():
        raise TeacherLabelError(f"{source}: input file does not exist")
    if limit is not None:
        limit = _int_field(limit, "limit", minimum=0)
    if counts is None:
        counts = _empty_counts()
    if meta is None:
        meta = {}
    report: Mapping[str, Any] | None = None
    report_frames: int | None = None
    report_frames_source = "not_found_from_report"
    if limit == 0:
        return
    with source.open("r", encoding="utf-8") as handle:
        line_no = 0
        try:
            for line_no, line in enumerate(handle, start=1):
                if limit is not None and counts["decisions"] >= limit:
                    break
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
                    if report is None:
                        report = decoded
                        report_frames, report_frames_source = (
                            _frames_per_decision_from_report(decoded)
                        )
                    continue
                effective_fps = (
                    frames_per_decision
                    if frames_per_decision is not None
                    else report_frames
                )
                try:
                    label = convert_teacher_row(decoded, frames_per_decision=effective_fps)
                except TeacherLabelError as exc:
                    _record_error(
                        counts, line_no, str(exc), decision=decoded.get("decision")
                    )
                    continue
                if label is None:  # pragma: no cover - report handled above
                    counts["report_rows"] += 1
                    continue
                if (
                    frames_per_decision is None
                    and report_frames is not None
                    and label["frames_per_decision"] is not None
                ):
                    # No budget was passed, so the value came from the report row.
                    label["frames_per_decision_source"] = report_frames_source
                _accumulate_label(counts, label)
                yield label
        except UnicodeDecodeError as exc:  # pragma: no cover - binary input
            raise TeacherLabelError(
                f"{source}: not valid UTF-8 near line {line_no + 1}: {exc}"
            ) from exc
    meta["report"] = report
    meta["frames_per_decision"] = report_frames
    meta["frames_per_decision_source"] = report_frames_source


def stream_convert(
    path: str | Path,
    out_path: str | Path | None = None,
    *,
    limit: int | None = None,
    frames_per_decision: int | None = None,
) -> dict[str, Any]:
    """Convert a teacher JSONL file to label JSONL, line by line.

    Report rows are counted and skipped (never written); blank lines, bad JSON
    and rows that fail :func:`convert_teacher_row` are counted in ``skipped``
    and recorded in ``errors``.  ``limit`` caps how many decision rows are
    converted — reading stops there, so ``decisions`` always equals the number
    of label rows produced (and written, when ``out_path`` is given).

    Returns the JSON-ready counts (``decisions``, ``report_rows``, ``skipped``,
    ``alive``/``dead``/``unknown`` per verified plan, ``horizon_missing``,
    ``verified_plans_total``, query coverage, ``per_first_action``,
    ``frames_per_decision_values``, recorded ``errors``).
    """
    source = Path(path)
    if not source.is_file():
        raise TeacherLabelError(f"{source}: input file does not exist")
    destination = None if out_path is None else Path(out_path)
    if destination is not None:
        destination.parent.mkdir(parents=True, exist_ok=True)

    counts = _empty_counts()
    meta: dict[str, Any] = {}
    handle_out = (
        destination.open("w", encoding="utf-8") if destination is not None else None
    )
    try:
        for label in _iter_labels(
            source,
            limit=limit,
            frames_per_decision=frames_per_decision,
            counts=counts,
            meta=meta,
        ):
            if handle_out is not None:
                handle_out.write(json.dumps(label, ensure_ascii=False) + "\n")
                counts["written"] += 1
    finally:
        if handle_out is not None:
            handle_out.close()

    payload = _json_counts(counts)
    payload["source"] = str(source)
    if meta.get("report") is not None:
        payload["report"] = _read_report(meta["report"])
    return payload


#: Decision-level survival classes the sample writer stratifies over.
_SAMPLE_CLASSES: tuple[str, ...] = ("alive", "dead", "unknown")


def _row_survival_class(label: Mapping[str, Any]) -> str:
    """Classify one label by its strongest verified-plan verdict."""
    statuses = [str(plan.get("survival_status")) for plan in label.get("verified") or []]
    if _DEAD in statuses:
        return "dead"
    if _ALIVE in statuses:
        return "alive"
    return "unknown"


def _write_sample(
    source: str | Path, destination: str | Path, limit: int
) -> dict[str, Any]:
    """Write a deterministic, survival-stratified sample of converted labels.

    Every decision-level class (alive / dead / unknown) present in the stream
    gets an equal share of ``limit``; unused quota is filled from the remaining
    rows in class order, and the written rows are sorted by ``decision``.  The
    selection depends only on the input file and ``limit``, so re-running it
    reproduces the same bytes.
    """
    limit = _int_field(limit, "limit", minimum=1)
    buckets: dict[str, list[dict[str, Any]]] = {key: [] for key in _SAMPLE_CLASSES}
    for label in _iter_labels(source):
        if all(len(bucket) >= limit for bucket in buckets.values()):
            break
        key = _row_survival_class(label)
        if len(buckets[key]) < limit:
            buckets[key].append(label)

    present = [key for key in _SAMPLE_CLASSES if buckets[key]]
    quotas = {key: 0 for key in present}
    if present:
        share, extra = divmod(limit, len(present))
        for index, key in enumerate(present):
            quotas[key] = share + (1 if index < extra else 0)
    selected: list[dict[str, Any]] = []
    for key in present:
        selected.extend(buckets[key][: quotas[key]])
    leftover = limit - len(selected)
    for key in present:
        if leftover <= 0:
            break
        extra_rows = buckets[key][quotas[key] : quotas[key] + leftover]
        selected.extend(extra_rows)
        leftover -= len(extra_rows)
    selected.sort(key=lambda label: int(label["decision"]))

    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8") as handle:
        for label in selected:
            handle.write(json.dumps(label, ensure_ascii=False) + "\n")
    return {
        "path": str(destination),
        "rows": len(selected),
        "limit": limit,
        "sha256": _sha256_file(destination) if destination.is_file() else None,
        "classes": {
            key: sum(1 for label in selected if _row_survival_class(label) == key)
            for key in _SAMPLE_CLASSES
        },
        "selection": (
            "deterministic: equal quota per decision-level survival class present in the "
            "stream, unused quota filled in class order, rows sorted by decision"
        ),
    }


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


# ---------------------------------------------------------------------------
# evidence summary
# ---------------------------------------------------------------------------


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _not_claimed() -> list[str]:
    return [
        "not a G410-1 result: this is the WP02.3 label contract and an offline "
        "conversion of one existing teacher JSONL; no gate, threshold or release "
        "check is evaluated or satisfied here",
        "not a new dataset: the input is the existing seed 1000 / mode fast / stage 0 "
        "teacher JSONL; nothing was launched, recorded, trained or collected",
        "not a capability conclusion: no win rate, survival rate, teacher strength or "
        "policy quality is claimed from these label counts",
        "not a rewrite of D1: .tmp_v400_d1 shards, the v4.0 writer and the WP02.1 audit "
        "are untouched; this file only defines what a new label row must carry",
    ]


def _limits_note(report: Mapping[str, Any] | None) -> list[str]:
    limits = [
        "survival_status is decided per verified plan, never per first action: two plans "
        "with the same first_action stay two plans with two verdicts",
        "verified_alive needs trajectory_matches=True and frames_advanced >= "
        "duration*frames_per_decision; rows that fail either are 'unknown', which is "
        "strictly weaker than the engine's died flag, not a contradiction of it",
        "query_status='unknown' means verification never asked about that candidate; it "
        "is not a death and not a survival",
    ]
    if report is not None:
        config = report.get("config") if isinstance(report.get("config"), Mapping) else {}
        verify_k = config.get("verify_k")
        if verify_k is not None:
            limits.append(
                f"the source run used verify_k={verify_k}, so most decisions carry a "
                "single verified plan and the multi-plan path is covered by synthetic "
                "tests, not by this sample"
            )
    if report is not None and report.get("deaths_observed") == 0:
        limits.append(
            "the source run observed 0 deaths, so verified_dead=0 here is a property of "
            "this sample, not evidence that the label contract cannot express death"
        )
    return limits


def build_summary(
    path: str | Path,
    *,
    sample_path: str | Path | None = None,
    sample_limit: int = 100,
    command: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Convert ``path`` fully, write the bounded sample, return the summary payload."""
    source = Path(path)
    if not source.is_file():
        raise TeacherLabelError(f"{source}: input file does not exist")
    sample_limit = _int_field(sample_limit, "sample_limit", minimum=0)

    counts = stream_convert(source)
    if counts["decisions"] == 0 and counts["report_rows"] == 0:
        raise TeacherLabelError(f"{source}: no usable row (decisions=0, report_rows=0)")

    sample: dict[str, Any] | None = None
    if sample_path is not None and sample_limit > 0:
        sample = _write_sample(source, Path(sample_path), sample_limit)

    labels = summarize(counts)
    report = counts.get("report")
    report_decisions = None if report is None else report.get("decisions")
    consistency = {
        "report_decisions": report_decisions,
        "converted_decisions": counts["decisions"],
        "decisions_match_report": report_decisions == counts["decisions"],
        "report_deaths_observed": None if report is None else report.get("deaths_observed"),
        "verified_dead_plans": counts["dead"],
        "deaths_match_report": (
            None
            if report is None
            else report.get("deaths_observed") == counts["dead"]
        ),
    }
    alive_actions = [
        item["action"] for item in labels["per_first_action"] if item["verified_alive"]
    ]
    diagnostics = {
        "alive_first_actions": alive_actions,
        "alive_only_for_action_0": alive_actions == [0],
        "alive_equals_trajectory_matches_true": (
            labels["survival"][_ALIVE] == labels["plan_signals"]["trajectory_matches_true"]
        ),
        "note": (
            "checked derivations only: which first actions ever earned verified_alive, and "
            "whether every verified_alive plan is exactly a trajectory_matches=True plan"
        ),
    }
    return {
        "schema": SUMMARY_SCHEMA,
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "tool": {
            "module": "touhou_rl.v410.teacher_labels",
            "version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "command": list(command) if command is not None else None,
        },
        "source": {
            "path": str(source),
            "sha256": _sha256_file(source),
            "bytes": source.stat().st_size,
            "report_rows": counts["report_rows"],
            "decisions": counts["decisions"],
            "skipped": counts["skipped"],
        },
        "report": report,
        "labels": labels,
        "counts": counts,
        "sample": sample,
        "consistency": consistency,
        "diagnostics": diagnostics,
        "d1_contract_delta": {
            "reference": (
                "Document/Update/Alpha/v4.1.0/evidence/WP02/audit.json (WP02.1), which "
                "measured the D1 rows this contract replaces"
            ),
            "d1_dropped_verified_fields": [
                "died",
                "events",
                "frames_advanced",
                "max_position_error",
                "trajectory_matches",
            ],
            "d1_could_recheck_survival": False,
            "added_label_fields": [
                "query_status",
                "survival_status",
                "verified",
                "raw_geo_score",
                "post_verify_scores",
                "source_horizon",
                "horizon_missing",
                "frames_per_decision",
                "verified_mask_means",
            ],
            "fix": (
                "the verified list is carried verbatim (died/death_frame/frames_advanced/"
                "trajectory_matches stay checkable) and survival_status is derived from it "
                "fail-closed, instead of being inferred from verified_mask"
            ),
        },
        "score_semantics": {
            "row_field": "geo_score",
            "is_post_verification": True,
            "unverified_discount_code_default": UNVERIFIED_DISCOUNT,
            "unverified_discount_source": (
                "touhou_rl/v400/teacher/config.py Weights.unverified_discount, applied by "
                "decide.py before the row is written"
            ),
            "post_verify_scores_present": labels["post_verify_scores_present"],
            "note": (
                "geo_score already carries the verified plan scores and the discount on "
                "unverified candidates; post_verify_scores is emitted only when a row "
                "states that discount itself, so it stays null here and no per-row "
                "assumption is made"
            ),
        },
        "not_claimed": _not_claimed(),
        "limits": _limits_note(report),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.teacher_labels",
        description=(
            "WP02.3 teacher label contract: convert a teacher JSONL into label rows that "
            "keep the engine verdict (died/frames_advanced/trajectory_matches) and tag "
            "verified_mask as 'verification ran', not as survival. Offline only: never "
            "launches the game, trains or collects."
        ),
    )
    parser.add_argument("--input", type=Path, required=True, help="teacher JSONL to read")
    parser.add_argument("--summary", type=Path, default=None, help="write the summary JSON here")
    parser.add_argument("--sample", type=Path, default=None, help="write converted label rows here")
    parser.add_argument(
        "--sample-limit",
        type=int,
        default=100,
        metavar="N",
        help="maximum label rows written to --sample (default: 100)",
    )
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns 0 (converted cleanly) or 2/3 (fail-closed)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = [
        "python",
        "-m",
        "touhou_rl.v410.teacher_labels",
        *(list(argv) if argv is not None else list(sys.argv[1:])),
    ]
    if args.input is None or not Path(args.input).is_file():
        print(
            f"teacher_labels: FAILED (fail-closed): input not found: {args.input}",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if args.sample_limit < 0:
        print(
            "teacher_labels: FAILED (fail-closed): --sample-limit must be >= 0",
            file=sys.stderr,
        )
        return EXIT_INPUT_MISSING
    if args.sample is not None and args.sample_limit == 0:
        print(
            "teacher_labels: FAILED (fail-closed): --sample given with --sample-limit 0",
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
    except TeacherLabelError as exc:
        print(f"teacher_labels: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_CONVERT_FAILED

    if args.summary is not None:
        args.summary.parent.mkdir(parents=True, exist_ok=True)
        with args.summary.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")

    labels = payload["labels"]
    if not args.quiet:
        print(
            "teacher_labels: decisions={decisions} report_rows={reports} skipped={skipped} "
            "alive={alive} dead={dead} unknown={unknown} horizon_missing={horizon} "
            "verified_plans={plans} query_verified={qv} query_unknown={qu}".format(
                decisions=labels["decisions"],
                reports=labels["report_rows"],
                skipped=labels["skipped"],
                alive=labels["survival"][_ALIVE],
                dead=labels["survival"][_DEAD],
                unknown=labels["survival"][_UNKNOWN],
                horizon=labels["horizon_missing"]["decisions"],
                plans=labels["verified_plans_total"],
                qv=labels["query"]["verified"],
                qu=labels["query"]["unknown"],
            )
        )
        if args.summary is not None:
            print(f"teacher_labels: summary -> {args.summary}")
        if payload.get("sample"):
            print(
                "teacher_labels: sample -> {path} ({rows} rows, sha256={sha})".format(
                    path=payload["sample"]["path"],
                    rows=payload["sample"]["rows"],
                    sha=payload["sample"]["sha256"],
                )
            )
    if labels["skipped"] > 0:
        examples = payload["counts"]["errors"][:5]
        print(
            "teacher_labels: FAILED (fail-closed): {skipped} line(s) skipped, first: {examples}".format(
                skipped=labels["skipped"], examples=examples
            ),
            file=sys.stderr,
        )
        return EXIT_CONVERT_FAILED
    if labels["decisions"] == 0:
        print(
            "teacher_labels: FAILED (fail-closed): no decision row was converted",
            file=sys.stderr,
        )
        return EXIT_CONVERT_FAILED
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
