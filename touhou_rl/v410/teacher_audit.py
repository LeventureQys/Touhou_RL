"""v4.1.0 WP02.1 — teacher-label semantics and auditability (read-only).

This module answers one question only:

    *What do the D1 ``labels.jsonl`` rows actually say, and what can they not
    say?*

It never launches the game, trains, collects data or writes to the corpus.  The
input is the read-only D1 shard tree
(``.tmp_v400_d1/d1/shards/<shard>/labels.jsonl``); the output is JSON evidence
plus a static, reproducible reading of the teacher code that produced it.

Why this exists
---------------
WP02 of ``Document/Update/Alpha/v4.1.0/README.md`` asks (item 2) for every
verified plan's ``died`` / ``frames_advanced`` / verification horizon /
``trajectory_matches`` / mask to be checked.  ``verify.py`` computes all of
those on ``VerifiedPlan``; the D1 writer
(:meth:`touhou_rl.v400.teacher.obs.TeacherObsShardWriter._label_row`) persists
only ``chosen_plan`` (a ``search.Plan``, which has no ``died``).  The audit
measures that gap instead of assuming it away:

* :func:`audit_label_rows` — pure function over an iterable of decoded rows;
* :func:`audit_shard` — streaming, fail-closed JSONL reader for one shard;
* :func:`audit_corpus` — per-shard + per-stage aggregation for a sample set;
* :func:`code_semantics_report` — static block/regex reading of ``decide.py``,
  ``verify.py``, ``search.py`` and ``obs.py`` that pins the semantics each
  statistic is interpreted with, including the source constants.

Fail-closed rules
-----------------
* a bad JSON line, a blank line, or a truncated final line raises
  :class:`TeacherAuditError` with the file and 1-based line number;
* a missing/changed-type *required* row field raises (the audit never guesses);
* a missing *diagnostic* field (``died``, ``frames_advanced``,
  ``trajectory_matches``, ``verification_horizon``, ...) is recorded as
  ``absent`` — never as a pass;
* the code-semantics claims must all hold, otherwise
  ``code_semantics["ok"] is False`` and the CLI exits 3.

Nothing here is a capability or gate result.  See the ``not_claimed`` block the
CLI writes into ``audit.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from touhou_rl.v410 import __version__ as PACKAGE_VERSION

__all__ = [
    "AUDIT_SCHEMA",
    "CODE_SEMANTICS_SCHEMA",
    "DEFAULT_STAGES",
    "DECISION_FRAMES",
    "EXIT_AUDIT_FAILED",
    "EXIT_OK",
    "MARGIN_CAP",
    "N_CAND",
    "REPLAN_DECISIONS",
    "ROWS_SCHEMA",
    "TeacherAuditError",
    "UNVERIFIED_DISCOUNT",
    "audit_corpus",
    "audit_label_rows",
    "audit_shard",
    "build_audit_payload",
    "code_semantics_report",
    "main",
    "resolve_shard_dirs",
]

#: Schema of the evidence file written by the CLI.
AUDIT_SCHEMA = "v410-teacher-audit/1"
#: Schema of the per-rows/per-shard statistics dict.
ROWS_SCHEMA = "v410-teacher-audit-rows/1"
#: Schema of the static code-semantics block.
CODE_SEMANTICS_SCHEMA = "v410-teacher-code-semantics/1"

EXIT_OK = 0
EXIT_AUDIT_FAILED = 3

# --- constants mirrored from touhou_rl.v400.teacher ------------------------
#: ``touhou_rl.v400.teacher.config.N_CAND``.
N_CAND = 18
#: ``touhou_rl.v400.teacher.config.DECISION_FRAMES`` (logic frames per label).
DECISION_FRAMES = 2
#: ``TeacherConfig.replan_decisions`` default: one CLI decision commits two
#: ``DECISION_FRAMES`` blocks.
REPLAN_DECISIONS = 2
#: ``search.MARGIN_CAP`` / ``Weights.margin_cap``: the margin term saturates.
MARGIN_CAP = 16.0
#: ``config.Weights.unverified_discount``: subtracted from every unverified
#: finite score before the row is written.
UNVERIFIED_DISCOUNT = 5.0
#: ``REPLAY_FRAME_EVENT_PLAYER_HIT`` (``touhou_rl/v400/labels/events.py``); the
#: same word is written to the row as ``frame_event_flags``.
PLAYER_HIT_FLAG = 0x0002

#: ``config.py`` / ``obs.py`` derive ``frames_per_decision = replan x frames``.
EXPECTED_FRAMES_PER_DECISION = REPLAN_DECISIONS * DECISION_FRAMES

REPO_ROOT = Path(__file__).resolve().parents[2]
DECIDE_PATH = "touhou_rl/v400/teacher/decide.py"
VERIFY_PATH = "touhou_rl/v400/teacher/verify.py"
SEARCH_PATH = "touhou_rl/v400/teacher/search.py"
OBS_PATH = "touhou_rl/v400/teacher/obs.py"
CONFIG_PATH = "touhou_rl/v400/teacher/config.py"
EVENTS_PATH = "touhou_rl/v400/labels/events.py"

#: Stages the WP02.1 sample has to cover (spec: ``0/1/3/6/7``).
DEFAULT_STAGES = (0, 1, 3, 6, 7)

#: Row fields the audit refuses to run without.  A producer that drops one of
#: these has changed the label schema, so the statistics would be meaningless.
REQUIRED_ROW_FIELDS: tuple[str, ...] = (
    "kind",
    "decision",
    "frame",
    "decision_frame",
    "frames_per_decision",
    "decision_frames",
    "scores",
    "verified_mask",
    "verified_count",
    "bomb",
    "margin",
    "chosen_plan",
    "stage",
    "difficulty",
    "channel",
    "frame_event_flags",
)

#: Diagnostic fields WP02 item 2 needs.  Absence is *recorded*, never a pass.
PROBE_FIELDS: tuple[str, ...] = (
    "died",
    "frames_advanced",
    "trajectory_matches",
    "verification_horizon",
    "horizon",
    "verify_k",
    "verified_plans",
    "verified",
    "query_status",
    "survival_status",
    "events",
    "death_frame",
    "timing_ms",
    "extra",
)

#: Same diagnostics looked for *inside* ``chosen_plan``.
CHOSEN_PLAN_PROBE_FIELDS: tuple[str, ...] = (
    "died",
    "frames_advanced",
    "trajectory_matches",
    "verification_horizon",
)

#: ``chosen_plan`` keys without which the plan cannot be interpreted.
REQUIRED_CHOSEN_PLAN_FIELDS: tuple[str, ...] = ("first_action", "verified", "death_frame")

#: ``chosen_plan`` keys that are recorded but optional (older/newer producer).
OPTIONAL_CHOSEN_PLAN_FIELDS: tuple[str, ...] = (
    "duration",
    "slots",
    "score",
    "margin",
    "end_xy",
    "geo_score",
)

#: Row fields hashed into the "label content" stream fingerprint.  Provenance
#: (``obs``, hashes, ``start_frame``, ``frame_event_flags``) is excluded on
#: purpose: two seeds of the same stage share label content but not hashes.
STREAM_FIELDS: tuple[str, ...] = (
    "decision",
    "decision_frame",
    "frames_per_decision",
    "decision_frames",
    "scores",
    "verified_mask",
    "verified_count",
    "bomb",
    "margin",
    "chosen_plan",
    "stage",
    "difficulty",
)


class TeacherAuditError(RuntimeError):
    """A fail-closed audit failure (bad row, bad shard, changed code anchor)."""

    def __init__(self, message: str, *, path: str | Path | None = None,
                 line: int | None = None) -> None:
        self.path = None if path is None else str(path)
        self.line = None if line is None else int(line)
        where = ""
        if self.path is not None:
            where = f"{self.path}:"
        if self.line is not None:
            where += f"{self.line}:"
        super().__init__(f"{where} {message}" if where else message)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _percentile(sorted_values: Sequence[float], q: float) -> float | None:
    """Nearest-rank percentile (deterministic, no numpy required)."""
    if not sorted_values:
        return None
    index = int(round(q * (len(sorted_values) - 1)))
    index = max(0, min(len(sorted_values) - 1, index))
    return float(sorted_values[index])


def _summary(values: Sequence[float], *, digits: int = 6) -> dict[str, Any]:
    """count/min/max/mean/median/p10/p90 for a list of finite floats."""
    if not values:
        return {"count": 0, "min": None, "max": None, "mean": None,
                "median": None, "p10": None, "p90": None}
    ordered = sorted(float(value) for value in values)
    return {
        "count": len(ordered),
        "min": round(ordered[0], digits),
        "max": round(ordered[-1], digits),
        "mean": round(sum(ordered) / len(ordered), digits),
        "median": round(_percentile(ordered, 0.5), digits),
        "p10": round(_percentile(ordered, 0.1), digits),
        "p90": round(_percentile(ordered, 0.9), digits),
    }


def _counts(counter: Mapping[Any, int]) -> dict[str, int]:
    """A JSON-safe view of a Counter (numeric keys sorted numerically)."""

    def key(value: Any) -> tuple[int, Any]:
        try:
            return (0, float(value))
        except (TypeError, ValueError):
            return (1, str(value))

    return {str(item): int(counter[item]) for item in sorted(counter, key=key)}


def _presence(present: int, absent: int) -> dict[str, Any]:
    if present and absent:
        status = "partial"
    elif present:
        status = "present"
    else:
        status = "absent"
    return {"present_rows": int(present), "absent_rows": int(absent), "status": status}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# row decoding (fail-closed)
# ---------------------------------------------------------------------------


def _require_field(row: Mapping[str, Any], field: str, *, path: str, line: int) -> Any:
    if field not in row:
        raise TeacherAuditError(
            f"label row is missing required field {field!r}", path=path, line=line
        )
    return row[field]


def _require_int(row: Mapping[str, Any], field: str, *, path: str, line: int) -> int:
    value = _require_field(row, field, path=path, line=line)
    if not _is_int(value):
        raise TeacherAuditError(
            f"field {field!r} must be an int, got {type(value).__name__} {value!r}",
            path=path,
            line=line,
        )
    return int(value)


def _require_scores(row: Mapping[str, Any], *, path: str, line: int) -> list[float]:
    value = _require_field(row, "scores", path=path, line=line)
    if not isinstance(value, list) or len(value) != N_CAND:
        raise TeacherAuditError(
            f"'scores' must be a list of {N_CAND} numbers, got {value!r}", path=path, line=line
        )
    out: list[float] = []
    for index, item in enumerate(value):
        if not _is_number(item):
            raise TeacherAuditError(
                f"'scores[{index}]' is not a number: {item!r}", path=path, line=line
            )
        out.append(float(item))
    return out


def _require_mask(row: Mapping[str, Any], *, path: str, line: int) -> list[bool]:
    value = _require_field(row, "verified_mask", path=path, line=line)
    if not isinstance(value, list) or len(value) != N_CAND:
        raise TeacherAuditError(
            f"'verified_mask' must be a list of {N_CAND} booleans, got {value!r}",
            path=path,
            line=line,
        )
    out: list[bool] = []
    for index, item in enumerate(value):
        if not isinstance(item, bool):
            raise TeacherAuditError(
                f"'verified_mask[{index}]' is not a bool: {item!r}", path=path, line=line
            )
        out.append(item)
    return out


def _require_chosen_plan(
    row: Mapping[str, Any], *, path: str, line: int
) -> tuple[dict[str, Any] | None, Counter]:
    value = _require_field(row, "chosen_plan", path=path, line=line)
    missing: Counter = Counter()
    if value is None:
        return None, missing
    if not isinstance(value, Mapping):
        raise TeacherAuditError(
            f"'chosen_plan' must be an object or null, got {type(value).__name__}",
            path=path,
            line=line,
        )
    for field in REQUIRED_CHOSEN_PLAN_FIELDS:
        if field not in value:
            raise TeacherAuditError(
                f"'chosen_plan' is missing required field {field!r}", path=path, line=line
            )
    for field in OPTIONAL_CHOSEN_PLAN_FIELDS:
        if field not in value:
            missing[field] += 1
    first_action = value["first_action"]
    if not _is_int(first_action) or not 0 <= int(first_action) < N_CAND:
        raise TeacherAuditError(
            f"'chosen_plan.first_action' must be an int in [0, {N_CAND}), got {first_action!r}",
            path=path,
            line=line,
        )
    if not isinstance(value["verified"], bool):
        raise TeacherAuditError(
            f"'chosen_plan.verified' must be a bool, got {value['verified']!r}",
            path=path,
            line=line,
        )
    death_frame = value["death_frame"]
    if death_frame is not None and not _is_int(death_frame):
        raise TeacherAuditError(
            f"'chosen_plan.death_frame' must be null or an int, got {death_frame!r}",
            path=path,
            line=line,
        )
    return dict(value), missing


def _row_signature(row: Mapping[str, Any]) -> bytes:
    """8-byte fingerprint of the row's *label content* (provenance excluded)."""
    payload = json.dumps(
        [row.get(field) for field in STREAM_FIELDS], sort_keys=True, default=str
    )
    return hashlib.blake2b(payload.encode("utf-8"), digest_size=8).digest()


# ---------------------------------------------------------------------------
# accumulator
# ---------------------------------------------------------------------------


class _Accumulator:
    """Streaming per-row statistics.  ``add`` never keeps the row itself."""

    def __init__(self, *, shard: str | None = None) -> None:
        self.shard = shard
        self.rows = 0
        self.kinds: Counter = Counter()
        self.stages: Counter = Counter()
        self.difficulties: Counter = Counter()
        self.channels: Counter = Counter()

        self.verified_count: Counter = Counter()
        self.verified_count_mismatch = 0
        self.mask_true_total = 0
        self.rows_with_verified = 0
        self.rows_without_verified = 0

        self.plan_null = 0
        self.plan_present = 0
        self.plan_verified_true = 0
        self.plan_verified_false = 0
        self.plan_death_null = 0
        self.plan_death_nonnull = 0
        self.plan_verified_true_death_nonnull = 0
        self.plan_verified_false_death_nonnull = 0
        self.plan_first_action_matches_true = 0
        self.plan_first_action_matches_false = 0
        self.plan_missing_keys: Counter = Counter()
        self.plan_death_frames: list[float] = []

        self.margin_null = 0
        self.margin_nan = 0
        self.margin_saturated = 0
        self.margin_values: list[float] = []
        self.margin_distinct: set[float] = set()

        self.bomb: Counter = Counter()
        self.bomb_flags: Counter = Counter()
        self.bomb_without_player_hit = 0
        self.bomb_with_player_hit = 0
        self.bomb_flags_unavailable = 0
        self.bomb_rows_with_verified = 0
        self.bomb_rows_death_frame_nonnull = 0

        self.score_nan = 0
        self.score_pos_inf = 0
        self.score_neg_inf = 0
        self.rows_with_non_finite = 0
        self.scores_incomplete = 0
        self.gap_values: list[float] = []
        self.exact_ties = 0
        self.near_ties = 0
        self.top1: Counter = Counter()
        self.top1_is_verified = 0
        self.top1_is_unverified = 0
        self.single_verified_rows = 0
        self.single_verified_min_gap: float | None = None
        self.single_verified_below_discount = 0

        self.frames_per_decision: Counter = Counter()
        self.decision_frames: Counter = Counter()
        self.frames_pairs: Counter = Counter()
        self.frames_naive_equal = 0
        self.frames_naive_unequal = 0
        self.replan_factors: Counter = Counter()
        self.frames_relation_holds = 0
        self.frames_relation_violated = 0
        self.label_frames_mismatch = 0
        self.label_frames_checked = 0
        self.obs_present = 0
        self.frame_equals_decision_frame = 0
        self.frame_differs_from_decision_frame = 0
        self.stride_checked = 0
        self.stride_mismatch = 0
        self.stride_non_monotonic = 0
        self.stride_deltas: Counter = Counter()
        self.decision_id_checked = 0
        self.decision_id_mismatch = 0

        self.probe_present: Counter = Counter()
        self.plan_probe_present: Counter = Counter()
        self.row_keys: set[str] = set()
        self.plan_keys: set[str] = set()
        self.problems: Counter = Counter()

        self.row_hashes: list[bytes] = []
        self._stream = hashlib.sha256()

        self._prev_decision_frame: int | None = None
        self._prev_frames_per_decision: int | None = None
        self._prev_decision: int | None = None

    # -- ingest ----------------------------------------------------------
    def add(self, row: Any, *, path: str = "<rows>", line: int = 0) -> None:
        if not isinstance(row, Mapping):
            raise TeacherAuditError(
                f"label row must be a JSON object, got {type(row).__name__}", path=path, line=line
            )
        for field in REQUIRED_ROW_FIELDS:
            _require_field(row, field, path=path, line=line)

        kind = row["kind"]
        if not isinstance(kind, str):
            raise TeacherAuditError(f"'kind' must be a string, got {kind!r}", path=path, line=line)
        scores = _require_scores(row, path=path, line=line)
        mask = _require_mask(row, path=path, line=line)
        verified_count = _require_int(row, "verified_count", path=path, line=line)
        bomb = _require_int(row, "bomb", path=path, line=line)
        if bomb not in (0, 1):
            raise TeacherAuditError(
                f"'bomb' must be 0 or 1, got {bomb}", path=path, line=line
            )
        stage = _require_int(row, "stage", path=path, line=line)
        difficulty = _require_int(row, "difficulty", path=path, line=line)
        frame = _require_int(row, "frame", path=path, line=line)
        decision_frame = _require_int(row, "decision_frame", path=path, line=line)
        decision = _require_int(row, "decision", path=path, line=line)
        frames_per_decision = _require_int(row, "frames_per_decision", path=path, line=line)
        decision_frames = _require_int(row, "decision_frames", path=path, line=line)
        if frames_per_decision <= 0 or decision_frames <= 0:
            raise TeacherAuditError(
                f"frames_per_decision/decision_frames must be positive, got "
                f"{frames_per_decision}/{decision_frames}",
                path=path,
                line=line,
            )
        flags = row["frame_event_flags"]
        if flags is not None and not _is_int(flags):
            raise TeacherAuditError(
                f"'frame_event_flags' must be null or an int, got {flags!r}", path=path, line=line
            )
        channel = row["channel"]
        if not isinstance(channel, str):
            raise TeacherAuditError(
                f"'channel' must be a string, got {channel!r}", path=path, line=line
            )
        margin = row["margin"]
        if margin is not None and not _is_number(margin):
            raise TeacherAuditError(
                f"'margin' must be null or a number, got {margin!r}", path=path, line=line
            )
        plan, plan_missing = _require_chosen_plan(row, path=path, line=line)

        self.rows += 1
        self.kinds[kind] += 1
        if kind != "decision":
            self.problems["unexpected_row_kind"] += 1
        self.stages[stage] += 1
        self.difficulties[difficulty] += 1
        self.channels[channel] += 1
        self.row_keys.update(str(key) for key in row)

        for field in PROBE_FIELDS:
            if field in row:
                self.probe_present[field] += 1
        for field in CHOSEN_PLAN_PROBE_FIELDS:
            if plan is not None and field in plan:
                self.plan_probe_present[field] += 1

        # verified_mask / verified_count
        mask_true = sum(1 for item in mask if item)
        self.mask_true_total += mask_true
        self.verified_count[verified_count] += 1
        if verified_count != mask_true:
            self.verified_count_mismatch += 1
            self.problems["verified_count_mismatch"] += 1
        if mask_true:
            self.rows_with_verified += 1
        else:
            self.rows_without_verified += 1

        # chosen_plan
        if plan is None:
            self.plan_null += 1
        else:
            self.plan_present += 1
            self.plan_keys.update(str(key) for key in plan)
            self.plan_missing_keys.update(plan_missing)
            death_frame = plan["death_frame"]
            first = int(plan["first_action"])
            verified = bool(plan["verified"])
            if verified:
                self.plan_verified_true += 1
            else:
                self.plan_verified_false += 1
                self.problems["chosen_plan_not_verified"] += 1
            if death_frame is None:
                self.plan_death_null += 1
            else:
                self.plan_death_nonnull += 1
                self.plan_death_frames.append(float(death_frame))
                if verified:
                    self.plan_verified_true_death_nonnull += 1
                else:
                    self.plan_verified_false_death_nonnull += 1
            if bool(mask[first]) == verified:
                self.plan_first_action_matches_true += 1
            else:
                self.plan_first_action_matches_false += 1
                self.problems["chosen_plan_mask_disagreement"] += 1

        # margin
        if margin is None:
            self.margin_null += 1
        else:
            value = float(margin)
            if value != value:
                self.margin_nan += 1
                self.problems["margin_nan"] += 1
            else:
                self.margin_values.append(value)
                self.margin_distinct.add(round(value, 6))
                if abs(value - MARGIN_CAP) <= 1e-9:
                    self.margin_saturated += 1
        self.bomb[bomb] += 1
        if bomb == 1:
            player_hit = flags is not None and bool(int(flags) & PLAYER_HIT_FLAG)
            self.bomb_flags[flags] += 1
            if flags is None:
                self.bomb_flags_unavailable += 1
            if player_hit:
                self.bomb_with_player_hit += 1
            else:
                self.bomb_without_player_hit += 1
            if mask_true:
                self.bomb_rows_with_verified += 1
            if plan is not None and plan["death_frame"] is not None:
                self.bomb_rows_death_frame_nonnull += 1

        # scores: non-finite accounting + top1-top2 gap
        finite = [value for value in scores if math.isfinite(value)]
        row_nan = sum(1 for value in scores if value != value)
        row_pos = sum(1 for value in scores if value == math.inf)
        row_neg = sum(1 for value in scores if value == -math.inf)
        self.score_nan += row_nan
        self.score_pos_inf += row_pos
        self.score_neg_inf += row_neg
        if row_nan or row_pos or row_neg:
            self.rows_with_non_finite += 1
        if len(finite) < N_CAND:
            self.problems["scores_non_finite"] += 1
        if len(finite) < 2:
            self.scores_incomplete += 1
            self.top1[scores.index(max(finite)) if finite else -1] += 1
        else:
            ordered = sorted(finite, reverse=True)
            gap = ordered[0] - ordered[1]
            self.gap_values.append(gap)
            if gap == 0.0:
                self.exact_ties += 1
            elif gap <= 1e-6:
                self.near_ties += 1
            top1_index = scores.index(ordered[0])
            self.top1[top1_index] += 1
            if mask[top1_index]:
                self.top1_is_verified += 1
            else:
                self.top1_is_unverified += 1
            if mask_true == 1:
                self.single_verified_rows += 1
                if self.single_verified_min_gap is None or gap < self.single_verified_min_gap:
                    self.single_verified_min_gap = gap
                if gap < UNVERIFIED_DISCOUNT - 1e-6:
                    self.single_verified_below_discount += 1
                    self.problems["gap_below_unverified_discount"] += 1

        # frames: the two fields are a product, not two names for one number
        self.frames_per_decision[frames_per_decision] += 1
        self.decision_frames[decision_frames] += 1
        self.frames_pairs[f"{frames_per_decision}/{decision_frames}"] += 1
        if frames_per_decision == decision_frames:
            self.frames_naive_equal += 1
        else:
            self.frames_naive_unequal += 1
        if frames_per_decision % decision_frames:
            self.replan_factors["non_integer"] += 1
            self.frames_relation_violated += 1
            self.problems["frames_relation_violated"] += 1
        else:
            factor = frames_per_decision // decision_frames
            self.replan_factors[factor] += 1
            if factor == REPLAN_DECISIONS:
                self.frames_relation_holds += 1
            else:
                self.frames_relation_violated += 1
                self.problems["frames_relation_violated"] += 1

        obs = row.get("obs")
        if isinstance(obs, Mapping):
            self.obs_present += 1
            label_frames = obs.get("label_frames")
            if isinstance(label_frames, list):
                self.label_frames_checked += 1
                if len(label_frames) != decision_frames:
                    self.label_frames_mismatch += 1
                    self.problems["label_frames_length_mismatch"] += 1
            else:
                self.problems["obs_label_frames_missing"] += 1
        else:
            self.problems["obs_missing"] += 1

        if frame == decision_frame:
            self.frame_equals_decision_frame += 1
        else:
            self.frame_differs_from_decision_frame += 1

        # decision stride: does decision_frame actually advance by the declared
        # frames_per_decision?  (row-level check, consecutive rows only)
        if self._prev_decision_frame is not None and self._prev_frames_per_decision is not None:
            delta = decision_frame - self._prev_decision_frame
            self.stride_checked += 1
            self.stride_deltas[delta] += 1
            if delta <= 0:
                self.stride_non_monotonic += 1
                self.problems["decision_frame_not_monotonic"] += 1
            elif delta != self._prev_frames_per_decision:
                self.stride_mismatch += 1
                self.problems["decision_frame_stride_mismatch"] += 1
        if self._prev_decision is not None:
            self.decision_id_checked += 1
            if decision != self._prev_decision + 1:
                self.decision_id_mismatch += 1
                self.problems["decision_id_not_contiguous"] += 1
        self._prev_decision_frame = decision_frame
        self._prev_frames_per_decision = frames_per_decision
        self._prev_decision = decision

        digest = _row_signature(row)
        self.row_hashes.append(digest)
        self._stream.update(digest)

    def merge(self, other: "_Accumulator") -> None:
        """Fold a per-shard accumulator into a corpus accumulator."""
        for name, value in vars(other).items():
            if name.startswith("_") or name in {"shard", "row_hashes"}:
                continue
            mine = getattr(self, name)
            if isinstance(mine, Counter):
                mine.update(value)
            elif isinstance(mine, set):
                mine |= value
            elif isinstance(mine, list):
                mine.extend(value)
            elif name == "single_verified_min_gap":
                if value is None:
                    continue
                if self.single_verified_min_gap is None:
                    self.single_verified_min_gap = value
                else:
                    self.single_verified_min_gap = min(self.single_verified_min_gap, value)
            else:
                setattr(self, name, mine + value)
        self.row_hashes.extend(other.row_hashes)
        self._stream.update(other._stream.digest())

    # -- output ----------------------------------------------------------
    @property
    def stream_sha256(self) -> str:
        return self._stream.hexdigest()

    def finish(self) -> dict[str, Any]:
        total = self.rows
        probe = {
            field: _presence(self.probe_present[field], total - self.probe_present[field])
            for field in PROBE_FIELDS
        }
        plan_probe = {
            field: _presence(
                self.plan_probe_present[field], self.plan_present - self.plan_probe_present[field]
            )
            for field in CHOSEN_PLAN_PROBE_FIELDS
        }
        absent = [field for field, item in probe.items() if item["status"] == "absent"]
        partial = [field for field, item in probe.items() if item["status"] == "partial"]
        present = [field for field, item in probe.items() if item["status"] == "present"]
        plan_absent = [
            field for field, item in plan_probe.items() if item["status"] == "absent"
        ]
        return {
            "schema": ROWS_SCHEMA,
            "shard": self.shard,
            "rows": total,
            "decisions": int(self.kinds.get("decision", 0)),
            "kinds": _counts(self.kinds),
            "stage": _counts(self.stages),
            "difficulty": _counts(self.difficulties),
            "channel": _counts(self.channels),
            "verified_mask_true_candidates": int(self.mask_true_total),
            "verified_decisions": int(self.rows_with_verified),
            "unverified_decisions": int(self.rows_without_verified),
            "verified_count": {
                "distribution": _counts(self.verified_count),
                "zero": int(self.verified_count.get(0, 0)),
                "min": min(self.verified_count) if self.verified_count else None,
                "max": max(self.verified_count) if self.verified_count else None,
                "mismatch_with_mask": int(self.verified_count_mismatch),
            },
            "chosen_plan": {
                "null": int(self.plan_null),
                "present": int(self.plan_present),
                "verified_true": int(self.plan_verified_true),
                "verified_false": int(self.plan_verified_false),
                "death_frame_null": int(self.plan_death_null),
                "death_frame_nonnull": int(self.plan_death_nonnull),
                "verified_true_and_death_frame_nonnull": int(self.plan_verified_true_death_nonnull),
                "verified_false_and_death_frame_nonnull": int(
                    self.plan_verified_false_death_nonnull
                ),
                "death_frame": _summary(self.plan_death_frames),
                "first_action_agrees_with_mask": int(self.plan_first_action_matches_true),
                "first_action_disagrees_with_mask": int(self.plan_first_action_matches_false),
                "missing_keys": _counts(self.plan_missing_keys),
            },
            "margin": {
                "margin_cap": MARGIN_CAP,
                "null": int(self.margin_null),
                "nan": int(self.margin_nan),
                "saturated_at_margin_cap": int(self.margin_saturated),
                "distinct_values": len(self.margin_distinct),
                "min": round(min(self.margin_values), 6) if self.margin_values else None,
                "max": round(max(self.margin_values), 6) if self.margin_values else None,
                "below_4": sum(1 for value in self.margin_values if value < 4.0),
                "below_8": sum(1 for value in self.margin_values if value < 8.0),
                "distribution": _counts(self.margin_distinct_counts()),
            },
            "bomb": {
                "0": int(self.bomb.get(0, 0)),
                "1": int(self.bomb.get(1, 0)),
                "player_hit_flag": PLAYER_HIT_FLAG,
                "with_player_hit": int(self.bomb_with_player_hit),
                "without_player_hit": int(self.bomb_without_player_hit),
                "frame_event_flags_unavailable": int(self.bomb_flags_unavailable),
                "bomb_rows_with_verified_mask_any": int(self.bomb_rows_with_verified),
                "bomb_rows_chosen_plan_death_frame_nonnull": int(
                    self.bomb_rows_death_frame_nonnull
                ),
                "frame_event_flags": {
                    ("null" if flags is None else str(int(flags))): int(
                        self.bomb_flags[flags]
                    )
                    for flags in sorted(
                        self.bomb_flags,
                        key=lambda value: -1 if value is None else int(value),
                    )
                },
            },
            "scores": {
                "unverified_discount": UNVERIFIED_DISCOUNT,
                "nan": int(self.score_nan),
                "pos_inf": int(self.score_pos_inf),
                "neg_inf": int(self.score_neg_inf),
                "rows_with_non_finite": int(self.rows_with_non_finite),
                "rows_with_less_than_two_finite": int(self.scores_incomplete),
                "top1_top2_gap": {
                    "count": len(self.gap_values),
                    "min": round(min(self.gap_values), 6) if self.gap_values else None,
                    "max": round(max(self.gap_values), 6) if self.gap_values else None,
                    "mean": round(sum(self.gap_values) / len(self.gap_values), 6)
                    if self.gap_values
                    else None,
                    "median": round(_percentile(sorted(self.gap_values), 0.5), 6)
                    if self.gap_values
                    else None,
                    "p10": round(_percentile(sorted(self.gap_values), 0.1), 6)
                    if self.gap_values
                    else None,
                    "p90": round(_percentile(sorted(self.gap_values), 0.9), 6)
                    if self.gap_values
                    else None,
                },
                "exact_ties": int(self.exact_ties),
                "near_ties_le_1e-6": int(self.near_ties),
                "top1_index": _counts(self.top1),
                "top1_is_verified": int(self.top1_is_verified),
                "top1_is_unverified": int(self.top1_is_unverified),
                "single_verified_rows": int(self.single_verified_rows),
                "single_verified_gap_min": None
                if self.single_verified_min_gap is None
                else round(self.single_verified_min_gap, 6),
                "single_verified_gap_below_discount": int(self.single_verified_below_discount),
            },
            "frames": {
                "frames_per_decision": _counts(self.frames_per_decision),
                "decision_frames": _counts(self.decision_frames),
                "pairs": _counts(self.frames_pairs),
                "naive_equality": {
                    "equal": int(self.frames_naive_equal),
                    "unequal": int(self.frames_naive_unequal),
                },
                "derived_replan_factor": _counts(self.replan_factors),
                "expected_replan_decisions": REPLAN_DECISIONS,
                "expected_frames_per_decision": EXPECTED_FRAMES_PER_DECISION,
                "relation_holds": int(self.frames_relation_holds),
                "relation_violated": int(self.frames_relation_violated),
                "label_frames_length_checked": int(self.label_frames_checked),
                "label_frames_length_mismatch": int(self.label_frames_mismatch),
                "decision_frame_stride": {
                    "checked": int(self.stride_checked),
                    "mismatch": int(self.stride_mismatch),
                    "non_monotonic": int(self.stride_non_monotonic),
                    "deltas": _counts(self.stride_deltas),
                },
                "decision_id_stride": {
                    "checked": int(self.decision_id_checked),
                    "mismatch": int(self.decision_id_mismatch),
                },
                "frame_equals_decision_frame": int(self.frame_equals_decision_frame),
                "frame_differs_from_decision_frame": int(
                    self.frame_differs_from_decision_frame
                ),
            },
            "obs_present_rows": int(self.obs_present),
            "missing_fields": {
                "required": {
                    "present": True,
                    "fields": list(REQUIRED_ROW_FIELDS),
                    "missing_rows": 0,
                },
                "probe_fields": probe,
                "chosen_plan_probe_fields": plan_probe,
                "absent": absent,
                "partial": partial,
                "present": present,
                "chosen_plan_absent": plan_absent,
                "note": "a field that never appears is recorded as absent, never as a pass",
            },
            "row_keys": sorted(self.row_keys),
            "chosen_plan_keys": sorted(self.plan_keys),
            "problems": _counts(self.problems),
            "label_stream_sha256": self.stream_sha256,
        }

    def margin_distinct_counts(self) -> Counter:
        counter: Counter = Counter()
        for value in self.margin_values:
            counter[round(value, 3)] += 1
        return counter


# ---------------------------------------------------------------------------
# public: rows / shard / corpus
# ---------------------------------------------------------------------------


def audit_label_rows(rows: Iterable[Mapping[str, Any]], *, shard: str | None = None) -> dict:
    """Audit an iterable of decoded label rows (no file access).

    The rows are consumed exactly once; nothing is retained but the running
    statistics, so a generator over a 5,000-line shard costs O(1) row memory.
    A malformed row raises :class:`TeacherAuditError` instead of being skipped.
    """
    accumulator = _Accumulator(shard=shard)
    for index, row in enumerate(rows, start=1):
        accumulator.add(row, path=shard or "<rows>", line=index)
    return accumulator.finish()


def audit_shard(path: str | Path, max_rows: int | None = None) -> dict:
    """Stream one shard's ``labels.jsonl`` and return its statistics.

    ``path`` may be the shard directory or the ``labels.jsonl`` file itself.
    Bad JSON, a blank line, a truncated final line or a row missing a required
    field raises :class:`TeacherAuditError` (fail-closed, with line number).
    ``max_rows`` caps the sample; ``sample.has_more_rows`` says whether the file
    had more.
    """
    accumulator = _Accumulator()
    info = _stream_shard(accumulator, path, max_rows)
    stats = accumulator.finish()
    stats.update({key: value for key, value in info.items() if key != "row_hashes"})
    return stats


def _resolve_labels_path(path: str | Path) -> Path:
    candidate = Path(path)
    if candidate.is_dir():
        labels = candidate / "labels.jsonl"
        if not labels.is_file():
            raise TeacherAuditError(f"{candidate}: no labels.jsonl in shard directory")
        return labels
    if candidate.is_file():
        if candidate.name != "labels.jsonl":
            raise TeacherAuditError(
                f"{candidate}: expected a shard directory or a labels.jsonl file"
            )
        return candidate
    raise TeacherAuditError(f"{candidate}: no such shard directory or file")


def _read_shard_meta(shard_dir: Path) -> dict[str, Any]:
    """Bounded, fail-closed read of ``shard.json`` (absent is allowed)."""
    meta_path = shard_dir / "shard.json"
    if not meta_path.is_file():
        return {"present": False}
    try:
        payload = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise TeacherAuditError(f"{meta_path}: unreadable shard.json: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise TeacherAuditError(f"{meta_path}: shard.json is not an object")
    labels = payload.get("labels") if isinstance(payload.get("labels"), Mapping) else {}
    report = payload.get("report") if isinstance(payload.get("report"), Mapping) else {}
    channel_a = report.get("channel_a") if isinstance(report.get("channel_a"), Mapping) else {}
    channel_b = report.get("channel_b") if isinstance(report.get("channel_b"), Mapping) else {}
    hash_alignment = (
        report.get("hash_alignment") if isinstance(report.get("hash_alignment"), Mapping) else {}
    )
    return {
        "present": True,
        "complete": payload.get("complete"),
        "declared_rows": labels.get("rows"),
        "decision_count": payload.get("decision_count"),
        "declared_decision_frames": payload.get("decision_frames"),
        "declared_frames_per_decision": payload.get("frames_per_decision"),
        "mode": payload.get("mode"),
        "stage": payload.get("stage"),
        "difficulty": payload.get("difficulty"),
        "seed": payload.get("seed"),
        "deaths_observed": payload.get("deaths_observed"),
        "stop_reason": payload.get("stop_reason"),
        "stage_clear": payload.get("stage_clear"),
        "labels_sha256": labels.get("sha256"),
        "hash_alignment": {
            key: hash_alignment.get(key)
            for key in (
                "boundaries",
                "decisions",
                "checkpoints_equal",
                "checkpoints_mismatched",
                "first_mismatch",
            )
            if key in hash_alignment
        },
        "channel_a": {
            key: channel_a.get(key) for key in ("decisions", "stop_reason", "exit_code")
            if key in channel_a
        },
        "channel_b": {
            key: channel_b.get(key) for key in ("decisions", "frames_read")
            if key in channel_b
        },
    }


def _stream_shard(
    accumulator: _Accumulator, path: str | Path, max_rows: int | None
) -> dict[str, Any]:
    if max_rows is not None and max_rows <= 0:
        raise TeacherAuditError(f"max_rows must be positive or None, got {max_rows}")
    labels_path = _resolve_labels_path(path)
    shard_dir = labels_path.parent
    accumulator.shard = shard_dir.name
    rows_read = 0
    has_more_rows = False
    with labels_path.open("r", encoding="utf-8") as handle:
        for line_number, raw in enumerate(handle, start=1):
            if max_rows is not None and line_number > max_rows:
                has_more_rows = True
                break
            line = raw.strip()
            if not line:
                raise TeacherAuditError(
                    "blank line in labels.jsonl (fail-closed)",
                    path=labels_path,
                    line=line_number,
                )
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise TeacherAuditError(
                    f"bad JSON: {exc}", path=labels_path, line=line_number
                ) from exc
            accumulator.add(row, path=str(labels_path), line=line_number)
            rows_read += 1
    if rows_read == 0:
        raise TeacherAuditError(f"{labels_path}: no label rows", path=labels_path)
    meta = _read_shard_meta(shard_dir)
    shard_stage = meta.get("stage") if _is_int(meta.get("stage")) else _stage_from_name(
        shard_dir.name
    )
    shard_difficulty = meta.get("difficulty") if _is_int(meta.get("difficulty")) else None
    row_stage_agrees = (
        set(int(stage) for stage in accumulator.stages) == {int(shard_stage)}
        if shard_stage is not None
        else None
    )
    row_difficulty_agrees = (
        set(int(level) for level in accumulator.difficulties) == {int(shard_difficulty)}
        if shard_difficulty is not None
        else None
    )
    if row_stage_agrees is False:
        accumulator.problems["row_stage_disagrees_with_shard"] += 1
    if row_difficulty_agrees is False:
        accumulator.problems["row_difficulty_disagrees_with_shard"] += 1
    if meta.get("present") and meta.get("complete") is not True:
        accumulator.problems["shard_incomplete"] += 1
    declared = meta.get("declared_rows")
    rows_match_declared: bool | None = None
    if _is_int(declared) and not has_more_rows:
        rows_match_declared = int(declared) == rows_read
        if not rows_match_declared:
            accumulator.problems["rows_declared_mismatch"] += 1
    return {
        "shard": shard_dir.name,
        "path": str(labels_path),
        "labels_bytes": labels_path.stat().st_size,
        "labels_sha256": _sha256_file(labels_path),
        "shard_stage": None if shard_stage is None else int(shard_stage),
        "shard_difficulty": None if shard_difficulty is None else int(shard_difficulty),
        "row_stage_agrees_with_shard": row_stage_agrees,
        "row_difficulty_agrees_with_shard": row_difficulty_agrees,
        "sample": {
            "max_rows": max_rows,
            "rows_read": rows_read,
            "capped": bool(max_rows is not None and rows_read >= max_rows),
            "has_more_rows": bool(has_more_rows),
        },
        "rows_match_declared": rows_match_declared,
        "meta": meta,
        "row_hashes": accumulator.row_hashes,
    }


def resolve_shard_dirs(
    paths: Sequence[str | Path],
    *,
    stages: Sequence[int] = DEFAULT_STAGES,
    per_stage: int = 2,
    expand: bool = True,
) -> list[Path]:
    """Expand roots into a deterministic shard sample.

    Explicit shard directories are kept verbatim (order preserving).  A
    directory that is not a shard but *contains* shards is expanded to the
    first ``per_stage`` shards (sorted by name) of every stage in ``stages``,
    which makes the 10-shard sample and its stage coverage reproducible.
    """
    selected: list[Path] = []
    for entry in paths:
        candidate = Path(entry)
        if (candidate / "labels.jsonl").is_file() or (
            candidate.is_file() and candidate.name == "labels.jsonl"
        ):
            selected.append(candidate)
            continue
        if not candidate.is_dir():
            raise TeacherAuditError(f"{candidate}: no such shard directory or file")
        if not expand:
            raise TeacherAuditError(
                f"{candidate}: not a shard directory (no labels.jsonl) and expansion is off"
            )
        shards = sorted(
            (child for child in candidate.iterdir()
             if child.is_dir() and (child / "labels.jsonl").is_file()),
            key=lambda child: child.name,
        )
        if not shards:
            raise TeacherAuditError(f"{candidate}: no shard directories under this root")
        by_stage: dict[int, list[Path]] = {}
        for shard in shards:
            stage = _stage_from_name(shard.name)
            if stage is None:
                continue
            by_stage.setdefault(stage, []).append(shard)
        missing = [stage for stage in stages if not by_stage.get(stage)]
        if missing:
            raise TeacherAuditError(
                f"{candidate}: no shards for stage(s) {missing} (wanted {list(stages)})"
            )
        for stage in stages:
            selected.extend(by_stage[stage][:per_stage])
    if not selected:
        raise TeacherAuditError("no shard directories selected")
    return selected


def _stage_from_name(name: str) -> int | None:
    """``d1-s3d1-n3833-seed10-shard`` -> ``3``; anything else -> ``None``."""
    parts = name.split("-")
    if len(parts) < 2 or not parts[1].startswith("s"):
        return None
    token = parts[1][1:].split("d", 1)[0]
    try:
        return int(token)
    except ValueError:
        return None


def audit_corpus(shard_dirs: Sequence[str | Path], per_shard: int | None = None) -> dict:
    """Audit the passed shards and aggregate per shard and per stage."""
    corpus = _Accumulator()
    shards: list[dict[str, Any]] = []
    diversity: dict[int, list[tuple[str, list[bytes], str]]] = {}
    for entry in shard_dirs:
        accumulator = _Accumulator()
        info = _stream_shard(accumulator, entry, per_shard)
        stats = accumulator.finish()
        stats.update({key: value for key, value in info.items() if key != "row_hashes"})
        corpus.merge(accumulator)
        stage = stats.get("shard_stage")
        if stage is None:
            stage = _stage_from_name(stats["shard"])
        if stage is not None:
            diversity.setdefault(int(stage), []).append(
                (stats["shard"], info["row_hashes"], accumulator.stream_sha256)
            )
        shards.append(_compact_shard(stats))
    aggregate = corpus.finish()
    per_stage = _per_stage(shards)
    aggregate.update(
        {
            "schema": AUDIT_SCHEMA,
            "per_shard_max_rows": per_shard,
            "shards": shards,
            "per_stage": per_stage,
            "label_stream_diversity": _label_stream_diversity(diversity),
        }
    )
    return aggregate


def _compact_shard(stats: Mapping[str, Any]) -> dict[str, Any]:
    """Per-shard projection kept in ``audit.json`` (the corpus holds the rest)."""
    chosen = stats["chosen_plan"]
    scores = stats["scores"]
    frames = stats["frames"]
    missing = stats["missing_fields"]
    meta = stats.get("meta") or {}
    return {
        "shard": stats["shard"],
        "path": stats["path"],
        "labels_sha256": stats["labels_sha256"],
        "labels_bytes": stats["labels_bytes"],
        "shard_stage": stats.get("shard_stage"),
        "shard_difficulty": stats.get("shard_difficulty"),
        "row_stage": stats["stage"],
        "row_difficulty": stats["difficulty"],
        "row_stage_agrees_with_shard": stats.get("row_stage_agrees_with_shard"),
        "row_difficulty_agrees_with_shard": stats.get("row_difficulty_agrees_with_shard"),
        "rows": stats["rows"],
        "decisions": stats["decisions"],
        "sample": stats["sample"],
        "rows_match_declared": stats["rows_match_declared"],
        "label_stream_sha256": stats["label_stream_sha256"],
        "verified_mask_true_candidates": stats["verified_mask_true_candidates"],
        "verified_decisions": stats["verified_decisions"],
        "verified_count_zero": stats["verified_count"]["zero"],
        "verified_count_distribution": stats["verified_count"]["distribution"],
        "chosen_plan_verified_true": chosen["verified_true"],
        "chosen_plan_verified_false": chosen["verified_false"],
        "chosen_plan_null": chosen["null"],
        "chosen_plan_death_frame_nonnull": chosen["death_frame_nonnull"],
        "chosen_plan_verified_true_and_death_frame_nonnull": chosen[
            "verified_true_and_death_frame_nonnull"
        ],
        "bomb": stats["bomb"],
        "bomb_without_player_hit": stats["bomb"]["without_player_hit"],
        "margin": {
            "saturated_at_margin_cap": stats["margin"]["saturated_at_margin_cap"],
            "min": stats["margin"]["min"],
            "max": stats["margin"]["max"],
            "distinct_values": stats["margin"]["distinct_values"],
        },
        "scores": {
            "top1_top2_gap": scores["top1_top2_gap"],
            "exact_ties": scores["exact_ties"],
            "top1_is_verified": scores["top1_is_verified"],
            "single_verified_gap_min": scores["single_verified_gap_min"],
            "single_verified_gap_below_discount": scores["single_verified_gap_below_discount"],
            "rows_with_non_finite": scores["rows_with_non_finite"],
        },
        "frames": {
            "pairs": frames["pairs"],
            "relation_holds": frames["relation_holds"],
            "relation_violated": frames["relation_violated"],
            "label_frames_length_mismatch": frames["label_frames_length_mismatch"],
            "decision_frame_stride": frames["decision_frame_stride"],
        },
        "missing_probe_fields": missing["absent"],
        "missing_chosen_plan_probe_fields": missing["chosen_plan_absent"],
        "problems": stats["problems"],
        "meta": {
            "present": meta.get("present", False),
            "complete": meta.get("complete"),
            "mode": meta.get("mode"),
            "stage": meta.get("stage"),
            "seed": meta.get("seed"),
            "deaths_observed": meta.get("deaths_observed"),
            "stop_reason": meta.get("stop_reason"),
            "declared_rows": meta.get("declared_rows"),
            "hash_alignment": meta.get("hash_alignment"),
        },
    }


def _per_stage(shards: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    per_stage: dict[str, Any] = {}
    for shard in shards:
        stage = shard.get("shard_stage")
        if stage is None:
            stage = _stage_from_name(str(shard["shard"]))
        key = "none" if stage is None else str(int(stage))
        block = per_stage.setdefault(
            key,
            {
                "shard_stage": None if stage is None else int(stage),
                "shards": 0,
                "rows": 0,
                "verified_mask_true_candidates": 0,
                "verified_decisions": 0,
                "verified_count_zero": 0,
                "chosen_plan_verified_true": 0,
                "chosen_plan_verified_false": 0,
                "chosen_plan_death_frame_nonnull": 0,
                "chosen_plan_verified_true_and_death_frame_nonnull": 0,
                "bomb": {"0": 0, "1": 0},
                "bomb_without_player_hit": 0,
                "margin_saturated_rows": 0,
                "exact_ties": 0,
                "frames_relation_violated": 0,
                "label_frames_length_mismatch": 0,
                "shard_names": [],
            },
        )
        block["shards"] += 1
        block["rows"] += int(shard["rows"])
        block["verified_mask_true_candidates"] += int(shard["verified_mask_true_candidates"])
        block["verified_decisions"] += int(shard["verified_decisions"])
        block["verified_count_zero"] += int(shard["verified_count_zero"])
        block["chosen_plan_verified_true"] += int(shard["chosen_plan_verified_true"])
        block["chosen_plan_verified_false"] += int(shard["chosen_plan_verified_false"])
        block["chosen_plan_death_frame_nonnull"] += int(
            shard["chosen_plan_death_frame_nonnull"]
        )
        block["chosen_plan_verified_true_and_death_frame_nonnull"] += int(
            shard["chosen_plan_verified_true_and_death_frame_nonnull"]
        )
        block["bomb"]["0"] += int(shard["bomb"].get("0", 0))
        block["bomb"]["1"] += int(shard["bomb"].get("1", 0))
        block["bomb_without_player_hit"] += int(shard.get("bomb_without_player_hit", 0))
        block["margin_saturated_rows"] += int(shard["margin"]["saturated_at_margin_cap"])
        block["exact_ties"] += int(shard["scores"]["exact_ties"])
        block["frames_relation_violated"] += int(shard["frames"]["relation_violated"])
        block["label_frames_length_mismatch"] += int(
            shard["frames"]["label_frames_length_mismatch"]
        )
        block["shard_names"].append(shard["shard"])
    return {
        key: per_stage[key]
        for key in sorted(
            per_stage, key=lambda item: (1, 0) if item == "none" else (0, int(item))
        )
    }


def _label_stream_diversity(
    diversity: Mapping[int, Sequence[tuple[str, Sequence[bytes], str]]]
) -> dict[str, Any]:
    """Do two same-stage shards carry the same label content?

    ``identical_prefix_rows`` is the number of leading sampled rows whose label
    content is byte-identical before the first divergence.  Provenance fields
    (hashes, ``obs``, ``start_frame``) are excluded, so this measures label
    content only.
    """
    out: dict[str, Any] = {}
    for stage in sorted(diversity):
        entries = diversity[stage]
        groups: dict[str, list[str]] = {}
        for name, _hashes, digest in entries:
            groups.setdefault(digest, []).append(name)
        duplicates = [names for names in groups.values() if len(names) > 1]
        pairs: list[dict[str, Any]] = []
        for left in range(len(entries)):
            for right in range(left + 1, len(entries)):
                name_a, hashes_a, _digest_a = entries[left]
                name_b, hashes_b, _digest_b = entries[right]
                compared = min(len(hashes_a), len(hashes_b))
                prefix = 0
                while prefix < compared and hashes_a[prefix] == hashes_b[prefix]:
                    prefix += 1
                pairs.append(
                    {
                        "a": name_a,
                        "b": name_b,
                        "compared_rows": compared,
                        "identical_prefix_rows": prefix,
                        "identical_sampled_window": prefix == compared and compared > 0,
                    }
                )
        out[str(stage)] = {
            "shards": len(entries),
            "distinct_label_streams": len(groups),
            "duplicate_stream_groups": duplicates,
            "pairs": pairs,
            "max_identical_prefix_rows": max(
                (pair["identical_prefix_rows"] for pair in pairs), default=0
            ),
        }
    return out


# ---------------------------------------------------------------------------
# static code semantics (read-only)
# ---------------------------------------------------------------------------

#: (path, exact block text, what it proves).  Blocks are matched after
#: normalising leading/trailing whitespace per line, so the report survives
#: formatter churn but not a semantic edit.
_CODE_BLOCKS: tuple[tuple[str, str, str], ...] = (
    (
        DECIDE_PATH,
        "verified_mask = np.zeros(N_CAND, dtype=bool)\n"
        "for verified_plan in verified:\n"
        "cand = int(verified_plan.plan.first_action)\n"
        "scores[cand] = float(_replace(verified_plan.plan, verified=True).score)\n"
        "verified_mask[cand] = True",
        "verified_mask is set True for every plan verify_plans returned; there is no "
        "`died` condition and no assignment of False anywhere in the file",
    ),
    (
        DECIDE_PATH,
        "survivors = [item for item in verified if not item.died]",
        "selection distinguishes survivors by VerifiedPlan.died, a field the row never stores",
    ),
    (
        DECIDE_PATH,
        "fallback = max(verified, key=lambda item: item.plan.score) if verified else None\n"
        "chosen = None if fallback is None else _replace(fallback.plan, verified=True)",
        "when every verified plan dies the chosen plan is still marked verified=True",
    ),
    (
        DECIDE_PATH,
        "death_frame=plan.death_frame,",
        "_replace copies Plan.death_frame, i.e. the geometry model's death frame, "
        "not VerifiedPlan.death_frame (the engine's)",
    ),
    (
        DECIDE_PATH,
        "for cand in range(N_CAND):\n"
        "if not verified_mask[cand] and np.isfinite(scores[cand]):\n"
        "scores[cand] -= float(config.weights.unverified_discount)",
        "unverified finite scores are discounted, so the stored scores are post-discount",
    ),
    (
        VERIFY_PATH,
        '"died": bool(self.died),\n'
        '"death_frame": None if self.death_frame is None else int(self.death_frame),\n'
        '"margin": round(float(self.margin), 4),\n'
        '"frames_advanced": int(self.frames_advanced),',
        "the engine verdict (died/death_frame/frames_advanced) exists on VerifiedPlan",
    ),
    (
        VERIFY_PATH,
        '"max_position_error": round(float(self.max_position_error), 6),\n'
        '"trajectory_matches": bool(self.trajectory_matches),',
        "trajectory_matches exists on VerifiedPlan",
    ),
    (
        SEARCH_PATH,
        '"first_action": int(self.first_action),\n'
        '"duration": int(self.duration),\n'
        '"slots": [int(x) for x in self.slots],\n'
        '"margin": round(float(self.margin), 4),\n'
        '"death_frame": None if self.death_frame is None else int(self.death_frame),',
        "Plan.as_dict (the object stored as chosen_plan) carries no died/frames_advanced/"
        "trajectory_matches",
    ),
    (
        OBS_PATH,
        '"margin": None if chosen is None else float(label.margin),\n'
        '"chosen_plan": None if chosen is None else chosen.as_dict(),',
        "the D1 row stores chosen.as_dict() only; label.verified is never written",
    ),
    (
        OBS_PATH,
        '"frames_per_decision": int(self.meta.get("frames_per_decision", 4)),\n'
        '"decision_frames": obs_spec.DECISION_FRAMES,',
        "the row declares both cadence fields from different sources",
    ),
    (
        DECIDE_PATH,
        "all_verified_die = bool(verified) and not survivors",
        "bomb rule 1 fires only when every engine-verified plan died",
    ),
    (
        DECIDE_PATH,
        "if config.bomb_active and all_verified_die and bombs_available > 0:\n"
        "if rule1_imminent and rule1_enough_bombs and rule1_margin_ok:\n"
        "bomb = 1",
        "bomb=1 branch A: rule 1, which requires all_verified_die (engine death of "
        "every verified plan) and does not look at PLAYER_HIT",
    ),
    (
        DECIDE_PATH,
        "elif player_hit:",
        "bomb=1 branch B: the death bomb, gated on player_hit (frames_event_flags & 0x2)",
    ),
    (
        DECIDE_PATH,
        "player_hit = bool(events_frame.get(\"player_hit\"))",
        "player_hit is read from the same EVENTS word that becomes frame_event_flags",
    ),
)

#: (path, regex, expected value, what it proves).
_CODE_CONSTANTS: tuple[tuple[str, str, Any, str], ...] = (
    (CONFIG_PATH, r"^DECISION_FRAMES\s*=\s*(\d+)$", DECISION_FRAMES,
     "DECISION_FRAMES (logic frames per label)"),
    (CONFIG_PATH, r"^N_CAND\s*=\s*(\d+)$", N_CAND, "N_CAND (candidate actions)"),
    (CONFIG_PATH, r"^\s*unverified_discount:\s*float\s*=\s*([0-9.]+)$",
     UNVERIFIED_DISCOUNT, "Weights.unverified_discount (the score discount)"),
    (CONFIG_PATH, r"^\s*replan_decisions:\s*int\s*=\s*(\d+)$", REPLAN_DECISIONS,
     "TeacherConfig.replan_decisions"),
    (CONFIG_PATH, r"^MARGIN_CAP\s*=\s*([0-9.]+)$", MARGIN_CAP, "MARGIN_CAP (margin saturation)"),
    (EVENTS_PATH, r"^REPLAY_FRAME_EVENT_PLAYER_HIT\s*=\s*(0[xX][0-9A-Fa-f]+)$",
     PLAYER_HIT_FLAG, "REPLAY_FRAME_EVENT_PLAYER_HIT (the PLAYER_HIT bit)"),
)

def _read_lines(relative: str) -> list[str]:
    path = REPO_ROOT / relative
    try:
        return path.read_text(encoding="utf-8").splitlines()
    except OSError as exc:
        raise TeacherAuditError(f"{path}: cannot read source for the static audit: {exc}") from exc


def _find_block(lines: Sequence[str], block: str) -> tuple[int, int] | None:
    wanted = [line.strip() for line in block.splitlines()]
    if not wanted:
        return None
    for start in range(0, len(lines) - len(wanted) + 1):
        if all(lines[start + offset].strip() == wanted[offset] for offset in range(len(wanted))):
            return start + 1, start + len(wanted)
    return None


def code_semantics_report() -> dict[str, Any]:
    """Read the producing code statically and pin the label semantics.

    No module is imported and no file is written: the source is read as text,
    each claim is anchored to an exact statement block (whitespace-normalised)
    and to its line numbers, and every mirrored constant is checked against the
    source of truth.  If an anchor is missing the claim is ``holds: False`` and
    ``ok`` is ``False``, which makes the CLI exit 3.
    """
    cache: dict[str, list[str]] = {}

    def lines_of(relative: str) -> list[str]:
        if relative not in cache:
            cache[relative] = _read_lines(relative)
        return cache[relative]

    claims: list[dict[str, Any]] = []
    for index, (relative, block, meaning) in enumerate(_CODE_BLOCKS, start=1):
        lines = lines_of(relative)
        found = _find_block(lines, block)
        evidence: list[dict[str, Any]] = []
        if found is not None:
            start, end = found
            for offset in range(start, end + 1):
                evidence.append(
                    {
                        "file": relative,
                        "line": offset,
                        "text": lines[offset - 1].strip(),
                    }
                )
        claims.append(
            {
                "id": f"code.{index:02d}",
                "file": relative,
                "lines": None if found is None else [found[0], found[1]],
                "statement": meaning,
                "holds": found is not None,
                "evidence": evidence,
            }
        )

    constants: list[dict[str, Any]] = []
    for relative, pattern, expected, meaning in _CODE_CONSTANTS:
        lines = lines_of(relative)
        regex = re.compile(pattern)
        match_line = None
        value: Any = None
        for offset, line in enumerate(lines, start=1):
            match = regex.match(line.rstrip())
            if match:
                match_line = offset
                raw = match.group(1)
                value = float(raw) if "." in raw else int(raw, 0)
                break
        holds = value is not None and abs(float(value) - float(expected)) < 1e-9
        constants.append(
            {
                "file": relative,
                "line": match_line,
                "name": meaning,
                "expected": expected,
                "found": value,
                "holds": holds,
            }
        )

    verified_keys = _dict_keys(lines_of(VERIFY_PATH), "def as_dict", limit=40)
    plan_keys = _dict_keys(lines_of(SEARCH_PATH), "def as_dict", limit=40)
    row_keys = _dict_keys(lines_of(OBS_PATH), "row = {", limit=40)
    dropped = [
        key
        for key in verified_keys
        if key not in row_keys and key not in plan_keys and key not in {"first_action", "duration"}
    ]

    images: dict[str, Any] = {}
    for relative in sorted({relative for relative, _block, _meaning in _CODE_BLOCKS}):
        path = REPO_ROOT / relative
        try:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:  # pragma: no cover - read_text above already failed
            raise TeacherAuditError(f"{path}: cannot hash source: {exc}") from exc
        images[relative] = {"sha256": digest, "lines": len(lines_of(relative))}

    ok = all(claim["holds"] for claim in claims) and all(item["holds"] for item in constants)
    verified_plan_fields = {key for key in verified_keys}
    return {
        "schema": CODE_SEMANTICS_SCHEMA,
        "ok": bool(ok),
        "repo_root": str(REPO_ROOT),
        "files": images,
        "claims": claims,
        "constants": constants,
        "verified_plan_keys": sorted(verified_plan_fields),
        "plan_keys": sorted(plan_keys),
        "d1_row_keys": sorted(row_keys),
        "dropped_verified_fields": sorted(dropped),
        "verified_mask_true_for_all_verified_plans": all(
            claim["holds"] for claim in claims[:1]
        ),
        "chosen_plan_death_frame_is": (
            "Plan.death_frame — the geometry/hazard-tape model prediction copied by "
            "_replace, not VerifiedPlan.death_frame read from the engine"
        ),
        "row_carries_engine_verdict": bool(
            {"died", "frames_advanced", "trajectory_matches"} & set(row_keys)
        ),
    }


def _dict_keys(lines: Sequence[str], anchor: str, *, limit: int = 40) -> list[str]:
    """Quoted keys of the ``{...}`` literal that follows ``anchor``."""
    start = None
    for offset, line in enumerate(lines):
        if anchor in line:
            start = offset
            break
    if start is None:
        return []
    keys: list[str] = []
    depth = 0
    seen_open = False
    for line in lines[start:start + limit]:
        for char in line:
            if char == "{":
                depth += 1
                seen_open = True
            elif char == "}":
                depth -= 1
        stripped = line.strip()
        if seen_open and stripped.startswith('"') and '":' in stripped:
            key = stripped.split('":', 1)[0].lstrip('"')
            if key and key not in keys:
                keys.append(key)
        if seen_open and depth <= 0:
            break
    return keys


# ---------------------------------------------------------------------------
# findings / payload
# ---------------------------------------------------------------------------


def _finding(
    identifier: str,
    severity: str,
    statement: str,
    evidence: Mapping[str, Any],
    affects: Sequence[str],
) -> dict[str, Any]:
    return {
        "id": identifier,
        "severity": severity,
        "statement": statement,
        "evidence": dict(evidence),
        "affects": list(affects),
    }


def build_findings(corpus: Mapping[str, Any], code: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Data-plus-code findings.  Every statement is backed by a number or a line."""
    bomb = corpus["bomb"]
    chosen = corpus["chosen_plan"]
    scores = corpus["scores"]
    frames = corpus["frames"]
    margin = corpus["margin"]
    counts = corpus["verified_count"]
    absent = corpus["missing_fields"]["absent"]
    dropped = code["dropped_verified_fields"]
    engine_deaths = bomb["without_player_hit"]
    findings: list[dict[str, Any]] = []

    if bomb["without_player_hit"]:
        findings.append(
            _finding(
                "bomb_without_player_hit_proves_engine_death_of_a_verified_plan",
                "blocking",
                f"{bomb['without_player_hit']} decisions have bomb=1 while their "
                "frame_event_flags carries no PLAYER_HIT bit. decide.py sets bomb=1 in "
                "exactly two branches: bomb rule 1, gated by "
                "'all_verified_die = bool(verified) and not survivors', and the death "
                "bomb, gated by player_hit, which is bit 0x2 of that same EVENTS word. "
                "With the bit absent only rule 1 can have fired, so in these decisions "
                "every verified plan — here the single verified plan — was killed by "
                "the engine. All of them still carry verified_mask=True, "
                "chosen_plan.verified=True and chosen_plan.death_frame=null, so the row "
                "is indistinguishable from a survived decision. This is the positive "
                "proof that verified_mask=True is not survival.",
                {
                    "bomb_rows": bomb["1"],
                    "bomb_without_player_hit": bomb["without_player_hit"],
                    "bomb_with_player_hit": bomb["with_player_hit"],
                    "bomb_rows_with_verified_mask_any": bomb[
                        "bomb_rows_with_verified_mask_any"
                    ],
                    "bomb_rows_chosen_plan_death_frame_nonnull": bomb[
                        "bomb_rows_chosen_plan_death_frame_nonnull"
                    ],
                    "frame_event_flags": bomb["frame_event_flags"],
                    "code_evidence": [
                        _claim_lines(code, "code.11"),
                        _claim_lines(code, "code.12"),
                        _claim_lines(code, "code.13"),
                        _claim_lines(code, "code.14"),
                    ],
                },
                [
                    "WP02 item 2",
                    "WP02 item 3 (survival_status)",
                    "G410-1 teacher leg",
                    "WP03 survival targets",
                ],
            )
        )

    findings.append(
        _finding(
            "verified_mask_true_is_not_survived",
            "blocking",
            "verified_mask[cand]=True means only 'verify_plans returned a plan whose "
            "first_action is cand'. decide.py sets it True for every returned verified "
            "plan without consulting died, and when every verified plan dies the chosen "
            "plan is still re-marked verified=True. Survivorship is decided by "
            "VerifiedPlan.died, which this row schema does not carry, so "
            "verified_mask=True cannot be read as 'survived'.",
            {
                "verified_mask_true_candidates": corpus["verified_mask_true_candidates"],
                "verified_decisions": corpus["verified_decisions"],
                "chosen_plan_verified_true": chosen["verified_true"],
                "chosen_plan_verified_false": chosen["verified_false"],
                "engine_verdict_fields_in_row": code["row_carries_engine_verdict"],
                "engine_death_rows_from_bomb_rule1": engine_deaths,
                "code_evidence": _claim_lines(code, "code.01"),
                "selection_evidence": _claim_lines(code, "code.02"),
                "all_die_fallback_evidence": _claim_lines(code, "code.03"),
            },
            ["WP02 item 2", "WP02 item 3 (query/survival status)", "G410-1 teacher leg"],
        )
    )

    findings.append(
        _finding(
            "d1_rows_cannot_recheck_survival",
            "blocking",
            "The D1 row written by ObsShardWriter._label_row stores chosen_plan only, "
            "and chosen_plan is search.Plan, which has no died / frames_advanced / "
            "trajectory_matches / verification_horizon. Those fields exist on "
            "VerifiedPlan in verify.py but are dropped by the writer, so no surviving "
            "or dying plan can be re-checked from D1 labels — and the missing fields "
            "are recorded as absent, not as a pass.",
            {
                "absent_probe_fields": absent,
                "dropped_verified_fields": dropped,
                "chosen_plan_absent_probe_fields": corpus["missing_fields"][
                    "chosen_plan_absent"
                ],
                "d1_row_keys": code["d1_row_keys"],
                "rows": corpus["rows"],
            },
            ["WP02 item 2", "WP02 item 3", "WP03 label contract"],
        )
    )

    findings.append(
        _finding(
            "chosen_plan_death_frame_is_model_prediction",
            "blocking" if engine_deaths else "warning",
            f"{chosen['verified_true_and_death_frame_nonnull']} of {corpus['rows']} "
            "decisions have chosen_plan.verified=True together with a non-null "
            "chosen_plan.death_frame. That frame is Plan.death_frame, the geometry "
            "model's prediction copied by _replace — not the engine's "
            "VerifiedPlan.death_frame — so a non-null value would mean 'a verified plan "
            "the geometry model expects to die', not an engine-confirmed death. This "
            f"sample contains {chosen['verified_true_and_death_frame_nonnull']} such "
            "row(s), so the 'verified but dead' case is not demonstrated by that field "
            "here; it is demonstrated instead by the "
            f"{engine_deaths} bomb=1 rows without PLAYER_HIT, whose chosen_plan."
            "death_frame is null — the geometry model predicted survival where the "
            "engine killed the plan.",
            {
                "chosen_plan_death_frame_nonnull": chosen["death_frame_nonnull"],
                "chosen_plan_verified_true_and_death_frame_nonnull": chosen[
                    "verified_true_and_death_frame_nonnull"
                ],
                "chosen_plan_verified_false_and_death_frame_nonnull": chosen[
                    "verified_false_and_death_frame_nonnull"
                ],
                "death_frame_summary": chosen["death_frame"],
                "engine_death_rows_from_bomb_rule1": engine_deaths,
                "code_evidence": _claim_lines(code, "code.04"),
            },
            ["WP02 item 2", "WP02 item 3", "WP04 target semantics"],
        )
    )

    if scores["single_verified_rows"]:
        findings.append(
            _finding(
                "top1_top2_gap_is_dominated_by_unverified_discount",
                "warning",
                "scores are stored post-discount: the verified candidate keeps its raw "
                "score while every other finite candidate is lowered by "
                f"unverified_discount={scores['unverified_discount']}. With one "
                "verified candidate per row the top1-top2 gap is therefore "
                "discount + true geometric gap, and argmax(scores) is the verified "
                "candidate by construction. The gap cannot be used as a teacher "
                "confidence measure, and 'top1 = chosen action' is not evidence of a "
                "geometric preference.",
                {
                    "single_verified_rows": scores["single_verified_rows"],
                    "single_verified_gap_min": scores["single_verified_gap_min"],
                    "single_verified_gap_below_discount": scores[
                        "single_verified_gap_below_discount"
                    ],
                    "top1_is_verified": scores["top1_is_verified"],
                    "top1_is_unverified": scores["top1_is_unverified"],
                    "top1_top2_gap": scores["top1_top2_gap"],
                    "exact_ties": scores["exact_ties"],
                    "code_evidence": _claim_lines(code, "code.05"),
                },
                ["WP02 item 5", "WP04 action target", "EXP-P3-004 follow-up"],
            )
        )

    if counts["max"] is not None and counts["max"] == 1:
        findings.append(
            _finding(
                "one_verified_candidate_per_decision",
                "warning",
                f"verified_count is {sorted(counts['distribution'])} in every sampled "
                "row: only one of the 18 first actions is ever engine-verified (the "
                "collector ran mode=fast, verify_k=1). verified_mask=False is therefore "
                "'not verified', never 'unsafe', and 17/18 of every row's action space "
                "has no engine evidence at all.",
                {
                    "verified_count_distribution": counts["distribution"],
                    "verified_count_zero": counts["zero"],
                    "unverified_decisions": corpus["unverified_decisions"],
                    "code_evidence": _claim_lines(code, "code.01"),
                },
                ["WP02 item 4", "WP03 special rule", "WP04 negative labels"],
            )
        )

    if margin["saturated_at_margin_cap"]:
        findings.append(
            _finding(
                "margin_saturates_at_margin_cap",
                "warning",
                f"{margin['saturated_at_margin_cap']} of {corpus['rows']} rows report "
                f"margin == {margin['margin_cap']} (MARGIN_CAP): the margin term is "
                "capped, so those rows say 'at least 16 px of clearance' and cannot "
                "separate near misses. A low-margin diagnostic set (WP02 item 4) can "
                "only be selected from the rows below the cap.",
                {
                    "margin_cap": margin["margin_cap"],
                    "saturated_rows": margin["saturated_at_margin_cap"],
                    "below_4": margin["below_4"],
                    "below_8": margin["below_8"],
                    "distinct_values": margin["distinct_values"],
                    "min": margin["min"],
                    "max": margin["max"],
                },
                ["WP02 item 4", "WP04 difficulty stratification"],
            )
        )

    findings.append(
        _finding(
            "frames_per_decision_and_decision_frames_are_not_equal_by_design",
            "info",
            f"frames_per_decision={EXPECTED_FRAMES_PER_DECISION} and "
            f"decision_frames={DECISION_FRAMES} are different quantities: "
            "frames_per_decision = replan_decisions x decision_frames = "
            f"{REPLAN_DECISIONS} x {DECISION_FRAMES}. The pair is unequal in "
            f"{frames['naive_equality']['unequal']}/{corpus['rows']} rows while the "
            "product relation holds in "
            f"{frames['relation_holds']}/{corpus['rows']} rows, so flagging 4 != 2 as a "
            "data defect would be a false positive. What is auditable is the relation "
            "itself, the decision_frame stride and the obs.label_frames length.",
            {
                "pairs": frames["pairs"],
                "naive_equality": frames["naive_equality"],
                "derived_replan_factor": frames["derived_replan_factor"],
                "relation_holds": frames["relation_holds"],
                "relation_violated": frames["relation_violated"],
                "decision_frame_stride": frames["decision_frame_stride"],
                "label_frames_length_mismatch": frames["label_frames_length_mismatch"],
                "code_evidence": _claim_lines(code, "code.10"),
                "constants": [item for item in code["constants"] if item["holds"] is False]
                or "all mirrored constants match the source",
            },
            ["WP02 item 2 (mask/cadence sanity)", "WP03 timing contract"],
        )
    )

    diversity = corpus.get("label_stream_diversity") or {}
    duplicated = [
        {
            "stage": stage,
            "pair": pair,
        }
        for stage, block in diversity.items()
        for pair in block["pairs"]
        if pair["identical_sampled_window"]
    ]
    max_prefix = max(
        (block["max_identical_prefix_rows"] for block in diversity.values()), default=0
    )
    if duplicated or max_prefix:
        findings.append(
            _finding(
                "same_stage_shards_share_label_content_prefix",
                "warning",
                "Two shards of the same stage but different seeds share byte-identical "
                "label content for their first "
                f"{max_prefix} sampled decisions before diverging"
                + (
                    f"; {len(duplicated)} sampled pair(s) are identical over the whole "
                    "sampled window"
                    if duplicated
                    else ""
                )
                + ". Shard count is therefore not independent-label count: any 'N "
                "independent trajectories' claim (WP02 item 4, WP03 coverage) has to "
                "deduplicate by label content, not by shard directory.",
                {
                    "identical_pairs": duplicated,
                    "max_identical_prefix_rows": max_prefix,
                    "diversity": diversity,
                },
                ["WP02 item 4", "WP03 coverage/dedup", "G410-1 data leg"],
            )
        )

    if corpus["problems"].get("row_stage_disagrees_with_shard"):
        constant = sorted(corpus["stage"])
        findings.append(
            _finding(
                "row_stage_and_difficulty_are_constant",
                "warning",
                "The row-level 'stage' (and 'difficulty') written into every label is "
                f"constant {constant} even in shards whose shard.json says stage "
                "1/3/6/7 and difficulty 1. Per-stage or per-difficulty stratification "
                "cannot be done from labels.jsonl: this audit groups by shard.json "
                "stage/difficulty and records the row field separately. Downstream code "
                "that buckets samples by record['stage'] collapses every stage into one.",
                {
                    "row_stage_distribution": corpus["stage"],
                    "row_difficulty_distribution": corpus["difficulty"],
                    "shard_stages": sorted(
                        {shard.get("shard_stage") for shard in corpus["shards"]}
                    ),
                    "row_stage_agrees_with_shard": {
                        shard["shard"]: shard.get("row_stage_agrees_with_shard")
                        for shard in corpus["shards"]
                    },
                },
                ["WP02 item 4", "WP03 per-stage split", "WP08 curriculum", "G410-1 per-face leg"],
            )
        )

    if corpus["problems"]:
        findings.append(
            _finding(
                "row_integrity_problems",
                "info",
                "Integrity counters raised by the row decoder; a non-zero count means "
                "the row schema and the code disagree (see the per-shard blocks).",
                {"problems": corpus["problems"]},
                ["WP03 label contract"],
            )
        )
    return findings


def _claim_lines(code: Mapping[str, Any], identifier: str) -> Any:
    for claim in code["claims"]:
        if claim["id"] == identifier:
            if claim["lines"] is None:
                return {"file": claim["file"], "lines": None}
            return {"file": claim["file"], "lines": claim["lines"]}
    return None


def _not_claimed(per_shard: int | None, shard_count: int) -> list[str]:
    return [
        "Not a G410-1 teacher gate result: this audit reads labels only and never "
        "measures the teacher's clear rate on confirmed seeds.",
        "Not a capability conclusion: no student, no policy evaluation, no training, "
        "no game launch, no data collection.",
        "Not a full-corpus audit: "
        f"{shard_count} shard(s) with at most {per_shard or 'all'} rows each were read; "
        "the D1 tree has more shards and this sample does not stand in for them.",
        "Missing fields are not a pass: died / frames_advanced / trajectory_matches / "
        "verification_horizon never appearing in D1 rows is recorded as absent and "
        "blocks any survival claim, not satisfied.",
        "chosen_plan.death_frame is not an engine death: it is the geometry model's "
        "prediction copied by decide._replace, and the sampled corpus contains no "
        "non-null instance.",
        "bomb=1 rows without PLAYER_HIT are *inferred* to be engine-confirmed deaths of "
        "a verified plan from the decide.py rule-1 path plus the absent bit; the row "
        "itself still has no died field, so the inference is only as strong as the code "
        "reading recorded in code_semantics (claims code.11-code.14).",
        "verified_mask=False is not 'unsafe': unverified candidates are unlabelled for "
        "safety, not negative examples.",
        "Identical label streams across seeds do not prove identical engine states: "
        "hash_pre/hash_post differ by seed and are excluded from the fingerprint.",
        "No engine, no third_party/, no v380/v390/v400 source was modified; no D1 file "
        "was written, moved or deleted.",
    ]


def build_audit_payload(
    shard_dirs: Sequence[str | Path],
    *,
    per_shard: int | None = None,
    command: Sequence[str] | None = None,
    min_shards: int = 10,
    stages: Sequence[int] = DEFAULT_STAGES,
    per_stage: int = 2,
) -> dict[str, Any]:
    """Run the corpus audit plus the static code report into one payload."""
    resolved = resolve_shard_dirs(shard_dirs, stages=stages, per_stage=per_stage)
    if len(resolved) < min_shards:
        raise TeacherAuditError(
            f"only {len(resolved)} shard(s) selected, at least {min_shards} are required "
            "for the WP02.1 sample"
        )
    corpus = audit_corpus(resolved, per_shard=per_shard)
    code = code_semantics_report()
    stage_coverage = sorted(
        {
            int(shard["shard_stage"])
            for shard in corpus["shards"]
            if shard.get("shard_stage") is not None
        }
    )
    return {
        "schema": AUDIT_SCHEMA,
        "generated_at": _utc_now(),
        "tool": {
            "module": "touhou_rl.v410.teacher_audit",
            "version": PACKAGE_VERSION,
            "python": sys.version.split()[0],
            "command": list(command) if command is not None else None,
        },
        "d1_shards": {
            "requested": [str(entry) for entry in shard_dirs],
            "selected": [shard["shard"] for shard in corpus["shards"]],
            "count": len(corpus["shards"]),
            "per_shard_max_rows": per_shard,
            "stage_coverage": stage_coverage,
            "stage_coverage_source": (
                "shard.json stage, falling back to the shard directory name; the "
                "row-level 'stage' field is recorded separately because it is constant"
            ),
            "expected_stage_coverage": sorted(int(stage) for stage in stages),
        },
        "rows": corpus["rows"],
        "decisions": corpus["decisions"],
        "verified_mask_true_candidates": corpus["verified_mask_true_candidates"],
        "verified_decisions": corpus["verified_decisions"],
        "unverified_decisions": corpus["unverified_decisions"],
        "verified_count": corpus["verified_count"],
        "chosen_plan": corpus["chosen_plan"],
        "chosen_plan_death_frame_nonnull": corpus["chosen_plan"]["death_frame_nonnull"],
        "bomb": corpus["bomb"],
        "margin": corpus["margin"],
        "scores": corpus["scores"],
        "frames": corpus["frames"],
        "missing_fields": corpus["missing_fields"],
        "row_keys": corpus["row_keys"],
        "chosen_plan_keys": corpus["chosen_plan_keys"],
        "problems": corpus["problems"],
        "per_stage": corpus["per_stage"],
        "label_stream_diversity": corpus["label_stream_diversity"],
        "shards": corpus["shards"],
        "code_semantics": code,
        "findings": build_findings(corpus, code),
        "not_claimed": _not_claimed(per_shard, len(corpus["shards"])),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.teacher_audit",
        description=(
            "WP02.1 read-only audit of the D1 teacher labels: what they say, what they "
            "cannot say, and which code lines make that true. Never launches the game, "
            "trains or collects data."
        ),
    )
    parser.add_argument(
        "--d1-shards",
        nargs="+",
        required=True,
        metavar="PATH",
        help=(
            "shard directories (each with labels.jsonl) or roots to expand "
            "deterministically to --per-stage shards per stage"
        ),
    )
    parser.add_argument(
        "--per-shard",
        type=int,
        default=None,
        metavar="N",
        help="maximum rows read per shard (default: all rows)",
    )
    parser.add_argument("--out", type=Path, default=None, help="write the audit JSON here")
    parser.add_argument(
        "--stages",
        default=",".join(str(stage) for stage in DEFAULT_STAGES),
        help="comma separated stages used when expanding a root directory",
    )
    parser.add_argument(
        "--per-stage",
        type=int,
        default=2,
        help="shards per stage used when expanding a root directory",
    )
    parser.add_argument(
        "--min-shards",
        type=int,
        default=10,
        help="fail-closed minimum number of shards in the sample",
    )
    parser.add_argument("--quiet", action="store_true", help="only print failures")
    return parser


def _parse_stages(text: str) -> tuple[int, ...]:
    stages: list[int] = []
    for token in str(text).split(","):
        token = token.strip()
        if not token:
            continue
        try:
            stages.append(int(token))
        except ValueError as exc:
            raise TeacherAuditError(f"--stages: {token!r} is not an integer") from exc
    if not stages:
        raise TeacherAuditError("--stages: no stages given")
    return tuple(stages)


def _write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point.  Returns 0 (audit ran) or 3 (fail-closed)."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    command = [
        "python",
        "-m",
        "touhou_rl.v410.teacher_audit",
        *(list(argv) if argv is not None else list(sys.argv[1:])),
    ]
    try:
        stages = _parse_stages(args.stages)
        payload = build_audit_payload(
            args.d1_shards,
            per_shard=args.per_shard,
            command=command,
            min_shards=int(args.min_shards),
            stages=stages,
            per_stage=int(args.per_stage),
        )
    except TeacherAuditError as exc:
        print(f"teacher_audit: FAILED (fail-closed): {exc}", file=sys.stderr)
        return EXIT_AUDIT_FAILED

    failed = not payload["code_semantics"]["ok"]
    incomplete = [shard["shard"] for shard in payload["shards"]
                  if (shard["meta"].get("present") and shard["meta"].get("complete") is not True)]
    if args.out is not None:
        _write_json(args.out, payload)
    if not args.quiet:
        print(
            "teacher_audit: rows={rows} shards={shards} stages={stages} "
            "verified_mask_true_candidates={true_candidates} "
            "verified_decisions={verified} chosen_plan_death_frame_nonnull={dead} "
            "absent_fields={absent}".format(
                rows=payload["rows"],
                shards=payload["d1_shards"]["count"],
                stages=payload["d1_shards"]["stage_coverage"],
                true_candidates=payload["verified_mask_true_candidates"],
                verified=payload["verified_decisions"],
                dead=payload["chosen_plan_death_frame_nonnull"],
                absent=",".join(payload["missing_fields"]["absent"]) or "none",
            )
        )
        if args.out is not None:
            print(f"teacher_audit: wrote {args.out}")
    if failed:
        print(
            "teacher_audit: FAILED (fail-closed): the static code-semantics claims no "
            "longer hold; the label semantics in this audit are stale",
            file=sys.stderr,
        )
        return EXIT_AUDIT_FAILED
    if incomplete:
        print(
            "teacher_audit: FAILED (fail-closed): incomplete shard(s) in the sample: "
            + ", ".join(incomplete),
            file=sys.stderr,
        )
        return EXIT_AUDIT_FAILED
    return EXIT_OK


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
