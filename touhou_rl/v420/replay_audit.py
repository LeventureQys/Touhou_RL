"""Offline half of ``audit-time``: audit a legacy four-frame shard (v4.2.0).

The v4.1.0 collection block is four logical frames wide; the v4.2.0 contract
decides every **two** frames.  This module re-reads one real legacy shard and
counts, per property, how far the old data is from the new contract.  It never
writes, never starts an engine and never repairs anything.

The important distinction is between a *fail* and a *diff*:

* every failing check carries an ``explanation`` when the legacy format itself
  accounts for it (a four-frame block cannot have two-frame coverage);
* an ``unexplained`` diff is one where the data disagrees with its own declared
  structure, which is what G420-0 must be able to reach zero on.

So a legacy shard is expected to come out ``status = "fail"`` with
``unexplained_diffs == 0``: every failure is understood.  That is **not** G420-0
passing — G420-0 also needs the new two-frame sample leg (T02), which
:func:`audit_live_episode` will provide.

The online half (:func:`audit_live_episode`, T02) drives a real engine at a
two-frame beat, records one :class:`~touhou_rl.v420.contracts.SlotRecord` per
decision, compares the per-frame engine HASH sequence of two independent runs, and
re-runs the frozen model's forward pass in a second process over the observation
planes the first process saved.  Nothing in it is simulated: every number it
reports comes from an engine reply, a recorded array or a measured wall clock.
"""

from __future__ import annotations

import dataclasses
import hashlib
import importlib.util
import itertools
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

import numpy as np

from touhou_rl.spec import BTN_SHOOT
from touhou_rl.v420 import contracts as C

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Verdict vocabulary.  ``explained`` is *still a failure* for the two-frame
#: contract; it only says the cause is the known legacy format.
VERDICT_PASS = "pass"
VERDICT_FAIL = "fail"
VERDICT_EXPLAINED = "explained"
VERDICT_RECORD = "record"
VERDICTS = (VERDICT_PASS, VERDICT_FAIL, VERDICT_EXPLAINED, VERDICT_RECORD)

#: A check that cannot be evaluated (missing input) is a failure, never a skip.
MAX_SAMPLES = 5

LEGACY_ROW_SCHEMA = "v400-teacher-obs-1"
LEGACY_SHARD_SCHEMA = "v400-teacher-obs-shard-1"
#: Where a legacy row records the four frames its observation stack came from.
#: ``AfterDrawFrame`` publishes before ``++g_frameCount``, so the newest rendered
#: frame at decision ``d`` is ``d - 1``.
NEWEST_RENDER_OFFSET = -1


class AuditError(RuntimeError):
    """The shard cannot be audited, or the audit was asked for the wrong thing."""


# ---------------------------------------------------------------------------
# findings
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Finding:
    """One audited property: what was counted, and how it must be read."""

    check: str
    count: int
    verdict: str
    expected: str
    detail: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    explanation: str | None = None
    samples: tuple[Mapping[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.verdict not in VERDICTS:
            raise AuditError(f"finding {self.check}: verdict {self.verdict!r} "
                             f"not in {VERDICTS}")
        if self.verdict == VERDICT_EXPLAINED and not self.explanation:
            raise AuditError(
                f"finding {self.check}: verdict 'explained' needs an explanation; "
                f"an unexplained result must stay a plain fail")

    @property
    def is_failure(self) -> bool:
        return self.verdict in (VERDICT_FAIL, VERDICT_EXPLAINED)

    @property
    def is_unexplained(self) -> bool:
        return self.verdict == VERDICT_FAIL and not self.explanation

    def as_json(self) -> dict[str, Any]:
        return {
            "check": self.check,
            "count": int(self.count),
            "verdict": self.verdict,
            "expected": self.expected,
            "is_failure": self.is_failure,
            "is_unexplained": self.is_unexplained,
            "explanation": self.explanation,
            "detail": dict(self.detail),
            "samples": [dict(sample) for sample in self.samples],
        }


@dataclasses.dataclass
class LegacyShardFindings:
    """The whole audit of one legacy shard, plus the headline numbers."""

    shard_dir: str
    shard_key: str
    rows: int
    slots_expected: int
    slots_with_own_obs: int
    slots_with_own_label: int
    findings: dict[str, Finding]
    facts: dict[str, Any]
    schema: str = "v420-legacy-shard-audit/1"

    def failures(self) -> list[Finding]:
        return [finding for finding in self.findings.values() if finding.is_failure]

    @property
    def unexplained_diffs(self) -> int:
        """How many checks fail with no accounting for them.

        ``explained`` failures do not count: the legacy block is a *known* reason,
        so the number answers "is there anything here we do not understand?".
        """

        return sum(1 for finding in self.findings.values() if finding.is_unexplained)

    @property
    def status(self) -> str:
        """``pass`` only when nothing fails *and* nothing is unexplained.

        ``unexplained_diffs == 0`` is necessary, not sufficient: a shard whose
        every failure is understood is still a shard that does not satisfy the
        two-frame contract, so its status is ``fail``.
        """

        if self.unexplained_diffs or self.failures():
            return VERDICT_FAIL
        return VERDICT_PASS

    @property
    def contract_ready(self) -> bool:
        """Whether this shard may feed ``action-v420-2f`` training as-is."""

        return not self.failures() and not self.unexplained_diffs

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "shard_dir": self.shard_dir,
            "shard_key": self.shard_key,
            "status": self.status,
            "contract_ready": self.contract_ready,
            "unexplained_diffs": self.unexplained_diffs,
            "failures": [finding.check for finding in self.failures()],
            "counts": {
                "rows": self.rows,
                "slots_expected": self.slots_expected,
                "slots_with_own_obs": self.slots_with_own_obs,
                "slots_with_own_label": self.slots_with_own_label,
            },
            "facts": dict(self.facts),
            "findings": {name: finding.as_json()
                         for name, finding in self.findings.items()},
            "limits": [
                "offline only: this audits stored shards, no engine is started",
                "status=fail with unexplained_diffs=0 is the expected legacy "
                "outcome; it is not G420-0 passing (that needs the new two-frame "
                "sample leg too)",
                "pixel planes are not decoded here; only act_hist.npy is read",
            ],
        }


# ---------------------------------------------------------------------------
# readers
# ---------------------------------------------------------------------------
def read_labels(path: str | Path) -> list[dict[str, Any]]:
    """Read ``labels.jsonl`` as a list of dicts; a malformed line is fatal."""

    resolved = Path(path)
    if not resolved.is_file():
        raise AuditError(f"labels file does not exist: {resolved}")
    rows: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise AuditError(
                    f"{resolved}:{number} is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise AuditError(f"{resolved}:{number} is not a JSON object")
            rows.append(payload)
    if not rows:
        raise AuditError(f"{resolved} has no rows")
    return rows


def read_shard_json(shard_dir: str | Path) -> dict[str, Any]:
    """Read ``shard.json``; a missing or non-object file is fatal."""

    resolved = Path(shard_dir)
    path = resolved / "shard.json"
    if not path.is_file():
        raise AuditError(f"shard.json does not exist: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise AuditError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(payload, dict):
        raise AuditError(f"{path} must be a JSON object")
    return payload


def read_act_hist(shard_dir: str | Path, *, rows: int | None = None) -> np.ndarray:
    """Read ``obs/act_hist.npy`` and check its shape against the row count."""

    path = Path(shard_dir) / "obs" / "act_hist.npy"
    if not path.is_file():
        raise AuditError(
            f"act_hist plane does not exist: {path}; the history leg cannot be "
            f"audited without it, and skipping it silently is not an option")
    try:
        plane = np.load(path)
    except Exception as exc:  # noqa: BLE001 - any load failure is a refusal
        raise AuditError(
            f"{path} is not a readable .npy: {type(exc).__name__}: {exc}") from exc
    if plane.ndim != 3 or plane.shape[1:] != (C.ACTION_HISTORY, C.N_MOVE_FOCUS):
        raise AuditError(
            f"{path} has shape {plane.shape}, expected (rows, "
            f"{C.ACTION_HISTORY}, {C.N_MOVE_FOCUS})")
    if rows is not None and plane.shape[0] != rows:
        raise AuditError(
            f"{path} stores {plane.shape[0]} rows, labels.jsonl has {rows}")
    return plane


# ---------------------------------------------------------------------------
# small derivations
# ---------------------------------------------------------------------------
def _int_field(row: Mapping[str, Any], key: str, index: int) -> int:
    value = row.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise AuditError(f"row {index}: field {key!r} must be an int, got {value!r}")
    return value


def _plan(row: Mapping[str, Any], index: int) -> Mapping[str, Any]:
    plan = row.get("chosen_plan")
    if not isinstance(plan, Mapping):
        raise AuditError(f"row {index}: chosen_plan must be an object")
    return plan


def _slots(row: Mapping[str, Any], index: int) -> list[int]:
    slots = _plan(row, index).get("slots")
    if not isinstance(slots, list) or not slots:
        raise AuditError(f"row {index}: chosen_plan.slots must be a non-empty list")
    out: list[int] = []
    for position, value in enumerate(slots):
        if isinstance(value, bool) or not isinstance(value, int):
            raise AuditError(
                f"row {index}: chosen_plan.slots[{position}] is not an int: {value!r}")
        out.append(value)
    return out


def _scores(row: Mapping[str, Any], index: int) -> list[float] | None:
    scores = row.get("scores")
    if scores is None:
        return None
    if not isinstance(scores, list):
        raise AuditError(f"row {index}: scores must be a list")
    return [float(value) for value in scores]


def _bomb(row: Mapping[str, Any], index: int) -> int:
    value = row.get("bomb", 0)
    if isinstance(value, bool) or not isinstance(value, int):
        raise AuditError(f"row {index}: bomb must be an int, got {value!r}")
    return value


def _label_frames(row: Mapping[str, Any], index: int) -> tuple[int, ...]:
    obs = row.get("obs")
    if not isinstance(obs, Mapping):
        raise AuditError(f"row {index}: obs must be an object")
    frames = obs.get("label_frames")
    if frames is None:
        return ()
    if not isinstance(frames, list):
        raise AuditError(f"row {index}: obs.label_frames must be a list")
    return tuple(int(frame) for frame in frames)


def legacy_slots_per_row(frames_per_decision: int,
                         decision_frames: int = C.DECISION_FRAMES) -> int:
    """How many v4.2.0 decisions one legacy collection block actually contains."""

    if frames_per_decision <= 0 or decision_frames <= 0:
        raise AuditError(
            f"frames_per_decision {frames_per_decision} and decision_frames "
            f"{decision_frames} must be positive")
    if frames_per_decision % decision_frames:
        raise AuditError(
            f"frames_per_decision {frames_per_decision} is not a multiple of "
            f"decision_frames {decision_frames}")
    return frames_per_decision // decision_frames


def onehot_history(actions: Sequence[int], row: int, *, offset: int = 0
                   ) -> np.ndarray:
    """The legal ``act_hist`` buffer for ``row`` built from executed actions.

    ``offset=0`` is the contract window: the eight decisions *before* ``row``,
    oldest first, zero-padded at the front (the padding occupies the oldest
    positions, so the newest action is always the last non-zero entry).
    ``offset=1`` shifts the window one decision forward, which makes the current
    action land in the newest slot — the signature of an off-by-one leak, used
    only to *classify* a mismatch, never as an accepted value.
    """

    plane = np.zeros((C.ACTION_HISTORY, C.N_MOVE_FOCUS), dtype=np.uint8)
    indices = [row - C.ACTION_HISTORY + position + offset
               for position in range(C.ACTION_HISTORY)]
    usable = [index for index in indices if 0 <= index < len(actions)]
    start = C.ACTION_HISTORY - len(usable)
    for position, index in enumerate(usable):
        plane[start + position, int(actions[index])] = 1
    return plane


def _histogram(values: Iterable[int]) -> dict[int, int]:
    return dict(sorted(Counter(values).items()))


# ---------------------------------------------------------------------------
# the audit
# ---------------------------------------------------------------------------
def audit_legacy_shard(shard_dir: str | Path, *,
                       max_samples: int = MAX_SAMPLES) -> LegacyShardFindings:
    """Audit one legacy four-frame shard against ``action-v420-2f``.

    Every property of the specification's §0 table is counted here, with at most
    ``max_samples`` example rows kept per finding so a reader can go straight to
    the offending record instead of trusting a total.
    """

    resolved = Path(shard_dir)
    if not resolved.is_dir():
        raise AuditError(f"shard directory does not exist: {resolved}")
    rows = read_labels(resolved / "labels.jsonl")
    shard = read_shard_json(resolved)
    plane = read_act_hist(resolved, rows=len(rows))
    n = len(rows)

    def keep(samples: list[dict[str, Any]], sample: dict[str, Any]) -> None:
        if len(samples) < max_samples:
            samples.append(sample)

    # ---- structural declaration -------------------------------------------
    legacy_declared = bool(
        (shard.get("alignment") or {}).get("label_is_first_slot_not_continuation")
    ) and int(shard.get("frames_per_decision") or 0) == C.LEGACY_BLOCK_FRAMES
    alignment = shard.get("alignment") if isinstance(shard.get("alignment"), Mapping) else {}
    act_hist_decl = shard.get("act_hist") if isinstance(shard.get("act_hist"), Mapping) else {}

    row_frames_per_decision = _int_field(rows[0], "frames_per_decision", 0) if "frames_per_decision" in rows[0] else 0
    row_decision_frames = _int_field(rows[0], "decision_frames", 0) if "decision_frames" in rows[0] else C.DECISION_FRAMES
    frames_per_decision = int(shard.get("frames_per_decision") or row_frames_per_decision
                              or C.LEGACY_BLOCK_FRAMES)
    frames_per_decision = max(frames_per_decision, 1)
    slots_per_row = legacy_slots_per_row(frames_per_decision, C.DECISION_FRAMES)

    findings: dict[str, Finding] = {}

    # ---- 1. rows / slot coverage ------------------------------------------
    findings["row_count"] = Finding(
        check="row_count",
        count=n,
        verdict=VERDICT_RECORD,
        expected=f"{n} labels rows",
        detail={"decision_count": shard.get("decision_count"),
                "frames_committed": shard.get("frames_committed"),
                "seed": shard.get("seed"), "stage": shard.get("stage")},
    )

    contradictory = sum(
        1 for index, row in enumerate(rows)
        if row.get("frames_per_decision") == C.LEGACY_BLOCK_FRAMES
        and row.get("decision_frames") == C.DECISION_FRAMES
        and C.LEGACY_BLOCK_FRAMES != C.DECISION_FRAMES)
    findings["row_frame_semantics"] = Finding(
        check="row_frame_semantics",
        count=contradictory,
        verdict=VERDICT_EXPLAINED if contradictory else VERDICT_PASS,
        expected="frames_per_decision == decision_frames == 2",
        detail={"frames_per_decision": frames_per_decision,
                "decision_frames": row_decision_frames,
                "rows": contradictory,
                "reading": ("frames_per_decision is the row *stride* (4 frames "
                            "committed per label row); decision_frames is the span "
                            "the recorded label action covers (2 frames, slot 0). "
                            "Both are true of the legacy writer and the row is not "
                            "self-contradictory -- but only the 2-frame field names "
                            "the contract this data is audited against")},
        explanation=(
            "one row commits 4 logical frames (2 slots) while its label covers only "
            "the first slot's 2 frames; the row records both numbers because they "
            "answer different questions, so the pair is a documented legacy "
            "semantic, not a malformed record") if contradictory else None,
        samples=tuple({"row": index, "frames_per_decision": row.get(
            "frames_per_decision"), "decision_frames": row.get("decision_frames")}
            for index, row in enumerate(rows[:max_samples])
            if row.get("frames_per_decision") == C.LEGACY_BLOCK_FRAMES),
    )

    rows_with_obs = sum(1 for row in rows if isinstance(row.get("obs"), Mapping))
    slots_expected = n * slots_per_row
    slots_with_own_obs = rows_with_obs
    coverage_explanation = (
        f"a legacy 4-frame block stores one observation per block, so "
        f"{slots_with_own_obs} of {slots_expected} two-frame slots have their own "
        f"observation ({100.0 * slots_with_own_obs / slots_expected:.1f}%); the "
        f"second slot was executed but never observed"
        if legacy_declared else None)
    findings["slot_coverage"] = Finding(
        check="slot_coverage",
        count=slots_expected - slots_with_own_obs,
        verdict=(VERDICT_EXPLAINED if legacy_declared else VERDICT_FAIL)
        if slots_with_own_obs < slots_expected else VERDICT_PASS,
        expected=f"{slots_expected} slots with their own observation",
        detail={"slots_expected": slots_expected,
                "slots_with_own_obs": slots_with_own_obs,
                "slots_per_row": slots_per_row,
                "coverage": round(slots_with_own_obs / slots_expected, 6),
                "legacy_declared": legacy_declared},
        explanation=coverage_explanation,
        samples=tuple({"row": index} for index in range(min(max_samples, n))),
    )

    labelled_rows = sum(1 for index, row in enumerate(rows)
                        if (scores := _scores(row, index)) is not None
                        and len(scores) == C.N_MOVE_FOCUS)
    slots_with_own_label = labelled_rows
    label_explanation = (
        f"one 18-way score vector per block covers only the first slot "
        f"(shard.json alignment.label_is_first_slot_not_continuation=true): "
        f"{slots_with_own_label} of {slots_expected} slots carry their own label"
        if legacy_declared else None)
    findings["label_coverage"] = Finding(
        check="label_coverage",
        count=slots_expected - slots_with_own_label,
        verdict=(VERDICT_EXPLAINED if legacy_declared else VERDICT_FAIL)
        if slots_with_own_label < slots_expected else VERDICT_PASS,
        expected=f"{slots_expected} slots with their own label",
        detail={"slots_expected": slots_expected,
                "slots_with_own_label": slots_with_own_label,
                "slots_per_row": slots_per_row,
                "coverage": round(slots_with_own_label / slots_expected, 6),
                "legacy_declared": legacy_declared},
        explanation=label_explanation,
    )

    # ---- 2. decision frame stride ----------------------------------------
    decision_frames_by_row = [_int_field(row, "decision_frame", index)
                              for index, row in enumerate(rows)]
    strides = [decision_frames_by_row[index + 1] - decision_frames_by_row[index]
               for index in range(n - 1)]
    stride_histogram = _histogram(strides)
    stride_ok = set(stride_histogram) <= {C.DECISION_FRAMES}
    findings["decision_frame_stride"] = Finding(
        check="decision_frame_stride",
        count=sum(count for stride, count in stride_histogram.items()
                  if stride != C.DECISION_FRAMES),
        verdict=(VERDICT_PASS if stride_ok else
                 (VERDICT_EXPLAINED if legacy_declared else VERDICT_FAIL)),
        expected=f"every stride == DECISION_FRAMES ({C.DECISION_FRAMES})",
        detail={"histogram": {str(key): value
                              for key, value in stride_histogram.items()},
                "distinct_strides": sorted(stride_histogram)},
        explanation=(
            f"the legacy writer commits one 4-frame block per row, so consecutive "
            f"decision_frame values are {C.LEGACY_BLOCK_FRAMES} apart; a 2-frame "
            f"decision cannot start on these frames"
            if not stride_ok and legacy_declared else None),
        samples=tuple(
            {"row": index, "decision_frame": decision_frames_by_row[index],
             "next": decision_frames_by_row[index + 1], "stride": strides[index]}
            for index in range(min(len(strides), max_samples))
            if strides[index] != C.DECISION_FRAMES),
    )

    # ---- 3. label scope ---------------------------------------------------
    narrow_rows = 0
    narrow_samples: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        frames = _label_frames(row, index)
        if not frames:
            continue
        span = len(frames)
        if span != C.DECISION_FRAMES or slots_per_row > 1:
            narrow_rows += 1
            keep(narrow_samples, {"row": index, "label_frames": list(frames),
                                  "slots_per_row": slots_per_row})
    scope_ok = narrow_rows == 0
    findings["label_scope"] = Finding(
        check="label_scope",
        count=narrow_rows,
        verdict=(VERDICT_PASS if scope_ok else
                 (VERDICT_EXPLAINED if legacy_declared else VERDICT_FAIL)),
        expected=(f"every one of the {slots_per_row} slots covered by "
                  f"{C.DECISION_FRAMES} label frames"),
        detail={"rows_with_narrow_label": narrow_rows,
                "slots_per_row": slots_per_row,
                "label_scope": alignment.get("label_is_first_slot_not_continuation")},
        explanation=(
            "the label is the teacher's first-slot decision and applies to frames "
            "[d, d+2) only; the block's second slot is unlabelled, which the "
            "shard declares explicitly"
            if not scope_ok and legacy_declared else None),
        samples=tuple(narrow_samples),
    )

    # ---- 3b. label reuse -------------------------------------------------
    # A row that claims more label frames than one decision has, while carrying
    # a single 18-way score vector, cannot have labelled the second slot: the
    # only way to fill it is to copy slot 0's label.  That is forbidden by
    # ``alignment.label_policy`` and is *not* explained by the legacy format,
    # because the legacy format labels one slot and says so.
    reuse_rows = 0
    reuse_samples: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        frames = _label_frames(row, index)
        if len(frames) <= C.DECISION_FRAMES:
            continue
        scores = _scores(row, index)
        per_slot = row.get("scores_by_slot")
        if scores is not None and not per_slot:
            reuse_rows += 1
            keep(reuse_samples, {"row": index,
                                 "label_frames": list(frames),
                                 "score_vectors": 1,
                                 "slot_label_sources": ["teacher_slot0"]})
    findings["label_reuse_slot1_from_slot0"] = Finding(
        check="label_reuse_slot1_from_slot0",
        count=reuse_rows,
        verdict=VERDICT_PASS if not reuse_rows else VERDICT_FAIL,
        expected=(f"either {C.DECISION_FRAMES} label frames (slot 0 only) or one "
                  f"score vector per labelled slot"),
        detail={"rows": n, "rows_claiming_extra_label_frames": reuse_rows,
                "forbidden_by": "alignment.label_policy / label_bleed_allowed=false"},
        samples=tuple(reuse_samples),
    )

    # ---- 4. slot 1 action recoverability ---------------------------------
    recoverable = 0
    recoverable_samples: list[dict[str, Any]] = []
    distinguishable = 0
    for index, row in enumerate(rows):
        slots = _slots(row, index)
        if len(slots) < 2:
            continue
        if 0 <= slots[1] < C.N_MOVE_FOCUS:
            recoverable += 1
            keep(recoverable_samples, {"row": index, "slots": slots[:2]})
            if slots[1] != slots[0]:
                distinguishable += 1
    findings["slot1_action_recoverable"] = Finding(
        check="slot1_action_recoverable",
        count=recoverable,
        verdict=VERDICT_RECORD,
        expected="recorded only: the action is recoverable, the label is not",
        detail={"recoverable": recoverable,
                "distinguishable_from_slot0": distinguishable,
                "note": ("a recoverable action without an observation, a score "
                         "vector or a verification result is not a training "
                         "sample")},
        samples=tuple(recoverable_samples),
    )

    # ---- 5. history ------------------------------------------------------
    actions = [_int_field(_plan(row, index), "first_action", index)
               for index, row in enumerate(rows)]
    history_stride = int(Counter(strides).most_common(1)[0][0]) if strides else frames_per_decision
    span_frames = C.ACTION_HISTORY * history_stride
    findings["history_stride_frames"] = Finding(
        check="history_stride_frames",
        count=history_stride,
        verdict=(VERDICT_PASS if history_stride == C.DECISION_FRAMES else
                 (VERDICT_EXPLAINED if legacy_declared else VERDICT_FAIL)),
        expected=f"{C.DECISION_FRAMES} frames per history decision",
        detail={"history_stride_frames": history_stride,
                "history_span_frames": span_frames,
                "contract_span_frames": C.HISTORY_SPAN_FRAMES,
                "decisions": C.ACTION_HISTORY},
        explanation=(
            f"each history entry is one 4-frame block decision, so the 8-entry "
            f"buffer spans {span_frames} logical frames where the deployment "
            f"beats 8 two-frame decisions = {C.HISTORY_SPAN_FRAMES} frames"
            if history_stride != C.DECISION_FRAMES and legacy_declared else None),
    )

    mismatched_rows = 0
    leak_rows = 0
    other_rows = 0
    slot1_entries = 0
    history_samples: list[dict[str, Any]] = []
    for index in range(n):
        stored = plane[index]
        expected = onehot_history(actions, index, offset=0)
        if np.array_equal(stored, expected):
            pass
        elif np.array_equal(stored, onehot_history(actions, index, offset=1)):
            leak_rows += 1
            keep(history_samples, {"row": index, "kind": "current_action_leak",
                                   "expected_newest": actions[index - 1]
                                   if index else None,
                                   "stored_newest": actions[index]})
        else:
            other_rows += 1
            keep(history_samples, {"row": index, "kind": "unexpected_buffer"})
        mismatched_rows = leak_rows + other_rows
        if index >= 1 and len(_slots(rows[index - 1], index - 1)) >= 2:
            slots_previous = _slots(rows[index - 1], index - 1)
            newest = stored[C.ACTION_HISTORY - 1]
            if (slots_previous[1] != slots_previous[0]
                    and int(np.argmax(newest)) == slots_previous[1]
                    and int(newest.sum()) == 1):
                slot1_entries += 1

    findings["history_reconstruction"] = Finding(
        check="history_reconstruction",
        count=mismatched_rows,
        verdict=VERDICT_PASS if not mismatched_rows else VERDICT_FAIL,
        expected="every buffer equals the last 8 executed actions, oldest first",
        detail={"rows": n, "mismatched": mismatched_rows,
                "missing_plane_rows": 0},
        samples=tuple(history_samples),
    )

    findings["history_contains_current_or_future"] = Finding(
        check="history_contains_current_or_future",
        count=leak_rows,
        verdict=VERDICT_PASS if not leak_rows else VERDICT_FAIL,
        expected="0 buffers ending on the current decision's action",
        detail={"leak_rows": leak_rows, "other_mismatches": other_rows},
        samples=tuple(sample for sample in history_samples
                      if sample.get("kind") == "current_action_leak"),
    )

    findings["history_contains_slot1_action"] = Finding(
        check="history_contains_slot1_action",
        count=slot1_entries,
        verdict=VERDICT_PASS if slot1_entries else VERDICT_FAIL,
        expected=("the 8 entries are 8 executed decisions, so slot 1's executed "
                  "action appears too"),
        detail={"entries_from_slot1": slot1_entries,
                "distinguishable_slot1_rows": distinguishable,
                "act_hist_source": act_hist_decl.get("source"),
                "act_hist_excludes_current": act_hist_decl.get(
                    "excludes_current_action")},
        explanation=(
            f"the buffer is built from chosen_plan.first_action only "
            f"(shard.json act_hist.source), i.e. slot 0 of each block; "
            f"{distinguishable} rows have a slot-1 action distinguishable from "
            f"their slot-0 action and none of them ever enters the buffer, so half "
            f"of the executed decisions are invisible to the policy's own history"
            if not slot1_entries else None),
    )

    # ---- 6. hash chain ---------------------------------------------------
    breaks = [index for index in range(n - 1)
              if rows[index].get("hash_post") != rows[index + 1].get("hash_pre")]
    findings["hash_chain_breaks"] = Finding(
        check="hash_chain_breaks",
        count=len(breaks),
        verdict=VERDICT_PASS if not breaks else VERDICT_FAIL,
        expected="hash_post[i] == hash_pre[i+1] for every adjacent pair",
        detail={"pairs": n - 1, "breaks": len(breaks)},
        samples=tuple({"row": index, "next_row": index + 1,
                       "hash_post": rows[index].get("hash_post"),
                       "next_hash_pre": rows[index + 1].get("hash_pre")}
                      for index in breaks[:max_samples]),
    )

    # ---- 7. mask decode --------------------------------------------------
    # Three separate counters, because a *pairwise* comparison hides the truth:
    # slot 1's leading frame always matches its mask, only the block's last
    # internal frame ever differs (shoot_release clears the SHOOT bit there).
    slot0_bad = 0
    slot1_lead_bad = 0
    slot1_tail_bad = 0
    slot1_tail_release = 0
    slot1_tail_clears_shoot_only = 0
    mask_samples: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        slots = _slots(row, index)
        step_frames = row.get("step_frames")
        if not isinstance(step_frames, list) or len(step_frames) < 4:
            raise AuditError(
                f"row {index}: step_frames must be a list of at least 4 masks, got "
                f"{step_frames!r}")
        bomb = _bomb(row, index)
        expected0 = C.cand_to_mask(slots[0], bomb)
        if [step_frames[0], step_frames[1]] != [expected0, expected0]:
            slot0_bad += 1
            keep(mask_samples, {"row": index, "slot": 0,
                                "expected": expected0,
                                "step_frames": step_frames[:2]})
        if len(slots) < 2:
            continue
        expected1 = C.cand_to_mask(slots[1], 0)
        if step_frames[2] != expected1:
            slot1_lead_bad += 1
            keep(mask_samples, {"row": index, "slot": 1, "frame": "lead",
                                "expected": expected1, "got": step_frames[2]})
        if step_frames[3] != expected1:
            slot1_tail_bad += 1
            if row.get("shoot_release") is True:
                slot1_tail_release += 1
            if step_frames[3] == (expected1 & ~int(BTN_SHOOT)):
                slot1_tail_clears_shoot_only += 1
            keep(mask_samples, {"row": index, "slot": 1, "frame": "tail",
                                "expected": expected1, "got": step_frames[3],
                                "shoot_release": row.get("shoot_release")})

    findings["mask_decode_slot0"] = Finding(
        check="mask_decode_slot0",
        count=slot0_bad,
        verdict=VERDICT_PASS if not slot0_bad else VERDICT_FAIL,
        expected="cand_to_mask(slots[0], bomb) reproduces step_frames[0:2]",
        detail={"rows": n, "slot0_mismatch": slot0_bad,
                "bomb_nonzero": sum(1 for index, row in enumerate(rows)
                                    if _bomb(row, index))},
        samples=tuple(mask_samples[:max_samples]),
    )

    findings["mask_decode_slot1_lead"] = Finding(
        check="mask_decode_slot1_lead",
        count=slot1_lead_bad,
        verdict=VERDICT_PASS if not slot1_lead_bad else VERDICT_FAIL,
        expected="cand_to_mask(slots[1], 0) reproduces step_frames[2]",
        detail={"rows": n, "slot1_lead_mismatch": slot1_lead_bad,
                "note": ("step_frames[2] is the frame the second slot's action is "
                         "always transmitted on, so it must equal the decoded mask")},
        samples=tuple(mask_samples[:max_samples]),
    )

    tail_explained_all = (slot1_tail_bad == 0) or (
        slot1_tail_release == slot1_tail_bad
        and slot1_tail_clears_shoot_only == slot1_tail_bad
        and legacy_declared)
    findings["mask_decode_slot1_tail"] = Finding(
        check="mask_decode_slot1_tail",
        count=slot1_tail_bad,
        verdict=(VERDICT_PASS if slot1_tail_bad == 0 else
                 (VERDICT_EXPLAINED if tail_explained_all else VERDICT_FAIL)),
        expected="cand_to_mask(slots[1], 0) reproduces step_frames[3]",
        detail={"rows": n, "slot1_tail_mismatch": slot1_tail_bad,
                "mismatched_with_shoot_release": slot1_tail_release,
                "mismatched_by_clearing_shoot_only": slot1_tail_clears_shoot_only,
                "block_internal_frame": C.LEGACY_BLOCK_FRAMES - 1,
                "shoot_bit": int(BTN_SHOOT)},
        explanation=(
            f"all {slot1_tail_bad} mismatches are shoot_release rows and each one "
            f"differs from the decoded mask by exactly the SHOOT bit "
            f"(0x{int(BTN_SHOOT):02x}): the release rule clears the shoot bit once "
            f"per 4-frame block, i.e. only on step_frames"
            f"[{C.LEGACY_BLOCK_FRAMES - 1}], a block-period event with no "
            f"counterpart at a 2-frame beat"
            if slot1_tail_bad and tail_explained_all else None),
        samples=tuple(sample for sample in mask_samples
                      if sample.get("frame") == "tail")[-max_samples:],
    )

    # ---- 7b. per-slot registry -------------------------------------------
    # What each of the 6600 slots actually has, so "50% coverage" becomes a
    # concrete list of missing inputs instead of one ratio.
    slots_total = slots_expected
    slot1_slots = n if slots_per_row > 1 else 0
    slots_action_only = 0
    action_only_samples: list[dict[str, Any]] = []
    for index, row in enumerate(rows):
        slots = _slots(row, index)
        if len(slots) >= 2 and 0 <= slots[1] < C.N_MOVE_FOCUS:
            slots_action_only += 1
            keep(action_only_samples, {"row": index,
                                      "decision_frame": decision_frames_by_row[index]
                                      + C.DECISION_FRAMES,
                                      "slot1_cand": slots[1],
                                      "label_source": "none"})

    stored_hud_frames = {decision_frames_by_row[index] - 1 for index in range(n)}
    slot1_hud_missing = 0
    hud_samples: list[dict[str, Any]] = []
    for index in range(n):
        required = decision_frames_by_row[index] + C.DECISION_FRAMES - 1
        if required not in stored_hud_frames:
            slot1_hud_missing += 1
            keep(hud_samples, {"row": index, "slot": 1,
                               "required_hud_frame": required,
                               "stored_hud_frames_sample":
                                   sorted(stored_hud_frames)[:3]})

    stored_play_frames: set[int] = set()
    for index in range(n):
        for offset in range(C.FRAME_STACK):
            stored_play_frames.add(decision_frames_by_row[index] - C.FRAME_STACK
                                   + offset)
    play_within_shard = 0
    for index in range(n):
        window = [decision_frames_by_row[index] + C.DECISION_FRAMES - C.FRAME_STACK
                  + offset for offset in range(C.FRAME_STACK)]
        if all(frame in stored_play_frames for frame in window):
            play_within_shard += 1
    play_boundary = slot1_slots - play_within_shard

    findings["slot_registry"] = Finding(
        check="slot_registry",
        count=slots_action_only,
        verdict=VERDICT_EXPLAINED if slots_action_only else VERDICT_PASS,
        expected=(f"{slots_total} slots, each with label + play + HUD + executed "
                  f"action"),
        detail={
            "slots_total": slots_total,
            "slots_with_own_label": slots_with_own_label,
            "slots_action_only": slots_action_only,
            "slots_play_reconstructible": play_within_shard,
            "slots_play_reconstructible_including_boundary": slot1_slots,
            "slots_play_boundary_missing_successor": play_boundary,
            "slots_hud_missing": slot1_hud_missing,
            "slot0_slots": n,
            "slot1_slots": slot1_slots,
            "hud_rows_stored": len(stored_hud_frames),
            "hud_convention": ("one HUD row per 4-frame block, taken from the "
                              "window's newest frame (d-1); slot 1 would need the "
                              "HUD of frame d+1, which is never stored"),
            "play_convention": ("one 4-frame play row per block, frames "
                                "d-4..d-1; slot 1's window d-2..d+1 is "
                                "concat(play[i][2:4], play[i+1][0:2])"),
        },
        explanation=(
            f"the second slot of every block is action-only: its executed candidate "
            f"is recoverable from step_frames[2] ({slots_action_only} rows) but it "
            f"carries no teacher label, no scores and no HUD row, so it is not a "
            f"training sample; {play_within_shard} of its play windows can be "
            f"reassembled from adjacent stored blocks"
            if slots_action_only else None),
        samples=tuple(action_only_samples),
    )

    # ---- 8. bomb ---------------------------------------------------------
    bomb_nonzero = sum(1 for index, row in enumerate(rows) if _bomb(row, index))
    findings["bomb_nonzero"] = Finding(
        check="bomb_nonzero",
        count=bomb_nonzero,
        verdict=VERDICT_RECORD,
        expected="recorded only: B0 has no usable bomb policy, so bomb is fixed at 0",
        detail={"rows": n, "bomb_nonzero": bomb_nonzero},
        samples=tuple({"row": index, "bomb": row.get("bomb")}
                      for index, row in enumerate(rows[:max_samples])
                      if _bomb(row, index)),
    )

    # ---- 9. observation timing ------------------------------------------
    newest_bad = 0
    window_bad = 0
    window_padded = 0
    timing_samples: list[dict[str, Any]] = []
    window_samples: list[dict[str, Any]] = []
    render_frames_seen: set[tuple[int, ...]] = set()
    for index, row in enumerate(rows):
        obs = row.get("obs") if isinstance(row.get("obs"), Mapping) else {}
        newest = obs.get("newest_render_frame")
        render_frames = tuple(obs.get("render_frames") or ())
        if len(render_frames_seen) < 16:
            render_frames_seen.add(render_frames)
        decision_frame = decision_frames_by_row[index]
        if not isinstance(newest, int) or newest != decision_frame + NEWEST_RENDER_OFFSET:
            newest_bad += 1
            keep(timing_samples, {"row": index, "newest_render_frame": newest,
                                  "decision_frame": decision_frame})
        expected_window = tuple(range(decision_frame - C.FRAME_STACK, decision_frame))
        if render_frames == expected_window:
            continue
        pad = obs.get("pad")
        # One startup row is genuinely padded: the first decision has fewer than
        # FRAME_STACK rendered frames behind it and the writer records that as
        # ``pad``.  It is counted separately, never silently accepted.
        if decision_frame < C.FRAME_STACK and (pad or render_frames == (0,) * C.FRAME_STACK):
            window_padded += 1
            continue
        window_bad += 1
        keep(window_samples, {"row": index, "render_frames": list(render_frames),
                              "expected": list(expected_window), "pad": pad})

    findings["obs_newest_render_frame"] = Finding(
        check="obs_newest_render_frame",
        count=newest_bad,
        verdict=VERDICT_PASS if not newest_bad else VERDICT_FAIL,
        expected="newest_render_frame == decision_frame - 1",
        detail={"rows": n, "violations": newest_bad,
                "distinct_render_frames": [list(item) for item in
                                           sorted(render_frames_seen)][:16]},
        samples=tuple(timing_samples),
    )

    findings["obs_render_window"] = Finding(
        check="obs_render_window",
        count=window_bad,
        verdict=VERDICT_PASS if not window_bad else VERDICT_FAIL,
        expected=f"render_frames == [d-{C.FRAME_STACK}, d-1], strictly contiguous",
        detail={"rows": n, "violations": window_bad,
                "startup_padded_rows": window_padded,
                "note": ("the first decision's stack is startup padding and is "
                         "counted separately; every other row must be the literal "
                         "four consecutive frames before the decision")},
        samples=tuple(window_samples),
    )

    facts = {
        "schema": shard.get("schema"),
        "seed": shard.get("seed"),
        "stage": shard.get("stage"),
        "difficulty": shard.get("difficulty"),
        "decision_count": shard.get("decision_count"),
        "frames_committed": shard.get("frames_committed"),
        "frames_per_decision": frames_per_decision,
        "decision_frames": row_decision_frames,
        "slots_per_row": slots_per_row,
        "mask_decode_mismatches": {
            "slot0_mismatch": slot0_bad,
            "slot1_lead_mismatch": slot1_lead_bad,
            "slot1_tail_mismatch": slot1_tail_bad,
        },
        "slots": {
            "slots_total": slots_total,
            "slots_with_own_label": slots_with_own_label,
            "slots_action_only": slots_action_only,
            "slots_play_reconstructible": play_within_shard,
            "slots_play_reconstructible_including_boundary": slot1_slots,
            "slots_hud_missing": slot1_hud_missing,
        },
        "first_decision_frame": shard.get("first_decision_frame"),
        "last_decision_frame": shard.get("last_decision_frame"),
        "obs_spec_version": shard.get("obs_spec_version"),
        "obs_spec_digest": shard.get("obs_spec_digest"),
        "legacy_declared": legacy_declared,
        "alignment": dict(alignment),
        "hash_alignment": (shard.get("report") or {}).get("hash_alignment"),
        "deaths_observed": shard.get("deaths_observed"),
        "stage_clear": shard.get("stage_clear"),
        "stop_reason": shard.get("stop_reason"),
        "decision_frame_stride_histogram": {
            str(key): value for key, value in stride_histogram.items()},
        "history_actions": "chosen_plan.first_action",
        "history_span_frames": span_frames,
        "contract_history_span_frames": C.HISTORY_SPAN_FRAMES,
        "contract_version": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
    }

    return LegacyShardFindings(
        shard_dir=str(resolved),
        shard_key=str(shard.get("shard") or resolved.name),
        rows=n,
        slots_expected=slots_expected,
        slots_with_own_obs=slots_with_own_obs,
        slots_with_own_label=slots_with_own_label,
        findings=findings,
        facts=facts,
    )


# ---------------------------------------------------------------------------
# online layer (T02)
# ---------------------------------------------------------------------------
#: Schema tags of the three artefacts the online leg writes.
LIVE_RUN_SCHEMA = "v420-live-run/1"
LIVE_FORWARD_SCHEMA = "v420-live-forward/1"
LIVE_REPORT_SCHEMA = "v420-live-audit/1"

#: Every check the online leg *runs* per slot and counts.  The first seven are the
#: contract's own fail-closed validators; the last three are the online-only
#: properties that make those seven mean something (the mask the engine received
#: really is the recorded candidate, it is the same mask on both frames of the
#: slot, and the assembled record re-validates as a whole).
LIVE_CHECKS = (
    "check_decision_span",
    "check_history_length",
    "check_history_frames",
    "check_no_future",
    "check_history_excludes_current",
    "check_contiguous_render_frames",
    "check_key_timing",
    "cand_to_mask_round_trip",
    "mask_stable_within_slot",
    "slot_record_consistent",
)

#: Logical frames a segment must run before its first auditable decision: eight
#: executed two-frame decisions fill the history window and four rendered frames
#: fill the stack exactly at ``d = ACTION_HISTORY * DECISION_FRAMES = 16``.
PREROLL_FRAMES = C.ACTION_HISTORY * C.DECISION_FRAMES

#: The pre-registered deterministic policy modes.  ``cycle`` rotates the 18
#: candidates one per slot, so the audit measures time and HASH rather than skill.
POLICY_MODES = ("cycle",)
DEFAULT_DEVICE = "cpu"

#: ``xvfb-run`` wrapper for the rendering engine role (``role="env"`` renders).
XVFB_RUN = "xvfb-run"
XVFB_ARGS = ("-a", "-s", "-screen 0 1024x768x24")

#: The two small files the engine rewrites, and the two large immutable blobs that
#: are symlinked instead of copied.  This is what "the engine gets a copy" means
#: here: a few kilobytes per run instead of 474 MB, and the corpus is never
#: opened for writing.
PRIVATE_DATA_COPY = ("score.dat", "th08.cfg")
PRIVATE_DATA_LINK = ("th08.dat", "thbgm.dat")
#: Places a private engine data directory may never live: they hold read-only
#: evidence (see ``contracts.FORBIDDEN_OUTPUT_MARKERS`` for the same rule).
FORBIDDEN_PRIVATE_DIR_MARKERS = (
    "/root/v400-data",
    ".tmp_v400_",
    ".tmp_v410_",
    "Document/Update/Alpha/v4.1.0",
    "Document/Update/Alpha/v4.0.0",
)

#: Files inside a live run directory.
RUN_SUMMARY = "run.json"
RUN_SLOTS = "slots.jsonl"
RUN_FRAME_HASHES = "frame_hashes.json"
RUN_OBS_PLAY = "obs_play.npy"
RUN_OBS_HUD = "obs_hud.npy"
RUN_OBS_HIST = "obs_hist.npy"
RUN_LOGITS_ONLINE = "logits_online.npy"
RUN_LOGITS_OFFLINE = "logits_offline.npy"
RUN_FORWARD_OFFLINE = "forward_offline.json"

#: The frozen model input planes, in the order the arm reads them.
FORWARD_INPUTS = ("play", "hud", "act_hist")
#: Shapes/dtypes the deployment input must have.  Kept next to the leg that reads
#: them so the record can state what it verified instead of what it assumed.
OBS_CONTRACT_SHAPES: dict[str, tuple[int, ...]] = {
    "play": (C.FRAME_STACK, *C.PLAY_SHAPE),
    "hud": C.HUD_SHAPE,
    "act_hist": (C.ACTION_HISTORY, C.N_MOVE_FOCUS),
}


def bytes_sha256(array: np.ndarray) -> str:
    """sha256 of an array's C-contiguous bytes (shape and dtype are the caller's)."""

    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def history_plane(history: Sequence[int]) -> np.ndarray:
    """The ``(8,18)`` one-hot ``act_hist`` for the last eight executed actions.

    Padding occupies the oldest rows, so the newest executed action is always the
    last non-zero row.  That is exactly the rule :func:`onehot_history` applies to
    a stored corpus, which is what makes the live buffer and the training buffer
    literally the same bytes instead of two similar notions.
    """

    plane = np.zeros((C.ACTION_HISTORY, C.N_MOVE_FOCUS), dtype=np.uint8)
    recent = list(history)[-C.ACTION_HISTORY:]
    start = C.ACTION_HISTORY - len(recent)
    for offset, cand in enumerate(recent):
        if isinstance(cand, bool) or not isinstance(cand, int):
            raise AuditError(f"history candidate {cand!r} is not an int")
        if not 0 <= cand < C.N_MOVE_FOCUS:
            raise AuditError(f"history candidate {cand} outside [0, {C.N_MOVE_FOCUS})")
        plane[start + offset, cand] = 1
    return plane


def slot_history(executed: Sequence[int], executed_frames: Sequence[int],
                 decision_frame: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """The history window a slot may claim: the eight decisions before it.

    Returns empty tuples when fewer than eight decisions have been executed, which
    is a *contract violation* the caller records rather than a small history: a
    slot that cannot show eight executed two-frame actions is not a two-frame
    sample, it is the first few frames of an episode.
    """

    if len(executed) < C.ACTION_HISTORY or len(executed_frames) < C.ACTION_HISTORY:
        return (), ()
    history = tuple(int(value) for value in executed[-C.ACTION_HISTORY:])
    frames = tuple(int(value) for value in executed_frames[-C.ACTION_HISTORY:])
    if frames != C.history_frames_for(decision_frame):
        # Do not "fix" the window: hand back what was executed so the validator
        # reports the real mismatch instead of a passing invention.
        return history, frames
    return history, frames


def cycle_policy(offset: int = 0) -> Callable[[int], int]:
    """The pre-registered deterministic policy: candidate ``slot_index % 18``."""

    def pick(slot_index: int) -> int:
        return (int(slot_index) + int(offset)) % C.N_MOVE_FOCUS

    return pick


# ---------------------------------------------------------------------------
# the engine -> frame stream adapter
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True, eq=False)
class FrameCapture:
    """One engine frame: its absolute number, its HASH, and the render it published.

    ``frame`` is the engine's own ``FrameCount`` *after* the advance, which the
    probe in ``Document/Update/A***/v4.2.0/evidence/T02`` confirmed equals the
    shared block's header frame and the ``STATE`` frame.  The render published by
    that advance is logical frame ``frame - 1`` (``AfterDrawFrame`` publishes
    before ``++gFrameCount``), so ``render_frame = frame - 1`` and the newest
    render visible at decision ``d`` is ``d - 1``.
    """

    frame: int
    hash: str | None
    render_frame: int
    mask: int | None = None
    play_sha: str | None = None
    hud_sha: str | None = None
    reset: bool = False
    end: str | None = None
    state: Mapping[str, Any] | None = None
    play: np.ndarray | None = None
    hud: np.ndarray | None = None


def _default_pixels_of(env: Any) -> np.ndarray:
    return env.shm.pixels()


def _default_state_reader(env: Any) -> dict[str, Any]:
    from touhou_rl.v400.labels.state import decode_state

    return decode_state(env.shm.state())


def _default_encode(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from touhou_rl.v400.student import obs_spec_v3

    return obs_spec_v3.encode_planes_v3(pixels)


def real_env_factory(*, engine: str, data_dir: str, shm_prefix: str,
                     decision_frames: int = C.DECISION_FRAMES,
                     max_frames: int = 200_000, role: str = "env") -> Callable[[], Any]:
    """A factory of fresh :class:`Th08Env` objects, one per segment.

    Each call gets its own shared-memory name: a segment that ends (game over,
    stage clear) is followed by a *new* engine process rather than a reset of the
    old one, so a restarted engine can never inherit a stale block.
    """

    counter = itertools.count()

    def build() -> Any:
        from touhou_rl.v400.gym.env import Th08Env

        return Th08Env(engine, data_dir, shm_name=f"{shm_prefix}-{next(counter)}",
                       role=role, decision_frames=decision_frames,
                       max_frames=max_frames)

    return build


class EngineFrameStream:
    """Drive a real env at a two-frame beat and emit one capture per engine frame.

    The class owns *nothing* about the audit: it advances frames, publishes the
    render plane of each one and stops a segment when the engine says the episode
    ended.  :func:`audit_captures` decides what a frame means.
    """

    def __init__(self, env_factory: Callable[[], Any], start: Any, *, policy: Any,
                 pixels_of: Callable[[Any], np.ndarray] | None = None,
                 state_reader: Callable[[Any], Mapping[str, Any]] | None = None,
                 encode: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
                 decision_frames: int = C.DECISION_FRAMES,
                 max_segments: int = 8) -> None:
        if decision_frames != C.DECISION_FRAMES:
            raise AuditError(
                f"decision_frames {decision_frames} != {C.DECISION_FRAMES}; the "
                f"online audit only measures the two-frame contract")
        if max_segments < 1:
            raise AuditError(f"max_segments must be >= 1, got {max_segments}")
        self._env_factory = env_factory
        self._start = start
        self._policy = policy
        self._pixels_of = pixels_of or _default_pixels_of
        self._state_reader = state_reader or _default_state_reader
        self._encode = encode or _default_encode
        self._decision_frames = decision_frames
        self._max_segments = max_segments
        #: Filled while :meth:`captures` runs, one entry per episode segment.
        self.segments: list[dict[str, Any]] = []

    # -- one frame --------------------------------------------------------
    def _capture(self, env: Any, frame: int, *, reply: Any, mask: int,
                 end: str | None) -> FrameCapture:
        pixels = self._pixels_of(env)
        play, hud = self._encode(pixels)
        state = self._state_reader(env)
        return FrameCapture(
            frame=int(frame),
            hash=((reply.hash or "").strip().lower() or None) if reply is not None else None,
            render_frame=int(frame) - 1,
            mask=int(mask),
            play_sha=bytes_sha256(play),
            hud_sha=bytes_sha256(hud),
            end=end,
            state={key: state[key] for key in ("deaths", "lives_remaining", "stage")
                   if key in state},
            play=np.ascontiguousarray(play, dtype=np.uint8),
            hud=np.ascontiguousarray(hud, dtype=np.uint8),
        )

    def captures(self) -> Iterator[FrameCapture]:
        global_slot = 0
        for segment_index in range(self._max_segments):
            with self._env_factory() as env:
                env.reset(self._start)
                pixels = self._pixels_of(env)
                play, hud = self._encode(pixels)
                start_state = self._state_reader(env)
                start_stage = int(start_state.get("stage", 0))
                # The record is opened before the first frame and closed when the
                # segment ends, so a consumer that stops at its frame budget still
                # leaves behind a segment that says it was cut, not one that looks
                # like a completed episode.
                self.segments.append({
                    "segment": segment_index,
                    "start_frame": 0,
                    "start_hash": env.last_reset_hash,
                    "start_state": {key: start_state[key]
                                    for key in ("deaths", "lives_remaining", "stage")
                                    if key in start_state},
                })
                yield FrameCapture(
                    frame=0,
                    hash=(env.last_reset_hash or None),
                    render_frame=-1,
                    reset=True,
                    state={key: start_state[key]
                           for key in ("deaths", "lives_remaining", "stage")
                           if key in start_state},
                    play=np.ascontiguousarray(play, dtype=np.uint8),
                    hud=np.ascontiguousarray(hud, dtype=np.uint8),
                )
                frame = 0
                end: str | None = None
                while end is None:
                    cand = int(self._policy(global_slot))
                    global_slot += 1
                    mask = C.cand_to_mask(cand, 0)
                    for _ in range(self._decision_frames):
                        reply = env.advance(mask, 1)
                        advanced = int(getattr(reply, "advanced", 0))
                        if advanced != 1:
                            raise AuditError(
                                f"engine advanced {advanced} frames for one advance "
                                f"call at frame {frame}; a two-frame decision cannot "
                                f"be recorded on a partial advance")
                        frame = int(getattr(reply, "frame", frame + 1))
                        end = self._end_reason(reply, self._state_reader(env),
                                               start_stage)
                        yield self._capture(env, frame, reply=reply, mask=mask, end=end)
                        if end is not None:
                            break
                self.segments.append({
                    "segment": segment_index,
                    "start_frame": 0,
                    "start_hash": env.last_reset_hash,
                    "end_frame": frame,
                    "end_reason": end,
                    "start_state": {key: start_state[key]
                                    for key in ("deaths", "lives_remaining", "stage")
                                    if key in start_state},
                    "end_state": self._state_reader(env),
                })

    @staticmethod
    def _end_reason(reply: Any, state: Mapping[str, Any],
                    start_stage: int = 0) -> str | None:
        """Why this frame ended its segment, or ``None`` while it continues."""

        if bool(getattr(reply, "exit", False)):
            return "game_over" if bool(getattr(reply, "game_over", False)) else "engine_exit"
        if int(state.get("stage", 0)) > int(start_stage):
            return "stage_clear"
        return None


def measure_input_latency(env_factory: Callable[[], Any], start: Any, *,
                          state_reader: Callable[[Any], Mapping[str, Any]] | None = None,
                          idle_cand: int = 0, probe_cand: int = 3,
                          idle_frames: int = 8, pulse_frames: int = 6) -> dict[str, Any]:
    """Measure which logical frame the mask transmitted at ``d`` first affects.

    ``check_key_timing`` requires ``key_send_frame < key_effective_frame``; that is
    a claim about the engine, so the audit measures it once per run instead of
    assuming it: idle for a few frames, transmit a directional mask, and find the
    first reply whose player position moved.  Because the reply with frame count
    ``f`` publishes the simulation of logical frame ``f - 1``, the first affected
    logical frame is ``f - 1`` and the engine's input latency is
    ``f - send_frame - 1``.
    """

    state_of = state_reader or _default_state_reader
    idle_positions: list[list[float]] = []
    pulse_trace: list[dict[str, Any]] = []
    send_frame: int | None = None
    with env_factory() as env:
        env.reset(start)
        frame = int(state_of(env).get("frame", 0))
        for _ in range(idle_frames):
            reply = env.advance(C.cand_to_mask(idle_cand, 0), 1)
            frame = int(getattr(reply, "frame", frame + 1))
            state = state_of(env)
            idle_positions.append([float(state["player_x"]), float(state["player_y"]),
                                   float(frame)])
        send_frame = int(idle_positions[-1][2]) if idle_positions else frame
        for _ in range(pulse_frames):
            reply = env.advance(C.cand_to_mask(probe_cand, 0), 1)
            frame = int(getattr(reply, "frame", frame + 1))
            state = state_of(env)
            pulse_trace.append({"reply_frame": frame,
                                "player_x": float(state["player_x"]),
                                "player_y": float(state["player_y"])})
    baseline = (idle_positions[-1][0], idle_positions[-1][1]) if idle_positions else None
    changed = None
    if baseline is not None:
        for row in pulse_trace:
            if (row["player_x"], row["player_y"]) != baseline:
                changed = row
                break
    latency = (int(changed["reply_frame"]) - int(send_frame) - 1
               if changed is not None else None)
    return {
        "idle_frames": idle_frames,
        "pulse_frames": pulse_frames,
        "idle_cand": int(idle_cand),
        "probe_cand": int(probe_cand),
        "send_frame": send_frame,
        "idle_positions": [[row[0], row[1]] for row in idle_positions],
        "pulse_trace": pulse_trace,
        "first_changed_reply_frame": (int(changed["reply_frame"])
                                     if changed is not None else None),
        "measured_latency_frames": latency,
        "conclusive": changed is not None,
        "reading": (
            "the reply with frame count f publishes the simulation of logical frame "
            "f-1, so the first logical frame the transmitted mask affects is "
            "first_changed_reply_frame - 1 and the engine's own input latency is "
            "first_changed_reply_frame - send_frame - 1"),
    }


# ---------------------------------------------------------------------------
# the slot audit (pure logic: no engine, no torch)
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class LiveAudit:
    """The recorded result of one online run, plus every check it counted."""

    seed: int
    frames_audited: int
    slots: list[dict[str, Any]]
    frame_hashes: list[list[Any]]
    checks: dict[str, int]
    violations: dict[str, int]
    anomalies: dict[str, int]
    samples: list[dict[str, Any]]
    segments: list[dict[str, Any]]
    truncated_slots: int
    target_frames: int
    preroll_frames: int
    effective_offset: int
    latency: Mapping[str, Any] | None
    play_rows: list[np.ndarray]
    hud_rows: list[np.ndarray]
    hist_rows: list[np.ndarray]
    logits_rows: list[np.ndarray]
    stopped_reason: str = "target_reached"
    device: str = DEFAULT_DEVICE

    @property
    def unexplained_diffs(self) -> int:
        """Checks that failed plus engine facts the audit could not attribute."""

        return sum(self.violations.values()) + sum(self.anomalies.values())

    @property
    def labels(self) -> dict[str, Any]:
        """How many audited slots carry a teacher label of their own (none do).

        The audit policy is a fixed cycle, not a teacher, so this is a measured
        zero and never a claim: G420-0's L1 needs a per-slot teacher query, which
        is a re-collection task.
        """

        return {
            "slots": len(self.slots),
            "slots_with_own_label": sum(1 for slot in self.slots
                                        if slot["label_source"] != "none"),
            "slots_with_own_obs": len(self.slots),
            "label_source": "none",
            "reason": ("the online audit's policy is a deterministic cycle, not a "
                       "teacher; a per-slot teacher query belongs to re-collection"),
        }

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": LIVE_RUN_SCHEMA,
            "contract": C.CONTRACT_VERSION,
            "obs_contract": C.OBS_CONTRACT,
            "action_contract": C.ACTION_CONTRACT,
            "seed": self.seed,
            "device": self.device,
            "frames_audited": self.frames_audited,
            "target_frames": self.target_frames,
            "preroll_frames": self.preroll_frames,
            "decision_frames": C.DECISION_FRAMES,
            "slots": len(self.slots),
            "slot_ids": [slot["slot_id"] for slot in self.slots][:5],
            "first_decision_frame": (self.slots[0]["decision_frame"]
                                     if self.slots else None),
            "last_decision_frame": (self.slots[-1]["decision_frame"]
                                    if self.slots else None),
            "checks": dict(self.checks),
            "violations": dict(self.violations),
            "anomalies": dict(self.anomalies),
            "unexplained_diffs": self.unexplained_diffs,
            "truncated_slots": self.truncated_slots,
            "samples": [dict(sample) for sample in self.samples],
            "segments": [dict(segment) for segment in self.segments],
            "labels": self.labels,
            "key_timing": {
                "effective_offset": self.effective_offset,
                "measured": dict(self.latency) if self.latency is not None else None,
            },
            "hashes": {
                "frames_recorded": len(self.frame_hashes),
                "first": self.frame_hashes[0] if self.frame_hashes else None,
                "last": self.frame_hashes[-1] if self.frame_hashes else None,
            },
            "forward": {
                "logits_rows": len(self.logits_rows),
                "logits_shape": (list(self.logits_rows[0].shape)
                                 if self.logits_rows else None),
                "logits_sha256": [bytes_sha256(row) for row in self.logits_rows],
            },
            "obs": {
                "shapes": {name: list(shape)
                           for name, shape in OBS_CONTRACT_SHAPES.items()},
                "dtypes": {name: "uint8" for name in FORWARD_INPUTS},
            },
            "stopped_reason": self.stopped_reason,
        }


def audit_captures(captures: Iterable[FrameCapture], *, seed: int, target_frames: int,
                   preroll_frames: int = PREROLL_FRAMES,
                   forward: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
                   | None = None,
                   history_of: Callable[[Sequence[int], Sequence[int], int],
                                        tuple[tuple[int, ...], tuple[int, ...]]]
                   | None = None,
                   effective_offset: int = 1,
                   max_frames: int | None = None,
                   device: str = DEFAULT_DEVICE,
                   max_samples: int = MAX_SAMPLES) -> LiveAudit:
    """Turn a frame stream into slot records, counted checks and HASH sequences.

    This function never touches an engine: it consumes :class:`FrameCapture`
    values, so the unit tests drive it with a fake stream and the real run drives
    it with :class:`EngineFrameStream`.  Exactly the same code runs in both cases,
    which is the point — a test that exercised a different path would prove
    nothing about the live leg.

    ``max_frames`` is a hard stop, not an optimisation.  A stream that keeps
    producing frames while *no* slot is accepted (because every slot fails a check)
    would otherwise consume memory and engine time until the outer timeout, so the
    budget is enforced here and recorded as an anomaly that fails the leg.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AuditError(f"seed must be an int, got {seed!r}")
    if target_frames <= 0:
        raise AuditError(f"target_frames must be >= 1, got {target_frames}")
    if preroll_frames < 0:
        raise AuditError(f"preroll_frames must be >= 0, got {preroll_frames}")
    budget = (int(max_frames) if max_frames is not None
              else preroll_frames + 8 * C.DECISION_FRAMES * int(target_frames))
    if budget <= 0:
        raise AuditError(f"max_frames must be >= 1, got {max_frames}")
    build_history = history_of if history_of is not None else slot_history

    checks = {name: 0 for name in LIVE_CHECKS}
    violations = {name: 0 for name in LIVE_CHECKS}
    anomalies: dict[str, int] = {}
    samples: list[dict[str, Any]] = []
    slots: list[dict[str, Any]] = []
    frame_hashes: list[list[Any]] = []
    segments: list[dict[str, Any]] = []
    executed: list[int] = []
    executed_at: list[int] = []
    render_buffer: deque[FrameCapture] = deque(maxlen=C.FRAME_STACK)
    pending: list[FrameCapture] = []
    stack_at_decision: tuple[FrameCapture, ...] = ()
    play_rows: list[np.ndarray] = []
    hud_rows: list[np.ndarray] = []
    hist_rows: list[np.ndarray] = []
    logits_rows: list[np.ndarray] = []
    frames_audited = 0
    frames_seen = 0
    truncated_slots = 0
    stopped_reason = "target_reached"

    def record_sample(payload: dict[str, Any]) -> None:
        if len(samples) < max_samples * len(LIVE_CHECKS):
            samples.append(payload)

    def bump(counter: dict[str, int], key: str) -> None:
        counter[key] = counter.get(key, 0) + 1

    for capture in captures:
        if capture.reset:
            render_buffer.clear()
            pending.clear()
            executed.clear()
            executed_at.clear()
            render_buffer.append(capture)
            segments.append({
                "segment": len(segments),
                "start_frame": int(capture.frame),
                "start_hash": capture.hash,
                "start_state": dict(capture.state or {}),
            })
            continue

        if capture.hash is not None:
            frame_hashes.append([int(capture.frame), capture.hash])
        elif capture.end is None:
            bump(anomalies, "frame_without_hash")
            record_sample({"kind": "frame_without_hash", "frame": int(capture.frame)})

        # The stack of a decision must be the four renders that already existed at
        # its decision point, so it is snapshotted *before* the slot's own two
        # frames are pushed: at decision ``d`` the newest visible render is ``d-1``
        # and the buffer holds the replies up to frame count ``d``.
        if not pending:
            stack_at_decision = tuple(render_buffer)[-C.FRAME_STACK:]
        render_buffer.append(capture)
        pending.append(capture)

        if len(pending) == C.DECISION_FRAMES:
            first, second = pending[0], pending[1]
            decision_frame = int(first.frame) - 1
            # ``reply.frame`` is the engine's counter *after* the advance, so the
            # two advances of one decision move it by one each: the decision's own
            # duration is ``last_frame - decision_frame`` = 2.
            duration = int(second.frame) - decision_frame
            stack = stack_at_decision
            render_frames = tuple(int(item.render_frame) for item in stack)
            history, history_frames = build_history(executed, executed_at,
                                                    decision_frame)
            mask = int(first.mask if first.mask is not None else -1)
            decoded = None
            try:
                decoded = C.mask_to_cand(mask)
            except C.ContractError:
                decoded = None
            cand, bomb = decoded if decoded is not None else (-1, -1)
            send_frame = decision_frame
            effective_frame = decision_frame + int(effective_offset)
            before = dict(violations)
            context = {"slot": len(slots), "decision_frame": decision_frame}
            # A decision inside the pre-roll window has no four-frame render stack
            # and no eight-decision history behind it yet, so it is not a sample:
            # nothing is counted for it and it raises no violation.  Its action
            # still enters the history, because the engine really executed it.
            counted = decision_frame >= preroll_frames

            def run_check(name: str, fn: Callable[[], Any]) -> None:
                if not counted:
                    return
                try:
                    fn()
                except C.ContractError as exc:
                    violations[name] += 1
                    record_sample({"kind": "violation", "check": name,
                                   "decision_frame": context["decision_frame"],
                                   "slot": context["slot"], "error": str(exc)})
                else:
                    checks[name] += 1

            run_check("check_decision_span",
                      lambda: C.check_decision_span(decision_frame, duration))
            run_check("check_history_length",
                      lambda: C.check_history_length(history))
            run_check("check_history_frames",
                      lambda: C.check_history_frames(history_frames, decision_frame))
            run_check("check_no_future",
                      lambda: C.check_no_future(history_frames, decision_frame))
            run_check("check_history_excludes_current",
                      lambda: C.check_history_excludes_current(
                          history, cand, history_frames=history_frames,
                          decision_frame=decision_frame))
            run_check("check_contiguous_render_frames",
                      lambda: C.check_contiguous_render_frames(render_frames,
                                                               decision_frame))
            run_check("check_key_timing",
                      lambda: C.check_key_timing(send_frame, effective_frame,
                                                 decision_frame))
            run_check("cand_to_mask_round_trip",
                      lambda: _assert_mask_round_trip(mask, cand, bomb))
            run_check("mask_stable_within_slot",
                      lambda: _assert_mask_stable(first, second))

            clean = counted and all(violations[name] == before[name]
                                    for name in LIVE_CHECKS)
            if clean:
                try:
                    record = C.build_slot_record(
                        slot_id=len(slots), episode_seed=seed,
                        decision_frame=decision_frame, cand=cand, bomb=bomb,
                        obs_render_frames=render_frames, history=history,
                        history_frames=history_frames, label_source="none",
                        label_verified=False, block_index=len(segments) - 1,
                        slot_in_block=0, duration_frames=duration)
                except C.ContractError as exc:
                    violations["slot_record_consistent"] += 1
                    record_sample({"kind": "violation",
                                   "check": "slot_record_consistent",
                                   "decision_frame": decision_frame,
                                   "error": str(exc)})
                else:
                    checks["slot_record_consistent"] += 1
                    play_stack = np.stack([item.play for item in stack])
                    hud_plane = stack[-1].hud
                    hist_plane = history_plane(history)
                    _assert_obs_shapes(play_stack, hud_plane, hist_plane)
                    logits = None
                    if forward is not None:
                        logits = np.asarray(forward(play_stack, hud_plane, hist_plane),
                                            dtype=np.float32)
                        if logits.shape != (C.N_MOVE_FOCUS,):
                            raise AuditError(
                                f"the frozen model returned {logits.shape} logits, "
                                f"expected ({C.N_MOVE_FOCUS},)")
                    row = record.as_json()
                    row.update({
                        "render_shas": [
                            {"render_frame": int(item.render_frame),
                             "play_sha256": item.play_sha,
                             "hud_sha256": item.hud_sha}
                            for item in stack],
                        "key_send_frame": send_frame,
                        "key_effective_frame": effective_frame,
                        "elapsed_frames_observed": duration,
                        "mask_hex": f"0x{mask:04x}",
                        "logits_sha256": (bytes_sha256(logits)
                                          if logits is not None else None),
                        "logits": ([float(value) for value in logits]
                                   if logits is not None else None),
                        "segment": len(segments) - 1,
                    })
                    slots.append(row)
                    frames_audited += duration
                    play_rows.append(np.ascontiguousarray(play_stack))
                    hud_rows.append(np.ascontiguousarray(hud_plane))
                    hist_rows.append(np.ascontiguousarray(hist_plane))
                    if logits is not None:
                        logits_rows.append(np.ascontiguousarray(logits))
            pending.clear()
            # The engine really executed this candidate, so it enters the history
            # whether or not the slot was accepted as a sample: dropping it would
            # make the next slot's history disagree with what the engine saw.
            if 0 <= cand < C.N_MOVE_FOCUS:
                executed.append(int(cand))
                executed_at.append(decision_frame)

        if capture.end is not None:
            if pending:
                truncated_slots += 1
                record_sample({"kind": "truncated_slot",
                               "decision_frame": int(pending[0].frame) - 1,
                               "frames_committed": len(pending),
                               "end_reason": capture.end})
                pending.clear()
            terminal, note = classify_live_segment(
                start_state=segments[-1].get("start_state") if segments else {},
                end_state=dict(capture.state or {}),
                end_reason=capture.end)
            if segments:
                segments[-1].update({
                    "end_frame": int(capture.frame),
                    "end_reason": capture.end,
                    "end_state": dict(capture.state or {}),
                    "terminal_kind": terminal,
                    "terminal_note": note,
                })
            if terminal == "unknown":
                bump(anomalies, "unknown_terminal")
                record_sample({"kind": "unknown_terminal", "frame": int(capture.frame),
                               "end_reason": capture.end, "note": note})

        if frames_audited >= target_frames:
            stopped_reason = "target_reached"
            break
        frames_seen += 1
        if frames_seen >= budget:
            stopped_reason = "frame_budget"
            bump(anomalies, "frame_budget_exceeded")
            record_sample({"kind": "frame_budget_exceeded", "frames_seen": frames_seen,
                           "frames_audited": frames_audited, "budget": budget,
                           "error": (f"the stream produced {frames_seen} frames while "
                                     f"only {frames_audited} of the requested "
                                     f"{target_frames} frames were accepted")})
            break

    return LiveAudit(
        seed=seed,
        frames_audited=frames_audited,
        slots=slots,
        frame_hashes=frame_hashes,
        checks=checks,
        violations=violations,
        anomalies=anomalies,
        samples=samples,
        segments=segments,
        truncated_slots=truncated_slots,
        target_frames=target_frames,
        preroll_frames=preroll_frames,
        effective_offset=int(effective_offset),
        latency=None,
        play_rows=play_rows,
        hud_rows=hud_rows,
        hist_rows=hist_rows,
        logits_rows=logits_rows,
        stopped_reason=stopped_reason,
        device=device,
    )


def _assert_mask_round_trip(mask: int, cand: int, bomb: int) -> None:
    """The mask the engine received must decode to the recorded candidate."""

    if cand < 0:
        raise C.ContractError(f"mask 0x{int(mask):04x} does not decode to a candidate")
    if C.cand_to_mask(cand, bomb) != int(mask):
        raise C.ContractError(
            f"cand_to_mask({cand}, {bomb}) != the transmitted mask 0x{int(mask):04x}")


def _assert_mask_stable(first: FrameCapture, second: FrameCapture) -> None:
    """Both frames of one decision must have been driven by the same mask."""

    if first.mask != second.mask:
        raise C.ContractError(
            f"the slot's two frames were driven by different masks "
            f"0x{int(first.mask or 0):04x} / 0x{int(second.mask or 0):04x}")


def _assert_obs_shapes(play: np.ndarray, hud: np.ndarray, hist: np.ndarray) -> None:
    for name, array in (("play", play), ("hud", hud), ("act_hist", hist)):
        expected = OBS_CONTRACT_SHAPES[name]
        if tuple(array.shape) != expected:
            raise AuditError(f"{name} plane shape {tuple(array.shape)} != {expected}")
        if array.dtype != np.uint8:
            raise AuditError(f"{name} plane dtype {array.dtype} is not uint8")


def classify_live_segment(*, start_state: Mapping[str, Any],
                          end_state: Mapping[str, Any],
                          end_reason: str) -> tuple[str, str]:
    """Map one segment end onto :data:`contracts.TERMINATION_KINDS`.

    ``unknown`` is returned whenever the observation could not be attributed — and
    ``unknown`` is never a death.  A frame cap is truncation, never a clear.
    """

    if end_reason == "error":
        return "error", "the engine reported an error"
    if end_reason == "frame_cap":
        return "cap", "the audit stopped the episode at its frame budget"
    if not isinstance(end_reason, str) or not end_reason:
        return "unknown", f"no end reason recorded ({end_reason!r})"
    try:
        kind = C.classify_termination(
            deaths_before=float(start_state.get("deaths", 0.0)),
            deaths_after=float(end_state.get("deaths", 0.0)),
            lives_remaining=float(end_state.get("lives_remaining", 0.0)),
            stage_before=int(start_state.get("stage", 0)),
            stage_after=int(end_state.get("stage", 0)),
            frame_cap_reached=False,
            game_over_flag=end_reason == "game_over")
    except C.ContractError as exc:
        return "unknown", f"the end could not be attributed: {exc}"
    return kind, f"end_reason={end_reason}"


# ---------------------------------------------------------------------------
# the frozen model, loaded the way the evaluator loads it
# ---------------------------------------------------------------------------
_V410_EVALUATOR_MODULE: Any = None


def load_v410_evaluator_module() -> Any:
    """Import ``tools/rl/v410_student_eval.py`` as a module, without editing it.

    v4.2.0 does not reimplement the checkpoint loader: the arm pins, the parameter
    count check and the strict ``load_state_dict`` all live in that file, and
    calling them is the only way the audit is talking about the same weights the
    evaluator would.
    """

    global _V410_EVALUATOR_MODULE
    if _V410_EVALUATOR_MODULE is not None:
        return _V410_EVALUATOR_MODULE
    path = REPO_ROOT / "tools" / "rl" / "v410_student_eval.py"
    if not path.is_file():
        raise AuditError(f"the reused v4.1.0 evaluator is missing: {path}")
    spec = importlib.util.spec_from_file_location("v420_reused_v410_student_eval", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise AuditError(f"cannot load {path} as a module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    _V410_EVALUATOR_MODULE = module
    return module


def load_frozen_model(checkpoint: str | Path, *, device: str = DEFAULT_DEVICE
                      ) -> tuple[dict[str, Any], Any]:
    """Load the frozen checkpoint through the evaluator's own loader."""

    module = load_v410_evaluator_module()
    info, model = module.load_v410_checkpoint(checkpoint, device=device)
    described = dict(info._asdict()) if hasattr(info, "_asdict") else {"repr": repr(info)}
    return described, model


def _has_bomb_head(model: Any) -> bool:
    try:
        from touhou_rl.v410.student import bc as v410_bc

        return bool(v410_bc.has_bomb_head(model))
    except Exception:  # noqa: BLE001 - fall back to the structural question
        return hasattr(model, "forward_heads")


def model_logits(model: Any, plays: np.ndarray, huds: np.ndarray,
                 hists: np.ndarray, *, device: str = DEFAULT_DEVICE) -> np.ndarray:
    """The frozen model's 18-way move logits for a batch of obs-v3 planes.

    The three planes are normalised with the frozen obs-v3 helpers, so the tensor
    the model sees is the deployment input and not a lookalike.  Shapes and dtypes
    are checked here rather than assumed: an audit that accepts a ``float64``
    plane would be measuring a different model input.
    """

    import torch

    from touhou_rl.v400.student import obs_spec_v3

    plays = np.asarray(plays)
    huds = np.asarray(huds)
    hists = np.asarray(hists)
    if plays.ndim != 4 or tuple(plays.shape[1:]) != OBS_CONTRACT_SHAPES["play"]:
        raise AuditError(f"play batch shape {tuple(plays.shape)} is not "
                         f"(n, *{OBS_CONTRACT_SHAPES['play']})")
    if huds.ndim != 3 or tuple(huds.shape[1:]) != OBS_CONTRACT_SHAPES["hud"]:
        raise AuditError(f"hud batch shape {tuple(huds.shape)} is not "
                         f"(n, *{OBS_CONTRACT_SHAPES['hud']})")
    if hists.ndim != 3 or tuple(hists.shape[1:]) != OBS_CONTRACT_SHAPES["act_hist"]:
        raise AuditError(f"act_hist batch shape {tuple(hists.shape)} is not "
                         f"(n, *{OBS_CONTRACT_SHAPES['act_hist']})")
    for name, array in (("play", plays), ("hud", huds), ("act_hist", hists)):
        if array.dtype != np.uint8:
            raise AuditError(f"{name} batch dtype {array.dtype} is not uint8")
    if not (plays.shape[0] == huds.shape[0] == hists.shape[0]):
        raise AuditError("the three obs batches have different lengths")

    play_n = np.stack([obs_spec_v3.normalize_play(plays[index])
                       for index in range(plays.shape[0])])
    hud_n = np.stack([obs_spec_v3.normalize_hud(huds[index])
                      for index in range(huds.shape[0])])
    hist_n = np.stack([obs_spec_v3.normalize_action_history(hists[index])
                       for index in range(hists.shape[0])])
    with torch.no_grad():
        play_t = torch.from_numpy(np.ascontiguousarray(play_n, dtype=np.float32)).to(device)
        hud_t = torch.from_numpy(np.ascontiguousarray(hud_n, dtype=np.float32)).to(device)
        hist_t = torch.from_numpy(np.ascontiguousarray(hist_n, dtype=np.float32)).to(device)
        model.eval()
        if _has_bomb_head(model):
            logits, _bomb = model.forward_heads(play_t, hud_t, hist_t)
        else:
            logits = model(play_t, hud_t, hist_t)
    out = logits.detach().cpu().numpy()
    expected = (plays.shape[0], C.N_MOVE_FOCUS)
    if tuple(out.shape) != expected:
        raise AuditError(f"the frozen model returned {tuple(out.shape)} logits, "
                         f"expected {expected}")
    if not bool(np.isfinite(out).all()):
        raise AuditError("the frozen model returned NaN/Inf logits")
    return np.ascontiguousarray(out, dtype=np.float32)


# ---------------------------------------------------------------------------
# private engine data directory
# ---------------------------------------------------------------------------
def prepare_private_data_dir(source: str | Path, target: str | Path, *,
                             copy_names: Sequence[str] = PRIVATE_DATA_COPY,
                             link_names: Sequence[str] = PRIVATE_DATA_LINK
                             ) -> dict[str, Any]:
    """Create or refresh the private data directory the engine will write into.

    The engine rewrites ``score.dat`` and creates a ``backup/`` tree next to
    whatever ``--data-dir`` it is given, so a live run must never point it at a
    corpus.  The two small mutable files are copied (``copy2`` preserves the mtime,
    which is what ``cp -a`` does) and the two large immutable blobs are symlinked,
    so a per-run copy costs a few kilobytes instead of 474 MB.
    """

    source_path = Path(source)
    target_path = Path(target)
    if not source_path.is_dir():
        raise AuditError(f"engine source data dir does not exist: {source_path}")
    source_key = str(source_path.resolve()).replace("\\", "/")
    target_key = str(target_path.resolve()).replace("\\", "/")
    if source_key == target_key:
        raise AuditError(
            f"the private data dir {target_path} is the source dir itself; the "
            f"engine would rewrite the corpus")
    for marker in FORBIDDEN_PRIVATE_DIR_MARKERS:
        if marker in target_key:
            raise AuditError(
                f"refusing {target_path} as the private engine data dir: {marker!r} "
                f"names a read-only legacy asset tree")
    missing = [name for name in link_names if not (source_path / name).is_file()]
    if missing:
        raise AuditError(f"{source_path} is missing the engine blobs {missing}")
    target_path.mkdir(parents=True, exist_ok=True)
    copied: list[str] = []
    linked: list[str] = []
    for name in copy_names:
        origin = source_path / name
        if not origin.is_file():
            continue
        shutil.copy2(origin, target_path / name)
        copied.append(name)
    for name in link_names:
        origin = source_path / name
        destination = target_path / name
        if destination.is_symlink() or destination.exists():
            destination.unlink()
        destination.symlink_to(origin)
        linked.append(name)
    return {"source": str(source_path), "target": str(target_path),
            "copied": copied, "symlinked": linked,
            "bytes_copied": sum((target_path / name).stat().st_size
                                for name in copied)}


# ---------------------------------------------------------------------------
# subprocess argv builders (lists, never shell strings)
# ---------------------------------------------------------------------------
def build_live_run_argv(*, py420: str, engine: str, data_dir: str, seed: int,
                        repeat: int, frames: int, out_dir: str,
                        checkpoint: str | None = None,
                        device: str = DEFAULT_DEVICE, stage: int = 0,
                        difficulty: str = "normal", team: int = 0,
                        policy_mode: str = "cycle", max_segments: int = 8,
                        xvfb: bool = True) -> list[str]:
    """The argv that runs one real online audit episode.

    The engine renders (``role="env"``), so the child is wrapped in ``xvfb-run``
    exactly the way the reused evaluator is; ``-screen 0 1024x768x24`` is **one**
    argv element, which is the whole reason the command line is a list.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise AuditError(f"seed must be an int, got {seed!r}")
    if frames <= 0:
        raise AuditError(f"frames must be >= 1, got {frames}")
    inner = [
        str(py420),
        "-m", "touhou_rl.v420.replay_audit",
        "live-run",
        "--engine", str(engine),
        "--data-dir", str(data_dir),
        "--seed", str(int(seed)),
        "--repeat", str(int(repeat)),
        "--frames", str(int(frames)),
        "--out-dir", str(out_dir),
        "--device", str(device),
        "--stage", str(int(stage)),
        "--difficulty", str(difficulty),
        "--team", str(int(team)),
        "--policy", str(policy_mode),
        "--max-segments", str(int(max_segments)),
    ]
    if checkpoint:
        inner.extend(["--checkpoint", str(checkpoint)])
    if xvfb:
        return [XVFB_RUN, *XVFB_ARGS, *inner]
    return inner


def build_offline_forward_argv(*, py420: str, run_dir: str, checkpoint: str,
                               device: str = DEFAULT_DEVICE) -> list[str]:
    """The argv that re-runs the frozen forward pass over a run's saved planes."""

    return [
        str(py420),
        "-m", "touhou_rl.v420.replay_audit",
        "offline-forward",
        "--run-dir", str(run_dir),
        "--checkpoint", str(checkpoint),
        "--device", str(device),
        "--out", str(Path(run_dir) / RUN_FORWARD_OFFLINE),
    ]


# ---------------------------------------------------------------------------
# comparisons (pure)
# ---------------------------------------------------------------------------
def compare_repeats(first: Sequence[Sequence[Any]],
                    second: Sequence[Sequence[Any]]) -> dict[str, Any]:
    """Compare two runs' ``[frame, hash]`` sequences; a difference is not explained.

    A shorter sequence is a difference too: a frame that only one run reached means
    the two runs did not traverse the same prefix, which is exactly what the leg
    is supposed to rule out.
    """

    n = min(len(first), len(second))
    element_mismatches = [index for index in range(n)
                          if list(first[index]) != list(second[index])]
    length_delta = abs(len(first) - len(second))
    mismatches = len(element_mismatches) + length_delta
    return {
        "frames_first": len(first),
        "frames_second": len(second),
        "frames_compared": n,
        "length_equal": len(first) == len(second),
        "element_mismatches": len(element_mismatches),
        "length_mismatch_frames": length_delta,
        "mismatches": mismatches,
        "first_mismatch_index": (element_mismatches[0] if element_mismatches else None),
        "first_mismatch": ([list(first[element_mismatches[0]]),
                            list(second[element_mismatches[0]])]
                           if element_mismatches else None),
        "equal": mismatches == 0,
    }


def compare_logits(online: np.ndarray, offline: np.ndarray) -> dict[str, Any]:
    """Bitwise comparison of the online and offline forward passes.

    ``NaN == NaN`` is false in a value comparison and ``+0.0 == -0.0`` is true, so
    the comparison is over the raw float32 bytes: "the same logits" has to mean the
    same bytes, otherwise a signed zero could pass as consistency.
    """

    online = np.asarray(online)
    offline = np.asarray(offline)
    if online.shape != offline.shape:
        return {
            "shapes": [list(online.shape), list(offline.shape)],
            "rows_compared": 0,
            "mismatches": int(max(online.shape[0] if online.ndim else 0,
                                  offline.shape[0] if offline.ndim else 0)),
            "first_mismatch": None,
            "bitwise_equal": False,
            "max_abs_diff": None,
            "reason": "the two logit arrays have different shapes",
        }
    rows = int(online.shape[0]) if online.ndim else 0
    bad = [index for index in range(rows)
           if not np.array_equal(np.ascontiguousarray(online[index]).view(np.uint8),
                                 np.ascontiguousarray(offline[index]).view(np.uint8))]
    difference = (np.abs(online.astype(np.float64) - offline.astype(np.float64))
                  if online.size else np.zeros(1))
    return {
        "shapes": [list(online.shape), list(offline.shape)],
        "rows_compared": rows,
        "mismatches": len(bad),
        "first_mismatch": bad[0] if bad else None,
        "bitwise_equal": not bad,
        "max_abs_diff": float(difference.max()) if online.size else 0.0,
    }


# ---------------------------------------------------------------------------
# one live stage (runs in the child process, owns the engine)
# ---------------------------------------------------------------------------
def run_live_stage(*, engine: str, data_dir: str, seed: int, repeat: int,
                   out_dir: str | Path, frames: int,
                   checkpoint: str | None = None,
                   checkpoint_sha256: str | None = None,
                   device: str = DEFAULT_DEVICE, stage: int = 0,
                   difficulty: str = "normal", team: int = 0,
                   policy_mode: str = "cycle", max_segments: int = 8,
                   env_factory: Callable[[], Any] | None = None,
                   pixels_of: Callable[[Any], np.ndarray] | None = None,
                   state_reader: Callable[[Any], Mapping[str, Any]] | None = None,
                   encode: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]]
                   | None = None,
                   forward: Callable[[np.ndarray, np.ndarray, np.ndarray], np.ndarray]
                   | None = None,
                   clock: Callable[[], float] | None = None) -> dict[str, Any]:
    """Run one real online episode and write its artefacts into ``out_dir``.

    Every number returned here comes from an engine reply: the HASH comes from the
    reply, the render planes from the shared block, the frame numbers from the
    engine's own counter, and the obs the frozen model reads are the planes that
    were saved to disk.
    """

    if policy_mode not in POLICY_MODES:
        raise AuditError(f"policy mode {policy_mode!r} not in {POLICY_MODES}")
    if frames <= 0:
        raise AuditError(f"frames must be >= 1, got {frames}")
    resolve_clock = clock or time.perf_counter
    run_dir = Path(out_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    started = resolve_clock()

    from touhou_rl.v400.gym.env import StageStart

    start = StageStart(stage=int(stage), difficulty=str(difficulty), team=int(team),
                       seed=int(seed), resources="standard")

    model_info: dict[str, Any] | None = None
    model = None
    if forward is None and checkpoint:
        model_info, model = load_frozen_model(checkpoint, device=device)
        forward = lambda play, hud, hist: model_logits(  # noqa: E731
            model, play[None], hud[None], hist[None], device=device)[0]
    if checkpoint and checkpoint_sha256:
        observed = _sha256_file(checkpoint)
        if observed != checkpoint_sha256:
            raise AuditError(
                f"checkpoint {checkpoint} has sha256 {observed}, not the pinned "
                f"{checkpoint_sha256}; the audit may not measure different weights")

    shm_prefix = f"v420t02-s{int(seed)}-r{int(repeat)}-p{_pid()}"
    factory = env_factory or real_env_factory(engine=engine, data_dir=data_dir,
                                             shm_prefix=shm_prefix)
    latency = measure_input_latency(factory, start, state_reader=state_reader)
    measured = latency.get("measured_latency_frames")
    effective_offset = int(measured) if isinstance(measured, int) and measured >= 0 else 1

    stream = EngineFrameStream(factory, start, policy=cycle_policy(),
                               pixels_of=pixels_of, state_reader=state_reader,
                               encode=encode, max_segments=max_segments)
    audit = audit_captures(stream.captures(), seed=int(seed), target_frames=int(frames),
                           forward=forward, effective_offset=effective_offset,
                           device=device)
    audit.latency = latency
    audit.segments = _merge_segments(stream.segments, audit.segments,
                                     audit.frame_hashes)
    if measured is None:
        audit.anomalies["input_latency_not_measured"] = \
            audit.anomalies.get("input_latency_not_measured", 0) + 1
    elif int(measured) != 1:
        audit.anomalies["input_latency_not_one"] = \
            audit.anomalies.get("input_latency_not_one", 0) + 1
    if audit.frames_audited < int(frames):
        audit.stopped_reason = "budget_not_reached"

    wall_s = round(resolve_clock() - started, 3)
    payload = {
        "schema": LIVE_RUN_SCHEMA,
        "engine": str(engine),
        "engine_sha256": _sha256_file(engine) if Path(engine).is_file() else None,
        "data_dir": str(data_dir),
        "seed": int(seed),
        "repeat": int(repeat),
        "stage": int(stage),
        "difficulty": str(difficulty),
        "team": int(team),
        "policy": {"mode": policy_mode, "offset": 0,
                   "rule": "candidate = slot_index % 18"},
        "device": str(device),
        "checkpoint": str(checkpoint) if checkpoint else None,
        "checkpoint_sha256": (_sha256_file(checkpoint) if checkpoint else None),
        "checkpoint_info": model_info,
        "obs_spec_version": _obs_spec_identity().get("version"),
        "obs_spec_digest": _obs_spec_identity().get("digest"),
        "frames_target": int(frames),
        "frames_audited": audit.frames_audited,
        "slots": len(audit.slots),
        "truncated_slots": audit.truncated_slots,
        "checks": dict(audit.checks),
        "violations": dict(audit.violations),
        "anomalies": dict(audit.anomalies),
        "unexplained_diffs": audit.unexplained_diffs,
        "samples": audit.samples,
        "segments": audit.segments,
        "labels": audit.labels,
        "key_timing": {"effective_offset": effective_offset, "measured": latency},
        "hashes": {"frames_recorded": len(audit.frame_hashes)},
        "forward": {
            "logits_rows": len(audit.logits_rows),
            "logits_sha256": [bytes_sha256(row) for row in audit.logits_rows],
            "device": str(device),
        },
        "obs_contract": {
            "shapes": {name: list(shape) for name, shape in OBS_CONTRACT_SHAPES.items()},
            "dtypes": {name: "uint8" for name in FORWARD_INPUTS},
        },
        "run_dir": str(run_dir),
        "wall_s": wall_s,
        "shm_prefix": shm_prefix,
        "stopped_reason": audit.stopped_reason,
    }

    (run_dir / RUN_SLOTS).write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in audit.slots),
        encoding="utf-8", newline="\n")
    (run_dir / RUN_FRAME_HASHES).write_text(
        json.dumps({"schema": "v420-live-frame-hashes/1", "seed": int(seed),
                    "repeat": int(repeat),
                    "frames": audit.frame_hashes}, indent=2) + "\n",
        encoding="utf-8", newline="\n")
    np.save(run_dir / RUN_OBS_PLAY, np.stack(audit.play_rows) if audit.play_rows
            else np.zeros((0, *OBS_CONTRACT_SHAPES["play"]), dtype=np.uint8))
    np.save(run_dir / RUN_OBS_HUD, np.stack(audit.hud_rows) if audit.hud_rows
            else np.zeros((0, *OBS_CONTRACT_SHAPES["hud"]), dtype=np.uint8))
    np.save(run_dir / RUN_OBS_HIST, np.stack(audit.hist_rows) if audit.hist_rows
            else np.zeros((0, *OBS_CONTRACT_SHAPES["act_hist"]), dtype=np.uint8))
    np.save(run_dir / RUN_LOGITS_ONLINE,
            np.stack(audit.logits_rows) if audit.logits_rows
            else np.zeros((0, C.N_MOVE_FOCUS), dtype=np.float32))
    write_json(run_dir / RUN_SUMMARY, payload)
    return payload


def _merge_segments(driver_segments: Sequence[Mapping[str, Any]],
                    audit_segments: Sequence[Mapping[str, Any]],
                    frame_hashes: Sequence[Sequence[Any]]) -> list[dict[str, Any]]:
    """Combine the driver's segment openings with the audit's terminal verdicts.

    A run that reaches its frame budget never closes its segment, so the last one is
    explicitly recorded as cut at the budget with ``cap`` as its terminal kind: a
    frame cap is truncation and must not read as a clear.
    """

    merged: list[dict[str, Any]] = []
    for index, record in enumerate(driver_segments):
        entry = dict(record)
        audited = audit_segments[index] if index < len(audit_segments) else {}
        for key in ("terminal_kind", "terminal_note", "end_frame", "end_reason",
                    "start_frame", "start_hash", "start_state"):
            if key in audited and key not in entry:
                entry[key] = audited[key]
        merged.append(entry)
    if merged and "end_reason" not in merged[-1]:
        last_frame = int(frame_hashes[-1][0]) if frame_hashes else 0
        merged[-1].update({
            "end_frame": last_frame,
            "end_reason": "frame_cap",
            "terminal_kind": "cap",
            "terminal_note": ("the audit stopped the episode at its frame budget; a "
                              "frame cap is truncation, not a clear"),
            "still_running_when_cut": True,
        })
    if not merged:
        return [dict(segment) for segment in audit_segments]
    return merged


def run_offline_forward_stage(*, run_dir: str | Path, checkpoint: str,
                              out: str | Path, device: str = DEFAULT_DEVICE,
                              clock: Callable[[], float] | None = None) -> dict[str, Any]:
    """Second pass: recompute the frozen forward from the saved planes only.

    This runs in a *different process* from the engine run, so agreement is
    evidence that the recorded obs reproduces the online logits and not evidence
    that one Python object called itself twice.

    Each slot is forwarded **on its own** (batch of one), because that is the shape
    the deployment forward has and the shape the online pass used.  Batching a
    thousand decisions together is measurably *not* the same computation on CPU:
    the reduction order inside the convolutions changes and the logits move by
    ~3e-5, which would make a bitwise comparison meaningless.  The per-decision
    shape is therefore part of the contract, not an optimisation detail.
    """

    resolve_clock = clock or time.perf_counter
    started = resolve_clock()
    directory = Path(run_dir)
    plays = np.load(directory / RUN_OBS_PLAY)
    huds = np.load(directory / RUN_OBS_HUD)
    hists = np.load(directory / RUN_OBS_HIST)
    _assert_obs_shapes(plays[0] if len(plays) else np.zeros(OBS_CONTRACT_SHAPES["play"],
                                                            dtype=np.uint8),
                       huds[0] if len(huds) else np.zeros(OBS_CONTRACT_SHAPES["hud"],
                                                          dtype=np.uint8),
                       hists[0] if len(hists) else np.zeros(OBS_CONTRACT_SHAPES["act_hist"],
                                                            dtype=np.uint8))
    if not (len(plays) == len(huds) == len(hists)):
        raise AuditError(
            f"the saved obs arrays disagree: play {len(plays)}, hud {len(huds)}, "
            f"act_hist {len(hists)}")
    info, model = load_frozen_model(checkpoint, device=device)
    rows = [model_logits(model, plays[index:index + 1], huds[index:index + 1],
                         hists[index:index + 1], device=device)[0]
            for index in range(len(plays))]
    logits = (np.stack(rows).astype(np.float32, copy=False) if rows
              else np.zeros((0, C.N_MOVE_FOCUS), dtype=np.float32))
    np.save(directory / RUN_LOGITS_OFFLINE, logits)
    payload = {
        "schema": LIVE_FORWARD_SCHEMA,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": _sha256_file(checkpoint),
        "checkpoint_info": info,
        "device": str(device),
        "process": {"pid": _pid(), "stage": "offline-forward"},
        "batch_size": 1,
        "batch_note": ("one decision per forward, the same input shape the online "
                       "pass used; a batched pass is a different floating-point "
                       "computation on cpu and is not compared bitwise"),
        "rows": int(logits.shape[0]),
        "logits_shape": list(logits.shape),
        "logits_sha256": [bytes_sha256(row) for row in logits],
        "inputs": {name: {"shape": list(array.shape), "dtype": str(array.dtype)}
                   for name, array in (("play", plays), ("hud", huds),
                                       ("act_hist", hists))},
        "wall_s": round(resolve_clock() - started, 3),
    }
    write_json(out, payload)
    return payload


def _pid() -> int:
    return int(os.getpid())


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write one JSON artefact with a trailing newline (never inside a legacy tree)."""

    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8", newline="\n")
    return resolved


def _sha256_file(path: str | Path) -> str:
    """sha256 of a file, reusing the v4.1.0 evidence helper (read-only)."""

    from touhou_rl.v410.evidence import sha256_file

    return str(sha256_file(Path(path)))


def _obs_spec_identity() -> dict[str, Any]:
    from touhou_rl.v400.student import obs_spec_v3

    return {"version": obs_spec_v3.OBS_SPEC_VERSION,
            "digest": obs_spec_v3.obs_spec_v3_digest()}


# ---------------------------------------------------------------------------
# the parent: schedule the runs, then compare them
# ---------------------------------------------------------------------------
def _run_subprocess(argv: Sequence[str], *, cwd: str | None, timeout: float,
                    env: Mapping[str, str] | None = None) -> dict[str, Any]:
    """Run one child and capture its exit code, never raising for a failure."""

    started = time.perf_counter()
    try:
        completed = subprocess.run(list(argv), cwd=cwd, env=dict(env) if env else None,
                                   capture_output=True, text=True, timeout=timeout)
        code = int(completed.returncode)
        stdout = completed.stdout or ""
        stderr = completed.stderr or ""
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        code = 5
        stdout = (exc.stdout or "") if isinstance(exc.stdout, str) else ""
        stderr = (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        timed_out = True
    except OSError as exc:
        return {"argv": list(argv), "exit_code": 4, "timed_out": False,
                "wall_s": round(time.perf_counter() - started, 3),
                "stdout_tail": "", "stderr_tail": f"{type(exc).__name__}: {exc}",
                "error": f"cannot start the child: {exc}"}
    return {
        "argv": list(argv),
        "exit_code": code,
        "timed_out": timed_out,
        "wall_s": round(time.perf_counter() - started, 3),
        "stdout_tail": _tail(stdout),
        "stderr_tail": _tail(stderr),
        "error": None,
    }


def _tail(text: str, lines: int = 30) -> str:
    return "\n".join(text.splitlines()[-lines:])


def _read_json(path: str | Path) -> dict[str, Any] | None:
    resolved = Path(path)
    if not resolved.is_file():
        return None
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return payload if isinstance(payload, dict) else None


def audit_live_episode(config: Mapping[str, Any], out_dir: str | Path, *,
                       runner: Callable[..., dict[str, Any]] | None = None,
                       clock: Callable[[], float] | None = None) -> dict[str, Any]:
    """The online half of ``audit-time``: real engine runs, measured, then compared.

    Scheduling is deliberately split across processes: every live episode runs in
    its own child under ``xvfb-run`` (the engine renders), and every offline
    forward pass runs in another child.  The parent only builds argv lists, reads
    the artefacts back and compares them, so a crash in one run cannot be confused
    with a measurement and the online/offline forward comparison is genuinely
    cross-process.
    """

    if not isinstance(config, Mapping):
        raise AuditError(f"config must be a mapping, got {type(config).__name__}")
    resolve_clock = clock or time.perf_counter
    started = resolve_clock()

    live = config.get("online_leg") if isinstance(config.get("online_leg"), Mapping) else {}
    policy = config.get("policy") if isinstance(config.get("policy"), Mapping) else {}
    root420 = _require_path(config, "root420")
    engine = _resolve_asset(root420, _require_path(config, "engine420"))
    data_dir = _resolve_asset(root420, _require_path(config, "data_dir"))
    py420 = _resolve_asset(root420, _require_path(config, "py420"))
    v420_data = _resolve_asset(root420, _require_path(config, "v420_data"))

    frames = int(live.get("frames") or config.get("frames") or 0)
    min_frames = int(live.get("min_frames") or config.get("min_frames") or 2000)
    repeats = int(live.get("repeats") or config.get("repeats") or 0)
    seeds_raw = live.get("seeds") or config.get("train_seeds") or []
    if frames < min_frames:
        raise AuditError(
            f"frames {frames} < min_frames {min_frames}: the pre-registered online "
            f"slice is {min_frames} frames, and a shorter run is not the evidence")
    if repeats < 2:
        raise AuditError(
            f"repeats {repeats} < 2: the HASH leg needs two independent runs of the "
            f"same prefix, and one run cannot disagree with itself")
    if not isinstance(seeds_raw, Sequence) or isinstance(seeds_raw, (str, bytes)) \
            or not seeds_raw:
        raise AuditError("config.online_leg.seeds must be a non-empty list")
    seeds = [int(seed) for seed in seeds_raw]
    try:
        C.assert_seeds_allowed(seeds, "train")
    except C.ContractError as exc:
        raise AuditError(f"online leg seeds are not legal train seeds: {exc}") from exc
    policy_mode = str(policy.get("mode") or "cycle")
    if policy_mode not in POLICY_MODES:
        raise AuditError(f"policy mode {policy_mode!r} not in {POLICY_MODES}")

    checkpoint = live.get("forward_checkpoint") or policy.get("checkpoint")
    checkpoint = (_resolve_asset(root420, str(checkpoint)) if checkpoint else None)
    pinned_sha = (live.get("forward_checkpoint_sha256")
                  or policy.get("checkpoint_sha256"))
    if checkpoint:
        if not Path(checkpoint).is_file():
            raise AuditError(f"the frozen checkpoint is missing: {checkpoint}")
        observed = _sha256_file(checkpoint)
        if pinned_sha and observed != str(pinned_sha):
            raise AuditError(
                f"checkpoint {checkpoint} has sha256 {observed}, not the pinned "
                f"{pinned_sha}")
        pinned_sha = observed

    device = str(live.get("device") or policy.get("device") or DEFAULT_DEVICE)
    stage = int(live.get("stage", 0))
    difficulty = str(live.get("difficulty") or "normal")
    team = int(live.get("team", 0))
    max_segments = int(live.get("max_segments", 8))
    timeout = float(live.get("timeout_s", 1800.0))
    xvfb = bool(live.get("xvfb", True))
    run = runner if runner is not None else _run_subprocess
    child_env = dict(os.environ)
    child_env["PYTHONPATH"] = root420
    child_env.setdefault("PYTHONHASHSEED", "0")

    out_root = Path(out_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for seed in seeds:
        private = prepare_private_data_dir(data_dir, out_root / f"env-seed{seed}")
        for repeat in range(repeats):
            run_dir = out_root / f"seed{seed}-r{repeat}"
            live_argv = build_live_run_argv(
                py420=py420, engine=engine, data_dir=private["target"], seed=seed,
                repeat=repeat, frames=frames, out_dir=str(run_dir),
                checkpoint=checkpoint, device=device, stage=stage,
                difficulty=difficulty, team=team, policy_mode=policy_mode,
                max_segments=max_segments, xvfb=xvfb)
            live_result = run(live_argv, cwd=root420, timeout=timeout, env=child_env)
            summary = _read_json(run_dir / RUN_SUMMARY)
            entry: dict[str, Any] = {
                "seed": seed,
                "repeat": repeat,
                "run_dir": str(run_dir),
                "private_data_dir": private["target"],
                "live": live_result,
                "summary": summary,
                "offline": None,
                "forward_compare": None,
            }
            if summary is None:
                entry["error"] = ("the live child wrote no run summary"
                                  + (f": {live_result.get('stderr_tail')}"
                                     if live_result.get("stderr_tail") else ""))
                runs.append(entry)
                continue
            if checkpoint:
                offline_argv = build_offline_forward_argv(
                    py420=py420, run_dir=str(run_dir), checkpoint=checkpoint,
                    device=device)
                offline_result = run(offline_argv, cwd=root420, timeout=timeout,
                                     env=child_env)
                entry["offline"] = offline_result
                offline_payload = _read_json(run_dir / RUN_FORWARD_OFFLINE)
                entry["offline_payload"] = offline_payload
                online_logits = _load_npy(run_dir / RUN_LOGITS_ONLINE)
                offline_logits = _load_npy(run_dir / RUN_LOGITS_OFFLINE)
                if online_logits is None or offline_logits is None:
                    entry["forward_compare"] = {
                        "mismatches": int(summary.get("slots") or 0),
                        "bitwise_equal": False,
                        "reason": "one of the two logit arrays is missing",
                    }
                else:
                    entry["forward_compare"] = compare_logits(online_logits,
                                                              offline_logits)
            runs.append(entry)

    # ---- per-seed repeat comparison ------------------------------------
    repeat_rows: list[dict[str, Any]] = []
    for seed in seeds:
        series = [entry for entry in runs if entry["seed"] == seed]
        series.sort(key=lambda item: item["repeat"])
        loaded = []
        for entry in series:
            payload = _read_json(Path(entry["run_dir"]) / RUN_FRAME_HASHES)
            loaded.append(payload.get("frames") if payload else None)
        for index in range(1, len(loaded)):
            first, second = loaded[0], loaded[index]
            if first is None or second is None:
                repeat_rows.append({"seed": seed, "repeats": [0, index],
                                    "mismatches": int(frames),
                                    "equal": False,
                                    "error": "a run recorded no frame HASH sequence"})
                continue
            comparison = compare_repeats(first, second)
            comparison.update({"seed": seed, "repeats": [0, index]})
            repeat_rows.append(comparison)

    # ---- aggregate ------------------------------------------------------
    slots = sum(int(entry["summary"].get("slots") or 0)
                for entry in runs if entry.get("summary"))
    frames_audited = sum(int(entry["summary"].get("frames_audited") or 0)
                         for entry in runs if entry.get("summary"))
    checks: dict[str, int] = {name: 0 for name in LIVE_CHECKS}
    violations: dict[str, int] = {name: 0 for name in LIVE_CHECKS}
    anomalies: dict[str, int] = {}
    for entry in runs:
        summary = entry.get("summary") or {}
        for name, value in (summary.get("checks") or {}).items():
            checks[name] = checks.get(name, 0) + int(value)
        for name, value in (summary.get("violations") or {}).items():
            violations[name] = violations.get(name, 0) + int(value)
        for name, value in (summary.get("anomalies") or {}).items():
            anomalies[name] = anomalies.get(name, 0) + int(value)
    failed_runs = [entry for entry in runs
                   if entry.get("summary") is None
                   or int(entry["live"].get("exit_code", 0)) != 0
                   or int(entry["summary"].get("unexplained_diffs") or 0) != 0]
    hash_mismatches = sum(int(row.get("mismatches") or 0) for row in repeat_rows)
    forward_mismatches = sum(int((entry.get("forward_compare") or {}).get("mismatches") or 0)
                             for entry in runs)
    forward_rows = sum(int((entry.get("forward_compare") or {}).get("rows_compared") or 0)
                       for entry in runs)
    forward_failed = [entry for entry in runs
                      if checkpoint and (entry.get("offline") is None
                                         or int((entry.get("offline") or {}).get("exit_code")
                                                or 0) != 0
                                         or (entry.get("forward_compare") or {}).get("reason"))]
    unexplained = sum(violations.values()) + sum(anomalies.values())
    short_runs = [entry for entry in runs
                  if (entry.get("summary") or {}).get("frames_audited") is not None
                  and int((entry["summary"] or {}).get("frames_audited") or 0) < frames]
    status = "pass" if (not failed_runs and not forward_failed
                        and hash_mismatches == 0 and forward_mismatches == 0
                        and unexplained == 0 and not short_runs and runs) else "fail"
    exit_code = 0 if status == "pass" else 3

    payload = {
        "schema": LIVE_REPORT_SCHEMA,
        "status": status,
        "exit_code": exit_code,
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "decision_frames": C.DECISION_FRAMES,
        "frames_per_decision": C.DECISION_FRAMES,
        "preroll_frames": PREROLL_FRAMES,
        "frames_target": frames,
        "min_frames": min_frames,
        "repeats": repeats,
        "seeds": seeds,
        "policy": {"mode": policy_mode, "rule": "candidate = slot_index % 18"},
        "checkpoint": checkpoint,
        "checkpoint_sha256": pinned_sha,
        "device": device,
        "engine_started": any(int(entry["live"].get("exit_code") or 0) == 0
                              for entry in runs),
        "executed": True,
        "aggregate": {
            "runs": len(runs),
            "runs_failed": len(failed_runs),
            "runs_short": len(short_runs),
            "slots": slots,
            "frames_audited": frames_audited,
            "frames_compared": sum(int(row.get("frames_compared") or 0)
                                   for row in repeat_rows),
            "checks": checks,
            "violations": violations,
            "anomalies": anomalies,
            "unexplained_diffs": unexplained,
            "truncated_slots": sum(int((entry.get("summary") or {}).get("truncated_slots") or 0)
                                   for entry in runs if entry.get("summary")),
            "hash_repeat_comparisons": len(repeat_rows),
            "hash_mismatches": hash_mismatches,
            "hash_all_equal": hash_mismatches == 0 and bool(repeat_rows),
            "forward_rows_compared": forward_rows,
            "forward_mismatches": forward_mismatches,
            "forward_runs_failed": len(forward_failed),
            "forward_device": device,
            "forward_cross_device": {
                "available": False,
                "note": ("every pass ran on cpu, so a CPU/GPU difference was never "
                         "produced; a cross-device number would have to be reported "
                         "separately and is not part of the agreement count"),
            },
            "labels": {
                "slots": slots,
                "slots_with_own_label": 0,
                "reason": ("the online audit's policy is a deterministic cycle, not a "
                           "teacher; every slot has its own observation and none has "
                           "its own label"),
            },
        },
        "repeats": repeat_rows,
        "runs": runs,
        "wall_s": round(resolve_clock() - started, 3),
        "notes": [
            "every live episode runs in its own child process under xvfb-run, "
            "against a private copy of the engine data dir",
            "the offline forward pass runs in a second child process over the obs "
            "planes the first one saved, so agreement is cross-process evidence",
            "unexplained_diffs counts contract violations plus engine facts the "
            "audit could not attribute; a repeat HASH difference is counted "
            "separately and both must be zero",
            "a frame cap is truncation, never a clear",
        ],
    }
    return payload


def _require_path(config: Mapping[str, Any], key: str) -> str:
    value = config.get(key)
    if not isinstance(value, str) or not value.strip():
        raise AuditError(f"config[{key!r}] must be a non-empty path, got {value!r}")
    return value.strip()


def _resolve_asset(root: str, value: str) -> str:
    """Resolve a configuration path against ``root420`` without reinterpreting it.

    ``Path("/mnt/d/x").is_absolute()`` is ``False`` on Windows, so a POSIX path
    written for the asset host would be re-rooted if ``pathlib`` were asked; the
    configuration's own separators are kept (``v420.eval.join_path``).
    """

    from touhou_rl.v420 import eval as v420_eval

    text = str(value).strip()
    if v420_eval.is_absolute_path(text):
        return text
    return v420_eval.join_path(root, text)


def g420_0_verdict(*, offline: Mapping[str, Any] | None,
                   live: Mapping[str, Any] | None) -> dict[str, Any]:
    """The three legs of G420-0, derived from the measured reports.

    Each leg is decided from the numbers the two reports carry, never from an
    intention: a leg is ``pass`` only when its own conditions are met, so this
    mirror cannot drift into claiming the gate.  The authoritative judgement, with
    its reasoning, lives in ``Document/Update/Alpha/v4.2.0/evidence/T02/G420_0.md``.
    """

    offline = offline or {}
    live = live or {}
    aggregate = live.get("aggregate") or {}
    facts = offline.get("facts") or {}
    slots = facts.get("slots") or {}
    counts = offline.get("counts") or {}

    legacy_slots = int(slots.get("slots_total") or 0)
    legacy_with_obs = int(counts.get("slots_with_own_obs") or 0)
    legacy_with_label = int(slots.get("slots_with_own_label") or 0)
    legacy_ready = bool(offline.get("contract_ready"))
    online_slots = int(aggregate.get("slots") or 0)
    online_labels = int((aggregate.get("labels") or {}).get("slots_with_own_label") or 0)
    online_frames = int(aggregate.get("frames_audited") or 0)

    l1_conditions = [
        {
            "id": "legacy_contract_ready",
            "required": "the stored corpus satisfies obs-v420-2f as-is",
            "observed": legacy_ready,
            "met": legacy_ready,
        },
        {
            "id": "legacy_every_slot_has_its_own_label",
            "required": f"{legacy_slots} slots with their own label",
            "observed": legacy_with_label,
            "met": legacy_slots > 0 and legacy_with_label == legacy_slots,
        },
        {
            "id": "legacy_every_slot_has_its_own_observation",
            "required": f"{legacy_slots} slots with their own observation",
            "observed": legacy_with_obs,
            "met": legacy_slots > 0 and legacy_with_obs == legacy_slots,
        },
        {
            "id": "online_every_slot_has_its_own_label",
            "required": f"{online_slots} online slots with their own label",
            "observed": online_labels,
            "met": online_slots > 0 and online_labels == online_slots,
        },
    ]
    l1_unmet = [condition["id"] for condition in l1_conditions
                if not condition["met"]]

    hash_mismatches = int(aggregate.get("hash_mismatches") or 0)
    hash_compared = int(aggregate.get("frames_compared") or 0)
    l2_conditions = [
        {
            "id": "online_repeat_hash_equal",
            "required": "the two runs of the same prefix produce the same per-frame HASH",
            "observed": {"frames_compared": hash_compared,
                         "mismatches": hash_mismatches},
            "met": hash_compared > 0 and hash_mismatches == 0,
        },
    ]
    l2_unmet = [condition["id"] for condition in l2_conditions
                if not condition["met"]]

    violations = aggregate.get("violations") or {}
    forward_mismatches = int(aggregate.get("forward_mismatches") or 0)
    checks = aggregate.get("checks") or {}
    l3_conditions = [
        {
            "id": "no_contract_violation",
            "required": "every two-frame slot passes all contract checks",
            "observed": {"violations": sum(int(value) for value in violations.values()),
                         "checks_passed": sum(int(value) for value in checks.values())},
            "met": bool(checks) and sum(int(value) for value in violations.values()) == 0,
        },
        {
            "id": "forward_consistent_on_one_device",
            "required": "the online and offline forward passes agree bitwise on cpu",
            "observed": {"rows_compared": int(aggregate.get("forward_rows_compared") or 0),
                         "mismatches": forward_mismatches,
                         "device": aggregate.get("forward_device")},
            "met": int(aggregate.get("forward_rows_compared") or 0) > 0
                   and forward_mismatches == 0,
        },
    ]
    l3_unmet = [condition["id"] for condition in l3_conditions
                if not condition["met"]]

    legs = {
        "l1_time_action_index": {
            "requirement": ("every consumed sample is a two-frame slot with its own "
                            "observation and its own label"),
            "status": "pass" if not l1_unmet else "fail",
            "conditions": l1_conditions,
            "unmet": l1_unmet,
            "measured": {
                "legacy_slots_total": legacy_slots,
                "legacy_slots_with_own_obs": legacy_with_obs,
                "legacy_slots_with_own_label": legacy_with_label,
                "legacy_slots_action_only": int(slots.get("slots_action_only") or 0),
                "legacy_slots_hud_missing": int(slots.get("slots_hud_missing") or 0),
                "online_slots": online_slots,
                "online_frames": online_frames,
                "online_slots_with_own_label": online_labels,
            },
        },
        "l2_hash_reconstruction": {
            "requirement": "replaying the same prefix reproduces the engine HASH chain",
            "status": "pass" if not l2_unmet else "fail",
            "conditions": l2_conditions,
            "unmet": l2_unmet,
            "measured": {"frames_compared": hash_compared,
                         "mismatches": hash_mismatches,
                         "comparisons": int(aggregate.get("hash_repeat_comparisons") or 0)},
        },
        "l3_deploy_input_boundary": {
            "requirement": ("four contiguous renders, an eight-by-two-frame history, no "
                            "future and the frozen model's own forward on that input"),
            "status": "pass" if not l3_unmet else "fail",
            "conditions": l3_conditions,
            "unmet": l3_unmet,
            "measured": {"checks": checks, "violations": violations,
                         "forward_mismatches": forward_mismatches},
        },
    }
    unmet = [name for name, leg in legs.items() if leg["status"] != "pass"]
    return {
        "gate": "G420-0",
        "status": "not_passed" if unmet else "pass",
        "passed": not unmet,
        "legs": legs,
        "unmet_legs": unmet,
        "authoritative_record": "Document/Update/Alpha/v4.2.0/evidence/T02/G420_0.md",
        "extrapolation": ("none: a leg whose own conditions are unmet is reported as "
                          "fail, never inferred from the legs that did pass"),
    }


def _load_npy(path: str | Path) -> np.ndarray | None:
    resolved = Path(path)
    if not resolved.is_file():
        return None
    try:
        return np.load(resolved)
    except Exception:  # noqa: BLE001 - an unreadable array is a missing array
        return None


# ---------------------------------------------------------------------------
# child entry point: ``python -m touhou_rl.v420.replay_audit <stage> ...``
# ---------------------------------------------------------------------------
def _child_parser() -> Any:
    import argparse

    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v420.replay_audit",
        description="v4.2.0 online audit stages (T02); run through tools/rl/v420.py")
    # ``dest="command"`` and not ``"stage"``: the live stage's own ``--stage``
    # option (the game stage index) would otherwise overwrite the subcommand name.
    sub = parser.add_subparsers(dest="command", required=True)

    live = sub.add_parser("live-run", help="one real online audit episode")
    live.add_argument("--engine", required=True)
    live.add_argument("--data-dir", required=True)
    live.add_argument("--seed", type=int, required=True)
    live.add_argument("--repeat", type=int, required=True)
    live.add_argument("--frames", type=int, required=True)
    live.add_argument("--out-dir", required=True)
    live.add_argument("--checkpoint", default=None)
    live.add_argument("--device", default=DEFAULT_DEVICE)
    live.add_argument("--stage", type=int, default=0)
    live.add_argument("--difficulty", default="normal")
    live.add_argument("--team", type=int, default=0)
    live.add_argument("--policy", default="cycle")
    live.add_argument("--max-segments", type=int, default=8)

    offline = sub.add_parser("offline-forward",
                             help="re-run the frozen forward over a run's obs planes")
    offline.add_argument("--run-dir", required=True)
    offline.add_argument("--checkpoint", required=True)
    offline.add_argument("--out", required=True)
    offline.add_argument("--device", default=DEFAULT_DEVICE)
    return parser


def live_main(argv: Sequence[str] | None = None) -> int:
    """The child stage entry point; exit codes follow the v4.1.0 vocabulary."""

    parser = _child_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    try:
        if args.command == "live-run":
            payload = run_live_stage(
                engine=args.engine, data_dir=args.data_dir, seed=args.seed,
                repeat=args.repeat, out_dir=args.out_dir, frames=args.frames,
                checkpoint=args.checkpoint, device=args.device, stage=args.stage,
                difficulty=args.difficulty, team=args.team,
                policy_mode=args.policy, max_segments=args.max_segments)
            clean = (int(payload.get("unexplained_diffs") or 0) == 0
                     and int(payload.get("frames_audited") or 0) >= int(args.frames))
            print(json.dumps({key: payload[key] for key in
                              ("seed", "repeat", "frames_audited", "slots",
                               "unexplained_diffs", "truncated_slots", "wall_s",
                               "stopped_reason")}, indent=2), flush=True)
            return 0 if clean else 3
        payload = run_offline_forward_stage(
            run_dir=args.run_dir, checkpoint=args.checkpoint, out=args.out,
            device=args.device)
        print(json.dumps({key: payload[key] for key in
                          ("rows", "logits_shape", "wall_s", "device")},
                         indent=2), flush=True)
        return 0
    except AuditError as exc:
        print(json.dumps({"status": "failed", "exit_code": 3, "error": str(exc)},
                         indent=2), flush=True)
        return 3
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        import traceback

        print(json.dumps({"status": "failed", "exit_code": 5,
                          "error": f"{type(exc).__name__}: {exc}",
                          "traceback": traceback.format_exc().splitlines()[-12:]},
                         indent=2), flush=True)
        return 5


if __name__ == "__main__":  # pragma: no cover - child process entry point
    raise SystemExit(live_main())
