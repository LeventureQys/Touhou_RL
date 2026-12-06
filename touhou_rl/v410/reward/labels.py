"""v4.1.0 WP06.1 per-frame label and data-split contract (offline).

The label schema is the boundary between the offline truth (annotation + engine
labels) and the pixel runtime: a frame label carries both clocks
(``visible_anchor`` and ``engine_anchor``), the resource readings as ``None``
when unknown, the provenance of the row, and the trajectory/ancestor identity
that makes a split safe.

Three failure-closed rules are enforced here:

1. **No zero-fill.**  A missing resource reading is ``None`` and must be flagged
   ``hud_unknown``; a missing anchor is ``None`` and must be flagged
   ``unobservable`` with a reason.  ``as_dict`` re-validates, so a malformed
   label can never be written to an evidence bundle.
2. **No ancestor leakage.**  :func:`split_isolation_report` groups by
   trajectory *and* ancestor; the same ancestor in two splits is a failure, so is
   the same trajectory with two ancestors, an empty split, or a split below its
   minimum share of trajectories.
3. **One-shot confirmation.**  :class:`ConfirmationSeal` records the frozen
   component hashes and is opened exactly once (:func:`open_confirmation`);
   a second open raises.  Confirmation labels must be independent trajectories
   with no synthetic provenance.

Everything is contract logic: no detector, no training, no engine launch.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Iterable, Mapping, Sequence

from .events import (
    MIN_SCORED_EVENTS,
    RECOMMENDED_SCORED_EVENTS,
    SCORED_EVENT_CLASSES,
    AnchorKind,
    RewardEventType,
    event_count_report,
    scored_event_counts,
)
from .state_machine import (
    STATE_ORDER,
    Observation,
    RewardState,
    StepResult,
    state_values,
)

#: Schema of one serialised frame label.
LABEL_SCHEMA = "v410-wp06-frame-label/1"

#: Schema of the split-isolation report.
SPLIT_REPORT_SCHEMA = "v410-wp06-split-report/1"

#: Schema of the event/negative-sample report.
EVENT_SAMPLE_SCHEMA = "v410-wp06-event-samples/1"

#: Schema of the sealed confirmation manifest.
SEAL_SCHEMA = "v410-wp06-confirmation-seal/1"

#: A frame label must carry every field below; ``None`` is a value, absence is
#: a schema violation.
REQUIRED_LABEL_FIELDS: tuple[str, ...] = (
    "frame",
    "state",
    "event",
    "visible_anchor",
    "engine_anchor",
    "resource_li",
    "resource_bo",
    "resource_sc",
    "provenance",
    "trajectory_id",
    "parent_trajectory_id",
    "ancestor_id",
    "split_group",
)

#: Fields with a default that the schema still records explicitly.
OPTIONAL_LABEL_FIELDS: tuple[str, ...] = (
    "anchor_version",
    "evidence",
    "confidence",
    "hud_unknown",
    "unobservable",
    "unobservable_reason",
    "score_settled",
    "subphase",
)

#: The only legal split groups.  ``confirmation`` is sealed and one-shot.
SPLITS: tuple[str, ...] = ("train", "dev", "confirmation")

#: Minimum *trajectory* share per split (PLAN §3.4: >=60/20/20 %).
SPLIT_MINIMUM_FRACTIONS: Mapping[str, float] = {
    "train": 0.60,
    "dev": 0.20,
    "confirmation": 0.20,
}

#: Provenance vocabulary.  ``synthetic`` rows may train but never confirm.
PROVENANCE_KINDS: tuple[str, ...] = (
    "annotation",
    "pixel_detector",
    "engine_offline",
    "synthetic",
    "mixed",
)

#: Provenance values that are forbidden in the sealed confirmation split.
CONFIRMATION_FORBIDDEN_PROVENANCE: tuple[str, ...] = ("synthetic", "mixed")

#: Anchor version used before independent annotation freezes the anchors.  It is
#: deliberately not a passable value for confirmation.
ANCHOR_VERSION_UNFROZEN = "unfrozen"

#: Evidence strings accepted by a label (visible anchors and engine labels).
_EVIDENCE_VALUES: tuple[str, ...] = (
    "sprite_vanish",
    "death_effect",
    "hud_lives_decrement",
    "respawn_only",
    "bomb_activation_effect",
    "hud_bombs_decrement",
    "hud_bombs_increment",
    "hud_lives_increment",
    "hud_score_change",
    "player_blink",
    "player_reappears",
    "stage_sequence",
    "terminal_panel",
    "menu_panel",
    "retry_panel",
    "restart",
    "respawn_timeout_last_life",
    "state_signal_loss",
    "engine_death_bit",
    "engine_dying_bit",
    "engine_bomb_bit",
    "engine_hit_bit",
    "engine_stage_clear_bit",
    "engine_stage_index",
    "engine_game_over_flag",
)

_SUBPHASES: tuple[str, ...] = ("dying",)

#: Every legal event value, resolved once at import time.
_EVENT_TYPE_VALUES: tuple[str, ...] = tuple(event.value for event in RewardEventType)


class LabelContractError(ValueError):
    """A frame label violates the frozen schema."""


class SplitIsolationError(ValueError):
    """A split leaks an ancestor or is empty; the report must be fixed."""


class ConfirmationSealError(ValueError):
    """A confirmation seal is malformed, re-opened or contradicted."""


# ---------------------------------------------------------------------------
# frame labels
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameLabel:
    """One frame of offline truth.

    ``visible_anchor`` and ``engine_anchor`` are different clocks: the first is
    the annotated first-visible-evidence frame (``<= frame``), the second is the
    engine bit/index frame and may lie either side of the visible anchor (the
    v4.0 stage-clear bit trails the pixel onset by ~112 frames).
    """

    frame: int
    state: RewardState | str
    event: RewardEventType | str | None
    visible_anchor: int | None
    engine_anchor: int | None
    resource_li: int | None
    resource_bo: int | None
    resource_sc: int | None
    provenance: str
    trajectory_id: str
    parent_trajectory_id: str | None
    ancestor_id: str
    split_group: str
    anchor_version: str = ANCHOR_VERSION_UNFROZEN
    evidence: str | None = None
    confidence: float | None = None
    hud_unknown: bool = False
    unobservable: bool = False
    unobservable_reason: str = ""
    score_settled: bool | None = None
    subphase: str | None = None

    def as_dict(self) -> dict[str, Any]:
        """Serialise, re-validating first so a bad row cannot be written."""

        require_frame_label(self)
        return {
            "schema": LABEL_SCHEMA,
            "frame": self.frame,
            "state": self._state_value(),
            "event": self._event_value(),
            "visible_anchor": self.visible_anchor,
            "engine_anchor": self.engine_anchor,
            "resource_li": self.resource_li,
            "resource_bo": self.resource_bo,
            "resource_sc": self.resource_sc,
            "provenance": self.provenance,
            "trajectory_id": self.trajectory_id,
            "parent_trajectory_id": self.parent_trajectory_id,
            "ancestor_id": self.ancestor_id,
            "split_group": self.split_group,
            "anchor_version": self.anchor_version,
            "evidence": self.evidence,
            "confidence": None if self.confidence is None else float(self.confidence),
            "hud_unknown": bool(self.hud_unknown),
            "unobservable": bool(self.unobservable),
            "unobservable_reason": self.unobservable_reason,
            "score_settled": self.score_settled,
            "subphase": self.subphase,
        }

    def _state_value(self) -> str:
        return self.state.value if isinstance(self.state, RewardState) else str(self.state)

    def _event_value(self) -> str | None:
        if self.event is None:
            return None
        return self.event.value if isinstance(self.event, RewardEventType) else str(self.event)


def _optional_int(value: Any) -> bool:
    return value is None or (isinstance(value, int) and not isinstance(value, bool))


def _is_sha256(value: Any) -> bool:
    if not isinstance(value, str) or len(value) != 64:
        return False
    return all(character in "0123456789abcdef" for character in value)


def _non_empty(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_frame_label(label: FrameLabel) -> list[str]:
    """Return every schema violation of ``label`` (empty means valid)."""

    errors: list[str] = []
    if not isinstance(label, FrameLabel):
        return [f"expected a FrameLabel, got {type(label).__name__}"]

    if isinstance(label.frame, bool) or not isinstance(label.frame, int) or label.frame < 0:
        errors.append(f"frame must be a non-negative int, got {label.frame!r}")

    if label._state_value() not in STATE_ORDER:
        errors.append(
            f"state {label._state_value()!r} is not one of {list(STATE_ORDER)}"
        )

    event_value = label._event_value()
    if event_value is not None and event_value not in _EVENT_TYPE_VALUES:
        errors.append(f"event {event_value!r} is not a known reward event")

    for name in ("visible_anchor", "engine_anchor"):
        value = getattr(label, name)
        if not _optional_int(value):
            errors.append(f"{name} must be None or a non-negative int, got {value!r}")
        elif value is not None and value < 0:
            errors.append(f"{name} must be non-negative, got {value}")

    if label.visible_anchor is not None and isinstance(label.frame, int):
        if label.visible_anchor > label.frame:
            errors.append(
                f"visible_anchor {label.visible_anchor} is later than frame {label.frame}; "
                "the label frame cannot precede the visible evidence it carries"
            )

    if label.unobservable:
        if label.visible_anchor is not None or label.engine_anchor is not None:
            errors.append("an unobservable label cannot carry an anchor")
        if not _non_empty(label.unobservable_reason):
            errors.append("an unobservable label needs a non-empty reason")
    elif event_value is not None and label.visible_anchor is None and label.engine_anchor is None:
        errors.append(
            f"event {event_value!r} has no anchor and is not marked unobservable; "
            "never zero-fill the anchor frame"
        )

    for name, high in (("resource_li", 6), ("resource_bo", 8), ("resource_sc", None)):
        value = getattr(label, name)
        if not _optional_int(value):
            errors.append(f"{name} must be None or an int, got {value!r}")
        elif value is not None:
            if value < 0:
                errors.append(f"{name} must be non-negative, got {value}")
            elif high is not None and value > high:
                errors.append(f"{name} must be <= {high}, got {value}")

    if label.resource_li is None or label.resource_bo is None or label.resource_sc is None:
        if not label.hud_unknown:
            errors.append(
                "a missing lives/bombs/score reading must set hud_unknown; None is not zero"
            )

    if label.provenance not in PROVENANCE_KINDS:
        errors.append(
            f"provenance {label.provenance!r} is not one of {list(PROVENANCE_KINDS)}"
        )

    for name in ("trajectory_id", "ancestor_id", "split_group"):
        if not _non_empty(getattr(label, name)):
            errors.append(f"{name} must be a non-empty string")
    if label.split_group not in SPLITS:
        errors.append(f"split_group {label.split_group!r} is not one of {list(SPLITS)}")
    if label.parent_trajectory_id is not None:
        if not _non_empty(label.parent_trajectory_id):
            errors.append("parent_trajectory_id must be None or a non-empty string")
        elif label.parent_trajectory_id == label.trajectory_id:
            errors.append("a trajectory cannot be its own parent")

    if not _non_empty(label.anchor_version):
        errors.append("anchor_version must be a non-empty string")

    if label.evidence is not None and label.evidence not in _EVIDENCE_VALUES:
        errors.append(f"evidence {label.evidence!r} is not a known anchor evidence")
    if event_value is not None and label.evidence is None:
        errors.append(f"event {event_value!r} needs its evidence string")

    if label.confidence is not None:
        if isinstance(label.confidence, bool) or not isinstance(
            label.confidence, (int, float)
        ):
            errors.append("confidence must be numeric or None")
        elif not 0.0 <= float(label.confidence) <= 1.0:
            errors.append(f"confidence must be in [0, 1], got {label.confidence}")

    if label.score_settled is not None and not isinstance(label.score_settled, bool):
        errors.append("score_settled must be bool or None")
    if label.subphase is not None and label.subphase not in _SUBPHASES:
        errors.append(f"subphase {label.subphase!r} is not one of {list(_SUBPHASES)}")

    return errors


def require_frame_label(label: FrameLabel) -> FrameLabel:
    """Raise :class:`LabelContractError` unless ``label`` is schema-valid."""

    errors = validate_frame_label(label)
    if errors:
        raise LabelContractError("; ".join(errors))
    return label


def frame_label_payloads(labels: Iterable[FrameLabel]) -> list[dict[str, Any]]:
    """Validate and serialise a label stream, failing closed on the first bad row."""

    return [require_frame_label(label).as_dict() for label in labels]


def labels_from_step(
    step: StepResult,
    observation: Observation,
    *,
    trajectory_id: str,
    parent_trajectory_id: str | None,
    ancestor_id: str,
    split_group: str,
    provenance: str = "pixel_detector",
    anchor_version: str = ANCHOR_VERSION_UNFROZEN,
) -> tuple[FrameLabel, ...]:
    """Convert one streamed step into one label per emitted event.

    A frame without events yields exactly one label with ``event=None`` (the
    negative sample).  Resource readings are copied verbatim, so an unknown HUD
    value stays ``None`` and sets ``hud_unknown``.
    """

    if not isinstance(step, StepResult):
        raise LabelContractError("labels_from_step expects a StepResult")
    if not isinstance(observation, Observation):
        raise LabelContractError("labels_from_step expects the Observation of that frame")
    if observation.frame != step.frame:
        raise LabelContractError(
            f"observation frame {observation.frame} does not match step frame {step.frame}"
        )

    common: dict[str, Any] = {
        "frame": step.frame,
        "state": step.state,
        "resource_li": observation.lives,
        "resource_bo": observation.bombs,
        "resource_sc": observation.score,
        "provenance": provenance,
        "trajectory_id": trajectory_id,
        "parent_trajectory_id": parent_trajectory_id,
        "ancestor_id": ancestor_id,
        "split_group": split_group,
        "anchor_version": anchor_version,
        "hud_unknown": step.hud_unknown,
        "unobservable": not step.observation_valid,
        "unobservable_reason": step.unknown_reason or "",
        "score_settled": observation.score_settled,
        "subphase": step.subphase,
    }

    if not step.events:
        return (
            FrameLabel(
                event=None,
                visible_anchor=None,
                engine_anchor=None,
                **common,
            ),
        )

    labels: list[FrameLabel] = []
    for event in step.events:
        visible = event.evidence_frame if event.anchor_kind is AnchorKind.VISIBLE else None
        engine = (
            event.evidence_frame
            if event.anchor_kind is AnchorKind.ENGINE
            else event.offline_engine_frame
        )
        labels.append(
            FrameLabel(
                event=event.event,
                visible_anchor=visible,
                engine_anchor=engine,
                evidence=event.evidence,
                confidence=float(event.confidence),
                **common,
            )
        )
    return tuple(labels)


# ---------------------------------------------------------------------------
# event / negative sample accounting
# ---------------------------------------------------------------------------


def event_sample_report(labels: Sequence[FrameLabel]) -> dict[str, Any]:
    """Count positives, negatives and readiness from a label stream.

    The report is counting only: it computes per-class counts, the zero-sample
    flags and both confidence readings, but it does not run a detector and does
    not decide a gate.
    """

    rows = list(labels)
    frame_ids = {row.frame for row in rows if isinstance(row.frame, int)}
    event_counts: dict[str, int] = {value: 0 for value in _EVENT_TYPE_VALUES}
    events: list[RewardEventType] = []
    negatives = 0
    unobservable = 0
    hud_unknown = 0
    unknown_state = 0
    for row in rows:
        require_frame_label(row)
        event_value = row._event_value()
        if event_value is None:
            negatives += 1
        else:
            event_counts[event_value] += 1
            events.append(RewardEventType(event_value))
        if row.unobservable:
            unobservable += 1
        if row.hud_unknown:
            hud_unknown += 1
        if row._state_value() == RewardState.UNKNOWN.value:
            unknown_state += 1

    scored = scored_event_counts(events)
    readiness = event_count_report(scored)
    return {
        "schema": EVENT_SAMPLE_SCHEMA,
        "frames": len(frame_ids),
        "labels": len(rows),
        "positive_labels": len(rows) - negatives,
        "negative_labels": negatives,
        "event_counts": event_counts,
        "scored_counts": scored,
        "unobservable_labels": unobservable,
        "hud_unknown_labels": hud_unknown,
        "unknown_state_labels": unknown_state,
        "zero_sample_events": [name for name, count in event_counts.items() if count == 0],
        "count_readiness": readiness,
        "note": (
            "labels may be more numerous than frames (one row per event); "
            "negatives are frame rows without an event"
        ),
    }


# ---------------------------------------------------------------------------
# trajectory / ancestor split isolation
# ---------------------------------------------------------------------------


def split_isolation_report(
    labels: Sequence[FrameLabel],
    *,
    minimum_fractions: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Check split leakage by trajectory and ancestor.

    ``minimum_fractions`` defaults to :data:`SPLIT_MINIMUM_FRACTIONS`; pass
    ``None``-like empty mapping to check structure only.  Empty splits always
    fail: a missing stratum is a fail-closed condition, not a resampling hint.
    """

    fractions = dict(SPLIT_MINIMUM_FRACTIONS if minimum_fractions is None else minimum_fractions)
    unknown_minimums = set(fractions) - set(SPLITS)
    if unknown_minimums:
        raise LabelContractError(f"unknown split groups in minimum_fractions: {sorted(unknown_minimums)}")
    for split, fraction in fractions.items():
        if not 0.0 <= float(fraction) <= 1.0:
            raise LabelContractError(f"minimum fraction for {split!r} must be in [0, 1]")

    trajectory_splits: dict[str, set[str]] = {}
    trajectory_ancestors: dict[str, set[str]] = {}
    ancestor_splits: dict[str, set[str]] = {}
    frame_ids = {row.frame for row in labels if isinstance(row.frame, int)}

    for row in labels:
        require_frame_label(row)
        trajectory_splits.setdefault(row.trajectory_id, set()).add(row.split_group)
        trajectory_ancestors.setdefault(row.trajectory_id, set()).add(row.ancestor_id)
        ancestor_splits.setdefault(row.ancestor_id, set()).add(row.split_group)

    ancestor_conflicts = sorted(
        ancestor for ancestor, splits in ancestor_splits.items() if len(splits) > 1
    )
    trajectory_conflicts = sorted(
        trajectory
        for trajectory, splits in trajectory_splits.items()
        if len(splits) > 1 or len(trajectory_ancestors.get(trajectory, set())) > 1
    )
    used_splits = {split for splits in trajectory_splits.values() for split in splits}
    empty_splits = [split for split in SPLITS if split not in used_splits]

    trajectory_counts = {split: 0 for split in SPLITS}
    for trajectory, splits in trajectory_splits.items():
        if len(splits) == 1:
            trajectory_counts[next(iter(splits))] += 1
    ancestor_counts = {split: 0 for split in SPLITS}
    for splits in ancestor_splits.values():
        if len(splits) == 1:
            ancestor_counts[next(iter(splits))] += 1
    total_trajectories = sum(trajectory_counts.values())
    observed_fractions = {
        split: (count / total_trajectories if total_trajectories else None)
        for split, count in trajectory_counts.items()
    }
    below_minimum: list[dict[str, Any]] = []
    if fractions:
        for split, minimum in fractions.items():
            observed = observed_fractions.get(split)
            if observed is None or observed + 1e-12 < float(minimum):
                below_minimum.append(
                    {
                        "split": split,
                        "observed": observed,
                        "minimum": float(minimum),
                        "trajectories": trajectory_counts.get(split, 0),
                    }
                )

    failures: list[str] = []
    if ancestor_conflicts:
        failures.append("ancestor appears in more than one split")
    if trajectory_conflicts:
        failures.append("trajectory is split or has multiple ancestors")
    if empty_splits:
        failures.append("empty split")
    if below_minimum:
        failures.append("split below minimum trajectory share")
    if not labels:
        failures.append("no labels")

    return {
        "schema": SPLIT_REPORT_SCHEMA,
        "ok": not failures,
        "failures": failures,
        "frames": len(frame_ids),
        "labels": len(labels),
        "trajectories": total_trajectories,
        "trajectory_counts": trajectory_counts,
        "trajectory_fractions": observed_fractions,
        "ancestor_counts": ancestor_counts,
        "ancestors": len(ancestor_splits),
        "ancestor_conflicts": ancestor_conflicts,
        "trajectory_conflicts": trajectory_conflicts,
        "empty_splits": empty_splits,
        "below_minimum": below_minimum,
        "minimum_fractions": fractions,
        "rule": (
            "split unit is the original trajectory and its ancestors; a window of "
            "the same run is not an independent sample"
        ),
    }


def require_split_isolation(
    labels: Sequence[FrameLabel],
    *,
    minimum_fractions: Mapping[str, float] | None = None,
) -> dict[str, Any]:
    """Raise :class:`SplitIsolationError` unless the split is isolated."""

    report = split_isolation_report(labels, minimum_fractions=minimum_fractions)
    if not report["ok"]:
        raise SplitIsolationError(
            "; ".join(report["failures"])
            + f" (ancestor_conflicts={report['ancestor_conflicts']}, "
            f"trajectory_conflicts={report['trajectory_conflicts']}, "
            f"empty_splits={report['empty_splits']})"
        )
    return report


# ---------------------------------------------------------------------------
# confirmation seal (one-shot)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ConfirmationSeal:
    """Frozen component identity of the sealed confirmation set.

    ``opened_at``/``opened_by`` are the one-shot flags: the seal is created
    unopened, opened exactly once, and any component change afterwards requires
    a new seal and a new confirmation set.
    """

    seal_id: str
    created_at: str
    anchor_version: str
    detector_version: str
    state_machine_version: str
    engine_sha256: str
    component_sha256: Mapping[str, str]
    seed_ranges: tuple[str, ...]
    trajectory_ids: tuple[str, ...]
    event_counts: Mapping[str, int]
    opened_at: str | None = None
    opened_by: str | None = None
    schema: str = SEAL_SCHEMA

    @property
    def opened(self) -> bool:
        """True once the one-shot confirmation was opened."""

        return self.opened_at is not None

    @property
    def one_shot(self) -> bool:
        return True

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "seal_id": self.seal_id,
            "created_at": self.created_at,
            "anchor_version": self.anchor_version,
            "detector_version": self.detector_version,
            "state_machine_version": self.state_machine_version,
            "engine_sha256": self.engine_sha256,
            "component_sha256": dict(self.component_sha256),
            "seed_ranges": list(self.seed_ranges),
            "trajectory_ids": list(self.trajectory_ids),
            "event_counts": dict(self.event_counts),
            "opened_at": self.opened_at,
            "opened_by": self.opened_by,
            "opened": self.opened,
            "one_shot": self.one_shot,
        }


def _validate_seal_fields(
    *,
    seal_id: str,
    created_at: str,
    anchor_version: str,
    detector_version: str,
    state_machine_version: str,
    engine_sha256: str,
    component_sha256: Mapping[str, str],
    seed_ranges: Sequence[str],
    trajectory_ids: Sequence[str],
    event_counts: Mapping[str, int],
) -> None:
    errors: list[str] = []
    for name, value in (
        ("seal_id", seal_id),
        ("created_at", created_at),
        ("detector_version", detector_version),
        ("state_machine_version", state_machine_version),
    ):
        if not _non_empty(value):
            errors.append(f"{name} must be a non-empty string")
    if not _non_empty(anchor_version):
        errors.append("anchor_version must be frozen and non-empty")
    elif anchor_version == ANCHOR_VERSION_UNFROZEN:
        errors.append(
            "anchor_version='unfrozen' cannot be sealed; annotate and freeze the "
            "visible anchors first"
        )
    if not _is_sha256(engine_sha256):
        errors.append("engine_sha256 must be a lowercase 64-hex sha256")
    if not isinstance(component_sha256, Mapping) or not component_sha256:
        errors.append("component_sha256 must be a non-empty mapping")
    else:
        for component, digest in component_sha256.items():
            if not _non_empty(component):
                errors.append("component_sha256 keys must be non-empty strings")
            if not _is_sha256(digest):
                errors.append(f"component_sha256[{component!r}] is not a sha256")
        for required in (
            "touhou_rl/v410/reward/events.py",
            "touhou_rl/v410/reward/state_machine.py",
            "touhou_rl/v410/reward/labels.py",
        ):
            if required not in component_sha256:
                errors.append(f"component_sha256 is missing {required}")
    if not isinstance(seed_ranges, Sequence) or isinstance(seed_ranges, (str, bytes)):
        errors.append("seed_ranges must be a sequence of strings")
    else:
        if not seed_ranges:
            errors.append("seed_ranges must not be empty")
        for seed_range in seed_ranges:
            if not _non_empty(seed_range):
                errors.append("seed_ranges entries must be non-empty strings")
    if not isinstance(trajectory_ids, Sequence) or isinstance(trajectory_ids, (str, bytes)):
        errors.append("trajectory_ids must be a sequence of strings")
    else:
        if not trajectory_ids:
            errors.append("trajectory_ids must not be empty")
        if len(set(trajectory_ids)) != len(trajectory_ids):
            errors.append("trajectory_ids must be unique")
        for trajectory in trajectory_ids:
            if not _non_empty(trajectory):
                errors.append("trajectory_ids entries must be non-empty strings")
    if not isinstance(event_counts, Mapping):
        errors.append("event_counts must be a mapping")
    else:
        unknown = set(event_counts) - set(SCORED_EVENT_CLASSES)
        if unknown:
            errors.append(f"event_counts has unknown scored classes: {sorted(unknown)}")
        for name, count in event_counts.items():
            if isinstance(count, bool) or not isinstance(count, int) or count < 0:
                errors.append(f"event_counts[{name!r}] must be a non-negative int")
    if errors:
        raise ConfirmationSealError("; ".join(errors))


def seal_confirmation(
    *,
    seal_id: str,
    created_at: str,
    anchor_version: str,
    detector_version: str,
    state_machine_version: str,
    engine_sha256: str,
    component_sha256: Mapping[str, str],
    seed_ranges: Sequence[str],
    trajectory_ids: Sequence[str],
    event_counts: Mapping[str, int],
) -> ConfirmationSeal:
    """Create an unopened seal; every field is validated fail-closed."""

    _validate_seal_fields(
        seal_id=seal_id,
        created_at=created_at,
        anchor_version=anchor_version,
        detector_version=detector_version,
        state_machine_version=state_machine_version,
        engine_sha256=engine_sha256,
        component_sha256=component_sha256,
        seed_ranges=seed_ranges,
        trajectory_ids=trajectory_ids,
        event_counts=event_counts,
    )
    return ConfirmationSeal(
        seal_id=seal_id,
        created_at=created_at,
        anchor_version=anchor_version,
        detector_version=detector_version,
        state_machine_version=state_machine_version,
        engine_sha256=engine_sha256,
        component_sha256=dict(component_sha256),
        seed_ranges=tuple(seed_ranges),
        trajectory_ids=tuple(trajectory_ids),
        event_counts=dict(event_counts),
    )


def confirmation_readiness(seal: ConfirmationSeal) -> dict[str, Any]:
    """Report whether a sealed set is ready to be opened exactly once."""

    if not isinstance(seal, ConfirmationSeal):
        raise ConfirmationSealError("confirmation_readiness expects a ConfirmationSeal")
    counts = event_count_report(seal.event_counts)
    blocking: list[str] = []
    if seal.opened:
        blocking.append("confirmation_already_opened")
    if not seal.trajectory_ids:
        blocking.append("no_confirmation_trajectories")
    if counts["zero_sample_classes"]:
        blocking.append("zero_sample_classes")
    if not counts["ok_readme_95"]:
        blocking.append("below_readme_95_count")
    if seal.anchor_version == ANCHOR_VERSION_UNFROZEN:
        blocking.append("anchor_version_unfrozen")
    return {
        "schema": SEAL_SCHEMA,
        "seal_id": seal.seal_id,
        "ok": not blocking,
        "blocking": blocking,
        "one_shot": seal.one_shot,
        "opened": seal.opened,
        "trajectories": len(seal.trajectory_ids),
        "event_count_readiness": counts,
        "minimum_events_per_class": MIN_SCORED_EVENTS,
        "recommended_events_per_class": RECOMMENDED_SCORED_EVENTS,
    }


def require_unopened(seal: ConfirmationSeal) -> ConfirmationSeal:
    """Raise when the seal was already opened; a second open is forbidden."""

    if not isinstance(seal, ConfirmationSeal):
        raise ConfirmationSealError("require_unopened expects a ConfirmationSeal")
    if seal.opened:
        raise ConfirmationSealError(
            "confirmation_already_opened: the one-shot set was opened at "
            f"{seal.opened_at} by {seal.opened_by}; a new component version needs "
            "a new seal and a new confirmation set"
        )
    return seal


def open_confirmation(
    seal: ConfirmationSeal, *, opened_by: str, opened_at: str
) -> ConfirmationSeal:
    """Open the seal exactly once and return the stamped copy."""

    require_unopened(seal)
    if not _non_empty(opened_by) or not _non_empty(opened_at):
        raise ConfirmationSealError("opened_by and opened_at must be non-empty")
    return replace(seal, opened_at=opened_at, opened_by=opened_by)


def validate_confirmation_labels(
    labels: Sequence[FrameLabel], seal: ConfirmationSeal
) -> dict[str, Any]:
    """Check confirmation labels against the seal without opening it."""

    if not isinstance(seal, ConfirmationSeal):
        raise ConfirmationSealError("validate_confirmation_labels expects a ConfirmationSeal")
    allowed = set(seal.trajectory_ids)
    failures: list[str] = []
    foreign_trajectories: set[str] = set()
    wrong_split: set[str] = set()
    wrong_anchor_version: set[str] = set()
    forbidden_provenance: set[str] = set()
    for row in labels:
        require_frame_label(row)
        if row.split_group != "confirmation":
            wrong_split.add(row.split_group)
        if row.trajectory_id not in allowed:
            foreign_trajectories.add(row.trajectory_id)
        if row.anchor_version != seal.anchor_version:
            wrong_anchor_version.add(row.anchor_version)
        if row.provenance in CONFIRMATION_FORBIDDEN_PROVENANCE:
            forbidden_provenance.add(row.provenance)
    if not labels:
        failures.append("no_confirmation_labels")
    if wrong_split:
        failures.append("labels_outside_confirmation_split")
    if foreign_trajectories:
        failures.append("trajectories_not_in_seal")
    if wrong_anchor_version:
        failures.append("anchor_version_mismatch")
    if forbidden_provenance:
        failures.append("forbidden_provenance")
    return {
        "schema": SEAL_SCHEMA,
        "ok": not failures,
        "failures": failures,
        "labels": len(labels),
        "seal_id": seal.seal_id,
        "foreign_trajectories": sorted(foreign_trajectories),
        "wrong_split": sorted(wrong_split),
        "wrong_anchor_version": sorted(wrong_anchor_version),
        "forbidden_provenance": sorted(forbidden_provenance),
        "synthetic_allowed": False,
    }


def require_confirmation_labels(
    labels: Sequence[FrameLabel], seal: ConfirmationSeal
) -> dict[str, Any]:
    """Raise unless the labels are a legal, independent confirmation set."""

    report = validate_confirmation_labels(labels, seal)
    if not report["ok"]:
        raise ConfirmationSealError("; ".join(report["failures"]))
    return report


def seal_from_dict(payload: Mapping[str, Any]) -> ConfirmationSeal:
    """Rebuild and re-validate a seal written by :meth:`ConfirmationSeal.as_dict`."""

    if not isinstance(payload, Mapping):
        raise ConfirmationSealError("seal payload must be a mapping")
    if payload.get("schema") != SEAL_SCHEMA:
        raise ConfirmationSealError(f"unsupported seal schema {payload.get('schema')!r}")
    required = (
        "seal_id",
        "created_at",
        "anchor_version",
        "detector_version",
        "state_machine_version",
        "engine_sha256",
        "component_sha256",
        "seed_ranges",
        "trajectory_ids",
        "event_counts",
    )
    missing = [name for name in required if name not in payload]
    if missing:
        raise ConfirmationSealError(f"seal payload is missing fields: {missing}")
    seal = seal_confirmation(
        seal_id=payload["seal_id"],
        created_at=payload["created_at"],
        anchor_version=payload["anchor_version"],
        detector_version=payload["detector_version"],
        state_machine_version=payload["state_machine_version"],
        engine_sha256=payload["engine_sha256"],
        component_sha256=payload["component_sha256"],
        seed_ranges=payload["seed_ranges"],
        trajectory_ids=payload["trajectory_ids"],
        event_counts=payload["event_counts"],
    )
    opened_at = payload.get("opened_at")
    opened_by = payload.get("opened_by")
    if opened_at is not None or opened_by is not None:
        if not _non_empty(opened_at) or not _non_empty(opened_by):
            raise ConfirmationSealError("opened_at and opened_by must both be set together")
        seal = replace(seal, opened_at=opened_at, opened_by=opened_by)
    return seal


#: Re-exported so callers can validate labels without importing the machine.
STATE_VALUES: tuple[str, ...] = state_values()

#: Re-exported scored classes for report construction.
SCORED_CLASSES: tuple[str, ...] = SCORED_EVENT_CLASSES


def labels_contract() -> dict[str, Any]:
    """Machine-readable label/split/seal contract for ``contract.json``."""

    return {
        "schema": LABEL_SCHEMA,
        "required_fields": list(REQUIRED_LABEL_FIELDS),
        "optional_fields": list(OPTIONAL_LABEL_FIELDS),
        "states": list(STATE_VALUES),
        "splits": list(SPLITS),
        "split_minimum_fractions": dict(SPLIT_MINIMUM_FRACTIONS),
        "split_rule": (
            "the split unit is the original trajectory and all its ancestors "
            "(seed, RESET chain, restart lineage, replay derivation); the same "
            "ancestor in two splits fails closed"
        ),
        "provenance_kinds": list(PROVENANCE_KINDS),
        "confirmation_forbidden_provenance": list(CONFIRMATION_FORBIDDEN_PROVENANCE),
        "seal": {
            "schema": SEAL_SCHEMA,
            "required_components": [
                "touhou_rl/v410/reward/events.py",
                "touhou_rl/v410/reward/state_machine.py",
                "touhou_rl/v410/reward/labels.py",
            ],
            "one_shot": True,
            "open_rule": "open_confirmation() succeeds once; a second call raises",
            "synthetic_allowed": False,
        },
        "counts": {
            "minimum_events_per_class": MIN_SCORED_EVENTS,
            "recommended_events_per_class": RECOMMENDED_SCORED_EVENTS,
            "zero_samples": "never a pass, never 0%/100%",
        },
        "no_zero_fill": "None means unknown and must be flagged, never written as 0",
    }
