"""v4.1.0 WP06.1 reward-event contract (offline, fail-closed).

This module freezes the vocabulary that the continuous pixel reward path is
scored with.  It contains **no detector** and never reads engine truth at
runtime:

* the seven canonical states live in
  :mod:`touhou_rl.v410.reward.state_machine`; here we name the events, the two
  anchor families and the delay/count conventions frozen by the WP06.0 audit
  (``Document/Update/Alpha/v4.1.0/evidence/WP06/PLAN.md`` §2.2-2.4,
  ``audit.json`` ``v410_event_semantics``);
* a **visible** anchor ``A`` is the first frame at which a human can see the
  event (independently annotated, frozen before any detector exists); an
  **engine** anchor ``E`` is the engine's own bit/index and may only be used in
  offline labels.  They are never collapsed into one number.  The visible score
  window is ``[A, A+10]`` with ``before=0``, so a prediction earlier than ``A``
  is a false positive, not an early hit;
* zero samples never become 0% or 100%: :func:`proportion` returns
  ``lower_bound=None`` with ``status="zero_samples"`` and
  :func:`wilson_lower_bound` refuses ``n=0``;
* the two confidence readings of the README (one-sided 95% Wilson lower bound
  >= 99%, versus a 99%-confidence lower bound >= 99%) are kept as explicit,
  pre-registered conventions in :func:`event_count_requirements`.  A 400-event
  class passes the first reading and fails the second (n>=536 is required at
  zero failures), which is why the contract *recommends* 550 and never silently
  picks the friendlier reading after seeing results.

Nothing here launches the game, collects data or trains.  WP06.1 does not claim
G410-3 and does not produce a detector.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

#: Machine-readable schema of :func:`event_count_requirements` and friends.
SCHEMA = "v410-wp06-events/1"

# ---------------------------------------------------------------------------
# anchors: pixel-visible evidence vs engine-formal evidence
# ---------------------------------------------------------------------------


#: Window used by G410-3 to match a prediction to a visible anchor.
G410_3_MATCH_WINDOW: tuple[int, int] = (0, 10)

#: Visible-anchor delay gates frozen by WP06.0 (PLAN §2.3/§4.2).
VISIBLE_LATENCY_P95_MAX = 10
ENGINE_LATENCY_P95_MAX = 30
ENGINE_LATENCY_MAX = 60


class AnchorKind(str, Enum):
    """Which clock an anchor belongs to.

    ``VISIBLE`` anchors are the human-visible first-evidence frames annotated
    before any detector output exists; ``ENGINE`` anchors are the engine's own
    event bit / state index and are labels only.
    """

    VISIBLE = "visible"
    ENGINE = "engine"


#: Death evidence classes, strongest first (WP06.0 PLAN §2.2).
DEATH_EVIDENCE_CLASSES: tuple[str, ...] = (
    "sprite_vanish",
    "death_effect",
    "hud_lives_decrement",
    "respawn_only",
)

#: Legal ``evidence`` strings for a visible anchor.  A typo fails closed instead
#: of silently creating a new evidence class that nobody annotates.
VISIBLE_EVIDENCE: tuple[str, ...] = DEATH_EVIDENCE_CLASSES + (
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
)

#: Legal ``evidence`` strings for an engine anchor.
ENGINE_EVIDENCE: tuple[str, ...] = (
    "engine_death_bit",
    "engine_dying_bit",
    "engine_bomb_bit",
    "engine_hit_bit",
    "engine_stage_clear_bit",
    "engine_stage_index",
    "engine_game_over_flag",
)

#: Prior (not calibrated) confidence attached to each visible death evidence.
#: Reported with every prediction; a detector may replace it with its own score.
EVIDENCE_CONFIDENCE: Mapping[str, float] = {
    "sprite_vanish": 0.95,
    "death_effect": 0.90,
    "hud_lives_decrement": 0.80,
    "respawn_only": 0.60,
}


@dataclass(frozen=True)
class Anchor:
    """One anchor frame on one clock.

    ``source`` says where the frame came from: ``"annotation"`` for a frozen
    human label, ``"pixel_detector"`` for a runtime candidate and
    ``"engine_offline"`` for an engine bit/index that may only be used in
    offline labels.
    """

    frame: int
    kind: AnchorKind
    evidence: str
    source: str = "annotation"

    def __post_init__(self) -> None:
        if not _is_int(self.frame) or self.frame < 0:
            raise EventContractError(f"anchor frame must be a non-negative int, got {self.frame!r}")
        if not isinstance(self.kind, AnchorKind):
            try:
                object.__setattr__(self, "kind", AnchorKind(self.kind))
            except ValueError as exc:  # pragma: no cover - defensive
                raise EventContractError(f"unknown anchor kind {self.kind!r}") from exc
        allowed = VISIBLE_EVIDENCE if self.kind is AnchorKind.VISIBLE else ENGINE_EVIDENCE
        if self.evidence not in allowed:
            raise EventContractError(
                f"evidence {self.evidence!r} is not a {self.kind.value} evidence class"
            )
        if self.source not in ("annotation", "pixel_detector", "engine_offline"):
            raise EventContractError(f"unknown anchor source {self.source!r}")

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "kind": self.kind.value,
            "evidence": self.evidence,
            "source": self.source,
        }


def visible_anchor(frame: int, evidence: str, *, source: str = "annotation") -> Anchor:
    """Build a pixel-visible first-evidence anchor."""

    return Anchor(frame=frame, kind=AnchorKind.VISIBLE, evidence=evidence, source=source)


def engine_anchor(frame: int, evidence: str) -> Anchor:
    """Build an engine-formal anchor (offline labels only)."""

    return Anchor(frame=frame, kind=AnchorKind.ENGINE, evidence=evidence, source="engine_offline")


# ---------------------------------------------------------------------------
# engine event bits (labels only; never a runtime input)
# ---------------------------------------------------------------------------

#: ``ReplayManager::frameEventFlags`` bits.  Values restated from
#: ``touhou_rl/v400/labels/events.py`` so this contract has no runtime import of
#: a truth module.
ENGINE_BIT_BOMB_STARTED = 0x0001
ENGINE_BIT_PLAYER_HIT = 0x0002
ENGINE_BIT_PLAYER_DEATH_COMMITTED = 0x0004
ENGINE_BIT_STAGE_CLEAR = 0x0080  # rl_events build only; a level bit, not an edge
ENGINE_BIT_PAUSE_RECORDED = 0x0100  # replay pause word, not menu truth
ENGINE_BIT_PLAYER_DYING_STARTED = 0x0200
ENGINE_BIT_EFFECT_SPAWNED = 0x0400


# ---------------------------------------------------------------------------
# event vocabulary
# ---------------------------------------------------------------------------


class RewardEventType(str, Enum):
    """Every event the reward contract may emit.

    The first block is the scored vocabulary; the rest is diagnostic/label-only
    so that resource attribution and engine labels never inflate a denominator.
    """

    DEATH = "death"
    BOMB = "bomb"
    DEATH_BOMB = "death_bomb"
    STAGE_CLEAR_VISIBLE = "stage_clear_visible"
    GAME_OVER = "game_over"
    MENU_ENTER = "menu_enter"
    # -- diagnostic / resource accounting ---------------------------------
    LIFE_LOSS = "life_loss"
    STAGE_CLEAR_ENGINE = "stage_clear_engine"
    MENU_EXIT = "menu_exit"
    RESPAWN = "respawn"
    HIT_PENDING = "hit_pending"
    RESOURCE_RESET = "resource_reset"
    RESOURCE_EXTEND = "resource_extend"
    BOMB_STOCK_MOVE = "bomb_stock_move"
    RESTART = "restart"
    UNKNOWN_START = "unknown_start"
    UNKNOWN_END = "unknown_end"


#: Event classes that G410-3 scores (README WP06 items 6-7, PLAN §4.1).
SCORED_EVENT_CLASSES: tuple[str, ...] = (
    "death",
    "bomb",
    "stage_transition",
    "game_over",
    "menu",
)

#: Minimum scored positives/predictions per class (README).
MIN_SCORED_EVENTS = 400

#: Recommended per-class count so both confidence readings pass (PLAN §4.1).
RECOMMENDED_SCORED_EVENTS = 550


class EventRole(str, Enum):
    """How an event type participates in scoring."""

    SCORED = "scored"
    DIAGNOSTIC = "diagnostic"
    LABEL_ONLY = "label_only"


@dataclass(frozen=True)
class EventSpec:
    """Frozen definition of one event type."""

    event: RewardEventType
    anchor_kind: AnchorKind
    role: EventRole
    scored_class: str | None
    engine_bits: tuple[int, ...]
    primary_p95_max: int | None
    primary_max: int | None
    secondary_p95_max: int | None
    secondary_max: int | None
    description: str
    runtime_inputs: tuple[str, ...]

    def as_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.value,
            "anchor_kind": self.anchor_kind.value,
            "role": self.role.value,
            "scored_class": self.scored_class,
            "engine_bits": [f"0x{bit:04x}" for bit in self.engine_bits],
            "primary_p95_max": self.primary_p95_max,
            "primary_max": self.primary_max,
            "secondary_p95_max": self.secondary_p95_max,
            "secondary_max": self.secondary_max,
            "description": self.description,
            "runtime_inputs": list(self.runtime_inputs),
        }


_EVENT_SPEC_ROWS: tuple[EventSpec, ...] = (
    EventSpec(
        RewardEventType.DEATH,
        AnchorKind.VISIBLE,
        EventRole.SCORED,
        "death",
        (ENGINE_BIT_PLAYER_DEATH_COMMITTED,),
        VISIBLE_LATENCY_P95_MAX,
        None,
        ENGINE_LATENCY_P95_MAX,
        ENGINE_LATENCY_MAX,
        "Player death; anchor is the first frame a human can see the death "
        "(sprite vanish/dissolve or death effect), never the engine bit.",
        ("player local patch", "sprite-present/NCC/novelty", "HUD lives", "state history"),
    ),
    EventSpec(
        RewardEventType.BOMB,
        AnchorKind.VISIBLE,
        EventRole.SCORED,
        "bomb",
        (ENGINE_BIT_BOMB_STARTED,),
        10,
        None,
        0,
        None,
        "Bomb use; anchor is the first frame the bombs icon count decreases "
        "(proven same-frame with engine 0x1, 436/436 in the v4.0 corpus).",
        ("HUD bomb icons", "bomb activation effect"),
    ),
    EventSpec(
        RewardEventType.DEATH_BOMB,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        "bomb",
        (ENGINE_BIT_PLAYER_HIT, ENGINE_BIT_BOMB_STARTED),
        10,
        None,
        None,
        None,
        "Bomb consumed inside HIT_PENDING with no lives decrement within "
        "W_confirm; a bomb subtype, never a death.",
        ("HIT_PENDING", "HUD bomb icons", "HUD lives"),
    ),
    EventSpec(
        RewardEventType.STAGE_CLEAR_VISIBLE,
        AnchorKind.VISIBLE,
        EventRole.SCORED,
        "stage_transition",
        (ENGINE_BIT_STAGE_CLEAR,),
        10,
        None,
        None,
        None,
        "Stage-clear sequence first visible frame (boss death/white flash/"
        "panel/banner); the engine bit and stage index are separate labels.",
        ("play64 vgrad", "panel/banner templates", "HUD reset cues"),
    ),
    EventSpec(
        RewardEventType.GAME_OVER,
        AnchorKind.VISIBLE,
        EventRole.SCORED,
        "game_over",
        (),
        10,
        None,
        None,
        None,
        "Terminal game-over/continue/retry panel first visible frame; never "
        "the 60-static-frame rule (89-frame lag in the v4.0 corpus).",
        ("terminal panel template", "lives==0 history", "player absence"),
    ),
    EventSpec(
        RewardEventType.MENU_ENTER,
        AnchorKind.VISIBLE,
        EventRole.SCORED,
        "menu",
        (),
        10,
        None,
        None,
        None,
        "Non-terminal pause/title/options menu first visible frame; the retry "
        "panel belongs to GAME_OVER and is not counted here.",
        ("menu templates",),
    ),
    EventSpec(
        RewardEventType.LIFE_LOSS,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "HUD lives decreased and was attributed to a death; diagnostic "
        "confirmation of the death event, never a second death.",
        ("HUD lives",),
    ),
    EventSpec(
        RewardEventType.STAGE_CLEAR_ENGINE,
        AnchorKind.ENGINE,
        EventRole.LABEL_ONLY,
        None,
        (ENGINE_BIT_STAGE_CLEAR,),
        None,
        None,
        None,
        None,
        "Engine stage-clear bit rising edge (level bit, ~79 frames in the v4.0 "
        "capture, stage index 77 frames later); offline label only.",
        (),
    ),
    EventSpec(
        RewardEventType.MENU_EXIT,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "Menu closed or new game started; closes the menu interval.",
        ("menu templates",),
    ),
    EventSpec(
        RewardEventType.RESPAWN,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "Player sprite reappears at the bottom after a death; ends RESPAWN.",
        ("player local patch", "position tracker", "HUD lives"),
    ),
    EventSpec(
        RewardEventType.HIT_PENDING,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (ENGINE_BIT_PLAYER_HIT,),
        None,
        None,
        None,
        None,
        "Hit/blink/white-flash interval start; a state, not a death.",
        ("local patch time series",),
    ),
    EventSpec(
        RewardEventType.RESOURCE_RESET,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "Resource jump inside a stage-transition/restart window; attributed to "
        "reset and never to a death or a bomb.",
        ("HUD lives/bombs/score", "state machine reset window"),
    ),
    EventSpec(
        RewardEventType.RESOURCE_EXTEND,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "Lives increased outside a reset window (1UP extend).",
        ("HUD lives",),
    ),
    EventSpec(
        RewardEventType.BOMB_STOCK_MOVE,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "Bomb stock moved by death handling (death frame / dying); ambiguous "
        "with a bomb, so it is never counted as one.",
        ("HUD bomb icons", "death state"),
    ),
    EventSpec(
        RewardEventType.RESTART,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "Pixel-terminal-driven restart completed; restart cycle bookkeeping.",
        ("terminal panel", "new game cues"),
    ),
    EventSpec(
        RewardEventType.UNKNOWN_START,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "State became undecidable; intervals are reported, never zero-filled.",
        ("observation validity",),
    ),
    EventSpec(
        RewardEventType.UNKNOWN_END,
        AnchorKind.VISIBLE,
        EventRole.DIAGNOSTIC,
        None,
        (),
        None,
        None,
        None,
        None,
        "State became decidable again; the last state is restored, not guessed.",
        ("observation validity",),
    ),
)

#: Event type -> frozen specification.
EVENT_SPECS: Mapping[RewardEventType, EventSpec] = {spec.event: spec for spec in _EVENT_SPEC_ROWS}

#: Event type value -> event type, for string-keyed lookups in labels/JSON.
EVENT_VALUES: tuple[str, ...] = tuple(spec.event.value for spec in _EVENT_SPEC_ROWS)

#: Resource-change causes.  The vocabulary is closed so that a reset cannot be
#: quietly named a death (PLAN §2.5).
RESOURCE_CAUSES: tuple[str, ...] = (
    "death",
    "extend",
    "bomb",
    "bomb_pickup",
    "death_frame_stock_move",
    "reset",
    "score",
)


class EventContractError(ValueError):
    """Raised when the event contract is used inconsistently or fails closed."""


def event_spec(event: RewardEventType | str) -> EventSpec:
    """Look up an :class:`EventSpec` by enum or by its string value."""

    try:
        key = event if isinstance(event, RewardEventType) else RewardEventType(event)
    except ValueError as exc:
        raise EventContractError(f"unknown event type {event!r}") from exc
    return EVENT_SPECS[key]


def scored_events() -> tuple[EventSpec, ...]:
    """Every event spec that contributes to a scored G410-3 class."""

    return tuple(spec for spec in EVENT_SPECS.values() if spec.role is EventRole.SCORED)


def scored_event_counts(events: Iterable[RewardEventType | str]) -> dict[str, int]:
    """Count events by their *scored* class, ignoring diagnostics.

    ``death_bomb`` counts under ``bomb`` (it is a bomb subtype); engine-only and
    resource-accounting events never reach a G410-3 denominator.
    """

    counts = {name: 0 for name in SCORED_EVENT_CLASSES}
    for raw in events:
        spec = event_spec(raw)
        if spec.scored_class is None:
            continue
        counts[spec.scored_class] += 1
    return counts


# ---------------------------------------------------------------------------
# event records and offline truths
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EventRecord:
    """One emitted event: predicted time, evidence frame and confidence.

    ``predicted_frame`` is the confirmation/alarm frame the detector reports;
    ``evidence_frame`` is the anchor (first visible evidence) it was derived
    from.  ``visible_latency`` is therefore ``predicted - evidence`` and must be
    non-negative for a visible-anchored event.
    """

    event: RewardEventType
    predicted_frame: int
    evidence_frame: int
    anchor_kind: AnchorKind
    confidence: float
    evidence: str
    subtype: str | None = None
    offline_engine_frame: int | None = None
    trajectory_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.event, RewardEventType):
            try:
                object.__setattr__(self, "event", RewardEventType(self.event))
            except ValueError as exc:
                raise EventContractError(f"unknown event type {self.event!r}") from exc
        if not isinstance(self.anchor_kind, AnchorKind):
            try:
                object.__setattr__(self, "anchor_kind", AnchorKind(self.anchor_kind))
            except ValueError as exc:
                raise EventContractError(f"unknown anchor kind {self.anchor_kind!r}") from exc
        for name, value in (
            ("predicted_frame", self.predicted_frame),
            ("evidence_frame", self.evidence_frame),
        ):
            if not _is_int(value) or value < 0:
                raise EventContractError(f"{name} must be a non-negative int, got {value!r}")
        if self.offline_engine_frame is not None and (
            not _is_int(self.offline_engine_frame) or self.offline_engine_frame < 0
        ):
            raise EventContractError(
                f"offline_engine_frame must be None or a non-negative int, got "
                f"{self.offline_engine_frame!r}"
            )
        if isinstance(self.confidence, bool) or not isinstance(self.confidence, (int, float)):
            raise EventContractError(f"confidence must be numeric, got {self.confidence!r}")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise EventContractError(f"confidence must be in [0, 1], got {self.confidence!r}")
        spec = event_spec(self.event)
        if spec.anchor_kind is AnchorKind.VISIBLE and self.predicted_frame < self.evidence_frame:
            raise EventContractError(
                f"{self.event.value}: predicted_frame {self.predicted_frame} precedes "
                f"evidence_frame {self.evidence_frame}; a visible-anchored alarm cannot "
                "precede its own evidence"
            )
        if self.anchor_kind is AnchorKind.VISIBLE and self.evidence not in VISIBLE_EVIDENCE:
            raise EventContractError(f"unknown visible evidence {self.evidence!r}")
        if self.anchor_kind is AnchorKind.ENGINE and self.evidence not in ENGINE_EVIDENCE:
            raise EventContractError(f"unknown engine evidence {self.evidence!r}")

    @property
    def visible_latency(self) -> int:
        """``alarm - A`` for a visible-anchored event (signed)."""

        return self.predicted_frame - self.evidence_frame

    @property
    def engine_latency(self) -> int | None:
        """``alarm - engine`` when an offline engine frame was recorded."""

        if self.offline_engine_frame is None:
            return None
        return self.predicted_frame - self.offline_engine_frame

    def as_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.value,
            "scored_class": event_spec(self.event).scored_class,
            "role": event_spec(self.event).role.value,
            "predicted_frame": self.predicted_frame,
            "evidence_frame": self.evidence_frame,
            "anchor_kind": self.anchor_kind.value,
            "evidence": self.evidence,
            "subtype": self.subtype,
            "confidence": float(self.confidence),
            "visible_latency": self.visible_latency,
            "offline_engine_frame": self.offline_engine_frame,
            "engine_latency": self.engine_latency,
            "trajectory_id": self.trajectory_id,
        }


@dataclass(frozen=True)
class EventTruth:
    """An offline ground-truth event.

    ``anchor=None`` is only legal together with ``unobservable=True`` and a
    reason: an event that no human can see stays in the denominator as an
    ``unobservable`` row and is never turned into frame 0.
    """

    event: RewardEventType
    anchor: Anchor | None
    unobservable: bool = False
    unobservable_reason: str = ""
    trajectory_id: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.event, RewardEventType):
            try:
                object.__setattr__(self, "event", RewardEventType(self.event))
            except ValueError as exc:
                raise EventContractError(f"unknown event type {self.event!r}") from exc
        if self.anchor is None:
            if not self.unobservable:
                raise EventContractError(
                    f"{self.event.value}: a truth without an anchor must be marked "
                    "unobservable; never zero-fill the frame"
                )
            if not self.unobservable_reason:
                raise EventContractError(
                    f"{self.event.value}: an unobservable truth needs a reason"
                )
        else:
            if self.unobservable:
                raise EventContractError(
                    f"{self.event.value}: an anchored truth cannot also be unobservable"
                )
            if not isinstance(self.anchor, Anchor):
                raise EventContractError("anchor must be an Anchor instance")

    @property
    def frame(self) -> int | None:
        """The visible anchor frame, or ``None`` for an unobservable event."""

        return None if self.anchor is None else self.anchor.frame

    def as_dict(self) -> dict[str, Any]:
        return {
            "event": self.event.value,
            "anchor": None if self.anchor is None else self.anchor.as_dict(),
            "frame": self.frame,
            "unobservable": self.unobservable,
            "unobservable_reason": self.unobservable_reason,
            "trajectory_id": self.trajectory_id,
        }


def event_truth(
    event: RewardEventType | str,
    frame: int,
    *,
    evidence: str,
    trajectory_id: str = "",
    source: str = "annotation",
) -> EventTruth:
    """Build an observable truth with a visible anchor."""

    spec = event_spec(event)
    if spec.anchor_kind is AnchorKind.ENGINE:
        raise EventContractError(
            f"{spec.event.value} is an engine-only label; use engine_event_truth"
        )
    return EventTruth(
        event=spec.event,
        anchor=visible_anchor(frame, evidence, source=source),
        trajectory_id=trajectory_id,
    )


def engine_event_truth(
    event: RewardEventType | str,
    frame: int,
    *,
    evidence: str,
    trajectory_id: str = "",
) -> EventTruth:
    """Build a label-only truth anchored on an engine bit/index."""

    return EventTruth(
        event=event_spec(event).event,
        anchor=engine_anchor(frame, evidence),
        trajectory_id=trajectory_id,
    )


def unobservable_truth(
    event: RewardEventType | str, reason: str, *, trajectory_id: str = ""
) -> EventTruth:
    """Build an unobservable truth; it stays in the denominator."""

    if not reason:
        raise EventContractError("unobservable truth requires a reason")
    return EventTruth(
        event=event_spec(event).event,
        anchor=None,
        unobservable=True,
        unobservable_reason=reason,
        trajectory_id=trajectory_id,
    )


def resolve_death_anchor(evidence_frames: Mapping[str, int | None]) -> Anchor:
    """Choose the first visible death anchor from independently annotated cues.

    ``evidence_frames`` maps a death evidence class to the frame it was first
    seen at (or ``None`` when that cue is not visible).  The anchor is the
    earliest available frame; ties prefer the stronger class.  An empty or
    all-``None`` mapping fails closed instead of returning frame 0.
    """

    if not isinstance(evidence_frames, Mapping):
        raise EventContractError("evidence_frames must be a mapping")
    unknown = set(evidence_frames) - set(DEATH_EVIDENCE_CLASSES)
    if unknown:
        raise EventContractError(f"unknown death evidence classes: {sorted(unknown)}")
    best: tuple[int, int, str] | None = None
    for rank, evidence in enumerate(DEATH_EVIDENCE_CLASSES):
        frame = evidence_frames.get(evidence)
        if frame is None:
            continue
        if not _is_int(frame) or frame < 0:
            raise EventContractError(
                f"{evidence}: frame must be a non-negative int, got {frame!r}"
            )
        candidate = (frame, rank, evidence)
        if best is None or candidate < best:
            best = candidate
    if best is None:
        raise EventContractError(
            "no visible death evidence; use unobservable_truth instead of a zero frame"
        )
    return visible_anchor(best[0], best[2])


# ---------------------------------------------------------------------------
# engine flag helpers (offline label extraction only)
# ---------------------------------------------------------------------------


def rising_edges(flags: Sequence[int | None], bit: int) -> tuple[int, ...]:
    """Frame indices where ``bit`` goes 0 -> 1; ``None`` frames stay unknown.

    A level bit such as ``0x80`` therefore yields one edge, not one event per
    frame it stays set (WP06.0 audit L14).
    """

    if not _is_int(bit) or bit <= 0:
        raise EventContractError(f"bit must be a positive int, got {bit!r}")
    edges: list[int] = []
    previous = 0
    for index, raw in enumerate(flags):
        if raw is None:
            # An unknown word cannot prove an edge: keep the previous level and
            # do not emit, so an unknown frame never manufactures an event.
            continue
        if not _is_int(raw) or not 0 <= raw <= 0xFFFF:
            raise EventContractError(f"event flags must be in 0..0xFFFF, got {raw!r}")
        current = 1 if raw & bit else 0
        if current and not previous:
            edges.append(index)
        previous = current
    return tuple(edges)


def engine_event_frames(
    flags: Sequence[int | None], event: RewardEventType | str
) -> tuple[int, ...]:
    """Rising-edge frames of the engine bits that label ``event``.

    Engine bits are labels, not runtime inputs; this helper exists so offline
    labels can record ``engine_anchor`` next to ``visible_anchor``.
    """

    spec = event_spec(event)
    if not spec.engine_bits:
        raise EventContractError(f"{spec.event.value} has no engine bit")
    frames: set[int] = set()
    for bit in spec.engine_bits:
        frames.update(rising_edges(flags, bit))
    return tuple(sorted(frames))


# ---------------------------------------------------------------------------
# statistics: zero samples, Wilson lower bounds, count conventions
# ---------------------------------------------------------------------------

#: One-sided normal quantiles for the supported confidence readings.
Z_ONE_SIDED: Mapping[float, float] = {
    0.90: 1.2815515655446004,
    0.95: 1.959963984540054,
    0.99: 2.3263478740408408,
}

#: The two readings of ">=99%" the README/PLAN discuss.  Both are pre-registered
#: here; a report must name the one it used and may not switch after results.
CONFIDENCE_CONVENTIONS: tuple[dict[str, Any], ...] = (
    {
        "id": "readme_95_one_sided",
        "confidence": 0.95,
        "target": 0.99,
        "minimum_events": MIN_SCORED_EVENTS,
        "description": "README WP06 item 6: one-sided 95% Wilson lower bound >= 99%.",
    },
    {
        "id": "strict_99_confidence",
        "confidence": 0.99,
        "target": 0.99,
        "minimum_events": 536,
        "description": (
            "Stricter reading of the same sentence: 99%-confidence lower bound "
            ">= 99%; 400 zero-failure events are not enough."
        ),
    },
)


def _z_for(confidence: float) -> float:
    for level, z in Z_ONE_SIDED.items():
        if abs(confidence - level) < 1e-12:
            return z
    raise EventContractError(
        f"unsupported confidence {confidence!r}; supported: {sorted(Z_ONE_SIDED)}"
    )


def wilson_lower_bound(successes: int, n: int, *, confidence: float = 0.95) -> float:
    """One-sided Wilson lower bound of ``successes/n``.

    ``n == 0`` raises instead of returning 0% or 100%: an empty sample is not
    evidence of anything (PLAN §4.1, "零样本 = 不可测").
    """

    z = _z_for(confidence)
    if not _is_int(successes) or not _is_int(n):
        raise EventContractError("successes and n must be ints")
    if n < 0:
        raise EventContractError(f"n must be non-negative, got {n}")
    if n == 0:
        raise EventContractError("zero samples: no lower bound exists, do not report 0%/100%")
    if not 0 <= successes <= n:
        raise EventContractError(f"successes must be in 0..n, got {successes}/{n}")
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return max(0.0, (centre - margin) / denominator)


def _wilson_upper_bound(successes: int, n: int, *, confidence: float = 0.95) -> float:
    z = _z_for(confidence)
    if not _is_int(successes) or not _is_int(n):
        raise EventContractError("successes and n must be ints")
    if n <= 0:
        raise EventContractError("zero samples: no interval exists")
    if not 0 <= successes <= n:
        raise EventContractError(f"successes must be in 0..n, got {successes}/{n}")
    p = successes / n
    z2 = z * z
    denominator = 1.0 + z2 / n
    centre = p + z2 / (2.0 * n)
    margin = z * math.sqrt(p * (1.0 - p) / n + z2 / (4.0 * n * n))
    return min(1.0, (centre + margin) / denominator)


def required_zero_failure_n(target: float = 0.99, *, confidence: float = 0.95) -> int:
    """Smallest ``n`` whose zero-failure lower bound reaches ``target``.

    With ``successes == n`` the bound collapses to ``n / (n + z^2)``, so
    ``n >= target * z^2 / (1 - target)``; 381 events are needed for the 95%
    reading and 536 for the 99%-confidence reading.
    """

    if not 0.0 < target < 1.0:
        raise EventContractError(f"target must be in (0, 1), got {target!r}")
    z = _z_for(confidence)
    needed = target * z * z / (1.0 - target)
    n = max(1, math.ceil(needed))
    while wilson_lower_bound(n, n, confidence=confidence) < target:
        n += 1
    while n > 1 and wilson_lower_bound(n - 1, n - 1, confidence=confidence) >= target:
        n -= 1
    return n


def proportion(
    successes: int, n: int, *, confidence: float = 0.95
) -> dict[str, Any]:
    """A rate with its lower bound, explicit about zero samples.

    Returns ``status="zero_samples"`` and ``lower_bound=None`` for ``n == 0``;
    no caller can mistake that for 0%.
    """

    z = _z_for(confidence)
    if not _is_int(successes) or not _is_int(n) or n < 0 or successes < 0:
        raise EventContractError("successes/n must be non-negative ints")
    if successes > n:
        raise EventContractError(f"successes must be <= n, got {successes}/{n}")
    if n == 0:
        return {
            "n": 0,
            "successes": 0,
            "ratio": None,
            "lower_bound": None,
            "upper_bound": None,
            "confidence": confidence,
            "z": z,
            "status": "zero_samples",
        }
    return {
        "n": n,
        "successes": successes,
        "ratio": successes / n,
        "lower_bound": wilson_lower_bound(successes, n, confidence=confidence),
        "upper_bound": _wilson_upper_bound(successes, n, confidence=confidence),
        "confidence": confidence,
        "z": z,
        "status": "ok",
    }


def event_count_requirements() -> dict[str, Any]:
    """Freeze the 400/550 discussion as machine-readable fields.

    Both readings are pre-registered; the minimum is 400 (README), the strict
    zero-failure requirement is 536, and 550 is recommended so neither reading
    is a judgment call after the fact.
    """

    conventions: list[dict[str, Any]] = []
    for row in CONFIDENCE_CONVENTIONS:
        confidence = float(row["confidence"])
        conventions.append(
            {
                **row,
                "z": _z_for(confidence),
                "zero_failure_n": required_zero_failure_n(float(row["target"]), confidence=confidence),
            }
        )
    return {
        "schema": SCHEMA,
        "scored_classes": list(SCORED_EVENT_CLASSES),
        "minimum_events_per_class": MIN_SCORED_EVENTS,
        "recommended_events_per_class": RECOMMENDED_SCORED_EVENTS,
        "confidence_conventions": conventions,
        "note": (
            "400 zero-failure events clear the README one-sided 95% reading "
            "(LB 99.049%) but fail the 99%-confidence reading (LB 98.665%, "
            "n>=536 required); 550 is the recommendation."
        ),
    }


def event_count_report(
    counts: Mapping[str, int],
    *,
    minimum: int = MIN_SCORED_EVENTS,
    recommended: int = RECOMMENDED_SCORED_EVENTS,
) -> dict[str, Any]:
    """Per-class readiness against both pre-registered count readings.

    This is contract arithmetic, not a detector result: an empty class is
    ``zero_samples`` and can never be reported as a pass.
    """

    if not isinstance(counts, Mapping):
        raise EventContractError("counts must be a mapping of scored class -> int")
    unknown = set(counts) - set(SCORED_EVENT_CLASSES)
    if unknown:
        raise EventContractError(f"unknown scored classes: {sorted(unknown)}")
    minimum = int(minimum)
    recommended = int(recommended)
    if minimum <= 0 or recommended < minimum:
        raise EventContractError("minimum/recommended must be positive and ordered")
    readme_n = required_zero_failure_n(0.99, confidence=0.95)
    strict_n = required_zero_failure_n(0.99, confidence=0.99)
    per_class: dict[str, Any] = {}
    for name in SCORED_EVENT_CLASSES:
        n = counts.get(name, 0)
        if not _is_int(n) or n < 0:
            raise EventContractError(f"{name}: count must be a non-negative int, got {n!r}")
        if n == 0:
            status = "zero_samples"
        elif n < minimum:
            status = "below_minimum"
        elif n < strict_n:
            status = "meets_95_reading_only"
        elif n < recommended:
            status = "meets_both_readings"
        else:
            status = "meets_recommendation"
        per_class[name] = {
            "n": n,
            "minimum_required": minimum,
            "recommended": recommended,
            "readme_95_required_n": readme_n,
            "strict_99_required_n": strict_n,
            "meets_minimum": n >= minimum,
            "meets_readme_95": n >= max(minimum, readme_n),
            "meets_strict_99": n >= max(minimum, strict_n),
            "meets_recommendation": n >= recommended,
            "status": status,
        }
    zero = [name for name, row in per_class.items() if row["n"] == 0]
    return {
        "schema": SCHEMA,
        "per_class": per_class,
        "zero_sample_classes": zero,
        "ok_readme_95": all(row["meets_readme_95"] for row in per_class.values()),
        "ok_strict_99": all(row["meets_strict_99"] for row in per_class.values()),
        "ok_recommended": all(row["meets_recommendation"] for row in per_class.values()),
        "predictions_minimum": minimum,
        "note": (
            "counts only; a G410-3 verdict additionally needs the per-class "
            "recall/precision lower bounds, latency gates and clustered intervals"
        ),
    }


# ---------------------------------------------------------------------------
# latency and one-to-one event matching (contract math only)
# ---------------------------------------------------------------------------


def latency_summary(values: Sequence[int]) -> dict[str, Any]:
    """median / nearest-rank P95 / max with ``n``; empty input stays explicit."""

    data = [_require_int_frame(value) for value in values]
    n = len(data)
    if n == 0:
        return {"n": 0, "median": None, "p95": None, "max": None, "min": None, "status": "zero_samples"}
    ordered = sorted(data)
    index = max(0, math.ceil(0.95 * n) - 1)
    return {
        "n": n,
        "median": ordered[(n - 1) // 2] if n % 2 else (ordered[n // 2 - 1] + ordered[n // 2]) / 2,
        "p95": ordered[index],
        "max": ordered[-1],
        "min": ordered[0],
        "status": "ok",
    }


def latency_gate(
    values: Sequence[int], *, p95_max: int, max_allowed: int | None = None
) -> dict[str, Any]:
    """Apply a delay gate; zero samples never pass."""

    if not _is_int(p95_max) or p95_max < 0:
        raise EventContractError("p95_max must be a non-negative int")
    summary = latency_summary(values)
    if summary["status"] == "zero_samples":
        return {**summary, "p95_max": p95_max, "max_allowed": max_allowed, "pass": False,
                "reason": "zero_samples"}
    passed = bool(summary["p95"] <= p95_max)
    reasons: list[str] = []
    if not passed:
        reasons.append("p95")
    if max_allowed is not None and summary["max"] > max_allowed:
        passed = False
        reasons.append("max")
    return {
        **summary,
        "p95_max": p95_max,
        "max_allowed": max_allowed,
        "pass": passed,
        "reason": "" if passed else "+".join(reasons),
    }


@dataclass(frozen=True)
class MatchResult:
    """One-to-one greedy match of predictions to visible anchors."""

    matches: tuple[tuple[int, int], ...]
    misses: tuple[int, ...]
    false_positives: tuple[int, ...]
    window: tuple[int, int]

    @property
    def n_truth(self) -> int:
        return len(self.matches) + len(self.misses)

    @property
    def n_predictions(self) -> int:
        return len(self.matches) + len(self.false_positives)

    @property
    def latencies(self) -> tuple[int, ...]:
        return tuple(predicted - anchor for anchor, predicted in self.matches)

    def as_dict(self) -> dict[str, Any]:
        return {
            "matches": [list(pair) for pair in self.matches],
            "misses": list(self.misses),
            "false_positives": list(self.false_positives),
            "n_truth": self.n_truth,
            "n_predictions": self.n_predictions,
            "window": list(self.window),
            "latency": latency_summary(self.latencies),
            "recall": proportion(len(self.matches), self.n_truth),
            "precision": proportion(len(self.matches), self.n_predictions),
        }


def match_events(
    truth_frames: Sequence[int],
    predicted_frames: Sequence[int],
    *,
    window: tuple[int, int] = G410_3_MATCH_WINDOW,
) -> MatchResult:
    """Greedy one-to-one matching inside ``[anchor + before, anchor + after]``.

    The default window is ``(0, 10)``: a prediction before the visible anchor is
    a false positive, never an early hit.  Each prediction matches at most one
    truth, and each truth matches at most one prediction.
    """

    if not isinstance(window, tuple) or len(window) != 2:
        raise EventContractError("window must be a (before, after) tuple")
    before, after = window
    if not _is_int(before) or not _is_int(after) or before < 0 or after < 0:
        raise EventContractError(f"window offsets must be non-negative ints, got {window!r}")
    anchors = sorted(_require_int_frame(value) for value in truth_frames)
    predictions = sorted(_require_int_frame(value) for value in predicted_frames)
    matches: list[tuple[int, int]] = []
    misses: list[int] = []
    false_positives: list[int] = []
    pointer = 0
    for anchor in anchors:
        low = anchor + before
        high = anchor + after
        while pointer < len(predictions) and predictions[pointer] < low:
            false_positives.append(predictions[pointer])
            pointer += 1
        if pointer < len(predictions) and predictions[pointer] <= high:
            matches.append((anchor, predictions[pointer]))
            pointer += 1
        else:
            misses.append(anchor)
    while pointer < len(predictions):
        false_positives.append(predictions[pointer])
        pointer += 1
    return MatchResult(
        matches=tuple(matches),
        misses=tuple(misses),
        false_positives=tuple(false_positives),
        window=(before, after),
    )


# ---------------------------------------------------------------------------
# contract tables (consumed by the package-level contract builder)
# ---------------------------------------------------------------------------


def events_contract() -> dict[str, Any]:
    """Machine-readable event/anchor/count contract for ``contract.json``."""

    return {
        "schema": SCHEMA,
        "event_specs": [spec.as_dict() for spec in EVENT_SPECS.values()],
        "scored_classes": list(SCORED_EVENT_CLASSES),
        "death_evidence_classes": list(DEATH_EVIDENCE_CLASSES),
        "visible_evidence": list(VISIBLE_EVIDENCE),
        "engine_evidence": list(ENGINE_EVIDENCE),
        "engine_bits": {
            "bomb_started": "0x0001",
            "player_hit": "0x0002",
            "player_death_committed": "0x0004",
            "stage_clear": "0x0080",
            "pause_recorded": "0x0100",
            "player_dying_started": "0x0200",
            "effect_spawned": "0x0400",
        },
        "anchors": {
            "visible": "first frame a human can see the event; annotated blind and frozen",
            "engine": "engine bit/index; offline labels only, never a runtime input",
            "rule": "the two clocks are never merged; A is the primary G410-3 anchor",
        },
        "latency": {
            "visible_p95_max": VISIBLE_LATENCY_P95_MAX,
            "engine_p95_max": ENGINE_LATENCY_P95_MAX,
            "engine_max": ENGINE_LATENCY_MAX,
            "match_window": list(G410_3_MATCH_WINDOW),
            "before": 0,
            "method": "nearest-rank ceil(0.95*n)-1; median/max/n reported; n=0 fails",
            "confirmation_frames": "counted inside the latency, never subtracted",
        },
        "counts": event_count_requirements(),
        "resource_causes": list(RESOURCE_CAUSES),
        "failure_modes": [
            "prediction earlier than the visible anchor -> false positive",
            "reset labelled as death -> rejected",
            "death-frame bomb stock move labelled as bomb -> rejected",
            "zero samples -> no pass, no 0%/100%",
            "engine truth used at runtime -> forbidden",
        ],
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_int_frame(value: Any) -> int:
    if not _is_int(value) or value < 0:
        raise EventContractError(f"frame must be a non-negative int, got {value!r}")
    return int(value)
