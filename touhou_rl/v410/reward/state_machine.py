"""v4.1.0 WP06.1 seven-state reward state machine (offline, streaming).

The machine consumes **per-frame observations only**.  Every signal is either a
pixel-visible cue or a HUD reading derived from pixels; engine truth may be
attached as an explicitly offline oracle and is then used *only* to annotate
events with an engine frame, never to decide a transition or to rescue a state.
Without ``allow_engine_oracle=True`` an observation that carries an engine block
fails closed (:class:`EngineOracleForbidden`).

States (frozen by WP06.0 ``PLAN.md`` §2.1)::

    ALIVE, HIT_PENDING, RESPAWN, STAGE_TRANSITION, GAME_OVER, MENU, UNKNOWN

``RESPAWN`` owns a private ``dying`` subphase (sprite absent/dissolving, waiting
for the reappearance); it is not a public state.  ``UNKNOWN`` is entered only
when the state itself is undecidable; an unreadable HUD next to a visible player
keeps the state and sets ``hud_unknown``.  No field is ever zero-filled: an
unknown reading is dropped from the baseline, and when it becomes readable again
the baseline is re-acquired **without** emitting a resource change.

Resource changes are attributed (:class:`ResourceChange`) instead of being
treated as raw signs: a lives drop is a death, a lives rise is an extend *or* a
reset, a bombs drop inside ``RESPAWN`` is the death-frame stock move and never a
bomb, and every resource jump inside a stage-transition/restart window is
``cause="reset"`` -- a reset is never a death.

The transition table (:data:`TRANSITIONS`) is data, not comments: a transition
that is not listed raises :class:`IllegalTransition`.  Nothing here launches the
game, collects data or trains; WP06.1 does not implement a detector.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Iterable

from .events import (
    DEATH_EVIDENCE_CLASSES,
    EVIDENCE_CONFIDENCE,
    ENGINE_BIT_BOMB_STARTED,
    ENGINE_BIT_PLAYER_DEATH_COMMITTED,
    ENGINE_BIT_PLAYER_DYING_STARTED,
    ENGINE_BIT_PLAYER_HIT,
    ENGINE_BIT_STAGE_CLEAR,
    RESOURCE_CAUSES,
    AnchorKind,
    EventContractError,
    EventRecord,
    RewardEventType,
)

#: Machine-readable schema of :func:`state_machine_contract`.
SCHEMA = "v410-wp06-state-machine/1"

#: Version string frozen into labels and the confirmation seal.
VERSION = "wp06.1-state-machine/1"


class RewardState(str, Enum):
    """The seven public states.  Insertion order is the contract order."""

    ALIVE = "ALIVE"
    HIT_PENDING = "HIT_PENDING"
    RESPAWN = "RESPAWN"
    STAGE_TRANSITION = "STAGE_TRANSITION"
    GAME_OVER = "GAME_OVER"
    MENU = "MENU"
    UNKNOWN = "UNKNOWN"


#: The seven states in contract order.
STATE_ORDER: tuple[str, ...] = tuple(state.value for state in RewardState)

#: Evidence priority when several cues are visible on the same frame.
STATE_PRIORITY: tuple[str, ...] = (
    "UNKNOWN",
    "GAME_OVER",
    "MENU",
    "STAGE_TRANSITION",
    "RESPAWN",
    "HIT_PENDING",
    "ALIVE",
)

#: Menu kinds.  ``retry``/``continue`` panels are GAME_OVER, not MENU, so they
#: never inflate the menu denominator (PLAN §2.1).
MENU_KINDS: tuple[str, ...] = ("pause", "title", "options", "retry")


class ObservationError(ValueError):
    """An observation is malformed; the caller must fix the capture."""


class FrameSequenceError(RuntimeError):
    """Frames are not strictly increasing (or not contiguous) in a stream."""


class EngineOracleForbidden(RuntimeError):
    """Engine truth was passed to a runtime machine that forbids it."""


class IllegalTransition(RuntimeError):
    """A transition that is not in the frozen table was attempted."""


# ---------------------------------------------------------------------------
# observations
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EngineObservation:
    """Offline engine oracle block.

    Only ``frame_event_flags``/``stage_index``/``game_over_flag`` are used, and
    only to annotate emitted events or to emit label-only engine events.  This
    object is rejected unless the machine was built with
    ``allow_engine_oracle=True``.
    """

    frame_event_flags: int | None = None
    stage_index: int | None = None
    game_over_flag: bool | None = None
    lives: int | None = None
    bombs: int | None = None

    def __post_init__(self) -> None:
        if self.frame_event_flags is not None:
            _require_int_in_range(self.frame_event_flags, 0, 0xFFFF, "frame_event_flags")
        if self.stage_index is not None:
            _require_int_in_range(self.stage_index, 0, 0x10, "stage_index")
        if self.game_over_flag is not None and not isinstance(self.game_over_flag, bool):
            raise ObservationError("game_over_flag must be bool or None")
        if self.lives is not None:
            _require_int_in_range(self.lives, 0, 6, "engine lives")
        if self.bombs is not None:
            _require_int_in_range(self.bombs, 0, 8, "engine bombs")

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame_event_flags": self.frame_event_flags,
            "stage_index": self.stage_index,
            "game_over_flag": self.game_over_flag,
            "lives": self.lives,
            "bombs": self.bombs,
        }


@dataclass(frozen=True)
class Observation:
    """One frame of pixel-derived evidence.

    ``None`` always means *unknown*, never 0/False.  The state machine never
    substitutes a value for ``None``; see the module docstring.
    """

    frame: int

    # -- pixel-visible cues -------------------------------------------------
    player_visible: bool | None = None
    player_stable: bool | None = None
    player_at_bottom: bool | None = None
    death_visible: bool | None = None
    death_evidence: str | None = None
    death_confidence: float | None = None
    hit_visible: bool | None = None
    stage_visible: bool | None = None
    game_over_visible: bool | None = None
    menu_visible: bool | None = None
    menu_kind: str | None = None

    # -- HUD readings (pixel-derived) --------------------------------------
    lives: int | None = None
    bombs: int | None = None
    score: int | None = None
    score_settled: bool | None = None

    # -- validity and the offline-only oracle ------------------------------
    observation_valid: bool | None = None
    invalid_reason: str | None = None
    engine: EngineObservation | None = None

    def __post_init__(self) -> None:
        _require_int_in_range(self.frame, 0, 2**62, "frame")
        for name in (
            "player_visible",
            "player_stable",
            "player_at_bottom",
            "death_visible",
            "hit_visible",
            "stage_visible",
            "game_over_visible",
            "menu_visible",
            "observation_valid",
            "score_settled",
        ):
            value = getattr(self, name)
            if value is not None and not isinstance(value, bool):
                raise ObservationError(f"{name} must be bool or None, got {value!r}")
        if self.lives is not None:
            _require_int_in_range(self.lives, 0, 6, "lives")
        if self.bombs is not None:
            _require_int_in_range(self.bombs, 0, 8, "bombs")
        if self.score is not None:
            _require_int_in_range(self.score, 0, 10**12, "score")
        if self.death_evidence is not None and self.death_evidence not in DEATH_EVIDENCE_CLASSES:
            raise ObservationError(
                f"unknown death_evidence {self.death_evidence!r}; "
                f"expected one of {list(DEATH_EVIDENCE_CLASSES)}"
            )
        if self.death_visible is True and self.death_evidence is None:
            raise ObservationError(
                "death_visible=True requires an annotated death_evidence class; "
                "a death without an evidence class cannot be scored"
            )
        if self.death_confidence is not None:
            if isinstance(self.death_confidence, bool) or not isinstance(
                self.death_confidence, (int, float)
            ):
                raise ObservationError("death_confidence must be numeric or None")
            if not 0.0 <= float(self.death_confidence) <= 1.0:
                raise ObservationError("death_confidence must be in [0, 1]")
        if self.menu_kind is not None and self.menu_kind not in MENU_KINDS:
            raise ObservationError(f"unknown menu_kind {self.menu_kind!r}")
        if self.engine is not None and not isinstance(self.engine, EngineObservation):
            raise ObservationError("engine must be an EngineObservation or None")
        if self.invalid_reason is not None and not isinstance(self.invalid_reason, str):
            raise ObservationError("invalid_reason must be a string or None")

    # -- derived properties -------------------------------------------------
    @property
    def has_signal(self) -> bool:
        """True when at least one cue or reading is known on this frame."""

        flags = (
            self.player_visible,
            self.player_stable,
            self.player_at_bottom,
            self.death_visible,
            self.hit_visible,
            self.stage_visible,
            self.game_over_visible,
            self.menu_visible,
        )
        if any(value is not None for value in flags):
            return True
        return any(value is not None for value in (self.lives, self.bombs, self.score))

    @property
    def hud_unknown(self) -> bool:
        """True when a resource reading is unknown but the state is not.

        Any of lives/bombs/score being ``None`` sets this flag: the reading is
        unknown, and marking it is the opposite of zero-filling it.
        """

        return self.lives is None or self.bombs is None or self.score is None

    def validity(self) -> tuple[bool, str | None]:
        """``(valid, reason)``; only used to decide UNKNOWN, never to fill data."""

        if self.observation_valid is False:
            return False, self.invalid_reason or "observation_invalid"
        if self.observation_valid is True:
            return True, None
        if not self.has_signal:
            return False, "no_observation_signal"
        return True, None


def _require_int_in_range(value: Any, low: int, high: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ObservationError(f"{name} must be an int, got {value!r}")
    if not low <= value <= high:
        raise ObservationError(f"{name} must be in [{low}, {high}], got {value}")
    return value


# ---------------------------------------------------------------------------
# configuration (placeholder windows are marked as such)
# ---------------------------------------------------------------------------

#: Window constants that WP06.0 explicitly left as placeholders; they must be
#: measured on dev data before any G410-3 claim (PLAN §2.2).
PLACEHOLDER_CONFIG_FIELDS: tuple[str, ...] = ("w_hit", "w_confirm")


@dataclass(frozen=True)
class StateMachineConfig:
    """Tunable window lengths.  Defaults are placeholders, not gate constants."""

    w_hit: int = 12
    w_confirm: int = 35
    respawn_stable_frames: int = 6
    respawn_timeout_frames: int = 240
    stage_end_confirm_frames: int = 5
    menu_clear_frames: int = 2
    alive_stable_frames: int = 3
    reset_window_frames: int = 30
    death_confirm_frames: int = 0
    strict_frame_continuity: bool = True

    def __post_init__(self) -> None:
        for name in (
            "w_hit",
            "w_confirm",
            "respawn_stable_frames",
            "respawn_timeout_frames",
            "stage_end_confirm_frames",
            "menu_clear_frames",
            "alive_stable_frames",
            "reset_window_frames",
        ):
            _require_int_in_range(getattr(self, name), 1, 10**6, name)
        _require_int_in_range(self.death_confirm_frames, 0, 10**6, "death_confirm_frames")
        if self.w_hit >= self.respawn_timeout_frames:
            raise ObservationError("w_hit must be shorter than respawn_timeout_frames")
        if not isinstance(self.strict_frame_continuity, bool):
            raise ObservationError("strict_frame_continuity must be bool")

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "w_hit": self.w_hit,
            "w_confirm": self.w_confirm,
            "respawn_stable_frames": self.respawn_stable_frames,
            "respawn_timeout_frames": self.respawn_timeout_frames,
            "stage_end_confirm_frames": self.stage_end_confirm_frames,
            "menu_clear_frames": self.menu_clear_frames,
            "alive_stable_frames": self.alive_stable_frames,
            "reset_window_frames": self.reset_window_frames,
            "death_confirm_frames": self.death_confirm_frames,
            "strict_frame_continuity": self.strict_frame_continuity,
            "placeholder_fields": list(PLACEHOLDER_CONFIG_FIELDS),
            "frozen": False,
            "note": "defaults are WP06.0 placeholders; freeze them on dev data before any gate",
        }
        return payload


# ---------------------------------------------------------------------------
# resource attribution
# ---------------------------------------------------------------------------

RESOURCE_FIELDS: tuple[str, ...] = ("lives", "bombs", "score")


@dataclass(frozen=True)
class ResourceChange:
    """One attributed resource change; ``cause`` is a closed vocabulary."""

    frame: int
    field: str
    previous: int
    current: int
    cause: str
    event: RewardEventType | None = None
    note: str = ""

    def __post_init__(self) -> None:
        _require_int_in_range(self.frame, 0, 2**62, "frame")
        if self.field not in RESOURCE_FIELDS:
            raise EventContractError(f"unknown resource field {self.field!r}")
        if isinstance(self.previous, bool) or not isinstance(self.previous, int):
            raise EventContractError("previous must be an int")
        if isinstance(self.current, bool) or not isinstance(self.current, int):
            raise EventContractError("current must be an int")
        if self.cause not in RESOURCE_CAUSES:
            raise EventContractError(
                f"unknown resource cause {self.cause!r}; expected one of {list(RESOURCE_CAUSES)}"
            )
        if self.event is not None and not isinstance(self.event, RewardEventType):
            try:
                object.__setattr__(self, "event", RewardEventType(self.event))
            except ValueError as exc:
                raise EventContractError(f"unknown event type {self.event!r}") from exc

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "field": self.field,
            "previous": self.previous,
            "current": self.current,
            "cause": self.cause,
            "event": None if self.event is None else self.event.value,
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# frozen transition table
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StateTransition:
    """One allowed transition.

    ``from_state=None`` means "from any state"; ``to_state=None`` means "back to
    the state held before UNKNOWN".
    """

    from_state: RewardState | None
    to_state: RewardState | None
    trigger: str
    emits: tuple[str, ...]
    note: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "from": None if self.from_state is None else self.from_state.value,
            "to": None if self.to_state is None else self.to_state.value,
            "trigger": self.trigger,
            "emits": list(self.emits),
            "note": self.note,
        }


TRANSITIONS: tuple[StateTransition, ...] = (
    StateTransition(
        RewardState.ALIVE,
        RewardState.HIT_PENDING,
        "hit_visible",
        ("hit_pending",),
        "A hit/blink is a state, never a death and never a life loss.",
    ),
    StateTransition(
        RewardState.HIT_PENDING,
        RewardState.ALIVE,
        "w_hit_expired",
        (),
        "No death and no bomb inside the pending window: the hit was survived.",
    ),
    StateTransition(
        RewardState.HIT_PENDING,
        RewardState.ALIVE,
        "bomb_confirmed_no_life_loss",
        ("bomb", "death_bomb"),
        "Death-bomb: a bomb is consumed inside HIT_PENDING and lives do not drop.",
    ),
    StateTransition(
        RewardState.HIT_PENDING,
        RewardState.RESPAWN,
        "death_visible",
        ("death",),
        "A death inside the pending window is still exactly one death.",
    ),
    StateTransition(
        RewardState.HIT_PENDING,
        RewardState.GAME_OVER,
        "terminal_panel_visible",
        ("death", "game_over"),
        "Last-life death inside the pending window plus the terminal panel.",
    ),
    StateTransition(
        RewardState.RESPAWN,
        RewardState.ALIVE,
        "respawn_stable",
        ("respawn",),
        "Player reappears at the bottom and stays visible for K frames.",
    ),
    StateTransition(
        RewardState.RESPAWN,
        RewardState.GAME_OVER,
        "terminal_panel_or_last_life_timeout",
        ("game_over",),
        "Terminal panel visible, or no respawn within T_terminal after a last-life death.",
    ),
    StateTransition(
        RewardState.RESPAWN,
        RewardState.MENU,
        "menu_visible",
        ("menu_enter",),
        "A non-terminal menu appears while dying.",
    ),
    StateTransition(
        RewardState.ALIVE,
        RewardState.RESPAWN,
        "death_visible_or_life_loss",
        ("death", "life_loss"),
        "Death from visible evidence or from an attributed lives drop.",
    ),
    StateTransition(
        RewardState.ALIVE,
        RewardState.GAME_OVER,
        "terminal_panel_visible",
        ("death", "game_over"),
        "Last-life death plus terminal panel; both events are scored separately.",
    ),
    StateTransition(
        RewardState.ALIVE,
        RewardState.STAGE_TRANSITION,
        "stage_visible",
        ("stage_clear_visible",),
        "Pixel-visible stage-clear onset; the engine bit/index are separate labels.",
    ),
    StateTransition(
        RewardState.STAGE_TRANSITION,
        RewardState.ALIVE,
        "new_stage_stable",
        (),
        "New stage is stable; the reset window opens so resource jumps are cause=reset.",
    ),
    StateTransition(
        RewardState.STAGE_TRANSITION,
        RewardState.MENU,
        "menu_visible",
        ("menu_enter",),
        "Pause/title menu during the stage transition.",
    ),
    StateTransition(
        RewardState.STAGE_TRANSITION,
        RewardState.RESPAWN,
        "death_visible",
        ("death",),
        "A death during the stage sequence stays in the death denominator.",
    ),
    StateTransition(
        RewardState.STAGE_TRANSITION,
        RewardState.GAME_OVER,
        "terminal_panel_visible",
        ("death", "game_over"),
        "Last-life death during the stage sequence.",
    ),
    StateTransition(
        RewardState.ALIVE,
        RewardState.MENU,
        "menu_visible",
        ("menu_enter",),
        "Pause/title/options menu; the retry panel is GAME_OVER instead.",
    ),
    StateTransition(
        RewardState.MENU,
        RewardState.ALIVE,
        "menu_closed",
        ("menu_exit",),
        "Menu closed or a new game started; a new game resets the resource baseline.",
    ),
    StateTransition(
        RewardState.MENU,
        RewardState.STAGE_TRANSITION,
        "menu_closed_into_stage_transition",
        ("menu_exit",),
        "Pause closed while the stage sequence was running.",
    ),
    StateTransition(
        RewardState.MENU,
        RewardState.GAME_OVER,
        "menu_closed_into_terminal_panel",
        ("menu_exit",),
        "Title menu closed back onto the terminal panel; the panel stays GAME_OVER.",
    ),
    StateTransition(
        RewardState.MENU,
        RewardState.RESPAWN,
        "death_visible",
        ("death",),
        "A death during a menu interval stays in the death denominator.",
    ),
    StateTransition(
        RewardState.MENU,
        RewardState.GAME_OVER,
        "terminal_panel_visible",
        ("death", "game_over"),
        "Last-life death during a menu interval.",
    ),
    StateTransition(
        RewardState.GAME_OVER,
        RewardState.ALIVE,
        "restart_detected",
        ("restart",),
        "Pixel-terminal-driven restart; logged for the 100-cycle restart gate.",
    ),
    StateTransition(
        RewardState.GAME_OVER,
        RewardState.MENU,
        "title_menu_visible",
        ("menu_enter",),
        "Back to the title/options menu after the terminal panel.",
    ),
    StateTransition(
        None,
        RewardState.UNKNOWN,
        "state_undecidable",
        ("unknown_start",),
        "Both HUD and player cues invalid; hold the last state without zero-filling.",
    ),
    StateTransition(
        RewardState.UNKNOWN,
        None,
        "observations_recovered",
        ("unknown_end",),
        "Restore the last state; events during UNKNOWN stay in the denominator as unobservable.",
    ),
)


def transition_for(
    from_state: RewardState, to_state: RewardState
) -> StateTransition | None:
    """The table row that authorises ``from -> to``, or ``None``."""

    fallback: StateTransition | None = None
    for row in TRANSITIONS:
        if row.to_state is not None and row.to_state is not to_state:
            continue
        if row.to_state is None and to_state is RewardState.UNKNOWN:
            continue
        if row.from_state is None:
            fallback = fallback or row
            continue
        if row.from_state is from_state:
            return row
    return fallback


def transition_allowed(from_state: RewardState, to_state: RewardState) -> bool:
    """Whether ``from -> to`` is in the frozen table."""

    return transition_for(from_state, to_state) is not None


# ---------------------------------------------------------------------------
# step result
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StepResult:
    """What one frame produced: state, events, attribution and validity."""

    frame: int
    previous_state: RewardState
    state: RewardState
    events: tuple[EventRecord, ...]
    resource_changes: tuple[ResourceChange, ...]
    hud_unknown: bool
    observation_valid: bool
    unknown_reason: str | None
    subphase: str | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "frame": self.frame,
            "previous_state": self.previous_state.value,
            "state": self.state.value,
            "events": [event.as_dict() for event in self.events],
            "resource_changes": [change.as_dict() for change in self.resource_changes],
            "hud_unknown": self.hud_unknown,
            "observation_valid": self.observation_valid,
            "unknown_reason": self.unknown_reason,
            "subphase": self.subphase,
        }


# ---------------------------------------------------------------------------
# the machine
# ---------------------------------------------------------------------------


class RewardStateMachine:
    """Streaming seven-state machine over per-frame pixel observations."""

    def __init__(
        self,
        config: StateMachineConfig | None = None,
        *,
        allow_engine_oracle: bool = False,
    ) -> None:
        self.config = config or StateMachineConfig()
        if not isinstance(self.config, StateMachineConfig):
            raise ObservationError("config must be a StateMachineConfig")
        if not isinstance(allow_engine_oracle, bool):
            raise ObservationError("allow_engine_oracle must be bool")
        self.allow_engine_oracle = allow_engine_oracle

        self.state = RewardState.ALIVE
        self.events: list[EventRecord] = []
        self.transition_log: list[dict[str, Any]] = []

        self._last_frame: int | None = None
        self._steps = 0
        self._frames_in_state = 0
        self._held_state = RewardState.ALIVE
        self._unknown_reason: str | None = None

        self._known: dict[str, int | None] = {field: None for field in RESOURCE_FIELDS}
        self._reset_until = -1

        self._hit_frame: int | None = None
        self._death_evidence_frame: int | None = None
        self._death_alarm_frame: int | None = None
        self._death_seen_frames = 0
        self._death_emitted = False
        self._respawn_evidence_frame: int | None = None
        self._respawn_seen = 0
        self._stage_frame: int | None = None
        self._stage_end_seen = 0
        self._menu_return_state: RewardState | None = None
        self._menu_clear_seen = 0
        self._alive_stable_seen = 0
        self._pending_death_bomb: tuple[int, int] | None = None

        # offline oracle only: first frame each engine bit was observed
        self._engine_bit_frames: dict[int, int] = {}
        self._engine_levels: dict[int, bool] = {}
        self._engine_stage_label_frame: int | None = None

    # -- public counters ----------------------------------------------------
    @property
    def frames(self) -> int:
        """Number of observations consumed."""

        return self._steps

    @property
    def frames_in_state(self) -> int:
        """Frames consumed since the current state was entered."""

        return self._frames_in_state

    @property
    def last_frame(self) -> int | None:
        return self._last_frame

    # -- main entry point ---------------------------------------------------
    def step(self, observation: Observation) -> StepResult:
        """Consume exactly one frame and return what it produced."""

        obs = self._check_observation(observation)
        oracle = self._check_engine(obs)
        if oracle is not None:
            self._observe_engine_bits(oracle, obs.frame)
        previous_state = self.state
        events: list[EventRecord] = []
        changes: list[ResourceChange] = []

        valid, reason = obs.validity()
        if not valid:
            if self.state is not RewardState.UNKNOWN:
                self._held_state = self.state
                self._unknown_reason = reason
                self._drop_baselines()
                self._set_state(RewardState.UNKNOWN, trigger="state_undecidable", frame=obs.frame)
                self._emit(
                    events,
                    RewardEventType.UNKNOWN_START,
                    predicted_frame=obs.frame,
                    evidence_frame=obs.frame,
                    evidence="state_signal_loss",
                    confidence=1.0,
                )
            result = self._result(
                obs,
                previous_state,
                events,
                changes,
                observation_valid=False,
                unknown_reason=reason,
            )
            return self._finish(obs, result)

        if self.state is RewardState.UNKNOWN:
            self._set_state(
                self._held_state, trigger="observations_recovered", frame=obs.frame
            )
            self._unknown_reason = None
            self._emit(
                events,
                RewardEventType.UNKNOWN_END,
                predicted_frame=obs.frame,
                evidence_frame=obs.frame,
                evidence="state_signal_loss",
                confidence=1.0,
            )

        self._visible_death(obs, events, oracle)
        self._resource_changes(obs, changes, events, oracle)
        self._terminal_panel(obs, events, oracle)
        self._menu(obs, events)
        self._stage(obs, events)
        self._hit(obs, events)
        self._timers(obs, events, oracle)
        if oracle is not None:
            self._engine_label_events(obs, events)

        result = self._result(
            obs,
            previous_state,
            events,
            changes,
            observation_valid=True,
            unknown_reason=None,
        )
        return self._finish(obs, result)

    def run(self, observations: Iterable[Observation]) -> list[StepResult]:
        """Stream an iterable of observations through the machine."""

        return [self.step(observation) for observation in observations]

    # -- validation ---------------------------------------------------------
    def _check_observation(self, observation: Observation) -> Observation:
        if not isinstance(observation, Observation):
            raise ObservationError(
                f"step() expects an Observation, got {type(observation).__name__}"
            )
        if self._last_frame is not None:
            expected = self._last_frame + 1
            if observation.frame <= self._last_frame:
                raise FrameSequenceError(
                    f"frame {observation.frame} does not advance past {self._last_frame}; "
                    "a replayed or regressed frame cannot be scored"
                )
            if self.config.strict_frame_continuity and observation.frame != expected:
                raise FrameSequenceError(
                    f"frame gap: expected {expected}, got {observation.frame}; "
                    "a discontinuous stream is not a continuous flow"
                )
        return observation

    def _check_engine(self, observation: Observation) -> EngineObservation | None:
        if observation.engine is None:
            return None
        if not self.allow_engine_oracle:
            raise EngineOracleForbidden(
                "engine truth is only allowed for offline audits; build the machine "
                "with allow_engine_oracle=True and never ship it in the runtime path"
            )
        return observation.engine

    # -- events -------------------------------------------------------------
    def _emit(
        self,
        sink: list[EventRecord],
        event: RewardEventType,
        *,
        predicted_frame: int,
        evidence_frame: int,
        evidence: str,
        confidence: float,
        anchor_kind: AnchorKind = AnchorKind.VISIBLE,
        subtype: str | None = None,
        oracle: EngineObservation | None = None,
    ) -> EventRecord:
        engine_frame: int | None = None
        if anchor_kind is AnchorKind.ENGINE:
            engine_frame = evidence_frame
        else:
            engine_frame = self._engine_label_frame(event)
        record = EventRecord(
            event=event,
            predicted_frame=predicted_frame,
            evidence_frame=evidence_frame,
            anchor_kind=anchor_kind,
            confidence=confidence,
            evidence=evidence,
            subtype=subtype,
            offline_engine_frame=engine_frame,
        )
        sink.append(record)
        self.events.append(record)
        return record

    def _engine_label_frame(self, event: RewardEventType) -> int | None:
        bits: tuple[int, ...]
        if event is RewardEventType.DEATH:
            bits = (ENGINE_BIT_PLAYER_DEATH_COMMITTED,)
        elif event in (RewardEventType.BOMB, RewardEventType.DEATH_BOMB):
            bits = (ENGINE_BIT_BOMB_STARTED,)
        elif event is RewardEventType.HIT_PENDING:
            bits = (ENGINE_BIT_PLAYER_HIT,)
        else:
            bits = ()
        frames = [self._engine_bit_frames[bit] for bit in bits if bit in self._engine_bit_frames]
        return min(frames) if frames else None

    def _observe_engine_bits(self, oracle: EngineObservation, frame: int) -> None:
        flags = oracle.frame_event_flags
        if flags is None:
            return
        for bit in (
            ENGINE_BIT_BOMB_STARTED,
            ENGINE_BIT_PLAYER_HIT,
            ENGINE_BIT_PLAYER_DEATH_COMMITTED,
            ENGINE_BIT_PLAYER_DYING_STARTED,
            ENGINE_BIT_STAGE_CLEAR,
        ):
            level = bool(flags & bit)
            previous = self._engine_levels.get(bit, False)
            if level and not previous:
                self._engine_bit_frames[bit] = frame
            self._engine_levels[bit] = level

    def _engine_label_events(self, obs: Observation, events: list[EventRecord]) -> None:
        """Emit label-only engine events when the oracle saw a new rising edge.

        Only ``stage_clear_engine`` has no visible counterpart in the same
        clock, so only it becomes its own event.  Death/bomb/hit engine frames
        are attached to the visible event as ``offline_engine_frame`` instead of
        creating a second scored event.
        """

        frame = self._engine_bit_frames.get(ENGINE_BIT_STAGE_CLEAR)
        if frame is None or frame != obs.frame or frame == self._engine_stage_label_frame:
            return
        self._engine_stage_label_frame = frame
        self._emit(
            events,
            RewardEventType.STAGE_CLEAR_ENGINE,
            predicted_frame=obs.frame,
            evidence_frame=obs.frame,
            evidence="engine_stage_clear_bit",
            confidence=1.0,
            anchor_kind=AnchorKind.ENGINE,
        )

    # -- states -------------------------------------------------------------
    def _set_state(self, target: RewardState, *, trigger: str, frame: int) -> None:
        if target is self.state:
            return
        row = transition_for(self.state, target)
        if row is None:
            raise IllegalTransition(
                f"{self.state.value} -> {target.value} ({trigger}) is not in the frozen "
                "transition table; add the row deliberately instead of drifting"
            )
        previous = self.state
        record = {
            "frame": frame,
            "from": previous.value,
            "to": target.value,
            "trigger": trigger,
            "table_trigger": row.trigger,
            "emits": list(row.emits),
        }
        if row.from_state is None:
            record["via"] = "ANY"
        elif row.to_state is None:
            record["via"] = "UNKNOWN_RETURN"
        self.transition_log.append(record)
        if target in (RewardState.RESPAWN, RewardState.GAME_OVER):
            self._pending_death_bomb = None
        elif target is RewardState.ALIVE and previous in (
            RewardState.RESPAWN,
            RewardState.GAME_OVER,
            RewardState.MENU,
        ):
            self._pending_death_bomb = None
        if target is RewardState.ALIVE and previous in (
            RewardState.STAGE_TRANSITION,
            RewardState.GAME_OVER,
        ):
            self._reset_until = max(
                self._reset_until, frame + self.config.reset_window_frames
            )
        self.state = target
        self._frames_in_state = 0
        self._enter_state(target, frame)

    def _enter_state(self, state: RewardState, frame: int) -> None:
        if state is RewardState.ALIVE:
            self._hit_frame = None
            self._death_evidence_frame = None
            self._death_alarm_frame = None
            self._death_seen_frames = 0
            self._death_emitted = False
            self._respawn_evidence_frame = None
            self._respawn_seen = 0
            self._alive_stable_seen = 0
            self._stage_frame = None
        elif state is RewardState.HIT_PENDING:
            self._hit_frame = frame
        elif state is RewardState.RESPAWN:
            self._respawn_seen = 0
            self._respawn_evidence_frame = None
        elif state is RewardState.STAGE_TRANSITION:
            self._stage_frame = frame
            self._stage_end_seen = 0
            self._reset_until = max(self._reset_until, frame + self.config.reset_window_frames)
        elif state is RewardState.MENU:
            self._menu_clear_seen = 0
        elif state is RewardState.GAME_OVER:
            self._alive_stable_seen = 0

    @property
    def subphase(self) -> str | None:
        """Private ``dying`` subphase inside RESPAWN (not a public state)."""

        return "dying" if self.state is RewardState.RESPAWN else None

    # -- reset window -------------------------------------------------------
    def _in_reset_window(self, frame: int) -> bool:
        return (
            self.state in (RewardState.STAGE_TRANSITION, RewardState.GAME_OVER)
            or frame <= self._reset_until
        )

    def _drop_baselines(self) -> None:
        for field in RESOURCE_FIELDS:
            self._known[field] = None

    # -- pixels: death ------------------------------------------------------
    def _visible_death(
        self, obs: Observation, events: list[EventRecord], oracle: EngineObservation | None
    ) -> None:
        if self.state is RewardState.GAME_OVER:
            # A terminal panel cannot be followed by another gameplay death; a
            # stray cue here is noise, not a second event.
            return
        if obs.death_visible is not True:
            if not self._death_emitted:
                self._death_seen_frames = 0
            return
        self._death_seen_frames += 1
        if self._death_seen_frames == 1:
            self._death_evidence_frame = obs.frame
        if self._death_emitted:
            return
        if self._death_seen_frames <= self.config.death_confirm_frames:
            return
        evidence_frame = self._death_evidence_frame
        assert evidence_frame is not None  # set on the first confirming frame
        confidence = (
            float(obs.death_confidence)
            if obs.death_confidence is not None
            else EVIDENCE_CONFIDENCE.get(obs.death_evidence or "sprite_vanish", 0.8)
        )
        self._emit(
            events,
            RewardEventType.DEATH,
            predicted_frame=obs.frame,
            evidence_frame=evidence_frame,
            evidence=obs.death_evidence or "sprite_vanish",
            confidence=confidence,
            oracle=oracle,
        )
        self._death_emitted = True
        self._death_alarm_frame = obs.frame
        if self.state is not RewardState.GAME_OVER:
            self._set_state(
                RewardState.RESPAWN,
                trigger="death_visible",
                frame=obs.frame,
            )

    # -- pixels: terminal panel --------------------------------------------
    def _terminal_panel(
        self, obs: Observation, events: list[EventRecord], oracle: EngineObservation | None
    ) -> None:
        retry_panel = obs.menu_visible is True and obs.menu_kind == "retry"
        if obs.game_over_visible is not True and not retry_panel:
            return
        if self.state is RewardState.GAME_OVER:
            return
        evidence = "terminal_panel" if obs.game_over_visible else "retry_panel"
        if not self._death_emitted and (obs.lives == 0 or self._death_alarm_frame is not None):
            # A last-life death may become visible only via the terminal panel.
            self._emit(
                events,
                RewardEventType.DEATH,
                predicted_frame=obs.frame,
                evidence_frame=obs.frame,
                evidence="respawn_only",
                confidence=EVIDENCE_CONFIDENCE["respawn_only"],
                oracle=oracle,
            )
            self._death_emitted = True
            self._death_alarm_frame = obs.frame
        self._emit(
            events,
            RewardEventType.GAME_OVER,
            predicted_frame=obs.frame,
            evidence_frame=obs.frame,
            evidence=evidence,
            confidence=0.95,
            subtype="retry" if retry_panel else None,
            oracle=oracle,
        )
        self._set_state(RewardState.GAME_OVER, trigger="terminal_panel_visible", frame=obs.frame)

    # -- pixels: menu -------------------------------------------------------
    def _menu(self, obs: Observation, events: list[EventRecord]) -> None:
        menu = obs.menu_visible is True and obs.menu_kind != "retry"
        if menu and self.state is not RewardState.MENU:
            self._menu_return_state = self.state
            self._emit(
                events,
                RewardEventType.MENU_ENTER,
                predicted_frame=obs.frame,
                evidence_frame=obs.frame,
                evidence="menu_panel",
                confidence=0.95,
                subtype=obs.menu_kind,
            )
            self._set_state(RewardState.MENU, trigger="menu_visible", frame=obs.frame)
            return
        if self.state is RewardState.MENU:
            if obs.menu_visible is not True:
                self._menu_clear_seen += 1
                if self._menu_clear_seen >= self.config.menu_clear_frames:
                    self._emit(
                        events,
                        RewardEventType.MENU_EXIT,
                        predicted_frame=obs.frame,
                        evidence_frame=obs.frame,
                        evidence="menu_panel",
                        confidence=0.9,
                    )
                    target = self._menu_return_state or RewardState.ALIVE
                    if target not in (
                        RewardState.ALIVE,
                        RewardState.STAGE_TRANSITION,
                        RewardState.GAME_OVER,
                        RewardState.RESPAWN,
                    ):
                        target = RewardState.ALIVE
                    self._menu_return_state = None
                    self._set_state(target, trigger="menu_closed", frame=obs.frame)
            else:
                self._menu_clear_seen = 0

    # -- pixels: stage transition ------------------------------------------
    def _stage(self, obs: Observation, events: list[EventRecord]) -> None:
        if obs.stage_visible is True and self.state is RewardState.ALIVE:
            self._emit(
                events,
                RewardEventType.STAGE_CLEAR_VISIBLE,
                predicted_frame=obs.frame,
                evidence_frame=obs.frame,
                evidence="stage_sequence",
                confidence=0.9,
            )
            self._set_state(
                RewardState.STAGE_TRANSITION, trigger="stage_visible", frame=obs.frame
            )
            return
        if self.state is RewardState.STAGE_TRANSITION:
            if obs.stage_visible is False and obs.player_visible is True:
                self._stage_end_seen += 1
                if self._stage_end_seen >= self.config.stage_end_confirm_frames:
                    self._set_state(
                        RewardState.ALIVE, trigger="new_stage_stable", frame=obs.frame
                    )
            elif obs.stage_visible is True:
                self._stage_end_seen = 0

    # -- pixels: hit --------------------------------------------------------
    def _hit(self, obs: Observation, events: list[EventRecord]) -> None:
        if obs.hit_visible is not True:
            return
        if self.state in (RewardState.ALIVE, RewardState.HIT_PENDING):
            if self.state is RewardState.ALIVE:
                self._emit(
                    events,
                    RewardEventType.HIT_PENDING,
                    predicted_frame=obs.frame,
                    evidence_frame=obs.frame,
                    evidence="player_blink",
                    confidence=0.8,
                )
                self._set_state(
                    RewardState.HIT_PENDING, trigger="hit_visible", frame=obs.frame
                )
            else:
                self._hit_frame = obs.frame

    # -- timers and exits ---------------------------------------------------
    def _timers(
        self, obs: Observation, events: list[EventRecord], oracle: EngineObservation | None
    ) -> None:
        if self._pending_death_bomb is not None:
            evidence_frame, deadline = self._pending_death_bomb
            if self._death_emitted or self.state in (RewardState.RESPAWN, RewardState.GAME_OVER):
                self._pending_death_bomb = None
            elif obs.frame >= deadline:
                self._emit(
                    events,
                    RewardEventType.DEATH_BOMB,
                    predicted_frame=obs.frame,
                    evidence_frame=evidence_frame,
                    evidence="bomb_activation_effect",
                    confidence=0.7,
                    subtype="death_bomb",
                    oracle=oracle,
                )
                self._pending_death_bomb = None
                if self.state is RewardState.HIT_PENDING:
                    self._set_state(
                        RewardState.ALIVE,
                        trigger="bomb_confirmed_no_life_loss",
                        frame=obs.frame,
                    )

        if self.state is RewardState.HIT_PENDING:
            if self._hit_frame is None:
                self._hit_frame = obs.frame
            elif obs.frame - self._hit_frame >= self.config.w_hit:
                self._set_state(RewardState.ALIVE, trigger="w_hit_expired", frame=obs.frame)

        if self.state is RewardState.RESPAWN:
            ready = (
                obs.player_visible is True
                and obs.player_at_bottom is True
                and obs.player_stable is True
            )
            if ready:
                self._respawn_seen += 1
                if self._respawn_evidence_frame is None:
                    self._respawn_evidence_frame = obs.frame
                if self._respawn_seen >= self.config.respawn_stable_frames:
                    self._emit(
                        events,
                        RewardEventType.RESPAWN,
                        predicted_frame=obs.frame,
                        evidence_frame=self._respawn_evidence_frame,
                        evidence="player_reappears",
                        confidence=0.85,
                    )
                    self._set_state(
                        RewardState.ALIVE, trigger="respawn_stable", frame=obs.frame
                    )
            else:
                self._respawn_seen = 0
            if (
                self.state is RewardState.RESPAWN
                and obs.lives == 0
                and self._death_alarm_frame is not None
                and obs.frame - self._death_alarm_frame >= self.config.respawn_timeout_frames
            ):
                self._emit(
                    events,
                    RewardEventType.GAME_OVER,
                    predicted_frame=obs.frame,
                    evidence_frame=obs.frame,
                    evidence="respawn_timeout_last_life",
                    confidence=0.5,
                    subtype="last_life_timeout",
                    oracle=oracle,
                )
                self._set_state(
                    RewardState.GAME_OVER,
                    trigger="terminal_panel_or_last_life_timeout",
                    frame=obs.frame,
                )

        if self.state is RewardState.GAME_OVER:
            restarting = (
                obs.game_over_visible is not True
                and obs.menu_visible is not True
                and obs.player_visible is True
                and obs.player_stable is True
            )
            if restarting:
                self._alive_stable_seen += 1
                if self._alive_stable_seen >= self.config.alive_stable_frames:
                    self._emit(
                        events,
                        RewardEventType.RESTART,
                        predicted_frame=obs.frame,
                        evidence_frame=obs.frame,
                        evidence="restart",
                        confidence=0.85,
                    )
                    self._set_state(
                        RewardState.ALIVE, trigger="restart_detected", frame=obs.frame
                    )
            else:
                self._alive_stable_seen = 0

    # -- resource attribution ----------------------------------------------
    def _resource_changes(
        self,
        obs: Observation,
        changes: list[ResourceChange],
        events: list[EventRecord],
        oracle: EngineObservation | None,
    ) -> None:
        in_reset = self._in_reset_window(obs.frame)
        death_this_step = self._death_emitted
        for field in RESOURCE_FIELDS:
            current = getattr(obs, field)
            previous = self._known[field]
            if current is None:
                # Unknown stays unknown: drop the baseline instead of keeping or
                # zero-filling the last value.
                self._known[field] = None
                continue
            if previous is None:
                # Re-acquired after an unknown gap: rebaseline, emit nothing.
                self._known[field] = current
                continue
            if current == previous:
                continue
            self._known[field] = current
            change = self._classify_change(
                obs, field, previous, current, in_reset, death_this_step, events, oracle
            )
            if change is not None:
                death_this_step = death_this_step or change.cause == "death"
                changes.append(change)

    def _classify_change(
        self,
        obs: Observation,
        field: str,
        previous: int,
        current: int,
        in_reset: bool,
        death_this_step: bool,
        events: list[EventRecord],
        oracle: EngineObservation | None,
    ) -> ResourceChange | None:
        frame = obs.frame
        if field == "lives" and current < previous:
            if in_reset:
                self._emit(
                    events,
                    RewardEventType.RESOURCE_RESET,
                    predicted_frame=frame,
                    evidence_frame=frame,
                    evidence="hud_lives_decrement",
                    confidence=0.9,
                    oracle=oracle,
                )
                return ResourceChange(
                    frame=frame,
                    field="lives",
                    previous=previous,
                    current=current,
                    cause="reset",
                    event=RewardEventType.RESOURCE_RESET,
                    note="lives drop inside a stage/restart window is a reset, not a death",
                )
            if not self._death_emitted:
                self._emit(
                    events,
                    RewardEventType.DEATH,
                    predicted_frame=frame,
                    evidence_frame=frame,
                    evidence="hud_lives_decrement",
                    confidence=EVIDENCE_CONFIDENCE["hud_lives_decrement"],
                    oracle=oracle,
                )
                self._death_emitted = True
                self._death_alarm_frame = frame
                self._death_evidence_frame = frame
                if self.state in (RewardState.ALIVE, RewardState.HIT_PENDING):
                    self._set_state(
                        RewardState.RESPAWN,
                        trigger="death_visible_or_life_loss",
                        frame=frame,
                    )
            self._emit(
                events,
                RewardEventType.LIFE_LOSS,
                predicted_frame=frame,
                evidence_frame=frame,
                evidence="hud_lives_decrement",
                confidence=0.9,
                oracle=oracle,
            )
            return ResourceChange(
                frame=frame,
                field="lives",
                previous=previous,
                current=current,
                cause="death",
                event=RewardEventType.LIFE_LOSS,
                note="lives decrease is a death and is never counted twice",
            )

        if field == "lives":
            if in_reset:
                self._emit(
                    events,
                    RewardEventType.RESOURCE_RESET,
                    predicted_frame=frame,
                    evidence_frame=frame,
                    evidence="hud_lives_increment",
                    confidence=0.9,
                    oracle=oracle,
                )
                return ResourceChange(
                    frame=frame,
                    field="lives",
                    previous=previous,
                    current=current,
                    cause="reset",
                    event=RewardEventType.RESOURCE_RESET,
                    note="lives increase inside a reset window is continue/reset, not extend",
                )
            self._emit(
                events,
                RewardEventType.RESOURCE_EXTEND,
                predicted_frame=frame,
                evidence_frame=frame,
                evidence="hud_lives_increment",
                confidence=0.85,
            )
            return ResourceChange(
                frame=frame,
                field="lives",
                previous=previous,
                current=current,
                cause="extend",
                event=RewardEventType.RESOURCE_EXTEND,
            )

        if field == "bombs":
            if in_reset:
                self._emit(
                    events,
                    RewardEventType.RESOURCE_RESET,
                    predicted_frame=frame,
                    evidence_frame=frame,
                    evidence="hud_bombs_decrement" if current < previous else "hud_bombs_increment",
                    confidence=0.9,
                    oracle=oracle,
                )
                return ResourceChange(
                    frame=frame,
                    field="bombs",
                    previous=previous,
                    current=current,
                    cause="reset",
                    event=RewardEventType.RESOURCE_RESET,
                    note="bomb stock moves inside a reset window are resets",
                )
            if current < previous:
                if death_this_step or self.state in (RewardState.RESPAWN, RewardState.GAME_OVER):
                    self._emit(
                        events,
                        RewardEventType.BOMB_STOCK_MOVE,
                        predicted_frame=frame,
                        evidence_frame=frame,
                        evidence="hud_bombs_decrement",
                        confidence=0.7,
                        oracle=oracle,
                    )
                    return ResourceChange(
                        frame=frame,
                        field="bombs",
                        previous=previous,
                        current=current,
                        cause="death_frame_stock_move",
                        event=RewardEventType.BOMB_STOCK_MOVE,
                        note="death handling moved the bomb stock; not a bomb event",
                    )
                self._emit(
                    events,
                    RewardEventType.BOMB,
                    predicted_frame=frame,
                    evidence_frame=frame,
                    evidence="hud_bombs_decrement",
                    confidence=0.95,
                    oracle=oracle,
                )
                if self.state is RewardState.HIT_PENDING:
                    self._pending_death_bomb = (frame, frame + self.config.w_confirm)
                return ResourceChange(
                    frame=frame,
                    field="bombs",
                    previous=previous,
                    current=current,
                    cause="bomb",
                    event=RewardEventType.BOMB,
                    note="death-bomb confirmation pending" if self.state is RewardState.HIT_PENDING else "",
                )
            return ResourceChange(
                frame=frame,
                field="bombs",
                previous=previous,
                current=current,
                cause="bomb_pickup",
                note="bomb pickup; not a scored event",
            )

        # score: the engine has no damage path, so a decrease is always a reset.
        if current < previous:
            self._emit(
                events,
                RewardEventType.RESOURCE_RESET,
                predicted_frame=frame,
                evidence_frame=frame,
                evidence="hud_score_change",
                confidence=0.9,
                oracle=oracle,
            )
            return ResourceChange(
                frame=frame,
                field="score",
                previous=previous,
                current=current,
                cause="reset",
                event=RewardEventType.RESOURCE_RESET,
                note="score decrease is stage reset/zeroing, never a damage penalty",
            )
        return ResourceChange(
            frame=frame,
            field="score",
            previous=previous,
            current=current,
            cause="score",
            note="normal score increase; reward uses settled displayScore",
        )

    # -- step result --------------------------------------------------------
    def _result(
        self,
        obs: Observation,
        previous_state: RewardState,
        events: list[EventRecord],
        changes: list[ResourceChange],
        *,
        observation_valid: bool,
        unknown_reason: str | None,
    ) -> StepResult:
        return StepResult(
            frame=obs.frame,
            previous_state=previous_state,
            state=self.state,
            events=tuple(events),
            resource_changes=tuple(changes),
            hud_unknown=obs.hud_unknown,
            observation_valid=observation_valid,
            unknown_reason=unknown_reason,
            subphase=self.subphase,
        )

    def _finish(self, obs: Observation, result: StepResult) -> StepResult:
        self._last_frame = obs.frame
        self._steps += 1
        self._frames_in_state += 1
        return result


def state_machine_contract() -> dict[str, Any]:
    """Machine-readable state/transition contract for ``contract.json``."""

    return {
        "schema": SCHEMA,
        "version": VERSION,
        "states": list(STATE_ORDER),
        "state_priority": list(STATE_PRIORITY),
        "subphases": {"RESPAWN": ["dying"]},
        "transitions": [row.as_dict() for row in TRANSITIONS],
        "config": StateMachineConfig().as_dict(),
        "menu_kinds": list(MENU_KINDS),
        "resource_fields": list(RESOURCE_FIELDS),
        "resource_causes": list(RESOURCE_CAUSES),
        "engine_oracle": {
            "default": "forbidden",
            "offline_only": True,
            "use": "annotate offline_engine_frame and emit label-only stage_clear_engine",
            "never": "decide a transition, fill an unknown field, or rescue a state",
        },
        "unknown_policy": {
            "enter": "state itself undecidable (no signal / invalid observation)",
            "partial_hud": "keep the state and set hud_unknown; do not enter UNKNOWN",
            "no_zero_fill": "unknown readings are dropped and re-acquired silently",
            "no_engine_correction": "engine truth cannot repair UNKNOWN at runtime",
        },
    }


def state_values() -> tuple[str, ...]:
    """Convenience accessor for label validation."""

    return STATE_ORDER
