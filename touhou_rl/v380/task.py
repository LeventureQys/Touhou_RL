"""The first real event: what counts as success, failure and "not my business".

Until this module existed the fence environment returned ``reward = 0.0`` for
every decision, which makes PPO optimise nothing.  The fix is not "add a reward
function"; it is to name one event, one terminal condition and one abort rule,
so that a return computed over a rollout means something specific.

The event implemented here is the narrowest one the v3.8.0 plan allows
(``推进方案 §D1–D2``): a fixed practice stage, a fixed decision budget, death
ends the episode, and the return is survival plus (optionally) stage progress.
Resource goals, bomb usage and stage clear are deliberately **out of scope**;
adding them here would silently change what the numbers mean.

Everything in this module is a pure function of a duck-typed state object, so it
is testable without the game.  :meth:`EventTask.classify` is the only place that
decides terminal/abort for a live event; an unrecognised state is an abort, never
a guess.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import Termination

#: ``player_state`` value while the player is in the death animation.
DYING = 2

#: ``supervisor_state`` value during actual gameplay.
GAME_MANAGER = 2

KNOWN_DIFFICULTIES = ("easy", "normal", "hard", "lunatic", "extra")


class TaskError(ValueError):
    """The event specification or a reported state violates the task contract."""


@dataclass(frozen=True)
class RewardSpec:
    """Reward weights, all per logical frame unless stated otherwise."""

    #: Paid for every logical frame the episode actually covered.
    survive_per_frame: float = 0.001
    #: Paid for ``stage_frames`` advancing; 0 disables it.
    progress_per_frame: float = 0.0
    #: Charged once when the episode ends in death.
    death_penalty: float = 1.0
    #: Hard clip so one step can never dominate a batch.
    clip: float = 10.0


@dataclass(frozen=True)
class EventSpec:
    """One named, reproducible event."""

    scenario_id: str
    stage: int = 1
    difficulty: str = "normal"
    #: Decision budget for one episode (``run_training(decisions=...)``).
    decisions: int = 300
    #: Logical frames consumed per decision.
    period_frames: int = 2
    reward: RewardSpec = RewardSpec()
    #: ``True`` = first-death curriculum (a death ends the episode).
    #: ``False`` = continuous play: a death is penalised and play continues until
    #: the lives are gone, so the game is restarted once per run instead of once
    #: per death.  Throughput is the binding constraint measured in
    #: ``W6执行记录.md`` §7.3, and this is the switch that changes it.
    death_terminates: bool = True

    def validate(self) -> None:
        if not str(self.scenario_id):
            raise TaskError("scenario_id must be non-empty")
        if int(self.stage) < 0:
            raise TaskError(f"stage must be >= 0, got {self.stage!r}")
        if self.difficulty not in KNOWN_DIFFICULTIES:
            raise TaskError(
                f"difficulty must be one of {KNOWN_DIFFICULTIES}, got {self.difficulty!r}"
            )
        if int(self.decisions) <= 0:
            raise TaskError(f"decisions must be > 0, got {self.decisions!r}")
        if int(self.period_frames) <= 0:
            raise TaskError(f"period_frames must be > 0, got {self.period_frames!r}")

    @property
    def logical_frames(self) -> int:
        return int(self.decisions) * int(self.period_frames)

    def describe(self) -> dict[str, Any]:
        return {
            "scenarioId": self.scenario_id,
            "stage": int(self.stage),
            "difficulty": self.difficulty,
            "decisions": int(self.decisions),
            "periodFrames": int(self.period_frames),
            "logicalFrames": self.logical_frames,
            "reward": {
                "survivePerFrame": float(self.reward.survive_per_frame),
                "progressPerFrame": float(self.reward.progress_per_frame),
                "deathPenalty": float(self.reward.death_penalty),
                "clip": float(self.reward.clip),
            },
            "deathTerminates": bool(self.death_terminates),
        }


def _read(state: Any, name: str) -> int | None:
    """Read one integer field; ``None`` means "the state did not say"."""
    if state is None:
        return None
    value = getattr(state, name, None)
    if value is None and isinstance(state, Mapping):
        value = state.get(name)
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


@dataclass
class EventTask:
    """Turn raw game states into ``(termination, reward)`` for one event.

    The task keeps only the previous state, because every quantity it needs is a
    difference between two consecutive reported states.  It never looks at
    observation pixels, and it never invents a value for a field the game did not
    report -- a missing field is an abort with a reason.
    """

    spec: EventSpec
    previous: Any = None
    started: bool = False
    decisions: int = 0
    #: How many deaths this run has taken (continuous mode charges each once).
    deaths: int = 0

    def __post_init__(self) -> None:
        self.spec.validate()

    # -- lifecycle -------------------------------------------------------
    def start(self, state: Any = None) -> None:
        """Begin one episode at ``state`` (the first accepted sample)."""
        self.previous = state
        self.started = True
        self.decisions = 0
        self.deaths = 0

    # -- classification --------------------------------------------------
    def classify(
        self, state: Any, *, frames: int
    ) -> tuple[Termination, float, dict[str, Any]]:
        """Decide how this decision ended and what it was worth.

        Order matters: an unreadable state is an abort *before* anything is
        scored, so a capture glitch can never be trained on as a cheap death.
        """
        if not self.started:
            raise TaskError("start() must be called before classify()")
        if state is None:
            return Termination.ABORT, 0.0, {"reason": "no state reported"}

        supervisor = _read(state, "supervisor_state")
        if supervisor is None:
            return Termination.ABORT, 0.0, {"reason": "state has no supervisor_state"}
        if supervisor != GAME_MANAGER:
            lives_now = _read(state, "lives")
            if (
                not self.spec.death_terminates
                and lives_now is not None
                and lives_now <= 1
            ):
                # Continuous play: leaving gameplay with the last life spent is
                # the run ending, not a protocol failure.  A 2500-decision window
                # hit this every time and aborted the whole evaluation before.
                reward = self._reward(state, frames=frames, died=False)
                self.decisions += 1
                self.previous = state
                return Termination.TERMINAL, reward, {
                    "reason": f"run ended: supervisor_state={supervisor}, lives={lives_now}",
                    "lives": lives_now,
                    "deaths": self.deaths,
                    "died": False,
                }
            return Termination.ABORT, 0.0, {
                "reason": f"left gameplay: supervisor_state={supervisor}"
            }
        if bool(getattr(state, "is_demo", False)):
            return Termination.ABORT, 0.0, {"reason": "attract demo, not a played run"}

        lives = _read(state, "lives")
        if lives is None:
            return Termination.ABORT, 0.0, {"reason": "state has no lives"}

        died = self._died(state, lives=lives)
        if self.spec.death_terminates:
            termination = Termination.TERMINAL if died else Termination.NONE
        else:
            # Continuous play: a death is a cost, not the end.  The run ends when
            # no lives are left -- checked *before* the game can restart, because
            # a restart resets the logic frame counter to 0 while the recorder is
            # still on the old episode (measured: frame bookkeeping mismatch at
            # s_t 5396, next 0).
            self.deaths += 1 if died else 0
            termination = Termination.TERMINAL if lives <= 0 else Termination.NONE
        reward = self._reward(state, frames=frames, died=died)

        info = {
            "lives": lives,
            "playerState": _read(state, "player_state"),
            "stageFrames": _read(state, "stage_frames"),
            "decisions": self.decisions,
            "died": died,
            "deaths": self.deaths,
        }
        self.decisions += 1
        self.previous = state
        return termination, reward, info

    def _died(self, state: Any, *, lives: int) -> bool:
        previous = self.previous
        if previous is not None:
            before = _read(previous, "lives")
            if before is not None and lives < before:
                return True
        if not self.spec.death_terminates:
            # The counter is the only reliable, once-per-death signal: the DYING
            # animation and the life counter both move within a frame or two of
            # each other, and counting both would charge the penalty twice.
            return False
        # Terminal mode may end earlier: the death animation starts one frame
        # before the life counter settles in some builds.
        player_state = _read(state, "player_state")
        if player_state == DYING:
            before_state = _read(previous, "player_state") if previous is not None else None
            if before_state != DYING:
                return True
        return False

    def _reward(self, state: Any, *, frames: int, died: bool) -> float:
        weights = self.spec.reward
        reward = float(weights.survive_per_frame) * max(0, int(frames))
        if weights.progress_per_frame:
            now = _read(state, "stage_frames")
            before = _read(self.previous, "stage_frames") if self.previous is not None else None
            if now is not None and before is not None:
                reward += float(weights.progress_per_frame) * max(0, now - before)
        if died:
            reward -= float(weights.death_penalty)
        clip = float(weights.clip)
        if reward > clip:
            reward = clip
        elif reward < -clip:
            reward = -clip
        return float(reward)


def survival_return(spec: EventSpec) -> float:
    """Best return a no-death episode can reach; used to sanity-check scales."""
    return float(spec.reward.survive_per_frame) * float(spec.logical_frames)
