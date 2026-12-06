"""Episode driver: the only place where an actor touches the environment.

The driver owns the loop so that the ordering rules cannot drift between
callers:

* the observation handed to :meth:`Actor.act` is the one stored with the
  resulting action (the 2026-11 review's concrete PPO defect);
* a time-limit truncation gets ``V(s_T)`` from the actor's *own* final recurrent
  state, never from ``0`` and never from the post-reset observation;
* a protocol abort ends the episode and is not recorded as a decision.

The environment and actor are protocols here, so the same driver is used by the
live game, by replays and by the fake environments in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping, Protocol

from .contracts import (
    DEFAULT_PERIOD_FRAMES,
    ContractError,
    EnvStepResult,
    Termination,
)
from .context import ActionContext
from .rollout import RolloutRecorder


class Actor(Protocol):
    """Minimal policy interface; the recurrent learner implements it later."""

    def initial_hidden(self) -> Any: ...

    def act(
        self, observation: Any, hidden: Any, context: Any = None
    ) -> tuple[int, float, float, Any]:
        """Return ``(action, log_prob, value, next_hidden)`` for ``observation``.

        ``context`` is the legal action history at this decision (see
        :mod:`touhou_rl.v380.context`).  It is passed as a plain tuple so this
        module stays free of torch; actors that do not use it may ignore it.
        """

    def value(self, observation: Any, hidden: Any, context: Any = None) -> float:
        """``V(observation, hidden, context)`` -- used for truncation bootstrap."""


class Environment(Protocol):
    def reset(self) -> tuple[Any, int]:
        """Return ``(observation, frame)`` of a fresh episode."""

    def step(self, action: int, frames: int) -> EnvStepResult: ...


@dataclass(frozen=True)
class EpisodeSummary:
    episode: int
    decisions: int
    frames: int
    termination: Termination
    start_frame: int
    end_frame: int
    #: ``V(s_T)`` for an episode that was cut without a terminal, else ``None``.
    bootstrap: float | None = None


class ProtocolAbort(RuntimeError):
    """The run must stop: capture, focus or process failure, not a game outcome."""


def _actor_input(observation: Any) -> Any:
    """The tensor an actor consumes.

    The live path hands the driver an :class:`~touhou_rl.v380.live.ActorObservation`
    so the training-only state can be recorded beside the pixels; the actor must
    only ever see the tensor.  Duck-typed so the fake environments in the tests
    can keep passing bare values.
    """
    return getattr(observation, "tensor", observation)


def run_episode(
    actor: Actor,
    env: Environment,
    recorder: RolloutRecorder,
    *,
    decisions: int,
    frames_per_decision: int = DEFAULT_PERIOD_FRAMES,
    decision_index: int = 0,
    start: tuple[Any, int] | None = None,
) -> EpisodeSummary:
    """Run at most ``decisions`` decisions of one episode and record them.

    ``start`` continues from an existing ``(observation, frame)`` instead of
    calling ``env.reset()``.  The live probe needs this to warm the stage up (the
    player is invulnerable for the first seconds) without restarting it.
    """
    if decisions <= 0:
        raise ContractError("decisions must be > 0")
    if frames_per_decision <= 0:
        raise ContractError("frames_per_decision must be > 0")

    episode = recorder.episode
    if start is None:
        observation, frame = env.reset()
    else:
        observation, frame = start
        observation, frame = observation, int(frame)
    start_frame = int(frame)
    hidden = actor.initial_hidden()
    # History resets with the recurrence: a new episode has no previous action.
    context = ActionContext()
    executed = 0
    covered = 0
    termination = Termination.NONE

    for _ in range(decisions):
        # s_t: the exact input the action is sampled from.
        ctx = context.vector(period_frames=frames_per_decision)
        action, log_prob, value, next_hidden = actor.act(
            _actor_input(observation), hidden, context=ctx
        )
        step = recorder.begin(
            observation=observation,
            frame=frame,
            action=action,
            log_prob=log_prob,
            value=value,
            hidden=hidden,
            context=ctx,
        )
        result = env.step(action, frames_per_decision)
        if not isinstance(result, EnvStepResult):
            raise ContractError(
                f"environment returned {type(result).__name__}, expected EnvStepResult"
            )
        if result.termination is Termination.ABORT:
            # Nothing about this decision is trainable; do not record it.
            recorder.close_episode()
            detail = str(result.info.get("reason") or "").strip()
            if not detail:
                if "advancedFrames" in result.info:
                    detail = (
                        f"advanced {result.info.get('advancedFrames')} of "
                        f"{result.info.get('requestedFrames')} requested frames"
                    )
                else:
                    detail = "unspecified"
            extra = {
                key: result.info[key]
                for key in ("lives", "playerState", "stageFrames")
                if key in result.info
            }
            if extra:
                detail = f"{detail} ({extra})"
            raise ProtocolAbort(
                f"episode {episode} aborted at frame {result.next_frame}: {detail}"
            )
        if result.termination is Termination.TRUNCATED and result.next_value is None:
            # Bootstrap from the real successor state, using the recurrence that
            # produced it -- not from zero and not from the next episode's reset.
            # The successor is conditioned on the action just executed, so its
            # context is the one the next decision would have seen.
            result = replace(
                result,
                next_value=float(
                    actor.value(
                        _actor_input(result.next_observation),
                        next_hidden,
                        context=context.vector(period_frames=frames_per_decision),
                    )
                ),
            )
        recorder.commit(step, result)
        executed += 1
        covered += int(result.frames)
        context.update(action, int(result.frames))
        hidden = next_hidden
        observation = result.next_observation
        frame = result.next_frame
        termination = result.termination
        if termination is not Termination.NONE:
            break

    bootstrap: float | None = None
    if termination is Termination.NONE:
        # The episode was cut by the decision budget: the critic's value of the
        # final state is the correct tail term.
        bootstrap = float(
            actor.value(
                _actor_input(observation),
                hidden,
                context=context.vector(period_frames=frames_per_decision),
            )
        )
        recorder.close_episode()
    return EpisodeSummary(
        episode=episode,
        decisions=executed,
        frames=covered,
        termination=termination,
        start_frame=start_frame,
        end_frame=frame,
        bootstrap=bootstrap,
    )


def run_episodes(
    actor: Actor,
    env: Environment,
    recorder: RolloutRecorder,
    *,
    episodes: int,
    decisions: int,
    frames_per_decision: int = DEFAULT_PERIOD_FRAMES,
) -> list[EpisodeSummary]:
    """Run several episodes, tolerating a game-over between them."""
    if episodes <= 0:
        raise ContractError("episodes must be > 0")
    summaries: list[EpisodeSummary] = []
    for _ in range(episodes):
        summaries.append(
            run_episode(
                actor,
                env,
                recorder,
                decisions=decisions,
                frames_per_decision=frames_per_decision,
            )
        )
    return summaries


def bootstrap_map(summaries: list[EpisodeSummary]) -> dict[int, float]:
    """The ``bootstrap=`` argument :meth:`RolloutRecorder.advantages` needs."""
    return {
        summary.episode: summary.bootstrap
        for summary in summaries
        if summary.bootstrap is not None
    }


def summarise(summaries: list[EpisodeSummary]) -> dict[str, Any]:
    """Small, log-friendly aggregate; never used as a capability claim."""
    frames = sum(item.frames for item in summaries)
    terminations: dict[str, int] = {}
    for item in summaries:
        terminations[item.termination.value] = terminations.get(item.termination.value, 0) + 1
    return {
        "episodes": len(summaries),
        "decisions": sum(item.decisions for item in summaries),
        "frames": frames,
        "terminations": terminations,
    }
