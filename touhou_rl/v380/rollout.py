"""Rollout recording for v3.8.0, shaped so the 2026-11 review's failure modes
cannot be expressed.

The recorder stores :class:`PolicyStep` objects -- ``s_t`` plus the action, log
probability and value sampled from it -- and attaches the environment's result
afterwards.  A step can therefore never be trained with the post-step
observation, and advantages are computed per episode with the real frame spans
and the correct terminal/truncation bootstrap.

No torch and no game process: the learner layer adapts these records to tensors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Sequence

from .contracts import (
    ContractError,
    EnvStepResult,
    PolicyStep,
    SequenceSpan,
    Termination,
    gae,
    group_by_episode,
    plan_sequences,
)


class RolloutRecorder:
    """Collect executed decisions for one or more episodes."""

    def __init__(self) -> None:
        self._steps: list[PolicyStep] = []
        self._episode = 0

    # -- recording -------------------------------------------------------
    def begin(
        self,
        *,
        observation: Any,
        frame: int,
        action: int,
        log_prob: float,
        value: float,
        hidden: Any = None,
        context: Any = None,
    ) -> PolicyStep:
        """Create the step for ``s_t``; it is not trainable until executed."""
        step = PolicyStep(
            observation=observation,
            action=int(action),
            log_prob=float(log_prob),
            value=float(value),
            frame=int(frame),
            episode=self._episode,
            hidden=hidden,
            context=context,
        )
        return step

    def commit(self, step: PolicyStep, result: EnvStepResult) -> PolicyStep:
        """Attach the environment result and keep the step.

        A terminating result advances the recorder to the next episode, so a
        stale step from the finished episode can never be committed afterwards.
        """
        if step.episode != self._episode:
            raise ContractError(
                f"step belongs to episode {step.episode}, recorder is on {self._episode}"
            )
        if self._steps and self._steps[-1].episode == step.episode:
            previous = self._steps[-1]
            assert previous.result is not None
            if previous.result.next_frame != step.frame:
                raise ContractError(
                    f"non-contiguous decision: previous ended at "
                    f"{previous.result.next_frame}, new step at {step.frame}"
                )
        step.attach(result)
        if not result.termination.trainable:
            raise ContractError(
                "protocol aborts must be dropped, not recorded: "
                f"{result.termination} at frame {result.next_frame}"
            )
        self._steps.append(step)
        if result.termination is not Termination.NONE:
            self._episode += 1
        return step

    def close_episode(self) -> None:
        """End the current episode without a game outcome (rollout cut) and move on."""
        self._episode += 1

    # -- inspection ------------------------------------------------------
    @property
    def episode(self) -> int:
        return self._episode

    def steps(self) -> list[PolicyStep]:
        return list(self._steps)

    def episodes(self) -> dict[int, list[PolicyStep]]:
        return group_by_episode(self._steps)

    def sequence_spans(self, *, length: int, burn_in: int) -> list[SequenceSpan]:
        return plan_sequences(self.episodes(), length=length, burn_in=burn_in)

    def advantages(
        self,
        *,
        gamma_frame: float,
        lam: float,
        bootstrap: Mapping[int, float | None] | None = None,
    ) -> dict[int, tuple[list[float], list[float]]]:
        """Per-episode (advantages, returns).

        ``bootstrap[episode]`` supplies ``V(s_T)`` for an episode that was cut
        without a terminal -- a rollout boundary or a time limit.  It is required
        for those episodes: guessing zero would silently treat a cut episode as a
        death, and guessing from the terminal observation would leak the reset.
        """
        bootstrap = dict(bootstrap or {})
        out: dict[int, tuple[list[float], list[float]]] = {}
        for episode, steps in self.episodes().items():
            rewards, values, frames, terminations = [], [], [], []
            for step in steps:
                assert step.result is not None
                rewards.append(float(step.result.reward))
                values.append(float(step.value))
                frames.append(int(step.result.frames))
                terminations.append(step.result.termination)
            last = steps[-1].result
            assert last is not None
            if last.termination is Termination.TERMINAL:
                last_value = 0.0
            elif last.termination is Termination.TRUNCATED:
                last_value = last.next_value
                if last_value is None:
                    raise ContractError(
                        f"episode {episode} was truncated without a bootstrap value"
                    )
            else:
                if episode not in bootstrap:
                    raise ContractError(
                        f"episode {episode} was cut without a terminal; supply "
                        "bootstrap[episode] = V(s_T) explicitly"
                    )
                last_value = bootstrap[episode]
            advantages, returns = gae(
                rewards,
                values,
                frames,
                terminations,
                gamma_frame=gamma_frame,
                lam=lam,
                last_value=last_value,
            )
            out[episode] = (advantages, returns)
        return out

    def flat_dataset(
        self,
        *,
        gamma_frame: float,
        lam: float,
        bootstrap: Mapping[int, float | None] | None = None,
    ) -> list[dict[str, Any]]:
        """One row per executed decision, with its advantage and return."""
        per_episode = self.advantages(
            gamma_frame=gamma_frame, lam=lam, bootstrap=bootstrap
        )
        rows: list[dict[str, Any]] = []
        for episode, steps in self.episodes().items():
            advantages, returns = per_episode[episode]
            for step, advantage, ret in zip(steps, advantages, returns):
                assert step.result is not None
                rows.append(
                    {
                        "episode": episode,
                        "frame": step.frame,
                        "observation": step.observation,
                        "action": step.action,
                        "log_prob": step.log_prob,
                        "value": step.value,
                        "hidden": step.hidden,
                        "reward": float(step.result.reward),
                        "frames": int(step.result.frames),
                        "termination": step.result.termination,
                        "next_observation": step.result.next_observation,
                        "advantage": advantage,
                        "return": ret,
                    }
                )
        return rows


@dataclass
class EpisodeWindow:
    """A contiguous slice of one episode used for one recurrent update."""

    span: SequenceSpan
    steps: list[PolicyStep]
    reset_mask: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.steps and not self.reset_mask:
            self.reset_mask = [True] + [False] * (len(self.steps) - 1)
        if len(self.reset_mask) != len(self.steps):
            raise ContractError("reset_mask must cover every row of the window")


def build_windows(
    episodes: Mapping[int, Sequence[PolicyStep]],
    *,
    length: int,
    burn_in: int,
) -> list[EpisodeWindow]:
    """Turn spans into windows; each window's hidden state starts from zero."""
    spans = plan_sequences(episodes, length=length, burn_in=burn_in)
    windows: list[EpisodeWindow] = []
    for span in spans:
        steps = list(episodes[span.episode])[span.start : span.start + span.length]
        windows.append(EpisodeWindow(span=span, steps=steps))
    return windows


def iter_batches(
    windows: Iterable[EpisodeWindow], *, batch_size: int
) -> list[list[EpisodeWindow]]:
    """Deterministic batching; the caller shuffles window order, never row order."""
    if batch_size <= 0:
        raise ContractError("batch_size must be > 0")
    ordered = list(windows)
    return [ordered[i : i + batch_size] for i in range(0, len(ordered), batch_size)]
