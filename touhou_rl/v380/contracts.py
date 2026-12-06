"""v3.8.0 transition contracts: the parts that must be true before any learning.

This module is deliberately free of numpy, torch and the game process.  It encodes
the *rules* that the 2026-11 review showed were violated by earlier pipelines:

* an action requested at presented frame ``F`` changes the input mask at ``F+1``
  and the player's velocity at ``F+2`` -- the old direction keeps moving for one
  more frame (``Document/Update/Alpha/v3.7.3/reports/P0-fence-round26.md``);
* a policy step must store ``s_t`` (the observation that produced the action),
  never the post-step observation (``touhou_rl/ppo.py`` used to store the latter);
* one decision may span several logical frames, so discounts are
  ``gamma_frame ** frames`` and GAE uses the same exponent;
* a real terminal state and a time-limit truncation bootstrap differently, and a
  capture/protocol abort is neither of them -- it is an invalid sample;
* an episode boundary always resets the recurrent hidden state.

Everything here is checked by ``touhou_rl/tests/test_v380_contracts.py`` without
starting the game.  Nothing in this module asserts that a capability exists.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping, Sequence

#: Logical frames per second of the game clock (not the render clock).
LOGICAL_FPS = 60

#: Measured: send at F -> input mask at F+1 -> displacement at F+2.
MASK_LATENCY_FRAMES = 1
MOVE_LATENCY_FRAMES = 2

#: Default decision period, in logical frames.
DEFAULT_PERIOD_FRAMES = 2


class ContractError(ValueError):
    """A transition violates a contract; never silently repaired."""


class Termination(str, Enum):
    """Why a step ended the episode (or did not)."""

    NONE = "none"
    #: Real terminal: death / game over / stage clear. No bootstrap.
    TERMINAL = "terminal"
    #: Time limit or protocol horizon. Bootstrap from the actual next state.
    TRUNCATED = "truncated"
    #: Capture/foreground/game-process failure. Excluded from learning.
    ABORT = "abort"

    @property
    def bootstraps(self) -> bool:
        return self is Termination.TRUNCATED

    @property
    def trainable(self) -> bool:
        return self is not Termination.ABORT


# ---------------------------------------------------------------------------
# Actuation: what the game does with a requested action
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ActionRequest:
    """An action the policy asked for at a given presented frame."""

    frame: int
    action: int

    def __post_init__(self) -> None:
        if int(self.frame) < 0:
            raise ContractError(f"frame must be >= 0, got {self.frame!r}")
        if int(self.action) < 0:
            raise ContractError(f"action must be >= 0, got {self.action!r}")


class ActuationModel:
    """Two-stage input latency: mask first, displacement one frame later.

    ``mask_at(F)`` is the action the game's input mask holds during frame ``F``;
    ``applied_at(F)`` is the action whose velocity actually moves the player
    during frame ``F``.  With the measured latency those differ by one frame, so
    a reversal leaves one extra frame of the old direction -- the +4 px tail in
    the round-26 boundary report, reproduced rather than hand-waved.

    The model refuses to answer for frames it has no request for: "not recorded"
    is not "the action was hold".
    """

    def __init__(
        self,
        mask_latency: int = MASK_LATENCY_FRAMES,
        move_latency: int = MOVE_LATENCY_FRAMES,
    ) -> None:
        if mask_latency < 0 or move_latency < 0:
            raise ContractError("latencies must be non-negative")
        if mask_latency > move_latency:
            raise ContractError("the mask cannot lag the displacement")
        self.mask_latency = int(mask_latency)
        self.move_latency = int(move_latency)
        self._requests: dict[int, int] = {}

    def request(self, frame: int, action: int) -> ActionRequest:
        """Record an action requested at ``frame``; re-requesting a frame is an error."""
        request = ActionRequest(int(frame), int(action))
        previous = self._requests.get(request.frame)
        if previous is not None and previous != request.action:
            raise ContractError(
                f"frame {request.frame} already requested action {previous}, "
                f"cannot also request {request.action}"
            )
        self._requests[request.frame] = request.action
        return request

    def _at(self, frame: int, latency: int, what: str) -> int:
        """Action in force at ``frame`` given a request latency.

        Keys are *held*, not re-requested every frame: the action in force is the
        latest one requested at or before ``frame - latency``.  Asking about a
        frame older than every recorded request is an error -- "nothing was
        recorded" must never read as "the player was holding still".
        """
        target = int(frame) - latency
        candidates = [source for source in self._requests if source <= target]
        if not candidates:
            raise ContractError(
                f"no {what} action for frame {frame}: no request at or before "
                f"frame {target}; record the request before asking"
            )
        return self._requests[max(candidates)]

    def mask_at(self, frame: int) -> int:
        """Action held by the input mask during logical frame ``frame``."""
        return self._at(frame, self.mask_latency, "mask")

    def applied_at(self, frame: int) -> int:
        """Action that actually displaces the player during frame ``frame``."""
        return self._at(frame, self.move_latency, "displacement")

    def effective_frame(self, request: ActionRequest) -> int:
        """First frame in which the requested action moves the player."""
        return request.frame + self.move_latency

    def hold_frames(self, requests: Sequence[ActionRequest]) -> list[int]:
        """Logical frames each distinct action run stayed in force.

        Measured on the *displacement* stage, so a change requested at ``F``
        starts displacing at ``F + move_latency``.  Re-requesting the action
        already in force does not start a new run.  The final run is left open
        (``-1``) because the future is unknown, not because it lasted zero frames.
        """
        if not requests:
            return []
        ordered = sorted(requests, key=lambda item: item.frame)
        for left, right in zip(ordered, ordered[1:]):
            if left.frame == right.frame:
                raise ContractError(f"duplicate request frame {left.frame}")
        runs: list[tuple[int, int]] = []
        for item in ordered:
            start = item.frame + self.move_latency
            if runs and runs[-1][0] == item.action:
                continue
            if runs and start <= runs[-1][1]:
                raise ContractError(
                    f"requests at frames {runs[-1][1] - self.move_latency} and "
                    f"{item.frame} start displacing at the same frame"
                )
            runs.append((item.action, start))
        lengths = [later[1] - earlier[1] for earlier, later in zip(runs, runs[1:])]
        lengths.append(-1)
        return lengths


# ---------------------------------------------------------------------------
# One decision transition
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class EnvStepResult:
    """What the environment reports after executing one requested action."""

    next_observation: Any
    next_frame: int
    frames: int
    reward: float
    termination: Termination = Termination.NONE
    next_value: float | None = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if int(self.frames) <= 0:
            raise ContractError(f"frames must be > 0, got {self.frames!r}")
        if int(self.next_frame) < 0:
            raise ContractError(f"next_frame must be >= 0, got {self.next_frame!r}")
        if not isinstance(self.termination, Termination):
            raise ContractError(
                f"termination must be a Termination, got {self.termination!r}"
            )
        if not isinstance(self.reward, (int, float)) or self.reward != self.reward:
            raise ContractError(f"reward must be a finite number, got {self.reward!r}")


@dataclass
class PolicyStep:
    """A policy decision and, once executed, its outcome.

    ``observation`` is ``s_t``: the exact actor input the action was sampled
    from.  The post-step observation lives only in ``result``, which is why a
    learner cannot accidentally train on ``s_{t+1}`` paired with ``a_t``.
    """

    observation: Any
    action: int
    log_prob: float
    value: float
    frame: int
    episode: int
    hidden: Any = None
    result: EnvStepResult | None = None
    #: The actor's legal action history at ``s_t`` (see ``v380.context``).
    #: Stored with the step so training conditions on the same numbers that
    #: sampling did, instead of reconstructing them from the label sequence.
    context: Any = None

    def attach(self, result: EnvStepResult) -> None:
        if self.result is not None:
            raise ContractError("step already has a result; do not overwrite evidence")
        if result.next_frame != self.frame + int(result.frames):
            raise ContractError(
                f"frame bookkeeping mismatch: s_t frame {self.frame} + "
                f"{result.frames} frames != next_frame {result.next_frame}"
            )
        self.result = result

    @property
    def frames(self) -> int:
        if self.result is None:
            raise ContractError("step has not been executed yet")
        return int(self.result.frames)

    @property
    def termination(self) -> Termination:
        if self.result is None:
            raise ContractError("step has not been executed yet")
        return self.result.termination

    @property
    def trainable(self) -> bool:
        return self.result is not None and self.result.termination.trainable

    def discount(self, gamma_frame: float) -> float:
        """``gamma_frame ** frames`` for this decision's real frame span."""
        return discount_for(gamma_frame, self.frames)


def discount_for(gamma_frame: float, frames: int) -> float:
    """Per-decision discount from a per-logical-frame discount."""
    _check_gamma(gamma_frame)
    if int(frames) <= 0:
        raise ContractError(f"frames must be > 0, got {frames!r}")
    return float(gamma_frame) ** int(frames)


def _check_gamma(gamma_frame: float) -> None:
    if not (0.0 < float(gamma_frame) <= 1.0):
        raise ContractError(f"gamma_frame must be in (0, 1], got {gamma_frame!r}")


# ---------------------------------------------------------------------------
# Advantages
# ---------------------------------------------------------------------------
def gae(
    rewards: Sequence[float],
    values: Sequence[float],
    frames: Sequence[int],
    terminations: Sequence[Termination],
    *,
    gamma_frame: float,
    lam: float,
    last_value: float | None = None,
) -> tuple[list[float], list[float]]:
    """Generalised advantage estimation over decisions of unequal length.

    ``values[t]`` is ``V(s_t)``; ``last_value`` is ``V(s_T)`` of the state after
    the final decision.  A decision ending in a real terminal does not bootstrap;
    a truncation does, from the *actual* next state; an abort is rejected because
    it must never be trained on.

    With ``frames[t] == 1`` and ``lam == 1`` this reduces to the textbook GAE.
    """
    _check_gamma(gamma_frame)
    if not (0.0 <= float(lam) <= 1.0):
        raise ContractError(f"lam must be in [0, 1], got {lam!r}")
    n = len(rewards)
    if not (len(values) == len(frames) == len(terminations) == n):
        raise ContractError("rewards/values/frames/terminations must align")
    if n == 0:
        return [], []

    advances = [float(v) for v in values] + [
        0.0 if last_value is None else float(last_value)
    ]
    advantages = [0.0] * n
    running = 0.0
    for t in reversed(range(n)):
        termination = terminations[t]
        if termination is Termination.ABORT:
            raise ContractError(f"decision {t} ended in a protocol abort; drop it")
        delta_frames = int(frames[t])
        if delta_frames <= 0:
            raise ContractError(f"decision {t} has non-positive frames")
        gamma = float(gamma_frame) ** delta_frames
        if termination is Termination.TERMINAL:
            # A real terminal has no future value: bootstrap and lambda carry-over
            # both stop here, whatever V(s_T) happens to be.
            bootstrap_value = 0.0
            running = 0.0
        else:
            bootstrap_value = advances[t + 1]
            decay = (float(gamma_frame) * float(lam)) ** delta_frames
            running = decay * running
        delta = rewards[t] + gamma * bootstrap_value - advances[t]
        running = delta + running
        advantages[t] = running
    returns = [adv + adv_value for adv, adv_value in zip(advantages, advances[:n])]
    return advantages, returns


def normalise(advantages: Sequence[float], *, eps: float = 1e-8) -> list[float]:
    """Zero-mean / unit-variance advantages; a constant vector maps to zeros."""
    if not advantages:
        return []
    mean = sum(advantages) / len(advantages)
    var = sum((value - mean) ** 2 for value in advantages) / len(advantages)
    scale = var ** 0.5
    if scale < eps:
        return [0.0 for _ in advantages]
    return [(value - mean) / scale for value in advantages]


# ---------------------------------------------------------------------------
# Episode / sequence bookkeeping
# ---------------------------------------------------------------------------
def group_by_episode(steps: Iterable[PolicyStep]) -> dict[int, list[PolicyStep]]:
    """Bucket executed steps by episode, preserving frame order."""
    episodes: dict[int, list[PolicyStep]] = {}
    for step in steps:
        if step.result is None:
            raise ContractError("cannot group an unexecuted step")
        episodes.setdefault(step.episode, []).append(step)
    for episode, items in episodes.items():
        items.sort(key=lambda item: item.frame)
        for previous, current in zip(items, items[1:]):
            assert previous.result is not None
            if previous.result.next_frame != current.frame:
                raise ContractError(
                    f"episode {episode}: step at frame {current.frame} does not "
                    f"continue the step that ended at {previous.result.next_frame}"
                )
    return episodes


@dataclass(frozen=True)
class SequenceSpan:
    """A contiguous training window inside one episode."""

    episode: int
    start: int
    length: int
    burn_in: int

    @property
    def supervised_start(self) -> int:
        return self.start + self.burn_in

    @property
    def supervised_length(self) -> int:
        return self.length - self.burn_in


def plan_sequences(
    episodes: Mapping[int, Sequence[Any]],
    *,
    length: int,
    burn_in: int,
) -> list[SequenceSpan]:
    """Cut contiguous windows that never cross an episode boundary.

    ``burn_in`` frames are replayed only to warm the recurrent state, so a window
    must be strictly longer than the burn-in, otherwise nothing is learned from
    it.  Short episodes are kept as one shorter window (never padded across
    episodes, which would leak a different episode's history into the hidden
    state).
    """
    if length <= 0:
        raise ContractError("length must be > 0")
    if burn_in < 0 or burn_in >= length:
        raise ContractError("0 <= burn_in < length is required")
    spans: list[SequenceSpan] = []
    for episode in sorted(episodes):
        items = episodes[episode]
        total = len(items)
        if total <= burn_in:
            continue
        if total <= length:
            spans.append(SequenceSpan(episode, 0, total, burn_in))
            continue
        start = 0
        while start + length <= total:
            spans.append(SequenceSpan(episode, start, length, burn_in))
            start += length
        tail = total - start
        if tail > burn_in:
            spans.append(SequenceSpan(episode, start, tail, burn_in))
    return spans


def hidden_reset_mask(
    spans: Sequence[SequenceSpan],
    episodes: Mapping[int, Sequence[Any]],
) -> list[list[bool]]:
    """Per-window ``reset`` flags: ``True`` only at a window's first row.

    Every window starts from a zero hidden state -- including the second window of
    an episode -- because reusing the state from a window that has already been
    optimised would mix a stale computation graph into the current one.
    """
    masks: list[list[bool]] = []
    for span in spans:
        items = episodes[span.episode]
        row = [False] * span.length
        row[0] = True
        if span.length != len(items[span.start : span.start + span.length]):
            raise ContractError("span does not cover the rows it claims")
        masks.append(row)
    return masks
