"""Interaction-cost decomposition for E1 (v3.9.0, SubStage A3).

One decision costs time in eight places, and without splitting them apart a
throughput number cannot be improved -- only guessed at.  This module holds the
splitting rules and nothing that needs a game:

* :class:`PhaseTimer` accumulates microsecond samples per phase and reports
  nearest-rank percentiles;
* :class:`TimedSampler` / :class:`TimedKeyboard` are **transparent** proxies: the
  sample they return is the very object the wrapped sampler returned (``is``
  identity, not a copy), and every unknown attribute is forwarded so nothing in
  ``FenceStepEnv`` or ``FenceFrameSampler`` has to know that it is being timed;
* :func:`hold_last_us` reads the game's own frame cost out of a sample's
  telemetry, which is what makes ``render`` attributable instead of inferred;
* :func:`decisions_per_s`, :func:`extrapolate` and :func:`phase_share` turn the
  samples into the numbers the economics report is judged on.

The phase definitions are part of the contract, so they live here as data
(:data:`PHASE_DEFINITIONS`) and are printed into ``e1-economics.md``: a report
that only shows labels would not be checkable.

Everything is offline-testable; ``touhou_rl/tests/test_v390_timing.py`` does not
start the game.
"""

from __future__ import annotations

import math
import time
from typing import Any, Callable, Mapping, Sequence

#: The eight phases.  Order is the order they are reported in; it is part of the
#: contract because the report and the JSON both list all eight.
PHASES: tuple[str, ...] = (
    "restart",  # rig.restart()
    "render",  # the game's own reported hold_last_us (one frame's compute + draw)
    "sample",  # sampler.next() total minus render
    "keyboard",  # session.keyboard.set_keys() / release_all()
    "inference",  # actor.act()
    "update",  # updater.update()
    "disk",  # writing checkpoints / jsonl
    "overhead",  # env.step() total minus render - sample - keyboard
)

#: Human-readable definition of each phase, printed verbatim into the report.
PHASE_DEFINITIONS: dict[str, str] = {
    "restart": (
        "one rig.restart() wall clock (relaunch + re-enter the same stage); "
        "0 when no restart happened"
        " | measured: the timer wraps rig.restart"
    ),
    "render": (
        "the game's own report of how long one frame took before it held "
        "(compute + draw), from telemetry.hold_last_us"
        " | measured: read out of every sampler sample"
    ),
    "sample": (
        "sampler.next() total minus render: IPC wake-up, pixel copy, state read"
        " | measured: the TimedSampler proxy"
    ),
    "keyboard": (
        "session.keyboard.set_keys() and release_all()"
        " | measured: the TimedKeyboard proxy"
    ),
    "inference": (
        "one actor.act(...) forward pass, tensor preparation included"
        " | measured: the CLI wraps the call"
    ),
    "update": (
        "one PPO update over the accumulated rollout windows"
        " | measured: the CLI wraps the call"
    ),
    "disk": (
        "writing the run's jsonl trace and the report files"
        " | measured: the CLI wraps the I/O"
    ),
    "overhead": (
        "env.step() total minus render, sample and keyboard: observation "
        "conversion, masking, task classification, bookkeeping"
        " | measured: difference"
    ),
}

#: Microseconds per second, spelled out so the conversions are greppable.
MICRO = 1_000_000.0

#: Reference rate used by :func:`extrapolate` for the second hour estimate.
TARGET_DECISIONS_PER_S = 100.0


def _percentile(ordered: Sequence[float], percent: float) -> float:
    """Nearest-rank percentile of an already sorted sequence.

    Nearest-rank, no interpolation: with n=1 every percentile is the single
    sample; with n=100 and samples 1..100 the p50/p90/p99 are exactly 50/90/99.
    Chosen over interpolation because these are wall-clock samples whose
    interesting value is "the worst 1% of decisions", which has to be an observed
    sample rather than a synthesized one.
    """
    n = len(ordered)
    if n == 0:
        return 0.0
    rank = int(math.ceil(float(percent) / 100.0 * n))
    index = min(n, max(1, rank)) - 1
    return float(ordered[index])


class PhaseTimer:
    """Accumulate one duration sample per phase, in microseconds."""

    def __init__(self) -> None:
        self._samples: dict[str, list[float]] = {phase: [] for phase in PHASES}
        #: Running sums, kept incrementally so a caller can ask mid-run without
        #: re-summing a list that grows by one entry per decision.
        self._totals: dict[str, float] = {phase: 0.0 for phase in PHASES}

    # -- recording -------------------------------------------------------
    def add(self, phase: str, us: float) -> None:
        """Record one sample for ``phase``.

        Raises ``ValueError`` when ``phase`` is not in :data:`PHASES` and when the
        duration is negative.  A non-finite duration is refused as well: ``NaN``
        would poison every mean and percentile downstream while still comparing
        as "not negative".
        """
        if phase not in self._samples:
            raise ValueError(f"unknown phase {phase!r}; expected one of {PHASES}")
        value = float(us)
        if not math.isfinite(value):
            raise ValueError(f"phase {phase!r}: duration must be finite, got {us!r}")
        if value < 0.0:
            raise ValueError(f"phase {phase!r}: duration must be >= 0 us, got {us!r}")
        self._samples[phase].append(value)
        self._totals[phase] += value

    # -- inspection ------------------------------------------------------
    def as_samples(self) -> dict[str, list[float]]:
        """A copy of every phase's samples; mutating it changes nothing here."""
        return {phase: list(values) for phase, values in self._samples.items()}

    def totals(self) -> dict[str, float]:
        """Sum per phase (all eight keys, 0.0 where nothing was measured)."""
        return dict(self._totals)

    def summary(self) -> dict[str, dict]:
        """``{phase: {n, total_us, mean_us, p50_us, p90_us, p99_us}}`` for all phases."""
        out: dict[str, dict] = {}
        for phase in PHASES:
            values = self._samples[phase]
            ordered = sorted(values)
            n = len(ordered)
            total = self._totals[phase]
            out[phase] = {
                "n": n,
                "total_us": float(total),
                "mean_us": float(total / n) if n else 0.0,
                "p50_us": _percentile(ordered, 50.0),
                "p90_us": _percentile(ordered, 90.0),
                "p99_us": _percentile(ordered, 99.0),
            }
        return out

    def total_us(self) -> float:
        return float(sum(self._totals.values()))


def hold_last_us(sample: Any) -> float | None:
    """The game's reported frame cost of ``sample``, or ``None`` if unusable.

    ``None`` covers all three ways the field can fail to be a number we may use:
    no telemetry, no attribute, and a negative value.  The caller counts those as
    ``missing_render`` instead of silently treating them as zero time.
    """
    telemetry = getattr(sample, "telemetry", None)
    if telemetry is None:
        return None
    value = getattr(telemetry, "hold_last_us", None)
    if value is None:
        return None
    try:
        measured = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(measured) or measured < 0.0:
        return None
    return measured


class TimedSampler:
    """Proxy sampler: times ``next()`` and splits it into ``render`` + ``sample``.

    The returned object is the wrapped sampler's own object (``is`` identity):
    callers keep their duck-typed samples, and no timing code can accidentally
    become a data path.
    """

    #: Samples whose ``telemetry.hold_last_us`` was missing or negative: their
    #: ``render`` component was recorded as 0, so ``render`` is under-measured by
    #: exactly as much as this counter says.
    missing_render: int
    #: Samples whose ``hold_last_us`` exceeded the whole measured ``next()``
    #: window (two clocks disagreeing).  Their ``sample`` component is recorded as
    #: exactly 0; this counter keeps them from being invisible.
    implausible_render: int

    def __init__(
        self,
        sampler: Any,
        timer: PhaseTimer,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._inner = sampler
        self._timer = timer
        self._clock = clock
        self.missing_render = 0
        self.implausible_render = 0

    def next(self, *args: Any, **kwargs: Any) -> Any:
        start = self._clock()
        sample = self._inner.next(*args, **kwargs)
        elapsed_us = (self._clock() - start) * MICRO
        if elapsed_us < 0.0:  # a clock that went backwards is not evidence of speed
            elapsed_us = 0.0
        render_us = hold_last_us(sample)
        if render_us is None:
            self.missing_render += 1
            render_us = 0.0
        elif render_us > elapsed_us:
            # The game claims the frame cost more than the whole tick took.  The
            # two clocks cannot both be right, so the render share is clamped to
            # the measured window and ``sample`` becomes exactly 0 rather than
            # negative -- and the event is counted so the run can be discounted.
            self.implausible_render += 1
            render_us = elapsed_us
        self._timer.add("render", render_us)
        self._timer.add("sample", elapsed_us - render_us)
        return sample

    def __getattr__(self, name: str) -> Any:
        # Only reached when normal attribute lookup fails.  AttributeError from
        # the wrapped object must propagate unchanged: a typo has to look like a
        # missing attribute, not like a working proxy.
        try:
            inner = object.__getattribute__(self, "_inner")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(inner, name)


class TimedKeyboard:
    """Proxy keyboard: times ``set_keys`` and ``release_all``, forwards the rest."""

    def __init__(
        self,
        keyboard: Any,
        timer: PhaseTimer,
        *,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        self._inner = keyboard
        self._timer = timer
        self._clock = clock

    def _timed(self, name: str, args: tuple, kwargs: dict) -> Any:
        start = self._clock()
        try:
            return getattr(self._inner, name)(*args, **kwargs)
        finally:
            elapsed_us = (self._clock() - start) * MICRO
            self._timer.add("keyboard", elapsed_us if elapsed_us > 0.0 else 0.0)

    def set_keys(self, keys: Any) -> Any:
        return self._timed("set_keys", (keys,), {})

    def release_all(self) -> Any:
        return self._timed("release_all", (), {})

    def __getattr__(self, name: str) -> Any:
        try:
            inner = object.__getattribute__(self, "_inner")
        except AttributeError:
            raise AttributeError(name) from None
        return getattr(inner, name)


def decisions_per_s(decisions: int, wall_s: float) -> float:
    """Decisions per wall-clock second.  ``wall_s <= 0`` raises ``ValueError``."""
    wall = float(wall_s)
    if not math.isfinite(wall) or wall <= 0.0:
        raise ValueError(f"wall_s must be > 0, got {wall_s!r}")
    count = int(decisions)
    if count < 0:
        raise ValueError(f"decisions must be >= 0, got {decisions!r}")
    return float(count) / wall


def extrapolate(decisions_per_s_value: float, *, budget_decisions: int) -> dict:
    """Hours the decision budget needs at the measured rate.

    ``hours_for_budget`` is the budget divided by the measured rate;
    ``hours_at_target_100`` is the same budget at a flat 100 decisions/s, kept as
    the second column of the report so "how much faster would we have to be" is a
    number and not an adjective.
    """
    rate = float(decisions_per_s_value)
    if not math.isfinite(rate) or rate <= 0.0:
        raise ValueError(f"decisions_per_s must be > 0, got {decisions_per_s_value!r}")
    budget = int(budget_decisions)
    if budget <= 0:
        raise ValueError(f"budget_decisions must be > 0, got {budget_decisions!r}")
    return {
        "decisions_per_s": rate,
        "budget_decisions": budget,
        "hours_for_budget": budget / rate / 3600.0,
        "hours_at_target_100": budget / TARGET_DECISIONS_PER_S / 3600.0,
    }


def phase_share(totals: Mapping[str, float]) -> dict[str, float]:
    """Each phase's share of the summed time; all eight keys, sum of 1.0.

    A total of 0 has no shares: that is a ``ValueError`` rather than eight
    ``NaN`` values that would then be written into a report and compared.
    """
    values: dict[str, float] = {}
    for phase in PHASES:
        value = float(totals.get(phase, 0.0))
        if not math.isfinite(value) or value < 0.0:
            raise ValueError(f"phase {phase!r}: total must be finite and >= 0, got {value!r}")
        values[phase] = value
    total = float(sum(values.values()))
    if not math.isfinite(total) or total <= 0.0:
        raise ValueError(f"phase totals sum to {total!r}: shares are undefined")
    return {phase: value / total for phase, value in values.items()}
