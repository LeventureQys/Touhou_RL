"""E1 correctness probe: the judging half, with no game, no files and no network.

v3.9.0 Stage A2 has to answer boolean questions about the *live* fence
environment: does one ``step`` consume exactly the requested logical frames, at
which frame is a sent mask consumed, how far behind the mask does the player
actually move, what is the real frame-span distribution, do death / budget /
abort stay distinct terminations, does a restart return the same starting state,
and does a long session keep holding.  Every answer must be auditable later, so
the *judging* lives here as pure functions over numbers the CLI collected;
``tools/rl/v390_probe.py`` owns the process, the sampler and the files.

The ``ok`` of each check is a fixed rule, not a judgement call: the thresholds
below come from the A2 task book (§3.2, plus the v2 revision of the termination
rules) and are not tuned to make a run pass.  The ``detail`` keys are likewise
fixed, because the acceptance report quotes them field by field.

``displacement_latency`` is the seventh check and the one addition to the task
book's list: the frozen task identity must not claim "mask 1 frame + displacement
1 frame" while only the mask half was ever measured, so the displacement half is
measured by the same probe rather than inherited from
``v380.contracts.ActuationModel``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

#: The checks, in the order the report lists them.
CHECK_NAMES: tuple[str, ...] = (
    "step_semantics",
    "action_latency",
    "displacement_latency",
    "frame_span",
    "termination_three_way",
    "restart_consistency",
    "long_run_stability",
)

#: Decision period the probe requests.  Frozen equal to
#: ``touhou_rl.v380.contracts.DEFAULT_PERIOD_FRAMES``; that equality is asserted
#: by the unit suite so the two cannot drift apart silently.
PROBE_PERIOD_FRAMES = 2

#: The seven gameplay bits a TH08 GUI input mask carries (``spec.BTN_*``):
#: shoot, bomb, focus, up, down, left, right.  Same mask as
#: ``touhou_rl.input_evidence.CONTROL_MASK``; duplicated here so this module
#: stays free of the process-memory imports that ``touhou_rl.spec`` performs.
CONTROL_MASK = 0x01 | 0x02 | 0x04 | 0x10 | 0x20 | 0x40 | 0x80

#: Minimum sample counts, from the A2 task book.
MIN_STEP_SAMPLES = 100
MIN_LATENCY_SAMPLES = 20
MIN_RESTART_SAMPLES = 3
MIN_LONG_RUN_MINUTES = 30.0

#: Exact-span rate a step semantics run must reach.
MIN_EXACT_RATE = 0.95

#: Overshoot above this many frames is a lost decision, not sampler slack.
MAX_TOLERATED_OVERSHOOT = 2

#: Errors are reported per case; these are the four names that must all appear.
TERMINATION_CASES: tuple[str, ...] = (
    "death_continuous",
    "death_terminal",
    "budget",
    "abort",
)

#: A death must cost at least this much against a non-death decision.  In
#: continuous mode a death does not end the episode, so the *reward* is the only
#: evidence that it happened and was charged.
MIN_DEATH_PENALTY = 0.5

#: Displacement counts as motion above this many pixels per logical frame.
MIN_DISPLACEMENT_PX = 0.5

MIN_DISPLACEMENT_SAMPLES = 10

#: Accepted median for the displacement latency; the design assumes 2 (mask at
#: F+1, movement at F+2) and 3 is the slack the protocol allows.
DISPLACEMENT_MEDIAN_RANGE = (1.0, 3.0)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile of ``values``; empty input gives ``0.0``.

    Deterministic on purpose: the report quotes these numbers and a second run
    over the same data must produce the same digits.
    """
    ordered = sorted(float(value) for value in values)
    if not ordered:
        return 0.0
    if len(ordered) == 1:
        return ordered[0]
    if q <= 0.0:
        return ordered[0]
    if q >= 1.0:
        return ordered[-1]
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return ordered[low]
    weight = position - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _histogram(values: Sequence[int]) -> dict[str, int]:
    """Counts keyed by ``str(int)`` so the JSON round trip is lossless."""
    counts: dict[str, int] = {}
    for value in values:
        key = str(int(value))
        counts[key] = counts.get(key, 0) + 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))


@dataclass(frozen=True)
class CheckResult:
    """One check's verdict plus the numbers it was derived from."""

    name: str
    ok: bool
    detail: dict
    note: str = ""

    def __post_init__(self) -> None:
        if self.name not in CHECK_NAMES:
            raise ValueError(f"unknown check name {self.name!r}")
        if not isinstance(self.detail, dict):
            raise TypeError(f"detail must be a dict, got {type(self.detail).__name__}")
        if not isinstance(self.ok, bool):
            raise TypeError(f"ok must be a bool, got {type(self.ok).__name__}")

    def to_json(self) -> dict:
        return {
            "name": self.name,
            "ok": bool(self.ok),
            "detail": dict(self.detail),
            "note": self.note,
        }


# ---------------------------------------------------------------------------
# 1. step semantics
# ---------------------------------------------------------------------------
def check_step_semantics(spans: Sequence[int], requested: int) -> CheckResult:
    """One ``step`` must consume exactly ``requested`` logical frames.

    ``spans`` are the game's own ``advancedFrames`` values, never the request.
    ``overshoot_le_2`` is sampler slack (a retried sample acknowledges a ticket,
    so the game legitimately moves on); more than that is a lost decision.
    A non-positive span is a desync and is reported as ``zero``.
    """
    requested = int(requested)
    if requested <= 0:
        raise ValueError(f"requested must be > 0, got {requested!r}")
    values = [int(span) for span in spans]
    n = len(values)
    exact = sum(1 for value in values if value == requested)
    overshoots = [value - requested for value in values if value > requested]
    overshoot_le_2 = sum(1 for extra in overshoots if extra <= MAX_TOLERATED_OVERSHOOT)
    overshoot_gt_2 = sum(1 for extra in overshoots if extra > MAX_TOLERATED_OVERSHOOT)
    zero = sum(1 for value in values if value <= 0)
    exact_rate = (exact / n) if n else 0.0
    detail = {
        "n": n,
        "requested": requested,
        "exact": exact,
        "overshoot_le_2": overshoot_le_2,
        "overshoot_gt_2": overshoot_gt_2,
        "zero": zero,
        "max_span": max(values) if values else 0,
        "exact_rate": exact_rate,
    }
    ok = n >= MIN_STEP_SAMPLES and exact_rate >= MIN_EXACT_RATE and overshoot_gt_2 == 0 and zero == 0
    problems = []
    if n < MIN_STEP_SAMPLES:
        problems.append(f"n={n} < {MIN_STEP_SAMPLES}")
    if exact_rate < MIN_EXACT_RATE:
        problems.append(f"exact_rate={exact_rate:.4f} < {MIN_EXACT_RATE}")
    if overshoot_gt_2:
        problems.append(f"overshoot_gt_2={overshoot_gt_2}")
    if zero:
        problems.append(f"zero_spans={zero}")
    return CheckResult("step_semantics", ok, detail, "; ".join(problems))


# ---------------------------------------------------------------------------
# 2. action latency
# ---------------------------------------------------------------------------
def _latency_of(sent: int, observed: Sequence[int]) -> int | None:
    """1-based distance to the first frame whose reported mask contains ``sent``.

    ``observed[0]`` is the first logical frame presented *after* the keys were
    set, so a latency of 1 means "consumed on the next frame" -- the value
    ``v380.contracts.MASK_LATENCY_FRAMES`` claims.  A zero mask cannot be
    distinguished from "no keys held", so it never counts as a match.
    """
    if sent == 0:
        return None
    for index, value in enumerate(observed):
        if (int(value) & sent) == sent:
            return index + 1
    return None


def check_action_latency(samples: Sequence[dict]) -> CheckResult:
    """How far behind the sent mask the game's own input readback runs.

    Each sample is ``{'sent': int, 'observed': [int, ...]}`` where ``observed[i]``
    is ``gui_input_current`` of the i-th logical frame after the decision.  The
    mask must be *consumed* (all sent bits present), which is the same test
    ``v380.fence_env.mask_ok`` applies; extra bits are tolerated because the game
    may latch a menu/skip bit.
    """
    latencies: list[int] = []
    unknown = 0
    for sample in samples:
        sent = int(sample["sent"])
        observed = [int(value) for value in sample.get("observed", [])]
        latency = _latency_of(sent, observed)
        if latency is None:
            unknown += 1
        else:
            latencies.append(latency)
    n = len(samples)
    median = percentile(latencies, 0.5)
    p90 = percentile(latencies, 0.9)
    detail = {
        "n": n,
        "latency_histogram": _histogram(latencies),
        "median": median,
        "p90": p90,
        "unknown": unknown,
    }
    ok = (
        n >= MIN_LATENCY_SAMPLES
        and unknown == 0
        and 1.0 <= median <= 2.0
        and p90 <= 3.0
    )
    problems = []
    if n < MIN_LATENCY_SAMPLES:
        problems.append(f"n={n} < {MIN_LATENCY_SAMPLES}")
    if unknown:
        problems.append(f"unknown={unknown}")
    if not 1.0 <= median <= 2.0:
        problems.append(f"median={median:.3f} outside [1, 2]")
    if p90 > 3.0:
        problems.append(f"p90={p90:.3f} > 3")
    return CheckResult("action_latency", ok, detail, "; ".join(problems))


# ---------------------------------------------------------------------------
# 3. displacement latency
# ---------------------------------------------------------------------------
#: ``direction -> (axis, sign)``; screen coordinates are +x right, +y down.
DISPLACEMENT_AXES: dict[str, tuple[int, int]] = {
    "up": (1, -1),
    "down": (1, 1),
    "left": (0, -1),
    "right": (0, 1),
}


def displacement_latency(direction: str, deltas: Sequence[Sequence[float]]) -> int | None:
    """First frame, counted from the key frame, whose motion matches ``direction``.

    ``deltas[i]`` is ``position(F+i+1) - position(F+i)`` where ``F`` is the frame
    the keys were set at, so ``deltas[0]`` covers ``F -> F+1`` and a return of
    ``2`` means "the player starts moving during F+2" -- the second half of
    ``v380.contracts.ActuationModel``'s "mask 1 frame + displacement 1 frame".
    Motion in the *old* direction is ignored: the model says it keeps moving for
    one more frame, and that is what this filter is for.
    """
    if direction not in DISPLACEMENT_AXES:
        raise ValueError(f"unknown direction {direction!r}")
    axis, sign = DISPLACEMENT_AXES[direction]
    for index, delta in enumerate(deltas):
        value = float(delta[axis]) * sign
        if value >= MIN_DISPLACEMENT_PX:
            return index + 1
    return None


def check_displacement_latency(samples: Sequence[dict]) -> CheckResult:
    """When the player actually starts moving after a direction is pressed.

    Each sample is ``{'direction': str, 'deltas': [[dx, dy], ...]}``; a sample
    that could not be taken (the player was dying, spawning or against a wall)
    carries ``{'skipped': True, 'reason': str}`` and is counted, never guessed.
    """
    latencies: list[int] = []
    no_motion = 0
    skipped = 0
    for sample in samples:
        if sample.get("skipped"):
            skipped += 1
            continue
        latency = displacement_latency(
            str(sample.get("direction", "")), sample.get("deltas") or []
        )
        if latency is None:
            no_motion += 1
        else:
            latencies.append(latency)
    n = len(latencies)
    median = percentile(latencies, 0.5)
    p90 = percentile(latencies, 0.9)
    low, high = DISPLACEMENT_MEDIAN_RANGE
    detail = {
        "n": n,
        "histogram": _histogram(latencies),
        "median": median,
        "p90": p90,
        "no_motion": no_motion,
        "skipped": skipped,
    }
    ok = n >= MIN_DISPLACEMENT_SAMPLES and no_motion == 0 and low <= median <= high
    problems = []
    if n < MIN_DISPLACEMENT_SAMPLES:
        problems.append(f"n={n} < {MIN_DISPLACEMENT_SAMPLES}")
    if no_motion:
        problems.append(f"no_motion={no_motion}")
    if not low <= median <= high:
        problems.append(f"median={median:.3f} outside [{low:g}, {high:g}]")
    return CheckResult("displacement_latency", ok, detail, "; ".join(problems))


# ---------------------------------------------------------------------------
# 4. frame span distribution
# ---------------------------------------------------------------------------
def check_frame_span(spans: Sequence[int]) -> CheckResult:
    """Descriptive span distribution; the only threshold is "enough samples".

    A3 and the economics report quote this histogram, so it is deliberately not
    given a pass/fail threshold beyond the sample count: inventing one here would
    be inventing a requirement the protocol never froze.
    """
    values = [int(span) for span in spans]
    n = len(values)
    total = sum(values)
    detail = {
        "n": n,
        "histogram": _histogram(values),
        "mean": (total / n) if n else 0.0,
        "p50": percentile(values, 0.5),
        "p99": percentile(values, 0.99),
        "overshoot_rate": (
            sum(1 for value in values if value > PROBE_PERIOD_FRAMES) / n if n else 0.0
        ),
    }
    ok = n >= MIN_STEP_SAMPLES
    note = "" if ok else f"n={n} < {MIN_STEP_SAMPLES}"
    return CheckResult("frame_span", ok, detail, note)


# ---------------------------------------------------------------------------
# 5. termination three-way
# ---------------------------------------------------------------------------
def check_termination_three_way(cases: Sequence[dict]) -> CheckResult:
    """Death, decision-budget and protocol abort must not impersonate each other.

    Death is measured twice, because the two modes mean different things:

    * ``death_continuous`` (``death_terminates=False``) -- a death does **not**
      end the episode, so requiring ``TERMINAL`` here would be a rule that can
      never pass.  What must hold is that the death was observed
      (``deaths_max >= 1``), that its penalty was charged against a non-death
      decision (``reward_at_death - reward_no_death <= -0.5``), and that the row
      was recorded.  ``termination == 'none'`` is the *correct* value.
    * ``death_terminal`` (``death_terminates=True``) -- the first death must end
      the episode with ``TERMINAL`` and that very row must be in the recorder,
      which is exactly what separates a terminal from a truncation.

    ``budget`` must be a truncation that carries a bootstrap value, and ``abort``
    must not be recorded at all.  Anything labelled otherwise is an error, so a
    run that relabels an abort as a truncation cannot pass.

    A ``budget`` case's ``bootstrap`` is the critic's ``V(s_T)``; ``0.0`` is a
    *real* value (the probe's fixed actor scores zero) and only ``None`` means
    "no bootstrap was provided".  The two are distinguished with ``is not None``,
    the same rule ``v380.contracts`` applies.
    """
    grouped: dict[str, list[dict]] = {name: [] for name in TERMINATION_CASES}
    errors: list[str] = []
    for case in cases:
        name = str(case.get("case", ""))
        if name not in grouped:
            errors.append(f"unknown case {name!r}")
            continue
        grouped[name].append(case)

    detail: dict[str, Any] = {}
    for name in TERMINATION_CASES:
        items = grouped[name]
        problems: list[str] = []
        if not items:
            problems.append(f"missing case: {name}")
        if name == "death_continuous":
            rewards_at = [item.get("reward_at_death") for item in items]
            rewards_without = [item.get("reward_no_death") for item in items]
            penalty: list[float | None] = []
            for at, without in zip(rewards_at, rewards_without):
                penalty.append(
                    None if at is None or without is None else float(at) - float(without)
                )
            for index, item in enumerate(items):
                label = f"{name}[{index}]"
                if item.get("death_observed") is not True:
                    problems.append(f"{label}: no death observed")
                if int(item.get("deaths_max", 0)) < 1:
                    problems.append(f"{label}: deaths_max={item.get('deaths_max')!r} < 1")
                value = penalty[index]
                if value is None:
                    problems.append(
                        f"{label}: reward_at_death/reward_no_death not both recorded"
                    )
                elif value > -MIN_DEATH_PENALTY:
                    problems.append(
                        f"{label}: death penalty {value:+.3f} is not <= "
                        f"-{MIN_DEATH_PENALTY:g}"
                    )
                if item.get("recorded") is not True:
                    problems.append(f"{label}: not recorded")
            detail[name] = {
                "n": len(items),
                "death_observed": [bool(item.get("death_observed")) for item in items],
                "deaths_max": [int(item.get("deaths_max", 0)) for item in items],
                "reward_at_death": rewards_at,
                "reward_no_death": rewards_without,
                "penalty": penalty,
                "terminations": [str(item.get("termination", "")) for item in items],
                "recorded": [bool(item.get("recorded")) for item in items],
                "problems": problems,
            }
        elif name == "death_terminal":
            for index, item in enumerate(items):
                label = f"{name}[{index}]"
                if str(item.get("termination", "")) != "terminal":
                    problems.append(
                        f"{label}: termination {item.get('termination')!r} != 'terminal'"
                    )
                if item.get("recorded") is not True:
                    problems.append(f"{label}: terminal row not recorded")
                until = item.get("decisions_until_death")
                if not isinstance(until, int) or until < 1:
                    problems.append(
                        f"{label}: decisions_until_death={until!r} is not a positive int"
                    )
            detail[name] = {
                "n": len(items),
                "terminations": [str(item.get("termination", "")) for item in items],
                "recorded": [bool(item.get("recorded")) for item in items],
                "decisions_until_death": [item.get("decisions_until_death") for item in items],
                "problems": problems,
            }
        elif name == "budget":
            for index, item in enumerate(items):
                label = f"{name}[{index}]"
                if str(item.get("termination", "")) != "truncated":
                    problems.append(
                        f"{label}: termination {item.get('termination')!r} != 'truncated'"
                    )
                if item.get("recorded") is not True:
                    problems.append(f"{label}: not recorded")
                if item.get("bootstrap") is None:
                    problems.append(f"{label}: truncation without bootstrap")
            detail[name] = {
                "n": len(items),
                "terminations": [str(item.get("termination", "")) for item in items],
                "recorded": [bool(item.get("recorded")) for item in items],
                "bootstraps": [item.get("bootstrap") for item in items],
                "rewards": [float(item.get("reward", 0.0) or 0.0) for item in items],
                "problems": problems,
            }
        else:
            for index, item in enumerate(items):
                label = f"{name}[{index}]"
                if str(item.get("termination", "")) != "abort":
                    problems.append(
                        f"{label}: termination {item.get('termination')!r} != 'abort'"
                    )
                if item.get("recorded") is not False:
                    problems.append(f"{label}: abort was recorded")
            detail[name] = {
                "n": len(items),
                "terminations": [str(item.get("termination", "")) for item in items],
                "recorded": [bool(item.get("recorded")) for item in items],
                "bootstraps": [item.get("bootstrap") for item in items],
                "rewards": [float(item.get("reward", 0.0) or 0.0) for item in items],
                "problems": problems,
            }
        errors.extend(problems)
    detail["errors"] = errors
    ok = not errors and all(len(grouped[name]) >= 1 for name in TERMINATION_CASES)
    return CheckResult("termination_three_way", ok, detail, "; ".join(errors))


# ---------------------------------------------------------------------------
# 6. restart consistency
# ---------------------------------------------------------------------------
RESTART_FIXED_FIELDS: tuple[str, ...] = ("stage", "lives", "bombs", "power")
RESTART_TOLERATED_FIELDS: tuple[str, ...] = ("stage_frames",)


def check_restart_consistency(snapshots: Sequence[dict]) -> CheckResult:
    """Every restart must land on the same declared entry point.

    ``stage_frames`` is expected to differ: the relaunch reaches the first
    accepted sample after a different number of menu frames.  Everything else --
    stage, lives, bombs, power -- is part of the task identity and must be
    identical, compared exactly (no tolerance: these are integers and one decimal
    of ``lives``).
    """
    n = len(snapshots)
    fields = RESTART_FIXED_FIELDS + RESTART_TOLERATED_FIELDS
    ranges: dict[str, list[Any]] = {}
    varying: list[str] = []
    for field in fields:
        values = [snapshot.get(field) for snapshot in snapshots]
        present = [value for value in values if value is not None]
        if not present:
            ranges[field] = [None, None]
            continue
        low = min(present)
        high = max(present)
        ranges[field] = [low, high]
        if low != high:
            varying.append(field)
    detail = {"n": n, "varying_fields": varying, "ranges": ranges}
    forbidden = [field for field in varying if field in RESTART_FIXED_FIELDS]
    ok = n >= MIN_RESTART_SAMPLES and not forbidden
    problems = []
    if n < MIN_RESTART_SAMPLES:
        problems.append(f"n={n} < {MIN_RESTART_SAMPLES}")
    if forbidden:
        problems.append("varying identity fields: " + ",".join(forbidden))
    return CheckResult("restart_consistency", ok, detail, "; ".join(problems))


# ---------------------------------------------------------------------------
# 6. long-run stability
# ---------------------------------------------------------------------------
def check_long_run_stability(events: Sequence[dict], *, minutes: float) -> CheckResult:
    """A session must keep holding, keep its own pid and keep its own clock.

    Each event is ``{'t': float, 'aborts': int, 'frame': int, 'pid_ok': bool,
    'hold_alive': bool, 'decisions': int}``, sampled about twice a second:
    ``aborts`` and ``decisions`` are cumulative counters, ``t`` is seconds since
    the session started, and ``frame`` is a *monotone* logic-frame counter (the
    CLI folds the counter it restarts at every documented relaunch into an
    offset, so a remaining regression is a real desync and not a relaunch).
    ``minutes`` is the requested duration, so ``minutes=3`` can never be reported
    as a 30-minute pass.
    """
    values = [dict(event) for event in events]
    minutes = float(minutes)
    n = len(values)
    aborts = max((int(event.get("aborts", 0)) for event in values), default=0)
    pid_mismatch = sum(1 for event in values if not bool(event.get("pid_ok", False)))
    hold_dead = sum(1 for event in values if not bool(event.get("hold_alive", False)))
    frames = [int(event.get("frame", 0)) for event in values]
    frame_regressions = sum(
        1 for previous, current in zip(frames, frames[1:]) if current < previous
    )
    decisions = max((int(event.get("decisions", 0)) for event in values), default=0)
    stamps = [float(event.get("t", 0.0)) for event in values]
    span_s = (max(stamps) - min(stamps)) if stamps else 0.0
    decisions_per_s = (decisions / span_s) if span_s > 0 else 0.0
    detail = {
        "minutes": minutes,
        "n": n,
        "aborts": aborts,
        "pid_mismatch": pid_mismatch,
        "hold_dead": hold_dead,
        "frame_regressions": frame_regressions,
        "decisions": decisions,
        "decisions_per_s": decisions_per_s,
    }
    ok = (
        minutes >= MIN_LONG_RUN_MINUTES
        and aborts == 0
        and pid_mismatch == 0
        and hold_dead == 0
        and frame_regressions == 0
        and decisions > 0
    )
    problems = []
    if minutes < MIN_LONG_RUN_MINUTES:
        problems.append(f"minutes={minutes:g} < {MIN_LONG_RUN_MINUTES:g}")
    if aborts:
        problems.append(f"aborts={aborts}")
    if pid_mismatch:
        problems.append(f"pid_mismatch={pid_mismatch}")
    if hold_dead:
        problems.append(f"hold_dead={hold_dead}")
    if frame_regressions:
        problems.append(f"frame_regressions={frame_regressions}")
    if decisions <= 0:
        problems.append("no decisions executed")
    return CheckResult("long_run_stability", ok, detail, "; ".join(problems))


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------
def summarise(results: Sequence[CheckResult]) -> dict:
    """Machine-readable roll-up of whatever checks actually ran."""
    checks = [result.to_json() for result in results]
    failed = [result.name for result in results if not result.ok]
    return {
        "schema": 1,
        "checks": checks,
        "all_ok": not failed,
        "failed": failed,
    }
