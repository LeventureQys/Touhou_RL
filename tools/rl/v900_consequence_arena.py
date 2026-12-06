"""V900-03 batch b2 -- consequence-typed sampling, censored consequences, tie gradients.

Everything runs offline in the in-repo original training arena
(``touhou_rl.training_arena``): no real TH08 engine is started and no game asset is read.

What changed from b1
--------------------
b1 picked *risk* extremes (state-only ``gap8`` minimum / maximum) and measured consequences
inside a common observation window.  Its own report says why that failed: 16 points x 19
branches, 2,448 pairs, only 1,121 strict (45.8%), 4/16 points with all 18 actions tied,
70.4% of branches truncated by ``min_common_limit_frame=48``, and ``mean_best_set_size=9.0``
-- the pairwise target was fitted perfectly while 9 actions shared the top consequence and
``argmax`` stayed arbitrary.  b2 replaces each of those three choices:

1. **Consequence-typed point selection** (frozen before any b2 branch ran).  Candidates are
   enumerated with the 19-branch protocol and *kept only if the consequence table is
   resolved*: ``2 <= survivors <= 16`` (drops the all-die and all-survive saturated points)
   **and** at least two actions with different ``first_hit_frame`` (drops the step-function
   points whose death frame does not move).  Rejects are counted by reason and backfilled by
   the next candidate.  The per-root scan order, attempt budget and pre-screen thresholds
   were fixed on the disjoint calibration blocks ``9016-9047`` before the pool was touched.
   Candidate ordering uses the continuation trajectory itself (its death distance and its
   suffix clearance), never the b1 risk preset and never a branch outcome.
2. **Censored consequences.**  A branch that reaches the natural end is *right censored* at
   frame 216, not truncated at a common window.  Pairs where both branches resolve (both
   hit) form the strict-preference denominator; pairs containing a censored branch are
   reported separately as ``censored_pairs`` and excluded from that denominator.  The b1
   common-window measurement is kept as a secondary diagnostic.
3. **Tie-breaking gradient.**  Ties in the discrete consequence ``(survived_frames, success)``
   are broken by a continuous consequence value: the branch's own minimum static clearance
   over the states it actually passes through (a continuous "how much room did the policy
   have" term).  The primary pairwise target therefore ranks on
   ``(consequence_frame, clearance_margin)``; the secondary target is the b1-style
   strict-preference-only target.  The report gives the mean number of distinguishable
   actions inside the top tie group before and after.

Hard conditions (unchanged): continuation reproduces ``geometry_no_goal`` 4/12 + 2/12;
zero-intervention / repeat / enumerated traces agree on every point; actions 0 and 9 are
physically identical; the encoder equals ``tools/rl/v900_state_smoke.py::encode`` element by
element; ``sum(phases) == decisions_used``; and if the clear-preference fraction is still
below 50% the batch stops before training and only hands back diagnostics.

Closed loop and settlement are the b1 protocol: 3 independent inits, panel
``range(9100, 9112)`` x ``{train, holdout}``, references geometry_no_goal, geometry_full,
best_constant (action 5), constant 0, random and the frozen A arm; the strict gate is
>= 2/3 inits whose root-level paired difference versus geometry_no_goal has a 95% bootstrap
lower bound above zero in both families, reported for the 18-class and 17-class views with
the 17-class view decisive.

Budget: <= 60,000 original-arena decisions (<= 40,000 of them in point screening),
<= 2 h CPU, ``torch.set_num_threads(1)``, zero real engine episodes.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Event, Task, geometry_action  # noqa: E402
from touhou_rl.training_arena.scenarios import (  # noqa: E402
    HIGH, LOW, PLAYER_RADIUS, RADIUS, SCALE, TTL, VELOCITIES, VX, VY,
)

SCHEMA = "v900.consequence_arena/2"
BATCH = "V900-03/b2"
TOOL = "tools/rl/v900_consequence_arena.py"
POINTS_PATH = REPO / "configs" / "v900" / "v900_03b2_points.json"
POINTS_PATH_B1 = REPO / "configs" / "v900" / "v900_03_points.json"
SMOKE_PATH = REPO / "tools" / "rl" / "v900_state_smoke.py"
FROZEN_A_DIR = REPO / ".tmp_v900_V900-01_b1"
FROZEN_B1_RESULT = REPO / ".tmp_v900_V900-03_b1" / "consequence_arena.json"

# --- frozen panel -----------------------------------------------------------
TRAIN_ROOTS = tuple(range(9000, 9016))
POINT_ROOTS = tuple(range(9000, 9032))                 # training panel + its continuation
EVAL_ROOTS = tuple(range(9100, 9112))
CALIBRATION_ROOTS = tuple(range(9032, 9048))           # disjoint screening calibration
FAMILIES = ("train", "holdout")
TASK_NAME = "gate"
DIFFICULTY = 1
DECISION_FRAMES = 2
DURATION = 204 + 12 * DIFFICULTY                       # 216 game frames
EPISODE_DECISION_CAP = DURATION // DECISION_FRAMES + 1

# --- frozen encoder ---------------------------------------------------------
NEIGHBORS = 12
FEATURES = 2 + NEIGHBORS * 6                          # 74
ACTIONS = 18
MERGED_ACTION = 9                                     # VELOCITIES[9] == VELOCITIES[0]
REPRESENTATIVES = tuple(action for action in range(ACTIONS) if action != MERGED_ACTION)
SPAN = np.subtract(HIGH, LOW, dtype=np.float32)

# --- state-only candidate filter (unchanged from b1) ------------------------
FRAME_MIN, FRAME_MAX = 32, 168
MIN_ACTIVE_PROJECTILES = 16
CANDIDATE_STRIDE = 8

# --- b2 consequence-typed selection (frozen before the pool was screened) ---
TARGET_POINTS = 24
MIN_POINTS = 12
POINTS_PER_ROOT = 5
ATTEMPTS_PER_ROOT = 8
POINT_SEPARATION = 16
MIN_SURVIVORS = 2                                     # >  1: drop the all-die saturation
MAX_SURVIVORS = 16                                    # < 17: drop the all-survive saturation
MIN_DISTINCT_HIT_FRAMES = 2                           # drop step-function points
SCREEN_CAP_DECISIONS = 40000
PREFILTER_MARGIN_PX = 10.0                            # continuation trajectory is comfortable
IMMEDIATE_DEATH_FRAMES = 8                            # trajectory dies at once -> all die
DEATH_BAND = (16, 48)                                 # calibration: best accept per decision
DEATH_CENTRE = 30
MARGIN_SENTINEL = 999.0                               # no live projectile on the whole branch
PREFILTER = "continuation_comfortable"
IMMEDIATE = "immediate_death"
PROBE_SURVIVE = "probe_actions_survive"
REASON_ALL_DIE = "all_die_saturated"
REASON_ALL_SURVIVE = "all_survive_saturated"
REASON_SINGLE_FRAME = "single_hit_frame"
REASON_SEPARATION = "separation"
REASON_POINT_CAP = "root_point_cap"
REASON_ATTEMPTS = "root_attempts"
REASON_ACCEPT = "accept"

# --- frozen learner recipe --------------------------------------------------
HIDDEN = (64, 64)
FIT_UPDATES = 600
FIT_BATCH = 128
FIT_LR = 0.003
INITS = (0, 1, 2)
BOOTSTRAP_RESAMPLES = 50000
BOOTSTRAP_SEED = 20261128
README_GATE_MIN_INITS = 2
INFORMATION_STOP_THRESHOLD = 0.5

# --- frozen references ------------------------------------------------------
BEST_CONSTANT_ACTION = 5                              # V900-01 constant selection
MAJORITY_FLOOR_REFERENCE = 0.6765                     # V900-01 A-label floor, 18-class
EXPECTED_GEOMETRY_NO_GOAL = {"train": 4, "holdout": 2}
EXPECTED_GEOMETRY_FULL = {"train": 12, "holdout": 12}
EXPECTED_BEST_CONSTANT = {"train": 0, "holdout": 0}
EXPECTED_A_ARM = {
    "inits": [0, 1, 2],
    "fit_top1": [0.8200231194496155, 0.7847222089767456, 0.7638888955116272],
    "success": {"train": [0, 1, 0], "holdout": [0, 0, 0]},
    "source": ".tmp_v900_V900-01_b1/state_smoke_seed{0,1,2}.json",
}
B1_REFERENCE = {"batch": "V900-03/b1", "clear_fraction_18": 0.4609375,
                "pairs_strict_18": 1121, "informative18": 2432,
                "mean_best_set_size_17": 9.0,
                "distinguishable_in_best_set_17": 1.0,
                "truncation_fraction": 0.704, "points": 16}

TOTAL_DECISIONS = 60000
CPU_LIMIT_SECONDS = 2 * 3600.0
VELOCITY_TABLE_SHA = hashlib.sha256(
    np.ascontiguousarray(VELOCITIES, dtype=np.int32).tobytes()).hexdigest()


class BudgetExceeded(RuntimeError):
    """Raised when the hard decision budget or the per-episode guard is hit."""


class BatchStopped(RuntimeError):
    """Raised when a preregistered hard condition fails before the batch can run."""


class Budget:
    """Hard decision counter with per-phase attribution and an episode guard."""

    def __init__(self, limit: int = TOTAL_DECISIONS,
                 episode_cap: int = EPISODE_DECISION_CAP):
        self.limit = int(limit)
        self.episode_cap = int(episode_cap)
        self.used = 0
        self.phase = "idle"
        self.episodes = 0
        self.by_phase: dict[str, int] = {}
        self.times: dict[str, float] = {}
        self.exhausted = False
        self._in_episode = 0
        self._mark = 0.0

    @property
    def remaining(self) -> int:
        return self.limit - self.used

    @contextlib.contextmanager
    def phases(self, name: str):
        previous = self.phase
        self.phase = name
        self._mark = time.perf_counter()
        try:
            yield
        finally:
            self.times[name] = self.times.get(name, 0.0) + (time.perf_counter() - self._mark)
            self.phase = previous

    def start_episode(self) -> None:
        if self._in_episode:
            raise RuntimeError("previous episode did not terminate cleanly")
        self.episodes += 1

    def end_episode(self) -> None:
        self._in_episode = 0

    def spend(self) -> None:
        if self.used >= self.limit:
            self.exhausted = True
            raise BudgetExceeded(self.phase)
        self.used += 1
        self._in_episode += 1
        self.by_phase[self.phase] = self.by_phase.get(self.phase, 0) + 1
        if self._in_episode > self.episode_cap:
            self.exhausted = True
            raise BudgetExceeded(f"{self.phase}:episode_cap")

    def report_phases(self) -> tuple[list[dict], bool]:
        names = sorted(set(self.by_phase) | set(self.times))
        rows = [{"phase": name, "decisions": int(self.by_phase.get(name, 0)),
                 "seconds": float(self.times.get(name, 0.0))} for name in names]
        total = sum(int(self.by_phase.get(name, 0)) for name in names)
        return rows, bool(total == self.used)


# ---------------------------------------------------------------------------
# identity helpers
# ---------------------------------------------------------------------------
def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray, dtype=np.float32) -> str:
    return hashlib.sha256(
        np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def git_identity() -> dict:
    record = {}
    for key, command in (("branch", ["git", "rev-parse", "--abbrev-ref", "HEAD"]),
                         ("head", ["git", "rev-parse", "HEAD"])):
        try:
            record[key] = subprocess.run(command, cwd=REPO, capture_output=True, text=True,
                                         timeout=10, check=False).stdout.strip()
        except Exception as error:  # pragma: no cover - defensive
            record[key] = f"unavailable: {type(error).__name__}"
    return record


# ---------------------------------------------------------------------------
# frozen encoder (must equal tools/rl/v900_state_smoke.py::encode)
# ---------------------------------------------------------------------------
def encode(arena: Arena) -> np.ndarray:
    """Byte-for-byte reimplementation of ``tools/rl/v900_state_smoke.py::encode``."""
    bullets = arena.projectiles[arena.projectiles[:, TTL] > 0]
    delta = (bullets[:, :2] - arena.position) / SPAN
    order = np.argsort((delta * delta).sum(axis=1), kind="stable")[:NEIGHBORS]
    local = np.zeros((NEIGHBORS, 6), dtype=np.float32)
    local[:len(order), :2] = delta[order]
    local[:len(order), 2:4] = bullets[order, VX:VY + 1] / (4 * SCALE)
    local[:len(order), 4] = bullets[order, RADIUS] / SPAN[0]
    local[:len(order), 5] = 1
    position = (arena.position - LOW) / SPAN
    return np.concatenate((position, local.flatten())).astype(np.float32)


class NoGoalView:
    """TH08-observable whitelist view.

    ``__slots__`` removes ``episode``, ``goal``, ``waves``, ``frame`` and ``duration``,
    so the continuation policy cannot read planning data even by mistake.
    """

    __slots__ = ("position", "projectiles")

    def __init__(self, arena: Arena) -> None:
        self.position = arena.position
        self.projectiles = arena.projectiles


def safety_scores(position: np.ndarray, projectiles: np.ndarray) -> np.ndarray:
    """Per-action minimum projected clearance (reference safety term, no goal)."""
    horizon = np.arange(1, 16, dtype=np.int32)
    player = np.clip(
        position + VELOCITIES[:, None, :] * horizon.clip(max=6)[None, :, None], LOW, HIGH
    )
    bullets = projectiles[projectiles[:, TTL] > 0]
    safety = np.zeros(len(VELOCITIES))
    if len(bullets):
        forecast = bullets[None, :, :2] + horizon[:, None, None] * bullets[None, :, VX:VY + 1]
        distance = np.linalg.norm(player[:, :, None, :] - forecast, axis=-1)
        clearance = distance - bullets[None, None, :, RADIUS] - PLAYER_RADIUS
        clearance = np.where(horizon[:, None] <= bullets[:, TTL], clearance, 24 * SCALE)
        safety = np.clip(clearance.min(axis=(1, 2)) / SCALE, -10, 14)
    return safety


def continuation_action(arena: Arena) -> int:
    """The frozen continuation policy: ``argmax(safety * 4)`` on the whitelist view."""
    view = NoGoalView(arena)
    return int(np.argmax(safety_scores(view.position, view.projectiles) * 4))


def static_gap8(position: np.ndarray, projectiles: np.ndarray) -> float:
    """State-only 8-frame clearance with the player held at its current position."""
    active = projectiles[projectiles[:, TTL] > 0]
    if not len(active):
        return float("inf")
    steps = np.arange(1, 9, dtype=np.int32)
    future = active[None, :, :2] + steps[:, None, None] * active[None, :, VX:VY + 1]
    distance = np.linalg.norm(future - position[None, None, :], axis=-1)
    clearance = distance - active[None, :, RADIUS] - PLAYER_RADIUS
    clearance = np.where(steps[:, None] <= active[None, :, TTL], clearance, np.inf)
    value = clearance.min(axis=0).min()
    return float(value) / SCALE if np.isfinite(value) else float("inf")


def digest_state(arena: Arena) -> str:
    """Physical simulation state after one decision."""
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(arena.position, dtype=np.int32).tobytes())
    digest.update(np.ascontiguousarray(arena.projectiles, dtype=np.int32).tobytes())
    digest.update(np.asarray(
        [arena.frame, arena.progress, arena.cooldown, arena.shield,
         int(arena.outcome), int(arena.events)], dtype=np.int64).tobytes())
    return digest.hexdigest()


def trace_sha256(trace: list[str]) -> str:
    return hashlib.sha256("\n".join(trace).encode("ascii")).hexdigest()


def event_names(bits: int) -> list[str]:
    return [event.name.lower() for event in Event if event & bits]


def finite(value: float, fallback: float = MARGIN_SENTINEL) -> float:
    return float(value) if math.isfinite(value) else float(fallback)


# ---------------------------------------------------------------------------
# branch rollouts (censored consequence + continuous clearance margin)
# ---------------------------------------------------------------------------
def run_branch(budget: Budget, snapshot: dict, override: int | None,
               label: str | None = None) -> dict:
    """Roll out one branch: optional one-action override, then the same continuation.

    The branch records its own natural end, so its consequence is *censored* at 216 rather
    than truncated at a common window, plus the continuous tie-break value: the minimum
    static clearance over the states the branch actually passes through (the pre-step value
    of the fatal step is excluded for a hit branch, so a hit branch is scored on the room it
    had while it was still alive).
    """
    arena = Arena(pixels=False)
    arena.restore(snapshot)
    clearances: list[float] = []
    trace: list[str] = []
    events = 0
    decisions = 0
    first_hit: int | None = None
    first_action: int | None = None
    budget.start_episode()
    try:
        with budget.phases("branches"):
            if override is not None:
                budget.spend()
                clearances.append(static_gap8(arena.position, arena.projectiles))
                arena.step(int(override))
                decisions += 1
                first_action = int(override)
                events |= int(arena.get_events())
                trace.append(digest_state(arena))
                if arena.outcome == Event.HIT:
                    first_hit = int(arena.frame)
            while not arena.done:
                action = continuation_action(arena)
                if first_action is None:
                    first_action = int(action)
                budget.spend()
                clearances.append(static_gap8(arena.position, arena.projectiles))
                arena.step(action)
                decisions += 1
                events |= int(arena.get_events())
                trace.append(digest_state(arena))
                if first_hit is None and arena.outcome == Event.HIT:
                    first_hit = int(arena.frame)
    finally:
        budget.end_episode()
    if first_hit is not None and clearances:
        clearances = clearances[:-1]
    finite_clearances = [value for value in clearances if math.isfinite(value)]
    margin = (float(min(finite_clearances)) if finite_clearances
              else float(MARGIN_SENTINEL))
    if label is None:
        label = "zero_intervention" if override is None else f"action:{override}"
    censored = first_hit is None
    return {
        "label": label,
        "action": None if override is None else int(override),
        "first_action": first_action,
        "survived_frames": int(arena.frame),
        "first_hit_frame": first_hit,
        "censored": bool(censored),
        "consequence_frame": int(first_hit if first_hit is not None else DURATION),
        "clearance_margin": float(round(margin, 6)),
        "outcome": arena.outcome.name.lower(),
        "success": bool(arena.outcome == Event.SUCCESS),
        "events": int(events),
        "event_names": event_names(events),
        "decisions": decisions,
        "trace_sha256": trace_sha256(trace),
        "trace": trace,
    }


def branch_key(branch: dict) -> tuple[int, int]:
    """Discrete consequence order: survive longer first, success breaks a frame-216 tie."""
    return (int(branch["survived_frames"]), 1 if branch["success"] else 0)


def branch_rank(branch: dict) -> tuple[int, float]:
    """Continuous consequence order: censored frame first, then the clearance margin."""
    return (int(branch["consequence_frame"]), float(branch["clearance_margin"]))


def public_branch(branch: dict) -> dict:
    return {key: value for key, value in branch.items() if key != "trace"}


# ---------------------------------------------------------------------------
# point discovery and consequence-typed selection
# ---------------------------------------------------------------------------
def check_encode_parity(parity: dict, smoke, arena: Arena) -> None:
    if smoke is None:
        return
    mine = encode(arena)
    theirs = np.asarray(smoke.encode(arena), dtype=np.float32)
    parity["states_checked"] += 1
    difference = float(np.max(np.abs(mine - theirs))) if mine.size else 0.0
    parity["max_abs_diff"] = max(parity["max_abs_diff"], difference)
    parity["array_equal"] = bool(parity["array_equal"] and np.array_equal(mine, theirs))


def continuation_trajectory(budget: Budget, root: int, *, smoke=None,
                            parity: dict | None = None) -> dict:
    """Run the frozen continuation once from ``root`` and index every decision state.

    The trajectory also supplies the *selection-only* priors used to order candidates: its
    death frame (or the natural end) and, per decision, the minimum clearance over the
    remaining suffix.  Nothing here depends on a consequence branch, and the probe branch of
    b1's screening experiments is exactly this trajectory, so the pre-screen costs no
    extra decisions.
    """
    arena = Arena(pixels=False)
    arena.reset(int(root), Task(TASK_NAME, DIFFICULTY, "train"))
    rows: list[dict] = []
    budget.start_episode()
    try:
        with budget.phases("points:continuation"):
            while not arena.done:
                budget.spend()
                frame = int(arena.frame)
                rows.append({
                    "frame": frame,
                    "active": int(np.count_nonzero(arena.projectiles[:, TTL] > 0)),
                    "gap8": static_gap8(arena.position, arena.projectiles),
                    "action": continuation_action(arena),
                    "position": [int(value) for value in arena.position],
                    "snapshot": arena.snapshot(),
                    "state": encode(arena),
                })
                check_encode_parity(parity, smoke, arena)
                arena.step(rows[-1]["action"])
    finally:
        budget.end_episode()
    death_frame = int(arena.frame) if arena.outcome == Event.HIT else DURATION
    suffix = [0.0] * len(rows)
    running = math.inf
    for index in range(len(rows) - 1, -1, -1):
        value = rows[index]["gap8"]
        if math.isfinite(value):
            running = min(running, value)
        suffix[index] = running
    suffix = [float(value) if math.isfinite(value) else float(MARGIN_SENTINEL)
              for value in suffix]
    return {
        "root": int(root),
        "decisions": len(rows),
        "end_frame": int(arena.frame),
        "outcome": arena.outcome.name.lower(),
        "death_frame": int(death_frame),
        "survives": bool(arena.outcome != Event.HIT),
        "rows": rows,
        "suffix_margin": suffix,
    }


def candidate_priority(candidate: dict) -> tuple:
    """Frozen scan order: calibrated death-distance band first, then distance, then frame."""
    distance = candidate["death_distance"]
    if DEATH_BAND[0] <= distance < DEATH_BAND[1]:
        band = 0
        offset = abs(distance - DEATH_CENTRE)
    elif distance >= DEATH_BAND[1]:
        band = 1
        offset = float(distance)
    elif distance >= IMMEDIATE_DEATH_FRAMES:
        band = 2
        offset = abs(distance - DEATH_CENTRE)
    else:                                            # pragma: no cover - prefiltered earlier
        band = 3
        offset = float(IMMEDIATE_DEATH_FRAMES - distance)
    return (band, offset, candidate["frame"])


def screen_root(budget: Budget, trajectory: dict, root_result: dict, *,
                max_points: int = POINTS_PER_ROOT,
                max_attempts: int = ATTEMPTS_PER_ROOT,
                stop_at: int | None = None) -> list[dict]:
    """Screen one root's candidates and return the accepted consequence records."""
    rows = trajectory["rows"]
    suffix = trajectory["suffix_margin"]
    survives_root = trajectory["survives"]
    death_frame = trajectory["death_frame"]
    candidates: list[dict] = []
    for index, row in enumerate(rows):
        frame = row["frame"]
        if not FRAME_MIN <= frame <= FRAME_MAX:
            continue
        if (frame - FRAME_MIN) % CANDIDATE_STRIDE:
            continue
        if row["active"] < MIN_ACTIVE_PROJECTILES:
            continue
        distance = death_frame - frame
        candidates.append({
            "frame": frame,
            "active": row["active"],
            "gap8": finite(row["gap8"]),
            "gap8_finite": bool(math.isfinite(row["gap8"])),
            "action": row["action"],
            "position": row["position"],
            "suffix_margin": float(suffix[index]),
            "death_distance": int(distance),
            "snapshot": row["snapshot"],
            "state": row["state"],
        })
    ordered: list[dict] = []
    for candidate in candidates:
        if survives_root and candidate["suffix_margin"] >= PREFILTER_MARGIN_PX:
            root_result["rejections"][PREFILTER] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": PREFILTER})
            continue
        if (not survives_root
                and candidate["death_distance"] < IMMEDIATE_DEATH_FRAMES):
            root_result["rejections"][IMMEDIATE] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": IMMEDIATE})
            continue
        ordered.append(candidate)
    ordered.sort(key=candidate_priority)
    accepted: list[dict] = []
    attempts = 0
    planned: list[dict] = []
    for candidate in ordered:
        if stop_at is not None and budget.used >= stop_at:
            root_result["stopped_by_cap"] = True
            root_result["rejections"][REASON_ATTEMPTS] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": "screening_cap"})
            break
        if len(accepted) >= max_points:
            root_result["rejections"][REASON_POINT_CAP] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": REASON_POINT_CAP})
            continue
        if attempts >= max_attempts:
            root_result["rejections"][REASON_ATTEMPTS] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": REASON_ATTEMPTS})
            continue
        if any(abs(candidate["frame"] - other["frame"]) < POINT_SEPARATION
               for other in planned):
            root_result["rejections"][REASON_SEPARATION] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": REASON_SEPARATION})
            continue
        attempts += 1
        record = evaluate_candidate(budget, candidate, len(planned),
                                    probe=bool(survives_root))
        root_result["enumerated"] += 1
        if record["reason"] != REASON_ACCEPT:
            root_result["rejections"][record["reason"]] += 1
            root_result["discards"].append({"frame": candidate["frame"],
                                            "reason": record["reason"],
                                            "survivors": record["survivors"],
                                            "distinct_hit_frames":
                                                record["distinct_hit_frames"]})
            continue
        planned.append(candidate)
        root_result["discards"].append({"frame": candidate["frame"],
                                        "reason": REASON_ACCEPT,
                                        "survivors": record["survivors"],
                                        "distinct_hit_frames":
                                            record["distinct_hit_frames"]})
        accepted.append({**candidate, "branches": record["branches"],
                         "survivors": record["survivors"],
                         "distinct_hit_frames": record["distinct_hit_frames"]})
    return accepted


def enumerate_branches(budget: Budget, snapshot: dict, *,
                       probe_actions: tuple[int, ...] = ()) -> dict[int, dict]:
    """One branch per distinct first action; actions 0 and 9 share a branch.

    ``probe_actions`` are enumerated first.  When every probe action survives to the natural
    end the candidate is returned with ``probe_passed=True`` and the remaining actions are
    not rolled out: a state whose cheapest escape and whose worst projected move both reach
    frame 216 is dominated by all-survive saturation (measured on the calibration blocks).
    """
    branches: dict[int, dict] = {}
    with budget.phases("branches"):
        for action in probe_actions:
            if action not in branches:
                branches[action] = run_branch(budget, snapshot, action)
        if probe_actions and all(branch["censored"] for branch in branches.values()):
            return {"branches": branches, "probe_passed": True}
        for action in REPRESENTATIVES:
            if action not in branches:
                branches[action] = run_branch(budget, snapshot, action)
        branches[MERGED_ACTION] = branches[0]
    return {"branches": branches, "probe_passed": False}


def probe_actions_for(candidate: dict) -> tuple[int, ...]:
    """The two probe actions: standing still (0 == 9) and the worst projected move.

    Both are state-only choices of the frozen safety term, so they never read a consequence.
    """
    state = candidate["snapshot"]["state"]
    safety = safety_scores(state["position"], state["projectiles"])
    worst = int(np.argmin(safety))
    if worst == MERGED_ACTION:
        worst = 0
    return tuple(sorted({0, worst}))


def classify_candidate(frames_hit: list, survivors: int) -> str:
    """The frozen accept filter: 2 <= survivors <= 16 and >= 2 distinct hit frames."""
    if survivors < MIN_SURVIVORS:
        return REASON_ALL_DIE
    if survivors > MAX_SURVIVORS:
        return REASON_ALL_SURVIVE
    distinct = len({value for value in frames_hit if value is not None})
    if distinct < MIN_DISTINCT_HIT_FRAMES:
        return REASON_SINGLE_FRAME
    return REASON_ACCEPT


def evaluate_candidate(budget: Budget, candidate: dict, index: int, *,
                       probe: bool = False) -> dict:
    """Enumerate the 18 actions of one candidate and apply the frozen accept filter."""
    if probe:
        enumeration = enumerate_branches(budget, candidate["snapshot"],
                                         probe_actions=probe_actions_for(candidate))
        if enumeration["probe_passed"]:
            return {"index": int(index), "reason": PROBE_SURVIVE, "survivors": None,
                    "distinct_hit_frames": None, "frame": int(candidate["frame"]),
                    "branches": enumeration["branches"]}
        branches = enumeration["branches"]
    else:
        branches = enumerate_branches(budget, candidate["snapshot"])["branches"]
    frames_hit = [branches[action]["first_hit_frame"] for action in range(ACTIONS)]
    survivors = int(sum(1 for action in range(ACTIONS) if branches[action]["censored"]))
    distinct_hit_frames = len({value for value in frames_hit if value is not None})
    reason = classify_candidate(frames_hit, survivors)
    return {
        "index": int(index),
        "reason": reason,
        "survivors": survivors,
        "distinct_hit_frames": distinct_hit_frames,
        "frame": int(candidate["frame"]),
        "branches": branches,
    }


def consequence_pairs(branches: dict[int, dict], actions) -> dict:
    """Pairwise accounting for one point under the censored consequence metric."""
    resolved_strict: list[tuple[int, int]] = []
    resolved_tied: list[tuple[int, int]] = []
    censored_pairs: list[tuple[int, int]] = []
    survival_strict: list[tuple[int, int]] = []
    both_censored: list[tuple[int, int]] = []
    continuous_strict: list[tuple[int, int]] = []
    continuous_tied: list[tuple[int, int]] = []
    for left_index in range(len(actions)):
        for right_index in range(left_index + 1, len(actions)):
            left, right = actions[left_index], actions[right_index]
            a, b = branches[left], branches[right]
            if a["censored"] or b["censored"]:
                censored_pairs.append((left, right))
                if a["censored"] and b["censored"]:
                    both_censored.append((left, right))
                elif a["censored"] != b["censored"]:
                    survival_strict.append((left, right))
            elif a["consequence_frame"] == b["consequence_frame"]:
                resolved_tied.append((left, right))
            else:
                resolved_strict.append((left, right))
            rank_a, rank_b = branch_rank(a), branch_rank(b)
            if rank_a == rank_b:
                continuous_tied.append((left, right))
            else:
                winner, loser = ((left, right) if rank_a > rank_b else (right, left))
                continuous_strict.append((winner, loser))
    return {
        "resolved_strict": resolved_strict,
        "resolved_tied": resolved_tied,
        "censored_pairs": censored_pairs,
        "both_censored": both_censored,
        "survival_strict": survival_strict,
        "continuous_strict": continuous_strict,
        "continuous_tied": continuous_tied,
    }


def point_metrics(branches: dict[int, dict], actions) -> dict:
    """Discrete and continuous consequence structure of one point."""
    keys = [branch_key(branches[action]) for action in actions]
    ranks = [branch_rank(branches[action]) for action in actions]
    best = max(keys)
    best_set = [action for action, key in zip(actions, keys) if key == best]
    best_ranks = {branch_rank(branches[action]) for action in best_set}
    survivors = int(sum(1 for action in actions if branches[action]["censored"]))
    frames_hit = [branches[action]["first_hit_frame"] for action in actions]
    common_window = min(branches[action]["survived_frames"] for action in actions)
    return {
        "actions": len(actions),
        "survivors": survivors,
        "censored_actions": survivors,
        "distinct_hit_frames": len({value for value in frames_hit if value is not None}),
        "distinct_consequence_keys": len(set(keys)),
        "distinct_continuous_values": len(set(ranks)),
        "best_set": best_set,
        "best_set_size": len(best_set),
        "distinguishable_in_best_set": len(best_ranks),
        "common_limit_frame": int(common_window),
        "natural_end_frame": int(DURATION),
        "common_limit_is_natural_end": bool(common_window == DURATION),
        "branches_truncated_by_common_window": int(sum(
            1 for action in actions if branches[action]["survived_frames"] > common_window)),
        "branch_decisions": int(sum(branches[action]["decisions"] for action in actions)),
    }


def evaluate_point(budget: Budget, point: dict, index: int) -> dict:
    """Full consequence record of one accepted point, including the equivalence controls."""
    snapshot = point["snapshot"]
    with budget.phases("branches"):
        zero = run_branch(budget, snapshot, None)
        repeat = run_branch(budget, snapshot, int(point["action"]),
                            label="original_action_repeat")
    traces: dict[int, list[str]] = {}
    for action, branch in point["branches"].items():
        if "trace" in branch:
            traces[action] = branch.pop("trace")
    traces[MERGED_ACTION] = traces[0]
    zero_trace = zero.pop("trace")
    repeat_trace = repeat.pop("trace")
    original = int(point["action"])
    equivalence = {
        "continuation_action": original,
        "zero_first_action": zero["first_action"],
        "first_action_matches": bool(zero["first_action"] == original),
        "zero_decisions": int(zero["decisions"]),
        "repeat_decisions": int(repeat["decisions"]),
        "enumerated_decisions": int(point["branches"][original]["decisions"]),
        "zero_trace_sha256": trace_sha256(zero_trace),
        "repeat_trace_sha256": trace_sha256(repeat_trace),
        "enumerated_trace_sha256": trace_sha256(traces[original]),
        "zero_vs_repeat_equal": bool(zero_trace == repeat_trace),
        "zero_vs_enumerated_equal": bool(zero_trace == traces[original]),
        "final_records_equal": bool(
            zero["survived_frames"] == repeat["survived_frames"]
            == point["branches"][original]["survived_frames"]
            and zero["events"] == repeat["events"] == point["branches"][original]["events"]
            and zero["outcome"] == repeat["outcome"] == point["branches"][original]["outcome"]),
        "decisions_equal": bool(zero["decisions"] == repeat["decisions"]
                                == point["branches"][original]["decisions"]),
    }
    equivalence["passed"] = bool(
        equivalence["first_action_matches"]
        and equivalence["zero_vs_repeat_equal"] and equivalence["zero_vs_enumerated_equal"]
        and equivalence["final_records_equal"] and equivalence["decisions_equal"])
    alias = {
        "traces_equal": bool(traces[0] == traces[MERGED_ACTION]),
        "keys_equal": bool(branch_key(point["branches"][0])
                           == branch_key(point["branches"][MERGED_ACTION])),
        "decisions_equal": bool(point["branches"][0]["decisions"]
                                == point["branches"][MERGED_ACTION]["decisions"]),
    }
    alias["passed"] = bool(alias["traces_equal"] and alias["keys_equal"]
                           and alias["decisions_equal"])
    metrics18 = point_metrics(point["branches"], tuple(range(ACTIONS)))
    metrics17 = point_metrics(point["branches"], REPRESENTATIVES)
    record = {
        "index": int(index),
        "root": int(point["root"]),
        "frame": int(point["frame"]),
        "active": int(point["active"]),
        "gap8": float(point["gap8"]),
        "gap8_finite": bool(point["gap8_finite"]),
        "suffix_margin": float(point["suffix_margin"]),
        "death_distance": int(point["death_distance"]),
        "position": point["position"],
        "state_sha256": array_sha256(point["state"]),
        "continuation_action": original,
        "branches": [public_branch(point["branches"][action]) for action in range(ACTIONS)],
        "zero_intervention": public_branch(zero),
        "original_action_repeat": public_branch(repeat),
        "aggregate": metrics18,
        "aggregate_17": metrics17,
        "equivalence": equivalence,
        "alias_0_9": alias,
        "traces": {"branches": traces, "zero": zero_trace, "repeat": repeat_trace},
        "spend": int(metrics18["branch_decisions"] + zero["decisions"]
                     + repeat["decisions"]),
    }
    return record


# ---------------------------------------------------------------------------
# pairwise preferences and fitting
# ---------------------------------------------------------------------------
def build_preferences(records: list[dict]) -> dict:
    """Pairwise targets under the censored metric, in the 18-class and 17-class views."""
    continuous18: list[tuple[int, int, int]] = []
    censored18: list[tuple[int, int, int]] = []
    continuous17: list[tuple[int, int, int]] = []
    censored17: list[tuple[int, int, int]] = []
    totals = {view: {"pairs": 0, "resolved": 0, "strict": 0, "tied": 0, "censored": 0,
                     "both_censored": 0, "survival_strict": 0, "survival_eligible": 0,
                     "continuous_strict": 0, "continuous_tied": 0, "constructive": 0}
              for view in ("18", "17")}
    per_point = []
    for record in records:
        branches = {action: branch for action, branch in enumerate(record["branches"])}
        entry = {"index": record["index"], "root": record["root"], "frame": record["frame"],
                 "survivors": record["aggregate"]["survivors"],
                 "distinct_hit_frames": record["aggregate"]["distinct_hit_frames"]}
        for view, actions in (("18", tuple(range(ACTIONS))), ("17", REPRESENTATIVES)):
            pairs = consequence_pairs(branches, actions)
            resolved = len(pairs["resolved_strict"]) + len(pairs["resolved_tied"])
            totals[view]["pairs"] += len(actions) * (len(actions) - 1) // 2
            totals[view]["resolved"] += resolved
            totals[view]["strict"] += len(pairs["resolved_strict"])
            totals[view]["tied"] += len(pairs["resolved_tied"])
            totals[view]["censored"] += len(pairs["censored_pairs"])
            totals[view]["both_censored"] += len(pairs["both_censored"])
            totals[view]["survival_strict"] += (
                len(pairs["resolved_strict"]) + len(pairs["survival_strict"]))
            totals[view]["survival_eligible"] += (
                len(pairs["resolved_strict"]) + len(pairs["resolved_tied"])
                + len(pairs["survival_strict"]))
            totals[view]["continuous_strict"] += len(pairs["continuous_strict"])
            totals[view]["continuous_tied"] += len(pairs["continuous_tied"])
            if view == "18":
                totals[view]["constructive"] += int((0, MERGED_ACTION)
                                                    in pairs["resolved_tied"])
                continuous18.extend((record["index"], winner, loser)
                                    for winner, loser in pairs["continuous_strict"])
                censored18.extend((record["index"], winner, loser)
                                  for winner, loser in pairs["resolved_strict"])
            else:
                continuous17.extend((record["index"], winner, loser)
                                    for winner, loser in pairs["continuous_strict"])
                censored17.extend((record["index"], winner, loser)
                                  for winner, loser in pairs["resolved_strict"])
            entry[f"pairs_total_{view}"] = len(actions) * (len(actions) - 1) // 2
            entry[f"resolved_{view}"] = resolved
            entry[f"strict_{view}"] = len(pairs["resolved_strict"])
            entry[f"censored_{view}"] = len(pairs["censored_pairs"])
            entry[f"continuous_strict_{view}"] = len(pairs["continuous_strict"])
            entry[f"clear_fraction_{view}"] = (
                len(pairs["resolved_strict"]) / resolved if resolved else 0.0)
            entry[f"continuous_fraction_{view}"] = (
                len(pairs["continuous_strict"]) / entry[f"pairs_total_{view}"])
        per_point.append(entry)
    for view in ("18", "17"):
        bucket = totals[view]
        informative = bucket["resolved"]
        bucket["clear_fraction"] = bucket["strict"] / informative if informative else 0.0
        bucket["censored_fraction"] = (bucket["censored"] / bucket["pairs"]
                                       if bucket["pairs"] else 0.0)
        bucket["survival_clear_fraction"] = (
            bucket["survival_strict"] / bucket["survival_eligible"]
            if bucket["survival_eligible"] else 0.0)
        bucket["continuous_fraction"] = (bucket["continuous_strict"] / bucket["pairs"]
                                         if bucket["pairs"] else 0.0)
        bucket["information_sufficient"] = bool(informative and bucket["clear_fraction"]
                                               >= INFORMATION_STOP_THRESHOLD)
    counts = {
        "totals": totals,
        "pairs18": continuous18, "pairs17": continuous17,
        "censored18": censored18, "censored17": censored17,
        "per_point": per_point,
        "clear_fraction18": totals["18"]["clear_fraction"],
        "clear_fraction17": totals["17"]["clear_fraction"],
        "survival_clear_fraction18": totals["18"]["survival_clear_fraction"],
        "survival_clear_fraction17": totals["17"]["survival_clear_fraction"],
        "information_sufficient": bool(totals["18"]["information_sufficient"]
                                       and totals["17"]["information_sufficient"]),
        "information_threshold": INFORMATION_STOP_THRESHOLD,
    }
    return counts


def model_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(tensor.detach().numpy(), dtype=np.float32).tobytes())
    return digest.hexdigest()


def new_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(FEATURES, HIDDEN[0]), nn.ReLU(),
        nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
        nn.Linear(HIDDEN[1], ACTIONS),
    )


def fit_pairs(states: np.ndarray, pairs: list[tuple[int, int, int]], *, init: int,
              updates: int = FIT_UPDATES, batch: int = FIT_BATCH,
              objective: str = "pairwise_bradley_terry") -> tuple[nn.Module, dict]:
    """Bradley-Terry pairwise objective over the given action preferences."""
    state_tensor = torch.from_numpy(np.stack(states)).float()
    index = torch.tensor([pair[0] for pair in pairs], dtype=torch.long)
    winner = torch.tensor([pair[1] for pair in pairs], dtype=torch.long)
    loser = torch.tensor([pair[2] for pair in pairs], dtype=torch.long)
    torch.manual_seed(init)
    model = new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(init)

    @torch.no_grad()
    def metrics() -> dict:
        logits = model(state_tensor)
        difference = (logits[index, winner] - logits[index, loser])
        return {
            "loss": float(-nn.functional.logsigmoid(difference).mean().item()),
            "pairwise_accuracy": float((difference > 0).float().mean().item()),
            "pairs": int(len(pairs)),
        }

    before = metrics()
    started = time.perf_counter()
    for _ in range(updates):
        sample = torch.randint(len(pairs), (min(batch, len(pairs)),), generator=generator)
        logits = model(state_tensor[index[sample]])
        difference = (logits.gather(1, winner[sample, None]).squeeze(1)
                      - logits.gather(1, loser[sample, None]).squeeze(1))
        loss = -nn.functional.logsigmoid(difference).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - started
    model.eval()
    return model, {
        "objective": objective,
        "recipe": {"features": FEATURES, "hidden": list(HIDDEN), "lr": FIT_LR,
                   "batch": int(min(batch, len(pairs))), "updates": int(updates),
                   "optimizer": "Adam", "loss": "-logsigmoid(score[win]-score[lose])",
                   "seed": int(init)},
        "pairs": int(len(pairs)),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "updates": int(updates),
        "wall_clock_seconds": seconds,
        "before": before,
        "after": metrics(),
        "weights_sha256": model_digest(model),
    }


def fit_bc(states: np.ndarray, labels: np.ndarray, *, init: int,
           updates: int = FIT_UPDATES, batch: int = FIT_BATCH) -> tuple[nn.Module, dict]:
    """The frozen A-arm recipe: cross entropy, Adam 3e-3, hidden [64, 64]."""
    state_tensor = torch.from_numpy(np.stack(states)).float()
    target = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    torch.manual_seed(init)
    model = new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(init)

    def view(prediction: torch.Tensor, label: torch.Tensor) -> dict:
        top1_18 = float((prediction == label).float().mean().item())
        prediction_17 = torch.where(prediction == MERGED_ACTION,
                                    torch.zeros_like(prediction), prediction)
        label_17 = torch.where(label == MERGED_ACTION, torch.zeros_like(label), label)
        top1_17 = float((prediction_17 == label_17).float().mean().item())
        counts = torch.bincount(label, minlength=ACTIONS)
        merged = torch.bincount(label_17, minlength=ACTIONS)
        return {
            "top1": top1_18, "top1_18": top1_18, "top1_17": top1_17,
            "majority_share_18": float(counts.max().item() / counts.sum().item()),
            "majority_share_17": float(merged.max().item() / merged.sum().item()),
            "majority_action_18": int(counts.argmax()),
            "majority_action_17": int(merged.argmax()),
            "predicted_histogram": [int(value) for value in
                                    torch.bincount(prediction, minlength=ACTIONS).tolist()],
        }

    @torch.no_grad()
    def metrics() -> dict:
        logits = model(state_tensor)
        record = view(logits.argmax(dim=-1), target)
        record["loss"] = float(nn.functional.cross_entropy(logits, target).item())
        return record

    before = metrics()
    started = time.perf_counter()
    for _ in range(updates):
        sample = torch.randint(len(target), (min(batch, len(target)),), generator=generator)
        loss = nn.functional.cross_entropy(model(state_tensor[sample]), target[sample])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - started
    model.eval()
    return model, {
        "objective": "cross_entropy",
        "recipe": {"features": FEATURES, "hidden": list(HIDDEN), "lr": FIT_LR,
                   "batch": int(min(batch, len(target))), "updates": int(updates),
                   "optimizer": "Adam", "loss": "cross_entropy", "seed": int(init)},
        "rows": int(len(target)),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "updates": int(updates),
        "wall_clock_seconds": seconds,
        "before": before,
        "after": metrics(),
        "weights_sha256": model_digest(model),
    }


def fit_view_metrics(model: nn.Module, states: np.ndarray, records: list[dict],
                     view: str) -> dict:
    """Multi-solution top-1, tie-group size and the continuous tie gradient per point."""
    state_tensor = torch.from_numpy(np.stack(states)).float()
    with torch.inference_mode():
        logits = model(state_tensor)
        prediction = logits.argmax(dim=-1).numpy()
    if view == "17":
        prediction = np.where(prediction == MERGED_ACTION, 0, prediction)
        key = "aggregate_17"
    else:
        key = "aggregate"
    best_sets = [sorted(record[key]["best_set"]) for record in records]
    sizes = [record[key]["best_set_size"] for record in records]
    distinguishable = [record[key]["distinguishable_in_best_set"] for record in records]
    distinct_all = [record[key]["distinct_continuous_values"] for record in records]
    canonical = [int(best[0]) for best in best_sets]
    total = len(records)
    top1_set = float(np.mean([int(prediction[index] in best_sets[index])
                              for index in range(total)]))
    top1_strict = float(np.mean([int(prediction[index] == canonical[index])
                                 for index in range(total)]))
    histogram = np.bincount(canonical, minlength=ACTIONS).astype(np.int64)
    majority_action = int(histogram.argmax())
    majority_share = float(histogram.max() / total)
    coverage = np.zeros(ACTIONS, dtype=np.int64)
    for index in range(total):
        coverage[best_sets[index]] += 1
    majority_floor_set = float(coverage.max() / total)
    predicted_histogram = np.bincount(prediction, minlength=ACTIONS).astype(np.int64)
    return {
        "view": view,
        "points": int(total),
        "top1_strict": top1_strict,
        "top1_set": top1_set,
        "canonical_best_actions": canonical,
        "best_sets": best_sets,
        "mean_best_set_size": float(np.mean(sizes)),
        "mean_distinguishable_in_best_set": float(np.mean(distinguishable)),
        "mean_distinct_continuous_all": float(np.mean(distinct_all)),
        "tie_gradient": {
            "before_mean_tie_group_size": float(np.mean(sizes)),
            "before_mean_distinguishable": 1.0,
            "after_mean_distinguishable": float(np.mean(distinguishable)),
        },
        "label_histogram": histogram.tolist(),
        "majority_action": majority_action,
        "majority_share": majority_share,
        "majority_floor_strict": majority_share,
        "majority_floor_set": majority_floor_set,
        "predicted_histogram": predicted_histogram.tolist(),
        "predicted_action0_share": float(predicted_histogram[0] / total),
        "predicted_action9_share": float(predicted_histogram[MERGED_ACTION] / total),
    }


def mlp_policy(model: nn.Module, *, merge_zero_nine: bool):
    def policy(arena: Arena) -> int:
        state = encode(arena)
        with torch.inference_mode():
            action = int(model(torch.from_numpy(state)).argmax().item())
        if merge_zero_nine and action == MERGED_ACTION:
            return 0
        return action
    return policy


# ---------------------------------------------------------------------------
# closed-loop evaluation
# ---------------------------------------------------------------------------
def run_episode(budget: Budget, seed: int, family: str, policy) -> dict:
    arena = Arena(pixels=False)
    arena.reset(int(seed), Task(TASK_NAME, DIFFICULTY, family))
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    first_hit: int | None = None
    budget.start_episode()
    try:
        while not arena.done:
            budget.spend()
            action = int(policy(arena))
            if not 0 <= action < ACTIONS:
                raise ValueError(f"action {action} outside 0..{ACTIONS - 1}")
            histogram[action] += 1
            arena.step(action)
            if first_hit is None and arena.outcome == Event.HIT:
                first_hit = int(arena.frame)
    finally:
        budget.end_episode()
    return {
        "seed": int(seed),
        "family": family,
        "outcome": arena.outcome.name.lower(),
        "success": bool(arena.outcome == Event.SUCCESS),
        "frames": int(arena.frame),
        "first_hit_frame": first_hit,
        "decisions": int(histogram.sum()),
        "action_histogram": histogram.tolist(),
    }


def summarise_cell(rows: list[dict]) -> dict:
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    for row in rows:
        histogram += np.asarray(row["action_histogram"], dtype=np.int64)
    decisions = int(histogram.sum())
    frames = [row["frames"] for row in rows]
    return {
        "episodes": int(len(rows)),
        "successes": int(sum(1 for row in rows if row["success"])),
        "mean_frames": float(np.mean(frames)) if frames else 0.0,
        "median_frames": float(np.median(frames)) if frames else 0.0,
        "decisions": decisions,
        "dominant_action": int(histogram.argmax()) if decisions else 0,
        "dominant_share": float(histogram.max() / decisions) if decisions else 0.0,
        "action_histogram": histogram.tolist(),
        "rows": rows,
    }


def evaluate_arm(budget: Budget, name: str, policy_factory, roots, families=FAMILIES) -> dict:
    cells = {}
    with budget.phases(f"eval:{name}"):
        for family in families:
            rows = [run_episode(budget, root, family, policy_factory(root, family))
                    for root in roots]
            cells[family] = summarise_cell(rows)
    return cells


def evaluate_model(budget: Budget, name: str, model: nn.Module, *, merge_zero_nine: bool,
                   roots, families=FAMILIES) -> dict:
    return evaluate_arm(
        budget, name,
        lambda root, family: mlp_policy(model, merge_zero_nine=merge_zero_nine),
        roots, families)


def public_cells(cells: dict) -> dict:
    return {family: {key: value for key, value in cell.items() if key != "rows"}
            for family, cell in cells.items()}


def paired_family(arm_cell: dict, reference_cell: dict) -> dict:
    arm_rows = {row["seed"]: row for row in arm_cell["rows"]}
    reference_rows = {row["seed"]: row for row in reference_cell["rows"]}
    seeds = sorted(set(arm_rows) & set(reference_rows))
    per_root = []
    for seed in seeds:
        left, right = arm_rows[seed], reference_rows[seed]
        per_root.append({
            "seed": int(seed),
            "success": int(left["success"]),
            "reference_success": int(right["success"]),
            "success_diff": int(left["success"]) - int(right["success"]),
            "frames_diff": int(left["frames"]) - int(right["frames"]),
            "decisions_diff": int(left["decisions"]) - int(right["decisions"]),
        })
    diffs = [row["success_diff"] for row in per_root]
    wins = int(sum(1 for value in diffs if value > 0))
    losses = int(sum(1 for value in diffs if value < 0))
    ties = int(sum(1 for value in diffs if value == 0))
    if losses == 0 and wins > 0:
        direction = "stable_positive"
    elif wins == 0 and losses > 0:
        direction = "stable_negative"
    elif wins == 0 and losses == 0:
        direction = "no_change"
    else:
        direction = "mixed"
    return {
        "roots": int(len(per_root)),
        "sum_success_diff": int(sum(diffs)),
        "mean_success_diff": float(np.mean(diffs)) if diffs else 0.0,
        "wins": wins, "losses": losses, "ties": ties,
        "direction": direction,
        "mean_frames_diff": float(np.mean([row["frames_diff"] for row in per_root]))
        if per_root else 0.0,
        "per_root": per_root,
    }


def bootstrap_ci(differences, *, resamples: int, seed: int = BOOTSTRAP_SEED) -> dict:
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(int(resamples), len(values)))
    means = values[index].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {
        "resamples": int(resamples), "seed": int(seed), "n": int(len(values)),
        "mean": float(values.mean()),
        "ci95_low": float(low), "ci95_high": float(high),
    }


def exact_sign_test(wins: int, losses: int) -> dict:
    trials = wins + losses
    if trials == 0:
        return {"trials": 0, "wins": 0, "losses": 0, "p_two_sided": 1.0}
    tail = sum(math.comb(trials, index) for index in range(min(wins, losses) + 1)) / 2 ** trials
    return {"trials": int(trials), "wins": int(wins), "losses": int(losses),
            "p_two_sided": float(min(1.0, 2.0 * tail))}


def settle_arm(cells: dict, reference: dict, inits, *, resamples: int) -> dict:
    per_init = {}
    for init in inits:
        init_key = str(init)
        entry = {}
        for family in FAMILIES:
            paired = paired_family(cells[init_key][family], reference[family])
            differences = [row["success_diff"] for row in paired["per_root"]]
            interval = bootstrap_ci(differences, resamples=resamples)
            interval["lower_bound_gt_zero"] = bool(interval["ci95_low"] > 0)
            interval["upper_bound_lt_zero"] = bool(interval["ci95_high"] < 0)
            entry[family] = {
                **paired,
                "bootstrap": interval,
                "sign_test": exact_sign_test(paired["wins"], paired["losses"]),
            }
        per_init[init_key] = entry
    passing = [init for init in per_init
               if all(per_init[init][family]["bootstrap"]["lower_bound_gt_zero"]
                      for family in FAMILIES)]
    train_passing = [init for init in per_init
                     if per_init[init]["train"]["bootstrap"]["lower_bound_gt_zero"]]
    holdout_passing = [init for init in per_init
                       if per_init[init]["holdout"]["bootstrap"]["lower_bound_gt_zero"]]
    return {
        "per_init": per_init,
        "inits_passing_both_families": passing,
        "inits_passing_train": train_passing,
        "inits_passing_holdout": holdout_passing,
        "readme_gate": {
            "requirement": f">= {README_GATE_MIN_INITS}/{len(list(inits))} independent inits "
                           "with 95% bootstrap lower bound > 0 in both families",
            "passed_inits": len(passing),
            "needed_inits": int(README_GATE_MIN_INITS),
            "passed": bool(len(passing) >= README_GATE_MIN_INITS),
        },
    }


# ---------------------------------------------------------------------------
# frozen A-arm reference
# ---------------------------------------------------------------------------
def load_frozen_a_arm() -> dict:
    record = {
        "source": EXPECTED_A_ARM["source"],
        "fit_top1": {str(init): value for init, value in
                     zip(EXPECTED_A_ARM["inits"], EXPECTED_A_ARM["fit_top1"])},
        "success": {family: {str(init): value for init, value in
                             zip(EXPECTED_A_ARM["inits"], values)}
                    for family, values in EXPECTED_A_ARM["success"].items()},
        "files": [],
    }
    for init in EXPECTED_A_ARM["inits"]:
        path = FROZEN_A_DIR / f"state_smoke_seed{init}.json"
        entry = {"path": str(path.relative_to(REPO)), "present": path.exists()}
        if path.exists():
            entry["sha256"] = sha256_file(path)
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
                record["fit_top1"][str(init)] = float(payload["full_fit"]["after"]["top1"])
                for block in payload["closed_loop"]:
                    if block.get("policy") == "mlp":
                        record["success"][block["family"]][str(init)] = int(block["successes"])
            except Exception as error:  # pragma: no cover - defensive
                entry["error"] = f"{type(error).__name__}: {error}"
        record["files"].append(entry)
    return record


def load_b1_reference() -> dict:
    """b1's measured numbers, read (never written) from the b1 artifact."""
    record = {"source": str(FROZEN_B1_RESULT.relative_to(REPO)),
              "present": FROZEN_B1_RESULT.exists(),
              "expected": dict(B1_REFERENCE)}
    if FROZEN_B1_RESULT.exists():
        try:
            payload = json.loads(FROZEN_B1_RESULT.read_text(encoding="utf-8"))
            record["measured"] = {
                "batch": payload.get("batch"),
                "points": len(payload.get("points") or []),
                "clear_fraction_18": payload.get("labels", {}).get(
                    "view_18", {}).get("clear_fraction"),
                "mean_best_set_size_17": payload.get("conclusion", {}).get(
                    "mechanism", {}).get("mean_best_set_size_17"),
                "truncation_fraction": payload.get("branches", {}).get(
                    "common_window", {}).get("truncation_fraction"),
                "decisions_used": payload.get("budget", {}).get("decisions_used"),
                "verdict": payload.get("conclusion", {}).get("verdict"),
            }
            record["sha256"] = sha256_file(FROZEN_B1_RESULT)
        except Exception as error:  # pragma: no cover - defensive
            record["error"] = f"{type(error).__name__}: {error}"
    return record


def collect_teacher(budget: Budget, roots, *, smoke=None, parity: dict | None = None) -> dict:
    states, labels = [], []
    with budget.phases("a_arm:collection"):
        for root in roots:
            arena = Arena(pixels=False)
            arena.reset(int(root), Task(TASK_NAME, DIFFICULTY, "train"))
            budget.start_episode()
            try:
                while not arena.done:
                    budget.spend()
                    states.append(encode(arena))
                    check_encode_parity(parity, smoke, arena)
                    action = int(geometry_action(arena))
                    labels.append(action)
                    arena.step(action)
            finally:
                budget.end_episode()
    return {"states": np.stack(states), "labels": np.asarray(labels, dtype=np.int64),
            "roots": list(roots)}


# ---------------------------------------------------------------------------
# conclusion
# ---------------------------------------------------------------------------
def build_conclusion(gate_views: dict, cells: dict, references: dict, counts: dict,
                     primary_view: str, roots_per_family: int, production: bool,
                     truncation: dict, primary_fit: dict, screening: dict,
                     points_total: int, frames: dict | None = None) -> dict:
    primary = gate_views[primary_view]
    inits = list(primary["per_init"])
    passing = primary["inits_passing_both_families"]
    train_passing = primary["inits_passing_train"]
    holdout_passing = primary["inits_passing_holdout"]
    successes = {init: {family: cells[init][family]["successes"] for family in FAMILIES}
                 for init in inits}
    counts_text = "; ".join(
        f"init {init}: train {successes[init]['train']}/{roots_per_family}, holdout "
        f"{successes[init]['holdout']}/{roots_per_family}" for init in inits)
    intervals = {}
    for family in FAMILIES:
        intervals[family] = {
            "max_lower": max(primary["per_init"][init][family]["bootstrap"]["ci95_low"]
                             for init in inits),
            "max_upper": max(primary["per_init"][init][family]["bootstrap"]["ci95_high"]
                             for init in inits),
        }
    geometry_no_goal = references.get("geometry_no_goal", {}).get(
        "measured", EXPECTED_GEOMETRY_NO_GOAL)
    a_arm = references.get("a_arm", {}).get("measured", {}).get("success") or {}
    a_train = [a_arm.get("train", {}).get(str(init)) for init in inits]
    a_holdout = [a_arm.get("holdout", {}).get(str(init)) for init in inits]
    a_total = int(sum(value for value in a_train + a_holdout
                      if isinstance(value, int)))
    c_total = sum(successes[init][family] for init in inits for family in FAMILIES)
    fitting = primary_fit.get("per_init", {}).get("0", {})
    pair_accuracy = fitting.get("after", {}).get("pairwise_accuracy")
    metrics17 = fitting.get("fit_metrics_17", {}) or {}
    top1_set = metrics17.get("top1_set")
    mean_best = metrics17.get("mean_best_set_size")
    mean_distinguishable = metrics17.get("mean_distinguishable_in_best_set")
    clear_fraction = float(counts["clear_fraction18"])
    survival_fraction = float(counts.get("survival_clear_fraction18") or 0.0)
    censored_fraction = float(counts["totals"]["18"]["censored_fraction"])
    trunc_fraction = float(truncation.get("truncation_fraction", 0.0))
    info_ok = bool(counts["information_sufficient"])
    strict = bool(len(passing) >= README_GATE_MIN_INITS)
    strict_text = "严格胜过" if strict else "未严格胜过"
    stop_reason = screening.get("stop_reason")
    mean_best_text = f"{mean_best:.2f}" if mean_best is not None else "n/a"
    mean_dist_text = (f"{mean_distinguishable:.2f}" if mean_distinguishable is not None
                      else "n/a")
    parts = [
        f"后果分型采样的最小网络{strict_text} geometry_no_goal：{len(passing)}/{len(inits)} 个"
        f"初始化过严格门，C 为 {counts_text}，G 为 {geometry_no_goal['train']}/"
        f"{roots_per_family}+{geometry_no_goal['holdout']}/{roots_per_family}",
        f"根级配对差 95% 自助区间下界最高 train {intervals['train']['max_lower']:+.3f} / "
        f"holdout {intervals['holdout']['max_lower']:+.3f}（>0 才算过门）",
        f"{points_total} 个可用点（目标 {TARGET_POINTS}，停止原因 {stop_reason}），"
        f"删失口径明确偏好对 {counts['totals']['18']['strict']}/"
        f"{counts['totals']['18']['resolved']}（{clear_fraction:.1%}，b1 45.8%），"
        f"生存分析口径 {survival_fraction:.1%}，含删失对 {censored_fraction:.1%} 已排除在分母外",
        f"顶层平局组平均 {mean_best_text} 个动作，其中用连续后果可分辨 {mean_dist_text} 个"
        f"（b1：9.00 个并列、1.00 个可分辨）",
    ]
    if intervals["train"]["max_upper"] < 0:
        parts.append(f"train 区间上界 {intervals['train']['max_upper']:+.3f}，整段在 0 以下")
    if frames:
        parts.append(
            f"闭环平均存活帧：后果策略 train {frames['consequence']['train']:.1f} / holdout "
            f"{frames['consequence']['holdout']:.1f}，基线 geometry_no_goal train "
            f"{frames['geometry_no_goal']['train']:.1f} / holdout "
            f"{frames['geometry_no_goal']['holdout']:.1f}")
    parts.append(f"A 臂复跑为 train {a_train}、holdout {a_holdout}，"
                 f"C 合计 {c_total} 个成功，{'不超过' if c_total <= a_total else '超过'} "
                 f"A 臂的 {a_total}")
    if not info_ok:
        parts.append(
            f"明确偏好对占比 {clear_fraction:.1%} 仍低于预注册的 50% 信息门，"
            f"按规则 4 已停止训练并只交回诊断（共同限窗截断率 {trunc_fraction:.1%}）")
    if not production:
        verdict = "quick_mode"
    elif not info_ok:
        verdict = "insufficient_information"
    elif strict:
        verdict = "consequence_labels_sufficient"
    elif len(train_passing) >= README_GATE_MIN_INITS:
        verdict = "consequence_labels_partial_holdout"
    elif c_total > a_total:
        verdict = "beats_imitation_not_geometry"
    else:
        verdict = "consequence_labels_myopic"
    if production and info_ok and not strict and c_total <= a_total:
        parts.append(
            "信息门这次已经过了（点数与明确偏好对占比都达标），所以不能再用“后果预算太小”解释："
            "单步后果偏好可以完美拟合、组内也有连续梯度，但把它当作策略直接 argmax 后平均存活帧"
            "明显短于基线，说明一次性后果偏好不可组合，问题在标签的作用域而不在点数量或采样")
    return {
        "verdict": verdict,
        "observed_verdict": ("insufficient_information" if production and not info_ok else
                             "consequence_labels_myopic"
                             if production and not strict and c_total <= a_total else None),
        "verdict_table_note": "b2 keeps the b1 prereg reading table but renames its last row: "
                              "when the information gate passes and every init still fails to "
                              "beat the A arm, the evidence no longer supports 'the consequence "
                              "budget was too small', so the row is reported as "
                              "'consequence_labels_myopic' (one-decision preferences that do "
                              "not compose) instead",
        "primary_view": primary_view,
        "one_sentence": "；".join(parts) + "。",
        "mechanism": {
            "pairwise_accuracy_after": pair_accuracy,
            "top1_in_best_set_17": top1_set,
            "mean_best_set_size_17": mean_best,
            "mean_distinguishable_in_best_set_17": mean_distinguishable,
            "clear_fraction_18_censored": clear_fraction,
            "clear_fraction_18_survival": survival_fraction,
            "censored_pair_fraction_18": censored_fraction,
            "points": points_total,
            "screening_stop_reason": stop_reason,
            "mean_frames": frames,
            "note": "the pairwise target is fitted on the censored consequence order; the "
                    "discrete key ties are broken by the continuous clearance margin, so the "
                    "argmax inside a tie group is no longer arbitrary",
        },
        "numbers": {
            "per_init_successes": successes,
            "inits_passing_both_families": passing,
            "inits_passing_train": train_passing,
            "inits_passing_holdout": holdout_passing,
            "geometry_no_goal": geometry_no_goal,
            "a_arm": a_arm,
            "ci95_by_family": intervals,
            "points": int(points_total),
            "pairs_total_18": int(counts["totals"]["18"]["pairs"]),
            "pairs_resolved_18": int(counts["totals"]["18"]["resolved"]),
            "pairs_strict_18": int(counts["totals"]["18"]["strict"]),
            "pairs_censored_18": int(counts["totals"]["18"]["censored"]),
            "pairs_total_17": int(counts["totals"]["17"]["pairs"]),
            "pairs_resolved_17": int(counts["totals"]["17"]["resolved"]),
            "pairs_strict_17": int(counts["totals"]["17"]["strict"]),
            "clear_fraction_18": clear_fraction,
            "clear_fraction_17": float(counts["clear_fraction17"]),
            "survival_clear_fraction_18": survival_fraction,
            "censored_pair_fraction_18": censored_fraction,
            "information_sufficient": info_ok,
            "truncation_fraction": trunc_fraction,
        },
    }


# ---------------------------------------------------------------------------
# plan, config and CLI
# ---------------------------------------------------------------------------
class Plan:
    def __init__(self, *, scope: str, roots, eval_roots, inits, updates: int,
                 resamples: int, views: tuple[str, ...], a_inits, a_roots,
                 reproduce: bool, target_points: int, screen_cap: int,
                 points_per_root: int, attempts_per_root: int) -> None:
        self.scope = scope
        self.roots = tuple(roots)
        self.eval_roots = tuple(eval_roots)
        self.inits = tuple(inits)
        self.updates = int(updates)
        self.resamples = int(resamples)
        self.views = tuple(views)
        self.a_inits = tuple(a_inits)
        self.a_roots = tuple(a_roots)
        self.reproduce = bool(reproduce)
        self.target_points = int(target_points)
        self.screen_cap = int(screen_cap)
        self.points_per_root = int(points_per_root)
        self.attempts_per_root = int(attempts_per_root)


def build_plan(args) -> Plan:
    if args.quick:
        return Plan(scope="quick", roots=(9000, 9002), eval_roots=(9100, 9101),
                    inits=(0,), updates=40, resamples=2000, views=("17",),
                    a_inits=(0,), a_roots=(9000, 9002), reproduce=False,
                    target_points=1, screen_cap=20000, points_per_root=1,
                    attempts_per_root=3)
    return Plan(scope="production", roots=POINT_ROOTS, eval_roots=EVAL_ROOTS,
                inits=INITS, updates=FIT_UPDATES, resamples=BOOTSTRAP_RESAMPLES,
                views=("17", "18"), a_inits=INITS, a_roots=TRAIN_ROOTS, reproduce=True,
                target_points=TARGET_POINTS, screen_cap=SCREEN_CAP_DECISIONS,
                points_per_root=POINTS_PER_ROOT, attempts_per_root=ATTEMPTS_PER_ROOT)


def load_points_config(reproduce: bool) -> tuple[dict, str, dict]:
    record: dict = {"path": str(POINTS_PATH.relative_to(REPO)), "loaded": False,
                    "checks": {}, "matches_constants": False}
    if POINTS_PATH.exists():
        payload = json.loads(POINTS_PATH.read_text(encoding="utf-8"))
        checks = {
            "schema": payload.get("schema") == "v900.consequence_points/2",
            "batch": payload.get("batch") == BATCH,
            "target_points_match": int(payload["selection"]["target_points"]) == TARGET_POINTS,
            "min_survivors_match": int(payload["accept_filter"]["min_survivors"])
            == MIN_SURVIVORS,
            "max_survivors_match": int(payload["accept_filter"]["max_survivors"])
            == MAX_SURVIVORS,
            "distinct_hit_frames_match": int(payload["accept_filter"]["min_distinct_hit_frames"])
            == MIN_DISTINCT_HIT_FRAMES,
            "stride_match": int(payload["candidate_filter"]["candidate_stride"])
            == CANDIDATE_STRIDE,
            "frame_min_match": int(payload["candidate_filter"]["frame_min"]) == FRAME_MIN,
            "frame_max_match": int(payload["candidate_filter"]["frame_max"]) == FRAME_MAX,
            "min_active_match": int(payload["candidate_filter"]["min_active_projectiles"])
            == MIN_ACTIVE_PROJECTILES,
            "separation_match": int(payload["selection"]["separation_frames"])
            == POINT_SEPARATION,
            "points_per_root_match": int(payload["selection"]["points_per_root"])
            == POINTS_PER_ROOT,
            "attempts_match": int(payload["selection"]["attempts_per_root"])
            == ATTEMPTS_PER_ROOT,
            "screen_cap_match": int(payload["selection"]["screening_cap_decisions"])
            == SCREEN_CAP_DECISIONS,
            "prefilter_margin_match": float(payload["prefilter"]["margin_px"])
            == PREFILTER_MARGIN_PX,
            "immediate_death_match": int(payload["prefilter"]["immediate_death_frames"])
            == IMMEDIATE_DEATH_FRAMES,
            "roots_match": tuple(payload["roots"]["pool"]) == POINT_ROOTS,
            "calibration_disjoint": not (set(payload["roots"]["pool"])
                                         & set(payload["roots"]["calibration"])),
        }
        record.update({"loaded": True, "checks": checks,
                       "matches_constants": bool(all(checks.values())),
                       "sha256": sha256_file(POINTS_PATH),
                       "rule": payload.get("selection"),
                       "accept_filter": payload.get("accept_filter"),
                       "prefilter": payload.get("prefilter"),
                       "calibration": payload.get("calibration")})
        return payload, record["sha256"], record
    if reproduce:
        raise BatchStopped(f"missing frozen b2 selection rule {POINTS_PATH}")
    record["note"] = "missing frozen rule; quick mode continues with the in-code constants"
    record["checks"] = {"quick_mode": True}
    record["matches_constants"] = True
    return {}, "", record


def load_smoke_module():
    if not SMOKE_PATH.exists():
        return None, f"missing {SMOKE_PATH}"
    spec = importlib.util.spec_from_file_location("v900_state_smoke_contract", SMOKE_PATH)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # pragma: no cover - defensive
        return None, f"{type(error).__name__}: {error}"
    return module, None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the machine-readable JSON")
    parser.add_argument("--max-decisions", type=int, default=TOTAL_DECISIONS,
                        help="hard original-arena decision cap (default 60000)")
    parser.add_argument("--quick", action="store_true", help="tiny panel for tests")
    parser.add_argument("--quiet", action="store_true", help="suppress the stdout summary")
    parser.add_argument("--skip-smoke-parity", action="store_true",
                        help="skip the encoder parity check (tests only)")
    return parser


def build_panel(budget: Budget, plan: Plan, *, smoke=None,
                parity: dict | None = None) -> dict:
    """Screen the frozen point pool under the b2 consequence-typed rule."""
    if parity is None:
        parity = {"states_checked": 0, "max_abs_diff": 0.0, "array_equal": True}
    points: list[dict] = []
    roots: list[dict] = []
    rejections = {PREFILTER: 0, IMMEDIATE: 0, PROBE_SURVIVE: 0, REASON_ALL_DIE: 0,
                  REASON_ALL_SURVIVE: 0, REASON_SINGLE_FRAME: 0, REASON_SEPARATION: 0,
                  REASON_POINT_CAP: 0, REASON_ATTEMPTS: 0, REASON_ACCEPT: 0}
    screening_start = budget.used
    stop_at = screening_start + plan.screen_cap
    stop_reason = "pool_exhausted"
    for root in plan.roots:
        trajectory = continuation_trajectory(budget, root, smoke=smoke, parity=parity)
        root_result = {"root": int(root), "decisions": int(trajectory["decisions"]),
                       "end_frame": int(trajectory["end_frame"]),
                       "outcome": trajectory["outcome"],
                       "death_frame": int(trajectory["death_frame"]),
                       "survives": bool(trajectory["survives"]),
                       "rejections": {key: 0 for key in rejections},
                       "enumerated": 0, "accepted": 0, "discards": []}
        screened_before = budget.used
        accepted = screen_root(budget, trajectory, root_result,
                               max_points=plan.points_per_root,
                               max_attempts=plan.attempts_per_root,
                               stop_at=stop_at)
        root_result["screening_decisions"] = int(budget.used - screened_before)
        root_result["accepted"] = len(accepted)
        for key, value in root_result["rejections"].items():
            rejections[key] += int(value)
        for entry in accepted:
            entry["root"] = int(root)
            entry["index"] = len(points)
            points.append(entry)
        roots.append(root_result)
        if len(points) >= plan.target_points:
            stop_reason = "target_reached"
            break
        if budget.used - screening_start >= plan.screen_cap:
            stop_reason = "screening_cap"
            break
    screening = {
        "stop_reason": stop_reason,
        "target_points": int(plan.target_points),
        "points": len(points),
        "decisions": int(budget.used - screening_start),
        "screening_cap_decisions": int(plan.screen_cap),
        "candidates_considered": int(sum(len(entry["discards"]) for entry in roots)),
        "candidates_enumerated": int(sum(entry["enumerated"] for entry in roots)),
        "rejections": rejections,
        "roots": roots,
        "rule": {
            "candidate_filter": {"frame_min": FRAME_MIN, "frame_max": FRAME_MAX,
                                 "min_active_projectiles": MIN_ACTIVE_PROJECTILES,
                                 "candidate_stride": CANDIDATE_STRIDE},
            "accept_filter": {"min_survivors": MIN_SURVIVORS,
                              "max_survivors": MAX_SURVIVORS,
                              "min_distinct_hit_frames": MIN_DISTINCT_HIT_FRAMES,
                              "definition": "survivors = actions whose branch is right "
                                            "censored at the natural end (no hit); the "
                                            "distinct hit frames are those of the hit "
                                            "branches only"},
            "prefilter": {"margin_px": PREFILTER_MARGIN_PX,
                          "immediate_death_frames": IMMEDIATE_DEATH_FRAMES,
                          "note": "both operate on the continuation trajectory, so they cost "
                                  "no extra branch decisions"},
            "order": {"death_band": list(DEATH_BAND), "death_centre": DEATH_CENTRE,
                      "note": "calibrated on roots 9016-9047, disjoint from the pool and "
                              "from the evaluation panel: candidates whose continuation "
                              "trajectory dies 16-48 frames later are the best consequence "
                              "per decision, then farther deaths by increasing distance"},
            "budget": {"points_per_root": plan.points_per_root,
                       "attempts_per_root": plan.attempts_per_root,
                       "separation_frames": POINT_SEPARATION,
                       "screening_cap_decisions": int(plan.screen_cap)},
        },
    }
    return {"points": points, "roots": roots, "screening": screening}


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    cpu_started = time.process_time()
    plan = build_plan(args)
    budget = Budget(max(1, int(args.max_decisions)))
    parity = {"source": str(SMOKE_PATH.relative_to(REPO)), "available": False,
              "states_checked": 0, "max_abs_diff": 0.0, "array_equal": True}
    smoke, smoke_error = (None, "skipped") if args.skip_smoke_parity else load_smoke_module()
    parity["available"] = smoke is not None
    if smoke_error:
        parity["error"] = smoke_error
    frozen_a = load_frozen_a_arm()
    b1_reference = load_b1_reference()
    result: dict = {
        "schema": SCHEMA,
        "tool": TOOL,
        "batch": BATCH,
        "work_order": "V900-03",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": plan.scope,
        "production_protocol": bool(plan.scope == "production"),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": int(torch.get_num_threads()),
            "git": git_identity(),
        },
        "task": {"name": TASK_NAME, "difficulty": DIFFICULTY, "families": list(FAMILIES),
                 "duration_frames": DURATION, "decision_frames": DECISION_FRAMES,
                 "quota": 0, "note": "gate quota is 0, so the only terminal outcomes are "
                                     "hit or success at frame 216"},
        "design": {
            "scope": plan.scope,
            "train_roots": list(TRAIN_ROOTS),
            "point_roots": list(plan.roots),
            "calibration_roots": list(CALIBRATION_ROOTS),
            "eval_roots": list(plan.eval_roots),
            "families": list(FAMILIES),
            "points_target": int(plan.target_points),
            "branches_per_point": 19,
            "encoder": {"features": FEATURES, "neighbors": NEIGHBORS,
                        "layout": "2 player-cell values + 12 nearest bullets x "
                                  "(dx, dy, vx, vy, radius, valid)",
                        "reference": "tools/rl/v900_state_smoke.py::encode",
                        "parity_requirement": "max_abs_diff == 0.0"},
            "learner": {"objective": "pairwise_bradley_terry on the censored consequence "
                                     "order (consequence_frame, clearance_margin)",
                        "secondary_objective": "pairwise_bradley_terry on resolved strict "
                                               "pairs only (b1-comparable)",
                        "hidden": list(HIDDEN), "lr": FIT_LR, "batch": FIT_BATCH,
                        "updates": plan.updates, "optimizer": "Adam",
                        "inits": list(plan.inits), "torch_threads": 1,
                        "parameters": int(sum(parameter.numel()
                                              for parameter in new_model().parameters()))},
            "views": {"17": "actions 0 and 9 merged (VELOCITIES[0] == VELOCITIES[9]); "
                            "deduplicated pairwise target; primary per the prereg",
                      "18": "raw 18-action enumeration; the (0, 9) pair is a known "
                            "constructive tie"},
            "primary_view": "17",
            "references": {
                "geometry_no_goal": EXPECTED_GEOMETRY_NO_GOAL,
                "geometry_full": EXPECTED_GEOMETRY_FULL,
                "best_constant": {"action": BEST_CONSTANT_ACTION, **EXPECTED_BEST_CONSTANT},
                "constant_0": {"action": 0},
                "a_arm": {"source": EXPECTED_A_ARM["source"],
                          "fit_top1": EXPECTED_A_ARM["fit_top1"],
                          "success": EXPECTED_A_ARM["success"]},
                "majority_floor_18": MAJORITY_FLOOR_REFERENCE,
            },
        },
        "frozen_rule": {},
        "b1_reference": b1_reference,
        "continuation": {
            "policy": "argmax(safety_scores(position, projectiles) * 4)",
            "whitelist": "NoGoalView.__slots__ = ('position', 'projectiles')",
            "forbids": ["episode", "goal", "waves", "frame", "duration"],
            "velocity_table_sha256": VELOCITY_TABLE_SHA,
            "reproduction": None,
        },
        "encoder_parity": parity,
        "screening": {},
        "points": [],
        "branches": {},
        "equivalence": {},
        "labels": {},
        "tie_gradient": {},
        "fit": {},
        "closed_loop": {},
        "references": {},
        "gate": {},
        "budget": {},
        "conclusion": {},
        "completed": False,
        "stopped_at": None,
        "incomplete_reasons": [],
    }
    try:
        payload, config_sha, frozen_rule = load_points_config(plan.reproduce)
        result["frozen_rule"] = frozen_rule
        if not frozen_rule["matches_constants"]:
            raise BatchStopped("frozen b2 selection rule does not match the code constants")
        mark = time.perf_counter()
        geometry_no_goal_cells = evaluate_arm(
            budget, "geometry_no_goal",
            lambda root, family: (lambda arena: continuation_action(arena)),
            plan.eval_roots)
        reproduction = {
            "measured": {family: geometry_no_goal_cells[family]["successes"]
                         for family in FAMILIES},
            "expected": EXPECTED_GEOMETRY_NO_GOAL,
            "episodes_per_family": len(plan.eval_roots),
            "required": bool(plan.reproduce),
            "matches": bool(all(geometry_no_goal_cells[family]["successes"]
                                == EXPECTED_GEOMETRY_NO_GOAL[family]
                                for family in FAMILIES)),
            "seconds": time.perf_counter() - mark,
        }
        result["continuation"]["reproduction"] = reproduction
        if plan.reproduce and not reproduction["matches"]:
            raise BatchStopped(
                "continuation policy did not reproduce geometry_no_goal "
                f"{EXPECTED_GEOMETRY_NO_GOAL}: {reproduction['measured']}")
        result["closed_loop"]["geometry_no_goal"] = {
            "kind": "reference", "cells": geometry_no_goal_cells,
            "summary": public_cells(geometry_no_goal_cells)}

        panel = build_panel(budget, plan, smoke=smoke, parity=parity)
        points = panel["points"]
        result["screening"] = panel["screening"]
        required_points = MIN_POINTS if plan.reproduce else 1
        if len(points) < required_points:
            raise BatchStopped(
                f"only {len(points)} consequence-resolvable points were found "
                f"(< {required_points}); screening stopped by "
                f"{panel['screening']['stop_reason']}")

        records = []
        with budget.phases("point_records"):
            for index, point in enumerate(points):
                records.append(evaluate_point(budget, point, index))
        result["points"] = [{key: record[key] for key in
                             ("index", "root", "frame", "active", "gap8", "gap8_finite",
                              "suffix_margin", "death_distance", "position",
                              "continuation_action", "state_sha256")}
                            | {"survivors": record["aggregate"]["survivors"],
                               "distinct_hit_frames": record["aggregate"]["distinct_hit_frames"]}
                            for record in records]
        equivalence = [record["equivalence"] for record in records]
        alias = [record["alias_0_9"] for record in records]
        all19 = []
        for record in records:
            all19.extend([record["zero_intervention"], record["original_action_repeat"],
                          *record["branches"]])
        result["equivalence"] = {
            "checks_total": len(records),
            "checks_passed": int(sum(1 for item in equivalence if item["passed"])),
            "all_passed": bool(all(item["passed"] for item in equivalence)),
            "per_point": equivalence,
            "action0_action9_identical": int(sum(1 for item in alias if item["passed"])),
            "action0_action9_checks_total": len(alias),
            "action0_action9_all_identical": bool(all(item["passed"] for item in alias)),
            "definition": "per-decision sha256 of position, projectiles, frame, progress, "
                          "cooldown, shield, outcome and event bits",
        }
        if not result["equivalence"]["all_passed"]:
            raise BatchStopped("zero-intervention equivalence failed on at least one point")
        if not result["equivalence"]["action0_action9_all_identical"]:
            raise BatchStopped("actions 0 and 9 are not physically identical on every point; "
                               "the 17-class merge would be invalid")
        truncated = sum(record["aggregate"]["branches_truncated_by_common_window"]
                        for record in records)
        total_branches = len(records) * 19
        survivors_all = [record["aggregate"]["survivors"] for record in records]
        result["branches"] = {
            "points": len(records),
            "branches_per_point": 19,
            "branches_total": total_branches,
            "decisions": int(sum(branch["decisions"] for branch in all19)),
            "survivors": {"min": int(min(survivors_all)), "max": int(max(survivors_all)),
                          "mean": float(np.mean(survivors_all)),
                          "histogram": {str(size): int(sum(1 for value in survivors_all
                                                           if value == size))
                                        for size in sorted(set(survivors_all))}},
            "outcome_counts": {
                "success": int(sum(1 for branch in all19 if branch["success"])),
                "hit": int(sum(1 for branch in all19 if branch["outcome"] == "hit")),
            },
            "common_window_secondary": {
                "note": "b1's common-window truncation is kept as a secondary diagnostic "
                        "only; the primary consequence metric is censored at the natural end",
                "min_common_limit_frame": int(min(record["aggregate"]["common_limit_frame"]
                                                  for record in records)),
                "max_common_limit_frame": int(max(record["aggregate"]["common_limit_frame"]
                                                  for record in records)),
                "points_whose_window_reaches_216": int(sum(
                    1 for record in records
                    if record["aggregate"]["common_limit_is_natural_end"])),
                "branches_truncated_by_common_window": int(truncated),
                "truncation_fraction": truncated / total_branches if total_branches else 0.0,
            },
            "per_point": [{key: value for key, value in record.items()
                           if key not in ("traces", "branches")} for record in records],
            "tables": [{"index": record["index"], "root": record["root"],
                        "frame": record["frame"], "branches": record["branches"]}
                       for record in records],
        }
        for record in records:
            record.pop("traces", None)

        counts = build_preferences(records)
        result["labels"] = {
            "view_18": counts["totals"]["18"],
            "view_17": counts["totals"]["17"],
            "information_sufficient": counts["information_sufficient"],
            "information_threshold": INFORMATION_STOP_THRESHOLD,
            "definitions": {
                "resolved": "both branches hit, so both consequences are uncensored",
                "strict": "resolved pair with different first_hit_frame",
                "censored_pairs": "at least one branch is right censored at 216; reported "
                                  "and excluded from the strict-preference denominator",
                "survival_view": "secondary: a hit-versus-censored pair is resolved by the "
                                 "censored ordering (death < 216); both-censored pairs are "
                                 "ties",
                "continuous_rank": "(consequence_frame, clearance_margin), the primary target",
            },
            "per_point": counts["per_point"],
            "b1_comparison": {"b1_clear_fraction_18": B1_REFERENCE["clear_fraction_18"],
                              "b2_clear_fraction_18": counts["clear_fraction18"],
                              "b1_points": B1_REFERENCE["points"],
                              "b2_points": len(records)},
        }
        result["tie_gradient"] = {
            "definition": "mean over points of the number of distinguishable actions inside "
                          "the top consequence tie group; before = 1.0 by construction (the "
                          "discrete key assigns every tied action the same value), after = "
                          "distinct (consequence_frame, clearance_margin) values in that group",
            "view_18": {
                "mean_tie_group_size": float(np.mean(
                    [record["aggregate"]["best_set_size"] for record in records])),
                "before_distinguishable": 1.0,
                "after_distinguishable": float(np.mean(
                    [record["aggregate"]["distinguishable_in_best_set"]
                     for record in records])),
                "mean_distinct_continuous_all": float(np.mean(
                    [record["aggregate"]["distinct_continuous_values"]
                     for record in records]))},
            "view_17": {
                "mean_tie_group_size": float(np.mean(
                    [record["aggregate_17"]["best_set_size"] for record in records])),
                "before_distinguishable": 1.0,
                "after_distinguishable": float(np.mean(
                    [record["aggregate_17"]["distinguishable_in_best_set"]
                     for record in records])),
                "mean_distinct_continuous_all": float(np.mean(
                    [record["aggregate_17"]["distinct_continuous_values"]
                     for record in records]))},
            "b1_reference": {"mean_best_set_size_17": B1_REFERENCE["mean_best_set_size_17"],
                             "distinguishable_in_best_set_17":
                                 B1_REFERENCE["distinguishable_in_best_set_17"]},
        }

        if plan.reproduce and not counts["information_sufficient"]:
            result["stopped_at"] = "information_gate"
            result["incomplete_reasons"].append(
                f"clear-preference fraction {counts['clear_fraction18']:.3%} (18-class) "
                f"below the preregistered {INFORMATION_STOP_THRESHOLD:.0%} stop gate")
            result["conclusion"] = {
                "verdict": "insufficient_information",
                "observed_verdict": "insufficient_information",
                "one_sentence": (
                    f"{len(records)} 个后果分型点、删失口径下明确偏好对只有 "
                    f"{counts['totals']['18']['strict']}/"
                    f"{counts['totals']['18']['resolved']}"
                    f"（{counts['clear_fraction18']:.1%}），仍低于预注册的 "
                    f"{INFORMATION_STOP_THRESHOLD:.0%} 信息门；按规则 4 立即停止训练，"
                    f"只交回诊断。"),
                "numbers": {"clear_fraction_18": counts["clear_fraction18"],
                            "clear_fraction_17": counts["clear_fraction17"],
                            "survival_clear_fraction_18":
                                counts["survival_clear_fraction18"],
                            "points": len(records),
                            "pairs_resolved_18": counts["totals"]["18"]["resolved"],
                            "pairs_strict_18": counts["totals"]["18"]["strict"]},
                "mechanism": {"note": "the information gate is a hard stop: no fit and no "
                                      "closed loop are run"},
            }
            raise BatchStopped("information gate")

        teacher = collect_teacher(budget, plan.a_roots, smoke=smoke, parity=parity)
        a_models, a_fits = {}, {}
        with budget.phases("fit:a_arm"):
            for init in plan.a_inits:
                model, fit = fit_bc(teacher["states"], teacher["labels"], init=init,
                                    updates=plan.updates)
                a_models[str(init)] = model
                a_fits[str(init)] = fit
        result["fit"]["a_arm"] = {
            "objective": "cross_entropy (frozen A-arm recipe)",
            "rows": int(len(teacher["labels"])),
            "roots": list(plan.a_roots),
            "per_init": a_fits,
        }
        for init in plan.a_inits:
            cells = evaluate_model(budget, f"a_arm:init{init}", a_models[str(init)],
                                   merge_zero_nine=False, roots=plan.eval_roots)
            result["closed_loop"][f"a_arm_init{init}"] = {
                "kind": "a_arm_reproduction", "init": int(init), "cells": cells,
                "summary": public_cells(cells)}
        measured_a = {
            "fit_top1": {str(init): a_fits[str(init)]["after"]["top1"]
                         for init in plan.a_inits},
            "success": {family: {str(init): result["closed_loop"][
                f"a_arm_init{init}"]["cells"][family]["successes"]
                for init in plan.a_inits}
                for family in FAMILIES},
        }
        matches_a = bool(
            all(abs(measured_a["fit_top1"][str(init)] - frozen_a["fit_top1"][str(init)]) < 1e-9
                for init in plan.a_inits)
            and all(measured_a["success"][family][str(init)]
                    == frozen_a["success"][family][str(init)]
                    for family in FAMILIES for init in plan.a_inits))
        result["references"]["a_arm"] = {
            "source": frozen_a["source"], "frozen": frozen_a,
            "measured": measured_a,
            "matches_frozen": matches_a if plan.scope == "production" else None,
            "quick_mode_note": None if plan.scope == "production" else
            "quick mode uses a reduced root panel, so the frozen 16-root numbers cannot match",
            "majority_floor_reference_18": MAJORITY_FLOOR_REFERENCE,
            "majority_floor_note": "0.6765 is the frozen 18-class majority-class floor of the "
                                   "A-arm teacher labels, not the A-arm top-1",
        }

        states = [point["state"] for point in points]
        model_store: dict[tuple[str, str], nn.Module] = {}
        for view in plan.views:
            pairs = counts[f"pairs{view}"]
            entry = {
                "objective": "pairwise_bradley_terry",
                "target": "continuous_consequence_order",
                "view": view,
                "pairs": int(len(pairs)),
                "pairs_total": int(counts["totals"][view]["pairs"]),
                "pairs_discarded_ties": int(counts["totals"][view]["pairs"] - len(pairs)),
                "information": counts["totals"][view],
                "per_init": {},
            }
            with budget.phases(f"fit:consequence_{view}"):
                for init in plan.inits:
                    if not pairs:
                        raise BatchStopped(f"view {view}: no continuous pair to train on")
                    model, fit = fit_pairs(states, pairs, init=init, updates=plan.updates)
                    fit["fit_metrics_18"] = fit_view_metrics(model, states, records, "18")
                    fit["fit_metrics_17"] = fit_view_metrics(model, states, records, "17")
                    entry["per_init"][str(init)] = fit
                    model_store[(view, str(init))] = model
            result["fit"][f"consequence_{view}"] = entry
        secondary = {}
        for view in plan.views:
            pairs = counts[f"censored{view}"]
            entry = {"objective": "pairwise_bradley_terry",
                     "target": "resolved_strict_pairs_only", "view": view,
                     "pairs": int(len(pairs)), "per_init": {}}
            with budget.phases(f"fit:censored_{view}"):
                for init in plan.inits:
                    if not pairs:
                        entry["per_init"][str(init)] = {"pairs": 0}
                        continue
                    _, fit = fit_pairs(states, pairs, init=init, updates=plan.updates,
                                       objective="pairwise_bradley_terry_strict_censored")
                    entry["per_init"][str(init)] = fit
            secondary[view] = entry
        result["fit"]["censored_only"] = secondary
        for view in plan.views:
            for init in plan.inits:
                cells = evaluate_model(
                    budget, f"consequence_{view}:init{init}", model_store[(view, str(init))],
                    merge_zero_nine=bool(view == "17"), roots=plan.eval_roots)
                result["closed_loop"][f"consequence_{view}_init{init}"] = {
                    "kind": "consequence", "view": view, "init": int(init),
                    "cells": cells, "summary": public_cells(cells)}

        controls = {
            "geometry_full": lambda root, family: geometry_action,
            "best_constant": lambda root, family: (lambda arena, k=BEST_CONSTANT_ACTION: k),
            "constant_0": lambda root, family: (lambda arena: 0),
            "random": lambda root, family: (lambda arena, rng=np.random.default_rng(
                [0, int(root)]): int(rng.integers(ACTIONS))),
        }
        for name, factory in controls.items():
            cells = evaluate_arm(budget, name, factory, plan.eval_roots)
            result["closed_loop"][name] = {"kind": "control", "cells": cells,
                                           "summary": public_cells(cells)}

        def successes(cells):
            return {family: int(cells[family]["successes"]) for family in FAMILIES}

        geometry_no_goal = result["closed_loop"]["geometry_no_goal"]["cells"]
        geometry_full = result["closed_loop"]["geometry_full"]["cells"]
        best_constant = result["closed_loop"]["best_constant"]["cells"]
        constant_0 = result["closed_loop"]["constant_0"]["cells"]
        random_cells = result["closed_loop"]["random"]["cells"]
        references = {
            "geometry_no_goal": {
                "measured": successes(geometry_no_goal),
                "frozen_expected": EXPECTED_GEOMETRY_NO_GOAL,
                "matches_frozen": bool(successes(geometry_no_goal) == EXPECTED_GEOMETRY_NO_GOAL),
                "source": "this batch: continuation policy from the root, exact reproduction "
                          "is a preregistered hard condition",
            },
            "geometry_full": {
                "measured": successes(geometry_full),
                "frozen_expected": EXPECTED_GEOMETRY_FULL,
                "matches_frozen": bool(successes(geometry_full) == EXPECTED_GEOMETRY_FULL),
            },
            "best_constant": {
                "action": BEST_CONSTANT_ACTION,
                "measured": successes(best_constant),
                "frozen_expected": EXPECTED_BEST_CONSTANT,
                "matches_frozen": bool(successes(best_constant) == EXPECTED_BEST_CONSTANT),
            },
            "constant_0": {"action": 0, "measured": successes(constant_0)},
            "random": {"measured": successes(random_cells)},
            "a_arm": result["references"].get("a_arm", {}),
            "majority_floor_18": MAJORITY_FLOOR_REFERENCE,
        }
        result["references"] = references
        gate_views = {}
        for view in plan.views:
            cells = {str(init): result["closed_loop"][f"consequence_{view}_init{init}"]["cells"]
                     for init in plan.inits}
            gate_views[view] = settle_arm(cells, geometry_no_goal, plan.inits,
                                          resamples=plan.resamples)
        best_constant_gate = settle_arm(
            {str(init): result["closed_loop"][f"consequence_{plan.views[0]}_init{init}"]["cells"]
             for init in plan.inits},
            best_constant, plan.inits, resamples=plan.resamples)
        result["gate"] = {
            "views": gate_views,
            "primary_view": "17",
            "versus_best_constant_primary_view": best_constant_gate,
            "criterion": "per init, root-level paired success difference versus "
                         "geometry_no_goal, 95% bootstrap interval lower bound > 0, exact "
                         "sign test reported; the gate needs >= 2/3 inits in both families",
            "bootstrap_seed": BOOTSTRAP_SEED,
            "view_note": "closed-loop success is binary and action-space agnostic; the 18/17 "
                         "views differ in the pairwise target and in the fit metrics; the "
                         "17-class view is decisive",
        }

        result["conclusion"] = build_conclusion(
            gate_views,
            {str(init): result["closed_loop"][
                f"consequence_{plan.views[0]}_init{init}"]["cells"] for init in plan.inits},
            references, counts, "17", len(plan.eval_roots),
            bool(plan.scope == "production"),
            result["branches"]["common_window_secondary"],
            result["fit"][f"consequence_{plan.views[0]}"],
            result["screening"], len(records),
            {"consequence": {family: float(np.mean(
                [result["closed_loop"][f"consequence_{plan.views[0]}_init{init}"]["cells"]
                 [family]["mean_frames"] for init in plan.inits])) for family in FAMILIES},
             "geometry_no_goal": {family: float(
                 result["closed_loop"]["geometry_no_goal"]["cells"][family]["mean_frames"])
                 for family in FAMILIES}})
        result["completed"] = True
    except BatchStopped as stop:
        if result["stopped_at"] is None:
            result["stopped_at"] = "hard_condition"
        if str(stop) != "information gate":
            result["incomplete_reasons"].append(str(stop))
    except BudgetExceeded as stop:
        result["stopped_at"] = "budget"
        result["incomplete_reasons"].append(f"budget guard: {stop}")
    except Exception as error:  # pragma: no cover - defensive
        result["stopped_at"] = "exception"
        result["incomplete_reasons"].append(f"{type(error).__name__}: {error}")
        raise
    finally:
        phases, consistent = budget.report_phases()
        result["budget"] = {
            "limit_decisions": budget.limit,
            "decisions_used": int(budget.used),
            "remaining_decisions": int(budget.remaining),
            "episodes": int(budget.episodes),
            "phases": phases,
            "phases_sum_matches_decisions": bool(consistent),
            "guard_exhausted": bool(budget.exhausted),
            "screening_decisions": int((result.get("screening") or {}).get("decisions", 0)),
            "updates_total": int(sum(
                value
                for section in ("a_arm", "consequence_17", "consequence_18")
                for value in ([result["fit"][section]["per_init"][init]["updates"]
                               for init in result["fit"][section]["per_init"]]
                              if section in result["fit"] else []))),
            "wall_clock_seconds": float(time.perf_counter() - started),
            "cpu_seconds": float(time.process_time() - cpu_started),
            "cpu_limit_seconds": CPU_LIMIT_SECONDS,
            "engine_episodes": 0,
            "engine_started": False,
            "torch_threads": int(torch.get_num_threads()),
        }
        result["encoder_parity"] = parity
        _write(args.out, result, args.quiet)
    return 0 if result.get("completed") else 1


def _write(path: str, result: dict, quiet: bool) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=1,
                                      allow_nan=False), encoding="utf-8")
    if quiet:
        return
    budget = result.get("budget", {})
    conclusion = result.get("conclusion", {})
    screening = result.get("screening") or {}
    print(json.dumps({
        "scope": result.get("scope"),
        "completed": result.get("completed"),
        "stopped_at": result.get("stopped_at"),
        "points": len(result.get("points") or []),
        "screening": {key: screening.get(key) for key in
                      ("stop_reason", "candidates_considered", "candidates_enumerated",
                       "decisions", "rejections")},
        "decisions_used": budget.get("decisions_used"),
        "phases_sum_matches_decisions": budget.get("phases_sum_matches_decisions"),
        "equivalence_checks_passed": result.get("equivalence", {}).get("checks_passed"),
        "equivalence_checks_total": result.get("equivalence", {}).get("checks_total"),
        "clear_fraction_18": result.get("labels", {}).get("view_18", {}).get(
            "clear_fraction"),
        "survival_clear_fraction_18": result.get("labels", {}).get("view_18", {}).get(
            "survival_clear_fraction"),
        "tie_gradient_17": result.get("tie_gradient", {}).get("view_17"),
        "gate": {view: entry.get("readme_gate")
                 for view, entry in result.get("gate", {}).get("views", {}).items()},
        "verdict": conclusion.get("verdict"),
        "one_sentence": conclusion.get("one_sentence"),
        "out": path,
    }, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    raise SystemExit(main())
