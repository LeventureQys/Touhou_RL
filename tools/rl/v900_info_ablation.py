"""V900-01 information ablation: same-information geometry reference versus the MLP.

One state table, one fit budget, one evaluation panel.  Every arm changes exactly one
thing: the information the policy may read, or the policy class.

    A  mlp_current       74-dim state encoding of the first smoke test (no goal)
    B  mlp_current_goal  A + the goal observable at action time, goal[arena.frame]
    C  geometry_same_info the geometry score, restricted to A u B information
    D  geometry_full     the existing privileged controller, goal[arena.frame + 4]
    E  random            uniform random action, same RNG contract as the smoke test
    F  best_constant     best constant action selected on capped training roots

Negative controls re-fit the A pipeline with corrupted labels/features/time and run the
same closed-loop panel, so every case reports a normal/broken pair.

The tool writes one machine-readable JSON.  It never starts the real game engine.
"""

from __future__ import annotations

import argparse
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
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Event, Task, geometry_action  # noqa: E402
from touhou_rl.training_arena.scenarios import (  # noqa: E402
    HIGH, LOW, PLAYER_RADIUS, RADIUS, SCALE, TTL, VELOCITIES, VX, VY,
)

# ---------------------------------------------------------------------------
# frozen contract (mirrors tools/rl/v900_state_smoke.py)
# ---------------------------------------------------------------------------
NEIGHBORS = 12
FEATURES = 2 + NEIGHBORS * 6
GOAL_FEATURES = 2
FEATURES_GOAL = FEATURES + GOAL_FEATURES
TRAIN_ROOTS = tuple(range(9000, 9016))
EVAL_ROOTS = tuple(range(9100, 9112))
NEGATIVE_ROOTS = EVAL_ROOTS[:6]
FAMILIES = ("train", "holdout")
TASK_NAME = "gate"
DIFFICULTY = 1
DECISION_FRAMES = 2
DANGER_HORIZONS = (15, 8)
FIT_UPDATES = 600
FIT_BATCH = 128
FIT_LR = 0.003
MODEL_SEED = 0
HIDDEN = (64, 64)
ACTIONS = 18
DECISION_LIMIT = 20000
# The best-constant probe is capped: duration=216 frames, so a 60-frame cap can only
# rank survival, never success.  It keeps the arm inside the 2e4 decision budget.
CONSTANT_ROOTS = TRAIN_ROOTS[:4]
CONSTANT_FRAME_LIMIT = 60
EPISODE_FRAMES = 204 + 12 * DIFFICULTY
MAX_EPISODE_DECISIONS = EPISODE_FRAMES // DECISION_FRAMES + 1
SPAN = np.subtract(HIGH, LOW, dtype=np.float32)
SMOKE_PATH = REPO / "tools" / "rl" / "v900_state_smoke.py"
FIT_COUNTER = {"updates": 0}


class BudgetExceeded(RuntimeError):
    """Raised before an episode that would cross the original-decision budget."""


class Budget:
    """Count every original arena decision and refuse to cross the cap."""

    def __init__(self, limit: int, max_episode_steps: int) -> None:
        self.limit = int(limit)
        self.max_episode_steps = int(max_episode_steps)
        self.used = 0
        self.phase = "setup"
        self.by_phase: dict[str, int] = {}
        self.exhausted = False
        self.skipped: list[str] = []

    def start_episode(self) -> None:
        if self.used + self.max_episode_steps > self.limit:
            self.exhausted = True
            raise BudgetExceeded(self.phase)

    def spend(self) -> None:
        if self.used >= self.limit:
            self.exhausted = True
            raise BudgetExceeded(self.phase)
        self.used += 1
        self.by_phase[self.phase] = self.by_phase.get(self.phase, 0) + 1


# ---------------------------------------------------------------------------
# encoding
# ---------------------------------------------------------------------------
def encode_current(arena: Arena) -> np.ndarray:
    """Byte-for-byte reimplementation of tools/rl/v900_state_smoke.py::encode."""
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


def encode_goal(arena: Arena) -> np.ndarray:
    """Goal position observable at action time: episode.goal[arena.frame]."""
    goal = arena.episode.goal[arena.frame]
    return ((goal - LOW) / SPAN).astype(np.float32)


def encode_state(arena: Arena, *, with_goal: bool) -> np.ndarray:
    base = encode_current(arena)
    if not with_goal:
        return base
    return np.concatenate((base, encode_goal(arena))).astype(np.float32)


# ---------------------------------------------------------------------------
# geometry controllers
# ---------------------------------------------------------------------------
def safety_scores(position: np.ndarray, projectiles: np.ndarray) -> np.ndarray:
    """Per-action minimum projected clearance: the safety term of the reference score.

    Only the current player position, the current live projectiles and the constant
    VELOCITIES table are read.  Projectile TTL is a per-bullet validity horizon derived
    from the bullet's own in-field predicate, not a future position.
    """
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


def _remaining_scores(position: np.ndarray, goal: np.ndarray) -> np.ndarray:
    horizon = np.arange(1, 16, dtype=np.int32)
    player = np.clip(
        position + VELOCITIES[:, None, :] * horizon.clip(max=6)[None, :, None], LOW, HIGH
    )
    return np.linalg.norm(player[:, -1, :] - goal, axis=1) / SCALE


def _geometry_terms(arena: Arena, goal: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Safety and remaining-distance terms shared by the two geometry arms."""
    return safety_scores(arena.position, arena.projectiles), _remaining_scores(arena.position, goal)


def same_info_goal(arena: Arena) -> np.ndarray:
    """The only goal frame allowed to arm C: the one observable now."""
    return arena.episode.goal[arena.frame]


def geometry_same_info(arena: Arena) -> int:
    """Geometry score restricted to A u B information (no goal[frame + 4])."""
    safety, remaining = _geometry_terms(arena, same_info_goal(arena))
    return int(np.argmax(safety * 4 - remaining))


def geometry_values(arena: Arena, *, same_info: bool) -> np.ndarray:
    """Per-action decision values of the geometry score, for failure diagnosis."""
    if same_info:
        goal = same_info_goal(arena)
    else:
        goal = arena.episode.goal[min(arena.frame + 4, arena.episode.duration)]
    safety, remaining = _geometry_terms(arena, goal)
    return safety * 4 - remaining


def geometry_safety(arena: Arena) -> np.ndarray:
    safety, _ = _geometry_terms(arena, same_info_goal(arena))
    return safety


class NoGoalView:
    """Whitelist view of the arena for the no-goal arm.

    ``__slots__`` means there is no ``episode``, ``goal``, ``waves`` or ``frame``
    attribute to read, so ``geometry_no_goal`` cannot reach planning data even by
    mistake: the only observables are the current player position and the current
    projectile table.
    """

    __slots__ = ("position", "projectiles")

    def __init__(self, arena: Arena) -> None:
        self.position = arena.position
        self.projectiles = arena.projectiles


def geometry_no_goal(view: NoGoalView) -> int:
    """Same score as geometry_same_info with the goal/remaining term removed.

    ``argmax(safety * 4)`` keeps the exact arithmetic of the reference score minus the
    ``remaining`` term; ties therefore fall to the lowest action index.
    """
    return int(np.argmax(safety_scores(view.position, view.projectiles) * 4))


def no_goal_view_probe(arena: Arena) -> dict:
    """Record that the whitelist view refuses every privileged attribute."""
    view = NoGoalView(arena)
    probes = {}
    for name in ("episode", "goal", "waves", "frame", "duration"):
        try:
            getattr(view, name)
            probes[name] = "readable"
        except AttributeError as error:
            probes[name] = f"AttributeError: {error}"
    return probes


# ---------------------------------------------------------------------------
# danger diagnostics: is the most dangerous bullet outside the nearest K?
# ---------------------------------------------------------------------------
def _rank_record(current: np.ndarray, minimum: np.ndarray) -> dict:
    """Rank the minimum-clearance bullet under two object-selection orders.

    Order 1 = current distance (the order the 74-dim encoder uses).
    Order 2 = closest-approach distance (the same metric the danger uses).
    """
    order = np.argsort(current, kind="stable")
    rank_current = np.empty(len(current), dtype=np.int64)
    rank_current[order] = np.arange(1, len(current) + 1)
    alt_order = np.argsort(minimum, kind="stable")
    rank_alt = np.empty(len(current), dtype=np.int64)
    rank_alt[alt_order] = np.arange(1, len(current) + 1)
    danger = int(np.argmin(minimum))
    kept = order[:NEIGHBORS]
    alt_kept = alt_order[:NEIGHBORS]
    kept_set, alt_set = set(kept.tolist()), set(alt_kept.tolist())
    return {
        "rank_current": int(rank_current[danger]),
        "rank_alt": int(rank_alt[danger]),
        "outside_k": bool(rank_current[danger] > NEIGHBORS),
        "outside_k_alt": bool(rank_alt[danger] > NEIGHBORS),
        "top3_missed": int((rank_current[alt_order[:3]] > NEIGHBORS).sum()),
        "min_clearance": float(minimum[danger]),
        "gap": float(minimum[kept].min() - minimum[danger]),
        "jaccard": len(kept_set & alt_set) / len(kept_set | alt_set),
    }


def static_danger_scores(position: np.ndarray, bullets: np.ndarray,
                         horizons: tuple[int, ...]) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """Minimum clearance with the player held at its current position."""
    active = bullets[bullets[:, TTL] > 0]
    if not len(active):
        return {}
    span = max(horizons)
    steps = np.arange(1, span + 1, dtype=np.int32)
    future = active[None, :, :2] + steps[:, None, None] * active[None, :, VX:VY + 1]
    distance = np.linalg.norm(future - position[None, None, :], axis=-1)
    clearance = distance - active[None, :, RADIUS] - PLAYER_RADIUS
    clearance = np.where(steps[:, None] <= active[None, :, TTL], clearance, np.inf)
    current = np.linalg.norm(active[:, :2] - position, axis=1)
    return {horizon: (current, clearance[:horizon].min(axis=0)) for horizon in horizons}


def actual_danger_scores(positions: list[np.ndarray], projectiles: list[np.ndarray], index: int,
                         horizon: int) -> tuple[np.ndarray, np.ndarray] | None:
    """Minimum clearance against the player's actual future positions.

    The horizon is counted in decisions (2 game frames each); 7 decisions = 14 frames.
    Bullets are tracked by slot identity: a slot is only reused every ``WAVE_BLOCKS``
    waves (145 frames), far longer than the horizon, and the ``2 * h <= ttl`` mask proves
    the bullet is still the live occupant of that slot.
    """
    bullets = projectiles[index]
    slots = np.flatnonzero(bullets[:, TTL] > 0)
    if not len(slots):
        return None
    current = np.linalg.norm(bullets[slots, :2] - positions[index], axis=1)
    ttl = bullets[slots, TTL]
    minimum = np.full(len(slots), np.inf)
    for step in range(1, horizon + 1):
        following = index + step
        if following >= len(positions):
            break
        alive = 2 * step <= ttl
        if not alive.any():
            break
        future = projectiles[following][slots]
        distance = np.linalg.norm(future[:, :2] - positions[following], axis=1)
        clearance = distance - bullets[slots, RADIUS] - PLAYER_RADIUS
        minimum = np.minimum(minimum, np.where(alive, clearance, np.inf))
    if not np.isfinite(minimum).any():
        minimum = current - bullets[slots, RADIUS] - PLAYER_RADIUS
    return current, minimum


def danger_stats(arena: Arena, horizons: tuple[int, ...] = DANGER_HORIZONS) -> dict:
    """Single-state static hazard record used inside closed-loop traces."""
    active = int(np.count_nonzero(arena.projectiles[:, TTL] > 0))
    record: dict = {"active": active}
    if not active:
        return record
    scores = static_danger_scores(arena.position, arena.projectiles, horizons)
    if scores:
        current, _ = scores[max(horizons)]
        record["current_min_distance"] = float(current.min())
        record["current_mean_distance"] = float(current.mean())
    for horizon, (current, minimum) in scores.items():
        record[str(horizon)] = _rank_record(current, minimum)
    return record


class DangerEpisode:
    """Per-episode decision states needed for hindsight danger scoring."""

    def __init__(self) -> None:
        self.positions: list[np.ndarray] = []
        self.projectiles: list[np.ndarray] = []

    def add(self, arena: Arena) -> None:
        self.positions.append(arena.position.copy())
        self.projectiles.append(arena.projectiles.copy())


class _DangerBucket:
    """Accumulate per-decision danger records for one hazard definition."""

    def __init__(self) -> None:
        self.ranks: list[int] = []
        self.outside = 0
        self.rank_alt: list[int] = []
        self.outside_alt = 0
        self.top3_missed: list[int] = []
        self.jaccard: list[float] = []
        self.gaps: list[float] = []
        self.min_clearance: list[float] = []

    def add(self, record: dict) -> None:
        self.ranks.append(record["rank_current"])
        self.outside += int(record["outside_k"])
        self.rank_alt.append(record["rank_alt"])
        self.outside_alt += int(record["outside_k_alt"])
        self.top3_missed.append(record["top3_missed"])
        self.jaccard.append(record["jaccard"])
        self.gaps.append(record["gap"])
        self.min_clearance.append(record["min_clearance"])

    def summary(self, definition: str) -> dict:
        ranks = self.ranks
        count = len(ranks)
        buckets = {
            "1-12": sum(1 for rank in ranks if rank <= NEIGHBORS),
            "13-24": sum(1 for rank in ranks if NEIGHBORS < rank <= 24),
            "25-40": sum(1 for rank in ranks if 24 < rank <= 40),
            ">40": sum(1 for rank in ranks if rank > 40),
        }
        return {
            "danger_definition": definition,
            "decisions": count,
            "dangerous_bullet_rank_by_current_distance": {
                "exact": {str(rank): ranks.count(rank) for rank in range(1, NEIGHBORS + 1)},
                "buckets": buckets,
                "median": float(np.median(ranks)) if ranks else None,
                "p90": float(np.percentile(ranks, 90)) if ranks else None,
                "max": int(max(ranks)) if ranks else None,
            },
            "outside_nearest_k": {
                "count": self.outside,
                "decisions": count,
                "fraction": (self.outside / count) if count else 0.0,
                "ci95": wilson(self.outside, count),
                "k": NEIGHBORS,
            },
            "outside_nearest_k_closest_approach": {
                "count": self.outside_alt,
                "decisions": count,
                "fraction": (self.outside_alt / count) if count else 0.0,
                "note": "the most dangerous bullet is rank 1 under this same metric by "
                        "construction; the informative comparison is the Jaccard overlap "
                        "between the nearest-k set and the closest-approach-k set",
            },
            "top3_dangerous_outside_k": {
                "count": sum(self.top3_missed),
                "decisions": count,
                "fraction": (sum(self.top3_missed) / count) if count else 0.0,
            },
            "nearest_k_vs_dangerous_k_jaccard": {
                "mean": float(np.mean(self.jaccard)) if self.jaccard else None,
                "median": float(np.median(self.jaccard)) if self.jaccard else None,
            },
            "clearance_gap_kept_minus_dangerous": {
                "median": float(np.median(self.gaps)) if self.gaps else None,
                "p90": float(np.percentile(self.gaps, 90)) if self.gaps else None,
                "max": float(max(self.gaps)) if self.gaps else None,
            },
            "min_clearance_of_dangerous_bullet": {
                "median": float(np.median(self.min_clearance)) if self.min_clearance else None,
                "p10": float(np.percentile(self.min_clearance, 10)) if self.min_clearance else None,
            },
        }


class DangerTally:
    """Aggregate the danger diagnostics of one policy or state source."""

    def __init__(self, label: str, *, horizons: tuple[int, ...] = DANGER_HORIZONS,
                 actual_horizon: int = 7) -> None:
        self.label = label
        self.horizons = horizons
        self.actual_horizon = actual_horizon
        self.decisions = 0
        self.with_bullets = 0
        self.active = 0
        self.active_max = 0
        self.static = {horizon: _DangerBucket() for horizon in horizons}
        self.actual = _DangerBucket()

    def add_episode(self, positions: list[np.ndarray], projectiles: list[np.ndarray]) -> None:
        count = len(positions)
        self.decisions += count
        for index in range(count):
            bullets = projectiles[index]
            active = int(np.count_nonzero(bullets[:, TTL] > 0))
            self.active += active
            self.active_max = max(self.active_max, active)
            if not active:
                continue
            self.with_bullets += 1
            scores = static_danger_scores(positions[index], bullets, self.horizons)
            for horizon, (current, minimum) in scores.items():
                self.static[horizon].add(_rank_record(current, minimum))
            actual = actual_danger_scores(positions, projectiles, index, self.actual_horizon)
            if actual is not None:
                self.actual.add(_rank_record(*actual))

    def summary(self) -> dict:
        return {
            "source": self.label,
            "decisions": self.decisions,
            "decisions_with_bullets": self.with_bullets,
            "active_bullets_mean": (self.active / self.decisions) if self.decisions else 0.0,
            "active_bullets_max": self.active_max,
            "static_player": {
                str(horizon): bucket.summary(
                    f"min clearance over the next {horizon} game frames, player held at its "
                    f"current position, bullet extrapolated linearly")
                for horizon, bucket in self.static.items()
            },
            "actual_trajectory": self.actual.summary(
                f"min clearance over the next {self.actual_horizon} decisions "
                f"({2 * self.actual_horizon} game frames) between each live bullet and the "
                f"player's actual future positions in the recorded episode"),
            "active_bullets_above_k": {
                "count": self.with_bullets,
                "fraction": (self.with_bullets / self.decisions) if self.decisions else 0.0,
                "mean_dropped": max(0.0, (self.active / self.decisions) - NEIGHBORS)
                if self.decisions else 0.0,
            },
        }


# ---------------------------------------------------------------------------
# small statistics helpers
# ---------------------------------------------------------------------------
def wilson(k: int, n: int, z: float = 1.959963984540054) -> list[float] | None:
    if n <= 0:
        return None
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, centre - half), min(1.0, centre + half)]


def sha256_array(array: np.ndarray) -> str:
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(str(array.dtype).encode())
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def model_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(np.ascontiguousarray(parameter.detach().numpy()).tobytes())
    return digest.hexdigest()


def event_names(bits: int) -> list[str]:
    return [event.name.lower() for event in Event if event & bits]


# ---------------------------------------------------------------------------
# rollout plumbing
# ---------------------------------------------------------------------------
def run_episode(
    seed: int,
    family: str,
    policy,
    *,
    budget: Budget,
    frame_limit: int | None = None,
    before=None,
    after=None,
) -> dict:
    arena = Arena(pixels=False)
    arena.reset(seed, Task(TASK_NAME, DIFFICULTY, family, frame_limit=frame_limit))
    budget.start_episode()
    history = {"actions": [], "frames": [], "events": []}
    while not arena.done:
        budget.spend()
        action = int(policy(arena))
        history["actions"].append(action)
        history["frames"].append(int(arena.frame))
        if before is not None:
            before(arena, action, history)
        transition = arena.step(action)
        events = int(transition.events)
        history["events"].append(events)
        if after is not None:
            after(arena, action, events, history)
    return {
        "seed": seed,
        "family": family,
        "frames": int(arena.frame),
        "outcome": arena.outcome.name.lower(),
        "decisions": len(history["actions"]),
        "actions": history["actions"],
        "history": history,
    }


def make_mlp_policy(model: nn.Module, *, with_goal: bool):
    def policy(arena: Arena) -> int:
        with torch.inference_mode():
            state = encode_state(arena, with_goal=with_goal)
            return int(model(torch.from_numpy(state)).argmax().item())
    return policy


def make_masked_policy(model: nn.Module, *, mask_blocks: bool):
    """Evaluation policy for the neighbor-mask / position-only negatives."""

    def policy(arena: Arena) -> int:
        state = encode_current(arena)
        if mask_blocks:
            state = state.copy()
            state[2:] = 0.0
        with torch.inference_mode():
            return int(model(torch.from_numpy(state)).argmax().item())
    return policy


def make_shifted_policy(model: nn.Module):
    """Deploy with the observation one decision late (the temporal-shift negative)."""
    state = {"previous": None}

    def policy(arena: Arena) -> int:
        current = encode_current(arena)
        observation = current if state["previous"] is None else state["previous"]
        state["previous"] = current
        with torch.inference_mode():
            return int(model(torch.from_numpy(observation)).argmax().item())
    return policy


# ---------------------------------------------------------------------------
# fitting
# ---------------------------------------------------------------------------
def classification_metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Top-1 plus the diagnostics needed to tell learning from majority-class collapse."""
    predictions = logits.argmax(dim=-1)
    counts = torch.bincount(labels, minlength=ACTIONS)
    majority = int(counts.argmax())
    top1 = float((predictions == labels).float().mean().item())
    majority_share = float(counts[majority].item() / counts.sum().item())
    mask = labels != majority
    non_majority = (float((predictions[mask] == labels[mask]).float().mean().item())
                    if bool(mask.any()) else None)
    recalls = []
    for label in range(ACTIONS):
        support = labels == label
        if bool(support.any()):
            recalls.append(float((predictions[support] == label).float().mean().item()))
    predicted = torch.bincount(predictions, minlength=ACTIONS)
    return {
        "top1": top1,
        "majority_action": majority,
        "majority_share": majority_share,
        "top1_minus_majority": top1 - majority_share,
        "non_majority_recall": non_majority,
        "macro_recall": (sum(recalls) / len(recalls)) if recalls else None,
        "predicted_histogram": predicted.tolist(),
        "predicted_action0_share": float(predicted[0].item() / predicted.sum().item()),
    }


def fit(
    inputs: torch.Tensor,
    labels: torch.Tensor,
    *,
    features: int,
    updates: int = FIT_UPDATES,
    seed: int = MODEL_SEED,
    batch: int = FIT_BATCH,
) -> tuple[nn.Module, dict]:
    torch.manual_seed(seed)
    model = nn.Sequential(
        nn.Linear(features, HIDDEN[0]), nn.ReLU(),
        nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
        nn.Linear(HIDDEN[1], ACTIONS),
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def metrics() -> dict:
        record = classification_metrics(model(inputs), labels)
        record["loss"] = float(nn.functional.cross_entropy(model(inputs), labels).item())
        return record

    before = metrics()
    for _ in range(updates):
        indices = torch.randint(len(labels), (min(batch, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    model.eval()
    FIT_COUNTER["updates"] += int(updates)
    return model, {
        "before": before,
        "after": metrics(),
        "rows": int(len(labels)),
        "updates": int(updates),
        "features": int(features),
        "batch": int(min(batch, len(labels))),
        "lr": FIT_LR,
        "seed": seed,
        "hidden": list(HIDDEN),
        "weights_sha256": model_digest(model),
    }


def tiny_fit_probe(inputs: torch.Tensor, labels: torch.Tensor, probe: torch.Tensor, *, features: int,
                   updates: int) -> dict:
    if len(labels) < len(probe):
        probe = torch.arange(len(labels))
    model, metrics = fit(inputs[probe], labels[probe], features=features, updates=updates)
    metrics = dict(metrics)
    metrics["probe_rows"] = int(len(probe))
    metrics["pass"] = bool(metrics["after"]["top1"] >= 0.95)
    return metrics


# ---------------------------------------------------------------------------
# data collection and arms
# ---------------------------------------------------------------------------
def collect_training(budget: Budget, danger: DangerTally, smoke) -> dict:
    observations: list[np.ndarray] = []
    goals: list[np.ndarray] = []
    labels: list[int] = []
    rollouts = []
    goal_gap = {"decisions": 0, "different": 0, "abs_dx": [], "abs_dy": []}
    parity = {"reference": "tools/rl/v900_state_smoke.py::encode", "available": smoke is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": 0.0}
    if smoke is None:
        parity["note"] = "smoke module not loaded in this run; parity not checked"

    def record_state(arena: Arena, action: int, episode: DangerEpisode) -> None:
        observations.append(encode_current(arena))
        goals.append(encode_goal(arena))
        labels.append(action)
        episode.add(arena)
        current = arena.episode.goal[arena.frame]
        privileged = arena.episode.goal[min(arena.frame + 4, arena.episode.duration)]
        goal_gap["decisions"] += 1
        goal_gap["different"] += int(bool(current[0] != privileged[0] or current[1] != privileged[1]))
        goal_gap["abs_dx"].append(abs(int(current[0]) - int(privileged[0])))
        goal_gap["abs_dy"].append(abs(int(current[1]) - int(privileged[1])))
        if smoke is not None:
            reference = smoke.encode(arena)
            probe = encode_current(arena)
            parity["states_checked"] += 1
            if reference.shape != probe.shape or not np.array_equal(reference, probe):
                parity["array_equal"] = False
                parity["max_abs_diff"] = max(
                    parity["max_abs_diff"],
                    float(np.max(np.abs(reference.astype(np.float64) - probe.astype(np.float64)))),
                )

    for seed in TRAIN_ROOTS:
        episode = DangerEpisode()

        def before(arena: Arena, action: int, history: dict, _episode=episode) -> None:
            record_state(arena, action, _episode)

        result = run_episode(seed, "train", geometry_action, budget=budget, before=before)
        danger.add_episode(episode.positions, episode.projectiles)
        rollouts.append({key: result[key] for key in ("seed", "frames", "outcome", "decisions")})
    return {
        "observations": np.stack(observations),
        "goals": np.stack(goals),
        "labels": np.asarray(labels, dtype=np.int64),
        "rollouts": rollouts,
        "parity": parity,
        "goal_privilege_gap": {
            "description": "goal[arena.frame] (observable, used by B and C) versus "
                           "goal[min(frame + 4, duration)] (privileged, used by geometry_full)",
            "decisions": goal_gap["decisions"],
            "different": goal_gap["different"],
            "different_fraction": goal_gap["different"] / goal_gap["decisions"]
            if goal_gap["decisions"] else 0.0,
            "abs_dx_median": float(np.median(goal_gap["abs_dx"])) if goal_gap["abs_dx"] else None,
            "abs_dx_p90": float(np.percentile(goal_gap["abs_dx"], 90)) if goal_gap["abs_dx"] else None,
            "abs_dy_max": float(max(goal_gap["abs_dy"])) if goal_gap["abs_dy"] else None,
        },
    }


def select_best_constant(budget: Budget, *, roots: tuple[int, ...], frame_limit: int) -> dict:
    table = []
    for action in range(ACTIONS):
        survival = []
        decisions = 0
        for root in roots:
            result = run_episode(root, "train", lambda _arena, k=action: k,
                                 budget=budget, frame_limit=frame_limit)
            survival.append(result["frames"])
            decisions += result["decisions"]
        table.append({
            "action": action,
            "mean_frames": float(np.mean(survival)),
            "min_frames": int(min(survival)),
            "survival": survival,
            "decisions": decisions,
        })
    ranked = sorted(table, key=lambda row: (-row["mean_frames"], -sum(row["survival"]), row["action"]))
    return {
        "criterion": "mean survival frames on capped training roots (success is unreachable "
                     "because duration=216 > frame_limit); tie-break = lower action index",
        "selection_metric": "closed_loop_survival_frames",
        "not_selected_by": "fit top-1",
        "roots": list(roots),
        "frame_limit": int(frame_limit),
        "successes_possible": False,
        "table": table,
        "ranked": ranked,
        "selected_action": int(ranked[0]["action"]),
    }


def evaluate_arm(
    name: str,
    policy_for,
    *,
    budget: Budget,
    roots: tuple[int, ...],
    danger: DangerTally | None = None,
    trace: bool = False,
    obs_for_shift: list[np.ndarray] | None = None,
) -> dict:
    cells = []
    traces = []
    for family in FAMILIES:
        histogram = np.zeros(ACTIONS, dtype=np.int64)
        rows = []
        for root in roots:
            policy = policy_for(root, family)
            episode_histogram = np.zeros(ACTIONS, dtype=np.int64)
            episode_danger = DangerEpisode()

            def before(arena: Arena, action: int, history: dict, *, _hist=episode_histogram,
                       _danger=episode_danger) -> None:
                _hist[action] += 1
                if danger is not None:
                    _danger.add(arena)
                if trace:
                    history.setdefault("positions", []).append(arena.position.tolist())
                    history.setdefault("values", []).append(
                        geometry_values(arena, same_info=True).astype(float).tolist())
                    history.setdefault("safety", []).append(
                        geometry_safety(arena).astype(float).tolist())
                    history.setdefault("teacher", []).append(int(geometry_action(arena)))
                    history.setdefault("same_info", []).append(int(geometry_same_info(arena)))
                    history.setdefault("danger", []).append(danger_stats(arena))
                    history.setdefault("obs", []).append(encode_current(arena))
                    if obs_for_shift is not None:
                        obs_for_shift.append(encode_current(arena))

            result = run_episode(root, family, policy, budget=budget, before=before)
            if danger is not None:
                danger.add_episode(episode_danger.positions, episode_danger.projectiles)
            histogram += episode_histogram
            row = {
                "seed": root,
                "family": family,
                "frames": result["frames"],
                "outcome": result["outcome"],
                "decisions": result["decisions"],
                "dominant_action": int(episode_histogram.argmax()),
                "dominant_share": float(episode_histogram.max() / max(1, episode_histogram.sum())),
            }
            rows.append(row)
            if trace:
                traces.append(result)

        total = int(histogram.sum())
        cells.append({
            "family": family,
            "policy": name,
            "episodes": len(rows),
            "successes": sum(1 for row in rows if row["outcome"] == "success"),
            "outcomes": {outcome: sum(1 for row in rows if row["outcome"] == outcome)
                         for outcome in sorted({row["outcome"] for row in rows})},
            "mean_frames": float(np.mean([row["frames"] for row in rows])),
            "median_frames": float(np.median([row["frames"] for row in rows])),
            "mean_decisions": float(np.mean([row["decisions"] for row in rows])),
            "decisions": total,
            "dominant_action": int(histogram.argmax()),
            "dominant_share": float(histogram.max() / total) if total else 0.0,
            "action_histogram": histogram.tolist(),
            "action0_share": float(histogram[0] / total) if total else 0.0,
            "action9_share": float(histogram[9] / total) if total else 0.0,
            "rows": rows,
        })
    return {"cells": cells, "traces": traces}


def summarise_cells(cells: list[dict]) -> dict:
    return {
        cell["family"]: {
            "episodes": cell["episodes"],
            "successes": cell["successes"],
            "success_rate": cell["successes"] / cell["episodes"] if cell["episodes"] else 0.0,
            "mean_frames": cell["mean_frames"],
            "median_frames": cell["median_frames"],
            "dominant_action": cell["dominant_action"],
            "dominant_share": cell["dominant_share"],
            "action_histogram": cell["action_histogram"],
            "decisions": cell["decisions"],
        }
        for cell in cells
    }


def agreement(traces: list[dict]) -> dict:
    """Closed-loop action agreement with the two geometry arms on visited states."""
    teacher = same = total = 0
    for result in traces:
        history = result["history"]
        for action, geometry, same_info in zip(history["actions"], history["teacher"],
                                               history["same_info"]):
            total += 1
            teacher += int(action == geometry)
            same += int(action == same_info)
    return {
        "decisions": total,
        "with_geometry_full": (teacher / total) if total else None,
        "with_geometry_same_info": (same / total) if total else None,
    }


def analyse_first_failure(traces: list[dict], *, arm: str) -> dict | None:
    for family in FAMILIES:
        for result in traces:
            if result["family"] != family or result["outcome"] == "success":
                continue
            history = result["history"]
            count = len(history["actions"])
            if count == 0:
                continue
            last = count - 1
            values = np.asarray(history["values"][last], dtype=float)
            safety = np.asarray(history["safety"][last], dtype=float)
            chosen = int(history["actions"][last])
            best = int(np.argmax(values))
            first_divergence = next(
                (index for index in range(count)
                 if history["actions"][index] != history["teacher"][index]), None)
            record = {
                "arm": arm,
                "seed": result["seed"],
                "family": family,
                "decision_index": last,
                "frame": history["frames"][last],
                "player_position_fixed": history["positions"][last],
                "player_position_game_px": [round(value / SCALE, 2)
                                            for value in history["positions"][last]],
                "mlp_action": chosen,
                "geometry_full_action": int(history["teacher"][last]),
                "geometry_same_info_action": int(history["same_info"][last]),
                "best_same_info_action": best,
                "same_info_value_chosen": float(values[chosen]),
                "same_info_value_best": float(values[best]),
                "same_info_value_margin": float(values[best] - values[chosen]),
                "safety_chosen": float(safety[chosen]),
                "safety_best": float(safety[best]),
                "danger_at_decision": history["danger"][last],
                "consequence": {
                    "events": event_names(history["events"][last]),
                    "outcome": result["outcome"],
                    "frames_survived": result["frames"],
                    "decisions": result["decisions"],
                },
                "first_divergence": None if first_divergence is None else {
                    "decision_index": first_divergence,
                    "frame": history["frames"][first_divergence],
                    "mlp_action": int(history["actions"][first_divergence]),
                    "geometry_full_action": int(history["teacher"][first_divergence]),
                    "frames_before_death": result["frames"] - history["frames"][first_divergence],
                },
            }
            record["mechanism"] = (
                f"frame {record['frame']}: MLP 选动作 {chosen}（同信息评分 "
                f"{record['same_info_value_chosen']:.2f}，最优动作 {best} 评分 "
                f"{record['same_info_value_best']:.2f}，差 {record['same_info_value_margin']:.2f}，"
                f"安全性 {record['safety_chosen']:.2f} vs {record['safety_best']:.2f}），"
                f"几何臂选 {record['geometry_full_action']}、同信息臂选 "
                f"{record['geometry_same_info_action']}；该决策后 events="
                f"{record['consequence']['events']}，第 "
                f"{record['consequence']['frames_survived']} 帧死亡。"
            )
            return record
    return None


# ---------------------------------------------------------------------------
# negative controls
# ---------------------------------------------------------------------------
def corrupt_labels(labels: np.ndarray, *, seed: int = 4242) -> tuple[np.ndarray, dict]:
    generator = np.random.default_rng([seed, len(labels)])
    permutation = generator.permutation(len(labels))
    shuffled = labels[permutation]
    return shuffled, {
        "method": "random permutation of the label vector, fit on unchanged inputs",
        "seed": seed,
        "changed_fraction": float(np.mean(shuffled != labels)),
        "same_index_fraction": float(np.mean(shuffled == labels)),
        "label_sha256": sha256_array(shuffled),
    }


def mask_neighbor_blocks(states: np.ndarray) -> tuple[np.ndarray, dict]:
    masked = states.copy()
    masked[:, 2:] = 0.0
    return masked, {
        "method": "zero all 12 neighbor blocks (dx,dy,vx,vy,radius,valid)",
        "non_position_columns_all_zero": bool(np.all(masked[:, 2:] == 0)),
        "sha256": sha256_array(masked),
    }


def position_only(states: np.ndarray) -> tuple[np.ndarray, dict]:
    masked = np.zeros_like(states)
    masked[:, :2] = states[:, :2]
    return masked, {
        "method": "keep the 2 player-position features, zero the other 72, valid=0",
        "sha256": sha256_array(masked),
    }


def shift_pairs(states: np.ndarray, labels: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    shifted_states = states[:-1]
    shifted_labels = labels[1:]
    return shifted_states, shifted_labels, {
        "method": "pair observation at decision t with label at decision t+1 "
                  "(one decision = 2 game frames; smallest representable offset)",
        "rows": int(len(shifted_labels)),
        "label_change_rate": float(np.mean(labels[1:] != labels[:-1])),
        "same_label_fraction": float(np.mean(labels[1:] == labels[:-1])),
        "shifted_label_sha256": sha256_array(shifted_labels),
    }


def model_action_agreement(first: nn.Module, second: nn.Module, states: np.ndarray) -> dict | None:
    """How often two models pick the same action on the same decision states."""
    if len(states) == 0:
        return None
    tensor = torch.from_numpy(np.stack(states))
    with torch.inference_mode():
        left = first(tensor).argmax(dim=-1)
        right = second(tensor).argmax(dim=-1)
    different = int((left != right).sum().item())
    return {
        "states": int(len(states)),
        "agreement": 1.0 - different / len(states),
        "different": different,
    }


def argmax_shift_rate(model: nn.Module, states: np.ndarray) -> dict:
    """Fraction of consecutive decision states where a 1-step stale observation flips the action."""
    if len(states) < 2:
        return {"pairs": 0, "flip_fraction": None}
    with torch.inference_mode():
        current = model(torch.from_numpy(states)).argmax(dim=-1).numpy()
    flips = int(np.sum(current[1:] != current[:-1]))
    return {
        "pairs": int(len(states) - 1),
        "flip_fraction": float(flips / (len(states) - 1)),
        "flip_count": flips,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_roots(text: str, default: tuple[int, ...]) -> tuple[int, ...]:
    if not text:
        return default
    return tuple(int(part) for part in text.split(",") if part.strip())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the machine-readable JSON")
    parser.add_argument("--train-roots", default="", help="comma list, default 9000-9015")
    parser.add_argument("--eval-roots", default="", help="comma list, default 9100-9111")
    parser.add_argument("--negative-roots", default="", help="comma list, default eval roots[:4]")
    parser.add_argument("--updates", type=int, default=FIT_UPDATES)
    parser.add_argument("--model-seed", type=int, default=MODEL_SEED)
    parser.add_argument("--max-decisions", type=int, default=DECISION_LIMIT)
    parser.add_argument("--quick", action="store_true", help="tiny panel for tests")
    parser.add_argument("--skip-smoke-parity", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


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


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()

    train_roots = parse_roots(args.train_roots, TRAIN_ROOTS)
    eval_roots = parse_roots(args.eval_roots, EVAL_ROOTS)
    negative_roots = parse_roots(args.negative_roots, NEGATIVE_ROOTS)
    updates = args.updates
    constant_roots = train_roots[:4] if len(train_roots) >= 4 else train_roots
    constant_frame_limit = CONSTANT_FRAME_LIMIT
    if args.quick:
        train_roots = train_roots[:2]
        eval_roots = eval_roots[:2]
        negative_roots = negative_roots[:1]
        constant_roots = train_roots[:2]
        constant_frame_limit = 20
        updates = min(updates, 40)

    budget = Budget(args.max_decisions, MAX_EPISODE_DECISIONS)
    danger_train = DangerTally("train_geometry_states")
    danger_c: DangerTally | None = None
    danger_d: DangerTally | None = None
    danger_no_goal: DangerTally | None = None
    phases: list[dict] = []

    smoke, smoke_error = (None, "skipped") if (args.skip_smoke_parity or args.quick) else load_smoke_module()
    if args.quick:
        smoke_error = "quick mode"
    contract = {
        "smoke_module": str(SMOKE_PATH),
        "loaded": smoke is not None,
        "error": smoke_error,
    }
    if smoke is not None:
        contract.update({
            "neighbors_match": int(smoke.NEIGHBORS) == NEIGHBORS,
            "features_match": int(smoke.FEATURES) == FEATURES,
            "train_roots_match": tuple(smoke.TRAIN_SEEDS) == tuple(TRAIN_ROOTS),
            "eval_roots_match": tuple(smoke.EVAL_SEEDS) == tuple(EVAL_ROOTS),
            "span_match": bool(np.array_equal(smoke.SPAN, SPAN)),
        })

    # -- training state table -------------------------------------------------
    budget.phase = "train_collection"
    mark = time.perf_counter()
    if args.skip_smoke_parity or args.quick:
        smoke_for_parity = None
    else:
        smoke_for_parity = smoke
    training = collect_training(budget, danger_train, smoke_for_parity)
    phases.append({"phase": "train_collection", "decisions": budget.by_phase.get("train_collection", 0),
                   "seconds": time.perf_counter() - mark})

    observations = training["observations"]
    goals = training["goals"]
    labels = training["labels"]
    observations_goal = np.concatenate((observations, goals), axis=1).astype(np.float32)
    label_histogram = np.bincount(labels, minlength=ACTIONS).astype(np.int64)
    majority_action = int(label_histogram.argmax())
    majority_share = float(label_histogram.max() / label_histogram.sum())
    inputs = torch.from_numpy(observations)
    inputs_goal = torch.from_numpy(observations_goal)
    targets = torch.tensor(labels, dtype=torch.long)
    probe = torch.randperm(len(labels), generator=torch.Generator().manual_seed(9000))[:64]

    # -- best constant selection ---------------------------------------------
    budget.phase = "constant_selection"
    mark = time.perf_counter()
    constant = select_best_constant(budget, roots=constant_roots, frame_limit=constant_frame_limit)
    phases.append({"phase": "constant_selection",
                   "decisions": budget.by_phase.get("constant_selection", 0),
                   "seconds": time.perf_counter() - mark})

    # -- fits -----------------------------------------------------------------
    budget.phase = "fit"
    mark = time.perf_counter()
    model_a, fit_a = fit(inputs, targets, features=FEATURES, updates=updates, seed=args.model_seed)
    tiny_a = tiny_fit_probe(inputs, targets, probe, features=FEATURES, updates=updates)
    model_b, fit_b = fit(inputs_goal, targets, features=FEATURES_GOAL, updates=updates,
                         seed=args.model_seed)
    tiny_b = tiny_fit_probe(inputs_goal, targets, probe, features=FEATURES_GOAL, updates=updates)
    phases.append({"phase": "fit", "decisions": 0, "seconds": time.perf_counter() - mark})

    probe_arena = Arena(pixels=False)
    probe_arena.reset(TRAIN_ROOTS[0], Task(TASK_NAME, DIFFICULTY, "train"))
    no_goal_probe = no_goal_view_probe(probe_arena)

    arms: dict[str, dict] = {}
    shift_observations: list[np.ndarray] = []

    def evaluate(name: str, policy_for, *, danger: DangerTally | None = None,
                 trace: bool = False) -> dict:
        budget.phase = f"eval:{name}"
        mark = time.perf_counter()
        out = evaluate_arm(name, policy_for, budget=budget, roots=eval_roots, danger=danger,
                           trace=trace, obs_for_shift=shift_observations if name == "mlp_current" else None)
        phases.append({"phase": budget.phase, "decisions": budget.by_phase.get(budget.phase, 0),
                       "seconds": time.perf_counter() - mark})
        return out

    budget.phase = "arm:mlp_current"
    danger_a = DangerTally("closed_loop:mlp_current")
    result_a = evaluate("mlp_current", lambda root, family: make_mlp_policy(model_a, with_goal=False),
                        danger=danger_a, trace=True)
    arms["mlp_current"] = {
        "kind": "mlp",
        "features": FEATURES,
        "information": "player position + 12 nearest bullets (pos/vel/radius/valid)",
        "fit": fit_a,
        "tiny_fit": tiny_a,
        "cells": result_a["cells"],
        "summary": summarise_cells(result_a["cells"]),
        "closed_loop_agreement": agreement(result_a["traces"]),
        "first_failure": analyse_first_failure(result_a["traces"], arm="mlp_current"),
    }

    budget.phase = "arm:mlp_current_goal"
    danger_b = DangerTally("closed_loop:mlp_current_goal")
    result_b = evaluate("mlp_current_goal",
                        lambda root, family: make_mlp_policy(model_b, with_goal=True),
                        danger=danger_b, trace=True)
    arms["mlp_current_goal"] = {
        "kind": "mlp",
        "features": FEATURES_GOAL,
        "information": "A + goal[arena.frame] (observable at action time)",
        "fit": fit_b,
        "tiny_fit": tiny_b,
        "cells": result_b["cells"],
        "summary": summarise_cells(result_b["cells"]),
        "closed_loop_agreement": agreement(result_b["traces"]),
        "first_failure": analyse_first_failure(result_b["traces"], arm="mlp_current_goal"),
    }

    try:
        budget.phase = "arm:geometry_same_info"
        danger_c = DangerTally("closed_loop:geometry_same_info")
        result_c = evaluate("geometry_same_info", lambda root, family: geometry_same_info,
                            danger=danger_c, trace=True)
        arms["geometry_same_info"] = {
            "kind": "controller",
            "information": {
                "reads": ["arena.position", "arena.projectiles[:, x,y,vx,vy,radius,ttl]",
                          "arena.frame", "arena.episode.goal[arena.frame]", "VELOCITIES (constant)"],
                "never_reads": ["arena.episode.waves", "arena.episode.goal[frame + k]",
                                "future projectile positions", "arena.episode.duration"],
            },
            "cells": result_c["cells"],
            "summary": summarise_cells(result_c["cells"]),
            "closed_loop_agreement": agreement(result_c["traces"]),
        }
        budget.phase = "arm:geometry_full"
        danger_d = DangerTally("closed_loop:geometry_full")
        result_d = evaluate("geometry_full", lambda root, family: geometry_action, danger=danger_d,
                            trace=True)
        arms["geometry_full"] = {
            "kind": "controller",
            "information": "reference.geometry_action: goal[min(frame + 4, duration)] (privileged)",
            "cells": result_d["cells"],
            "summary": summarise_cells(result_d["cells"]),
            "closed_loop_agreement": agreement(result_d["traces"]),
        }
        budget.phase = "arm:geometry_no_goal"
        danger_no_goal = DangerTally("closed_loop:geometry_no_goal")

        def no_goal_factory(_root: int, _family: str):
            def policy(arena: Arena) -> int:
                return geometry_no_goal(NoGoalView(arena))
            return policy

        result_ng = evaluate("geometry_no_goal", no_goal_factory, danger=danger_no_goal,
                             trace=True)
        arms["geometry_no_goal"] = {
            "kind": "controller",
            "information": {
                "reads": ["NoGoalView.position", "NoGoalView.projectiles[:, x,y,vx,vy,radius,ttl]",
                          "VELOCITIES (constant table)", "LOW/HIGH/SCALE/PLAYER_RADIUS (constants)"],
                "never_reads": ["arena.episode", "arena.episode.goal", "arena.episode.waves",
                                "arena.episode.duration", "arena.frame",
                                "future projectile positions"],
                "score": "argmax(safety * 4), i.e. the geometry_same_info score with the "
                         "goal/remaining term removed",
                "tie_policy": "np.argmax returns the lowest action index on exact ties, so a "
                              "state where every action is equally safe falls to action 0",
                "purity_view": {
                    "class": "NoGoalView",
                    "slots": ["position", "projectiles"],
                    "attribute_probe": no_goal_probe,
                    "note": "the policy receives a __slots__ proxy with no episode/goal/waves/"
                            "frame attribute, so goal access is structurally impossible",
                },
            },
            "cells": result_ng["cells"],
            "summary": summarise_cells(result_ng["cells"]),
            "closed_loop_agreement": agreement(result_ng["traces"]),
        }
    except BudgetExceeded:
        budget.skipped.append("geometry arms")

    budget.phase = "arm:random"
    try:
        def random_factory(root: int, family: str):
            generator = np.random.default_rng([args.model_seed, root])
            return lambda _arena: int(generator.integers(ACTIONS))
        result_e = evaluate("random", random_factory)
        arms["random"] = {"kind": "control", "cells": result_e["cells"],
                          "summary": summarise_cells(result_e["cells"])}
    except BudgetExceeded:
        budget.skipped.append("random")

    budget.phase = "arm:best_constant"
    try:
        constant_action = int(constant["selected_action"])
        result_f = evaluate("best_constant", lambda root, family: (lambda _arena, k=constant_action: k))
        arms["best_constant"] = {
            "kind": "control",
            "selected_action": constant_action,
            "selection": constant,
            "cells": result_f["cells"],
            "summary": summarise_cells(result_f["cells"]),
        }
    except BudgetExceeded:
        budget.skipped.append("best_constant")

    budget.phase = "diagnostic:constant_zero"
    try:
        result_zero = evaluate("constant_zero", lambda root, family: (lambda _arena: 0))
        constant_zero = {"action": 0, "cells": result_zero["cells"],
                         "summary": summarise_cells(result_zero["cells"]),
                         "purpose": "reference for the collapse observed in the negative controls"}
    except BudgetExceeded:
        constant_zero = None
        budget.skipped.append("constant_zero")

    # -- negative controls ----------------------------------------------------
    negatives: dict = {
        "panel": {"roots": list(negative_roots), "families": list(FAMILIES),
                  "episodes": len(negative_roots) * len(FAMILIES)},
        "cases": [],
    }
    normal_fit = fit_a
    normal_cells = arms["mlp_current"]["cells"]

    def subset_numbers(cells: list[dict], traces: list[dict]) -> dict:
        rows = [row for cell in cells for row in cell["rows"] if row["seed"] in negative_roots]
        traces_subset = [trace for trace in traces if trace["seed"] in negative_roots]
        histogram = np.zeros(ACTIONS, dtype=np.int64)
        for trace in traces_subset:
            for action in trace["history"]["actions"]:
                histogram[action] += 1
        return {
            "episodes": len(rows),
            "successes": sum(1 for row in rows if row["outcome"] == "success"),
            "mean_frames": float(np.mean([row["frames"] for row in rows])),
            "median_frames": float(np.median([row["frames"] for row in rows])),
            "decisions": int(histogram.sum()),
            "dominant_action": int(histogram.argmax()),
            "dominant_share": float(histogram.max() / max(1, histogram.sum())),
            "action_histogram": histogram.tolist(),
            "rows": rows,
        }

    normal_subset_numbers = subset_numbers(normal_cells, result_a["traces"])
    normal_frames = {(row["seed"], row["family"]): row["frames"]
                     for row in normal_subset_numbers["rows"]}
    negatives["normal_reference"] = {
        "arm": "mlp_current",
        "fit_top1": normal_fit["after"]["top1"],
        "fit": normal_fit["after"],
        **normal_subset_numbers,
    }

    def broken_comparison(cells: list[dict]) -> dict:
        rows = [row for cell in cells for row in cell["rows"]]
        changed = sum(1 for row in rows
                      if normal_frames.get((row["seed"], row["family"])) != row["frames"])
        return {
            "frames_changed_count": changed,
            "frames_changed_fraction": changed / len(rows) if rows else 0.0,
            "mean_frames_delta": float(np.mean([row["frames"] for row in rows]))
            - normal_subset_numbers["mean_frames"],
            "per_root": [{"seed": row["seed"], "family": row["family"],
                          "frames": row["frames"], "outcome": row["outcome"],
                          "normal_frames": normal_frames.get((row["seed"], row["family"]))}
                         for row in rows],
        }

    # 1. shuffled labels
    if "mlp_current" in arms:
        shuffled_labels, shuffle_info = corrupt_labels(labels)
        shuffled_targets = torch.tensor(shuffled_labels, dtype=torch.long)
        budget.phase = "negative:label_shuffle:fit"
        model_shuffle, fit_shuffle = fit(inputs, shuffled_targets, features=FEATURES,
                                         updates=updates, seed=args.model_seed)
        budget.phase = "negative:label_shuffle:eval"
        mark = time.perf_counter()
        result_shuffle = evaluate_arm("label_shuffle",
                                      lambda root, family: make_mlp_policy(model_shuffle, with_goal=False),
                                      budget=budget, roots=negative_roots, trace=True)
        phases.append({"phase": "negative:label_shuffle",
                       "decisions": sum(cell["decisions"] for cell in result_shuffle["cells"]),
                       "seconds": time.perf_counter() - mark})
        shuffled_successes = sum(cell["successes"] for cell in result_shuffle["cells"])
        negatives["cases"].append({
            "id": "label_shuffle",
            "corruption": shuffle_info,
            "fit": fit_shuffle,
            "closed_loop": {"cells": result_shuffle["cells"],
                            "summary": summarise_cells(result_shuffle["cells"])},
            "agreement": agreement(result_shuffle["traces"]),
            "vs_normal": broken_comparison(result_shuffle["cells"]),
            "normal": {
                "fit_top1": normal_fit["after"]["top1"],
                "closed_loop_agreement": arms["mlp_current"]["closed_loop_agreement"],
                **normal_subset_numbers,
            },
            "detection": {
                "top1_normal": normal_fit["after"]["top1"],
                "top1_broken": fit_shuffle["after"]["top1"],
                "top1_delta": fit_shuffle["after"]["top1"] - normal_fit["after"]["top1"],
                "majority_baseline": majority_share,
                "closed_loop_success_normal": normal_subset_numbers["successes"],
                "closed_loop_success_broken": shuffled_successes,
                "mean_frames_normal": normal_subset_numbers["mean_frames"],
                "mean_frames_broken": float(np.mean(
                    [row["frames"] for cell in result_shuffle["cells"] for row in cell["rows"]])),
            },
        })

        # 2. neighbor blocks zeroed
        masked_states, mask_info = mask_neighbor_blocks(observations)
        masked_inputs = torch.from_numpy(masked_states)
        budget.phase = "negative:neighbor_mask:fit"
        model_mask, fit_mask = fit(masked_inputs, targets, features=FEATURES, updates=updates,
                                   seed=args.model_seed)
        budget.phase = "negative:neighbor_mask:eval"
        mark = time.perf_counter()
        result_mask = evaluate_arm("neighbor_mask",
                                   lambda root, family: make_masked_policy(model_mask, mask_blocks=True),
                                   budget=budget, roots=negative_roots, trace=True)
        phases.append({"phase": "negative:neighbor_mask",
                       "decisions": sum(cell["decisions"] for cell in result_mask["cells"]),
                       "seconds": time.perf_counter() - mark})
        negatives["cases"].append({
            "id": "neighbor_mask",
            "corruption": mask_info,
            "fit": fit_mask,
            "closed_loop": {"cells": result_mask["cells"],
                            "summary": summarise_cells(result_mask["cells"])},
            "agreement": agreement(result_mask["traces"]),
            "vs_normal": broken_comparison(result_mask["cells"]),
            "normal": {
                "fit_top1": normal_fit["after"]["top1"],
                **normal_subset_numbers,
            },
            "detection": {
                "top1_normal": normal_fit["after"]["top1"],
                "top1_broken": fit_mask["after"]["top1"],
                "top1_delta": fit_mask["after"]["top1"] - normal_fit["after"]["top1"],
                "majority_baseline": majority_share,
                "closed_loop_success_normal": normal_subset_numbers["successes"],
                "closed_loop_success_broken": sum(
                    cell["successes"] for cell in result_mask["cells"]),
                "mean_frames_normal": normal_subset_numbers["mean_frames"],
                "mean_frames_broken": float(np.mean(
                    [row["frames"] for cell in result_mask["cells"] for row in cell["rows"]])),
            },
        })

        # 3. position only
        position_states, position_info = position_only(observations)
        identical = bool(np.array_equal(position_states, masked_states))
        position_info["identical_to_neighbor_mask"] = identical
        position_inputs = torch.from_numpy(position_states)
        budget.phase = "negative:position_only:fit"
        model_position, fit_position = fit(position_inputs, targets, features=FEATURES,
                                           updates=updates, seed=args.model_seed)
        budget.phase = "negative:position_only:eval"
        mark = time.perf_counter()
        result_position = evaluate_arm("position_only",
                                       lambda root, family: make_masked_policy(model_position,
                                                                              mask_blocks=True),
                                       budget=budget, roots=negative_roots, trace=True)
        phases.append({"phase": "negative:position_only",
                       "decisions": sum(cell["decisions"] for cell in result_position["cells"]),
                       "seconds": time.perf_counter() - mark})
        negatives["cases"].append({
            "id": "position_only",
            "corruption": position_info,
            "fit": fit_position,
            "closed_loop": {"cells": result_position["cells"],
                            "summary": summarise_cells(result_position["cells"])},
            "agreement": agreement(result_position["traces"]),
            "vs_normal": broken_comparison(result_position["cells"]),
            "normal": {
                "fit_top1": normal_fit["after"]["top1"],
                **normal_subset_numbers,
            },
            "detection": {
                "top1_normal": normal_fit["after"]["top1"],
                "top1_broken": fit_position["after"]["top1"],
                "top1_delta": fit_position["after"]["top1"] - normal_fit["after"]["top1"],
                "majority_baseline": majority_share,
                "closed_loop_success_normal": normal_subset_numbers["successes"],
                "closed_loop_success_broken": sum(
                    cell["successes"] for cell in result_position["cells"]),
                "mean_frames_normal": normal_subset_numbers["mean_frames"],
                "mean_frames_broken": float(np.mean(
                    [row["frames"] for cell in result_position["cells"] for row in cell["rows"]])),
                "note": "neighbor-mask and position-only tensors are identical in this layout; "
                        "the two cases therefore share one broken policy up to model initialization",
            },
        })

        # 4. temporal shift
        shifted_states, shifted_labels, shift_info = shift_pairs(observations, labels)
        shift_inputs = torch.from_numpy(shifted_states)
        shift_targets = torch.tensor(shifted_labels, dtype=torch.long)
        budget.phase = "negative:temporal_shift:fit"
        model_shift, fit_shift = fit(shift_inputs, shift_targets, features=FEATURES,
                                     updates=updates, seed=args.model_seed)
        budget.phase = "negative:temporal_shift:eval"
        mark = time.perf_counter()
        result_shift = evaluate_arm("temporal_shift",
                                    lambda root, family: make_shifted_policy(model_shift),
                                    budget=budget, roots=negative_roots, trace=True)
        phases.append({"phase": "negative:temporal_shift",
                       "decisions": sum(cell["decisions"] for cell in result_shift["cells"]),
                       "seconds": time.perf_counter() - mark})

        # determinism / replay check: same policy, same root, twice
        budget.phase = "negative:temporal_shift:replay"
        replay = []
        for _ in range(2):
            replay.append(run_episode(negative_roots[0], "train",
                                      make_mlp_policy(model_a, with_goal=False), budget=budget))
        replay_equal = (replay[0]["actions"] == replay[1]["actions"]
                        and replay[0]["frames"] == replay[1]["frames"]
                        and replay[0]["outcome"] == replay[1]["outcome"])
        shift_flip = argmax_shift_rate(model_shift, np.stack(shift_observations)) \
            if shift_observations else {"pairs": 0, "flip_fraction": None}
        negatives["cases"].append({
            "id": "temporal_shift",
            "corruption": shift_info,
            "fit": fit_shift,
            "closed_loop": {"cells": result_shift["cells"],
                            "summary": summarise_cells(result_shift["cells"])},
            "agreement": agreement(result_shift["traces"]),
            "vs_normal": broken_comparison(result_shift["cells"]),
            "normal": {
                "fit_top1": normal_fit["after"]["top1"],
                **normal_subset_numbers,
            },
            "detection": {
                "top1_normal": normal_fit["after"]["top1"],
                "top1_broken": fit_shift["after"]["top1"],
                "top1_delta": fit_shift["after"]["top1"] - normal_fit["after"]["top1"],
                "majority_baseline": majority_share,
                "closed_loop_success_normal": normal_subset_numbers["successes"],
                "closed_loop_success_broken": sum(
                    cell["successes"] for cell in result_shift["cells"]),
                "mean_frames_normal": normal_subset_numbers["mean_frames"],
                "mean_frames_broken": float(np.mean(
                    [row["frames"] for cell in result_shift["cells"] for row in cell["rows"]])),
                "argmax_flip_rate_under_one_step_stale_state": shift_flip,
                "same_state_action_agreement_with_normal":
                    model_action_agreement(model_a, model_shift, shift_observations),
                "deterministic_replay": {
                    "root": negative_roots[0],
                    "family": "train",
                    "runs": 2,
                    "actions_equal": bool(replay[0]["actions"] == replay[1]["actions"]),
                    "frames": replay[0]["frames"],
                    "outcome": replay[0]["outcome"],
                    "outcome_equal": bool(replay[0]["outcome"] == replay[1]["outcome"]),
                    "equal": bool(replay_equal),
                    "action_sha256": sha256_array(np.asarray(replay[0]["actions"], dtype=np.int64)),
                },
            },
        })

    # -- explicit negative-control verdicts -----------------------------------
    case_by_id = {case["id"]: case for case in negatives["cases"]}
    mask_digest = case_by_id.get("neighbor_mask", {}).get("fit", {}).get("weights_sha256")
    position_digest = case_by_id.get("position_only", {}).get("fit", {}).get("weights_sha256")
    negatives["neighbor_mask_position_only"] = {
        "same_weights_sha256": bool(mask_digest is not None and mask_digest == position_digest),
        "weights_sha256": mask_digest,
        "same_tensor_transform": True,
        "explanation": "both keep the 2 player-position features, zero the other 72 columns and "
                       "set the 12 valid bits to 0; they are one transform, not two",
        "distinct_negative_count": 3,
        "distinct_cases": ["label_shuffle", "neighbor_mask(==position_only)", "temporal_shift"],
    }

    def closed_loop_classes(case: dict) -> tuple[int, np.ndarray]:
        total = np.zeros(ACTIONS, dtype=np.int64)
        for cell in case["closed_loop"]["cells"]:
            total += np.asarray(cell["action_histogram"], dtype=np.int64)
        return int(np.count_nonzero(total)), total

    verdicts: dict = {}
    for case in negatives["cases"]:
        case_id = case["id"]
        detection = case["detection"]
        broken = case["fit"]["after"]
        normal = normal_fit["after"]
        classes, histogram = closed_loop_classes(case)
        collapsed = broken["predicted_action0_share"] >= 0.99
        top1_near_majority = broken["top1"] <= majority_share + 0.01
        observed = {
            "fit_top1_normal": detection["top1_normal"],
            "fit_top1_broken": detection["top1_broken"],
            "fit_top1_delta": detection["top1_delta"],
            "majority_baseline": majority_share,
            "non_majority_recall_normal": normal["non_majority_recall"],
            "non_majority_recall_broken": broken["non_majority_recall"],
            "predicted_action0_share_broken": broken["predicted_action0_share"],
            "predicted_histogram_broken": broken["predicted_histogram"],
            "closed_loop_success_normal": detection["closed_loop_success_normal"],
            "closed_loop_success_broken": detection["closed_loop_success_broken"],
            "mean_frames_normal": detection["mean_frames_normal"],
            "mean_frames_broken": detection["mean_frames_broken"],
            "frames_changed_vs_normal": case["vs_normal"]["frames_changed_count"],
            "episodes_vs_normal": len(case["vs_normal"]["per_root"]),
            "closed_loop_action_classes": classes,
            "closed_loop_action_histogram": histogram.tolist(),
            "closed_loop_agreement_with_geometry_full":
                (case.get("agreement") or {}).get("with_geometry_full"),
        }
        if case_id == "temporal_shift":
            agreement_value = (detection["same_state_action_agreement_with_normal"] or {}).get(
                "agreement")
            determinism = detection["deterministic_replay"]["equal"]
            passed = bool(agreement_value is not None and agreement_value <= 0.95
                          and case["vs_normal"]["frames_changed_count"] >= 1 and determinism)
            verdicts[case_id] = {
                "expected_direction": "错配一帧后，同一状态上的选动作改变、闭环逐根结果改变；"
                                      "top-1 被 67.65% 多数类动作 0 主导，不能作为唯一判据",
                "observed": {**observed,
                             "same_state_action_agreement_with_normal": agreement_value,
                             "argmax_flip_rate_under_stale_state":
                                 detection["argmax_flip_rate_under_one_step_stale_state"],
                             "deterministic_replay_equal": determinism},
                "criteria": {
                    "same_state_action_agreement_with_normal_max": 0.95,
                    "frames_changed_vs_normal_min": 1,
                    "deterministic_replay_required": True,
                    "top1_only_detected": bool(abs(detection["top1_delta"]) >= 0.02),
                    "note": "top-1 单看不构成检出；判定使用同状态动作一致率 + 闭环逐根变化 + "
                            "重放确定性三项",
                },
                "pass": passed,
            }
        elif case_id == "label_shuffle":
            passed = bool(top1_near_majority and collapsed
                          and case["vs_normal"]["frames_changed_count"] >= 1)
            verdicts[case_id] = {
                "expected_direction": "标签乱序后 top-1 塌回多数类水平，预测塌成单一动作，闭环行为改变",
                "observed": observed,
                "criteria": {"top1_at_majority_plus": 0.01,
                             "predicted_action0_share_min": 0.99,
                             "frames_changed_vs_normal_min": 1},
                "pass": passed,
            }
        else:
            passed = bool(broken["top1"] <= majority_share + 0.001 and collapsed and classes == 1)
            verdicts[case_id] = {
                "expected_direction": "去掉邻居块后只剩位置信息，拟合塌回多数类，闭环退化为单动作映射",
                "observed": observed,
                "criteria": {"top1_at_majority_plus": 0.001,
                             "predicted_action0_share_min": 0.99,
                             "closed_loop_action_classes": 1},
                "pass": passed,
            }
    negatives["verdicts"] = verdicts
    negatives["verdict_summary"] = {
        case_id: {"pass": entry["pass"], "expected_direction": entry["expected_direction"]}
        for case_id, entry in verdicts.items()}

    # -- diagnostics ----------------------------------------------------------
    action_alias = {
        "definition": "closed-loop action share per arm; actions 0 and 9 are reported as "
                      "raw counts/shares only, no physical-equivalence claim is made",
        "per_arm": {},
        "train_labels": {
            "action0": {"count": int(label_histogram[0]), "share": float(label_histogram[0] / len(labels))},
            "action9": {"count": int(label_histogram[9]), "share": float(label_histogram[9] / len(labels))},
            "dominant_action": majority_action,
            "dominant_share": majority_share,
        },
    }
    for name in ("mlp_current", "mlp_current_goal", "geometry_same_info", "geometry_no_goal",
                 "geometry_full", "random", "best_constant"):
        if name not in arms:
            continue
        total = np.zeros(ACTIONS, dtype=np.int64)
        for cell in arms[name]["cells"]:
            total += np.asarray(cell["action_histogram"], dtype=np.int64)
        action_alias["per_arm"][name] = {
            "counts": total.tolist(),
            "total": int(total.sum()),
            "action0": {"count": int(total[0]), "share": float(total[0] / total.sum()) if total.sum() else 0.0},
            "action9": {"count": int(total[9]), "share": float(total[9] / total.sum()) if total.sum() else 0.0},
            "share_0_plus_9": float((total[0] + total[9]) / total.sum()) if total.sum() else 0.0,
            "dominant_action": int(total.argmax()),
            "dominant_share": float(total.max() / total.sum()) if total.sum() else 0.0,
        }

    danger_sources = {"train_geometry_states": danger_train.summary()}
    for name, tally in (("mlp_current", danger_a), ("mlp_current_goal", danger_b),
                        ("geometry_same_info", danger_c), ("geometry_full", danger_d),
                        ("geometry_no_goal", danger_no_goal)):
        if isinstance(tally, DangerTally):
            danger_sources[f"closed_loop:{name}"] = tally.summary()

    jaccard_summary = {}
    for source, summary in danger_sources.items():
        entry = {}
        for horizon, metrics in summary.get("static_player", {}).items():
            entry[f"static_player_{horizon}"] = metrics["nearest_k_vs_dangerous_k_jaccard"]["mean"]
        entry["actual_trajectory"] = summary["actual_trajectory"][
            "nearest_k_vs_dangerous_k_jaccard"]["mean"]
        entry["outcomes"] = {
            "static_player_15_outside_k_fraction":
                summary["static_player"]["15"]["outside_nearest_k"]["fraction"],
            "actual_trajectory_outside_k_fraction":
                summary["actual_trajectory"]["outside_nearest_k"]["fraction"],
        }
        jaccard_summary[source] = entry

    reference_fits = []
    for reference_seed in (0, 1, 2):
        path = REPO / ".tmp_v900_V900-01_b1" / f"state_smoke_seed{reference_seed}.json"
        if not path.exists():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            top1 = float(payload["full_fit"]["after"]["top1"])
            reference_fits.append({
                "model_seed": int(payload.get("model_seed", reference_seed)),
                "fit_top1": top1,
                "majority_baseline": majority_share,
                "lift_over_majority": top1 - majority_share,
                "tiny_fit_top1": float(payload["tiny_fit"]["after"]["top1"]),
                "source": str(path.relative_to(REPO)),
            })
        except Exception:
            continue

    conclusion_numbers = {
        "geometry_same_info": {family: arms["geometry_same_info"]["summary"][family]["successes"]
                               for family in FAMILIES} if "geometry_same_info" in arms else None,
        "geometry_no_goal": {family: arms["geometry_no_goal"]["summary"][family]["successes"]
                             for family in FAMILIES} if "geometry_no_goal" in arms else None,
        "geometry_full": {family: arms["geometry_full"]["summary"][family]["successes"]
                          for family in FAMILIES} if "geometry_full" in arms else None,
        "mlp_current": {family: arms["mlp_current"]["summary"][family]["successes"]
                        for family in FAMILIES},
        "mlp_current_goal": {family: arms["mlp_current_goal"]["summary"][family]["successes"]
                             for family in FAMILIES},
        "best_constant": {
            "action": int(constant["selected_action"]),
            **{family: arms["best_constant"]["summary"][family]["successes"]
               for family in FAMILIES},
        } if "best_constant" in arms else None,
        "constant_zero_reference": {
            family: constant_zero["summary"][family]["successes"]
            for family in FAMILIES} if constant_zero else None,
        "episodes_per_family": len(eval_roots),
        "fit_top1": {"mlp_current": fit_a["after"]["top1"],
                     "mlp_current_goal": fit_b["after"]["top1"]},
        "majority_baseline_top1": majority_share,
    }
    if "geometry_same_info" in arms:
        episodes = len(eval_roots)
        c_train = arms["geometry_same_info"]["summary"]["train"]["successes"]
        c_hold = arms["geometry_same_info"]["summary"]["holdout"]["successes"]
        a_train = arms["mlp_current"]["summary"]["train"]["successes"]
        a_hold = arms["mlp_current"]["summary"]["holdout"]["successes"]
        b_train = arms["mlp_current_goal"]["summary"]["train"]["successes"]
        b_hold = arms["mlp_current_goal"]["summary"]["holdout"]["successes"]
        ng_train = (arms["geometry_no_goal"]["summary"]["train"]["successes"]
                    if "geometry_no_goal" in arms else None)
        ng_hold = (arms["geometry_no_goal"]["summary"]["holdout"]["successes"]
                   if "geometry_no_goal" in arms else None)
        lift = fit_a["after"]["top1"] - majority_share
        base = (f"C（同信息+当前帧 goal）{c_train}/{episodes}、{c_hold}/{episodes}；"
                f"no_goal（去掉 goal 项，仅当前弹体+自机位置+速度表）"
                f"{ng_train}/{episodes}、{ng_hold}/{episodes}；"
                f"A（74 维 MLP）{a_train}/{episodes}、{a_hold}/{episodes}；"
                f"B（+当前帧 goal）{b_train}/{episodes}、{b_hold}/{episodes}；"
                f"best_constant={int(constant['selected_action'])} 为 "
                f"{arms['best_constant']['summary']['train']['successes']}/{episodes}、"
                f"{arms['best_constant']['summary']['holdout']['successes']}/{episodes}。")
        if (ng_train is not None and ng_hold is not None
                and ng_train >= episodes - 1 and ng_hold >= episodes - 1
                and c_train >= episodes - 1 and a_train <= 1 and a_hold <= 1):
            verdict = "not_information_shortage"
            statement = (
                base + f" 即使不允许 TH08 不可观测的 goal，只用当前弹体间隙推理的 no_goal 臂也达到 "
                f"{ng_train}/{episodes}、{ng_hold}/{episodes}，说明信息量不是 A/B 闭环 0/{episodes} 的瓶颈；"
                f"问题在网络/标签训练：拟合 top-1 {fit_a['after']['top1']:.3f} 仅比多数类基线 "
                f"{majority_share:.3f} 高 {lift:.3f}，且闭环误差复合。"
            )
        elif (ng_train is not None and ng_hold is not None
              and (ng_train + ng_hold) <= 8 and c_train >= episodes - 1):
            verdict = "information_shortage_unless_goal"
            statement = (
                base + f" 去掉 goal 项后 no_goal 只有 {ng_train}/{episodes}、{ng_hold}/{episodes}，"
                f"明显低于 C 的 {c_train}/{episodes}、{c_hold}/{episodes}：同一间隙评分下，"
                f"能否闭环取决于 TH08 没有对应量的 goal 读数。"
                f"按「只允许 TH08 可观测信息」的口径，结论是**信息不足，除非允许使用该 goal**；"
                f"V900-02 必须先补上可观测的目标读数（或改用无需 goal 的间隙策略）再谈网络结构。"
                f"注意 B（含当前帧 goal）仍为 {b_train}/{episodes}、{b_hold}/{episodes}，"
                f"说明即使补上 goal，MLP 的闭环 0/{episodes} 仍叠加了网络/标签训练问题"
                f"（top-1 {fit_a['after']['top1']:.3f} 仅比多数类 {majority_share:.3f} 高 {lift:.3f}）。"
            )
        elif c_train <= 3 and c_hold <= 3:
            verdict = "information_insufficient"
            statement = (
                base + f" C 与 no_goal 都接近 A 的 {a_train}/{episodes}、{a_hold}/{episodes}，"
                f"支持「信息不足」假设。"
            )
        else:
            verdict = "mixed"
            statement = (
                base + " 同信息几何领先但未饱和（或 no_goal 介于两者之间），"
                "不能只归因于信息或网络，需要按臂分解对象选择、动作标签与闭环误差。"
            )
    else:
        verdict = "incomplete"
        statement = "geometry_same_info arm skipped by the decision budget"

    result = {
        "schema": 1,
        "tool": "tools/rl/v900_info_ablation.py",
        "work_order": "V900-01",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "torch": torch.__version__,
            "torch_threads": int(torch.get_num_threads()),
            "git": git_identity(),
        },
        "task": {"name": TASK_NAME, "difficulty": DIFFICULTY, "families": list(FAMILIES),
                 "duration_frames": 216, "decision_frames": DECISION_FRAMES},
        "design": {
            "train_roots": list(train_roots),
            "eval_roots": list(eval_roots),
            "negative_eval_roots": list(negative_roots),
            "episodes_per_arm": len(eval_roots) * len(FAMILIES),
            "fit": {"updates": updates, "batch": FIT_BATCH, "lr": FIT_LR,
                    "model_seed": args.model_seed, "hidden": list(HIDDEN),
                    "optimizer": "adam", "rows": int(len(labels))},
            "constant_arm": {"roots": list(constant_roots), "frame_limit": constant_frame_limit,
                             "selected_action": int(constant["selected_action"]),
                             "criterion": constant["criterion"]},
            "one_change_per_arm": {
                "mlp_current": "baseline contract of the first smoke test",
                "mlp_current_goal": "add only goal[arena.frame] to the input",
                "geometry_same_info": "same score as geometry_full but goal[arena.frame] instead of "
                                      "goal[frame + 4]",
                "geometry_no_goal": "geometry_same_info score with the goal/remaining term removed; "
                                    "only current bullets, player position and VELOCITIES",
                "geometry_full": "existing privileged controller, unchanged",
                "random": "uniform action, same RNG contract as the smoke test",
                "best_constant": "single constant action, selected on capped training roots",
            },
        },
        "encoder": {
            "neighbors": NEIGHBORS,
            "features": FEATURES,
            "features_with_goal": FEATURES_GOAL,
            "layout": {
                "position": [0, 2],
                "neighbor_blocks": {"count": NEIGHBORS, "stride": 6,
                                    "fields": ["dx", "dy", "vx/(4*SCALE)", "vy/(4*SCALE)",
                                               "radius/SPAN[0]", "valid"]},
                "goal": [FEATURES, FEATURES_GOAL],
            },
            "contract": contract,
            "parity_with_smoke": training["parity"],
            "dataset_sha256": {"states": sha256_array(observations),
                               "goals": sha256_array(goals),
                               "labels": sha256_array(labels)},
        },
        "data": {
            "train_decisions": int(len(labels)),
            "train_label_source": "geometry_action on the train family of the training roots",
            "train_rollouts": training["rollouts"],
            "train_label_histogram": label_histogram.tolist(),
            "train_label_shares": (label_histogram / len(labels)).tolist(),
            "majority_action": majority_action,
            "majority_share": majority_share,
            "goal_privilege_gap": training["goal_privilege_gap"],
        },
        "fixed_action_reference": {
            "train_label_majority_baseline": {
                "rows": int(len(labels)),
                "counts": label_histogram.tolist(),
                "shares": (label_histogram / len(labels)).tolist(),
                "majority_action": majority_action,
                "majority_share": majority_share,
                "top1_if_always_predict_majority": majority_share,
            },
            "comparison_with_fit": {
                "mlp_current": {
                    "fit_top1": fit_a["after"]["top1"],
                    "lift_over_majority": fit_a["after"]["top1"] - majority_share,
                    "ratio_to_majority": fit_a["after"]["top1"] / majority_share,
                },
                "mlp_current_goal": {
                    "fit_top1": fit_b["after"]["top1"],
                    "lift_over_majority": fit_b["after"]["top1"] - majority_share,
                    "ratio_to_majority": fit_b["after"]["top1"] / majority_share,
                },
            },
            "train_label_action0": {"count": int(label_histogram[0]),
                                    "share": float(label_histogram[0] / len(labels))},
            "train_label_action9": {"count": int(label_histogram[9]),
                                    "share": float(label_histogram[9] / len(labels))},
            "best_constant": {
                "definition": constant["criterion"],
                "selection_metric": constant["selection_metric"],
                "not_selected_by": constant["not_selected_by"],
                "roots": constant["roots"],
                "frame_limit": constant["frame_limit"],
                "candidate_table": constant["table"],
                "selected_action": int(constant["selected_action"]),
                "closed_loop": (arms["best_constant"]["summary"]
                                if "best_constant" in arms else None),
                "closed_loop_cells": (arms["best_constant"]["cells"]
                                      if "best_constant" in arms else None),
                "why_not_action_0": (
                    "selection ranks constant actions by mean survival frames inside the "
                    "60-frame cap on roots 9000-9003; action 0 is not the maximum of that "
                    "table (see candidate_table).  The smoke test's dominant action 0 is the "
                    "teacher's majority action, not a selected constant.  action 5 and 14 tie "
                    "at the top of the capped table and the lower index wins."),
            },
            "constant_zero_reference": constant_zero,
            "reference_three_seeds": reference_fits,
        },
        "arms": arms,
        "negatives": negatives,
        "diagnostics": {
            "danger_ranking": {
                "definitions": {
                    "danger": "min clearance over the next N game frames; player held at the "
                              "current position, bullet extrapolated with its current velocity",
                    "selection_order_1": "current distance (the order the 74-dim encoder uses)",
                    "selection_order_2": "closest-approach distance over the same N frames",
                    "k": NEIGHBORS,
                    "horizons": list(DANGER_HORIZONS),
                },
                "jaccard_nearest_k_vs_closest_approach_k": jaccard_summary,
                "sources": danger_sources,
            },
            "action_alias": action_alias,
        },
        "reproduction": {
            "smoke_reference_json": ".tmp_v900_V900-01_b1/state_smoke_seed0.json",
            "smoke_reference_loaded": False,
            "full_fit_top1_equal": None,
            "mlp_closed_loop_rows_equal": None,
            "random_closed_loop_rows_equal": None,
        },
        "budget": {
            "limit_decisions": args.max_decisions,
            "decisions_used": budget.used,
            "by_phase": budget.by_phase,
            "guard_exhausted": budget.exhausted,
            "skipped": budget.skipped,
            "updates_total": FIT_COUNTER["updates"],
            "wall_clock_seconds": time.perf_counter() - started,
        },
        "phases": phases,
        "conclusion": {
            "verdict": verdict,
            "criterion": "geometry_no_goal / geometry_same_info versus A and B closed-loop success "
                         "on the same panel",
            "numbers": conclusion_numbers,
            "statement": statement,
        },
        "headline": {
            "verdict": verdict,
            "arms_closed_loop_success": {
                name: {family: arms[name]["summary"][family]["successes"] for family in FAMILIES}
                for name in ("mlp_current", "mlp_current_goal", "geometry_same_info",
                             "geometry_no_goal", "geometry_full", "best_constant")
                if name in arms
            },
            "episodes_per_family": len(eval_roots),
            "danger": {
                "outside_nearest_k_fraction": {
                    source: entry["outcomes"] for source, entry in jaccard_summary.items()
                },
                "jaccard_nearest_k_vs_closest_approach_k": {
                    source: {key: value for key, value in entry.items() if key != "outcomes"}
                    for source, entry in jaccard_summary.items()
                },
                "note": "0.0 outside-k with a max rank around 10 means the nearest-12 set almost "
                        "always contains the most dangerous bullet for this gate/1 task; the "
                        "Jaccard overlap shows the two selection rules still differ by ~1-2 bullets",
            },
            "negatives_pass": {case_id: entry["pass"]
                               for case_id, entry in negatives.get("verdicts", {}).items()},
            "decisions_used": budget.used,
        },
        "first_interpretable_failure": arms["mlp_current"]["first_failure"],
    }

    # -- smoke reference cross-check -----------------------------------------
    reference_path = REPO / ".tmp_v900_V900-01_b1" / "state_smoke_seed0.json"
    if reference_path.exists() and not args.quick:
        try:
            reference = json.loads(reference_path.read_text(encoding="utf-8"))
            reproduction = {
                "smoke_reference_json": str(reference_path.relative_to(REPO)),
                "smoke_reference_loaded": True,
                "full_fit_top1_equal": abs(reference["full_fit"]["after"]["top1"]
                                           - fit_a["after"]["top1"]) < 1e-12,
                "full_fit_loss_abs_diff": abs(reference["full_fit"]["after"]["loss"]
                                              - fit_a["after"]["loss"]),
                "tiny_fit_top1_equal": abs(reference["tiny_fit"]["after"]["top1"]
                                           - tiny_a["after"]["top1"]) < 1e-12,
                "random_closed_loop_rows_equal": None,
                "mlp_closed_loop_rows_equal": None,
            }
            if "random" in arms:
                gathered = {(row["seed"], row["family"]): row
                            for cell in arms["random"]["cells"] for row in cell["rows"]}
                checks = []
                for cell in reference["closed_loop"]:
                    if cell["policy"] != "random":
                        continue
                    for row in cell["rows"]:
                        mine = gathered.get((row["seed"], cell["family"]))
                        checks.append(mine is not None and mine["frames"] == row["frames"]
                                      and mine["outcome"] == row["outcome"])
                reproduction["random_closed_loop_rows_equal"] = bool(checks) and all(checks)
            gathered = {(row["seed"], row["family"]): row
                        for cell in arms["mlp_current"]["cells"] for row in cell["rows"]}
            checks = []
            for cell in reference["closed_loop"]:
                if cell["policy"] != "mlp":
                    continue
                for row in cell["rows"]:
                    mine = gathered.get((row["seed"], cell["family"]))
                    checks.append(mine is not None and mine["frames"] == row["frames"]
                                  and mine["outcome"] == row["outcome"])
            reproduction["mlp_closed_loop_rows_equal"] = bool(checks) and all(checks)
            result["reproduction"] = reproduction
        except Exception as error:  # pragma: no cover - defensive
            result["reproduction"]["error"] = f"{type(error).__name__}: {error}"

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    out_path.write_text(text + "\n", encoding="utf-8")
    if not args.quiet:
        print(json.dumps({
            "out": str(out_path),
            "decisions_used": budget.used,
            "wall_clock_seconds": round(result["budget"]["wall_clock_seconds"], 2),
            "arms": {name: arms[name]["summary"] for name in arms},
            "negatives": {case["id"]: case["detection"] for case in negatives["cases"]},
            "conclusion": result["conclusion"],
            "first_failure": (result["first_interpretable_failure"] or {}).get("mechanism"),
        }, ensure_ascii=False, indent=2, default=float))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
