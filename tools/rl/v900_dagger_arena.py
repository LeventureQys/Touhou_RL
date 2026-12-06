"""V900-02 batch b1 -- DAgger versus representation on the frozen original arena.

Everything runs offline in the in-repo original training arena
(``touhou_rl.training_arena``): no real TH08 engine is started and no game asset is read.

Arms (exactly one thing changes per arm):

===========================  ================================================
``bc_baseline``              A-arm reproduction: 74 features, 600 updates,
                             Adam lr 3e-3, hidden [64, 64], seed = init.
``dagger_full_teacher``      on-policy aggregation; labels from
                             ``touhou_rl.training_arena.geometry_action``.
``dagger_no_goal_teacher``   on-policy aggregation; labels from the TH08
                             observable information set only
                             (``position`` + ``projectiles`` + ``VELOCITIES``).
``mlp_plus_geometry_scores`` A plus 18 per-candidate *goal-free* geometry scores
                             decoded from the 74-dim input.
``open_loop_time_only``      features from ``frame`` and the episode start only.
===========================  ================================================

Controls: ``random``, ``best_constant`` (action 5, selected by V900-01),
``geometry_no_goal``, ``geometry_full``, ``constant_0``.

Frozen by the work order
------------------------
* training roots ``range(9000, 9016)``; evaluation panel ``range(9100, 9112)`` on the
  ``train`` and ``holdout`` families;
* the 74-dim encoder must equal ``tools/rl/v900_state_smoke.py::encode`` element by
  element on all 1,728 training states (``max_abs_diff == 0.0``);
* ``Task("gate", difficulty=1, family=...)``, at most two game frames per decision;
* at most 40,000 original-arena decisions, at most two hours of CPU,
  ``torch.set_num_threads(1)``, zero real engine episodes;
* the majority-class floor 0.6765 is reported next to every fit, in both the 18-class
  and the 0/9-merged 17-class view (``VELOCITIES[0] == VELOCITIES[9] == (0, 0)``).
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import platform
import secrets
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

SCHEMA = "v900.dagger_arena/1"
BATCH = "V900-02/b1"
SMOKE_PATH = REPO / "tools" / "rl" / "v900_state_smoke.py"
FREEZE_PATH = REPO / "configs" / "v900" / "v900_02_arms.json"

# --- frozen panel -----------------------------------------------------------
TRAIN_ROOTS = tuple(range(9000, 9016))
EVAL_ROOTS = tuple(range(9100, 9112))
FAMILIES = ("train", "holdout")
TASK_NAME = "gate"
DIFFICULTY = 1
DECISION_FRAMES = 2
DURATION = 204 + 12 * DIFFICULTY                     # 216 game frames
EPISODE_DECISION_CAP = DURATION // DECISION_FRAMES + 1

# --- frozen encoder ---------------------------------------------------------
NEIGHBORS = 12
FEATURES = 2 + NEIGHBORS * 6                          # 74
ACTIONS = 18
SPAN = np.subtract(HIGH, LOW, dtype=np.float32)

# --- frozen learner recipe (the A arm) --------------------------------------
HIDDEN = (64, 64)
FIT_UPDATES = 600
FIT_BATCH = 128
FIT_LR = 0.003

# --- frozen controls and references ----------------------------------------
BEST_CONSTANT_ACTION = 5                              # selected by V900-01
MAJORITY_FLOOR_REFERENCE = 0.6765                     # V900-01, 18-class
MERGED_ACTION = 9                                     # VELOCITIES[9] == VELOCITIES[0]
GEOMETRY_SCORES = ACTIONS                             # 18 per-candidate scores
TOTAL_DECISIONS = 40000
A_ARM_TOP1_REFERENCE = 0.8200231194496155

# --- time-only arm, pre-registered and frozen ------------------------------
TIME_ONLY_NAME = "v900_02.time_only.v1"
TIME_ONLY_DESCRIPTION = (
    "features = [t, t^2, t^3, sx, sy, sx*t, sy*t]; t = arena.frame / duration and "
    "(sx, sy) = (episode.start - LOW) / SPAN. No projectile table and no current "
    "player position is read."
)
TIME_ONLY_FEATURES = 7

# --- DAgger scheduling ------------------------------------------------------
DAGGER_ROUNDS = 3
UNITS_PER_ROUND_COST = 1200            # conservative budget estimate per round unit
DAGGER_FLOOR_DECISIONS = 12000         # reserved for the DAgger comparison
FULL_PANEL_TYPICAL = 900               # typical decisions of a 24-episode panel
TRAIN_PANEL_TYPICAL = 450              # typical decisions of a 12-episode panel
FULL_PANEL_WORST = 24 * EPISODE_DECISION_CAP
TRAIN_PANEL_WORST = 12 * EPISODE_DECISION_CAP
DAGGER_SUCCESS_THRESHOLD = 3           # pre-registered "effective" threshold, /12

HERE = Path(__file__).resolve()

# actual compute counters, reset at the start of every run
COMPUTE = {"updates": 0, "fit_seconds": 0.0, "fits": 0, "units_done": 0}


class BudgetExceeded(RuntimeError):
    """Raised when the hard decision budget is exhausted."""


class Budget:
    """Hard decision counter with per-phase attribution and an episode guard."""

    def __init__(self, limit: int = TOTAL_DECISIONS, episode_cap: int = EPISODE_DECISION_CAP):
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
        """Name the current phase and accumulate its wall clock."""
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
        """Every phase in ``by_phase`` and every timed phase, plus a self-check."""
        names = sorted(set(self.by_phase) | set(self.times))
        rows = [{"phase": name, "decisions": int(self.by_phase.get(name, 0)),
                 "seconds": float(self.times.get(name, 0.0))} for name in names]
        total = sum(int(self.by_phase.get(name, 0)) for name in names)
        return rows, bool(total == self.used)


# ---------------------------------------------------------------------------
# encoding (must match tools/rl/v900_state_smoke.py::encode element by element)
# ---------------------------------------------------------------------------
def encode_current(arena: Arena) -> np.ndarray:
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


def decode_state(state: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Invert the 74-dim layout: player cell, bullet cells, per-cell validity."""
    state = np.asarray(state, dtype=np.float32)
    position = state[:2].astype(np.float64) * SPAN.astype(np.float64) + LOW
    blocks = state[2:].reshape(NEIGHBORS, 6).astype(np.float64)
    bullets = np.zeros((NEIGHBORS, 5), dtype=np.float64)   # x, y, vx, vy, radius
    bullets[:, 0] = position[0] + blocks[:, 0] * SPAN[0]
    bullets[:, 1] = position[1] + blocks[:, 1] * SPAN[1]
    bullets[:, 2] = blocks[:, 2] * (4 * SCALE)
    bullets[:, 3] = blocks[:, 3] * (4 * SCALE)
    bullets[:, 4] = blocks[:, 4] * SPAN[0]
    valid = blocks[:, 5] > 0.5
    return position, bullets, valid


def action_scores_from_state(state: np.ndarray) -> np.ndarray:
    """18 per-action *goal-free* geometry scores decoded from the 74-dim input.

    The arithmetic is the safety term of the arena reference controller with two
    differences forced by the information set: only the 12 nearest projectiles are
    visible, and projectile TTL is not part of the encoding, so no bullet is masked
    out by its remaining lifetime.
    """
    position, bullets, valid = decode_state(state)
    horizon = np.arange(1, 16, dtype=np.float64)
    player = np.clip(position + VELOCITIES[:, None, :] * horizon.clip(max=6)[None, :, None],
                     LOW, HIGH)
    scores = np.zeros(ACTIONS, dtype=np.float32)
    if bool(valid.any()):
        live = bullets[valid]
        forecast = live[None, :, :2] + horizon[:, None, None] * live[None, :, 2:4]
        distance = np.linalg.norm(player[:, :, None, :] - forecast[None, ...], axis=-1)
        clearance = distance - live[None, None, :, 4] - PLAYER_RADIUS
        scores = np.clip(clearance.min(axis=(1, 2)) / SCALE, -10, 14).astype(np.float32)
    return (scores * 4).astype(np.float32)


def features_base(arena: Arena) -> np.ndarray:
    return encode_current(arena)


def features_plus_scores(arena: Arena) -> np.ndarray:
    base = encode_current(arena)
    return np.concatenate((base, action_scores_from_state(base))).astype(np.float32)


def time_only_features(arena: Arena) -> np.ndarray:
    """Pre-registered open-loop arm: ``frame`` plus the episode start, nothing else."""
    t = float(arena.frame) / float(DURATION)
    start = (np.asarray(arena.episode.start, dtype=np.float64) - LOW) / SPAN
    return np.asarray([t, t * t, t * t * t, start[0], start[1], start[0] * t, start[1] * t],
                      dtype=np.float32)


FEATURE_BUILDERS = {
    "base": (FEATURES, features_base),
    "plus_scores": (FEATURES + GEOMETRY_SCORES, features_plus_scores),
    "time_only": (TIME_ONLY_FEATURES, time_only_features),
}


# ---------------------------------------------------------------------------
# geometry controllers
# ---------------------------------------------------------------------------
def safety_scores(position: np.ndarray, projectiles: np.ndarray) -> np.ndarray:
    """Per-action minimum projected clearance, as the arena reference scores it."""
    horizon = np.arange(1, 16, dtype=np.int32)
    player = np.clip(position + VELOCITIES[:, None, :] * horizon.clip(max=6)[None, :, None],
                     LOW, HIGH)
    bullets = projectiles[projectiles[:, TTL] > 0]
    safety = np.zeros(len(VELOCITIES))
    if len(bullets):
        forecast = bullets[None, :, :2] + horizon[:, None, None] * bullets[None, :, VX:VY + 1]
        distance = np.linalg.norm(player[:, :, None, :] - forecast, axis=-1)
        clearance = distance - bullets[None, None, :, RADIUS] - PLAYER_RADIUS
        clearance = np.where(horizon[:, None] <= bullets[:, TTL], clearance, 24 * SCALE)
        safety = np.clip(clearance.min(axis=(1, 2)) / SCALE, -10, 14)
    return safety


class NoGoalView:
    """Whitelist view for the TH08-observable teacher.

    ``__slots__`` means there is no ``episode``, ``goal``, ``waves``, ``frame`` or
    ``duration`` attribute to read: the only observables are the current player
    position and the current projectile table.
    """

    __slots__ = ("position", "projectiles")

    def __init__(self, arena: Arena) -> None:
        self.position = arena.position
        self.projectiles = arena.projectiles


def geometry_no_goal(view: NoGoalView) -> int:
    """``argmax(safety * 4)``: the reference score without the goal/remaining term."""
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


def geometry_full(arena: Arena) -> int:
    """The privileged arena reference controller (reads ``goal[frame + 4]``)."""
    return int(geometry_action(arena))


def policy_constant(action: int):
    return lambda _arena: int(action)


def policy_random(seed: int, root: int):
    generator = np.random.default_rng([int(seed), int(root)])
    return lambda _arena: int(generator.integers(ACTIONS))


# ---------------------------------------------------------------------------
# rollouts
# ---------------------------------------------------------------------------
def run_episode(seed: int, family: str, policy, *, budget: Budget,
                on_decision=None) -> dict:
    arena = Arena(pixels=False)
    arena.reset(seed, Task(TASK_NAME, DIFFICULTY, family))
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    budget.start_episode()
    try:
        while not arena.done:
            budget.spend()
            action = int(policy(arena))
            if not 0 <= action < ACTIONS:
                raise ValueError(f"action {action} outside 0..{ACTIONS - 1}")
            if on_decision is not None:
                on_decision(arena, action)
            histogram[action] += 1
            arena.step(action)
    finally:
        budget.end_episode()
    decisions = int(histogram.sum())
    return {
        "seed": int(seed),
        "family": family,
        "outcome": arena.outcome.name.lower(),
        "success": bool(arena.outcome == Event.SUCCESS),
        "frames": int(arena.frame),
        "decisions": decisions,
        "dominant_action": int(histogram.argmax()),
        "dominant_share": float(histogram.max() / decisions) if decisions else 0.0,
        "action_histogram": histogram.tolist(),
    }


# ---------------------------------------------------------------------------
# label views and fitting
# ---------------------------------------------------------------------------
def label_view(labels: np.ndarray) -> dict:
    """Label histogram in the 18-class and the 0/9-merged 17-class view."""
    labels = np.asarray(labels, dtype=np.int64)
    histogram = np.bincount(labels, minlength=ACTIONS).astype(np.int64)
    merged = np.where(labels == MERGED_ACTION, 0, labels)
    histogram_merged = np.bincount(merged, minlength=ACTIONS).astype(np.int64)
    total = int(len(labels))
    return {
        "rows": total,
        "histogram_18": histogram.tolist(),
        "majority_action_18": int(histogram.argmax()),
        "majority_share_18": float(histogram.max() / total) if total else 0.0,
        "histogram_17": histogram_merged.tolist(),
        "majority_action_17": int(histogram_merged.argmax()),
        "majority_share_17": float(histogram_merged.max() / total) if total else 0.0,
        "zero_nine_share": float((int(histogram[0]) + int(histogram[MERGED_ACTION])) / total)
        if total else 0.0,
    }


def top1_view(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    """Top-1 in both class views, with the majority-class gain in percentage points."""
    prediction = logits.argmax(dim=-1)
    label = labels
    top1_18 = float((prediction == label).float().mean().item())
    prediction_17 = torch.where(prediction == MERGED_ACTION,
                                torch.zeros_like(prediction), prediction)
    label_17 = torch.where(label == MERGED_ACTION, torch.zeros_like(label), label)
    top1_17 = float((prediction_17 == label_17).float().mean().item())
    counts = torch.bincount(label, minlength=ACTIONS)
    merged = torch.bincount(label_17, minlength=ACTIONS)
    majority_18 = float(counts.max().item() / counts.sum().item())
    majority_17 = float(merged.max().item() / merged.sum().item())
    majority_action = int(counts.argmax())
    non_majority = label != majority_action
    non_majority_recall = (float((prediction[non_majority] == label[non_majority])
                                 .float().mean().item()) if bool(non_majority.any()) else None)
    predicted = torch.bincount(prediction, minlength=ACTIONS).tolist()
    total = max(1, int(sum(predicted)))
    return {
        "top1": top1_18,
        "top1_18": top1_18,
        "top1_17": top1_17,
        "majority_share_18": majority_18,
        "majority_share_17": majority_17,
        "net_gain_pp_18": (top1_18 - majority_18) * 100.0,
        "net_gain_pp_17": (top1_17 - majority_17) * 100.0,
        "majority_action_18": majority_action,
        "majority_action_17": int(merged.argmax()),
        "non_majority_recall_18": non_majority_recall,
        "predicted_histogram": [int(value) for value in predicted],
        "predicted_action0_share": predicted[0] / total,
        "predicted_action9_share": predicted[MERGED_ACTION] / total,
        "predicted_zero_nine_share": (predicted[0] + predicted[MERGED_ACTION]) / total,
    }


def model_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(tensor.detach().numpy(), dtype=np.float32).tobytes())
    return digest.hexdigest()


def fit(inputs: torch.Tensor, labels: torch.Tensor, *, features: int, seed: int,
        updates: int = FIT_UPDATES, batch: int = FIT_BATCH) -> tuple[nn.Module, dict]:
    """Deterministic A-arm recipe: Adam, lr 3e-3, hidden [64, 64], batch 128."""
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
        logits = model(inputs)
        record = top1_view(logits, labels)
        record["loss"] = float(nn.functional.cross_entropy(logits, labels).item())
        return record

    before = metrics()
    started = time.perf_counter()
    for _ in range(updates):
        indices = torch.randint(len(labels), (min(batch, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds = time.perf_counter() - started
    model.eval()
    after = metrics()
    COMPUTE["updates"] += int(updates)
    COMPUTE["fit_seconds"] += seconds
    COMPUTE["fits"] += 1
    return model, {
        "recipe": {"features": int(features), "hidden": list(HIDDEN), "lr": FIT_LR,
                   "batch": int(min(batch, len(labels))), "updates": int(updates),
                   "optimizer": "Adam", "loss": "cross_entropy", "seed": int(seed)},
        "rows": int(len(labels)),
        "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
        "updates": int(updates),
        "wall_clock_seconds": seconds,
        "before": before,
        "after": after,
        "weights_sha256": model_digest(model),
    }


def mlp_policy(model: nn.Module, kind: str = "base"):
    builder = FEATURE_BUILDERS[kind][1]

    def policy(arena: Arena) -> int:
        with torch.inference_mode():
            state = np.asarray(builder(arena), dtype=np.float32)
            return int(model(torch.from_numpy(state)).argmax().item())
    return policy


# ---------------------------------------------------------------------------
# evaluation and reporting helpers
# ---------------------------------------------------------------------------
def _cell(rows: list[dict]) -> dict:
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    for row in rows:
        histogram += np.asarray(row["action_histogram"], dtype=np.int64)
    decisions = int(histogram.sum())
    frames = [row["frames"] for row in rows]
    successes = int(sum(row["success"] for row in rows))
    return {
        "episodes": len(rows),
        "successes": successes,
        "denominator": len(rows),
        "success_rate": (successes / len(rows)) if rows else 0.0,
        "mean_frames": float(np.mean(frames)) if frames else 0.0,
        "median_frames": float(np.median(frames)) if frames else 0.0,
        "decisions": decisions,
        "dominant_action": int(histogram.argmax()),
        "dominant_share": float(histogram.max() / decisions) if decisions else 0.0,
        "action_histogram": histogram.tolist(),
        "action0_share": float(histogram[0] / decisions) if decisions else 0.0,
        "action9_share": float(histogram[MERGED_ACTION] / decisions) if decisions else 0.0,
        "rows": rows,
    }


def evaluate_panel(policy_for, *, budget: Budget, roots=EVAL_ROOTS,
                   families=FAMILIES, on_decision=None) -> dict:
    """One closed-loop pass over the frozen evaluation panel."""
    cells: dict[str, dict] = {}
    for family in families:
        rows = []
        for root in roots:
            policy = policy_for(root, family)
            probe = (lambda arena, action, _family=family: on_decision(_family, arena, action)) \
                if on_decision is not None else None
            rows.append(run_episode(root, family, policy, budget=budget,
                                    on_decision=probe))
        cells[family] = _cell(rows)
    return cells


def safe_panel(policy_for, *, budget: Budget, roots, families=FAMILIES,
               on_decision=None) -> tuple[dict, str]:
    """Panel evaluation that degrades to an explicit empty result, never raises."""
    try:
        return evaluate_panel(policy_for, budget=budget, roots=roots, families=families,
                              on_decision=on_decision), "ok"
    except BudgetExceeded:
        return {}, "incomplete: decision budget exhausted"


class AgreementProbe:
    """Fraction of decisions where the policy picks the geometry_no_goal action."""

    def __init__(self) -> None:
        self.by_family: dict[str, dict[str, int]] = {}

    def __call__(self, family: str, arena: Arena, action: int) -> None:
        teacher = geometry_no_goal(NoGoalView(arena))
        record = self.by_family.setdefault(family, {"decisions": 0, "agree": 0})
        record["decisions"] += 1
        record["agree"] += int(int(action) == teacher)

    def report(self) -> dict:
        return {family: {"decisions": record["decisions"], "agree": record["agree"],
                         "rate": record["agree"] / record["decisions"]
                         if record["decisions"] else None}
                for family, record in self.by_family.items()}


def first_death_stats(cells: dict) -> dict:
    """Where do the residual failures happen?  Frame statistics per family."""
    output = {}
    for family, cell in (cells or {}).items():
        deaths = [int(row["frames"]) for row in cell["rows"] if not row["success"]]
        buckets = {"0-20": 0, "21-60": 0, "61-120": 0, "121-215": 0}
        for frame in deaths:
            if frame <= 20:
                buckets["0-20"] += 1
            elif frame <= 60:
                buckets["21-60"] += 1
            elif frame <= 120:
                buckets["61-120"] += 1
            else:
                buckets["121-215"] += 1
        output[family] = {
            "episodes": cell["episodes"],
            "successes": cell["successes"],
            "deaths": len(deaths),
            "frames": sorted(deaths),
            "first_death_frame_min": min(deaths) if deaths else None,
            "first_death_frame_median": float(np.median(deaths)) if deaths else None,
            "first_death_frame_max": max(deaths) if deaths else None,
            "deaths_before_frame_10": int(sum(1 for frame in deaths if frame < 10)),
            "deaths_before_frame_30": int(sum(1 for frame in deaths if frame < 30)),
            "histogram": buckets,
        }
    return output


def summarise(cells: dict) -> dict:
    return {family: {key: value for key, value in cell.items() if key != "rows"}
            for family, cell in cells.items()}


def success_of(cells: dict, family: str) -> int | None:
    cell = (cells or {}).get(family)
    return None if cell is None else int(cell["successes"])


def paired_difference(cells: dict, reference: dict) -> dict:
    """Root-level paired success difference (same root, same family) versus a reference."""
    output = {}
    for family, cell in (cells or {}).items():
        ref_cell = (reference or {}).get(family)
        if ref_cell is None:
            continue
        arm_rows = {row["seed"]: row for row in cell["rows"]}
        ref_rows = {row["seed"]: row for row in ref_cell["rows"]}
        seeds = sorted(set(arm_rows) & set(ref_rows))
        per_root = []
        for seed in seeds:
            left, right = arm_rows[seed], ref_rows[seed]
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
        output[family] = {
            "roots": len(per_root),
            "sum_success_diff": int(sum(diffs)),
            "wins": wins,
            "losses": losses,
            "ties": ties,
            "direction": direction,
            "mean_frames_diff": float(np.mean([row["frames_diff"] for row in per_root]))
            if per_root else 0.0,
            "per_root": per_root,
        }
    return output


def direction_across_inits(paired: dict[int, dict], families=FAMILIES) -> dict:
    """Per family: is the sign of the root-level difference stable over the inits?"""
    output = {}
    for family in families:
        per_init = {init: record[family] for init, record in paired.items()
                    if family in record}
        if not per_init:
            continue
        directions = sorted({record["direction"] for record in per_init.values()})
        seeds = sorted({row["seed"] for record in per_init.values()
                        for row in record["per_root"]})
        consistent = {"positive": 0, "negative": 0, "zero": 0, "mixed": 0}
        for seed in seeds:
            diffs = []
            for record in per_init.values():
                match = [row for row in record["per_root"] if row["seed"] == seed]
                if match:
                    diffs.append(match[0]["success_diff"])
            if not diffs:
                continue
            if all(value > 0 for value in diffs):
                consistent["positive"] += 1
            elif all(value < 0 for value in diffs):
                consistent["negative"] += 1
            elif all(value == 0 for value in diffs):
                consistent["zero"] += 1
            else:
                consistent["mixed"] += 1
        output[family] = {
            "inits": sorted(per_init),
            "per_init_direction": {str(key): value["direction"]
                                   for key, value in per_init.items()},
            "per_init_sum_success_diff": {str(key): value["sum_success_diff"]
                                          for key, value in per_init.items()},
            "roots_with_consistent_positive_sign": consistent["positive"],
            "roots_with_consistent_negative_sign": consistent["negative"],
            "roots_with_consistent_zero_sign": consistent["zero"],
            "roots_with_mixed_sign": consistent["mixed"],
            "direction_stable_positive": bool(consistent["positive"]
                                              and not (consistent["negative"]
                                                       or consistent["mixed"])),
            "direction_stable_negative": bool(consistent["negative"]
                                              and not (consistent["positive"]
                                                       or consistent["mixed"])),
            "direction_stable_over_inits": len(directions) == 1,
            "directions": directions,
        }
    return output


# ---------------------------------------------------------------------------
# DAgger
# ---------------------------------------------------------------------------
def dagger_round(teacher: str, model: nn.Module, budget: Budget,
                 roots=TRAIN_ROOTS) -> dict:
    """One on-policy aggregation round: free student rollout plus teacher labels."""
    observations: list[np.ndarray] = []
    labels: list[int] = []
    agreement = 0
    episodes = []
    decisions = 0

    policy = mlp_policy(model, "base")
    no_goal_agreement = 0
    for root in roots:
        tally = {"agreement": 0, "no_goal": 0}

        def on_decision(arena: Arena, action: int, _tally=tally) -> None:
            observations.append(encode_current(arena))
            label = geometry_full(arena) if teacher == "geometry_full" else \
                geometry_no_goal(NoGoalView(arena))
            labels.append(int(label))
            _tally["agreement"] += int(action == label)
            _tally["no_goal"] += int(int(action) == geometry_no_goal(NoGoalView(arena)))

        result = run_episode(root, "train", policy, budget=budget, on_decision=on_decision)
        agreement += tally["agreement"]
        no_goal_agreement += tally["no_goal"]
        decisions += int(result["decisions"])
        episodes.append({key: result[key] for key in
                         ("seed", "outcome", "frames", "decisions")})
    return {
        "states": (np.stack(observations) if observations
                   else np.zeros((0, FEATURES), dtype=np.float32)),
        "labels": np.asarray(labels, dtype=np.int64),
        "new_decisions": int(decisions),
        "student_teacher_agreement": (agreement / decisions) if decisions else None,
        "student_geometry_no_goal_agreement": (no_goal_agreement / decisions)
        if decisions else None,
        "episodes": episodes,
        "rollout_roots": [int(root) for root in roots],
    }


def dagger_begin(arm: str, teacher: str, init: int, base_states: np.ndarray,
                 base_labels: np.ndarray, *, budget: Budget, eval_roots=EVAL_ROOTS,
                 started: tuple[nn.Module, dict, dict] | None = None,
                 updates: int = FIT_UPDATES) -> dict:
    """Fit the round-0 student and evaluate it on the frozen panel."""
    state = {
        "arm": arm, "teacher": teacher, "init": int(init),
        "observations": np.asarray(base_states, dtype=np.float32),
        "labels": np.asarray(base_labels, dtype=np.int64),
        "rounds": [], "updates_total": 0, "fit_seconds": 0.0, "panel_seconds": 0.0,
        "parameters": 0, "rounds_requested": None,
    }
    if started is None:
        model, fit_record = fit(torch.from_numpy(state["observations"]),
                                torch.tensor(state["labels"]),
                                features=FEATURES, seed=init, updates=updates)
        probe = AgreementProbe()
        with budget.phases(f"panel:{arm}@{init}:r0"):
            cells, status = safe_panel(
                lambda root, family, _model=model: mlp_policy(_model, "base"),
                budget=budget, roots=eval_roots, on_decision=probe)
        record = {"round": 0, "new_decisions": 0,
                  "cumulative_dataset_rows": int(len(state["labels"])),
                  "dataset_labels": label_view(state["labels"]), "fit": fit_record,
                  "own_dataset_majority_floor": label_view(state["labels"])[
                      "majority_share_18"],
                  "status": "complete" if status == "ok" else status}
        if status == "ok":
            record["closed_loop"] = {
                "scope": "full", "cells": cells, "summary": summarise(cells),
                "successes": {family: success_of(cells, family) for family in cells},
                "decisions": int(sum(cell["decisions"] for cell in cells.values())),
                "agreement_with_geometry_no_goal": probe.report()}
        state["rounds"].append(record)
    else:
        model, fit_record, shared_cells = started
        state["rounds"].append({
            "round": 0, "new_decisions": 0,
            "cumulative_dataset_rows": int(len(state["labels"])),
            "dataset_labels": label_view(state["labels"]), "fit": fit_record,
            "status": "complete",
            "closed_loop": {"scope": "full", "cells": shared_cells,
                            "summary": summarise(shared_cells),
                            "successes": {family: success_of(shared_cells, family)
                                          for family in shared_cells},
                            "decisions": int(sum(cell["decisions"]
                                                 for cell in shared_cells.values()))},
            "shared_with": f"bc_baseline@{init}",
        })
    state["model"] = model
    state["updates_total"] += int(fit_record["updates"])
    state["fit_seconds"] += float(fit_record["wall_clock_seconds"])
    state["parameters"] = int(fit_record["parameters"])
    return state


def dagger_step(state: dict, index: int, *, budget: Budget, eval_roots=EVAL_ROOTS,
                updates: int = FIT_UPDATES, plan: dict | None = None) -> str:
    """One aggregation round: free student rollout, teacher labels, refit, panel.

    ``plan`` names the evaluation scope (``full``/``train``/``mini``), the roots and the
    families, plus the rollout roots of this round.
    """
    arm, teacher, init = state["arm"], state["teacher"], state["init"]
    plan = plan or {"scope": "full", "roots": list(eval_roots), "families": FAMILIES,
                    "rollout_roots": list(TRAIN_ROOTS)}
    rollout_roots = plan.get("rollout_roots") or list(TRAIN_ROOTS)
    with budget.phases(f"rollout:{arm}@{init}:r{index}"):
        try:
            collected = dagger_round(teacher, state["model"], budget, roots=rollout_roots)
        except BudgetExceeded:
            state["rounds"].append({"round": index, "status": "skipped_budget",
                                    "reason": "decision budget exhausted during rollout",
                                    "new_decisions": None,
                                    "cumulative_dataset_rows": int(len(state["labels"])),
                                    "fit": None})
            return "skipped_budget"
    if collected["new_decisions"] == 0:
        state["rounds"].append({"round": index, "status": "skipped_empty_rollout",
                                "reason": "rollout produced no decisions",
                                "new_decisions": 0,
                                "cumulative_dataset_rows": int(len(state["labels"])),
                                "fit": None})
        return "skipped_empty_rollout"
    state["observations"] = np.concatenate((state["observations"], collected["states"]),
                                           axis=0)
    state["labels"] = np.concatenate((state["labels"], collected["labels"]), axis=0)
    model, fit_record = fit(torch.from_numpy(state["observations"]),
                            torch.tensor(state["labels"]), features=FEATURES, seed=init,
                            updates=updates)
    state["model"] = model
    state["updates_total"] += int(fit_record["updates"])
    state["fit_seconds"] += float(fit_record["wall_clock_seconds"])
    state["parameters"] = int(fit_record["parameters"])
    probe = AgreementProbe()
    families = tuple(plan["families"])
    with budget.phases(f"panel:{arm}@{init}:r{index}"):
        cells, status = safe_panel(
            lambda root, family, _model=model: mlp_policy(_model, "base"),
            budget=budget, roots=plan["roots"], families=families,
            on_decision=probe)
    record = {
        "round": index,
        "new_decisions": collected["new_decisions"],
        "cumulative_dataset_rows": int(len(state["labels"])),
        "dataset_labels": label_view(state["labels"]),
        "own_dataset_majority_floor": label_view(state["labels"])["majority_share_18"],
        "rollout": {key: collected[key] for key in
                    ("new_decisions", "student_teacher_agreement",
                     "student_geometry_no_goal_agreement", "episodes")},
        "fit": fit_record,
        "status": "complete" if status == "ok" else status,
    }
    if status == "ok":
        record["closed_loop"] = {
            "scope": plan["scope"], "cells": cells, "summary": summarise(cells),
            "successes": {family: success_of(cells, family) for family in cells},
            "decisions": int(sum(cell["decisions"] for cell in cells.values())),
            "agreement_with_geometry_no_goal": probe.report()}
    state["rounds"].append(record)
    COMPUTE["units_done"] += 1
    return record["status"]


def dagger_finish(state: dict, information: dict | None = None) -> dict:
    """Freeze one (arm, init) aggregation history into an arm record."""
    cells = arm_cells(state)
    rounds = state["rounds"]
    record = {
        "arm": state["arm"], "init": int(state["init"]), "kind": "mlp",
        "teacher": state["teacher"], "features": FEATURES,
        "rounds": rounds, "final": rounds[-1],
        "rounds_requested": state.get("rounds_requested"),
        "rounds_completed": sum(1 for item in rounds if item.get("status") == "complete"),
        "cells": cells, "summary": summarise(cells) if cells else {},
        "own_dataset_majority_floor": label_view(state["labels"])["majority_share_18"],
        "own_dataset_labels": label_view(state["labels"]),
        "cost": {"parameters": state["parameters"],
                 "updates_total": state["updates_total"],
                 "fit_wall_clock_seconds": state["fit_seconds"],
                 "panel_wall_clock_seconds": state["panel_seconds"],
                 "rounds_completed": sum(1 for item in rounds
                                         if item.get("status") == "complete")},
        "status": "complete" if cells else "incomplete",
    }
    if information:
        record["information"] = information
    last = rounds[-1]
    record["last_round_status"] = last.get("status")
    if last.get("status") != "complete":
        record["last_round_reason"] = last.get("reason")
    return record


def arm_cells(record: dict) -> dict | None:
    """The closed-loop cells of the last round that produced them."""
    for round_record in reversed(record.get("rounds", [])):
        if "closed_loop" in round_record:
            return round_record["closed_loop"]["cells"]
    return None


def controller_record(name: str, cells: dict, information: dict,
                      extra: dict | None = None) -> dict:
    record = {
        "arm": name, "init": None, "kind": "controller", "features": None,
        "information": information, "cells": cells, "summary": summarise(cells),
        "cost": {"parameters": 0, "updates_total": 0, "wall_clock_seconds": 0.0},
    }
    if extra:
        record.update(extra)
    return record


def promotion_gate(arms: dict, baseline_cells: dict, inits, *,
                   min_inits: int = 2, families=FAMILIES) -> dict:
    """Section 3 promotion gate: 2 of 3 inits strictly better, direction stable.

    The strongest fixed baseline is taken per family from ``geometry_no_goal``: 4/12 on
    the ``train`` family and 2/12 on ``holdout``.
    """
    baseline = {family: {"arm": "geometry_no_goal",
                         "successes": success_of(baseline_cells, family),
                         "denominator": (baseline_cells.get(family) or {}).get("denominator")}
                for family in families}
    baseline_paired = paired_difference(baseline_cells, baseline_cells)
    output = {"criterion": {
        "requirement": f"at least {min_inits}/3 independent initialisations strictly beat "
                       f"the strongest fixed baseline in the target window, and the "
                       f"root-level direction is stable",
        "inits_required": int(min_inits),
        "inits_available": len(list(inits)),
        "direction_stable_definition":
            "no passing init has (losses > wins) on the root-level paired difference, and "
            "no root has a consistent negative sign across the passing inits",
        "primary_metric": "closed-loop successes on the frozen evaluation panel; the fit "
                          "top-1 is never used to select or to pass an arm",
    },
        "baseline": {family: baseline[family] for family in families},
        "baseline_self_check_paired_diff_is_zero": bool(
            all(record["sum_success_diff"] == 0
                for record in baseline_paired.values())),
        "arms": {},
        "summary": {},
    }
    for arm_name in ("dagger_full_teacher", "dagger_no_goal_teacher",
                     "mlp_plus_geometry_scores", "open_loop_time_only", "bc_baseline"):
        arm_block: dict[str, dict] = {}
        for family in families:
            per_init = {}
            for init in inits:
                record = arms.get(f"{arm_name}@{init}")
                if not record:
                    continue
                cells = record.get("cells") or {}
                if family not in cells:
                    per_init[str(init)] = {"status": "missing_cell"}
                    continue
                successes = int(cells[family]["successes"])
                paired = (record.get("paired_vs_geometry_no_goal") or {}).get(family) or {}
                per_init[str(init)] = {
                    "successes": successes,
                    "denominator": int(cells[family]["denominator"]),
                    "baseline_successes": baseline[family]["successes"],
                    "delta": successes - int(baseline[family]["successes"] or 0),
                    "strictly_better": successes > int(baseline[family]["successes"] or 0),
                    "wins": int(paired.get("wins", 0)),
                    "losses": int(paired.get("losses", 0)),
                    "ties": int(paired.get("ties", 0)),
                    "direction": paired.get("direction"),
                    "paired_roots": int(paired.get("roots", 0)),
                }
            passing = [name for name, record in per_init.items()
                       if record.get("strictly_better")]
            direction_ok = [name for name in passing
                            if per_init[name]["losses"] <= per_init[name]["wins"]]
            negative_roots = 0
            if passing:
                seeds = sorted({row["seed"] for name in passing
                                for row in ((arms.get(f"{arm_name}@{name}", {})
                                             .get("paired_vs_geometry_no_goal") or {})
                                            .get(family, {}).get("per_root", []))})
                for seed in seeds:
                    diffs = []
                    for name in passing:
                        rows = ((arms.get(f"{arm_name}@{name}", {})
                                 .get("paired_vs_geometry_no_goal") or {})
                                .get(family, {}).get("per_root", []))
                        match = [row for row in rows if row["seed"] == seed]
                        if match:
                            diffs.append(match[0]["success_diff"])
                    if diffs and all(value < 0 for value in diffs):
                        negative_roots += 1
            gate_passed = bool(len(passing) >= min_inits
                               and len(direction_ok) >= min_inits
                               and negative_roots == 0)
            arm_block[family] = {
                "per_init": per_init,
                "inits_strictly_better": len(passing),
                "inits_with_stable_direction": len(direction_ok),
                "roots_with_consistent_negative_sign": negative_roots,
                "gate_passed": gate_passed,
                "x_of_3": f"{len(passing)}/{len(list(inits))}",
            }
        output["arms"][arm_name] = arm_block
        output["summary"][arm_name] = {family: arm_block[family]["gate_passed"]
                                       for family in families if family in arm_block}
    output["dagger_arms_pass_both_families"] = bool(
        output["summary"].get("dagger_full_teacher", {}).get("train")
        and output["summary"].get("dagger_full_teacher", {}).get("holdout")
        and output["summary"].get("dagger_no_goal_teacher", {}).get("train")
        and output["summary"].get("dagger_no_goal_teacher", {}).get("holdout"))
    output["any_learned_arm_passes_both_families"] = {
        arm_name: bool(values.get("train") and values.get("holdout"))
        for arm_name, values in output["summary"].items()}
    return output


# ---------------------------------------------------------------------------
# identity helpers
# ---------------------------------------------------------------------------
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


def load_smoke_module():
    """Load ``v900_state_smoke.py`` only to call its ``encode`` (never its CLI)."""
    if not SMOKE_PATH.exists():
        return None, f"missing {SMOKE_PATH}"
    spec = importlib.util.spec_from_file_location("v900_state_smoke_contract", SMOKE_PATH)
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # pragma: no cover - defensive
        return None, f"{type(error).__name__}: {error}"
    return module, None


def freeze_identity() -> dict:
    """Verify the frozen arm definitions against ``configs/v900/v900_02_arms.json``."""
    record = {"path": str(FREEZE_PATH.relative_to(REPO)) if FREEZE_PATH.exists()
              else str(FREEZE_PATH), "present": FREEZE_PATH.exists()}
    if not FREEZE_PATH.exists():
        record["matches"] = None
        return record
    try:
        frozen = json.loads(FREEZE_PATH.read_text(encoding="utf-8"))
    except Exception as error:  # pragma: no cover - defensive
        record["matches"] = False
        record["error"] = f"{type(error).__name__}: {error}"
        return record
    time_only = frozen.get("arms", {}).get("open_loop_time_only", {})
    geo = frozen.get("arms", {}).get("mlp_plus_geometry_scores", {})
    controls = frozen.get("controls", {})
    comparisons = {
        "time_only_name": time_only.get("name") == TIME_ONLY_NAME,
        "time_only_feature_count": time_only.get("feature_count") == TIME_ONLY_FEATURES,
        "time_only_fields": time_only.get("features") == ["t", "t^2", "t^3", "sx", "sy",
                                                          "sx*t", "sy*t"],
        "geometry_score_count": geo.get("score_count") == GEOMETRY_SCORES,
        "geometry_scores_goal_free": geo.get("uses_goal") is False,
        "best_constant": controls.get("best_constant", {}).get("action")
        == BEST_CONSTANT_ACTION,
        "dagger_rounds": frozen.get("dagger", {}).get("rounds_min") == DAGGER_ROUNDS,
        "no_goal_forbids": set(frozen.get("teachers", {}).get("no_goal", {}).get("forbids", []))
        == {"episode.goal", "episode.waves", "frame", "duration"},
    }
    record["comparisons"] = comparisons
    record["matches"] = bool(all(comparisons.values()))
    return record


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the machine-readable JSON")
    parser.add_argument("--batch", default=BATCH, help="batch label recorded in the JSON")
    parser.add_argument("--inits", default="0,1,2", help="comma list of model inits")
    parser.add_argument("--rounds", type=int, default=DAGGER_ROUNDS)
    parser.add_argument("--updates", type=int, default=FIT_UPDATES)
    parser.add_argument("--max-decisions", type=int, default=TOTAL_DECISIONS)
    parser.add_argument("--train-roots", default="")
    parser.add_argument("--eval-roots", default="")
    parser.add_argument("--dagger-panel-scope", default="auto",
                        help="per round comma list of full|train|mini, or 'auto' for the "
                             "budget-aware schedule of batch b1")
    parser.add_argument("--dagger-rollout-roots", default="",
                        help="per round comma list of rollout-root counts, default all")
    parser.add_argument("--mini-roots", type=int, default=6,
                        help="number of evaluation roots used by the 'mini' panel scope")
    parser.add_argument("--quick", action="store_true", help="tiny panel for tests")
    parser.add_argument("--skip-smoke-parity", action="store_true")
    parser.add_argument("--quiet", action="store_true")
    return parser


def parse_ints(text: str, default) -> tuple[int, ...]:
    if not text:
        return tuple(default)
    return tuple(int(part) for part in text.split(",") if part.strip())


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    COMPUTE.update({"updates": 0, "fit_seconds": 0.0, "fits": 0, "units_done": 0})

    train_roots = parse_ints(args.train_roots, TRAIN_ROOTS)
    eval_roots = parse_ints(args.eval_roots, EVAL_ROOTS)
    inits = parse_ints(args.inits, (0, 1, 2))
    rounds = int(args.rounds)
    updates = int(args.updates)
    limit = int(args.max_decisions)
    parity_enabled = not (args.skip_smoke_parity or args.quick)
    if args.quick:
        train_roots = TRAIN_ROOTS[:2]
        eval_roots = EVAL_ROOTS[:2]
        inits = (0,)
        rounds = 1
        updates = max(10, min(updates, 20))
        limit = min(limit, 12000)

    budget = Budget(limit)
    phases: list[dict] = []

    def start_phase(name: str) -> float:
        budget.phase = name
        return time.perf_counter()

    def close_phase(name: str, mark: float) -> None:
        budget.times[name] = budget.times.get(name, 0.0) + (time.perf_counter() - mark)

    scope_schedule: list[str] | None = None
    if args.dagger_panel_scope.strip().lower() != "auto":
        scope_schedule = [part.strip().lower() for part in args.dagger_panel_scope.split(",")
                          if part.strip()]
        if not scope_schedule or any(scope not in ("full", "train", "mini")
                                    for scope in scope_schedule):
            raise ValueError("--dagger-panel-scope expects comma separated full|train|mini")
    rollout_schedule = [int(part) for part in args.dagger_rollout_roots.split(",")
                        if part.strip()] or None

    # -- encoder parity contract --------------------------------------------
    smoke, smoke_error = (None, "skipped") if not parity_enabled else load_smoke_module()
    if args.quick and not args.skip_smoke_parity:
        smoke_error = "quick mode"
    parity = {
        "reference": "tools/rl/v900_state_smoke.py::encode",
        "available": smoke is not None,
        "error": smoke_error,
        "states_checked": 0,
        "array_equal": True,
        "max_abs_diff": None,
    }
    contract = {"smoke_module": str(SMOKE_PATH.relative_to(REPO)),
                "loaded": smoke is not None, "error": smoke_error}
    if smoke is not None:
        contract.update({
            "neighbors_match": int(smoke.NEIGHBORS) == NEIGHBORS,
            "features_match": int(smoke.FEATURES) == FEATURES,
            "train_roots_match": tuple(smoke.TRAIN_SEEDS) == tuple(TRAIN_ROOTS),
            "eval_roots_match": tuple(smoke.EVAL_SEEDS) == tuple(EVAL_ROOTS),
            "span_match": bool(np.array_equal(smoke.SPAN, SPAN)),
        })

    # -- base dataset: geometry_action demonstrations on the training roots ---
    mark = start_phase("train_collection")
    observations: list[np.ndarray] = []
    time_features: list[np.ndarray] = []
    labels_full: list[int] = []
    labels_no_goal: list[int] = []
    base_rollouts = []
    collection_complete = True
    for root in train_roots:
        def on_decision(arena: Arena, action: int) -> None:
            state = encode_current(arena)
            observations.append(state)
            time_features.append(time_only_features(arena))
            labels_full.append(int(action))
            labels_no_goal.append(geometry_no_goal(NoGoalView(arena)))
            if smoke is not None:
                reference = smoke.encode(arena)
                parity["states_checked"] += 1
                if reference.shape != state.shape or not np.array_equal(reference, state):
                    parity["array_equal"] = False
                    difference = float(np.max(np.abs(reference.astype(np.float64)
                                                     - state.astype(np.float64))))
                    previous = parity["max_abs_diff"] or 0.0
                    parity["max_abs_diff"] = max(previous, difference)

        try:
            result = run_episode(root, "train", geometry_full, budget=budget,
                                 on_decision=on_decision)
        except BudgetExceeded:
            collection_complete = False
            break
        base_rollouts.append({key: result[key] for key in
                              ("seed", "outcome", "frames", "decisions")})
    close_phase("train_collection", mark)
    if not observations:
        raise RuntimeError("no training states collected: the decision budget is too small")

    base_states = np.stack(observations)
    base_time_states = np.stack(time_features)
    base_labels_full = np.asarray(labels_full, dtype=np.int64)
    base_labels_no_goal = np.asarray(labels_no_goal, dtype=np.int64)
    if smoke is not None and parity["max_abs_diff"] is None:
        parity["max_abs_diff"] = 0.0
    dataset_view_full = label_view(base_labels_full)
    dataset_view_no_goal = label_view(base_labels_no_goal)
    teacher_disagreement = float(np.mean(base_labels_full != base_labels_no_goal))
    score_agreement = float(np.mean([int(np.argmax(action_scores_from_state(row)))
                                     == int(label)
                                     for row, label in zip(base_states, base_labels_no_goal)]))
    score_agreement_full = float(np.mean([int(np.argmax(action_scores_from_state(row)))
                                          == int(label)
                                          for row, label in zip(base_states, base_labels_full)]))
    base_states_scores = np.concatenate(
        (base_states, np.stack([action_scores_from_state(row) for row in base_states])),
        axis=1).astype(np.float32)

    probe_arena = Arena(pixels=False)
    probe_arena.reset(train_roots[0], Task(TASK_NAME, DIFFICULTY, "train"))
    view_probe = no_goal_view_probe(probe_arena)

    # -- controls -----------------------------------------------------------
    control_specs = (
        ("geometry_full", lambda root, family: geometry_full, "control:geometry_full"),
        ("geometry_no_goal",
         lambda root, family: (lambda arena: geometry_no_goal(NoGoalView(arena))),
         "control:geometry_no_goal"),
        ("best_constant", lambda root, family: policy_constant(BEST_CONSTANT_ACTION),
         "control:best_constant"),
        ("constant_0", lambda root, family: policy_constant(0), "control:constant_0"),
        ("random", lambda root, family: policy_random(inits[0], root), "control:random"),
    )
    control_cells: dict[str, dict] = {}
    control_status: dict[str, str] = {}
    for name, policy_for, phase in control_specs:
        mark = start_phase(phase)
        control_cells[name], control_status[name] = safe_panel(policy_for, budget=budget,
                                                               roots=eval_roots)
        close_phase(phase, mark)

    reference_cells = control_cells["best_constant"]
    arms: dict[str, dict] = {
        "geometry_full": controller_record(
            "geometry_full", control_cells["geometry_full"],
            {"reads": ["arena.position", "arena.projectiles", "arena.frame",
                       "arena.episode.goal[frame + 4]"],
             "note": "privileged arena reference controller; goal has no TH08 counterpart"},
            {"status": control_status["geometry_full"]}),
        "geometry_no_goal": controller_record(
            "geometry_no_goal", control_cells["geometry_no_goal"],
            {"reads": ["arena.position",
                       "arena.projectiles[:, x, y, vx, vy, radius, ttl]",
                       "VELOCITIES (constant)"],
             "never_reads": ["arena.episode.goal", "arena.episode.waves", "arena.frame",
                             "arena.episode.duration"],
             "whitelist_view": "NoGoalView(__slots__ = ('position', 'projectiles'))",
             "privileged_probe": view_probe},
            {"status": control_status["geometry_no_goal"]}),
        "best_constant": controller_record(
            "best_constant", control_cells["best_constant"],
            {"reads": [], "action": BEST_CONSTANT_ACTION,
             "source": "V900-01 constant selection (mean survival on capped train roots)"},
            {"status": control_status["best_constant"]}),
        "constant_0": controller_record(
            "constant_0", control_cells["constant_0"], {"reads": [], "action": 0},
            {"status": control_status["constant_0"]}),
        "random": controller_record(
            "random", control_cells["random"],
            {"reads": [], "generator": "numpy default_rng([init, root])",
             "seed_used": inits[0]},
            {"status": control_status["random"]}),
    }
    for name, record in arms.items():
        if record["cells"]:
            record["paired_vs_best_constant"] = paired_difference(record["cells"],
                                                                  reference_cells)
            record["paired_vs_geometry_no_goal"] = paired_difference(
                record["cells"], control_cells["geometry_no_goal"])
            record["first_death"] = first_death_stats(record["cells"])

    # -- learned arms -------------------------------------------------------
    dagger_names = ("dagger_full_teacher", "dagger_no_goal_teacher")
    total_units = len(dagger_names) * len(inits) * rounds
    floor_guard = min(DAGGER_FLOOR_DECISIONS, budget.limit // 3)

    def panel_scope(remaining_units: int, final: bool) -> str:
        """Full 24-episode panel unless the remaining budget cannot carry it.

        The last aggregation round carries the headline numbers, so there the reserve is
        relaxed (the full panel is preferred while it still fits).
        """
        need = UNITS_PER_ROUND_COST * max(0, remaining_units)
        if final:
            need = min(need, FULL_PANEL_TYPICAL * max(0, remaining_units))
        if budget.remaining >= need + FULL_PANEL_TYPICAL:
            return "full"
        return "train"

    def scope_for(index: int) -> str:
        """Panel scope for DAgger round ``index`` given the units still to run."""
        remaining_units = max(0, total_units - COMPUTE["units_done"] - 1)
        return panel_scope(remaining_units, final=(index == rounds))

    # bc_baseline (also DAgger round 0 of the full-teacher arm) --------------
    bc: dict[int, tuple[nn.Module, dict, dict]] = {}
    for init in inits:
        mark = start_phase(f"fit:bc_baseline@{init}")
        model, fit_record = fit(torch.from_numpy(base_states),
                                torch.tensor(base_labels_full), features=FEATURES,
                                seed=init, updates=updates)
        close_phase(f"fit:bc_baseline@{init}", mark)
        mark = start_phase(f"panel:bc_baseline@{init}")
        cells, status = safe_panel(lambda root, family, _model=model: mlp_policy(_model, "base"),
                                   budget=budget, roots=eval_roots)
        close_phase(f"panel:bc_baseline@{init}", mark)
        bc[init] = (model, fit_record, cells)
        arms[f"bc_baseline@{init}"] = {
            "arm": "bc_baseline", "init": int(init), "kind": "mlp", "features": FEATURES,
            "status": status,
            "information": {"reads": ["74-dim encoder (position + 12 nearest projectiles)"],
                            "labels": "geometry_full (touhou_rl.training_arena.geometry_action)",
                            "excluded": ["goal", "waves", "frame", "duration"]},
            "rounds": [{
                "round": 0, "new_decisions": 0,
                "cumulative_dataset_rows": int(len(base_labels_full)),
                "dataset_labels": dataset_view_full, "fit": fit_record,
                "status": status,
                "closed_loop": ({"scope": "full", "cells": cells,
                                 "summary": summarise(cells),
                                 "successes": {family: success_of(cells, family)
                                               for family in cells},
                                 "decisions": int(sum(cell["decisions"]
                                                      for cell in cells.values()))}
                                if cells else None),
            }],
            "cells": cells, "summary": summarise(cells),
            "cost": {"parameters": int(fit_record["parameters"]),
                     "updates_total": int(fit_record["updates"]),
                     "wall_clock_seconds": float(fit_record["wall_clock_seconds"])},
            "paired_vs_best_constant": paired_difference(cells, reference_cells),
        }

    # mlp_plus_geometry_scores ---------------------------------------------
    for init in inits:
        key = f"mlp_plus_geometry_scores@{init}"
        if budget.remaining < floor_guard:
            arms[key] = {"arm": "mlp_plus_geometry_scores", "init": int(init),
                         "kind": "mlp", "status": "incomplete",
                         "reason": "decision budget reserved for the DAgger arms"}
            continue
        features = FEATURES + GEOMETRY_SCORES
        mark = start_phase(f"fit:{key}")
        model, fit_record = fit(torch.from_numpy(base_states_scores),
                                torch.tensor(base_labels_full),
                                features=features, seed=init, updates=updates)
        close_phase(f"fit:{key}", mark)
        mark = start_phase(f"panel:{key}")
        cells, status = safe_panel(
            lambda root, family, _model=model: mlp_policy(_model, "plus_scores"),
            budget=budget, roots=eval_roots)
        close_phase(f"panel:{key}", mark)
        arms[key] = {
            "arm": "mlp_plus_geometry_scores", "init": int(init), "kind": "mlp",
            "features": features, "status": status,
            "information": {
                "reads": ["74-dim encoder",
                          "18 goal-free per-candidate geometry scores decoded from the "
                          "same 74-dim vector", "VELOCITIES (constant)"],
                "labels": "geometry_full (same as bc_baseline: only the features change)",
                "excluded": ["goal", "waves", "frame", "duration", "projectile TTL"]},
            "rounds": [{
                "round": 0, "new_decisions": 0,
                "cumulative_dataset_rows": int(len(base_labels_full)),
                "dataset_labels": dataset_view_full, "fit": fit_record,
                "status": status,
                "closed_loop": ({"scope": "full", "cells": cells,
                                 "summary": summarise(cells),
                                 "successes": {family: success_of(cells, family)
                                               for family in cells},
                                 "decisions": int(sum(cell["decisions"]
                                                      for cell in cells.values()))}
                                if cells else None),
            }],
            "cells": cells, "summary": summarise(cells),
            "cost": {"parameters": int(fit_record["parameters"]),
                     "updates_total": int(fit_record["updates"]),
                     "wall_clock_seconds": float(fit_record["wall_clock_seconds"])},
            "paired_vs_best_constant": paired_difference(cells, reference_cells),
            "diagnostics": {
                "geometry_score_argmax_matches_no_goal_teacher": score_agreement,
                "geometry_score_argmax_matches_full_teacher": score_agreement_full,
                "feature_argmax_reproduces_geometry_no_goal_action":
                    score_agreement,
            },
        }

    # open_loop_time_only ---------------------------------------------------
    for init in inits:
        key = f"open_loop_time_only@{init}"
        if budget.remaining < floor_guard:
            arms[key] = {"arm": "open_loop_time_only", "init": int(init), "kind": "mlp",
                         "status": "incomplete",
                         "reason": "decision budget reserved for the DAgger arms"}
            continue
        mark = start_phase(f"fit:{key}")
        model, fit_record = fit(torch.from_numpy(base_time_states),
                                torch.tensor(base_labels_full),
                                features=TIME_ONLY_FEATURES, seed=init, updates=updates)
        close_phase(f"fit:{key}", mark)
        mark = start_phase(f"panel:{key}")
        cells, status = safe_panel(
            lambda root, family, _model=model: mlp_policy(_model, "time_only"),
            budget=budget, roots=eval_roots)
        close_phase(f"panel:{key}", mark)
        arms[key] = {
            "arm": "open_loop_time_only", "init": int(init), "kind": "mlp",
            "features": TIME_ONLY_FEATURES, "status": status,
            "information": {"reads": ["arena.frame", "arena.episode.start"],
                            "excluded": ["current projectiles", "current player position",
                                         "goal", "waves", "duration"],
                            "frozen_definition": TIME_ONLY_NAME,
                            "description": TIME_ONLY_DESCRIPTION},
            "rounds": [{
                "round": 0, "new_decisions": 0,
                "cumulative_dataset_rows": int(len(base_labels_full)),
                "dataset_labels": dataset_view_full, "fit": fit_record,
                "status": status,
                "closed_loop": ({"scope": "full", "cells": cells,
                                 "summary": summarise(cells),
                                 "successes": {family: success_of(cells, family)
                                               for family in cells},
                                 "decisions": int(sum(cell["decisions"]
                                                      for cell in cells.values()))}
                                if cells else None),
            }],
            "cells": cells, "summary": summarise(cells),
            "cost": {"parameters": int(fit_record["parameters"]),
                     "updates_total": int(fit_record["updates"]),
                     "wall_clock_seconds": float(fit_record["wall_clock_seconds"])},
            "paired_vs_best_constant": paired_difference(cells, reference_cells),
        }

    # -- DAgger arms --------------------------------------------------------
    # Round 0 for every (arm, init) first, then the aggregation rounds in the order
    # round -> arm -> init.  Every fit reseeds torch.manual_seed(init), so the order
    # does not change any result; it only keeps the round table balanced when the
    # decision budget forces a truncation.
    dagger_specs = (
        ("dagger_full_teacher", "geometry_full", base_labels_full,
         {"reads": ["74-dim encoder on student on-policy states",
                    "touhou_rl.training_arena.geometry_action labels"],
          "excluded": ["goal", "waves", "frame", "duration"]}),
        ("dagger_no_goal_teacher", "geometry_no_goal", base_labels_no_goal,
         {"reads": ["74-dim encoder on student on-policy states",
                    "geometry_no_goal labels on NoGoalView(position, projectiles)"],
          "excluded": ["goal", "waves", "frame", "duration"],
          "teacher_whitelist": "NoGoalView(__slots__)"}),
    )
    dagger_states: list[dict] = []
    for arm_name, teacher, labels_source, information in dagger_specs:
        for init in inits:
            shared = bc[init] if arm_name == "dagger_full_teacher" else None
            state = dagger_begin(arm_name, teacher, init, base_states, labels_source,
                                 budget=budget, eval_roots=eval_roots, started=shared,
                                 updates=updates)
            state["information"] = information
            state["rounds_requested"] = int(rounds)
            dagger_states.append(state)

    def round_plan(index: int) -> dict:
        """Evaluation scope and rollout roots for DAgger round ``index``."""
        if scope_schedule:
            scope = scope_schedule[min(index, len(scope_schedule)) - 1]
        else:  # batch b1 behaviour: budget-aware, full panel only at the last round
            scope = scope_for(index)
        if scope == "full":
            roots, families = list(eval_roots), FAMILIES
        elif scope == "train":
            roots, families = list(eval_roots), ("train",)
        else:
            roots, families = list(eval_roots)[:max(1, int(args.mini_roots))], ("train",)
        if rollout_schedule:
            count = rollout_schedule[min(index, len(rollout_schedule)) - 1]
            count = max(1, min(int(count), len(train_roots)))
            offset = ((index - 1) * count) % len(train_roots)
            rollout = [train_roots[(offset + step) % len(train_roots)]
                       for step in range(count)]
        else:
            rollout = list(train_roots)
        return {"scope": scope, "roots": roots, "families": families,
                "rollout_roots": rollout}

    for index in range(1, rounds + 1):
        for state in dagger_states:
            dagger_step(state, index, budget=budget, eval_roots=eval_roots,
                        updates=updates, plan=round_plan(index))

    for state in dagger_states:
        key = f"{state['arm']}@{state['init']}"
        record = dagger_finish(state, state.get("information"))
        arms[key] = record

    # every arm with a closed-loop panel gets the paired differences and diagnostics
    for key, record in arms.items():
        cells = record.get("cells") or {}
        if not cells:
            continue
        record["paired_vs_best_constant"] = paired_difference(cells, reference_cells)
        record["paired_vs_geometry_no_goal"] = paired_difference(
            cells, control_cells["geometry_no_goal"])
        record["first_death"] = first_death_stats(cells)
        record["agreement_with_geometry_no_goal"] = (
            ((record.get("rounds") or [{}])[-1].get("closed_loop") or {})
            .get("agreement_with_geometry_no_goal"))

    # -- paired differences across inits ------------------------------------
    by_arm: dict[str, dict[int, dict]] = {}
    for record in arms.values():
        if record.get("init") is None or not record.get("cells"):
            continue
        by_arm.setdefault(record["arm"], {})[int(record["init"])] = record
    across_inits = {}
    for arm_name, per_init in by_arm.items():
        paired = {init: paired_difference(record["cells"], reference_cells)
                  for init, record in per_init.items()}
        across_inits[arm_name] = {
            "per_init": {str(init): paired[init] for init in sorted(paired)},
            "across_inits": direction_across_inits(paired),
        }

    # -- conclusion ---------------------------------------------------------
    def best_final(arm_name: str, family: str) -> dict | None:
        best = None
        for key, record in arms.items():
            if record.get("arm") != arm_name:
                continue
            value = success_of(record.get("cells") or {}, family)
            if value is None:
                continue
            if best is None or value > best["successes"]:
                best = {"successes": value, "init": record.get("init"), "arm": key,
                        "denominator": record["cells"][family]["denominator"]}
        return best

    def best_round(arm_name: str, family: str) -> dict | None:
        best = None
        for key, record in arms.items():
            if record.get("arm") != arm_name:
                continue
            for round_record in record.get("rounds", []):
                closed = round_record.get("closed_loop") or {}
                if family not in closed.get("cells", {}):
                    continue
                value = int(closed["cells"][family]["successes"])
                if best is None or value > best["successes"]:
                    best = {"successes": value, "init": record.get("init"), "arm": key,
                            "round": round_record["round"],
                            "denominator": closed["cells"][family]["denominator"],
                            "scope": closed.get("scope")}
        return best

    bc_train = best_final("bc_baseline", "train")
    bc_holdout = best_final("bc_baseline", "holdout")
    dagger_train = best_round("dagger_full_teacher", "train")
    dagger_no_goal_train = best_round("dagger_no_goal_teacher", "train")
    dagger_train_best = max([record for record in (dagger_train, dagger_no_goal_train)
                             if record], key=lambda record: record["successes"],
                            default=None)
    mlp_geo_train = best_final("mlp_plus_geometry_scores", "train")
    time_only_train = best_final("open_loop_time_only", "train")
    geometry_no_goal_train = success_of(control_cells["geometry_no_goal"], "train")
    geometry_no_goal_holdout = success_of(control_cells["geometry_no_goal"], "holdout")

    gate = promotion_gate(arms, control_cells["geometry_no_goal"], inits)

    dagger_effective = bool(dagger_train_best
                            and dagger_train_best["successes"] >= DAGGER_SUCCESS_THRESHOLD)
    mlp_geo_effective = bool(mlp_geo_train
                             and mlp_geo_train["successes"] >= DAGGER_SUCCESS_THRESHOLD)
    if dagger_effective and mlp_geo_effective:
        verdict = "distribution_shift_and_representation"
    elif dagger_effective:
        verdict = "distribution_shift"
    elif mlp_geo_effective:
        verdict = "representation"
    else:
        verdict = "objective_insufficient"

    candidates = [record["successes"] for record in
                  (bc_train, dagger_train, dagger_no_goal_train, mlp_geo_train,
                   time_only_train) if record]
    best_student_train = max(candidates) if candidates else 0
    parity_reached = bool(geometry_no_goal_train is not None
                          and best_student_train >= geometry_no_goal_train)

    def show(record: dict | None) -> str:
        return "n/a" if not record else f"{record['successes']}/{record['denominator']}"

    if verdict == "distribution_shift":
        sentence = (f"DAgger 把闭环 train 从 {show(bc_train)} 抬到 {show(dagger_train_best)}"
                    f"（预注册阈值 ≥3/12），而 mlp_plus_geometry_scores 仍为 "
                    f"{show(mlp_geo_train)}，说明主因是分布漂移。")
    elif verdict == "representation":
        sentence = (f"DAgger 最好只到 {show(dagger_train_best)}（<3/12），而 "
                    f"mlp_plus_geometry_scores 到 {show(mlp_geo_train)}，"
                    f"说明主因是表示。")
    elif verdict == "distribution_shift_and_representation":
        sentence = (f"DAgger 到 {show(dagger_train_best)}、mlp_plus_geometry_scores 到 "
                    f"{show(mlp_geo_train)}，两者都过 3/12，分布漂移与表示同时起作用。")
    else:
        sentence = (f"DAgger 最好 {show(dagger_train_best)}、mlp_plus_geometry_scores 最好 "
                    f"{show(mlp_geo_train)}，都未达 3/12；BC 目标本身不足，需转 V900-03 "
                    f"后果训练。")

    conclusion = {
        "verdict": verdict,
        "one_sentence": sentence,
        "parity_sentence": (
            f"在 TH08 可观测信息集内，学生学习器{'已' if parity_reached else '未'}追平 "
            f"geometry_no_goal 的 {geometry_no_goal_train}/12（best student train = "
            f"{best_student_train}/12）。"),
        "student_reaches_geometry_no_goal_parity": parity_reached,
        "promotion_gate_passed": {
            arm_name: values for arm_name, values in gate["summary"].items()},
        "criterion": {
            "dagger_effective": "best DAgger closed-loop train success >= 3/12",
            "mlp_plus_geometry_scores_effective":
                "best mlp_plus_geometry_scores closed-loop train success >= 3/12",
            "parity": "best student closed-loop train success >= geometry_no_goal train",
            "promotion_gate": gate["criterion"]["requirement"],
            "note": "pre-registered in the work order; the fit top-1 is reported but never "
                    "used to select an arm or to pass the gate"},
        "numbers": {
            "bc_baseline_train": bc_train,
            "bc_baseline_holdout": bc_holdout,
            "dagger_full_teacher_train_best_round": dagger_train,
            "dagger_no_goal_teacher_train_best_round": dagger_no_goal_train,
            "dagger_best_train": dagger_train_best,
            "mlp_plus_geometry_scores_train": mlp_geo_train,
            "open_loop_time_only_train": time_only_train,
            "geometry_no_goal_train_successes": geometry_no_goal_train,
            "geometry_no_goal_holdout_successes": geometry_no_goal_holdout,
            "best_student_train_successes": best_student_train,
        },
    }

    # -- anchors required by the work order ---------------------------------
    bc0_key = f"bc_baseline@{inits[0]}"
    bc0_fit = arms.get(bc0_key, {}).get("rounds", [{}])[0].get("fit", {}) if bc0_key in arms \
        else {}
    anchors = {
        "bc_baseline": {
            "expected": {"top1": A_ARM_TOP1_REFERENCE, "train_successes": 0,
                         "holdout_successes": 0},
            "measured": {
                "top1": (bc0_fit.get("after") or {}).get("top1"),
                "train_successes": success_of(arms.get(bc0_key, {}).get("cells") or {},
                                              "train"),
                "holdout_successes": success_of(arms.get(bc0_key, {}).get("cells") or {},
                                                "holdout")},
            "source": "V900-01 A arm (74-dim MLP, closed loop 0/12 + 0/12)"},
        "geometry_no_goal": {
            "expected": {"train_successes": 4, "holdout_successes": 2},
            "measured": {"train_successes": geometry_no_goal_train,
                         "holdout_successes": geometry_no_goal_holdout},
            "source": "V900-01 geometry_no_goal"},
        "majority_class_floor": {
            "expected_share": MAJORITY_FLOOR_REFERENCE,
            "measured_share_18": dataset_view_full["majority_share_18"],
            "measured_share_17": dataset_view_full["majority_share_17"],
            "absolute_difference_18": abs(dataset_view_full["majority_share_18"]
                                          - MAJORITY_FLOOR_REFERENCE),
            "source": "V900-01 multi-class floor on the 1,728-row geometry dataset"},
    }
    anchors["bc_baseline"]["matches"] = bool(
        anchors["bc_baseline"]["measured"]["top1"] is not None
        and abs(anchors["bc_baseline"]["measured"]["top1"] - A_ARM_TOP1_REFERENCE) < 1e-12
        and anchors["bc_baseline"]["measured"]["train_successes"] == 0
        and anchors["bc_baseline"]["measured"]["holdout_successes"] == 0)
    anchors["geometry_no_goal"]["matches"] = bool(geometry_no_goal_train == 4
                                                  and geometry_no_goal_holdout == 2)
    anchors["majority_class_floor"]["matches"] = bool(
        anchors["majority_class_floor"]["absolute_difference_18"] < 5e-5)
    anchors["all_matched"] = bool(anchors["bc_baseline"]["matches"]
                                  and anchors["geometry_no_goal"]["matches"]
                                  and anchors["majority_class_floor"]["matches"])

    # -- budget accounting --------------------------------------------------
    phase_rows, phases_match = budget.report_phases()
    budget_record = {
        "limit_decisions": budget.limit,
        "decisions_used": int(budget.used),
        "decisions_remaining": int(budget.remaining),
        "by_phase": {phase: int(count) for phase, count in sorted(budget.by_phase.items())},
        "episodes": int(budget.episodes),
        "engine_episodes": 0,
        "real_engine_started": False,
        "updates_total": int(COMPUTE["updates"]),
        "fits": int(COMPUTE["fits"]),
        "wall_clock_seconds": float(time.perf_counter() - started),
        "guard_exhausted": bool(budget.exhausted),
        "torch_threads": int(torch.get_num_threads()),
        "by_phase_sum": int(sum(budget.by_phase.values())),
        "phases_sum": int(sum(row["decisions"] for row in phase_rows)),
        "phases_sum_equals_by_phase_sum": bool(
            phases_match and sum(row["decisions"] for row in phase_rows) == budget.used),
    }
    learning_cost = {
        "recipe": {"hidden": list(HIDDEN), "lr": FIT_LR, "batch": FIT_BATCH,
                   "updates_per_fit": int(updates), "optimizer": "Adam",
                   "torch_threads": int(torch.get_num_threads())},
        "parameters_by_arm": {key: (record.get("cost") or {}).get("parameters")
                              for key, record in arms.items()
                              if (record.get("cost") or {}).get("parameters")},
        "updates_by_arm": {key: (record.get("cost") or {}).get("updates_total")
                           for key, record in arms.items()
                           if (record.get("cost") or {}).get("updates_total")},
        "fit_wall_clock_seconds_total": float(COMPUTE["fit_seconds"]),
        "updates_total": int(COMPUTE["updates"]),
        "fits": int(COMPUTE["fits"]),
    }

    result = {
        "schema": SCHEMA,
        "batch": str(args.batch),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "run_id": secrets.token_hex(8),
        "host": {"platform": platform.platform(), "python": sys.version.split()[0],
                 "torch": torch.__version__, "numpy": np.__version__,
                 "torch_threads": int(torch.get_num_threads()),
                 "git": git_identity(), "tool": str(HERE.relative_to(REPO))},
        "frozen": {
            "train_roots": list(train_roots),
            "eval_roots": list(eval_roots),
            "families": list(FAMILIES),
            "task": {"name": TASK_NAME, "difficulty": DIFFICULTY},
            "decision_frames": DECISION_FRAMES,
            "episode_frames": DURATION,
            "episode_decision_cap": EPISODE_DECISION_CAP,
            "inits": list(inits),
            "dagger_rounds": int(rounds),
            "dagger_panel_scope": (scope_schedule or "auto"),
            "dagger_rollout_root_counts": (rollout_schedule or "all_train_roots"),
            "mini_roots": int(args.mini_roots),
            "updates_per_fit": int(updates),
            "encoder": {"neighbors": NEIGHBORS, "features": FEATURES,
                        "span": SPAN.tolist(),
                        "reference": "tools/rl/v900_state_smoke.py::encode"},
            "learner": {"hidden": list(HIDDEN), "lr": FIT_LR, "batch": FIT_BATCH,
                        "updates": int(updates), "optimizer": "Adam"},
            "controls": {"best_constant_action": BEST_CONSTANT_ACTION},
            "majority_floor_reference": MAJORITY_FLOOR_REFERENCE,
            "config_freeze": freeze_identity(),
        },
        "encoder": {
            "reimplementation": "tools/rl/v900_dagger_arena.py::encode_current",
            "parity_with_smoke": parity,
            "contract": contract,
            "states_checked_expected": int(len(base_states)),
        },
        "data": {
            "base_states": int(len(base_states)),
            "collection_complete": bool(collection_complete),
            "base_rollouts_expected": len(train_roots),
            "base_labels_from_geometry_full": dataset_view_full,
            "base_labels_from_geometry_no_goal": dataset_view_no_goal,
            "teacher_disagreement_fraction_full_vs_no_goal": teacher_disagreement,
            "geometry_score_argmax_matches_no_goal_teacher": score_agreement,
            "base_rollouts": base_rollouts,
            "no_goal_view_probe": view_probe,
        },
        "anchors": anchors,
        "arms": arms,
        "promotion_gate": gate,
        "paired_across_inits": across_inits,
        "learning_cost": learning_cost,
        "budget": budget_record,
        "phases": phase_rows,
        "conclusion": conclusion,
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                   encoding="utf-8")
    if not args.quiet:
        print(json.dumps({"out": str(out), "verdict": verdict,
                          "decisions_used": budget.used,
                          "guard_exhausted": budget.exhausted,
                          "anchors_all_matched": anchors["all_matched"],
                          "wall_clock_seconds": round(budget_record["wall_clock_seconds"], 2)},
                         ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
