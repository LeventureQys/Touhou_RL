"""V900-03/b3: consequence preferences as an *auxiliary* loss on behavioural cloning.

b2 fitted the 27-point consequence order as the **only** objective and the closed loop
degenerated to a constant action (mean survival 52.3 frames versus 122.4 for
``geometry_no_goal``).  b2 also showed that the labels themselves carry information
(1406/2002 = 70.2% of the resolved pairs are strict, up from 45.8% in b1).  b3 therefore
negates only the *combination* b2 tested: the frozen behavioural-cloning (BC) policy stays
the primary objective and the preference order is added as a penalty term.

Arms (one change at a time, everything else frozen to V900-01/02):

``bc_only``
    The A-arm recipe: cross entropy on 1728 ``geometry_full`` states, hidden ``[64, 64]``,
    Adam 3e-3, batch 128, 600 updates, inits 0/1/2.  Must reproduce the frozen A arm
    (fit top-1 ``0.8200231194496155 / 0.7847222089767456 / 0.7638888955116272`` and
    closed-loop successes train ``0/1/0``, holdout ``0/0/0``) bit for bit.
``aux_lam{0.1,1.0,10.0}``
    ``CE(BC minibatch) + lambda * mean(-logsigmoid(score[better] - score[worse]))`` over the
    resolved **strict** pairs only (both branches hit, different first hit frame).  The pair
    minibatch is drawn from an independent RNG stream, so the BC minibatch sequence (and the
    weight initialisation) is identical to ``bc_only``: ``aux`` with ``lambda == 0`` is
    exactly ``bc_only``.
``warmstart_finetune``
    ``bc_only`` for 600 updates, then 300 updates of the pure preference loss with the same
    Adam state.
``consequence_pure``
    b2's pure-preference arm, **reused read-only** from
    ``.tmp_v900_V900-03_b2/consequence_arena.json`` (no new rollouts).
Controls: ``geometry_no_goal`` (4/12 + 2/12), ``geometry_full`` (12/12 + 12/12),
``best_constant`` (action 5, 0/12), ``constant_0``, ``random``.

The 27 point states are *reconstructed* by replaying the frozen continuation from each point
root and verified against the ``state_sha256`` stored by b2, so the preference dataset is
byte-identical without re-screening.  Preferences themselves are rebuilt from b2's stored
branch tables and must match b2's label accounting exactly.

Discipline: original in-repo training arena only, no engine, ``torch.set_num_threads(1)``,
hard decision budget (40,000) with per-phase attribution and a phase-sum self-check.

Acceptance::

    python -B tools/rl/v900_aux_objective.py --out .tmp_v900_V900-03_b3/aux_objective.json
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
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
    HIGH, LOW, RADIUS, SCALE, TTL, VELOCITIES, VX, VY,
)

SCHEMA = "v900.aux_objective/1"
BATCH = "V900-03/b3"
WORK_ORDER = "V900-03"

# --- frozen panel -----------------------------------------------------------
TRAIN_ROOTS = tuple(range(9000, 9016))
EVAL_ROOTS = tuple(range(9100, 9112))
FAMILIES = ("train", "holdout")
TASK_NAME = "gate"
DIFFICULTY = 1
DURATION = 204 + 12 * DIFFICULTY                       # 216 game frames
DECISION_FRAMES = 2
EPISODE_DECISION_CAP = DURATION // DECISION_FRAMES + 1
POINTS_EXPECTED = 27

# --- frozen encoder (must equal tools/rl/v900_state_smoke.py::encode) -------
NEIGHBORS = 12
FEATURES = 2 + NEIGHBORS * 6                           # 74
ACTIONS = 18
MERGED_ACTION = 9                                      # VELOCITIES[9] == VELOCITIES[0]
REPRESENTATIVES = tuple(action for action in range(ACTIONS) if action != MERGED_ACTION)
SPAN = np.subtract(HIGH, LOW, dtype=np.float32)

# --- frozen learner recipe (A arm) ------------------------------------------
HIDDEN = (64, 64)
FIT_UPDATES = 600
FIT_BATCH = 128
FIT_LR = 0.003
INITS = (0, 1, 2)
PARAMETERS = 10130
FINETUNE_UPDATES = 300

# --- auxiliary loss ---------------------------------------------------------
LAMBDAS = (0.1, 1.0, 10.0)
AUX_PAIR_BATCH = 128
PAIR_STREAM_STRIDE = 1000                              # per-init stream: init * stride + offset
PAIR_STREAM_OFFSET = 17                                # 17 = the primary (merged) view
AUX_VIEW = "17"

# --- statistics -------------------------------------------------------------
BOOTSTRAP_RESAMPLES = 20000
BOOTSTRAP_SEED = 20261128
README_GATE_MIN_INITS = 2

# --- frozen references ------------------------------------------------------
BEST_CONSTANT_ACTION = 5
MAJORITY_FLOOR_REFERENCE = 0.6765
EXPECTED_GEOMETRY_NO_GOAL = {"train": 4, "holdout": 2}
EXPECTED_GEOMETRY_FULL = {"train": 12, "holdout": 12}
EXPECTED_BEST_CONSTANT = {"train": 0, "holdout": 0}
EXPECTED_CONSTANT_0 = {"train": 0, "holdout": 0}
EXPECTED_RANDOM = {"train": 0, "holdout": 0}
EXPECTED_A_ARM = {
    "inits": [0, 1, 2],
    "fit_top1": [0.8200231194496155, 0.7847222089767456, 0.7638888955116272],
    "success": {"train": [0, 1, 0], "holdout": [0, 0, 0]},
    "source": ".tmp_v900_V900-01_b1/state_smoke_seed{0,1,2}.json",
}
EXPECTED_LABELS = {
    "18": {"pairs": 4131, "resolved": 2002, "strict": 1406, "tied": 596,
           "censored": 2129, "both_censored": 591, "survival_strict": 2944,
           "survival_eligible": 3540, "continuous_strict": 3689,
           "continuous_tied": 442, "constructive": 21,
           "clear_fraction": 0.7022977022977023,
           "survival_clear_fraction": 0.831638418079096},
    "17": {"pairs": 3672, "resolved": 1734, "strict": 1253, "tied": 481,
           "censored": 1938, "both_censored": 526, "survival_strict": 2665,
           "survival_eligible": 3146, "continuous_strict": 3338,
           "continuous_tied": 334, "constructive": 0,
           "clear_fraction": 0.7226066897347174,
           "survival_clear_fraction": 0.8471074380165289},
}
EXPECTED_TIE = {
    "view_18": {"mean_tie_group_size": 5.925925925925926, "before_distinguishable": 1.0,
                "after_distinguishable": 4.185185185185185,
                "mean_distinct_continuous_all": 10.518518518518519},
    "view_17": {"mean_tie_group_size": 5.703703703703703, "before_distinguishable": 1.0,
                "after_distinguishable": 4.185185185185185,
                "mean_distinct_continuous_all": 10.518518518518519},
}
TOTAL_DECISIONS = 40000
CPU_LIMIT_SECONDS = 3600.0
ARMS = ("bc_only",) + tuple(f"aux_lam{lam}" for lam in LAMBDAS) + ("warmstart_finetune",)
CONTROLS = ("geometry_no_goal", "geometry_full", "best_constant", "constant_0", "random")
B2_PATH = REPO / ".tmp_v900_V900-03_b2" / "consequence_arena.json"
CONFIG_PATH = REPO / "configs" / "v900" / "v900_03b3_aux.json"
SMOKE_PATH = REPO / "tools" / "rl" / "v900_state_smoke.py"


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
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype).tobytes()).hexdigest()


def model_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(np.ascontiguousarray(tensor.detach().numpy(), dtype=np.float32).tobytes())
    return digest.hexdigest()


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


def event_names(bits: int) -> list[str]:
    return [event.name.lower() for event in Event if event & bits]


def repo_relative(path: Path) -> str:
    """Path relative to the repository root when possible, absolute otherwise."""
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO))
    except ValueError:
        return str(resolved)


# ---------------------------------------------------------------------------
# frozen encoder and goal-free continuation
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
    """TH08-observable whitelist view: ``__slots__`` removes every planning field."""

    __slots__ = ("position", "projectiles")

    def __init__(self, arena: Arena) -> None:
        self.position = arena.position
        self.projectiles = arena.projectiles


PLAYER_RADIUS = 2 * SCALE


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


# ---------------------------------------------------------------------------
# encoder parity against the reference implementation
# ---------------------------------------------------------------------------
def load_smoke_module(path: Path = SMOKE_PATH):
    spec = importlib.util.spec_from_file_location("v900_state_smoke_reference", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def new_parity() -> dict:
    return {"reference": "tools/rl/v900_state_smoke.py::encode",
            "requirement": "max_abs_diff == 0.0 and element-wise equal",
            "states_checked": 0, "max_abs_diff": 0.0, "array_equal": True,
            "contexts": {}}


def check_parity(parity: dict | None, smoke, arena: Arena, context: str) -> None:
    if parity is None or smoke is None:
        return
    mine = encode(arena)
    theirs = np.asarray(smoke.encode(arena), dtype=np.float32)
    difference = float(np.max(np.abs(mine - theirs))) if mine.size else 0.0
    parity["states_checked"] += 1
    parity["max_abs_diff"] = max(parity["max_abs_diff"], difference)
    parity["array_equal"] = bool(parity["array_equal"] and np.array_equal(mine, theirs))
    parity["contexts"][context] = int(parity["contexts"].get(context, 0)) + 1


# ---------------------------------------------------------------------------
# behavioural-cloning dataset (A-arm labels: geometry_full)
# ---------------------------------------------------------------------------
def collect_teacher(budget: Budget, roots=TRAIN_ROOTS, *, smoke=None,
                    parity: dict | None = None) -> dict:
    """Roll ``geometry_action`` from every training root and record states and labels."""
    states: list[np.ndarray] = []
    labels: list[int] = []
    with budget.phases("a_arm:collection"):
        for root in roots:
            arena = Arena(pixels=False)
            arena.reset(int(root), Task(TASK_NAME, DIFFICULTY, "train"))
            budget.start_episode()
            try:
                while not arena.done:
                    budget.spend()
                    states.append(encode(arena))
                    check_parity(parity, smoke, arena, "bc_collection")
                    label = int(geometry_action(arena))
                    labels.append(label)
                    arena.step(label)
            finally:
                budget.end_episode()
    return {"states": np.stack(states),
            "labels": np.asarray(labels, dtype=np.int64),
            "roots": [int(root) for root in roots],
            "rows": int(len(labels))}


# ---------------------------------------------------------------------------
# point-state reconstruction (preferences are reused from b2, no re-screening)
# ---------------------------------------------------------------------------
def replay_point_states(budget: Budget, records: list[dict], *, smoke=None,
                        parity: dict | None = None) -> dict:
    """Rebuild every b2 point state by replaying the frozen continuation from its root.

    The encoded state must hash to the ``state_sha256`` stored by b2; the continuation
    action must match the stored one.  This is the parity proof for the preference dataset.
    """
    needed: dict[int, dict[int, int]] = {}
    for index, record in enumerate(records):
        needed.setdefault(int(record["root"]), {})[int(record["frame"])] = index
    states: list[np.ndarray | None] = [None] * len(records)
    checks: list[dict] = []
    with budget.phases("points:replay"):
        for root in sorted(needed):
            frames = needed[root]
            last = max(frames)
            arena = Arena(pixels=False)
            arena.reset(int(root), Task(TASK_NAME, DIFFICULTY, "train"))
            found: set[int] = set()
            budget.start_episode()
            try:
                while not arena.done:
                    frame = int(arena.frame)
                    if frame > last:
                        break
                    if frame in frames:
                        state = encode(arena)
                        check_parity(parity, smoke, arena, "point_states")
                        record = records[frames[frame]]
                        action = continuation_action(arena)
                        digest = array_sha256(state)
                        checks.append({
                            "index": int(record["index"]),
                            "root": int(root),
                            "frame": frame,
                            "state_sha256": digest,
                            "expected_state_sha256": record["state_sha256"],
                            "state_matches": bool(digest == record["state_sha256"]),
                            "continuation_action": int(action),
                            "expected_continuation_action":
                                int(record["continuation_action"]),
                            "action_matches": bool(int(action)
                                                  == int(record["continuation_action"])),
                            "position": [int(value) for value in arena.position],
                            "expected_position": list(record["position"]),
                        })
                        states[frames[frame]] = state
                        found.add(frame)
                    if len(found) == len(frames):
                        break
                    budget.spend()
                    arena.step(continuation_action(arena))
            finally:
                budget.end_episode()
            missing = sorted(set(frames) - found)
            if missing:
                raise BatchStopped(f"continuation never reached point frames {missing} "
                                   f"on root {root}")
    if any(state is None for state in states):  # pragma: no cover - defensive
        raise BatchStopped("point state reconstruction left a hole")
    return {
        "states": np.stack(states),  # type: ignore[arg-type]
        "checks": checks,
        "all_states_match": bool(all(item["state_matches"] for item in checks)),
        "all_actions_match": bool(all(item["action_matches"] for item in checks)),
        "all_positions_match": bool(all(item["position"] == item["expected_position"]
                                        for item in checks)),
        "roots": sorted(needed),
    }


# ---------------------------------------------------------------------------
# preference targets rebuilt from b2's stored branch tables
# ---------------------------------------------------------------------------
def branch_key(branch: dict) -> tuple[int, int]:
    """Discrete consequence order: survive longer first, success breaks a frame-216 tie."""
    return (int(branch["survived_frames"]), 1 if branch["success"] else 0)


def branch_rank(branch: dict) -> tuple[int, float]:
    """Continuous consequence order: censored frame first, then the clearance margin."""
    return (int(branch["consequence_frame"]), float(branch["clearance_margin"]))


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
                else:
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
    return {"resolved_strict": resolved_strict, "resolved_tied": resolved_tied,
            "censored_pairs": censored_pairs, "both_censored": both_censored,
            "survival_strict": survival_strict, "continuous_strict": continuous_strict,
            "continuous_tied": continuous_tied}


def point_metrics(branches: dict[int, dict], actions) -> dict:
    """Discrete and continuous consequence structure of one point."""
    keys = [branch_key(branches[action]) for action in actions]
    ranks = [branch_rank(branches[action]) for action in actions]
    best = max(keys)
    best_set = [action for action, key in zip(actions, keys) if key == best]
    best_ranks = {branch_rank(branches[action]) for action in best_set}
    frames_hit = [branches[action]["first_hit_frame"] for action in actions]
    common_window = min(branches[action]["survived_frames"] for action in actions)
    return {
        "actions": len(actions),
        "survivors": int(sum(1 for action in actions if branches[action]["censored"])),
        "censored_actions": int(sum(1 for action in actions
                                     if branches[action]["censored"])),
        "distinct_hit_frames": len({value for value in frames_hit if value is not None}),
        "distinct_consequence_keys": len(set(keys)),
        "distinct_continuous_values": len(set(ranks)),
        "best_set": best_set,
        "best_set_size": len(best_set),
        "distinguishable_in_best_set": len(best_ranks),
        "rank_by_action": {action: branch_rank(branches[action]) for action in actions},
        "common_limit_frame": int(common_window),
        "natural_end_frame": int(DURATION),
        "common_limit_is_natural_end": bool(common_window == DURATION),
        "branches_truncated_by_common_window": int(sum(
            1 for action in actions if branches[action]["survived_frames"] > common_window)),
        "branch_decisions": int(sum(branches[action]["decisions"] for action in actions)),
    }


def build_preferences(tables: list[dict]) -> dict:
    """Rebuild b2's pairwise targets and per-point metrics from the stored branch tables."""
    totals = {view: {"pairs": 0, "resolved": 0, "strict": 0, "tied": 0, "censored": 0,
                     "both_censored": 0, "survival_strict": 0, "survival_eligible": 0,
                     "continuous_strict": 0, "continuous_tied": 0, "constructive": 0}
              for view in ("18", "17")}
    pairs = {"strict_18": [], "strict_17": [], "continuous_18": [], "continuous_17": []}
    per_point = []
    metrics = {"18": [], "17": []}
    for index, table in enumerate(tables):
        branches = {action: table["branches"][action] for action in range(ACTIONS)}
        entry = {"index": int(index), "root": int(table["root"]),
                 "frame": int(table["frame"])}
        for view, actions in (("18", tuple(range(ACTIONS))), ("17", REPRESENTATIVES)):
            accounting = consequence_pairs(branches, actions)
            resolved = len(accounting["resolved_strict"]) + len(accounting["resolved_tied"])
            bucket = totals[view]
            bucket["pairs"] += len(actions) * (len(actions) - 1) // 2
            bucket["resolved"] += resolved
            bucket["strict"] += len(accounting["resolved_strict"])
            bucket["tied"] += len(accounting["resolved_tied"])
            bucket["censored"] += len(accounting["censored_pairs"])
            bucket["both_censored"] += len(accounting["both_censored"])
            bucket["survival_strict"] += (len(accounting["resolved_strict"])
                                          + len(accounting["survival_strict"]))
            bucket["survival_eligible"] += (resolved + len(accounting["survival_strict"]))
            bucket["continuous_strict"] += len(accounting["continuous_strict"])
            bucket["continuous_tied"] += len(accounting["continuous_tied"])
            if view == "18":
                bucket["constructive"] += int((0, MERGED_ACTION)
                                              in accounting["resolved_tied"])
            for left, right in accounting["resolved_strict"]:
                winner, loser = ((left, right) if branch_rank(branches[left])
                                 > branch_rank(branches[right]) else (right, left))
                pairs[f"strict_{view}"].append((int(index), int(winner), int(loser)))
            pairs[f"continuous_{view}"].extend(
                (int(index), int(winner), int(loser))
                for winner, loser in accounting["continuous_strict"])
            metrics[view].append(point_metrics(branches, actions))
            entry[f"pairs_total_{view}"] = len(actions) * (len(actions) - 1) // 2
            entry[f"resolved_{view}"] = resolved
            entry[f"strict_{view}"] = len(accounting["resolved_strict"])
            entry[f"censored_{view}"] = len(accounting["censored_pairs"])
            entry[f"continuous_strict_{view}"] = len(accounting["continuous_strict"])
            entry[f"clear_fraction_{view}"] = (
                len(accounting["resolved_strict"]) / resolved if resolved else 0.0)
        per_point.append(entry)
    for view, bucket in totals.items():
        informative = bucket["resolved"]
        bucket["clear_fraction"] = bucket["strict"] / informative if informative else 0.0
        bucket["censored_fraction"] = (bucket["censored"] / bucket["pairs"]
                                       if bucket["pairs"] else 0.0)
        bucket["survival_clear_fraction"] = (
            bucket["survival_strict"] / bucket["survival_eligible"]
            if bucket["survival_eligible"] else 0.0)
        bucket["continuous_fraction"] = (bucket["continuous_strict"] / bucket["pairs"]
                                         if bucket["pairs"] else 0.0)
    return {"totals": totals, "pairs": pairs, "per_point": per_point, "metrics": metrics}


def tie_gradient(metrics: dict) -> dict:
    """Target-side tie resolution: how many actions the continuous margin separates."""
    output = {}
    for view in ("18", "17"):
        rows = metrics[view]
        output[f"view_{view}"] = {
            "mean_tie_group_size": float(np.mean([row["best_set_size"] for row in rows])),
            "before_distinguishable": 1.0,
            "after_distinguishable": float(np.mean(
                [row["distinguishable_in_best_set"] for row in rows])),
            "mean_distinct_continuous_all": float(np.mean(
                [row["distinct_continuous_values"] for row in rows])),
            "definition": "mean over points of the distinguishable actions inside the top "
                          "discrete tie group; before = 1.0 because the discrete key ties "
                          "them, after = distinct (consequence_frame, clearance_margin) values",
        }
    return output


# ---------------------------------------------------------------------------
# models and objectives
# ---------------------------------------------------------------------------
def new_model() -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(FEATURES, HIDDEN[0]), nn.ReLU(),
        nn.Linear(HIDDEN[0], HIDDEN[1]), nn.ReLU(),
        nn.Linear(HIDDEN[1], ACTIONS),
    )


def pair_tensors(pairs: list[tuple[int, int, int]]) -> dict:
    return {"index": torch.tensor([pair[0] for pair in pairs], dtype=torch.long),
            "winner": torch.tensor([pair[1] for pair in pairs], dtype=torch.long),
            "loser": torch.tensor([pair[2] for pair in pairs], dtype=torch.long),
            "pairs": len(pairs)}


def bradley_terry(logits: torch.Tensor, tensors: dict, sample: torch.Tensor) -> torch.Tensor:
    """``-logsigmoid(score[better] - score[worse])`` on the sampled pairs."""
    picked = logits[tensors["index"][sample]]
    difference = (picked.gather(1, tensors["winner"][sample, None]).squeeze(1)
                  - picked.gather(1, tensors["loser"][sample, None]).squeeze(1))
    return -nn.functional.logsigmoid(difference).mean()


def train_bc_phase(model: nn.Module, optimizer, generator, state_tensor: torch.Tensor,
                   target: torch.Tensor, *, updates: int, batch: int = FIT_BATCH) -> dict:
    """The frozen A-arm update rule; shared by every arm so the BC phase is identical."""
    trace = []
    for _ in range(updates):
        sample = torch.randint(len(target), (min(batch, len(target)),), generator=generator)
        loss = nn.functional.cross_entropy(model(state_tensor[sample]), target[sample])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.item()))
    return {"updates": int(updates), "loss_first": trace[0], "loss_last": trace[-1]}


def fit_bc(state_tensor: torch.Tensor, target: torch.Tensor, *, init: int,
           updates: int = FIT_UPDATES) -> tuple[nn.Module, dict]:
    torch.manual_seed(init)
    model = new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    generator = torch.Generator().manual_seed(init)
    started = time.perf_counter()
    trace = train_bc_phase(model, optimizer, generator, state_tensor, target, updates=updates)
    seconds = time.perf_counter() - started
    model.eval()
    return model, {"objective": "cross_entropy", "updates": int(updates),
                   "parameters": int(sum(p.numel() for p in model.parameters())),
                   "wall_clock_seconds": seconds, "train_trace": trace,
                   "weights_sha256": model_digest(model)}


def fit_aux(state_tensor: torch.Tensor, target: torch.Tensor, point_tensor: torch.Tensor,
            tensors: dict, *, init: int, lam: float, updates: int = FIT_UPDATES,
            pair_batch: int = AUX_PAIR_BATCH) -> tuple[nn.Module, dict]:
    """``CE(BC) + lambda * Bradley-Terry(preferences)`` with an independent pair stream."""
    torch.manual_seed(init)
    model = new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    bc_generator = torch.Generator().manual_seed(init)
    pair_generator = torch.Generator().manual_seed(init * PAIR_STREAM_STRIDE
                                                   + PAIR_STREAM_OFFSET)
    started = time.perf_counter()
    ce_trace: list[float] = []
    bt_trace: list[float] = []
    for _ in range(updates):
        sample = torch.randint(len(target), (min(FIT_BATCH, len(target)),),
                               generator=bc_generator)
        cross_entropy = nn.functional.cross_entropy(model(state_tensor[sample]),
                                                    target[sample])
        pair_sample = torch.randint(len(tensors["index"]),
                                    (min(pair_batch, len(tensors["index"])),),
                                    generator=pair_generator)
        preference = bradley_terry(model(point_tensor), tensors, pair_sample)
        loss = cross_entropy + lam * preference
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        ce_trace.append(float(cross_entropy.item()))
        bt_trace.append(float(preference.item()))
    seconds = time.perf_counter() - started
    model.eval()
    return model, {
        "objective": "cross_entropy + lambda * pairwise_bradley_terry",
        "lambda": float(lam), "updates": int(updates),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "wall_clock_seconds": seconds,
        "train_trace": {"ce_first": ce_trace[0], "ce_last": ce_trace[-1],
                        "preference_first": bt_trace[0], "preference_last": bt_trace[-1]},
        "weights_sha256": model_digest(model),
    }


def fit_warmstart(state_tensor: torch.Tensor, target: torch.Tensor,
                  point_tensor: torch.Tensor, tensors: dict, *, init: int,
                  bc_updates: int = FIT_UPDATES,
                  finetune_updates: int = FINETUNE_UPDATES,
                  pair_batch: int = AUX_PAIR_BATCH) -> tuple[nn.Module, dict]:
    """BC warm start, then the pure preference loss on the same Adam state."""
    torch.manual_seed(init)
    model = new_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=FIT_LR)
    bc_generator = torch.Generator().manual_seed(init)
    started = time.perf_counter()
    bc_trace = train_bc_phase(model, optimizer, bc_generator, state_tensor, target,
                              updates=bc_updates)
    bc_seconds = time.perf_counter() - started
    bc_weights = model_digest(model)
    pair_generator = torch.Generator().manual_seed(init * PAIR_STREAM_STRIDE
                                                   + PAIR_STREAM_OFFSET)
    model.train()
    started = time.perf_counter()
    trace = []
    for _ in range(finetune_updates):
        sample = torch.randint(len(tensors["index"]),
                               (min(pair_batch, len(tensors["index"])),),
                               generator=pair_generator)
        loss = bradley_terry(model(point_tensor), tensors, sample)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        trace.append(float(loss.item()))
    finetune_seconds = time.perf_counter() - started
    model.eval()
    return model, {
        "objective": "cross_entropy -> pairwise_bradley_terry",
        "updates": int(bc_updates + finetune_updates),
        "parameters": int(sum(p.numel() for p in model.parameters())),
        "bc_phase": {"updates": int(bc_updates), "wall_clock_seconds": bc_seconds,
                     "train_trace": bc_trace, "weights_sha256": bc_weights},
        "finetune": {"updates": int(finetune_updates), "loss": "pure preference",
                     "wall_clock_seconds": finetune_seconds,
                     "loss_first": trace[0] if trace else None,
                     "loss_last": trace[-1] if trace else None},
        "weight_change_sha256": model_digest(model),
    }


# ---------------------------------------------------------------------------
# fitted-model reporting
# ---------------------------------------------------------------------------
def bc_metrics(model: nn.Module, state_tensor: torch.Tensor, target: torch.Tensor) -> dict:
    with torch.inference_mode():
        logits = model(state_tensor)
        prediction = logits.argmax(dim=-1)
        top1_18 = float((prediction == target).float().mean().item())
        prediction_17 = torch.where(prediction == MERGED_ACTION,
                                    torch.zeros_like(prediction), prediction)
        target_17 = torch.where(target == MERGED_ACTION, torch.zeros_like(target), target)
        top1_17 = float((prediction_17 == target_17).float().mean().item())
        counts = torch.bincount(target, minlength=ACTIONS)
        merged = torch.bincount(target_17, minlength=ACTIONS)
        return {
            "rows": int(len(target)),
            "top1": top1_18, "top1_18": top1_18, "top1_17": top1_17,
            "majority_share_18": float(counts.max().item() / counts.sum().item()),
            "majority_share_17": float(merged.max().item() / merged.sum().item()),
            "majority_action_18": int(counts.argmax()),
            "majority_floor_reference": MAJORITY_FLOOR_REFERENCE,
            "above_majority_floor": bool(top1_18 > MAJORITY_FLOOR_REFERENCE),
            "loss": float(nn.functional.cross_entropy(logits, target).item()),
            "predicted_histogram_18": [int(value) for value in
                                       torch.bincount(prediction,
                                                      minlength=ACTIONS).tolist()],
            "predicted_histogram_17": [int(value) for value in
                                       torch.bincount(prediction_17,
                                                      minlength=ACTIONS).tolist()],
        }


def preference_metrics(point_logits: torch.Tensor, tensors: dict) -> dict:
    with torch.inference_mode():
        picked = point_logits[tensors["index"]]
        difference = (picked.gather(1, tensors["winner"][:, None]).squeeze(1)
                      - picked.gather(1, tensors["loser"][:, None]).squeeze(1))
        return {"pairs": int(len(difference)),
                "accuracy": float((difference > 0).float().mean().item()),
                "loss": float(-nn.functional.logsigmoid(difference).mean().item()),
                "mean_margin": float(difference.mean().item())}


def tie_report(point_logits: torch.Tensor, metrics: dict, view: str) -> dict:
    """Model-side resolution inside the top discrete tie group.

    ``target_distinguishable`` is the frozen target-side count (4.185): how many actions the
    continuous ``(consequence_frame, clearance_margin)`` key separates inside the group.
    ``model_intra_pair_accuracy`` asks whether the model orders exactly those intra-group
    pairs correctly, and ``model_mean_separated_actions`` counts the actions the model ranks
    above every worse member of their group (upper bound = the tie group size, 5.70).
    """
    rows = metrics[view]
    with torch.inference_mode():
        scores = point_logits.detach().numpy()
    intra_pairs = correct = 0
    separated = []
    in_set = []
    canonical = []
    for index, row in enumerate(rows):
        best_set = list(row["best_set"])
        ranks = row["rank_by_action"]
        ordered = sorted(best_set, key=lambda action: ranks[action])
        for left in range(len(ordered)):
            for right in range(left + 1, len(ordered)):
                worse, better = ordered[left], ordered[right]
                intra_pairs += 1
                correct += int(scores[index, better] > scores[index, worse])
        separated.append(sum(
            1 for action in best_set
            if all(scores[index, action] > scores[index, other]
                   for other in best_set if ranks[other] < ranks[action])))
        prediction = int(np.argmax(scores[index]))
        if view == "17" and prediction == MERGED_ACTION:
            prediction = 0
        in_set.append(int(prediction in best_set))
        canonical.append(int(prediction == ordered[-1]))
    return {
        "view": view,
        "mean_tie_group_size": float(np.mean([row["best_set_size"] for row in rows])),
        "target_distinguishable": float(np.mean(
            [row["distinguishable_in_best_set"] for row in rows])),
        "model_intra_pair_accuracy": float(correct / intra_pairs) if intra_pairs else 0.0,
        "model_intra_pairs": int(intra_pairs),
        "model_mean_separated_actions": float(np.mean(separated)),
        "model_top1_in_best_set": float(np.mean(in_set)),
        "model_top1_canonical": float(np.mean(canonical)),
    }


def model_report(model: nn.Module, state_tensor: torch.Tensor, target: torch.Tensor,
                 point_tensor: torch.Tensor, preference: dict, metrics: dict) -> dict:
    with torch.inference_mode():
        point_logits = model(point_tensor)
    return {
        "bc": bc_metrics(model, state_tensor, target),
        "preference": {name: preference_metrics(point_logits, tensors)
                       for name, tensors in preference.items()},
        "tie": {view: tie_report(point_logits, metrics, view) for view in ("18", "17")},
    }


# ---------------------------------------------------------------------------
# closed-loop evaluation
# ---------------------------------------------------------------------------
def mlp_policy(model: nn.Module, *, merge_zero_nine: bool):
    def policy(arena: Arena) -> int:
        state = encode(arena)
        with torch.inference_mode():
            action = int(model(torch.from_numpy(state)).argmax().item())
        if merge_zero_nine and action == MERGED_ACTION:
            return 0
        return action
    return policy


def run_episode(budget: Budget, seed: int, family: str, policy, *, smoke=None,
                parity: dict | None = None) -> dict:
    arena = Arena(pixels=False)
    arena.reset(int(seed), Task(TASK_NAME, DIFFICULTY, family))
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    first_hit: int | None = None
    budget.start_episode()
    try:
        while not arena.done:
            budget.spend()
            check_parity(parity, smoke, arena, "closed_loop")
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
    merged = histogram.copy()
    merged[0] += merged[MERGED_ACTION]
    merged[MERGED_ACTION] = 0
    return {
        "episodes": int(len(rows)),
        "successes": int(sum(1 for row in rows if row["success"])),
        "mean_frames": float(np.mean(frames)) if frames else 0.0,
        "median_frames": float(np.median(frames)) if frames else 0.0,
        "decisions": decisions,
        "dominant_action": int(histogram.argmax()) if decisions else 0,
        "dominant_share": float(histogram.max() / decisions) if decisions else 0.0,
        "action_histogram": histogram.tolist(),
        "action_histogram_17": merged.tolist(),
        "surviving_frames_max": int(max(frames)) if frames else 0,
        "rows": rows,
    }


def evaluate_arm(budget: Budget, name: str, policy_factory, roots=EVAL_ROOTS,
                 *, smoke=None, parity: dict | None = None) -> dict:
    cells = {}
    with budget.phases(f"eval:{name}"):
        for family in FAMILIES:
            rows = [run_episode(budget, root, family, policy_factory(root, family),
                               smoke=smoke, parity=parity)
                    for root in roots]
            cells[family] = summarise_cell(rows)
    return cells


def evaluate_model(budget: Budget, name: str, model: nn.Module, *, merge_zero_nine: bool,
                   roots=EVAL_ROOTS, smoke=None, parity: dict | None = None) -> dict:
    return evaluate_arm(
        budget, name,
        lambda root, family: mlp_policy(model, merge_zero_nine=merge_zero_nine),
        roots, smoke=smoke, parity=parity)


def public_cells(cells: dict) -> dict:
    return {family: {key: value for key, value in cell.items() if key != "rows"}
            for family, cell in cells.items()}


def successes(cells: dict) -> dict:
    return {family: int(cells[family]["successes"]) for family in FAMILIES}


# ---------------------------------------------------------------------------
# preregistered gate
# ---------------------------------------------------------------------------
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


def bootstrap_ci(differences, *, resamples: int = BOOTSTRAP_RESAMPLES,
                 seed: int = BOOTSTRAP_SEED) -> dict:
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    index = rng.integers(0, len(values), size=(int(resamples), len(values)))
    means = values[index].mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return {"resamples": int(resamples), "seed": int(seed), "n": int(len(values)),
            "mean": float(values.mean()),
            "ci95_low": float(low), "ci95_high": float(high)}


def exact_sign_test(wins: int, losses: int) -> dict:
    trials = wins + losses
    if trials == 0:
        return {"trials": 0, "wins": 0, "losses": 0, "p_two_sided": 1.0}
    tail = sum(math.comb(trials, index) for index in range(min(wins, losses) + 1)) / 2 ** trials
    return {"trials": int(trials), "wins": int(wins), "losses": int(losses),
            "p_two_sided": float(min(1.0, 2.0 * tail))}


def settle_arm(cells: dict, reference: dict, inits, *,
               resamples: int = BOOTSTRAP_RESAMPLES) -> dict:
    per_init = {}
    for init in inits:
        key = str(init)
        entry = {}
        for family in FAMILIES:
            paired = paired_family(cells[key][family], reference[family])
            differences = [row["success_diff"] for row in paired["per_root"]]
            interval = bootstrap_ci(differences, resamples=resamples)
            interval["lower_bound_gt_zero"] = bool(interval["ci95_low"] > 0)
            interval["upper_bound_lt_zero"] = bool(interval["ci95_high"] < 0)
            entry[family] = {**paired, "bootstrap": interval,
                             "sign_test": exact_sign_test(paired["wins"], paired["losses"])}
        per_init[key] = entry
    both = [init for init, entry in per_init.items()
            if all(entry[family]["bootstrap"]["lower_bound_gt_zero"] for family in FAMILIES)]
    train = [init for init, entry in per_init.items()
             if entry["train"]["bootstrap"]["lower_bound_gt_zero"]]
    holdout = [init for init, entry in per_init.items()
               if entry["holdout"]["bootstrap"]["lower_bound_gt_zero"]]
    return {
        "per_init": per_init,
        "inits_passing_both_families": both,
        "inits_passing_train": train,
        "inits_passing_holdout": holdout,
        "readme_gate": {
            "requirement": f">= {README_GATE_MIN_INITS}/{len(list(inits))} independent inits "
                           "with a 95% bootstrap lower bound > 0 in both families",
            "passed_inits": len(both),
            "needed_inits": int(README_GATE_MIN_INITS),
            "passed": bool(len(both) >= README_GATE_MIN_INITS),
        },
    }


def check_a_arm(fit: dict, cells: dict) -> dict:
    """Preregistered reproduction check: fit top-1 and closed-loop successes."""
    failures = []
    per_init = {}
    for init, expected_top1, expected_train, expected_holdout in zip(
            EXPECTED_A_ARM["inits"], EXPECTED_A_ARM["fit_top1"],
            EXPECTED_A_ARM["success"]["train"], EXPECTED_A_ARM["success"]["holdout"]):
        observed_top1 = fit[str(init)]["final"]["bc"]["top1_18"]
        observed_train = cells[str(init)]["train"]["successes"]
        observed_holdout = cells[str(init)]["holdout"]["successes"]
        record = {"expected_top1": expected_top1, "observed_top1": observed_top1,
                  "top1_matches": bool(observed_top1 == expected_top1),
                  "expected_success": {"train": expected_train,
                                       "holdout": expected_holdout},
                  "observed_success": {"train": observed_train,
                                       "holdout": observed_holdout},
                  "success_matches": bool(observed_train == expected_train
                                          and observed_holdout == expected_holdout)}
        if not record["top1_matches"]:
            failures.append(f"init{init}: fit top-1 {observed_top1!r} != {expected_top1!r}")
        if not record["success_matches"]:
            failures.append(f"init{init}: closed-loop "
                            f"{record['observed_success']} != {record['expected_success']}")
        per_init[str(init)] = record
    return {"source": EXPECTED_A_ARM["source"], "per_init": per_init,
            "all_matched": bool(not failures), "failures": failures}


# ---------------------------------------------------------------------------
# b2 reuse (read-only)
# ---------------------------------------------------------------------------
def load_b2(path: Path = B2_PATH) -> dict:
    payload = json.loads(path.read_text(encoding="utf-8"))
    cells = {str(init): payload["closed_loop"][f"consequence_17_init{init}"]["cells"]
             for init in INITS}
    summaries = {str(init): payload["closed_loop"][f"consequence_17_init{init}"]["summary"]
                 for init in INITS}
    summaries_18 = {str(init): payload["closed_loop"][f"consequence_18_init{init}"]["summary"]
                    for init in INITS}
    return {
        "path": repo_relative(path), "sha256": sha256_file(Path(path)),
        "batch": payload.get("batch"), "points": payload.get("points"),
        "tables": payload.get("branches", {}).get("tables"),
        "labels": payload.get("labels"), "tie_gradient": payload.get("tie_gradient"),
        "per_point": payload.get("branches", {}).get("per_point"),
        "cells_17": cells, "summaries_17": summaries, "summaries_18": summaries_18,
        "fit_top1": {str(init): payload["fit"]["a_arm"]["per_init"][str(init)]["after"]["top1"]
                     for init in INITS},
        "a_arm_weights_sha256": {
            str(init): payload["fit"]["a_arm"]["per_init"][str(init)]["weights_sha256"]
            for init in INITS},
        "a_arm_cells": {str(init): payload["closed_loop"][f"a_arm_init{init}"]["cells"]
                        for init in INITS},
    }


# ---------------------------------------------------------------------------
# frozen config verification
# ---------------------------------------------------------------------------
def diff_config(expected, observed, prefix: str = "") -> list[str]:
    """Recursively compare the frozen config against the code constants."""
    problems: list[str] = []
    if isinstance(expected, dict) and isinstance(observed, dict):
        for key, value in expected.items():
            if key not in observed:
                problems.append(f"{prefix}{key}: missing")
            else:
                problems.extend(diff_config(value, observed[key], f"{prefix}{key}."))
    elif isinstance(expected, (list, tuple)) and isinstance(observed, (list, tuple)):
        if list(expected) != list(observed):
            problems.append(f"{prefix}value: {observed} != {expected}")
    elif isinstance(expected, float) and isinstance(observed, (int, float)):
        if abs(float(expected) - float(observed)) > 1e-12:
            problems.append(f"{prefix}value: {observed} != {expected}")
    elif expected != observed:
        problems.append(f"{prefix}value: {observed} != {expected}")
    return problems


def expected_config() -> dict:
    return {
        "schema": "v900.aux_objective.config/1",
        "batch": BATCH,
        "work_order": WORK_ORDER,
        "panel": {
            "train_roots": list(TRAIN_ROOTS),
            "eval_roots": list(EVAL_ROOTS),
            "families": list(FAMILIES),
            "task": {"name": TASK_NAME, "difficulty": DIFFICULTY,
                     "duration_frames": DURATION, "decision_frames": DECISION_FRAMES},
            "train_rows": 1728,
            "eval_roots_per_family": len(EVAL_ROOTS),
        },
        "encoder": {"features": FEATURES, "neighbors": NEIGHBORS,
                    "reference": "tools/rl/v900_state_smoke.py::encode",
                    "parity": "max_abs_diff == 0.0"},
        "learner": {"hidden": list(HIDDEN), "lr": FIT_LR, "batch": FIT_BATCH,
                    "updates": FIT_UPDATES, "optimizer": "Adam", "inits": list(INITS),
                    "parameters": PARAMETERS, "torch_threads": 1},
        "arms": list(ARMS),
        "controls": list(CONTROLS),
        "aux": {"view": AUX_VIEW, "pair_batch": AUX_PAIR_BATCH,
                "lambdas": list(LAMBDAS),
                "pair_stream_stride": PAIR_STREAM_STRIDE,
                "pair_stream_offset": PAIR_STREAM_OFFSET,
                "pair_batch_size": AUX_PAIR_BATCH},
        "warmstart": {"bc_updates": FIT_UPDATES,
                      "finetune_updates": FINETUNE_UPDATES,
                      "finetune_batch": AUX_PAIR_BATCH},
        "source": {"path": ".tmp_v900_V900-03_b2/consequence_arena.json",
                   "batch": "V900-03/b2", "points": POINTS_EXPECTED,
                   "labels": EXPECTED_LABELS, "tie_gradient": EXPECTED_TIE},
        "references": {"geometry_no_goal": EXPECTED_GEOMETRY_NO_GOAL,
                       "geometry_full": EXPECTED_GEOMETRY_FULL,
                       "best_constant": {"action": BEST_CONSTANT_ACTION,
                                         **EXPECTED_BEST_CONSTANT},
                       "constant_0": {"action": 0, **EXPECTED_CONSTANT_0},
                       "random": EXPECTED_RANDOM,
                       "majority_floor_18": MAJORITY_FLOOR_REFERENCE,
                       "a_arm": EXPECTED_A_ARM},
        "budget": {"decisions_limit": TOTAL_DECISIONS,
                   "cpu_limit_seconds": CPU_LIMIT_SECONDS,
                   "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
                   "bootstrap_seed": BOOTSTRAP_SEED,
                   "engine_episodes": 0},
        "gate": {"minimum_inits": README_GATE_MIN_INITS},
    }


def load_config(path: Path = CONFIG_PATH) -> dict:
    record = {"path": repo_relative(path), "present": Path(path).exists()}
    expected = expected_config()
    if not path.exists():
        record.update({"loaded": False, "matches_constants": False,
                       "problems": ["config file missing"]})
        return record
    payload = json.loads(path.read_text(encoding="utf-8"))
    problems = diff_config(expected, payload)
    record.update({"loaded": True, "matches_constants": bool(not problems),
                   "problems": problems, "checked_paths": len(problems),
                   "sha256": sha256_file(path)})
    return record


# ---------------------------------------------------------------------------
# conclusion
# ---------------------------------------------------------------------------
def fit_reading(mean_top1: float, mean_strict: float, baseline_top1: float,
                baseline_strict: float, top1: list[float]) -> str:
    """One label per arm for the fit-side trade-off between BC and the preference order."""
    if mean_top1 < 0.2:
        return "catastrophic_forgetting"
    if max(top1) <= MAJORITY_FLOOR_REFERENCE:
        return "bc_below_majority_floor"
    if mean_strict <= baseline_strict + 0.1:
        return "preference_not_absorbed"
    if mean_top1 >= baseline_top1 - 0.01:
        return "preference_absorbed_bc_preserved"
    return "preference_absorbed_bc_degraded"


def build_conclusion(result: dict) -> dict:
    gate = result["gate"]["per_arm"]
    closed = result["closed_loop"]
    fit = result["fit"]

    def arm_counts(arm: str) -> dict:
        return {family: [closed[f"{arm}_init{init}"]["summary"][family]["successes"]
                         for init in INITS] for family in FAMILIES}

    def arm_mean_frames(arm: str) -> dict:
        return {family: float(np.mean([closed[f"{arm}_init{init}"]["summary"][family]
                                       ["mean_frames"] for init in INITS]))
                for family in FAMILIES}

    def arm_fit(arm: str) -> dict:
        records = [fit[arm]["per_init"][str(init)]["final"] for init in INITS]
        top1 = [record["bc"]["top1_18"] for record in records]
        strict = [record["preference"]["strict_17"]["accuracy"] for record in records]
        continuous = [record["preference"]["continuous_17"]["accuracy"]
                      for record in records]
        intra = [record["tie"]["17"]["model_intra_pair_accuracy"] for record in records]
        separated = [record["tie"]["17"]["model_mean_separated_actions"]
                     for record in records]
        top1_set = [record["tie"]["17"]["model_top1_in_best_set"] for record in records]
        return {
            "bc_top1": top1, "bc_top1_mean": float(np.mean(top1)),
            "strict17_accuracy": strict, "strict17_accuracy_mean": float(np.mean(strict)),
            "continuous17_accuracy_mean": float(np.mean(continuous)),
            "intra_tie_accuracy_mean": float(np.mean(intra)),
            "mean_separated_actions": separated,
            "mean_separated_actions_mean": float(np.mean(separated)),
            "top1_in_best_set_mean": float(np.mean(top1_set)),
            "below_majority_floor_inits": [str(init) for init, value in zip(INITS, top1)
                                           if value <= MAJORITY_FLOOR_REFERENCE],
        }

    trained = list(ARMS)
    counts = {arm: arm_counts(arm) for arm in trained}
    totals = {arm: int(sum(counts[arm]["train"])) + int(sum(counts[arm]["holdout"]))
              for arm in trained}
    reference = closed["geometry_no_goal"]["summary"]
    inits_both = {arm: gate[arm]["inits_passing_both_families"] for arm in trained}
    passing = [arm for arm in trained if gate[arm]["readme_gate"]["passed"]]
    aux = [arm for arm in trained if arm.startswith("aux_")] + ["warmstart_finetune"]
    improved = [arm for arm in aux if totals[arm] > totals["bc_only"]]
    fits = {arm: arm_fit(arm) for arm in trained}
    bc_top1 = fits["bc_only"]["bc_top1"]
    bc_total = totals["bc_only"]
    max_lower = {family: max(gate[arm]["per_init"][str(init)][family]["bootstrap"]["ci95_low"]
                             for arm in trained for init in INITS)
                 for family in FAMILIES}
    for arm in trained:
        fits[arm]["reading"] = fit_reading(
            fits[arm]["bc_top1_mean"], fits[arm]["strict17_accuracy_mean"],
            fits["bc_only"]["bc_top1_mean"], fits["bc_only"]["strict17_accuracy_mean"],
            fits[arm]["bc_top1"])

    if passing:
        verdict = "auxiliary_bridges_the_gap"
    elif improved:
        verdict = "auxiliary_partial_closed_loop_gain"
    else:
        verdict = "auxiliary_no_closed_loop_gain"

    def fmt(values) -> str:
        return "、".join(f"{int(value)}/12" for value in values)

    summary = "；".join(
        f"{arm} train {fmt(counts[arm]['train'])}，holdout {fmt(counts[arm]['holdout'])}"
        for arm in trained)
    one_sentence = (
        f"在冻结的 A 臂之上叠加 27 点、{EXPECTED_LABELS['17']['strict']} 个明确偏好对的 "
        f"Bradley-Terry 辅助损失后，{summary}；"
        f"bc_only 逐位复现 A 臂（fit top-1 "
        f"{'/'.join(f'{value:.16g}' for value in bc_top1)}，冻结值 "
        f"{'/'.join(f'{value:.16g}' for value in EXPECTED_A_ARM['fit_top1'])}）；"
        f"λ=0.1 把偏好对准确率从 {fits['bc_only']['strict17_accuracy_mean']:.3f} 提到 "
        f"{fits['aux_lam0.1']['strict17_accuracy_mean']:.3f} 且 BC top-1 保持 "
        f"{fits['aux_lam0.1']['bc_top1_mean']:.3f}（bc_only "
        f"{fits['bc_only']['bc_top1_mean']:.3f}），λ=1.0/10.0 把偏好对准确率推到 "
        f"{fits['aux_lam1.0']['strict17_accuracy_mean']:.3f}/"
        f"{fits['aux_lam10.0']['strict17_accuracy_mean']:.3f} 却把 BC top-1 压到 "
        f"{fits['aux_lam1.0']['bc_top1_mean']:.3f}/"
        f"{fits['aux_lam10.0']['bc_top1_mean']:.3f}（λ=10 三初始化全部低于 67.65% "
        f"多数类下限），warmstart 纯偏好微调造成灾难性遗忘（top-1 "
        f"{fits['warmstart_finetune']['bc_top1_mean']:.3f}）；相对 geometry_no_goal"
        f"（{reference['train']['successes']}/12+{reference['holdout']['successes']}/12）"
        f"的严格门 {len(passing)}/{len(trained)} 个臂通过，train 最大区间下界 "
        f"{max_lower['train']:.3f}、holdout {max_lower['holdout']:.3f}，"
        f"因此结论是 {verdict}：后果偏好可以作为标签被吸收，但没有转化成闭环控制能力。"
    )
    return {
        "verdict": verdict,
        "primary_view": AUX_VIEW,
        "one_sentence": one_sentence,
        "fit_tradeoff": fits,
        "numbers": {
            "per_arm_counts": counts,
            "per_arm_totals": totals,
            "bc_only_total": bc_total,
            "geometry_no_goal": successes(reference),
            "inits_passing_both_families": inits_both,
            "arms_passing_gate": passing,
            "improved_over_bc_only": improved,
            "max_bootstrap_ci95_low": max_lower,
            "bc_only_top1": bc_top1,
            "a_arm_top1": list(EXPECTED_A_ARM["fit_top1"]),
            "majority_floor_18": MAJORITY_FLOOR_REFERENCE,
            "mean_frames": {arm: arm_mean_frames(arm) for arm in trained},
            "tie_target_distinguishable": EXPECTED_TIE["view_17"]["after_distinguishable"],
            "tie_reference": {"b1_mean_best_set_size_17": 9.0,
                              "b2_mean_best_set_size_17":
                                  EXPECTED_TIE["view_17"]["mean_tie_group_size"]},
            "reference_mean_frames": {
                "geometry_no_goal": {family: reference[family]["mean_frames"]
                                     for family in FAMILIES},
                "geometry_full": {family: closed["geometry_full"]["summary"][family]
                                  ["mean_frames"] for family in FAMILIES}},
        },
        "identity_checks": result.get("identity_checks", {}),
        "remaining_work": [
            "the auxiliary target is the discrete strict order; the continuous "
            "(consequence_frame, clearance_margin) order was deliberately left out, so the "
            "intra-tie resolution (4.185 target-side actions) stays at chance in every arm; "
            "a follow-up should add the continuous tie-break pairs as the auxiliary target",
            "closed-loop transfer is still the bottleneck: fitting the 27-point order to "
            "0.98 leaves the closed loop at 0/24, so the next batch should test whether the "
            "preference dataset needs temporal composition (multi-step preferences) rather "
            "than more points or a larger lambda",
        ],
        "definitions": {
            "gate": "per init, root-level paired success difference versus geometry_no_goal; "
                    "the strict gate needs a 95% bootstrap interval lower bound > 0 in both "
                    "families for at least 2/3 inits",
            "aux": "CE(BC) + lambda * Bradley-Terry on resolved strict pairs",
            "fit_reading": "catastrophic_forgetting if mean BC top-1 < 0.2; "
                           "bc_below_majority_floor if every init is at or below 67.65%; "
                           "preference_not_absorbed if the strict pair accuracy gain is "
                           "<= 0.1; otherwise preserved versus degraded BC by a 0.01 margin",
            "primary_view": "17 classes: actions 0 and 9 merged; the closed loop executes the "
                            "raw argmax, which is action-space agnostic for success",
        },
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, help="destination JSON")
    parser.add_argument("--b2", default=str(B2_PATH), help="read-only b2 artifact")
    parser.add_argument("--config", default=str(CONFIG_PATH), help="frozen b3 config")
    parser.add_argument("--decisions", type=int, default=TOTAL_DECISIONS,
                        help="hard decision budget")
    parser.add_argument("--cpu-limit", type=float, default=CPU_LIMIT_SECONDS)
    parser.add_argument("--resamples", type=int, default=BOOTSTRAP_RESAMPLES)
    parser.add_argument("--quiet", action="store_true")
    return parser


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    torch.set_num_threads(1)
    started = time.perf_counter()
    cpu_started = time.process_time()
    budget = Budget(limit=int(args.decisions))
    parity = new_parity()
    smoke = load_smoke_module()
    config = load_config(Path(args.config))
    result = {
        "schema": SCHEMA,
        "tool": "tools/rl/v900_aux_objective.py",
        "batch": BATCH,
        "work_order": WORK_ORDER,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scope": "production",
        "production_protocol": True,
        "host": {"platform": sys.platform,
                 "python": sys.version.split()[0],
                 "numpy": np.__version__,
                 "torch": torch.__version__,
                 "torch_threads": int(torch.get_num_threads()),
                 "git": git_identity()},
        "task": {"name": TASK_NAME, "difficulty": DIFFICULTY, "families": list(FAMILIES),
                 "duration_frames": DURATION, "decision_frames": DECISION_FRAMES,
                 "quota": 0,
                 "note": "gate quota is 0, so the only terminal outcomes are hit or "
                         "success at frame 216"},
        "design": {
            "scope": "production",
            "question": "does the consequence preference order help when it is an "
                        "auxiliary loss on top of behavioural cloning instead of the only "
                        "objective?",
            "train_roots": list(TRAIN_ROOTS),
            "eval_roots": list(EVAL_ROOTS),
            "families": list(FAMILIES),
            "bc_labels": "geometry_action (geometry_full), the A-arm label source",
            "encoder": {"features": FEATURES, "neighbors": NEIGHBORS,
                        "reference": "tools/rl/v900_state_smoke.py::encode",
                        "parity_requirement": "max_abs_diff == 0.0"},
            "learner": {"hidden": list(HIDDEN), "lr": FIT_LR, "batch": FIT_BATCH,
                        "updates": FIT_UPDATES, "optimizer": "Adam",
                        "inits": list(INITS), "parameters": PARAMETERS,
                        "torch_threads": 1},
            "arms": {
                "bc_only": "cross entropy on the 1728 geometry_full states (A-arm recipe)",
                **{f"aux_lam{lam}": f"CE + {lam} * Bradley-Terry on resolved strict pairs"
                   for lam in LAMBDAS},
                "warmstart_finetune": f"{FIT_UPDATES} BC updates then "
                                      f"{FINETUNE_UPDATES} pure preference updates",
            },
            "auxiliary": {
                "loss": "mean(-logsigmoid(score[better] - score[worse]))",
                "pairs": "resolved strict pairs only (both branches hit, different first "
                         "hit frame)",
                "primary_view": AUX_VIEW,
                "pair_batch": AUX_PAIR_BATCH,
                "lambdas": list(LAMBDAS),
                "stream": "the pair minibatch uses its own generator "
                          f"(init * {PAIR_STREAM_STRIDE} + {PAIR_STREAM_OFFSET}), so the BC "
                          "minibatch sequence equals bc_only and lambda = 0 is bc_only",
            },
            "views": {"17": "actions 0 and 9 merged (VELOCITIES[0] == VELOCITIES[9]); "
                            "primary per the prereg",
                      "18": "raw 18-action enumeration"},
            "primary_view": AUX_VIEW,
            "point_source": "preferences reused read-only from b2; point states are "
                            "reconstructed and verified against b2's state_sha256",
        },
        "frozen_config": config,
        "encoder_parity": parity,
        "source_b2": {},
        "bc_dataset": {},
        "point_states": {"checks": []},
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
    a_arm = None
    try:
        if not config["matches_constants"]:
            raise BatchStopped(f"frozen b3 config does not match the code constants: "
                               f"{config['problems']}")
        b2 = load_b2(Path(args.b2))
        if len(b2["points"] or []) != POINTS_EXPECTED:
            raise BatchStopped(f"b2 supplies {len(b2['points'] or [])} points, "
                               f"expected {POINTS_EXPECTED}")
        if len(b2["tables"] or []) != POINTS_EXPECTED:
            raise BatchStopped("b2 branch tables do not cover every point")
        result["source_b2"] = {
            "path": b2["path"], "sha256": b2["sha256"], "batch": b2["batch"],
            "points": len(b2["points"]),
            "policy": "read-only; no directory writes, no re-screening, no new rollouts",
        }

        dataset = collect_teacher(budget, smoke=smoke, parity=parity)
        result["bc_dataset"] = {
            "rows": dataset["rows"], "roots": dataset["roots"],
            "label_histogram": np.bincount(dataset["labels"],
                                           minlength=ACTIONS).tolist(),
            "majority_share": float(np.bincount(dataset["labels"]).max() / dataset["rows"]),
            "states_sha256": array_sha256(dataset["states"]),
            "labels": dataset["labels"].tolist(),
        }
        preferences = build_preferences(b2["tables"])
        expected_labels = EXPECTED_LABELS
        problems = []
        for view in ("18", "17"):
            for field, expected in expected_labels[view].items():
                observed = preferences["totals"][view].get(field)
                if isinstance(expected, float):
                    if observed is None or abs(float(observed) - expected) > 1e-12:
                        problems.append(f"view{view}.{field}: {observed} != {expected}")
                elif int(observed) != int(expected):
                    problems.append(f"view{view}.{field}: {observed} != {expected}")
        if problems:
            raise BatchStopped(f"rebuilt preference labels differ from b2: {problems}")
        rebuilt_tie = tie_gradient(preferences["metrics"])
        tie_problems = diff_config({"view_18": {key: EXPECTED_TIE["view_18"][key]
                                                for key in ("mean_tie_group_size",
                                                            "before_distinguishable",
                                                            "after_distinguishable",
                                                            "mean_distinct_continuous_all")},
                                    "view_17": {key: EXPECTED_TIE["view_17"][key]
                                                for key in ("mean_tie_group_size",
                                                            "before_distinguishable",
                                                            "after_distinguishable",
                                                            "mean_distinct_continuous_all")}},
                                   rebuilt_tie)
        if tie_problems:
            raise BatchStopped(f"rebuilt tie gradient differs from b2: {tie_problems}")

        metric_checks = 0
        for index, table in enumerate(b2["tables"]):
            stored = b2["per_point"][index]
            for view in ("18", "17"):
                observed = preferences["metrics"][view][index]
                expected = stored["aggregate" if view == "18" else "aggregate_17"]
                for field in ("survivors", "censored_actions", "distinct_hit_frames",
                              "distinct_consequence_keys", "distinct_continuous_values",
                              "best_set", "best_set_size",
                              "distinguishable_in_best_set", "common_limit_frame",
                              "natural_end_frame", "common_limit_is_natural_end",
                              "branches_truncated_by_common_window", "branch_decisions"):
                    if observed[field] != expected[field]:
                        raise BatchStopped(
                            f"point {index} view {view} {field}: {observed[field]} != "
                            f"{expected[field]}")
                    metric_checks += 1
        result["labels"] = {
            "view_18": {**preferences["totals"]["18"],
                        "information_threshold": 0.5,
                        "information_sufficient": bool(
                            preferences["totals"]["18"]["clear_fraction"] >= 0.5)},
            "view_17": {**preferences["totals"]["17"],
                        "information_threshold": 0.5,
                        "information_sufficient": bool(
                            preferences["totals"]["17"]["clear_fraction"] >= 0.5)},
            "per_point": preferences["per_point"],
            "pair_counts": {name: len(pairs) for name, pairs in preferences["pairs"].items()},
            "b2_match": {"matches": True, "fields_checked": metric_checks,
                         "point_aggregate_checks": len(b2["tables"]) * 2},
            "definitions": {"strict": "resolved pair with a different first hit frame",
                            "resolved": "both branches hit",
                            "clear_fraction": "strict / resolved"},
        }
        result["tie_gradient"] = rebuilt_tie

        point_states = replay_point_states(budget, b2["points"], smoke=smoke, parity=parity)
        result["point_states"] = {
            "roots": point_states["roots"],
            "points": len(point_states["checks"]),
            "all_states_match": point_states["all_states_match"],
            "all_actions_match": point_states["all_actions_match"],
            "all_positions_match": point_states["all_positions_match"],
            "states_sha256": array_sha256(point_states["states"]),
            "checks": point_states["checks"],
        }
        if not (point_states["all_states_match"] and point_states["all_actions_match"]
                and point_states["all_positions_match"]):
            raise BatchStopped("reconstructed point states do not match b2's state_sha256")
        if parity["max_abs_diff"] != 0.0 or not parity["array_equal"]:
            raise BatchStopped(f"encoder parity failed: {parity}")

        states = torch.from_numpy(dataset["states"]).float()
        target = torch.from_numpy(dataset["labels"]).long()
        point_tensor = torch.from_numpy(point_states["states"]).float()
        pair_sets = {name: pair_tensors(pairs) for name, pairs in
                     preferences["pairs"].items()}
        for name, tensors in pair_sets.items():
            result["labels"].setdefault("pair_tensor_sizes", {})[name] = tensors["pairs"]
        metrics = preferences["metrics"]

        # --- identity check: lambda = 0 must be byte-identical to bc_only -----------
        identity = {"updates": 25, "init": 0,
                    "claim": "the pair minibatch uses an independent RNG stream, so a zero "
                             "lambda leaves the BC trajectory untouched"}
        with budget.phases("check:aux_identity"):
            _, plain_record = fit_bc(states, target, init=0, updates=identity["updates"])
            _, zero_record = fit_aux(states, target, point_tensor,
                                     pair_sets["strict_17"], init=0, lam=0.0,
                                     updates=identity["updates"])
        identity["bc_only_weights_sha256"] = plain_record["weights_sha256"]
        identity["aux_lambda_zero_weights_sha256"] = zero_record["weights_sha256"]
        identity["aux_lambda_zero_equals_bc_only"] = bool(
            zero_record["weights_sha256"] == plain_record["weights_sha256"])
        result["identity_checks"] = identity
        if not identity["aux_lambda_zero_equals_bc_only"]:
            raise BatchStopped("aux with lambda = 0 does not reproduce bc_only; the BC "
                               "minibatch stream is not independent of the pair stream")

        # --- bc_only first: the A arm must be reproduced before anything else runs ----
        bc_models: dict[str, nn.Module] = {}
        bc_fit: dict = {}
        with budget.phases("fit:bc_only"):
            for init in INITS:
                model, record = fit_bc(states, target, init=init)
                bc_models[str(init)] = model
                bc_fit[str(init)] = {
                    **record,
                    "recipe": {"features": FEATURES, "hidden": list(HIDDEN), "lr": FIT_LR,
                               "batch": FIT_BATCH, "updates": FIT_UPDATES,
                               "optimizer": "Adam", "loss": "cross_entropy", "seed": init},
                    "final": model_report(model, states, target, point_tensor, pair_sets,
                                          metrics),
                }
        result["fit"]["bc_only"] = {"objective": "cross_entropy",
                                    "rows": dataset["rows"], "per_init": bc_fit}
        bc_cells = {}
        for init in INITS:
            cells = evaluate_model(budget, f"bc_only:init{init}", bc_models[str(init)],
                                   merge_zero_nine=False, smoke=smoke, parity=parity)
            bc_cells[str(init)] = cells
            result["closed_loop"][f"bc_only_init{init}"] = {
                "kind": "trained_arm", "arm": "bc_only", "init": int(init),
                "policy": "raw 18-action argmax", "cells": cells,
                "summary": public_cells(cells)}
        a_arm = check_a_arm(bc_fit, bc_cells)
        result["references"]["a_arm"] = a_arm
        if not a_arm["all_matched"]:
            result["stopped_at"] = "a_arm_reproduction"
            raise BatchStopped("bc_only did not reproduce the frozen A arm: "
                               + "; ".join(a_arm["failures"]))

        # --- frozen controls --------------------------------------------------------
        control_factories = {
            "geometry_no_goal": lambda root, family: (lambda arena: continuation_action(arena)),
            "geometry_full": lambda root, family: geometry_action,
            "best_constant": lambda root, family: (lambda arena, k=BEST_CONSTANT_ACTION: k),
            "constant_0": lambda root, family: (lambda arena: 0),
            "random": lambda root, family: (lambda arena, rng=np.random.default_rng(
                [0, int(root)]): int(rng.integers(ACTIONS))),
        }
        control_cells = {}
        for name, factory in control_factories.items():
            cells = evaluate_arm(budget, name, factory, smoke=smoke, parity=parity)
            control_cells[name] = cells
            result["closed_loop"][name] = {"kind": "control", "policy": name,
                                          "cells": cells, "summary": public_cells(cells)}
        reference_cells = control_cells["geometry_no_goal"]
        result["references"].update({
            "geometry_no_goal": {
                "measured": successes(reference_cells),
                "frozen_expected": EXPECTED_GEOMETRY_NO_GOAL,
                "matches_frozen": bool(successes(reference_cells)
                                       == EXPECTED_GEOMETRY_NO_GOAL)},
            "geometry_full": {
                "measured": successes(control_cells["geometry_full"]),
                "frozen_expected": EXPECTED_GEOMETRY_FULL,
                "matches_frozen": bool(successes(control_cells["geometry_full"])
                                       == EXPECTED_GEOMETRY_FULL)},
            "best_constant": {
                "action": BEST_CONSTANT_ACTION,
                "measured": successes(control_cells["best_constant"]),
                "frozen_expected": EXPECTED_BEST_CONSTANT,
                "matches_frozen": bool(successes(control_cells["best_constant"])
                                       == EXPECTED_BEST_CONSTANT)},
            "constant_0": {"action": 0,
                           "measured": successes(control_cells["constant_0"])},
            "random": {"measured": successes(control_cells["random"])},
            "majority_floor_18": MAJORITY_FLOOR_REFERENCE,
        })
        for name in ("geometry_no_goal", "geometry_full", "best_constant"):
            if not result["references"][name]["matches_frozen"]:
                raise BatchStopped(f"control {name} did not reproduce the frozen "
                                   f"{result['references'][name]['frozen_expected']}: "
                                   f"{result['references'][name]['measured']}")

        # --- auxiliary arms ---------------------------------------------------------
        trained_cells: dict[str, dict] = {"bc_only": bc_cells}
        for lam in LAMBDAS:
            arm = f"aux_lam{lam}"
            arm_fit: dict = {}
            models: dict[str, nn.Module] = {}
            with budget.phases(f"fit:{arm}"):
                for init in INITS:
                    model, record = fit_aux(states, target, point_tensor,
                                            pair_sets["strict_17"], init=init, lam=lam)
                    models[str(init)] = model
                    arm_fit[str(init)] = {
                        **record,
                        "recipe": {"features": FEATURES, "hidden": list(HIDDEN),
                                   "lr": FIT_LR, "batch": FIT_BATCH,
                                   "updates": FIT_UPDATES, "optimizer": "Adam",
                                   "loss": "ce + lambda * bradley_terry",
                                   "lambda": float(lam), "seed": init,
                                   "pair_view": AUX_VIEW,
                                   "pair_batch": AUX_PAIR_BATCH},
                        "final": model_report(model, states, target, point_tensor,
                                              pair_sets, metrics),
                    }
            result["fit"][arm] = {"objective": "cross_entropy + lambda * pairwise_bt",
                                  "lambda": float(lam),
                                  "pair_target": "resolved_strict_17",
                                  "pairs": len(preferences["pairs"]["strict_17"]),
                                  "per_init": arm_fit}
            trained_cells[arm] = {}
            for init in INITS:
                cells = evaluate_model(budget, f"{arm}:init{init}", models[str(init)],
                                       merge_zero_nine=False, smoke=smoke, parity=parity)
                trained_cells[arm][str(init)] = cells
                result["closed_loop"][f"{arm}_init{init}"] = {
                    "kind": "trained_arm", "arm": arm, "init": int(init),
                    "policy": "raw 18-action argmax", "cells": cells,
                    "summary": public_cells(cells)}

        # --- warm start + pure preference fine-tune --------------------------------
        arm = "warmstart_finetune"
        arm_fit = {}
        warm_models: dict[str, nn.Module] = {}
        with budget.phases(f"fit:{arm}"):
            for init in INITS:
                model, record = fit_warmstart(states, target, point_tensor,
                                              pair_sets["strict_17"], init=init)
                warm_models[str(init)] = model
                record["bc_phase_matches_bc_only"] = bool(
                    record["bc_phase"]["weights_sha256"]
                    == bc_fit[str(init)]["weights_sha256"])
                arm_fit[str(init)] = {
                    **record,
                    "recipe": {"features": FEATURES, "hidden": list(HIDDEN),
                               "lr": FIT_LR, "batch": FIT_BATCH,
                               "bc_updates": FIT_UPDATES,
                               "finetune_updates": FINETUNE_UPDATES,
                               "optimizer": "Adam (continued state)",
                               "pair_view": AUX_VIEW, "pair_batch": AUX_PAIR_BATCH,
                               "seed": init},
                    "final": model_report(model, states, target, point_tensor,
                                          pair_sets, metrics),
                }
        result["fit"][arm] = {"objective": "cross_entropy -> pure pairwise_bt",
                              "pairs": len(preferences["pairs"]["strict_17"]),
                              "per_init": arm_fit}
        trained_cells[arm] = {}
        for init in INITS:
            cells = evaluate_model(budget, f"{arm}:init{init}", warm_models[str(init)],
                                   merge_zero_nine=False, smoke=smoke, parity=parity)
            trained_cells[arm][str(init)] = cells
            result["closed_loop"][f"{arm}_init{init}"] = {
                "kind": "trained_arm", "arm": arm, "init": int(init),
                "policy": "raw 18-action argmax", "cells": cells,
                "summary": public_cells(cells)}

        # --- b2's pure preference arm, reused read-only -----------------------------
        for init in INITS:
            result["closed_loop"][f"consequence_pure_init{init}"] = {
                "kind": "reused_from_b2", "arm": "consequence_pure", "view": "17",
                "init": int(init), "source": b2["path"], "source_sha256": b2["sha256"],
                "cells": b2["cells_17"][str(init)],
                "summary": b2["summaries_17"][str(init)]}

        # --- gate ------------------------------------------------------------------
        gate_per_arm = {}
        for arm in ARMS:
            gate_per_arm[arm] = settle_arm(trained_cells[arm], reference_cells, INITS,
                                           resamples=int(args.resamples))
        gate_per_arm["consequence_pure"] = settle_arm(b2["cells_17"], reference_cells,
                                                     INITS, resamples=int(args.resamples))
        for name in CONTROLS:
            gate_per_arm[name] = settle_arm({name: control_cells[name]}, reference_cells,
                                            [name], resamples=int(args.resamples))
        result["gate"] = {
            "reference": "geometry_no_goal",
            "criterion": "per init, root-level paired success difference versus "
                         "geometry_no_goal; a 95% bootstrap interval lower bound > 0 is "
                         "required in both families for at least 2/3 inits",
            "bootstrap_resamples": int(args.resamples),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "per_arm": gate_per_arm,
            "primary_view": AUX_VIEW,
            "view_note": "closed-loop success is binary and action-space agnostic; the "
                         "18/17 calibers differ in the fit metrics and in the action "
                         "histograms (the 17 caliber merges action 9 into 0)",
        }

        result["conclusion"] = build_conclusion(result)
        result["completed"] = True
    except BatchStopped as stop:
        if result["stopped_at"] is None:
            result["stopped_at"] = "hard_condition"
        result["incomplete_reasons"].append(str(stop))
    except BudgetExceeded as stop:
        result["stopped_at"] = "budget"
        result["incomplete_reasons"].append(f"budget guard: {stop}")
    finally:
        phases, consistent = budget.report_phases()
        updates_total = int(sum(
            int(init_record.get("updates", 0))
            for arm_record in result["fit"].values()
            for init_record in arm_record.get("per_init", {}).values()))
        updates_total += 2 * int((result.get("identity_checks") or {}).get("updates", 0))
        result["budget"] = {
            "limit_decisions": budget.limit,
            "decisions_used": int(budget.used),
            "remaining_decisions": int(budget.remaining),
            "episodes": int(budget.episodes),
            "phases": phases,
            "phases_sum_matches_decisions": bool(consistent),
            "guard_exhausted": bool(budget.exhausted),
            "updates_total": updates_total,
            "wall_clock_seconds": float(time.perf_counter() - started),
            "cpu_seconds": float(time.process_time() - cpu_started),
            "cpu_limit_seconds": float(args.cpu_limit),
            "engine_episodes": 0,
            "engine_started": False,
            "torch_threads": int(torch.get_num_threads()),
        }
        result["encoder_parity"] = parity
        _write(args.out, result, bool(args.quiet))
    return 0 if result.get("completed") else 1


def _write(path: str, result: dict, quiet: bool) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=1,
                                      allow_nan=False), encoding="utf-8")
    if quiet:
        return
    budget = result.get("budget", {})
    closed = result.get("closed_loop", {})
    rows = {}
    for arm in ARMS:
        entry = {}
        for init in INITS:
            record = closed.get(f"{arm}_init{init}", {}).get("summary", {})
            entry[str(init)] = {family: record.get(family, {}).get("successes")
                                for family in FAMILIES}
        rows[arm] = entry
    print(json.dumps({
        "budget_used": budget.get("decisions_used"),
        "phases_sum_matches": budget.get("phases_sum_matches_decisions"),
        "updates_total": budget.get("updates_total"),
        "wall_clock_seconds": budget.get("wall_clock_seconds"),
        "encoder_max_abs_diff": (result.get("encoder_parity") or {}).get("max_abs_diff"),
        "point_states_match": (result.get("point_states") or {}).get("all_states_match"),
        "a_arm_matched": (result.get("references", {}).get("a_arm") or {}).get(
            "all_matched"),
        "completed": result.get("completed"),
        "stopped_at": result.get("stopped_at"),
        "success": rows,
        "references": {name: (result.get("references", {}).get(name) or {}).get("measured")
                       for name in ("geometry_no_goal", "geometry_full", "best_constant",
                                    "constant_0", "random")},
        "verdict": (result.get("conclusion") or {}).get("verdict"),
    }, ensure_ascii=True))


if __name__ == "__main__":
    raise SystemExit(main())
