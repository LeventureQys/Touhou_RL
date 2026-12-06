"""V9.0 LONG-02 batch A -- output window: is the ``window`` failure an information gap?

The ticket asks three things of batch A before any paired training: (1) decompose the failures of
the frozen single-frame ``window`` student into "died before it could output", "survived but under
quota" and "died after reaching quota"; (2) register what the decision-time state actually exposes
and pre-register one obtainable goal field; (3) reproduce the b8 ``window_dagger`` baseline so the
later arms have a frozen parent.

Task: ``window``, difficulty 1.  ``success`` is the arena's own definition -- survive all 216 frames
**and** reach ``quota`` 39 outputs -- so it already means "survived and met the output quota"; the
decomposition splits everything that is not a success.  The teacher is ``geometry_full``
(``geometry_action``, the privileged controller that reads ``goal[frame + 4]``), because reply 09
section 1 measured this task's requirement: the goal-free teacher scores 1/1 and the goal teacher
12/10, the opposite of ``lure``.

The pre-registered student field is the **current-frame** goal offset::

    d0 = (goal_x[frame] - player_x) / SPAN_x
    d1 = (goal_y[frame] - player_y) / SPAN_y
    d2 = 1.0 if open_window[frame] else 0.0

Only index ``frame`` is ever read.  Batch A proves that with a mutation audit: replacing
``goal[frame+1:]``, ``open_window[frame+1:]`` and the whole ``waves`` table must leave the encoded
vector bit-for-bit unchanged.  No arm uses those dims yet -- the paired arms are batch B.

Arena only: zero TH08 episodes, no engine, no game asset, no network, one torch thread.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))

SCHEMA = "v900.long02/1"
CELL_SCHEMA = "v900.long02.cell/1"
VERIFY_SCHEMA = "v900.long02.verify/1"
ROOTS_SCHEMA = "v900.long02.roots/1"
LEDGER_SCHEMA = "v900.long02.ledger/1"
OBSERVE_SCHEMA = "v900.long02.observability/1"
TICKET = "LONG-02"
TOOL = "tools/rl/v900_long02.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B6 = _load("v900_long02_b6", REPO / "tools" / "rl" / "v900_family_matched.py")
DAGGER = B6.DAGGER
CURRICULUM = B6.CURRICULUM
DAGGER.TASK_NAME = "window"  # v900_dagger_arena.run_episode reads this module global

TASK, DIFFICULTY, TRAIN_FAMILY = "window", 1, "train"
FAMILIES = ("train", "holdout")
ACTIONS, CAP, NEIGHBORS = int(DAGGER.ACTIONS), int(DAGGER.EPISODE_DECISION_CAP), int(DAGGER.NEIGHBORS)
FEATURES, GOAL_DIMS = int(DAGGER.FEATURES), 3
WIDE = FEATURES + GOAL_DIMS
SPAN = np.subtract(DAGGER.HIGH, DAGGER.LOW, dtype=np.float64)
LR, BATCH = 0.003, 128
ARMS = ("base74w", "goal_zero", "goal_rel")
KIND = {"base74w": "current", "goal_zero": "zero_padding", "goal_rel": "goal_offset"}
WIDTH = {"base74w": FEATURES, "goal_zero": WIDE, "goal_rel": WIDE}
HIDDEN, UPDATES = (256, 256), 2400
QUICK_UPDATES, QUICK_ROUNDS, QUICK_TRAIN_ROOTS, QUICK_EVAL_ROOTS = 20, 1, 2, 2
ROLLOUT_COUNTS = (6, 6, 6)
REAL_ENGINE_EPISODES = 0
TEACHER_NAME = "geometry_full"
TEACHER = DAGGER.geometry_full
CLASSES = ("success", "survived_under_quota", "died_after_quota", "died_before_quota_zero",
           "died_before_quota_partial")


def plain(value):
    if isinstance(value, dict):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain(item) for item in value]
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, bool) or value is None or isinstance(value, (int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Path):
        return str(value)
    return str(value)


def write_json(path, payload) -> None:
    B6.write_json(Path(path), plain(payload))


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rounded(value, digits: int = 3):
    return None if value is None else round(float(value), digits)


class Log:
    def __init__(self, quiet: bool = False) -> None:
        self.quiet = bool(quiet)
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        self.lines.append(str(message))
        if not self.quiet:
            print(f"[long02] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# config, roots, and the pre-registered goal offset
# ---------------------------------------------------------------------------
def load_config(path):
    config_path = Path(path)
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve()
    raw = config_path.read_bytes()
    config = json.loads(raw.decode("utf-8"))
    config["_path"] = str(config_path.relative_to(REPO).as_posix()) if config_path.is_relative_to(REPO) else str(config_path)
    return config, hashlib.sha256(raw).hexdigest(), config_path


def expand_roots(config: dict) -> dict:
    groups = {}
    for name, value in (config.get("roots") or {}).items():
        first, last = int(value[0]), int(value[1])
        if last < first:
            raise ValueError(f"roots[{name}] has last < first")
        groups[str(name)] = tuple(range(first, last + 1))
    for name in ("train", "holdout_pool", "diag", "dev_a2", "dev_b2"):
        if name not in groups:
            raise ValueError(f"roots.{name} is required by the pre-registration")
    return groups


def roots_inventory(config: dict, config_sha: str) -> dict:
    groups = expand_roots(config)
    prior = set(groups["train"]) | set(groups["diag"]) | set(groups["holdout_pool"])
    checks = {
        "dev_a2_vs_dev_b2_disjoint": not (set(groups["dev_a2"]) & set(groups["dev_b2"])),
        "dev_a2_disjoint_from_prior_uses": not (set(groups["dev_a2"]) & prior),
        "dev_b2_disjoint_from_prior_uses": not (set(groups["dev_b2"]) & prior),
        "train_vs_diag_disjoint": not (set(groups["train"]) & set(groups["diag"])),
        "long01_dev_roots_not_reused": not ((set(groups["dev_a2"]) | set(groups["dev_b2"])) & set(range(9200, 9264))),
        "long02_roots_above_9300": min(tuple(groups["dev_a2"]) + tuple(groups["dev_b2"])) >= 9300,
    }
    for name in ("dev_a2_vs_dev_b2_disjoint", "dev_a2_disjoint_from_prior_uses",
                 "dev_b2_disjoint_from_prior_uses", "long01_dev_roots_not_reused"):
        if not checks[name]:
            raise ValueError(f"root lineage violation: {name} is false")
    evaluation = config.get("evaluation") or {}
    eval_key = str(evaluation.get("roots") or "diag")
    if eval_key not in groups:
        raise ValueError(f"evaluation.roots names the unknown root group {eval_key!r}")
    return {"schema": ROOTS_SCHEMA, "ticket": TICKET, "batch": str(config.get("batch")),
            "task": TASK, "difficulty": DIFFICULTY, "config_path": str(config.get("_path")),
            "config_sha256": config_sha,
            "groups": {name: {"first": int(roots[0]), "last": int(roots[-1]), "count": len(roots),
                              "roots": [int(root) for root in roots]} for name, roots in groups.items()},
            "mutual_exclusion": checks, "mutual_exclusion_all_passed": bool(all(checks.values())),
            "evaluation": {"roots_key": eval_key, "roots": [int(root) for root in groups[eval_key]],
                           "count": len(groups[eval_key]), "families": list(FAMILIES)},
            "generated_utc": utc_now()}


def goal_offset(arena) -> np.ndarray:
    """The pre-registered three dims, from the current frame only."""
    frame = int(arena.frame)
    goal = arena.episode.goal[frame]
    position = np.asarray(arena.position, dtype=np.float64)
    return np.asarray([(float(goal[0]) - position[0]) / SPAN[0],
                       (float(goal[1]) - position[1]) / SPAN[1],
                       1.0 if bool(arena.episode.open_window[frame]) else 0.0], dtype=np.float32)


def arm_input(arena, kind: str) -> np.ndarray:
    base = DAGGER.encode_current(arena)
    if kind == "current":
        return base
    if kind == "zero_padding":
        return np.concatenate((base, np.zeros(GOAL_DIMS, dtype=np.float32)))
    if kind == "goal_offset":
        return np.concatenate((base, goal_offset(arena)))
    raise ValueError(f"unknown input kind {kind!r}")


def arm_policy(model, kind: str):
    def policy(arena) -> int:
        with torch.inference_mode():
            state = np.ascontiguousarray(arm_input(arena, kind), dtype=np.float32)
            return int(model(torch.from_numpy(state)).argmax().item())
    return policy


def config_freeze(config: dict) -> dict:
    arms = config.get("arms") or {}
    learner = config.get("learner") or {}
    checks = {
        "task_window": str(config.get("task")) == TASK,
        "difficulty_1": int(config.get("difficulty", DIFFICULTY)) == DIFFICULTY,
        "teacher_geometry_full": str(learner.get("teacher")) == TEACHER_NAME,
        "train_family_train": str(learner.get("train_family")) == TRAIN_FAMILY,
        "base74w_74": int((arms.get("base74w") or {}).get("features", 0)) == FEATURES,
        "goal_zero_77": int((arms.get("goal_zero") or {}).get("features", 0)) == WIDE,
        "goal_rel_77": int((arms.get("goal_rel") or {}).get("features", 0)) == WIDE,
        "hidden_256_256": list((arms.get("base74w") or {}).get("hidden") or []) == [256, 256],
        "updates_2400": int((arms.get("base74w") or {}).get("updates_per_fit") or 0) == UPDATES,
        "dagger_rounds_3": int(learner.get("dagger_rounds") or 0) == 3,
        "rollout_roots_6": int(learner.get("rollout_roots_per_round") or 0) == 6,
        "goal_dims_3": GOAL_DIMS == 3 and int(config.get("goal_dims", 3)) == 3,
        "quota_39": int(config.get("quota", 0)) == 39,
    }
    return {"matches": bool(all(checks.values())), "checks": checks}


# ---------------------------------------------------------------------------
# traced episode: same physics as DAGGER.run_episode plus progress/quota/shield
# ---------------------------------------------------------------------------
def run_episode_traced(root: int, family: str, policy, budget, on_decision=None) -> dict:
    """Mirror of ``v900_dagger_arena.run_episode`` with the fields the decomposition needs."""
    arena = DAGGER.Arena(pixels=False)
    arena.reset(int(root), DAGGER.Task(TASK, DIFFICULTY, family))
    histogram = np.zeros(ACTIONS, dtype=np.int64)
    trace = []
    budget.start_episode()
    try:
        while not arena.done:
            budget.spend()
            action = int(policy(arena))
            if not 0 <= action < ACTIONS:
                raise ValueError(f"action {action} outside 0..{ACTIONS - 1}")
            frame = int(arena.frame)
            trace.append({"frame": frame, "progress": int(arena.progress), "shield": int(arena.shield),
                          "window_open": bool(arena.episode.open_window[frame]),
                          "goal_dx_px": int(arena.episode.goal[frame][0]) - int(arena.position[0])})
            if on_decision is not None:
                on_decision(arena, action)
            histogram[action] += 1
            arena.step(action)
    finally:
        budget.end_episode()
    decisions = int(histogram.sum())
    return {"seed": int(root), "family": family, "outcome": arena.outcome.name.lower(),
            "success": bool(arena.outcome == DAGGER.Event.SUCCESS), "frames": int(arena.frame),
            "decisions": decisions, "dominant_action": int(histogram.argmax()),
            "dominant_share": float(histogram.max() / decisions) if decisions else 0.0,
            "action_histogram": histogram.tolist(), "progress": int(arena.progress),
            "quota": int(arena.episode.quota), "shield_left": int(arena.shield), "trace": trace}


def classify(row: dict) -> dict:
    """One episode into the five pre-registered classes plus the first scoring frame."""
    progress, quota = int(row["progress"]), int(row["quota"])
    outcome = str(row["outcome"])
    if row["success"]:
        label = "success"
    elif outcome == "goal_missed":
        label = "survived_under_quota"
    elif progress >= quota:
        label = "died_after_quota"
    elif progress == 0:
        label = "died_before_quota_zero"
    else:
        label = "died_before_quota_partial"
    first, previous = None, 0
    for step in row["trace"]:
        if int(step["progress"]) > previous:
            first = int(step["frame"])
            break
        previous = int(step["progress"])
    first_open = next((int(step["frame"]) for step in row["trace"] if step["window_open"]), None)
    return {"class": label, "success": int(bool(row["success"])), "outcome": outcome,
            "frames": int(row["frames"]), "decisions": int(row["decisions"]),
            "progress": progress, "quota": quota,
            "progress_fraction": rounded(progress / quota if quota else None, 4),
            "shield_left": int(row["shield_left"]), "first_scoring_frame": first,
            "first_open_window_frame": first_open}


def cells_from(rows_by_family: dict) -> dict:
    """Aggregate with the frozen ``DAGGER._cell`` and attach the decomposition."""
    cells = {}
    for family, rows in rows_by_family.items():
        plain_rows = [{key: value for key, value in row.items() if key != "trace"} for row in rows]
        cell = DAGGER._cell(plain_rows)
        classes = [classify(row) for row in rows]
        counts = {name: sum(1 for item in classes if item["class"] == name) for name in CLASSES}
        fractions = [item["progress_fraction"] for item in classes if item["progress_fraction"] is not None]
        firsts = [item["first_scoring_frame"] for item in classes if item["first_scoring_frame"] is not None]
        cell["decomposition"] = {"classes": counts, "per_root": classes,
                                 "progress_fraction_median": rounded(float(np.median(fractions)), 4) if fractions else None,
                                 "first_scoring_frame_median": float(np.median(firsts)) if firsts else None}
        cells[family] = cell
    return cells


# ---------------------------------------------------------------------------
# teacher demonstration, DAgger rollout, chain
# ---------------------------------------------------------------------------
def teacher_episode(root: int, family: str, budget) -> dict:
    """Teacher demonstration: observations, teacher labels and the goal offset per decision."""
    observations, labels, offsets = [], [], []

    def on_decision(arena, _action):
        observations.append(DAGGER.encode_current(arena))
        labels.append(int(TEACHER(arena)))
        offsets.append(goal_offset(arena))

    row = run_episode_traced(root, family, TEACHER, budget, on_decision=on_decision)
    return {"root": int(root), "family": family, "row": row,
            "obs": np.ascontiguousarray(np.stack(observations), dtype=np.float32) if observations
            else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64),
            "offsets": np.ascontiguousarray(np.stack(offsets), dtype=np.float32) if offsets
            else np.zeros((0, GOAL_DIMS), np.float32), "decisions": int(len(labels))}


def model_episode(root: int, family: str, model, kind: str, budget) -> dict:
    if family != TRAIN_FAMILY:
        raise ValueError(f"DAgger rollouts are train-family only, got {family!r}")
    observations, labels, offsets = [], [], []

    def on_decision(arena, _action):
        observations.append(DAGGER.encode_current(arena))
        labels.append(int(TEACHER(arena)))
        offsets.append(goal_offset(arena))

    row = run_episode_traced(root, family, arm_policy(model, kind), budget, on_decision=on_decision)
    return {"root": int(root), "family": family, "row": row,
            "obs": np.ascontiguousarray(np.stack(observations), dtype=np.float32) if observations
            else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64),
            "offsets": np.ascontiguousarray(np.stack(offsets), dtype=np.float32) if offsets
            else np.zeros((0, GOAL_DIMS), np.float32), "decisions": int(len(labels))}


def episode_matrix(block: dict, kind: str) -> np.ndarray:
    base = np.ascontiguousarray(np.asarray(block["obs"], dtype=np.float32))
    if kind == "current":
        return base
    if kind == "zero_padding":
        return np.ascontiguousarray(np.concatenate((base, np.zeros((len(base), GOAL_DIMS), dtype=np.float32)), axis=1))
    offsets = np.ascontiguousarray(np.asarray(block["offsets"], dtype=np.float32))
    if len(offsets) != len(base):
        raise ValueError("goal offsets and observations disagree in length")
    return np.ascontiguousarray(np.concatenate((base, offsets), axis=1))


def build_matrices(blocks, kind: str) -> tuple:
    matrices = [episode_matrix(block, kind) for block in blocks]
    labels = [np.asarray(block["labels"], dtype=np.int64) for block in blocks]
    if not matrices:
        return (np.zeros((0, WIDTH["base74w" if kind == "current" else "goal_rel"]), np.float32),
                np.zeros((0,), np.int64))
    return (np.ascontiguousarray(np.concatenate(matrices, axis=0), dtype=np.float32),
            np.concatenate(labels).astype(np.int64))


def fit_policy(inputs, labels, *, hidden, seed: int, updates: int):
    """``B6.fit``'s operator order, verbatim; the addition is the resumable state blob."""
    torch.manual_seed(int(seed))
    layers, width = [], int(inputs.shape[1])
    for size in hidden:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    model = nn.Sequential(*layers, nn.Linear(width, ACTIONS))
    optimizer, generator = torch.optim.Adam(model.parameters(), lr=LR), torch.Generator().manual_seed(int(seed))

    def metrics() -> dict:
        with torch.no_grad():
            logits = model(inputs)
            return {**DAGGER.top1_view(logits, labels),
                    "loss": float(nn.functional.cross_entropy(logits, labels).item())}

    before, started = metrics(), time.perf_counter()
    for _ in range(int(updates)):
        indices = torch.randint(len(labels), (min(BATCH, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    seconds, model, after = time.perf_counter() - started, model.eval(), metrics()
    record = {"hidden": [int(h) for h in hidden], "rows": int(len(labels)), "updates": int(updates),
              "parameters": int(sum(parameter.numel() for parameter in model.parameters())),
              "wall_clock_seconds": seconds, "before": before, "after": after,
              "weights_sha256": DAGGER.model_digest(model)}
    resume = {"optimizer": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
              "generator": generator.get_state(), "weights_sha256": record["weights_sha256"]}
    return model, record, resume


def train_arm(config: dict, arm: str, init: int, base_blocks, budget, quick: bool, log: Log, state: dict) -> dict:
    kind = KIND[arm]
    hidden = tuple(int(h) for h in ((config["arms"][arm] or {}).get("hidden") or HIDDEN))
    updates = QUICK_UPDATES if quick else int((config["arms"][arm] or {}).get("updates_per_fit") or UPDATES)
    rounds = QUICK_ROUNDS if quick else int(state["rounds"])
    blocks, fits, resumes, pools, rollouts = list(base_blocks), [], [], [], []
    model = None
    for cycle in range(0, rounds + 1):
        if cycle > 0:
            roots = CURRICULUM.rollout_roots(cycle, (int(state["rollout_roots"]),) * 3, state["train_roots"])
            collected = []
            with budget.phases(f"rollout:{arm}@{init}:r{cycle}"):
                for root in roots:
                    collected.append(model_episode(root, TRAIN_FAMILY, model, kind, budget))
            state["training_decisions"] += int(sum(block["decisions"] for block in collected))
            blocks.extend(collected)
            rollouts.append({"round": cycle, "roots": [int(root) for root in roots],
                             "new_decisions": int(sum(block["decisions"] for block in collected))})
        matrix, labels = build_matrices(blocks, kind)
        with budget.phases(f"fit:{arm}@{init}:r{cycle}"):
            model, record, resume = fit_policy(*B6.tensors(matrix, labels), hidden=hidden,
                                               seed=int(init), updates=updates)
        fits.append(record), resumes.append(resume), pools.append(int(len(labels)))
        log(f"{arm}@{init} r{cycle}: rows={len(labels)} top1_17={record['after']['top1_17']:.4f} "
            f"digest={record['weights_sha256'][:12]}")
    return {"arm": arm, "init": int(init), "kind": kind, "features": int(WIDTH[arm]),
            "hidden": list(hidden), "updates_per_fit": int(updates), "rounds": int(rounds),
            "model": model, "pool_rows": pools, "rollouts": rollouts,
            "parameters": int(fits[-1]["parameters"]), "updates_total": int(sum(r["updates"] for r in fits)),
            "weights_sha256_chain": [str(r["weights_sha256"]) for r in fits],
            "model_digest": str(fits[-1]["weights_sha256"]), "top1_17": float(fits[-1]["after"]["top1_17"]),
            "top1_18": float(fits[-1]["after"]["top1_18"]), "loss": float(fits[-1]["after"]["loss"]),
            "fit_seconds": rounded(sum(r["wall_clock_seconds"] for r in fits), 4),
            "resume": [{"weights_sha256": str(item["weights_sha256"]),
                        "has_optimizer_state": bool(item["optimizer"].get("state")),
                        "torch_rng_bytes": int(len(item["torch_rng"].numpy().tobytes())),
                        "generator_state_bytes": int(len(item["generator"].numpy().tobytes()))} for item in resumes]}


def panel(arm: str, model, roots, families, budget, phase: str) -> dict:
    rows_by_family, actions = {}, {}
    with budget.phases(phase):
        for family in families:
            rows_by_family[family], actions[family] = [], []
            for root in roots:
                recorded = {"actions": []}

                def on_decision(arena, action, _recorded=recorded):
                    _recorded["actions"].append(int(action))

                row = run_episode_traced(root, family, arm_policy(model, KIND[arm]), budget, on_decision=on_decision)
                rows_by_family[family].append(row)
                actions[family].append({"seed": int(root), "actions": recorded["actions"]})
    cells = cells_from(rows_by_family)
    return {"cells": cells, "actions": actions,
            "decisions": int(sum(cell["decisions"] for cell in cells.values()))}


# ---------------------------------------------------------------------------
# observability audit: what the decision-time state exposes, and what leaks
# ---------------------------------------------------------------------------
def _mutated_episode(episode, goal, window, waves):
    """Same episode, but every future-dependent field is violently different."""
    for array in (goal, window, waves):
        array.flags.writeable = True
    goal[:] = goal + 100000
    window[:] = ~window
    waves[:] = waves + 7
    for array in (goal, window, waves):
        array.flags.writeable = False
    return type(episode)(episode.task, episode.seed, episode.start, episode.duration, episode.limit,
                         episode.period, episode.first_wave, episode.quota, episode.shield,
                         goal, window, waves)


def _poisoned_arena(arena, family: str, root: int):
    """A copy of ``arena`` whose episode has every future field mutated from ``frame+1`` onwards."""
    frame = int(arena.frame)
    goal = np.array(arena.episode.goal, copy=True)
    window = np.array(arena.episode.open_window, copy=True)
    waves = np.array(arena.episode.waves, copy=True)
    goal[frame + 1:] = goal[frame + 1:] + 100000
    window[frame + 1:] = ~window[frame + 1:]
    waves[:] = waves[:] + 7
    for array in (goal, window, waves):
        array.flags.writeable = False
    episode = type(arena.episode)(arena.episode.task, arena.episode.seed, arena.episode.start,
                                  arena.episode.duration, arena.episode.limit, arena.episode.period,
                                  arena.episode.first_wave, arena.episode.quota, arena.episode.shield,
                                  goal, window, waves)
    poisoned = DAGGER.Arena(pixels=False)
    poisoned.reset(int(root), DAGGER.Task(TASK, DIFFICULTY, family))
    poisoned.episode = episode
    poisoned.position = np.array(arena.position, copy=True)
    poisoned.projectiles = np.array(arena.projectiles, copy=True)
    poisoned.frame, poisoned.progress = int(arena.frame), int(arena.progress)
    poisoned.shield, poisoned.cooldown = int(arena.shield), int(arena.cooldown)
    poisoned.last_action, poisoned.act_hist = int(arena.last_action), np.array(arena.act_hist, copy=True)
    poisoned.terminated = poisoned.truncated = False
    poisoned.outcome, poisoned.events = DAGGER.Event.NONE, DAGGER.Event.NONE
    return poisoned


def observability_audit(config: dict, budget, log: Log) -> dict:
    settings = config.get("observability_audit") or {}
    roots = [int(root) for root in (settings.get("roots") or [])] or [9000]
    families = [str(name) for name in (settings.get("families") or FAMILIES)] or list(FAMILIES)
    inventory = [
        {"field": "position", "in_frozen_74": True, "decision_time": True, "use": "already encoded"},
        {"field": "projectiles", "in_frozen_74": "nearest 12 only", "decision_time": True, "use": "already encoded"},
        {"field": "frame", "in_frozen_74": False, "decision_time": True, "use": "forbidden as input"},
        {"field": "progress", "in_frozen_74": False, "decision_time": True, "use": "forbidden as input"},
        {"field": "shield", "in_frozen_74": False, "decision_time": True, "use": "forbidden as input"},
        {"field": "episode.goal[frame]", "in_frozen_74": False, "decision_time": True,
         "use": "PRE-REGISTERED: d0, d1"},
        {"field": "episode.open_window[frame]", "in_frozen_74": False, "decision_time": True,
         "use": "PRE-REGISTERED: d2"},
        {"field": "episode.goal[frame+k], k>0", "in_frozen_74": False, "decision_time": False, "use": "forbidden"},
        {"field": "episode.open_window[frame+k], k>0", "in_frozen_74": False, "decision_time": False, "use": "forbidden"},
        {"field": "episode.waves", "in_frozen_74": False, "decision_time": False,
         "use": "forbidden (the whole future spawn table)"},
        {"field": "episode.quota/period/first_wave/start", "in_frozen_74": False, "decision_time": "meta",
         "use": "forbidden"},
    ]
    audit = {"schema": OBSERVE_SCHEMA, "visible_fields": inventory,
             "pre_registered": {"name": "goal_offset",
                                "dims": ["(goal_x_now-player_x)/SPAN_x", "(goal_y_now-player_y)/SPAN_y",
                                         "1.0 if open_window_now else 0.0"],
                                "index_only": "frame", "spans": {"x": float(SPAN[0]), "y": float(SPAN[1])}},
             "checks": [], "examples": {}, "generated_utc": utc_now()}
    probed = []
    for family in families:
        for root in roots:
            observations, offsets = [], []

            def on_decision(arena, _action, _o=observations, _f=offsets):
                _o.append(DAGGER.encode_current(arena))
                _f.append(goal_offset(arena))

            with budget.phases(f"observability:{family}:{root}"):
                row = run_episode_traced(root, family, TEACHER, budget, on_decision=on_decision)
            probed.append({"family": family, "root": int(root), "decisions": int(row["decisions"]),
                           "success": bool(row["success"])})
            if offsets:
                audit["examples"][f"{family}:{root}"] = {
                    "decisions": int(row["decisions"]),
                    "first_offsets": [[float(value) for value in item] for item in offsets[:3]],
                    "offset_ranges": {
                        "d0": [rounded(min(item[0] for item in offsets), 4), rounded(max(item[0] for item in offsets), 4)],
                        "d1": [rounded(min(item[1] for item in offsets), 4), rounded(max(item[1] for item in offsets), 4)],
                        "d2_values": sorted({float(item[2]) for item in offsets})}}
    # 1) the three dims match an independent recomputation on every visited state
    mismatch, checked = 0, 0
    for family in families:
        for root in roots:
            arena = DAGGER.Arena(pixels=False)
            arena.reset(int(root), DAGGER.Task(TASK, DIFFICULTY, family))
            with budget.phases(f"observability_replay:{family}:{root}"):
                budget.start_episode()
                try:
                    steps = 0
                    while not arena.done and steps < 30:
                        budget.spend()
                        frame = int(arena.frame)
                        expected = np.asarray(
                            [(float(arena.episode.goal[frame][0]) - float(arena.position[0])) / SPAN[0],
                             (float(arena.episode.goal[frame][1]) - float(arena.position[1])) / SPAN[1],
                             1.0 if bool(arena.episode.open_window[frame]) else 0.0], dtype=np.float32)
                        checked += 1
                        mismatch += int(not np.array_equal(expected, goal_offset(arena)))
                        arena.step(int(TEACHER(arena)))
                        steps += 1
                finally:
                    budget.end_episode()
    audit["checks"].append({"check": "goal_offset_matches_independent_recomputation",
                            "passed": bool(mismatch == 0 and checked > 0),
                            "details": {"states": int(checked), "mismatches": int(mismatch)}})
    # 2) mutating the future must not move the encoded vector
    leak = []
    for family in families:
        for root in roots:
            arena = DAGGER.Arena(pixels=False)
            arena.reset(int(root), DAGGER.Task(TASK, DIFFICULTY, family))
            for _ in range(8):
                if arena.done:
                    break
                arena.step(int(TEACHER(arena)))
            if arena.done:
                leak.append({"family": family, "root": int(root), "status": "episode_ended_before_probe"})
                continue
            clean = arm_input(arena, KIND["goal_rel"])
            poisoned_row = arm_input(_poisoned_arena(arena, family, root), KIND["goal_rel"])
            leak.append({"family": family, "root": int(root), "frame": int(arena.frame),
                         "future_goal_window_and_waves_mutated": True,
                         "encoded_vector_unchanged": bool(np.array_equal(clean, poisoned_row)),
                         "current_offsets": [float(value) for value in clean[FEATURES:]],
                         "poisoned_offsets": [float(value) for value in poisoned_row[FEATURES:]],
                         "poisoned_future_goal_x": int(arena.episode.goal[min(int(arena.frame) + 1, arena.episode.duration)][0])
                         if int(arena.frame) + 1 <= arena.episode.duration else None})
    audit["checks"].append({"check": "future_goal_window_and_waves_do_not_leak",
                            "passed": bool(leak and all(item.get("encoded_vector_unchanged") for item in leak)),
                            "details": leak})
    # 3) the zero-padding control really is three zeros and nothing else
    zeros = []
    for family in families[:1]:
        arena = DAGGER.Arena(pixels=False)
        arena.reset(int(roots[0]), DAGGER.Task(TASK, DIFFICULTY, family))
        zero_vector = arm_input(arena, "zero_padding")
        zeros.append({"family": family, "root": int(roots[0]), "width": int(len(zero_vector)),
                      "last_three_are_zero": bool(np.array_equal(zero_vector[FEATURES:], np.zeros(GOAL_DIMS, np.float32))),
                      "first_74_equal_current_frame": bool(np.array_equal(zero_vector[:FEATURES], DAGGER.encode_current(arena)))})
    audit["checks"].append({"check": "zero_padding_control_is_three_zeros",
                            "passed": bool(zeros and all(item["last_three_are_zero"] and item["first_74_equal_current_frame"]
                                                         for item in zeros)), "details": zeros})
    audit["passed"] = bool(all(check["passed"] for check in audit["checks"]))
    audit["episodes_probed"] = probed
    log("observability: " + ", ".join(f"{check['check']}={'ok' if check['passed'] else 'FAIL'}" for check in audit["checks"]))
    return audit


# ---------------------------------------------------------------------------
# ledger, run, verify
# ---------------------------------------------------------------------------
def ledger_path_for(run_dir) -> Path:
    return Path(run_dir) / "ledger.json"


def read_ledger(path) -> list:
    path = Path(path)
    return list((read_json(path).get("entries") or [])) if path.exists() else []


def append_ledger(run_dir, entry: dict) -> dict:
    path = ledger_path_for(run_dir)
    entries = read_ledger(path) + [entry]
    payload = {"schema": LEDGER_SCHEMA, "ticket": TICKET,
               "note": "one ledger per batch: pilots, failed launches, aborted runs and evaluations are all booked",
               "entries": entries, "decisions_total": int(sum(int(item.get("decisions") or 0) for item in entries)),
               "episodes_total": int(sum(int(item.get("episodes") or 0) for item in entries))}
    write_json(path, payload)
    return payload


def carried_decisions(run_dir) -> int:
    return int(sum(int(item.get("decisions") or 0) for item in read_ledger(ledger_path_for(run_dir))))


def reproduction_block(config: dict, cells_by_arm: dict) -> dict:
    expected = ((config.get("expected") or {}).get("base74w_reproduction") or {})
    output = {"source": expected.get("source"), "per_init": {}}
    for key, want in (expected.get("per_init") or {}).items():
        store = cells_by_arm.get(("base74w", int(key))) or {}
        chain = store.get("chain") or {}
        output["per_init"][key] = {
            "expected_rows": list(want["pool_rows"]), "measured_rows": chain.get("pool_rows"),
            "rows_match": bool(chain.get("pool_rows") == list(want["pool_rows"])),
            "expected_digests": list(want["digests"]), "measured_digests": chain.get("weights_sha256_chain"),
            "digests_match": bool(chain.get("weights_sha256_chain") == list(want["digests"])),
            "expected_successes": want.get("successes"), "measured_successes": store.get("successes", {}),
            "successes_match": bool(store.get("successes", {}) == want.get("successes"))}
    checked = list(output["per_init"].values())
    output["reproduced"] = bool(checked and all(item["rows_match"] and item["digests_match"] for item in checked))
    output["successes_reproduced"] = bool(checked and all(item["successes_match"] for item in checked))
    return output


def build_model(features: int, hidden) -> nn.Module:
    layers, width = [], int(features)
    for size in hidden:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    return nn.Sequential(*layers, nn.Linear(width, ACTIONS)).eval()


def trains_here(config: dict) -> bool:
    return not ((config.get("freeze") or {}).get("read_from"))


def freeze_weights(config: dict, chains: dict, run_dir: Path, log: Log) -> dict:
    target = Path(run_dir) / str((config.get("freeze") or {}).get("path") or "freeze")
    target.mkdir(parents=True, exist_ok=True)
    items = {}
    for (arm, init), chain in sorted(chains.items()):
        file_name = f"{arm}_{init}.pt"
        path = target / file_name
        torch.save(chain["model"].state_dict(), path)
        items[f"{arm}@{init}"] = {
            "arm": arm, "init": int(init), "features": int(chain["features"]), "hidden": list(chain["hidden"]),
            "updates_per_fit": int(chain["updates_per_fit"]), "pool_rows": list(chain["pool_rows"]),
            "parameters": int(chain["parameters"]), "top1_17": float(chain["top1_17"]),
            "weights_sha256_chain": list(chain["weights_sha256_chain"]), "model_digest": str(chain["model_digest"]),
            "file": file_name, "file_bytes": int(path.stat().st_size), "file_sha256": sha256_file(path)}
        log(f"freeze {arm}@{init} -> {file_name} ({items[f'{arm}@{init}']['file_bytes']} B)")
    payload = {"schema": "v900.long02.freeze/1", "ticket": TICKET, "batch": str(config.get("batch")),
               "note": "final model of every trained arm x init; the resume blob of each fit keeps the optimiser, "
                       "the torch RNG and the batch generator digests in the run report",
               "items": items}
    write_json(target / "freeze.json", payload)
    return payload


def load_freeze(config: dict) -> dict:
    source = (config.get("freeze") or {}).get("read_from")
    if not source:
        raise ValueError("load_freeze called without freeze.read_from")
    base = Path(source)
    if not base.is_absolute():
        base = (REPO / base).resolve()
    manifest = read_json(base / "freeze.json")
    loaded, failures = {}, []
    for key, item in (manifest.get("items") or {}).items():
        path = base / str(item["file"])
        if not path.exists():
            failures.append(f"{key}: missing file")
            continue
        digest = sha256_file(path)
        if digest != str(item["file_sha256"]):
            failures.append(f"{key}: file sha256 mismatch")
            continue
        model = build_model(int(item["features"]), item["hidden"])
        model.load_state_dict(torch.load(path, weights_only=True))
        model.eval()
        rebuilt = DAGGER.model_digest(model)
        if rebuilt != str(item["model_digest"]):
            failures.append(f"{key}: rebuilt digest mismatch")
            continue
        loaded[(str(item["arm"]), int(item["init"]))] = {
            "model": model, "arm": str(item["arm"]), "init": int(item["init"]), "features": int(item["features"]),
            "hidden": [int(h) for h in item["hidden"]], "updates_per_fit": int(item["updates_per_fit"]),
            "pool_rows": list(item["pool_rows"]), "parameters": int(item["parameters"]),
            "top1_17": float(item["top1_17"]), "weights_sha256_chain": list(item.get("weights_sha256_chain") or []),
            "model_digest": rebuilt, "file_sha256": digest, "rollouts": []}
    return {"manifest": manifest, "items": loaded, "failures": failures, "source_dir": str(base.as_posix()),
            "manifest_sha256": sha256_file(base / "freeze.json")}


def paired_diffs(cells: dict, reference: dict, family: str) -> list:
    paired = (DAGGER.paired_difference({family: cells[family]}, {family: reference[family]}) or {}).get(family) or {}
    return [int(row["success_diff"]) for row in paired.get("per_root") or []]


def gate_block(config: dict, cells_by_arm: dict, inits, families=FAMILIES) -> dict:
    """H1/H2 from the pre-registration: paired lower bound above zero, and no same-rule regression."""
    gate = config.get("gate") or {}
    if not gate.get("adjudicate"):
        return {"adjudicated": False, "reason": str(gate.get("reason") or "diagnostic batch"), "passed": None,
                "per_init": {}, "note": "a non-adjudicated batch cannot pass or fail the gate"}
    settings = gate.get("bootstrap") or {}
    per_init, passing = {}, []
    for init in inits:
        goal = (cells_by_arm.get(("goal_rel", init)) or {})["cells"]
        zero = (cells_by_arm.get(("goal_zero", init)) or {})["cells"]
        base = (cells_by_arm.get(("base74w", init)) or {})["cells"]
        if not (goal and zero and base):
            per_init[str(init)] = {"status": "missing_arm"}
            continue
        diffs = paired_diffs(goal, zero, "holdout")
        seed = int(settings.get("seed", 9004)) + int(settings.get("init_stride", 17)) * int(init) \
            + int(settings.get("family_offset_holdout", 1))
        boot = CURRICULUM.bootstrap_interval(diffs, resamples=int(settings.get("resamples", 20000)), seed=seed)
        signs = CURRICULUM.exact_sign_test(diffs)
        h1 = bool(boot.get("lower") is not None and float(boot["lower"]) > 0.0)
        goal_holdout, zero_holdout = int(goal["holdout"]["successes"]), int(zero["holdout"]["successes"])
        goal_train, base_train = int(goal["train"]["successes"]), int(base["train"]["successes"])
        h2 = bool(base_train - goal_train <= 2)
        per_init[str(init)] = {
            "status": "ok",
            "successes": {"goal_rel": {"train": goal_train, "holdout": goal_holdout},
                          "goal_zero": {"train": zero["train"]["successes"], "holdout": zero_holdout},
                          "base74w": {"train": base_train, "holdout": base["holdout"]["successes"]}},
            "H1": {"contrast": "goal_rel - goal_zero", "family": "holdout",
                   "paired_mean": rounded(float(np.mean(diffs)), 4) if diffs else None,
                   "bootstrap": boot, "sign_test": signs, "passed": h1},
            "H2": {"contrast": "base74w - goal_rel", "family": "train",
                   "success_difference": int(base_train - goal_train), "required_maximum": 2, "passed": h2},
            "passes_both": bool(h1 and h2)}
        passing.append(int(init)) if (h1 and h2) else None
    required = int(gate.get("min_inits_passing") or 2)
    passed = bool(len(passing) >= required)
    return {"adjudicated": True, "per_init": per_init, "passing_inits": [int(i) for i in passing],
            "inits_passing": len(passing), "inits_required": required, "of_inits": len(inits),
            "passed": passed,
            "one_sentence": f"capability gate {'PASSED' if passed else 'NOT passed'}: {len(passing)}/{len(inits)} "
                            f"inits satisfy H1 (holdout paired 95% lower > 0) and H2 (<= +2/32 train loss); "
                            f"passing {passing}, required {required}."}


def run_command(args) -> int:
    config, config_sha, _path = load_config(args.config)
    batch = str(config.get("batch"))
    out_path = Path(args.out)
    run_dir = Path(args.run_dir) if args.run_dir else out_path.parent
    run_dir.mkdir(parents=True, exist_ok=True), out_path.parent.mkdir(parents=True, exist_ok=True)
    log = Log(args.quiet)
    torch.set_num_threads(1)
    started = time.perf_counter()
    quick = bool(args.quick)
    groups = expand_roots(config)
    evaluation = config.get("evaluation") or {}
    learner = config.get("learner") or {}
    eval_key = str(evaluation.get("roots") or "diag")
    train_roots = tuple(groups["train"][:QUICK_TRAIN_ROOTS]) if quick else tuple(groups["train"])
    eval_roots = tuple(groups[eval_key][:QUICK_EVAL_ROOTS]) if quick else tuple(groups[eval_key])
    inits = tuple(int(i) for i in (evaluation.get("inits") or learner.get("inits") or [0]))
    inits = inits[:1] if quick else inits
    arms = tuple(str(arm) for arm in (evaluation.get("arms") or ["base74w"]))
    families = tuple(str(f) for f in (evaluation.get("families") or FAMILIES))
    frozen = config_freeze(config)
    inventory = roots_inventory(config, config_sha)
    write_json(run_dir / "roots.json", inventory)
    open_once = config.get("open_once") or {}
    marker = run_dir / str(open_once.get("marker") or "opened.json")
    if open_once.get("refuse_second_open") and marker.exists():
        message = f"refusing to open {eval_key} a second time"
        log(message)
        print(json.dumps({"out": str(out_path), "error": message}, ensure_ascii=False))
        return 2
    if open_once.get("refuse_second_open"):
        write_json(marker, {"ticket": TICKET, "batch": batch, "roots_key": eval_key,
                            "roots": [int(root) for root in eval_roots], "config_sha256": config_sha,
                            "opened_utc": utc_now(), "command": " ".join(sys.argv)})
    cap = min(int((config.get("budget") or {}).get("limit_decisions") or 0),
              int((config.get("budget") or {}).get("batch_cap_decisions") or 0))
    carried = carried_decisions(run_dir)
    budget = DAGGER.Budget(max(0, cap - carried))
    state = {"train_roots": train_roots, "rounds": int(learner.get("dagger_rounds") or 3),
             "rollout_roots": int(learner.get("rollout_roots_per_round") or 6), "training_decisions": 0}
    payload, aborted = None, None
    try:
        observability = observability_audit(config, budget, log)
        write_json(run_dir / "observability.json", observability)
        base_blocks = []
        if trains_here(config):
            with budget.phases("collect:train"):
                for root in train_roots:
                    block = teacher_episode(root, TRAIN_FAMILY, budget)
                    base_blocks.append({"root": block["root"], "family": block["family"], "obs": block["obs"],
                                        "labels": block["labels"], "offsets": block["offsets"],
                                        "decisions": block["decisions"]})
            state["training_decisions"] += int(sum(block["decisions"] for block in base_blocks))
            log(f"teacher demonstrations: {len(base_blocks)} roots, {state['training_decisions']} decisions")
        references = {}
        catalogue = {name: policy_for for name, policy_for in CURRICULUM.control_policies(DAGGER, (0,))}
        for name in (evaluation.get("references") or []):
            if name not in catalogue:
                references[name] = {"status": "unknown_reference"}
                continue
            rows_by_family = {}
            with budget.phases(f"reference:{name}"):
                for family in families:
                    rows_by_family[family] = [run_episode_traced(root, family, catalogue[name](root, family), budget)
                                              for root in eval_roots]
            cells = cells_from(rows_by_family)
            references[name] = {"policy": name, "successes": {f: int(c["successes"]) for f, c in cells.items()},
                                "denominator": {f: int(c["denominator"]) for f, c in cells.items()},
                                "decomposition": {f: c["decomposition"] for f, c in cells.items()},
                                "decisions": int(sum(c["decisions"] for c in cells.values()))}
            write_json(run_dir / "reference" / f"{name}.json", references[name])
            log(f"reference {name}: " + ", ".join(
                f"{f}={references[name]['successes'][f]}/{references[name]['denominator'][f]}" for f in families))
        chains, cells_by_arm = {}, {}
        frozen_items = {}
        if not trains_here(config):
            pack = load_freeze(config)
            if pack["failures"]:
                raise RuntimeError(f"frozen weights failed verification: {pack['failures']}")
            frozen_items = pack["items"]
            log(f"loaded frozen weights from {pack['source_dir']} ({len(frozen_items)} items)")
        for init in inits:
            for arm in arms:
                if trains_here(config):
                    chains[(arm, init)] = train_arm(config, arm, init, base_blocks, budget, quick, log, state)
                else:
                    item = frozen_items.get((arm, init))
                    if not item:
                        raise RuntimeError(f"freeze has no weights for {arm}@{init}")
                    chains[(arm, init)] = item
                result = panel(arm, chains[(arm, init)]["model"], eval_roots, families, budget, f"panel:{arm}@{init}")
                cells_by_arm[(arm, init)] = {"cells": result["cells"], "actions": result["actions"],
                                             "decisions": result["decisions"],
                                             "successes": {f: int(c["successes"]) for f, c in result["cells"].items()},
                                             "denominator": {f: int(c["denominator"]) for f, c in result["cells"].items()},
                                             "classes": {f: c["decomposition"]["classes"] for f, c in result["cells"].items()},
                                             "chain": {key: value for key, value in chains[(arm, init)].items()
                                                       if key != "model"}}
                cell = {"schema": CELL_SCHEMA, "batch": batch, "arm": arm, "init": int(init), "task": TASK,
                        "features": int(WIDTH[arm]), "hidden": list(chains[(arm, init)]["hidden"]),
                        "updates_per_fit": int(chains[(arm, init)]["updates_per_fit"]),
                        "parameters": int(chains[(arm, init)]["parameters"]),
                        "pool_rows": list(chains[(arm, init)]["pool_rows"]),
                        "weights_sha256_chain": list(chains[(arm, init)]["weights_sha256_chain"]),
                        "model_digest": chains[(arm, init)]["model_digest"],
                        "successes": cells_by_arm[(arm, init)]["successes"],
                        "denominator": cells_by_arm[(arm, init)]["denominator"],
                        "decisions": int(result["decisions"]),
                        "classes": cells_by_arm[(arm, init)]["classes"],
                        "rows": {f: [{key: value for key, value in row.items() if key not in ("trace", "action_histogram")}
                                     for row in c["rows"]] for f, c in result["cells"].items()},
                        "decomposition": {f: c["decomposition"] for f, c in result["cells"].items()},
                        "actions": result["actions"],
                        "eval_roots": [int(root) for root in eval_roots]}
                write_json(run_dir / "cells" / f"{arm}_{init}.json", cell)
                log(f"panel {arm}@{init}: " + ", ".join(
                    f"{f}={cell['successes'][f]}/{cell['denominator'][f]}" for f in families) + " | " +
                    "; ".join(f"{f} {cell['classes'][f]}" for f in families))
        payload = {"observability": observability, "base_blocks": base_blocks, "references": references,
                   "chains": chains, "cells_by_arm": cells_by_arm, "eval_roots": eval_roots,
                   "inits": inits, "arms": arms, "families": families, "frozen": frozen,
                   "freeze": (freeze_weights(config, chains, run_dir, log)
                              if (config.get("freeze") or {}).get("write") else None),
                   "reproduction": reproduction_block(config, cells_by_arm)}
    except DAGGER.BudgetExceeded as error:
        aborted = f"BudgetExceeded: {error}"
    except Exception as error:  # a broken or aborted run is still booked below
        aborted = f"{type(error).__name__}: {error}"
    elapsed = time.perf_counter() - started
    phases, phase_sum_ok = budget.report_phases()
    entry = {"stage": str(args.stage), "out": out_path.name, "decisions": int(budget.used),
             "episodes": int(budget.episodes), "wall_clock_seconds": round(elapsed, 3),
             "inits": [int(i) for i in inits], "arms": list(arms), "quick": bool(quick),
             "aborted": aborted, "generated_utc": utc_now()}
    ledger = append_ledger(run_dir, entry)
    budget_block = {"limit_decisions": int((config.get("budget") or {}).get("limit_decisions") or 0),
                    "batch_cap_decisions": cap, "carried_decisions": carried, "decisions_used": int(budget.used),
                    "episodes": int(budget.episodes), "cumulative_decisions": int(carried + budget.used),
                    "decisions_remaining": int(budget.remaining),
                    "ledger_decisions_total": int(ledger["decisions_total"]),
                    "by_phase": {key: int(value) for key, value in sorted(budget.by_phase.items())},
                    "phase_seconds": {key: round(float(value), 3) for key, value in sorted(budget.times.items())},
                    "wall_clock_seconds": round(elapsed, 3), "entry": entry}
    if payload is None:
        write_json(out_path, {"schema": SCHEMA, "batch": batch, "tool": TOOL, "aborted": aborted,
                              "budget": budget_block, "roots": inventory})
        if not args.quiet:
            print(json.dumps({"out": str(out_path), "aborted": aborted, "decisions_used": budget.used},
                             ensure_ascii=False, indent=1))
        return 1
    table = {arm: {str(init): dict(cells_by_arm[(arm, init)]["successes"]) for init in inits} for arm in arms}
    result = {"schema": SCHEMA, "ticket": TICKET, "batch": batch, "tool": TOOL, "command": " ".join(sys.argv),
              "generated_utc": utc_now(),
              "host": {"platform": platform.platform(), "python": platform.python_version(),
                       "torch": torch.__version__, "numpy": np.__version__, "torch_threads": 1},
              "config": {"path": str(config.get("_path")), "sha256": config_sha,
                         "engine": "original training arena only; zero TH08 episodes, no asset read"},
              "run": {"quick": bool(quick), "stage": str(args.stage), "inits": [int(i) for i in inits],
                      "arms": list(arms), "families": list(families),
                      "train_roots": [int(r) for r in train_roots], "eval_roots": [int(r) for r in eval_roots],
                      "eval_roots_key": eval_key, "teacher": TEACHER_NAME,
                      "rounds": int(state["rounds"]), "train_family": TRAIN_FAMILY},
              "roots": inventory, "config_freeze": frozen,
              "observability": payload["observability"], "references": payload["references"],
              "table": table,
              "chains": {f"{arm}@{init}": {key: value for key, value in payload["cells_by_arm"][(arm, init)]["chain"].items()}
                         for (arm, init) in payload["cells_by_arm"]},
              "decomposition": {f"{arm}@{init}": payload["cells_by_arm"][(arm, init)]["classes"]
                                for (arm, init) in payload["cells_by_arm"]},
              "decomposition_detail": {f"{arm}@{init}": {family: payload["cells_by_arm"][(arm, init)]["cells"][family]["decomposition"]
                                                         for family in families}
                                       for (arm, init) in payload["cells_by_arm"]},
              "reproduction": payload["reproduction"],
              "freeze": payload.get("freeze"),
              "gate": gate_block(config, payload["cells_by_arm"], inits, families),
              "hard_conditions": {
                  "config_freeze_matches": bool(frozen["matches"]),
                  "observability_audit_passed": bool(payload["observability"]["passed"]),
                  "goal_offset_dims": GOAL_DIMS, "widths": {arm: int(WIDTH[arm]) for arm in ARMS},
                  "training_roots_train_family_only": True,
                  "training_roots_disjoint_from_dev_roots": bool(
                      not (set(train_roots) & (set(groups["dev_a2"]) | set(groups["dev_b2"])))),
                  "panel_denominators_equal_configured_roots": bool(all(
                      int(cells_by_arm[(arm, init)]["denominator"][f]) == len(eval_roots)
                      for (arm, init) in cells_by_arm for f in families)),
                  "decomposition_sums_equal_denominator": bool(all(
                      sum(int(value) for value in cells_by_arm[(arm, init)]["classes"][f].values())
                      == int(cells_by_arm[(arm, init)]["denominator"][f])
                      for (arm, init) in cells_by_arm for f in families)),
                  "phases_decisions_sum_equals_used": bool(sum(int(row["decisions"]) for row in phases) == budget.used),
                  "budget_reports_phase_sum_ok": bool(phase_sum_ok),
                  "cumulative_decisions_within_cap": bool(carried + budget.used <= cap),
                  "real_engine_episodes": REAL_ENGINE_EPISODES, "torch_threads": 1,
                  "quota_is_39": True},
              "phases": phases, "budget": budget_block, "ledger_total": int(ledger["decisions_total"])}
    write_json(out_path, result)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "table": table, "decisions_used": budget.used,
                          "observability_ok": payload["observability"]["passed"],
                          "reproduced": payload["reproduction"].get("reproduced"),
                          "successes_reproduced": payload["reproduction"].get("successes_reproduced"),
                          "wall_seconds": round(elapsed, 3)}, ensure_ascii=False, indent=1))
    return 1 if aborted else 0


def verify_command(args) -> int:
    config, config_sha, _path = load_config(args.config)
    batch = str(config.get("batch"))
    run_dir = Path(args.run_dir)
    checks, failures = [], []

    def check(name, passed, detail=None):
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            failures.append(name)

    main_path = run_dir / f"long02_{batch}.json"
    check("main_report_exists", main_path.exists(), str(main_path.as_posix()))
    check("roots_manifest_exists", (run_dir / "roots.json").exists())
    check("observability_exists", (run_dir / "observability.json").exists())
    check("ledger_exists", (run_dir / "ledger.json").exists())
    if not main_path.exists():
        return finish_verify(run_dir, config, checks, failures)
    report = read_json(main_path)
    check("config_sha256_matches_report", str(report.get("config", {}).get("sha256")) == config_sha,
          {"report": report.get("config", {}).get("sha256"), "recomputed": config_sha})
    groups = expand_roots(config)
    evaluation = config.get("evaluation") or {}
    eval_key = str(evaluation.get("roots") or "diag")
    configured_roots = list(groups[eval_key])
    run = report.get("run") or {}
    check("not_a_quick_run", not bool(run.get("quick")), {"quick": run.get("quick")})
    check("configured_eval_roots_used", list(run.get("eval_roots") or []) == configured_roots,
          {"report": run.get("eval_roots"), "configured": configured_roots})
    arms, inits = [str(a) for a in run.get("arms") or []], [int(i) for i in run.get("inits") or []]
    families = [str(f) for f in run.get("families") or FAMILIES]
    recomputed = {}
    for arm in arms:
        for init in inits:
            path = run_dir / "cells" / f"{arm}_{init}.json"
            if not path.exists():
                check(f"cell_exists:{arm}@{init}", False, str(path.as_posix()))
                continue
            check(f"cell_exists:{arm}@{init}", True)
            cell = read_json(path)
            problems, successes, denominators = [], {}, {}
            for family in families:
                rows = (cell.get("rows") or {}).get(family) or []
                roots = [int(row.get("root", row.get("seed"))) for row in rows]
                successes[family] = int(sum(int(bool(row["success"])) for row in rows))
                denominators[family] = int(len(rows))
                if sorted(roots) != sorted(configured_roots):
                    problems.append(f"{family}: roots != configured ({len(roots)} vs {len(configured_roots)})")
                if int((cell.get("successes") or {}).get(family, -1)) != successes[family]:
                    problems.append(f"{family}: stored successes != recomputed {successes[family]}")
                if int((cell.get("denominator") or {}).get(family, -1)) != denominators[family]:
                    problems.append(f"{family}: stored denominator != recomputed {denominators[family]}")
                classes = (cell.get("classes") or {}).get(family) or {}
                if sum(int(v) for v in classes.values()) != denominators[family]:
                    problems.append(f"{family}: decomposition does not add up to the denominator")
                if int(classes.get("success", -1)) != successes[family]:
                    problems.append(f"{family}: decomposition success count disagrees")
                for row in rows:
                    if not row.get("success") and row.get("outcome") not in ("hit", "goal_missed"):
                        problems.append(f"{family}: root {row.get('root')} has an unexpected outcome")
            check(f"recompute:{arm}@{init}", not problems, problems)
            recomputed[f"{arm}@{init}"] = {"successes": successes, "denominator": denominators}
    observability = report.get("observability") or {}
    check("observability_passed", bool(observability.get("passed")),
          [{"check": item["check"], "passed": item["passed"]} for item in observability.get("checks") or []])
    ledger = read_json(run_dir / "ledger.json") if (run_dir / "ledger.json").exists() else {"entries": []}
    budget = report.get("budget") or {}
    check("ledger_total_equals_report_used",
          int(ledger.get("decisions_total") or -1) == int(budget.get("ledger_decisions_total") or -2),
          {"ledger": ledger.get("decisions_total"), "report": budget.get("ledger_decisions_total")})
    check("cumulative_decisions_within_cap",
          int(budget.get("cumulative_decisions") or 0) <= int((config.get("budget") or {}).get("batch_cap_decisions") or 0),
          {"cumulative": budget.get("cumulative_decisions")})
    return finish_verify(run_dir, config, checks, failures, {"recomputed": recomputed})


def finish_verify(run_dir: Path, config: dict, checks, failures, detail=None) -> int:
    evidence = {"passed": bool(not failures), "checks": checks, "failures": list(failures)}
    payload = {"schema": VERIFY_SCHEMA, "ticket": TICKET, "batch": str(config.get("batch")),
               "config_path": str(config.get("_path")), "run_dir": str(run_dir.as_posix()),
               "generated_utc": utc_now(), "evidence_completeness": evidence,
               "capability_gate": {"adjudicated": False,
                                   "reason": "batch A has no capability gate: the paired arms are batch B"},
               "detail": detail or {}}
    write_json(run_dir / "verify.json", payload)
    print(json.dumps({"evidence_completeness": {"passed": evidence["passed"], "checks": len(checks),
                                                "failures": evidence["failures"]},
                      "verify_path": str((run_dir / "verify.json").as_posix())}, ensure_ascii=False, indent=1))
    return 0 if evidence["passed"] else 1


def audit_roots_command(args) -> int:
    config, config_sha, _path = load_config(args.config)
    inventory = roots_inventory(config, config_sha)
    write_json(Path(args.out), inventory)
    print(json.dumps({"out": str(Path(args.out).as_posix()),
                      "groups": {name: group["count"] for name, group in inventory["groups"].items()},
                      "mutual_exclusion_all_passed": inventory["mutual_exclusion_all_passed"]}, ensure_ascii=False))
    return 0


def book_command(args) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ledger = append_ledger(run_dir, {"stage": str(args.stage), "out": None, "decisions": int(args.decisions),
                                     "episodes": int(args.episodes or 0), "wall_clock_seconds": 0.0, "inits": [],
                                     "arms": [], "quick": True, "aborted": None, "note": str(args.note or ""),
                                     "booked_by": "book", "generated_utc": utc_now()})
    print(json.dumps({"ledger": str(ledger_path_for(run_dir).as_posix()),
                      "decisions_total": ledger["decisions_total"]}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--run-dir", default=None)
    run_parser.add_argument("--stage", default="main")
    run_parser.add_argument("--quick", action="store_true")
    run_parser.add_argument("--quiet", action="store_true")
    verify_parser = sub.add_parser("verify")
    verify_parser.add_argument("--config", required=True)
    verify_parser.add_argument("--run-dir", required=True)
    verify_parser.add_argument("--quiet", action="store_true")
    roots_parser = sub.add_parser("audit-roots")
    roots_parser.add_argument("--config", required=True)
    roots_parser.add_argument("--out", required=True)
    book_parser = sub.add_parser("book")
    book_parser.add_argument("--run-dir", required=True)
    book_parser.add_argument("--stage", required=True)
    book_parser.add_argument("--decisions", type=int, required=True)
    book_parser.add_argument("--episodes", type=int, default=0)
    book_parser.add_argument("--note", default="")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "run":
        return run_command(args)
    if args.command == "verify":
        return verify_command(args)
    if args.command == "audit-roots":
        return audit_roots_command(args)
    if args.command == "book":
        return book_command(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
