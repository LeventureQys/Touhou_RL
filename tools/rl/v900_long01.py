"""V9.0 LONG-01 -- four real frames of history versus four copies of the current frame.

Batches (``configs/v900/long01/{a,b,c,c2}.json``; each config is a frozen pre-registration):

``a``   reproduction + wiring: does ``base74`` replay the b7 weight chain bit for bit, and is the
        four-frame model input built from past observations only?
``b``   paired training: ``base74`` / ``dup4`` / ``history4`` on the exposed diagnostic panel
        9100-9111 with three inits; freeze the weights that ``c`` and ``c2`` consume.
``c``   screening on reserved development roots ``dev_a`` 9200-9231 (frozen weights, no training).
``c2``  independent verification on reserved development roots ``dev_b`` 9232-9263, opened exactly
        once; the capability gate (G1/G2/G3) is adjudicated there and only there.

Arms -- identical learner, only the input construction differs:

=========  =========================  ========================================  =====
arm        ``stack``                  model input                               width
=========  =========================  ========================================  =====
base74     ``current``                the 74 current-frame values               74
dup4       ``duplicate_current``      the current frame copied four times      296
history4   ``real_history``           ``[o_{t-3}, o_{t-2}, o_{t-1}, o_t]``     296
=========  =========================  ========================================  =====

History semantics, implemented literally: one buffer per episode, cleared per episode, the first
observation of that episode pads the still-empty slots, so ``t=0 -> [o0,o0,o0,o0]``,
``t=1 -> [o0,o0,o0,o1]``, ``t=2 -> [o0,o0,o1,o2]`` and ``t>=3 -> [o_{t-3},...,o_t]``.  Only the
current and past observations are read: no future frame, no generation-rule identifier, no ring
count, no frame/episode metadata and no teacher score ever enters a model input.  The teacher is
``B6.teacher_action`` (``geometry_no_goal``: the whitelist view that exposes only the player
position and the projectile table) and labels come from each arm's own closed-loop trajectory,
i.e. DAgger semantics.  Training samples come from the ``train`` family only; the ``holdout``
family is used for evaluation only.

The tool never re-interprets a config: it reads it, executes it and reports against the frozen
expectations the config carries.  A failed capability gate is a legitimate negative result, not a
crash.  Arena only: zero TH08 episodes, no engine, no game asset, no network, one torch thread.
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

SCHEMA = "v900.long01/1"
CELL_SCHEMA = "v900.long01.cell/1"
VERIFY_SCHEMA = "v900.long01.verify/1"
ROOTS_SCHEMA = "v900.long01.roots/1"
LEDGER_SCHEMA = "v900.long01.ledger/1"
WIRING_SCHEMA = "v900.long01.wiring/1"
FREEZE_SCHEMA = "v900.long01.freeze/1"
TICKET = "LONG-01"
TOOL = "tools/rl/v900_long01.py"


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# Read-only reuse of the frozen V900-04 modules: b6 owns the optimiser and the teacher, b7's
# constants are not needed, and neither file is modified by this tool.
B6 = _load("v900_long01_b6", REPO / "tools" / "rl" / "v900_family_matched.py")
DAGGER = B6.DAGGER
CURRICULUM = B6.CURRICULUM
DAGGER.TASK_NAME = "lure"  # v900_dagger_arena.run_episode reads this module global

TASK, DIFFICULTY, TRAIN_FAMILY = "lure", 1, "train"
FAMILIES = ("train", "holdout")
ACTIONS = int(DAGGER.ACTIONS)
CAP = int(DAGGER.EPISODE_DECISION_CAP)
NEIGHBORS = int(DAGGER.NEIGHBORS)
FEATURES = int(DAGGER.FEATURES)                     # 74
STACK = 4
WIDE = FEATURES * STACK                             # 296
LR, BATCH = 0.003, 128
ARMS = ("base74", "dup4", "history4")
KIND = {"base74": "current", "dup4": "duplicate_current", "history4": "real_history"}
WIDTH = {"base74": FEATURES, "dup4": WIDE, "history4": WIDE}
HIDDEN = (256, 256)
UPDATES = 2400
QUICK_UPDATES, QUICK_ROUNDS = 20, 1
QUICK_TRAIN_ROOTS, QUICK_EVAL_ROOTS = 2, 2
ROLLOUT_COUNTS = (6, 6, 6)
MERGED_ACTION = int(DAGGER.MERGED_ACTION)
BOOTSTRAP_RESAMPLES, BOOTSTRAP_SEED = 20000, 9004
REAL_ENGINE_EPISODES = 0                            # this tool never touches the engine
GATE_DENOMINATOR = 32
GATE_MIN_INITS = 2
GATE_G2_SHIFT, GATE_G3_SHIFT = 4, 2


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------
def plain(value):
    """JSON-safe copy of ``value``; non-finite floats become ``null`` (``allow_nan=False``)."""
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


def sha256_array(payload) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.asarray(payload, dtype=np.float32)).tobytes()).hexdigest()


def utc_now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def rounded(value, digits: int = 3):
    return None if value is None else round(float(value), digits)


class Log:
    """Progress goes to stderr, so stdout holds exactly one compact JSON line (or nothing)."""

    def __init__(self, quiet: bool = False) -> None:
        self.quiet = bool(quiet)
        self.lines: list[str] = []

    def __call__(self, message: str) -> None:
        self.lines.append(str(message))
        if not self.quiet:
            print(f"[long01] {message}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------
# config and roots
# ---------------------------------------------------------------------------
def load_config(path) -> tuple[dict, str, Path]:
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
        if not isinstance(value, (list, tuple)) or len(value) != 2:
            raise ValueError(f"roots[{name}] must be a closed interval [first, last]")
        first, last = int(value[0]), int(value[1])
        if last < first:
            raise ValueError(f"roots[{name}] has last < first")
        groups[str(name)] = tuple(range(first, last + 1))
    for name in ("train", "holdout_pool", "diag", "dev_a", "dev_b"):
        if name not in groups:
            raise ValueError(f"roots.{name} is required by the pre-registration")
    return groups


def roots_inventory(config: dict, config_sha: str) -> dict:
    """Expanded root groups, their purposes and the mutual-exclusion checks of step 1."""
    groups = expand_roots(config)
    purpose = {
        "train": "training only: teacher demonstrations and every DAgger rollout",
        "holdout_pool": "holdout-family generation pool; never trained and never evaluated on this ticket",
        "diag": "exposed diagnostic panel, frozen since V900-02 (batches a and b only)",
        "dev_a": "reserved development roots A: screening only (batch c)",
        "dev_b": "reserved development roots B: adjudication only (batch c2), opened exactly once",
    }
    prior = set(groups["train"]) | set(groups["diag"]) | set(groups["holdout_pool"])
    checks = {
        "dev_a_vs_dev_b_disjoint": not (set(groups["dev_a"]) & set(groups["dev_b"])),
        "dev_a_vs_train_diag_holdout_pool_disjoint": not (set(groups["dev_a"]) & prior),
        "dev_b_vs_train_diag_holdout_pool_disjoint": not (set(groups["dev_b"]) & prior),
        "train_vs_diag_disjoint": not (set(groups["train"]) & set(groups["diag"])),
        "train_vs_holdout_pool_disjoint": not (set(groups["train"]) & set(groups["holdout_pool"])),
        "diag_vs_holdout_pool_disjoint": not (set(groups["diag"]) & set(groups["holdout_pool"])),
        "dev_roots_never_used_by_prior_batches": all(
            not (set(groups[name]) & set(range(9000, 9120))) for name in ("dev_a", "dev_b")),
    }
    for name in ("dev_a_vs_dev_b_disjoint", "dev_a_vs_train_diag_holdout_pool_disjoint",
                 "dev_b_vs_train_diag_holdout_pool_disjoint"):
        if not checks[name]:
            raise ValueError(f"root lineage violation: {name} is false")
    evaluation = config.get("evaluation") or {}
    eval_key = str(evaluation.get("roots") or "diag")
    if eval_key not in groups:
        raise ValueError(f"evaluation.roots names the unknown root group {eval_key!r}")
    wiring = config.get("wiring_audit") or {}
    return {
        "schema": ROOTS_SCHEMA, "ticket": TICKET, "batch": str(config.get("batch")),
        "task": TASK, "difficulty": DIFFICULTY, "stack_depth": int(config.get("stack_depth", STACK)),
        "config_path": str(config.get("_path")), "config_sha256": config_sha,
        "groups": {name: {"first": int(roots[0]), "last": int(roots[-1]), "count": len(roots),
                          "purpose": purpose.get(name, "declared by the config"),
                          "roots": [int(root) for root in roots]}
                   for name, roots in groups.items()},
        "mutual_exclusion": checks, "mutual_exclusion_all_passed": bool(all(checks.values())),
        "evaluation": {"roots_key": eval_key, "roots": [int(root) for root in groups[eval_key]],
                       "count": len(groups[eval_key]), "families": list(FAMILIES)},
        "wiring_audit": {"roots": [int(root) for root in (wiring.get("roots") or [])],
                         "families": [str(name) for name in (wiring.get("families") or [])],
                         "checks": [str(name) for name in (wiring.get("checks") or [])]},
        "lineage": config.get("lineage") or {},
        "generated_utc": utc_now(),
    }


def arm_spec(config: dict, arm: str) -> dict:
    spec = (config.get("arms") or {}).get(arm) or {}
    return {"arm": arm, "stack": str(spec.get("stack") or KIND[arm]), "features": int(spec.get("features") or WIDTH[arm]),
            "hidden": tuple(int(h) for h in (spec.get("hidden") or HIDDEN)),
            "updates_per_fit": int(spec.get("updates_per_fit") or UPDATES)}


def config_freeze(config: dict) -> dict:
    arms = {arm: arm_spec(config, arm) for arm in ARMS}
    learner = config.get("learner") or {}
    inits = tuple(int(init) for init in (learner.get("inits") or []))
    checks = {
        "base74_stack_current": arms["base74"]["stack"] == "current",
        "dup4_stack_duplicate_current": arms["dup4"]["stack"] == "duplicate_current",
        "history4_stack_real_history": arms["history4"]["stack"] == "real_history",
        "base74_features_74": arms["base74"]["features"] == FEATURES,
        "dup4_features_296": arms["dup4"]["features"] == WIDE,
        "history4_features_296": arms["history4"]["features"] == WIDE,
        "hidden_256_256": all(arms[arm]["hidden"] == HIDDEN for arm in ARMS),
        "updates_2400": all(arms[arm]["updates_per_fit"] == UPDATES for arm in ARMS),
        "inits_declared": inits in ((0, 1, 2), (0,), (0, 1), (1, 2)),
        "train_family_train": str(learner.get("train_family")) == TRAIN_FAMILY,
        "teacher_geometry_no_goal": str(learner.get("teacher")) == "geometry_no_goal",
        "stack_depth_4": int(config.get("stack_depth", STACK)) == STACK,
        "task_lure": str(config.get("task")) == TASK,
        "difficulty_1": int(config.get("difficulty", DIFFICULTY)) == DIFFICULTY,
        "arm_order_complete": tuple(str(a) for a in (config.get("arm_order") or [])) == ARMS,
        "dagger_rounds_3": int(learner.get("dagger_rounds") or 0) == 3,
        "rollout_roots_6": int(learner.get("rollout_roots_per_round") or 0) == 6,
        "lr_and_batch": (float(learner.get("lr") or LR), int(learner.get("batch") or BATCH)) == (LR, BATCH),
    }
    return {"matches": bool(all(checks.values())), "checks": checks, "inits": list(inits),
            "arms": {arm: {"stack": spec["stack"], "features": spec["features"],
                          "hidden": list(spec["hidden"]), "updates_per_fit": spec["updates_per_fit"]}
                     for arm, spec in arms.items()}}


def router(config: dict) -> dict:
    groups = expand_roots(config)
    evaluation = config.get("evaluation") or {}
    learner = config.get("learner") or {}
    eval_key = str(evaluation.get("roots") or "diag")
    return {"groups": groups, "eval_key": eval_key, "eval_roots": groups[eval_key],
            "train_roots": groups["train"],
            "eval_families": tuple(str(f) for f in (evaluation.get("families") or FAMILIES)),
            "arms": tuple(str(arm) for arm in (evaluation.get("arms") or ARMS)),
            "inits": tuple(int(init) for init in (evaluation.get("inits") or learner.get("inits") or [0])),
            "train_family": str(learner.get("train_family") or TRAIN_FAMILY),
            "rounds": int(learner.get("dagger_rounds") or 3),
            "rollout_roots": int(learner.get("rollout_roots_per_round") or 6),
            "record_actions": bool(evaluation.get("record_actions"))}


# ---------------------------------------------------------------------------
# the three input constructions
# ---------------------------------------------------------------------------
def window_at(observations, index: int, depth: int = STACK) -> list:
    """``[o_{t-3},...,o_t]``; the episode's own first frame fills the still-empty slots."""
    observations = np.asarray(observations, dtype=np.float32)
    first = observations[0]
    available = observations[max(0, index + 1 - depth):index + 1]
    return [first] * (depth - len(available)) + list(available)


def history_rows(observations, depth: int = STACK) -> np.ndarray:
    """Every decision of one episode as one four-block history row (exactly one row per decision)."""
    observations = np.ascontiguousarray(np.asarray(observations, dtype=np.float32))
    if not len(observations):
        return np.zeros((0, FEATURES * depth), dtype=np.float32)
    return np.ascontiguousarray(np.stack([np.concatenate(window_at(observations, index, depth))
                                          for index in range(len(observations))]), dtype=np.float32)


def duplicate_rows(observations, depth: int = STACK) -> np.ndarray:
    observations = np.ascontiguousarray(np.asarray(observations, dtype=np.float32))
    if not len(observations):
        return np.zeros((0, FEATURES * depth), dtype=np.float32)
    return np.ascontiguousarray(np.tile(observations, (1, depth)), dtype=np.float32)


def current_rows(observations) -> np.ndarray:
    return np.ascontiguousarray(np.asarray(observations, dtype=np.float32))


def stack_rows(observations, kind: str) -> np.ndarray:
    if kind == "current":
        return current_rows(observations)
    if kind == "duplicate_current":
        return duplicate_rows(observations)
    if kind == "real_history":
        return history_rows(observations)
    raise ValueError(f"unknown stack {kind!r}")


class Stack:
    """Per-episode input buffer: cleared per episode, padded with that episode's first frame."""

    def __init__(self, kind: str) -> None:
        self.kind = str(kind)
        self.reset()

    def reset(self) -> None:
        self.frames: list[np.ndarray] = []
        self.first = None
        self.count = 0

    def push(self, observation) -> "Stack":
        observation = np.ascontiguousarray(np.asarray(observation, dtype=np.float32).reshape(-1))
        if observation.shape[0] != FEATURES:
            raise ValueError(f"observation must have {FEATURES} elements, got {observation.shape[0]}")
        if self.first is None:
            self.first = observation.copy()
        self.frames.append(observation)
        self.count += 1
        if len(self.frames) > STACK:
            del self.frames[0]
        return self

    def window(self) -> list:
        pads = max(0, STACK - len(self.frames))
        return [self.first] * pads + list(self.frames)

    def vector(self) -> np.ndarray:
        if not self.frames:
            raise RuntimeError("push an observation before asking for the input vector")
        if self.kind == "current":
            return np.ascontiguousarray(self.frames[-1], dtype=np.float32)
        if self.kind == "duplicate_current":
            return np.ascontiguousarray(np.tile(self.frames[-1], STACK), dtype=np.float32)
        if self.kind == "real_history":
            return np.ascontiguousarray(np.concatenate(self.window()), dtype=np.float32)
        raise ValueError(f"unknown stack {self.kind!r}")


class StackPolicy:
    """Closed loop: builds its own per-episode input and returns ``argmax model(input)``.

    ``arena.frame == 0`` is used as an episode boundary and never enters the model input; the
    buffer is therefore cleared at every episode whether the caller reuses the object or not.
    """

    def __init__(self, model: nn.Module, kind: str) -> None:
        self.model, self.kind = model, str(kind)
        self.stack = Stack(self.kind)
        self.last = None
        self.episodes = 0
        self.decisions = 0

    def __call__(self, arena) -> int:
        if int(arena.frame) == 0:
            self.stack.reset()
            self.episodes += 1
        self.stack.push(DAGGER.encode_current(arena))
        self.last = self.stack.vector()
        self.decisions += 1
        with torch.inference_mode():
            return int(self.model(torch.from_numpy(self.last)).argmax().item())


# ---------------------------------------------------------------------------
# rollouts
# ---------------------------------------------------------------------------
def teacher_episode(root: int, family: str, budget) -> dict:
    """One teacher demonstration: exactly one observation and one label per decision."""
    if family != TRAIN_FAMILY:
        raise ValueError(f"teacher demonstrations are train-family only, got {family!r}")
    observations, labels = [], []

    def on_decision(arena, _action):
        observations.append(DAGGER.encode_current(arena))
        labels.append(int(B6.teacher_action(arena)))

    result = DAGGER.run_episode(int(root), family, B6.teacher_action, budget=budget, on_decision=on_decision)
    return {"root": int(root), "family": family,
            "obs": np.ascontiguousarray(np.stack(observations), dtype=np.float32) if observations
            else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64), "result": result,
            "decisions": int(len(labels))}


def model_episode(root: int, family: str, model: nn.Module, kind: str, budget, record_actions: bool = True) -> dict:
    """One closed loop with the arm's own input; observations, labels and actions recorded."""
    policy, observations, labels, actions = StackPolicy(model, kind), [], [], []

    def on_decision(arena, action):
        observations.append(DAGGER.encode_current(arena))
        labels.append(int(B6.teacher_action(arena)))
        if record_actions:
            actions.append(int(action))

    if family != TRAIN_FAMILY:
        raise ValueError(f"DAgger rollouts are train-family only, got {family!r}")
    result = DAGGER.run_episode(int(root), family, policy, budget=budget, on_decision=on_decision)
    return {"root": int(root), "family": family,
            "obs": np.ascontiguousarray(np.stack(observations), dtype=np.float32) if observations
            else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64), "actions": actions, "result": result,
            "decisions": int(len(labels))}


def replay_episode(root: int, family: str, model: nn.Module, kind: str, budget) -> dict:
    """Closed-loop replay of one *evaluation* episode; no training role, so any family is legal."""
    policy, observations, labels, actions = StackPolicy(model, kind), [], [], []

    def on_decision(arena, action):
        observations.append(DAGGER.encode_current(arena))
        labels.append(int(B6.teacher_action(arena)))
        actions.append(int(action))

    result = DAGGER.run_episode(int(root), family, policy, budget=budget, on_decision=on_decision)
    return {"root": int(root), "family": family,
            "obs": np.ascontiguousarray(np.stack(observations), dtype=np.float32) if observations
            else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64), "actions": actions, "result": result,
            "decisions": int(len(labels))}


def build_blocks(blocks, kind: str) -> tuple[np.ndarray, np.ndarray]:
    """Concatenate the per-episode blocks into the arm's design matrix and label vector."""
    features, labels = [], []
    for block in blocks:
        features.append(stack_rows(block["obs"], kind))
        labels.append(np.asarray(block["labels"], dtype=np.int64))
    if not features:
        return np.zeros((0, WIDTH["base74" if kind == "current" else "history4"]), np.float32), np.zeros((0,), np.int64)
    return (np.ascontiguousarray(np.concatenate(features, axis=0), dtype=np.float32),
            np.concatenate(labels).astype(np.int64))


# ---------------------------------------------------------------------------
# learner: B6.fit's operator order, verbatim, plus a resumable state blob
# ---------------------------------------------------------------------------
def fit_policy(inputs: torch.Tensor, labels: torch.Tensor, *, hidden, seed: int, updates: int):
    """Adam lr 3e-3, batch 128, cross entropy, ``manual_seed(seed)`` before the layers.

    The operator order is copied statement by statement from ``B6.fit`` so that ``base74``
    replays the frozen b7 weight chain bit for bit; the only addition is the returned ``resume``.
    """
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


def resume_digest(resume: dict) -> dict:
    """JSON view of the resumable state: tensors are hashed, never serialised raw."""
    optimizer = resume["optimizer"]
    blobs = []
    for key in sorted(optimizer.get("state") or {}):
        for name in sorted(optimizer["state"][key]):
            value = optimizer["state"][key][name]
            blobs.append(value.detach().cpu().numpy().tobytes() if torch.is_tensor(value) else np.asarray(value).tobytes())
    param_groups = json.dumps([{key: value for key, value in group.items() if key != "params"}
                               for group in (optimizer.get("param_groups") or [])], sort_keys=True)
    return {"optimizer_state_digest": hashlib.sha256(b"".join(blobs)).hexdigest() if blobs else None,
            "optimizer_param_groups_digest": hashlib.sha256(param_groups.encode("utf-8")).hexdigest(),
            "torch_rng_digest": hashlib.sha256(resume["torch_rng"].cpu().numpy().tobytes()).hexdigest(),
            "generator_state_digest": hashlib.sha256(resume["generator"].numpy().tobytes()).hexdigest(),
            "weights_sha256": str(resume["weights_sha256"])}


def trains_here(config: dict) -> bool:
    return not ((config.get("freeze") or {}).get("read_from"))


def train_arm(config: dict, arm: str, init: int, base_blocks, budget, quick: bool, log: Log, state: dict) -> dict:
    """Round 0 on the shared teacher demonstration plus ``rounds`` DAgger rounds of this arm."""
    spec = arm_spec(config, arm)
    kind, hidden = spec["stack"], spec["hidden"]
    updates = QUICK_UPDATES if quick else spec["updates_per_fit"]
    rounds = QUICK_ROUNDS if quick else int(state["rounds"])
    counts = (int(state["rollout_roots"]),) * 3
    blocks, fits, resumes, pools, rollouts = list(base_blocks), [], [], [], []
    model = None
    for cycle in range(0, rounds + 1):
        if cycle > 0:
            roots = CURRICULUM.rollout_roots(cycle, counts, state["train_roots"])
            collected = []
            with budget.phases(f"rollout:{arm}@{init}:r{cycle}"):
                for root in roots:
                    collected.append(model_episode(root, state["train_family"], model, kind, budget))
            state["training_families"].update(block["family"] for block in collected)
            state["training_decisions"] += int(sum(len(block["labels"]) for block in collected))
            blocks.extend(collected)
            rollouts.append({"round": cycle, "roots": [int(root) for root in roots],
                             "new_decisions": int(sum(len(block["labels"]) for block in collected))})
        matrix, labels = build_blocks(blocks, kind)
        with budget.phases(f"fit:{arm}@{init}:r{cycle}"):
            model, record, resume = fit_policy(*B6.tensors(matrix, labels), hidden=hidden,
                                               seed=int(init), updates=updates)
        fits.append(record), resumes.append(resume), pools.append(int(len(labels)))
        log(f"{arm}@{init} r{cycle}: rows={len(labels)} top1_17={record['after']['top1_17']:.4f} "
            f"digest={record['weights_sha256'][:12]}")
    return {"arm": arm, "init": int(init), "stack": kind, "features": spec["features"],
            "hidden": list(hidden), "updates_per_fit": int(updates), "rounds": int(rounds),
            "model": model, "fits": fits, "resumes": resumes, "pool_rows": pools, "rollouts": rollouts,
            "parameters": int(fits[-1]["parameters"]),
            "updates_total": int(sum(record["updates"] for record in fits)),
            "fit_seconds": rounded(sum(record["wall_clock_seconds"] for record in fits), 4),
            "weights_sha256_chain": [str(record["weights_sha256"]) for record in fits],
            "model_digest": str(fits[-1]["weights_sha256"]),
            "top1_17": float(fits[-1]["after"]["top1_17"]), "top1_18": float(fits[-1]["after"]["top1_18"]),
            "loss": float(fits[-1]["after"]["loss"]),
            "majority_share_17": float(fits[-1]["after"]["majority_share_17"]),
            "resume": [resume_digest(resume) for resume in resumes]}


# ---------------------------------------------------------------------------
# closed-loop panels
# ---------------------------------------------------------------------------
def normalise_cells(cells: dict) -> dict:
    """Keep DAGGER's aggregation untouched and make ``first_death_frame`` explicit per row."""
    output = {}
    for family, cell in (cells or {}).items():
        rows = []
        for row in cell.get("rows") or []:
            row = dict(row)
            row["first_death_frame"] = None if row.get("success") else int(row.get("frames") or 0)
            row["root"] = int(row["seed"])
            row["ancestor"] = int(row["seed"])
            rows.append(row)
        output[str(family)] = {**{key: value for key, value in cell.items() if key != "rows"}, "rows": rows}
    return output


def evaluate_cell(model, kind: str, roots, eval_families, budget, record_actions: bool, phase: str) -> dict:
    """One closed-loop panel: a fresh buffer per episode, one row per root, actions recorded."""
    state = {"actions": None, "stream": None}
    actions: dict[tuple, list] = {}
    streams: dict[tuple, list] = {}

    def policy_for(root, family):
        key = (str(family), int(root))
        actions[key], streams[key] = [], []
        state["actions"], state["stream"] = actions[key], streams[key]
        return StackPolicy(model, kind)

    def on_decision(family, arena, action):
        state["stream"].append(DAGGER.encode_current(arena))
        state["actions"].append(int(action))

    with budget.phases(phase):
        cells, status = DAGGER.safe_panel(policy_for, budget=budget, roots=tuple(roots),
                                          families=tuple(eval_families), on_decision=on_decision)
    return {"cells": normalise_cells(cells), "status": str(status),
            "actions": {family: [{"seed": int(root), "actions": list(actions.get((family, int(root)), []))}
                                 for root in roots] for family in eval_families},
            "streams": streams,
            "decisions": int(sum(cell["decisions"] for cell in (cells or {}).values()))}


def success_pairs(cells: dict, reference: dict) -> dict:
    """Per-family root-level paired difference through the frozen arena helper."""
    return DAGGER.paired_difference(cells or {}, reference or {})


def flips_block(cells: dict, reference: dict, families=FAMILIES) -> dict:
    """How many roots flip in each direction, per family."""
    paired = success_pairs(cells, reference)
    output = {}
    for family in families:
        record = paired.get(family)
        if not record:
            output[family] = {"status": "missing_family"}
            continue
        output[family] = {"roots": int(record["roots"]), "sum_success_diff": int(record["sum_success_diff"]),
                          "wins": int(record["wins"]), "losses": int(record["losses"]), "ties": int(record["ties"]),
                          "direction": record["direction"],
                          "mean_frames_diff": rounded(record["mean_frames_diff"], 3),
                          "per_root": record["per_root"]}
    return output


def first_divergence(actions_a, actions_b) -> dict:
    """First decision index where two action sequences disagree, with both actions."""
    limit = min(len(actions_a), len(actions_b))
    for index in range(limit):
        if int(actions_a[index]) != int(actions_b[index]):
            return {"index": int(index), "action_a": int(actions_a[index]), "action_b": int(actions_b[index]),
                    "common_prefix": int(index)}
    return {"index": None, "action_a": None, "action_b": None, "common_prefix": int(limit),
            "note": "identical on the shorter sequence" if len(actions_a) != len(actions_b) else "identical"}


def divergence_block(actions_a: dict, actions_b: dict, cells_a: dict, cells_b: dict) -> dict:
    """First action divergence per root for two arms, plus both outcomes on that root."""
    output = {}
    for family in cells_a:
        rows_a = {int(row["seed"]): row for row in cells_a[family]["rows"]}
        rows_b = {int(row["seed"]): row for row in (cells_b.get(family) or {}).get("rows", [])}
        seq_a = {int(item["seed"]): item["actions"] for item in actions_a.get(family, [])}
        seq_b = {int(item["seed"]): item["actions"] for item in actions_b.get(family, [])}
        per_root = []
        for root in sorted(set(rows_a) & set(rows_b)):
            record = first_divergence(seq_a.get(root) or [], seq_b.get(root) or [])
            per_root.append({"root": int(root), **record,
                             "a_success": int(bool(rows_a[root]["success"])),
                             "b_success": int(bool(rows_b[root]["success"])),
                             "a_frames": int(rows_a[root]["frames"]), "b_frames": int(rows_b[root]["frames"])})
        diverged = [row for row in per_root if row["index"] is not None]
        output[family] = {"roots": len(per_root), "roots_with_divergence": len(diverged),
                          "first_divergence_min": min((row["index"] for row in diverged), default=None),
                          "first_divergence_median": (float(np.median([row["index"] for row in diverged]))
                                                       if diverged else None),
                          "per_root": per_root}
    return output


def history_dependence(result: dict, model, families=FAMILIES) -> dict:
    """Same final model, same recorded states: real-history input versus duplicated-current input."""
    output = {"definition": "argmax(model(real_history_row)) versus argmax(model(duplicate_current_row)) "
                            "on the observation stream this arm actually visited",
              "families": {}}
    for family in families:
        cell = (result.get("cells") or {}).get(family)
        if not cell:
            continue
        per_root, decisions, flips = [], 0, 0
        with torch.inference_mode():
            for row in cell["rows"]:
                stream = result["streams"].get((str(family), int(row["seed"]))) or []
                if not stream:
                    per_root.append({"seed": int(row["seed"]), "decisions": 0, "flips": 0, "flip_rate": None})
                    continue
                observations = np.stack(stream)
                real, duplicate = history_rows(observations), duplicate_rows(observations)
                root_flips = 0
                for index in range(len(real)):
                    left = int(model(torch.from_numpy(real[index])).argmax().item())
                    right = int(model(torch.from_numpy(duplicate[index])).argmax().item())
                    root_flips += int(left != right)
                decisions += int(len(real))
                flips += int(root_flips)
                per_root.append({"seed": int(row["seed"]), "decisions": int(len(real)), "flips": int(root_flips),
                                 "flip_rate": rounded(root_flips / len(real), 4) if len(real) else None})
        output["families"][family] = {"roots": len(per_root), "decisions": int(decisions), "flips": int(flips),
                                      "flip_rate": rounded(flips / decisions, 4) if decisions else None,
                                      "per_root": per_root}
    return output


def equivalence_block(chains: dict, inits, arms, train_roots, budget) -> dict:
    """Zero-intervention controls: same policy, same root, same state -> an identical trajectory."""
    preferred = None
    for arm in ("history4", "dup4", "base74"):
        for init in inits:
            if (arm, init) in chains:
                preferred = (arm, init)
                break
        if preferred:
            break
    if preferred is None:
        return {"status": "skipped: no student"}
    arm, init = preferred
    student = StackPolicy(chains[(arm, init)]["model"], KIND[arm])
    probe = CURRICULUM.equivalence_probe(
        DAGGER, TASK, budget, (int(train_roots[0]),),
        (("geometry_no_goal", B6.teacher_action), (f"student:{arm}@{init}", student)))
    probe["student_arm"], probe["student_init"] = arm, int(init)
    return probe


def localization_block(config: dict, records: dict, chains: dict, cells_by_arm: dict, inits,
                       budget, log: Log) -> dict:
    """Replay the roots where history4 and dup4 disagree, decision by decision until the turn."""
    settings = (config.get("evaluation") or {}).get("localization") or {}
    if not settings.get("enabled"):
        return {"status": "disabled_by_config"}
    max_pairs = int(settings.get("max_pairs") or 0)
    window = int(settings.get("window_decisions") or 0)
    pairs = []
    for init in inits:
        history, duplicate = cells_by_arm.get(("history4", init)), cells_by_arm.get(("dup4", init))
        if not history or not duplicate:
            continue
        for family in history:
            rows_history = {int(row["seed"]): row for row in history[family]["rows"]}
            rows_duplicate = {int(row["seed"]): row for row in (duplicate.get(family) or {}).get("rows", [])}
            for root in sorted(set(rows_history) & set(rows_duplicate)):
                left = int(bool(rows_history[root]["success"]))
                right = int(bool(rows_duplicate[root]["success"]))
                if left != right:
                    pairs.append({"init": int(init), "family": str(family), "root": int(root),
                                  "history4_success": left, "dup4_success": right,
                                  "direction": "history_wins" if left > right else "dup_wins"})
    chosen, seen = [], set()
    for direction in ("history_wins", "dup_wins"):
        taken = 0
        for pair in pairs:
            if pair["direction"] != direction or taken >= max_pairs:
                continue
            key = (pair["family"], pair["root"])
            if key in seen:
                continue
            seen.add(key)
            chosen.append(pair)
            taken += 1
    replayed, skipped = [], []
    for pair in chosen:
        init = pair["init"]
        arms_here = [arm for arm in ("history4", "dup4", "base74")
                     if (arm, init) in chains and (arm, init) in records]
        if not arms_here:
            skipped.append({**pair, "reason": "no frozen chain for this init"})
            continue
        sequences = {}
        for arm in arms_here:
            sequences[arm] = {int(item["seed"]): list(item["actions"])
                              for item in records[(arm, init)]["panel"]["actions"].get(pair["family"], [])}
        divergence = first_divergence(sequences.get("history4", {}).get(pair["root"]) or [],
                                      sequences.get("dup4", {}).get(pair["root"]) or [])
        limit = int(divergence.get("index") or 0) + max(1, window)
        detail = {"pair": pair, "first_divergence": divergence, "window_decisions": int(limit), "arms": {}}
        for arm in arms_here:
            chain = chains[(arm, init)]
            action_sequence = sequences.get(arm, {}).get(pair["root"]) or []
            with budget.phases(f"localization:{arm}@{init}:{pair['family']}:{pair['root']}"):
                episode = replay_episode(pair["root"], pair["family"], chain["model"], KIND[arm], budget)
            observations = episode["obs"]
            steps, changes, mismatches = [], [], 0
            for index in range(min(len(observations), max(1, limit))):
                blocks = window_at(observations, index)
                distinct = len({block.tobytes() for block in blocks})
                replayed_action = int(episode["actions"][index])
                original_action = int(action_sequence[index]) if index < len(action_sequence) else replayed_action
                mismatches += int(original_action != replayed_action)
                steps.append({"index": int(index), "action": original_action,
                              "replayed_action": replayed_action, "teacher_action": int(episode["labels"][index]),
                              "agrees_with_teacher": bool(original_action == int(episode["labels"][index])),
                              "distinct_history_blocks": int(distinct),
                              "history_is_constant": bool(distinct == 1)})
                if index and replayed_action != int(episode["actions"][index - 1]):
                    changes.append({"index": int(index), "action": replayed_action,
                                    "previous_action": int(episode["actions"][index - 1])})
            detail["arms"][arm] = {"kind": KIND[arm], "replayed_success": bool(episode["result"]["success"]),
                                   "replayed_frames": int(episode["result"]["frames"]),
                                   "replayed_decisions": int(episode["decisions"]),
                                   "action_changes": changes, "steps": steps,
                                   "replay_reproduced_the_panel_actions": bool(mismatches == 0),
                                   "action_mismatches": int(mismatches),
                                   "history_input_ever_constant": bool(any(step["history_is_constant"] for step in steps))}
        replayed.append(detail)
        log(f"localization {pair['family']}/{pair['root']} init {init} ({pair['direction']})")
    return {"status": "ok", "max_pairs_per_direction": max_pairs, "window_decisions": window,
            "disagreeing_pairs": len(pairs), "replayed_pairs": len(replayed), "skipped": skipped,
            "pairs": replayed,
            "note": "every replay books its own decisions in the ledger; the replayed action sequence is "
                    "compared with the one the original panel executed, so a divergent replay is visible"}



# ---------------------------------------------------------------------------
# references and the wiring audit
# ---------------------------------------------------------------------------
def reference_block(config: dict, budget, roots, families, log: Log) -> dict:
    """The fixed control policies named by the config, on exactly the evaluation roots."""
    wanted = [str(name) for name in ((config.get("evaluation") or {}).get("references") or [])]
    catalogue = {name: policy_for for name, policy_for in CURRICULUM.control_policies(DAGGER, (0,))}
    output = {}
    for name in wanted:
        if name not in catalogue:
            output[name] = {"status": "unknown_reference"}
            continue
        with budget.phases(f"reference:{name}"):
            cells, status = DAGGER.safe_panel(catalogue[name], budget=budget, roots=tuple(roots), families=tuple(families))
        cells = normalise_cells(cells)
        record = {"policy": name, "status": str(status),
                  "successes": {family: int(cell["successes"]) for family, cell in cells.items()},
                  "denominator": {family: int(cell["denominator"]) for family, cell in cells.items()},
                  "mean_frames": {family: rounded(cell["mean_frames"], 3) for family, cell in cells.items()},
                  "decisions": int(sum(cell["decisions"] for cell in cells.values())),
                  "rows": {family: [{"root": int(row["seed"]), "success": int(bool(row["success"])),
                                     "frames": int(row["frames"])} for row in cell["rows"]]
                           for family, cell in cells.items()},
                  "comparable_roots": [int(root) for root in roots] == [int(row["seed"]) for row in (cells.get("train") or {}).get("rows", [])]}
        write_json(Path(config["_run_dir"]) / "reference" / f"{name}.json", record) if config.get("_run_dir") else None
        output[name] = record
        log(f"reference {name}: " + ", ".join(f"{family}={record['successes'].get(family)}/{record['denominator'].get(family)}"
                                              for family in record["successes"]))
    return output


def wiring_audit(config: dict, budget, log: Log) -> dict:
    """Five explicit checks that the four-frame input is past-only and cleared per episode."""
    settings = config.get("wiring_audit") or {}
    roots = [int(root) for root in (settings.get("roots") or [])] or [9000]
    families = [str(name) for name in (settings.get("families") or FAMILIES)] or list(FAMILIES)
    output = {"schema": WIRING_SCHEMA, "checks": [], "first_four_inputs": {}, "roots": roots,
              "families": families, "generated_utc": utc_now()}
    streams = {}
    for family in families:
        for root in roots:
            with budget.phases(f"wiring:{family}:{root}"):
                episode = teacher_episode(root, TRAIN_FAMILY if family == TRAIN_FAMILY else family, budget) \
                    if family == TRAIN_FAMILY else _teacher_episode_any_family(root, family, budget)
            streams[(family, root)] = episode["obs"]
    # 1) the first four decisive inputs follow the frozen padding rule exactly
    first = {}
    for (family, root), observations in streams.items():
        if not len(observations):
            continue
        expected = [np.concatenate(window_at(observations, index)) for index in range(min(4, len(observations)))]
        actual = []
        stack = Stack("real_history")
        for index in range(len(observations)):
            stack.push(observations[index])
            actual.append(stack.vector())
        matched = all(np.array_equal(expected[index], actual[index]) for index in range(len(expected)))
        first[f"{family}:{root}"] = {
            "root": int(root), "family": family, "decisions": int(len(observations)),
            "inputs": [{"index": int(index), "vector": [float(value) for value in actual[index]],
                        "matches_padding_rule": bool(np.array_equal(expected[index], actual[index]))}
                       for index in range(min(4, len(actual)))],
            "first_input_is_four_copies_of_the_first_frame":
                bool(np.array_equal(actual[0], np.tile(observations[0], STACK))),
            "all_first_four_match": bool(matched)}
    output["first_four_inputs"] = first
    output["checks"].append({"check": "first_four_inputs", "passed": bool(first and all(
        item["all_first_four_match"] and item["first_input_is_four_copies_of_the_first_frame"] for item in first.values())),
        "details": {key: {"all_first_four_match": item["all_first_four_match"],
                          "first_input_is_four_copies_of_the_first_frame": item["first_input_is_four_copies_of_the_first_frame"]}
                    for key, item in first.items()}})
    # 2) the buffer is cleared between episodes even when one policy object is reused
    reset_rows = []
    model = nn.Sequential(nn.Linear(WIDE, 4), nn.ReLU(), nn.Linear(4, ACTIONS)).eval()
    policy = StackPolicy(model, "real_history")
    for family in families:
        if len(roots) < 2:
            continue
        firsts = []
        for root in roots[:2]:
            captured = {}

            def on_decision(arena, action, _captured=captured, _policy=policy):
                if int(arena.frame) == 0:
                    _captured["first"] = np.array(_policy.last, copy=True)
                    _captured["obs"] = DAGGER.encode_current(arena)

            with budget.phases(f"wiring_reset:{family}:{root}"):
                DAGGER.run_episode(int(root), family, policy, budget=budget, on_decision=on_decision)
            if "first" in captured:
                firsts.append({"root": int(root), "first": captured["first"], "obs": captured.get("obs")})
        reset_rows.append({"family": family, "episodes": [
            {"root": item["root"],
             "first_input_is_four_copies_of_its_own_first_frame":
                 bool(item["obs"] is not None and np.array_equal(item["first"], np.tile(item["obs"], STACK))),
             "first_input": [float(value) for value in item["first"]]} for item in firsts]})
    output["checks"].append({"check": "episode_reset",
                             "passed": bool(reset_rows and all(
                                 item["first_input_is_four_copies_of_its_own_first_frame"]
                                 for row in reset_rows for item in row["episodes"])),
                             "details": [{"family": row["family"], "episodes": [
                                 {key: value for key, value in item.items() if key != "first_input"}
                                 for item in row["episodes"]]} for row in reset_rows]})
    # 3) no future frame and no episode metadata leaks into any input
    leak_rows = []
    for (family, root), observations in streams.items():
        if len(observations) < 3:
            continue
        poisoned = np.array(observations, copy=True)
        poisoned[-1] = poisoned[-1] + 1e6  # the future is violently different from index len-2 onwards
        clean_rows, poisoned_rows = history_rows(observations), history_rows(poisoned[:-1]) if len(poisoned) > 1 else None
        unchanged = True
        for index in range(len(observations) - 1):
            if not np.array_equal(window_at(observations, index), window_at(poisoned[:-1], index)):
                unchanged = False
                break
        leak_rows.append({"family": family, "root": int(root), "decisions": int(len(observations)),
                          "inputs_before_the_poisoned_frame_unchanged": bool(unchanged),
                          "rows_produced": int(len(clean_rows))})
    output["checks"].append({"check": "no_future_leak", "passed": bool(leak_rows and all(
        row["inputs_before_the_poisoned_frame_unchanged"] for row in leak_rows)), "details": leak_rows})
    # 4) the duplicate-current input really is four bit-identical blocks
    duplicate_rows_report = []
    for (family, root), observations in streams.items():
        if not len(observations):
            continue
        rows = duplicate_rows(observations)
        blocks = rows.reshape(len(rows), STACK, FEATURES)
        duplicate_rows_report.append({"family": family, "root": int(root), "rows": int(len(rows)),
                                      "all_rows_are_four_identical_blocks": bool(
                                          np.array_equal(blocks[:, 0], blocks[:, 1]) and np.array_equal(blocks[:, 0], blocks[:, 2])
                                          and np.array_equal(blocks[:, 0], blocks[:, 3])),
                                      "last_block_equals_current_frame": bool(np.array_equal(blocks[:, -1], observations))})
    output["checks"].append({"check": "dup4_blocks_equal", "passed": bool(duplicate_rows_report and all(
        row["all_rows_are_four_identical_blocks"] and row["last_block_equals_current_frame"]
        for row in duplicate_rows_report)), "details": duplicate_rows_report})
    # 5) the real-history input carries at least one genuinely older frame after t=0
    history_rows_report = []
    for (family, root), observations in streams.items():
        if len(observations) < 2:
            continue
        rows = history_rows(observations).reshape(len(observations), STACK, FEATURES)
        differing = [int(np.any(np.any(blocks[1:] != blocks[-1], axis=-1), axis=-1).sum()) for blocks in rows[1:]]
        history_rows_report.append({"family": family, "root": int(root),
                                    "rows_after_first_with_a_differing_block": int(len(differing)),
                                    "rows_after_first": int(len(differing)),
                                    "all_rows_after_first_differ": bool(differing and min(differing) > 0),
                                    "last_block_equals_current_frame": bool(np.array_equal(rows[:, -1], observations))})
    output["checks"].append({"check": "history_blocks_differ", "passed": bool(history_rows_report and all(
        row["all_rows_after_first_differ"] and row["last_block_equals_current_frame"]
        for row in history_rows_report)), "details": history_rows_report})
    output["passed"] = bool(all(check["passed"] for check in output["checks"]))
    output["checks_requested"] = [str(name) for name in (settings.get("checks") or [])]
    output["checks_present"] = [check["check"] for check in output["checks"]]
    output["all_requested_checks_present"] = bool(set(output["checks_requested"]) <= set(output["checks_present"]))
    log("wiring audit: " + ", ".join(f"{check['check']}={'ok' if check['passed'] else 'FAIL'}" for check in output["checks"]))
    return output


def _teacher_episode_any_family(root: int, family: str, budget) -> dict:
    """Same teacher demonstration, but on the holdout family (wiring only, never trained)."""
    observations, labels = [], []

    def on_decision(arena, _action):
        observations.append(DAGGER.encode_current(arena))
        labels.append(int(B6.teacher_action(arena)))

    result = DAGGER.run_episode(int(root), family, B6.teacher_action, budget=budget, on_decision=on_decision)
    return {"root": int(root), "family": family,
            "obs": np.ascontiguousarray(np.stack(observations), dtype=np.float32) if observations
            else np.zeros((0, FEATURES), np.float32),
            "labels": np.asarray(labels, dtype=np.int64), "result": result, "decisions": int(len(labels))}


# ---------------------------------------------------------------------------
# weights: freeze and load
# ---------------------------------------------------------------------------
def build_model(features: int, hidden) -> nn.Module:
    layers, width = [], int(features)
    for size in hidden:
        layers.extend((nn.Linear(width, int(size)), nn.ReLU()))
        width = int(size)
    return nn.Sequential(*layers, nn.Linear(width, ACTIONS)).eval()


def freeze_weights(config: dict, chains: dict, run_dir: Path, log: Log) -> dict:
    """Save every final state_dict plus a SHA manifest; ``c``/``c2`` load exactly this."""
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
            "rows": int(chain["pool_rows"][-1]), "model_digest": str(chain["model_digest"]),
            "weights_sha256_chain": list(chain["weights_sha256_chain"]),
            "resume": list(chain["resume"]),
            "file": file_name, "file_bytes": int(path.stat().st_size), "file_sha256": sha256_file(path)}
        log(f"freeze {arm}@{init} -> {file_name} ({items[f'{arm}@{init}']['file_bytes']} B, "
            f"sha {items[f'{arm}@{init}']['file_sha256'][:12]})")
    payload = {"schema": FREEZE_SCHEMA, "ticket": TICKET, "batch": str(config.get("batch")),
               "config_path": str(config.get("_path")),
               "note": "final model of every trained arm x init; the resume block keeps the optimiser, the "
                       "torch RNG, the batch generator state and the last complete settlement point",
               "items": items}
    write_json(target / "freeze.json", payload)
    return payload


def load_freeze(config: dict, source=None) -> dict:
    source = source if source is not None else (config.get("freeze") or {}).get("read_from")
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
            failures.append(f"{key}: missing file {path.name}")
            continue
        digest = sha256_file(path)
        if digest != str(item["file_sha256"]):
            failures.append(f"{key}: file sha256 mismatch {digest[:12]} != {str(item['file_sha256'])[:12]}")
            continue
        model = build_model(int(item["features"]), item["hidden"])
        state = torch.load(path, weights_only=True)
        model.load_state_dict(state)
        model.eval()
        rebuilt = DAGGER.model_digest(model)
        if rebuilt != str(item["model_digest"]):
            failures.append(f"{key}: rebuilt model digest {rebuilt[:12]} != {str(item['model_digest'])[:12]}")
            continue
        loaded[(str(item["arm"]), int(item["init"]))] = {
            "model": model, "arm": str(item["arm"]), "init": int(item["init"]),
            "features": int(item["features"]), "hidden": [int(h) for h in item["hidden"]],
            "updates_per_fit": int(item["updates_per_fit"]), "pool_rows": list(item["pool_rows"]),
            "parameters": int(item["parameters"]), "model_digest": rebuilt,
            "weights_sha256_chain": list(item.get("weights_sha256_chain") or []),
            "file_sha256": digest, "source": str((base / str(item["file"])).as_posix())}
    return {"manifest": manifest, "items": loaded, "failures": failures,
            "source_dir": str(base.as_posix()), "manifest_sha256": sha256_file(base / "freeze.json")}


# ---------------------------------------------------------------------------
# gates
# ---------------------------------------------------------------------------
def paired_diffs(cells: dict, reference: dict, family: str) -> list:
    """Root-level ``success - reference_success`` for one family, ordered by root."""
    paired = (DAGGER.paired_difference({family: cells[family]}, {family: reference[family]}) or {}).get(family) or {}
    return [int(row["success_diff"]) for row in paired.get("per_root") or []]


def bootstrap_for_init(config: dict, family: str, init: int, diffs) -> dict:
    settings = ((config.get("gate") or {}).get("bootstrap") or {})
    seed = int(settings.get("seed", BOOTSTRAP_SEED)) + int(settings.get("init_stride", 17)) * int(init) \
        + (int(settings.get("family_offset_holdout", 1)) if family == "holdout" else 0)
    resamples = int(settings.get("resamples", BOOTSTRAP_RESAMPLES))
    return CURRICULUM.bootstrap_interval(diffs, resamples=resamples, seed=seed)


def gate_block(config: dict, cells_by_arm: dict, inits, families=FAMILIES) -> dict:
    """G1/G2/G3 per init from the closed-loop cells; adjudicated only when the config says so."""
    gate = config.get("gate") or {}
    if not gate.get("adjudicate"):
        return {"adjudicated": False, "reason": str(gate.get("reason") or "diagnostic batch"),
                "passed": None, "per_init": {}, "note": "a non-adjudicated batch cannot pass or fail the gate"}
    per_init, passing = {}, []
    for init in inits:
        history = cells_by_arm.get(("history4", init)) or {}
        duplicate = cells_by_arm.get(("dup4", init)) or {}
        baseline = cells_by_arm.get(("base74", init)) or {}
        if not (history and duplicate and baseline):
            per_init[str(init)] = {"status": "missing_arm"}
            continue
        holdout_diffs = paired_diffs(history, duplicate, "holdout")
        boot = bootstrap_for_init(config, "holdout", init, holdout_diffs)
        signs = CURRICULUM.exact_sign_test(holdout_diffs)
        g1 = bool(boot.get("lower") is not None and float(boot["lower"]) > 0.0)
        history_holdout = int(history["holdout"]["successes"])
        duplicate_holdout = int(duplicate["holdout"]["successes"])
        baseline_holdout = int(baseline["holdout"]["successes"])
        g2 = bool(history_holdout - baseline_holdout >= GATE_G2_SHIFT)
        history_train = int(history["train"]["successes"])
        baseline_train = int(baseline["train"]["successes"])
        g3 = bool(baseline_train - history_train <= GATE_G3_SHIFT)
        per_init[str(init)] = {
            "status": "ok", "denominator": {family: int(history[family]["denominator"]) for family in families},
            "successes": {arm: {family: int(store[family]["successes"]) for family in families}
                          for arm, store in (("history4", history), ("dup4", duplicate), ("base74", baseline))},
            "G1": {"contrast": "history4 - dup4", "family": "holdout", "paired_mean": rounded(float(np.mean(holdout_diffs)), 4)
                   if holdout_diffs else None, "bootstrap": boot, "sign_test": signs, "passed": g1},
            "G2": {"contrast": "history4 - base74", "family": "holdout",
                   "success_difference": int(history_holdout - baseline_holdout),
                   "required_minimum": GATE_G2_SHIFT, "passed": g2,
                   "per_arm": {"history4": history_holdout, "base74": baseline_holdout, "dup4": duplicate_holdout}},
            "G3": {"contrast": "base74 - history4", "family": "train",
                   "success_difference": int(baseline_train - history_train),
                   "required_maximum": GATE_G3_SHIFT, "passed": g3,
                   "per_arm": {"base74": baseline_train, "history4": history_train}},
            "passes_all": bool(g1 and g2 and g3)}
        passing.append(int(init)) if (g1 and g2 and g3) else None
    required = int(gate.get("min_inits_passing") or GATE_MIN_INITS)
    of_inits = int(gate.get("of_inits") or len(inits) or 3)
    passed = bool(len(passing) >= required)
    sentence = (f"capability gate {'PASSED' if passed else 'NOT passed'}: {len(passing)}/{of_inits} inits satisfy "
                f"G1 (holdout paired 95% lower > 0), G2 (>= +{GATE_G2_SHIFT}/32 vs base74) and "
                f"G3 (<= +{GATE_G3_SHIFT}/32 train loss); passing inits {passing}, required {required}.")
    return {"adjudicated": True, "roots": str(gate.get("roots")), "main_family": str(gate.get("main_family") or "holdout"),
            "denominator": int(gate.get("denominator") or GATE_DENOMINATOR),
            "thresholds": {"G1_lower_gt": 0.0, "G2_minimum_shift": GATE_G2_SHIFT, "G3_maximum_shift": GATE_G3_SHIFT},
            "per_init": per_init, "passing_inits": [int(init) for init in passing],
            "inits_passing": len(passing), "inits_required": required, "of_inits": of_inits,
            "passed": passed, "one_sentence": sentence}


# ---------------------------------------------------------------------------
# ledger
# ---------------------------------------------------------------------------
def ledger_path_for(run_dir) -> Path:
    return Path(run_dir) / "ledger.json"


def read_ledger(path) -> list:
    path = Path(path)
    if not path.exists():
        return []
    return list((read_json(path).get("entries") or []))


def append_ledger(run_dir, entry: dict) -> dict:
    path = ledger_path_for(run_dir)
    entries = read_ledger(path)
    entries.append(entry)
    payload = {"schema": LEDGER_SCHEMA, "ticket": TICKET,
               "note": "one ledger per batch: pilots, failed launches, aborted runs, evaluations and offline "
                       "bookings all appear here",
               "entries": entries, "decisions_total": int(sum(int(item.get("decisions") or 0) for item in entries)),
               "episodes_total": int(sum(int(item.get("episodes") or 0) for item in entries))}
    write_json(path, payload)
    return payload


def carried_decisions(run_dir) -> int:
    return int(sum(int(item.get("decisions") or 0) for item in read_ledger(ledger_path_for(run_dir))))


# ---------------------------------------------------------------------------
# run
# ---------------------------------------------------------------------------
def hard_conditions(config: dict, payload: dict, budget, carried: int, cap: int, cells_by_arm: dict, inits) -> dict:
    trained_roots = {int(block["root"]) for block in (payload.get("base_blocks") or [])}
    for chain in payload["chains"].values():
        for rollout in (chain.get("rollouts") or []):
            trained_roots |= {int(root) for root in (rollout.get("roots") or [])}
    eval_roots = {int(root) for root in payload["eval_roots"]}
    dev_roots = {int(root) for key in ("dev_a", "dev_b")
                 for root in range(int(config["roots"][key][0]), int(config["roots"][key][1]) + 1)}
    trained_families = set(payload["training_families"])
    denominators_ok = all(
        int(cells_by_arm[(arm, init)][family]["denominator"]) == len(payload["eval_roots"])
        for (arm, init) in cells_by_arm for family in FAMILIES if family in cells_by_arm[(arm, init)])
    return {
        "config_freeze_matches": bool(payload["config_freeze"]["matches"]),
        "encoder_74_dim": bool(FEATURES == 74 and DAGGER.FEATURES == 74),
        "feature_widths_74_296_296": bool(WIDTH == {"base74": 74, "dup4": 296, "history4": 296}),
        "training_roots_disjoint_from_eval_roots": bool(not (trained_roots & eval_roots)),
        "training_roots_train_family_only": bool(trained_families <= {TRAIN_FAMILY}),
        "holdout_family_never_trained": bool(trained_families <= {TRAIN_FAMILY}),
        "dev_roots_never_trained": bool(not (trained_roots & dev_roots)),
        "trained_roots": sorted(int(root) for root in trained_roots),
        "panel_denominators_equal_configured_roots": bool(denominators_ok),
        "phases_decisions_sum_equals_used": bool(payload["phases"][1]),
        "cumulative_decisions_within_cap": bool(carried + budget.used <= cap),
        "real_engine_episodes": REAL_ENGINE_EPISODES,
        "torch_threads": 1,
        "base74_reproduction_checked": bool(payload["base_results"] is not None),
        "base74_reproduction_matches": (None if payload["base_results"] is None
                                        else bool(all(payload["base_results"]["per_init"].get(str(init), {}).get("digests_match")
                                                      and payload["base_results"]["per_init"].get(str(init), {}).get("rows_match")
                                                      for init in inits if payload["base_results"]["per_init"].get(str(init))))),
        "wiring_audit_passed": bool((payload.get("wiring") or {}).get("passed")),
        "wiring_audit_all_requested_present": bool((payload.get("wiring") or {}).get("all_requested_checks_present")),
        "optimiser_equivalence": "asserted by tests/test_v900_long01.py: fit_policy reproduces B6.fit digests exactly",
    }


def reproduction_block(config: dict, records: dict, inits) -> dict:
    """``base74`` must replay the frozen b7/b6 ``single_best`` weight chain bit for bit."""
    expected = ((config.get("expected") or {}).get("base74_reproduction") or {})
    per_init = expected.get("per_init") or {}
    output = {"source": expected.get("source"), "note": expected.get("note"), "per_init": {}}
    for init in inits:
        want = per_init.get(str(init))
        cell = ((records.get(("base74", init)) or {}).get("cell")) or {}
        measured_rows, measured_digests = cell.get("pool_rows"), cell.get("weights_sha256_chain")
        measured_successes = {family: int(value) for family, value in (cell.get("successes") or {}).items()}
        if not want:
            output["per_init"][str(init)] = {"status": "no_frozen_expectation", "measured_rows": measured_rows,
                                             "measured_digests": measured_digests}
            continue
        output["per_init"][str(init)] = {
            "expected_rows": list(want["pool_rows"]), "measured_rows": measured_rows,
            "rows_match": bool(measured_rows == list(want["pool_rows"])),
            "expected_digests": list(want["digests"]), "measured_digests": measured_digests,
            "digests_match": bool(measured_digests == list(want["digests"])),
            "expected_successes": want.get("successes"), "measured_successes": measured_successes,
            "successes_match": bool(measured_successes == want.get("successes")),
            "expected_panel_decisions": want.get("panel_decisions"),
            "measured_panel_decisions": int(cell.get("decisions") or 0)}
    checked = [item for item in output["per_init"].values() if item.get("status") != "no_frozen_expectation"]
    output["reproduced"] = bool(checked and all(item["rows_match"] and item["digests_match"] for item in checked))
    output["successes_reproduced"] = bool(checked and all(item.get("successes_match") for item in checked))
    output["panel_decisions_match"] = bool(checked and all(item.get("measured_panel_decisions") == item.get("expected_panel_decisions")
                                                          for item in checked))
    return output


def safe_block(name: str, function, log: Log, fallback=None):
    """Run an optional analysis block; a failure must not destroy the batch's main evidence."""
    try:
        return function()
    except Exception as error:  # pragma: no cover - defensive
        log(f"{name} failed: {type(error).__name__}: {error}")
        return {"status": f"error: {type(error).__name__}: {error}",
                "fallback": fallback if isinstance(fallback, (str, int, float, bool, type(None))) else None}


def run_command(args) -> int:
    config, config_sha, config_path = load_config(args.config)
    batch = str(config.get("batch"))
    out_path = Path(args.out)
    run_dir = Path(args.run_dir) if args.run_dir else out_path.parent
    run_dir.mkdir(parents=True, exist_ok=True), out_path.parent.mkdir(parents=True, exist_ok=True)
    config["_run_dir"] = str(run_dir)
    log = Log(args.quiet)
    torch.set_num_threads(1)
    started = time.perf_counter()
    spec = router(config)
    quick = bool(args.quick)
    train_roots = tuple(spec["train_roots"][:QUICK_TRAIN_ROOTS]) if quick else tuple(spec["train_roots"])
    eval_roots = tuple(spec["eval_roots"][:QUICK_EVAL_ROOTS]) if quick else tuple(spec["eval_roots"])
    inits = tuple(spec["inits"][:1]) if quick else tuple(spec["inits"])
    arms = tuple(spec["arms"])
    families = tuple(spec["eval_families"])
    frozen = config_freeze(config)
    inventory = roots_inventory(config, config_sha)
    write_json(run_dir / "roots.json", inventory)

    # batch c2 may open the reserved verification roots exactly once
    open_once = config.get("open_once") or {}
    marker = run_dir / str(open_once.get("marker") or "opened.json")
    if open_once.get("refuse_second_open") and marker.exists():
        message = f"refusing to open {spec['eval_key']} a second time: {marker.name} already exists"
        log(message)
        print(json.dumps({"out": str(out_path), "error": message}, ensure_ascii=False))
        return 2
    if open_once.get("refuse_second_open"):
        write_json(marker, {"ticket": TICKET, "batch": batch, "roots_key": spec["eval_key"],
                            "roots": [int(root) for root in eval_roots], "count": len(eval_roots),
                            "config_path": str(config.get("_path")), "config_sha256": config_sha,
                            "command": " ".join(sys.argv), "opened_utc": utc_now()})

    cap = min(int((config.get("budget") or {}).get("limit_decisions") or 0),
              int((config.get("budget") or {}).get("batch_cap_decisions") or 0))
    carried = carried_decisions(run_dir)
    budget = DAGGER.Budget(max(0, cap - carried))
    state = {"train_roots": train_roots, "train_family": spec["train_family"], "rounds": spec["rounds"],
             "rollout_roots": spec["rollout_roots"], "training_families": set(),
             "training_decisions": 0}
    payload, aborted = None, None
    refusal = None
    try:
        wiring = wiring_audit(config, budget, log)
        write_json(run_dir / "wiring_audit.json", wiring)
        base_blocks = []
        if trains_here(config):
            with budget.phases("collect:train"):
                for root in train_roots:
                    block = teacher_episode(root, TRAIN_FAMILY, budget)
                    base_blocks.append({"root": block["root"], "family": block["family"],
                                        "obs": block["obs"], "labels": block["labels"]})
            state["training_families"].add(TRAIN_FAMILY)
            state["training_decisions"] += int(sum(len(block["labels"]) for block in base_blocks))
            log(f"teacher demonstrations: {len(base_blocks)} roots, "
                f"{sum(len(block['labels']) for block in base_blocks)} decisions")
        references = reference_block(config, budget, eval_roots, families, log)
        chains, records, cells_by_arm, skipped = {}, {}, {}, []
        chain_floor = int(state["rounds"]) * int(state["rollout_roots"]) * CAP
        panel_floor = len(eval_roots) * len(families) * CAP
        reserve = 4 * CAP + 12
        if trains_here(config):
            for init in inits:
                for arm in arms:
                    need = chain_floor + panel_floor + reserve
                    if budget.remaining < need:
                        skipped.append({"block": f"{arm}@{init}", "reason": "budget",
                                        "remaining": int(budget.remaining), "needed_floor": int(need)})
                        log(f"skip {arm}@{init}: remaining {budget.remaining} < floor {need}")
                        continue
                    chains[(arm, init)] = train_arm(config, arm, init, base_blocks, budget, quick, log, state)
        else:
            frozen_pack = load_freeze(config)
            if frozen_pack["failures"]:
                raise RuntimeError(f"frozen weights failed verification: {frozen_pack['failures']}")
            for init in inits:
                for arm in arms:
                    item = frozen_pack["items"].get((arm, init))
                    if item is None:
                        raise RuntimeError(f"freeze has no weights for {arm}@{init}")
                    chains[(arm, init)] = {**item, "pool_rows": list(item["pool_rows"]),
                                           "weights_sha256_chain": list(item["weights_sha256_chain"])}
            log(f"loaded frozen weights from {frozen_pack['source_dir']} ({len(frozen_pack['items'])} items)")
        for init in inits:
            for arm in arms:
                if (arm, init) not in chains:
                    skipped.append({"block": f"panel:{arm}@{init}", "reason": "no chain (budget)"})
                    continue
                chain = chains[(arm, init)]
                panel = evaluate_cell(chain["model"], KIND[arm], eval_roots, families, budget,
                                      spec["record_actions"], f"panel:{arm}@{init}")
                if panel["status"] != "ok":
                    log(f"panel {arm}@{init} incomplete: {panel['status']}")
                record = {"cell": cell_record(arm, init, chain, panel, families, eval_roots, config, batch),
                          "panel": panel}
                cells_by_arm[(arm, init)] = panel["cells"]
                records[(arm, init)] = record
                write_json(run_dir / "cells" / f"{arm}_{init}.json", record["cell"])
                log(f"panel {arm}@{init}: " + ", ".join(
                    f"{family}={panel['cells'].get(family, {}).get('successes')}/{panel['cells'].get(family, {}).get('denominator')}"
                    for family in families))
        localization = safe_block("localization",
                                  lambda: localization_block(config, records, chains, cells_by_arm, inits, budget, log),
                                  log) if (config.get("evaluation") or {}).get("localization", {}).get("enabled") \
            else {"status": "disabled_by_config"}
        equivalence = safe_block("equivalence_probe",
                                 lambda: equivalence_block(chains, inits, arms, train_roots, budget), log)
        payload = {"wiring": wiring, "base_blocks": base_blocks, "references": references,
                   "chains": chains, "cells_by_arm": cells_by_arm, "records": records,
                   "eval_roots": eval_roots, "inits": inits, "arms": arms, "families": families,
                   "training_families": state["training_families"],
                   "training_decisions": int(state["training_decisions"]),
                   "config_freeze": frozen, "localization": localization, "equivalence": equivalence,
                   "skipped": skipped,
                   "base_results": reproduction_block(config, records, inits) if trains_here(config) else None}
    except DAGGER.BudgetExceeded as error:
        aborted = f"BudgetExceeded: {error}"
    except Exception as error:  # a broken or aborted run is still booked below
        aborted = f"{type(error).__name__}: {error}"
        refusal = aborted
    elapsed = time.perf_counter() - started
    phases, phase_sum_ok = budget.report_phases()
    entry = {"stage": str(args.stage), "out": out_path.name, "decisions": int(budget.used),
             "episodes": int(budget.episodes), "wall_clock_seconds": round(elapsed, 3),
             "inits": [int(init) for init in inits], "arms": list(arms), "quick": bool(quick),
             "aborted": aborted, "generated_utc": utc_now()}
    ledger = append_ledger(run_dir, entry)
    budget_block = {"limit_decisions": int((config.get("budget") or {}).get("limit_decisions") or 0),
                    "batch_cap_decisions": cap, "carried_decisions": carried,
                    "decisions_used": int(budget.used), "episodes": int(budget.episodes),
                    "cumulative_decisions": int(carried + budget.used), "decisions_remaining": int(budget.remaining),
                    "ledger_entries": len(ledger["entries"]), "ledger_decisions_total": int(ledger["decisions_total"]),
                    "by_phase": {key: int(value) for key, value in sorted(budget.by_phase.items())},
                    "phase_seconds": {key: round(float(value), 3) for key, value in sorted(budget.times.items())},
                    "cpu_minutes_limit": int((config.get("budget") or {}).get("cpu_minutes") or 0),
                    "wall_clock_seconds": round(elapsed, 3), "entry": entry,
                    "ledger_path": str((run_dir / "ledger.json").as_posix())}
    if payload is None:
        write_json(out_path, {"schema": SCHEMA, "batch": batch, "tool": TOOL, "aborted": aborted,
                              "budget": budget_block, "roots": inventory,
                              "cells_landed": sorted(path.stem for path in (run_dir / "cells").glob("*.json"))
                              if (run_dir / "cells").exists() else []})
        if not args.quiet:
            print(json.dumps({"out": str(out_path), "aborted": aborted, "decisions_used": budget.used,
                              "carried": carried}, ensure_ascii=False, indent=1))
        return 1

    # --- assemble the report -------------------------------------------------
    cells_by_arm = payload["cells_by_arm"]
    table = success_table(cells_by_arm, arms, inits, families)
    passes = {}
    for left, right in (("history4", "dup4"), ("history4", "base74"), ("base74", "history4")):
        passes[f"{left}_minus_{right}"] = {
            str(init): flips_block(cells_by_arm.get((left, init)) or {}, cells_by_arm.get((right, init)) or {},
                                   families) for init in inits}
    divergences = {}
    for init in inits:
        history, duplicate = payload["records"].get(("history4", init)), payload["records"].get(("dup4", init))
        if history and duplicate:
            divergences[str(init)] = safe_block(f"first_divergence@{init}",
                                                lambda h=history, d=duplicate, i=init: divergence_block(
                                                    h["panel"]["actions"], d["panel"]["actions"],
                                                    cells_by_arm[("history4", i)], cells_by_arm[("dup4", i)]), log)
    dependence = {}
    for init in inits:
        chain = payload["chains"][("history4", init)]
        panel = payload["records"][("history4", init)]["panel"]
        if panel["cells"]:
            dependence[str(init)] = safe_block(f"history_dependence@{init}",
                                               lambda p=panel, m=chain["model"]: history_dependence(p, m, families), log)
    localization = payload["localization"]
    equivalence = payload["equivalence"]
    freeze_payload = (safe_block("freeze_weights",
                                 lambda: freeze_weights(config, payload["chains"], run_dir, log), log)
                      if (config.get("freeze") or {}).get("write") else None)
    gate = gate_block(config, cells_by_arm, inits, families)
    phases, phase_sum_ok = budget.report_phases()
    payload["phases"] = (phases, phase_sum_ok)
    hard = hard_conditions(config, payload, budget, carried, cap, cells_by_arm, inits)
    hard["freeze_written"] = (None if freeze_payload is None
                              else bool((freeze_payload.get("items") or {}) and not freeze_payload.get("status")))
    hard["localization_status"] = str((payload.get("localization") or {}).get("status"))
    hard["equivalence_status"] = ("passed" if (payload.get("equivalence") or {}).get("passed")
                                  else str((payload.get("equivalence") or {}).get("status") or "not_passed"))
    ledger = {"entries": read_ledger(run_dir / "ledger.json"),
              "decisions_total": int(sum(int(item.get("decisions") or 0) for item in read_ledger(run_dir / "ledger.json")))}
    result = {
        "schema": SCHEMA, "ticket": TICKET, "batch": batch, "tool": TOOL,
        "generated_utc": utc_now(), "command": " ".join(sys.argv),
        "host": {"platform": platform.platform(), "python": platform.python_version(),
                 "torch": torch.__version__, "numpy": np.__version__, "torch_threads": 1},
        "config": {"path": str(config.get("_path")), "sha256": config_sha, "frozen": frozen,
                   "engine": "original training arena only; zero TH08 episodes, no asset read"},
        "run": {"quick": bool(quick), "stage": str(args.stage), "inits": [int(init) for init in inits],
                "arms": list(arms), "families": list(families), "train_roots": [int(root) for root in train_roots],
                "eval_roots": [int(root) for root in eval_roots], "eval_roots_key": spec["eval_key"],
                "rounds": spec["rounds"] if not quick else QUICK_ROUNDS,
                "train_family": spec["train_family"], "trained_here": trains_here(config)},
        "roots": inventory,
        "design": {"arms": frozen["arms"], "teacher": "geometry_no_goal (B6.teacher_action)",
                   "stack_depth": STACK, "history_rule": "t=0 -> [o0,o0,o0,o0]; t>=3 -> [o_{t-3}..o_t]; cleared per episode",
                   "learner": {"optimizer": "Adam", "lr": LR, "batch": BATCH, "loss": "cross_entropy",
                               "hidden": list(HIDDEN), "updates_per_fit": UPDATES,
                               "dagger_rounds": spec["rounds"], "rollout_roots_per_round": spec["rollout_roots"]}},
        "wiring_audit": payload["wiring"],
        "references": payload["references"],
        "base_datasets": {arm: {"width": int(WIDTH[arm]), "rows": int(len(build_blocks(payload["base_blocks"], KIND[arm])[1])),
                                "labels": DAGGER.label_view(build_blocks(payload["base_blocks"], KIND[arm])[1])}
                          for arm in arms} if payload["base_blocks"] else {},
        "chains": {f"{arm}@{init}": {key: value for key, value in payload["chains"][(arm, init)].items()
                                     if key not in ("model", "actions_by_family")}
                   for (arm, init) in payload["chains"]},
        "table": table, "flips": passes, "first_divergence": divergences,
        "history_dependence": dependence, "localization": localization,
        "equivalence": equivalence, "freeze": freeze_payload, "gate": gate,
        "reproduction": payload["base_results"],
        "blocks_skipped_for_budget": payload.get("skipped") or [],
        "hard_conditions": hard, "phases": phases,
        "ledger": {"path": str((run_dir / "ledger.json").as_posix()), "decisions_total": int(ledger["decisions_total"]),
                   "entries": ledger["entries"]},
        "budget": budget_block,
    }
    write_json(out_path, result)
    if not args.quiet:
        print(json.dumps({"out": str(out_path), "table": table, "decisions_used": budget.used, "carried": carried,
                          "cumulative": carried + budget.used, "reproduced": (payload["base_results"] or {}).get("reproduced"),
                          "wiring_ok": payload["wiring"]["passed"], "gate": gate.get("one_sentence"),
                          "wall_seconds": round(elapsed, 3)}, ensure_ascii=False, indent=1))
    if refusal:
        log(refusal)
        return 1
    return 0


def success_table(cells_by_arm: dict, arms, inits, families) -> dict:
    """``{arm: {init: {family: successes}}}`` straight from the landed cells."""
    table = {}
    for arm in arms:
        table[arm] = {}
        for init in inits:
            store = cells_by_arm.get((arm, init)) or {}
            table[arm][str(init)] = {family: int(store[family]["successes"])
                                     for family in families if family in store}
    return table


def cell_record(arm: str, init: int, chain: dict, panel: dict, families, eval_roots, config: dict, batch: str) -> dict:
    """One arm x init: closed loop, per-root rows, weight identity and pool accounting."""
    cells = panel["cells"]
    record = {"schema": CELL_SCHEMA, "batch": batch, "arm": arm, "init": int(init), "task": TASK,
              "status": panel["status"], "features": int(chain["features"]), "hidden": list(chain["hidden"]),
              "updates_per_fit": int(chain["updates_per_fit"]),
              "parameters": int(chain.get("parameters") or 0),
              "pool_rows": [int(value) for value in chain.get("pool_rows") or []],
              "weights_sha256_chain": list(chain.get("weights_sha256_chain") or []),
              "model_digest": str(chain.get("model_digest") or ""),
              "top1_17": rounded(chain.get("top1_17"), 6), "top1_18": rounded(chain.get("top1_18"), 6),
              "fit_seconds": rounded(chain.get("fit_seconds"), 4),
              "resume": list(chain.get("resume") or []),
              "successes": {family: int(cells[family]["successes"]) for family in families if family in cells},
              "denominator": {family: int(cells[family]["denominator"]) for family in families if family in cells},
              "mean_frames": {family: rounded(cells[family]["mean_frames"], 3) for family in families if family in cells},
              "median_frames": {family: rounded(cells[family]["median_frames"], 3) for family in families if family in cells},
              "decisions": int(sum(cells[family]["decisions"] for family in families if family in cells)),
              "eval_roots": [int(root) for root in eval_roots],
              "rows": {family: [{key: value for key, value in row.items() if key != "action_histogram"}
                                for row in cells[family]["rows"]] for family in families if family in cells},
              "action_histograms": {family: list(cells[family]["action_histogram"]) for family in families if family in cells},
              "actions": panel["actions"],
              "first_death": {family: {key: value for key, value in DAGGER.first_death_stats({family: cells[family]})[family].items()}
                              for family in families if family in cells}}
    return record


# ---------------------------------------------------------------------------
# verify
# ---------------------------------------------------------------------------
def verify_command(args) -> int:
    config, config_sha, config_path = load_config(args.config)
    batch = str(config.get("batch"))
    run_dir = Path(args.run_dir)
    checks, failures = [], []

    def check(name: str, passed: bool, detail=None) -> None:
        checks.append({"check": name, "passed": bool(passed), "detail": detail})
        if not passed:
            failures.append(name)

    main_path = run_dir / f"long01_{batch}.json"
    check("main_report_exists", main_path.exists(), str(main_path.as_posix()))
    check("roots_manifest_exists", (run_dir / "roots.json").exists(), str((run_dir / "roots.json").as_posix()))
    check("ledger_exists", (run_dir / "ledger.json").exists(), str((run_dir / "ledger.json").as_posix()))
    check("wiring_audit_exists", (run_dir / "wiring_audit.json").exists(), str((run_dir / "wiring_audit.json").as_posix()))
    if not main_path.exists():
        return finish_verify(run_dir, config, checks, failures, None)
    report = read_json(main_path)
    check("config_sha256_matches_report", str(report.get("config", {}).get("sha256")) == config_sha,
          {"report": report.get("config", {}).get("sha256"), "recomputed": config_sha})
    spec = router(config)
    quick = bool((report.get("run") or {}).get("quick"))
    expected_eval_roots = int((report.get("run") or {}).get("eval_roots") and len(report["run"]["eval_roots"]) or 0)
    inits = [int(init) for init in (report.get("run") or {}).get("inits") or []]
    arms = [str(arm) for arm in (report.get("run") or {}).get("arms") or []]
    families = [str(family) for family in (report.get("run") or {}).get("families") or list(FAMILIES)]
    if quick:
        check("not_a_quick_run", False, "quick runs are pilots: the denominators cannot be complete")
    else:
        check("not_a_quick_run", True)
    check("configured_eval_roots_used", expected_eval_roots == len(spec["eval_roots"]),
          {"report": expected_eval_roots, "configured": len(spec["eval_roots"]), "eval_roots_key": spec["eval_key"]})
    check("configured_inits_used", sorted(inits) == sorted(int(init) for init in spec["inits"]),
          {"report": inits, "configured": list(spec["inits"])})
    check("configured_arms_used", sorted(arms) == sorted(spec["arms"]), {"report": arms, "configured": list(spec["arms"])})

    # recompute every closed-loop summary from the raw per-root rows
    cells_by_arm, recomputed = {}, {}
    for arm in arms:
        for init in inits:
            path = run_dir / "cells" / f"{arm}_{init}.json"
            if not path.exists():
                check(f"cell_exists:{arm}@{init}", False, str(path.as_posix()))
                continue
            cell = read_json(path)
            check(f"cell_exists:{arm}@{init}", True)
            successes, denominators, rows_total = {}, {}, 0
            problems = []
            for family in families:
                rows = (cell.get("rows") or {}).get(family) or []
                roots = [int(row.get("root", row.get("seed"))) for row in rows]
                successes[family] = int(sum(int(bool(row["success"])) for row in rows))
                denominators[family] = int(len(rows))
                rows_total += len(rows)
                if len(set(roots)) != len(roots):
                    problems.append(f"{family}: duplicate roots")
                if sorted(roots) != sorted(spec["eval_roots"]):
                    problems.append(f"{family}: roots {sorted(roots)} != configured {sorted(spec['eval_roots'])}")
                if int((cell.get("successes") or {}).get(family, -1)) != successes[family]:
                    problems.append(f"{family}: stored successes {cell.get('successes', {}).get(family)} != recomputed {successes[family]}")
                if int((cell.get("denominator") or {}).get(family, -1)) != denominators[family]:
                    problems.append(f"{family}: stored denominator {cell.get('denominator', {}).get(family)} != recomputed {denominators[family]}")
                for row in rows:
                    if not row.get("success") and row.get("first_death_frame") is None:
                        problems.append(f"{family}: failed root {row.get('root')} has no first_death_frame")
            check(f"denominator_and_success_recompute:{arm}@{init}", not problems, problems)
            cells_by_arm[(arm, init)] = {family: {"rows": (cell.get("rows") or {}).get(family) or [],
                                                  "successes": successes[family], "denominator": denominators[family]}
                                         for family in families}
            recomputed[f"{arm}@{init}"] = {"successes": successes, "denominator": denominators, "rows": rows_total,
                                           "pool_rows": cell.get("pool_rows"),
                                           "weights_sha256_chain": cell.get("weights_sha256_chain")}

    # paired differences and the gate are recomputed from rows, not read from the report
    recomputed_gate = gate_block(config, cells_by_arm, inits, families) if cells_by_arm else {"adjudicated": False}
    stored_gate = report.get("gate") or {}
    if recomputed_gate.get("adjudicated"):
        same = {str(init): (bool((recomputed_gate["per_init"].get(str(init)) or {}).get("passes_all"))
                            == bool((stored_gate.get("per_init", {}).get(str(init)) or {}).get("passes_all")))
                for init in inits}
        check("gate_recompute_matches_report", all(same.values()), same)
        check("gate_passed_recompute_matches_report", bool(recomputed_gate.get("passed")) == bool(stored_gate.get("passed")),
              {"recomputed": recomputed_gate.get("passed"), "report": stored_gate.get("passed")})
    else:
        check("gate_not_adjudicated_in_this_batch", not stored_gate.get("adjudicated"),
              {"recomputed": recomputed_gate.get("reason"), "report": stored_gate.get("reason")})

    # weight identity: freeze files if this batch froze them, else the freeze source
    freeze_spec = config.get("freeze") or {}
    freeze_dir = (run_dir / str(freeze_spec.get("path") or "freeze")) if freeze_spec.get("write") \
        else Path(str(freeze_spec.get("read_from") or ""))
    if freeze_dir and str(freeze_dir) and (REPO / freeze_dir).exists() and not freeze_dir.is_absolute():
        freeze_dir = REPO / freeze_dir
    if str(freeze_spec.get("write") or freeze_spec.get("read_from") or ""):
        manifest_path = Path(freeze_dir) / "freeze.json"
        check("freeze_manifest_exists", manifest_path.exists(), str(manifest_path.as_posix()))
        if manifest_path.exists():
            manifest = read_json(manifest_path)
            shas, digests = {}, {}
            for key, item in (manifest.get("items") or {}).items():
                path = Path(freeze_dir) / str(item["file"])
                shas[key] = (sha256_file(path) == str(item["file_sha256"])) if path.exists() else False
                if path.exists():
                    model = build_model(int(item["features"]), item["hidden"])
                    model.load_state_dict(torch.load(path, weights_only=True))
                    model.eval()
                    digests[key] = bool(DAGGER.model_digest(model) == str(item["model_digest"]))
                else:
                    digests[key] = False
            check("freeze_file_sha256_recomputed", all(shas.values()) and bool(shas), shas)
            check("freeze_model_digest_recomputed", all(digests.values()) and bool(digests), digests)
            if not freeze_spec.get("write"):
                check("frozen_weights_cover_every_cell",
                      all(f"{arm}@{init}" in (manifest.get("items") or {}) for arm in arms for init in inits),
                      {"expected": [f"{arm}@{init}" for arm in arms for init in inits]})
    # budget and ledger
    budget = report.get("budget") or {}
    ledger = read_json(run_dir / "ledger.json") if (run_dir / "ledger.json").exists() else {"entries": []}
    check("ledger_total_equals_report_used",
          int(ledger.get("decisions_total") or 0) == int(budget.get("ledger_decisions_total") or -1),
          {"ledger": ledger.get("decisions_total"), "report": budget.get("ledger_decisions_total")})
    cap = int((config.get("budget") or {}).get("batch_cap_decisions") or 0)
    check("cumulative_decisions_within_cap", int(budget.get("cumulative_decisions") or 0) <= cap,
          {"cumulative": budget.get("cumulative_decisions"), "cap": cap})
    # wiring and reproduction
    check("wiring_audit_passed", bool((report.get("wiring_audit") or {}).get("passed")),
          [{"check": item["check"], "passed": item["passed"]} for item in
           (report.get("wiring_audit") or {}).get("checks") or []])
    reproduction = report.get("reproduction")
    if reproduction:
        check("base74_reproduction_checked", True, {"reproduced": reproduction.get("reproduced")})
    else:
        check("base74_reproduction_absent_but_batch_does_not_train", not bool((report.get("run") or {}).get("trained_here")),
              {"trained_here": (report.get("run") or {}).get("trained_here")})
    return finish_verify(run_dir, config, checks, failures, {"recomputed": recomputed,
                                                            "gate": recomputed_gate, "report": main_path.name})


def finish_verify(run_dir: Path, config: dict, checks, failures, detail) -> int:
    evidence = {"passed": bool(not failures), "checks": checks, "failures": list(failures)}
    gate = (detail or {}).get("gate") or {"adjudicated": False, "reason": "no recomputed gate",
                                          "passed": None, "one_sentence": "the gate could not be recomputed"}
    payload = {"schema": VERIFY_SCHEMA, "ticket": TICKET, "batch": str(config.get("batch")),
               "config_path": str(config.get("_path")), "run_dir": str(run_dir.as_posix()),
               "generated_utc": utc_now(), "command": " ".join(sys.argv),
               "evidence_completeness": evidence, "capability_gate": gate,
               "detail": {key: value for key, value in (detail or {}).items() if key != "gate"}}
    write_json(Path(run_dir) / "verify.json", payload)
    summary = {"gate": {"adjudicated": gate.get("adjudicated"), "passed": gate.get("passed"),
                        "one_sentence": gate.get("one_sentence") or gate.get("reason")},
               "evidence_completeness": {"passed": evidence["passed"], "checks": len(checks),
                                         "failures": evidence["failures"]},
               "verify_path": str((Path(run_dir) / "verify.json").as_posix())}
    print(json.dumps(plain(summary), ensure_ascii=False, indent=1))
    return 0 if evidence["passed"] else 1


def localize_command(args) -> int:
    """Re-run only the localization analysis of a finished batch, from its landed cells and freeze."""
    config, config_sha, _path = load_config(args.config)
    batch = str(config.get("batch"))
    run_dir = Path(args.run_dir)
    log = Log(args.quiet)
    torch.set_num_threads(1)
    report = read_json(run_dir / f"long01_{batch}.json")
    arms = [str(arm) for arm in (report.get("run") or {}).get("arms") or []]
    inits = [int(init) for init in (report.get("run") or {}).get("inits") or []]
    cells_by_arm, records = {}, {}
    for arm in arms:
        for init in inits:
            path = run_dir / "cells" / f"{arm}_{init}.json"
            if not path.exists():
                continue
            cell = read_json(path)
            cells_by_arm[(arm, init)] = {family: {"rows": rows, "successes": int(cell["successes"][family]),
                                                 "denominator": int(cell["denominator"][family])}
                                         for family, rows in (cell.get("rows") or {}).items()}
            records[(arm, init)] = {"panel": {"actions": cell.get("actions") or {}}}
    frozen = load_freeze(config, source=run_dir / str((config.get("freeze") or {}).get("path") or "freeze"))
    if frozen["failures"]:
        raise RuntimeError(f"frozen weights failed verification: {frozen['failures']}")
    chains = {key: frozen["items"][key] for key in frozen["items"]
              if key[0] in arms and int(key[1]) in inits}
    cap = min(int((config.get("budget") or {}).get("limit_decisions") or 0),
              int((config.get("budget") or {}).get("batch_cap_decisions") or 0))
    carried = carried_decisions(run_dir)
    budget = DAGGER.Budget(max(0, cap - carried))
    started = time.perf_counter()
    aborted, result = None, None
    try:
        result = localization_block(config, records, chains, cells_by_arm, inits, budget, log)
    except Exception as error:  # booked below either way
        aborted = f"{type(error).__name__}: {error}"
    elapsed = time.perf_counter() - started
    entry = {"stage": str(args.stage), "out": "localization.json", "decisions": int(budget.used),
             "episodes": int(budget.episodes), "wall_clock_seconds": round(elapsed, 3),
             "inits": [int(init) for init in inits], "arms": list(arms), "quick": False, "aborted": aborted,
             "note": "localization-only re-analysis of an existing batch: no training and no panel", "generated_utc": utc_now()}
    ledger = append_ledger(run_dir, entry)
    payload = {"schema": "v900.long01.localization/1", "ticket": TICKET, "batch": batch,
               "config_path": str(config.get("_path")), "config_sha256": config_sha,
               "source_report": f"long01_{batch}.json", "aborted": aborted, "result": result,
               "decisions_used": int(budget.used), "carried_decisions": carried,
               "cumulative_decisions": int(carried + budget.used),
               "ledger_total": int(ledger["decisions_total"]), "wall_clock_seconds": round(elapsed, 3),
               "generated_utc": utc_now(), "command": " ".join(sys.argv)}
    write_json(run_dir / "localization.json", payload)
    if not args.quiet:
        print(json.dumps({"out": str((run_dir / 'localization.json').as_posix()), "aborted": aborted,
                          "status": (result or {}).get("status"),
                          "disagreeing_pairs": (result or {}).get("disagreeing_pairs"),
                          "replayed_pairs": (result or {}).get("replayed_pairs"),
                          "decisions_used": int(budget.used)}, ensure_ascii=False, indent=1))
    return 1 if aborted else 0


def book_command(args) -> int:
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    entry = {"stage": str(args.stage), "out": None, "decisions": int(args.decisions),
             "episodes": int(args.episodes or 0), "wall_clock_seconds": 0.0, "inits": [], "arms": [],
             "quick": True, "aborted": None, "note": str(args.note or ""), "booked_by": "book",
             "generated_utc": utc_now()}
    ledger = append_ledger(run_dir, entry)
    print(json.dumps({"ledger": str(ledger_path_for(run_dir).as_posix()),
                      "decisions_total": ledger["decisions_total"]}, ensure_ascii=False))
    return 0


def audit_roots_command(args) -> int:
    config, config_sha, _path = load_config(args.config)
    inventory = roots_inventory(config, config_sha)
    write_json(Path(args.out), inventory)
    print(json.dumps({"out": str(Path(args.out).as_posix()), "groups": {name: group["count"] for name, group in inventory["groups"].items()},
                      "mutual_exclusion_all_passed": inventory["mutual_exclusion_all_passed"]}, ensure_ascii=False))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    run_parser = sub.add_parser("run", help="execute one frozen batch")
    run_parser.add_argument("--config", required=True)
    run_parser.add_argument("--out", required=True)
    run_parser.add_argument("--run-dir", default=None)
    run_parser.add_argument("--stage", default="main")
    run_parser.add_argument("--quick", action="store_true")
    run_parser.add_argument("--quiet", action="store_true")
    verify_parser = sub.add_parser("verify", help="recompute a batch from its raw per-root rows")
    verify_parser.add_argument("--config", required=True)
    verify_parser.add_argument("--run-dir", required=True)
    verify_parser.add_argument("--quiet", action="store_true")
    book_parser = sub.add_parser("book", help="book out-of-band decisions into a batch ledger")
    book_parser.add_argument("--run-dir", required=True)
    book_parser.add_argument("--stage", required=True)
    book_parser.add_argument("--decisions", type=int, required=True)
    book_parser.add_argument("--episodes", type=int, default=0)
    book_parser.add_argument("--note", default="")
    roots_parser = sub.add_parser("audit-roots", help="write the expanded root manifest and lineage checks")
    roots_parser.add_argument("--config", required=True)
    roots_parser.add_argument("--out", required=True)
    localize_parser = sub.add_parser("localize", help="re-run only the localization analysis of a finished batch")
    localize_parser.add_argument("--config", required=True)
    localize_parser.add_argument("--run-dir", required=True)
    localize_parser.add_argument("--stage", default="localize")
    localize_parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    if args.command == "run":
        return run_command(args)
    if args.command == "verify":
        return verify_command(args)
    if args.command == "localize":
        return localize_command(args)
    if args.command == "book":
        return book_command(args)
    if args.command == "audit-roots":
        return audit_roots_command(args)
    parser.error(f"unknown command {args.command!r}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
