"""WP04.1/WP04.2 — the behaviour-cloning trainer on D410-S1 (v4.1.0).

WP04.0 (:mod:`touhou_rl.v410.student.diagnostics`) measured the label signal on
D410-S1 and found that the teacher's *verified* support is exactly one candidate
on every row, so a KL/set soft target degenerates to a one-hot cross entropy on
S1 and the shape of any soft target is ~98 % the unverified 5.0 discount rather
than the teacher's geometry.  WP04.1 therefore **pre-registered** the label rule
and the step budget *before* training, then ran the smallest possible trainer
that could show the link works at all:

===============  ==============================================================
primary target   ``chosen_plan.first_action`` as a one-hot cross entropy
soft target      **false** (no KL, no verified-support distribution, no tau)
bomb auxiliary   BCE on the row's ``bomb`` label, weight ``0.0`` (B0/B2) / ``0.5`` (B1/B3)
unknown          **diagnostic only** — never a negative label, never a weight
query/survival   **diagnostic only** — they are not read by the loss at all
split            whole seeds, 70/15/15: train 1-14, val 15-17, test 18-20
budget           20 epochs, batch 128, ``steps_per_epoch = ceil(train/128)``,
                 run every step, AdamW 3e-4 / wd 1e-4 / grad clip 5.0
model            B0 = the WP04.0 ``ProbeNet`` (731,802 parameters);
                 B1 = B0 + a 129-parameter bomb head (731,931) and the aux loss;
                 B2 = the canonical ``model_v3.StudentV3`` spatial student adapted
                 to this label rule (2,600,951 parameters, no aux head);
                 B3 = B2 + a 513-parameter binary bomb head (2,601,464) and the
                 aux loss at weight 0.5
===============  ==============================================================

**Two layers, one label rule.**  The WP04.1 smoke layer (``ARMS`` / ``arm_spec``
/ ``build_model`` / ``train_arm`` / ``assemble_smoke`` / ``--arm`` / ``--assemble``)
stays frozen at B0/B1 and *refuses* B2/B3, because that contract is what the
WP04.1 evidence and its test suite pin.  The WP04.2 layer
(``FORMAL_ARMS`` / ``formal_arm_spec`` / ``build_formal_model`` / ``train_run`` /
``run_matrix`` / ``assemble_arms`` / ``--arms`` / ``--assemble-arms``) trains the
pre-registered four-arm matrix B0/B1/B2/B3 x seeds 0/1/2 x 20 epochs, sharing the
same data adapters, loss, metrics and evaluator.  Nothing here reads the test
split, launches the game, collects data or connects to the engine.

Command line (WP04.1 smoke)::

    python -m touhou_rl.v410.student.bc --arm B0 --seed 0 --epochs 1 \
        --out .tmp_v410_wp04_bc/b0_s0.json

    python -m touhou_rl.v410.student.bc --assemble \
        .tmp_v410_wp04_bc/b0_s0.json .tmp_v410_wp04_bc/b1_s0.json \
        --out Document/Update/Alpha/v4.1.0/evidence/WP04/bc_smoke.json

Command line (WP04.2 four-arm matrix)::

    python -m touhou_rl.v410.student.bc --arms B0 B1 B2 B3 --seeds 0 1 2 \
        --epochs 20 --workdir .tmp_v410_wp04_arms --runs-dir .tmp_v410_wp04_arms

    python -m touhou_rl.v410.student.bc --assemble-arms \
        .tmp_v410_wp04_arms/*_s*.json \
        --out Document/Update/Alpha/v4.1.0/evidence/WP04/arms.json
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from touhou_rl.v410.student import s1_data
from touhou_rl.v410.student.diagnostics import (
    DEFAULT_CONFIG as DIAG_DEFAULT_CONFIG,
    ProbeNet,
    device_report,
    grad_norm,
    jsonable,
    resolve_device,
    sha256_file,
    utc_now,
)
from touhou_rl.v410.student.s1_data import (
    ACT_HIST_SHAPE,
    HUD_SHAPE,
    N_ACTIONS,
    PLAY_SHAPE,
    S1DataError,
    ShardPlanes,
    ShardRef,
    pack_batch,
)

# ---------------------------------------------------------------------------
# schemas / defaults / pre-registration constants
# ---------------------------------------------------------------------------
#: Schema of one run JSON (one arm x one seed x N epochs).
SCHEMA_RUN = "v410-wp04-bc-run/1"
#: Schema of the assembled WP04.1 smoke evidence.
SCHEMA_SMOKE = "v410-wp04-bc-smoke/1"
#: Schema written inside every checkpoint.
SCHEMA_CHECKPOINT = "v410-wp04-bc-checkpoint/1"
#: Schema of the pre-registration config (``configs/v410/bc_s1_arm.json``).
SCHEMA_CONFIG = "v410-bc-s1-arm/1"

DEFAULT_AUDIT = "Document/Update/Alpha/v4.1.0/evidence/WP03/s1c_full_audit.json"
DEFAULT_ARM_CONFIG = "configs/v410/bc_s1_arm.json"
DEFAULT_REPO_ROOT = "."
DEFAULT_WORKDIR = ".tmp_v410_wp04_bc"

#: Split fractions, applied to the **seed list** (whole trajectories only).
SPLIT_FRACTIONS: tuple[float, float, float] = (0.70, 0.15, 0.15)
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
#: The frozen split of the 20 D410-S1 train seeds (see ``plan_split``).
SPLIT_SEEDS: dict[str, tuple[int, ...]] = {
    "train": tuple(range(1, 15)),
    "val": (15, 16, 17),
    "test": (18, 19, 20),
}

#: Parameters pinned by the WP04.0 diagnostics run.
B0_PARAMETERS = 731_802
#: Bomb head: ``Linear(trunk=128, 1)`` = 128 + 1 parameters.
BOMB_HEAD_PARAMETERS = 129
B1_PARAMETERS = B0_PARAMETERS + BOMB_HEAD_PARAMETERS

#: Model block of the pre-registration; mirrors ``diagnostics.DEFAULT_CONFIG``.
MODEL_KEYS: tuple[str, ...] = (
    "play_width", "hud_width", "hist_hidden", "readout", "trunk", "groups")

#: Batch size the pre-registration fixes, and the OOM fallback it allows.
DEFAULT_BATCH_SIZE = 128
FALLBACK_BATCH_SIZE = 64
DEFAULT_EVAL_BATCH_SIZE = 128
DEFAULT_EPOCHS = 20
DEFAULT_LR = 3e-4
DEFAULT_WEIGHT_DECAY = 1e-4
DEFAULT_GRAD_CLIP = 5.0

#: The pre-registration, in code.  ``configs/v410/bc_s1_arm.json`` must agree
#: with every field :func:`validate_arm_config` checks; the config is the
#: human-readable artefact and this dict is the fail-closed reference.
PREREGISTRATION: dict[str, Any] = {
    "schema": SCHEMA_CONFIG,
    "wp": "WP04.1",
    "labels": {
        "primary_target": "chosen_onehot_ce",
        "soft_target": False,
        "bomb_aux": "binary_cross_entropy_with_logits",
        "bomb_aux_weight": {"B0": 0.0, "B1": 0.5},
        "unknown_role": "diagnostic_only",
        "unknown_used_as_negative": False,
        "query_status_role": "diagnostic_only",
        "survival_status_role": "diagnostic_only",
        "rows_without_chosen": "excluded_and_counted",
    },
    "split": {
        "by": "seed",
        "fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "shard_atomic": True,
        "train_seeds": list(SPLIT_SEEDS["train"]),
        "val_seeds": list(SPLIT_SEEDS["val"]),
        "test_seeds": list(SPLIT_SEEDS["test"]),
        "test_role": "never_read_in_wp04.1",
    },
    "budget": {
        "epochs": DEFAULT_EPOCHS,
        "batch_size": DEFAULT_BATCH_SIZE,
        "steps_per_epoch": "ceil(train_samples / batch_size)",
        "run_full_epoch": True,
        "optimizer": "AdamW",
        "lr": DEFAULT_LR,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "grad_clip": DEFAULT_GRAD_CLIP,
        "augmentation": False,
        "eval_batch_size": DEFAULT_EVAL_BATCH_SIZE,
        "fallback_batch_size": FALLBACK_BATCH_SIZE,
    },
    "model": {
        "B0": {"class": "touhou_rl.v410.student.diagnostics.ProbeNet",
               "parameters": B0_PARAMETERS, "bomb_head": False},
        "B1": {"class": "touhou_rl.v410.student.bc.BombAuxNet",
               "parameters": B1_PARAMETERS, "bomb_head": True, "base": "B0"},
    },
}


class BCError(ValueError):
    """A WP04.1 input or configuration violates the pre-registered rule."""


class UnsupportedArmError(BCError):
    """The arm exists in the v4.1.0 plan but is outside WP04.1's scope."""


# ---------------------------------------------------------------------------
# arms and models
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ArmSpec:
    """One BC arm: the model, the auxiliary head and the auxiliary weight."""

    name: str
    bomb_aux_weight: float
    bomb_head: bool
    parameters: int
    base: str
    description: str

    @property
    def model_class(self) -> str:
        return ("touhou_rl.v410.student.bc.BombAuxNet" if self.bomb_head
                else "touhou_rl.v410.student.diagnostics.ProbeNet")

    def as_json(self) -> dict[str, Any]:
        return {
            "arm": self.name,
            "base": self.base,
            "model_class": self.model_class,
            "parameters": self.parameters,
            "bomb_head": self.bomb_head,
            "bomb_aux_weight": self.bomb_aux_weight,
            "description": self.description,
        }


ARMS: dict[str, ArmSpec] = {
    "B0": ArmSpec(name="B0", bomb_aux_weight=0.0, bomb_head=False,
                  parameters=B0_PARAMETERS, base="B0",
                  description=("diagnostics ProbeNet (731,802 parameters), chosen "
                               "one-hot CE only; the bomb label is not used")),
    "B1": ArmSpec(name="B1", bomb_aux_weight=0.5, bomb_head=True,
                  parameters=B1_PARAMETERS, base="B0",
                  description=("B0 + a 129-parameter bomb head (731,931 total) and "
                               "the bomb BCE auxiliary loss at weight 0.5")),
}
#: Declared in the v4.1.0 plan, deliberately not trained in this smoke.
OUT_OF_SCOPE_ARMS: dict[str, str] = {
    "B2": "2.6 M-parameter arm: not part of the WP04.1 minimal BC smoke",
    "B3": "2.6 M-parameter arm: not part of the WP04.1 minimal BC smoke",
}


def arm_spec(arm: str) -> ArmSpec:
    """Normalise an arm name and return its spec (fail closed)."""

    key = str(arm).strip().upper()
    if key in ARMS:
        return ARMS[key]
    if key in OUT_OF_SCOPE_ARMS:
        raise UnsupportedArmError(
            f"arm {key} is out of WP04.1 scope ({OUT_OF_SCOPE_ARMS[key]}); "
            f"implemented arms: {sorted(ARMS)}")
    raise UnsupportedArmError(
        f"unknown arm {arm!r}; WP04.1 implements {sorted(ARMS)}")


class BombAuxNet(ProbeNet):
    """B0 plus one auxiliary logit read from the same 128-d trunk.

    The move head is exactly the parent's (``trunk`` -> ``18``); the auxiliary
    head is ``Linear(trunk, 1)``, i.e. 129 extra parameters.  ``forward`` keeps
    the parent's signature and output so the two arms differ only in the extra
    head and the auxiliary loss.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.bomb_head = nn.Linear(int(self.config["trunk"]), 1)

    def forward_heads(self, play: torch.Tensor, hud: torch.Tensor,
                      act_hist: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return ``(move_logits (B,18), bomb_logits (B,))``."""

        if play.ndim != 4 or tuple(play.shape[1:]) != PLAY_SHAPE:
            raise ValueError(
                f"play batch must be (B,{PLAY_SHAPE}), got {tuple(play.shape)}")
        if hud.ndim != 4 or tuple(hud.shape[1:]) != (1, *HUD_SHAPE):
            raise ValueError(
                f"hud batch must be (B,1,{HUD_SHAPE}), got {tuple(hud.shape)}")
        if act_hist.ndim == 3:
            if tuple(act_hist.shape[1:]) != ACT_HIST_SHAPE:
                raise ValueError(
                    f"act_hist batch must be (B,{ACT_HIST_SHAPE}), got "
                    f"{tuple(act_hist.shape)}")
        elif (act_hist.ndim != 2
              or act_hist.shape[1] != ACT_HIST_SHAPE[0] * ACT_HIST_SHAPE[1]):
            raise ValueError(
                f"act_hist batch must be (B,{ACT_HIST_SHAPE}) or (B,144), got "
                f"{tuple(act_hist.shape)}")
        features = torch.cat([
            self.play_readout(self.play(play)),
            self.hud(hud),
            self.hist(act_hist),
        ], dim=1)
        trunk = self.trunk(features)
        return self.move_head(trunk), self.bomb_head(trunk).squeeze(-1)

    def forward(self, play: torch.Tensor, hud: torch.Tensor,
                act_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_heads(play, hud, act_hist)[0]


def parameters_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def build_model(arm: str, *, model_config: Mapping[str, Any] | None = None) -> nn.Module:
    """Build the arm's network and fail closed on a parameter-count drift.

    B0 is built as :class:`~touhou_rl.v410.student.diagnostics.ProbeNet` with the
    WP04.0 model block and must have exactly 731,802 parameters; B1 is
    :class:`BombAuxNet` (731,931 = 731,802 + 129).  No seeding happens here: the
    caller owns the RNG state so the initialisation is reproducible.
    """

    spec = arm_spec(arm)
    config = dict(DIAG_DEFAULT_CONFIG["model"] if model_config is None else model_config)
    kwargs = {key: int(config[key]) for key in MODEL_KEYS}
    model = BombAuxNet(**kwargs) if spec.bomb_head else ProbeNet(**kwargs)
    count = parameters_count(model)
    if count != spec.parameters:
        raise BCError(
            f"{spec.name}: built {count} parameters, the pre-registration pins "
            f"{spec.parameters}; the model space drifted from WP04.0")
    if not bool(spec.bomb_head) and count != B0_PARAMETERS:
        raise BCError(f"{spec.name}: B0 must be the {B0_PARAMETERS}-parameter space")
    model.bc_arm = spec.name  # type: ignore[assignment]
    return model


def has_bomb_head(model: nn.Module) -> bool:
    """True when the arm's network exposes an auxiliary bomb logit.

    The WP04.1 arms use :class:`BombAuxNet`; the WP04.2 spatial adapter carries
    ``bc_bomb_head`` instead, so the *flag* (not the class) is the contract that
    :func:`evaluate` and :func:`forward_logits` follow.
    """

    if isinstance(model, BombAuxNet):
        return True
    return bool(getattr(model, "bc_bomb_head", False))


def model_config_of(model: nn.Module) -> dict[str, Any]:
    """The model's config block.

    ``ProbeNet`` keeps ``config`` as an *attribute* (a dict); the spatial
    adapter's ``config`` is a *method*, like :meth:`model_v3.StudentV3.config`.
    Both are accepted so the report never has to know which arm it is.
    """

    config = getattr(model, "config", None)
    if callable(config):
        return dict(config())
    if isinstance(config, Mapping):
        return dict(config)
    return {}


def forward_logits(model: nn.Module, tensors: Mapping[str, torch.Tensor]
                   ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Forward one batch; the bomb logits are ``None`` when the arm has no head."""

    if hasattr(model, "forward_heads"):
        logits, bomb = model.forward_heads(
            tensors["play"], tensors["hud"], tensors["act_hist"])
        return logits, (bomb if has_bomb_head(model) else None)
    return model(tensors["play"], tensors["hud"], tensors["act_hist"]), None


# ---------------------------------------------------------------------------
# pre-registration config
# ---------------------------------------------------------------------------
def canonical_preregistration() -> dict[str, Any]:
    """A deep copy of the in-code pre-registration."""

    return json.loads(json.dumps(PREREGISTRATION))


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = dict(base)
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def validate_arm_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse a config that no longer matches the frozen pre-registration.

    Every rule the trainer consumes is compared to :data:`PREREGISTRATION`; a
    mismatch is an error rather than a silently different experiment.
    """

    problems: list[str] = []
    if config.get("schema") != SCHEMA_CONFIG:
        problems.append(f"schema {config.get('schema')!r} != {SCHEMA_CONFIG!r}")
    labels = config.get("labels") or {}
    if labels.get("primary_target") != "chosen_onehot_ce":
        problems.append("labels.primary_target must be 'chosen_onehot_ce'")
    if labels.get("soft_target") is not False:
        problems.append("labels.soft_target must be false (S1 soft targets degenerate)")
    if labels.get("unknown_used_as_negative") is not False:
        problems.append("labels.unknown_used_as_negative must be false")
    weights = labels.get("bomb_aux_weight") or {}
    for arm, expected in (("B0", 0.0), ("B1", 0.5)):
        actual = weights.get(arm)
        if actual is None or abs(float(actual) - expected) > 1e-12:
            problems.append(f"labels.bomb_aux_weight[{arm}] must be {expected}")
    split = config.get("split") or {}
    if split.get("by") != "seed" or split.get("shard_atomic") is not True:
        problems.append("split must be by whole seed and shard-atomic")
    fractions = split.get("fractions") or {}
    for name, expected in zip(SPLIT_NAMES, SPLIT_FRACTIONS):
        actual = fractions.get(name)
        if actual is None or abs(float(actual) - expected) > 1e-12:
            problems.append(f"split.fractions[{name!r}] must be {expected}")
    for name in SPLIT_NAMES:
        recorded = tuple(int(seed) for seed in (split.get(f"{name}_seeds") or ()))
        if recorded != SPLIT_SEEDS[name]:
            problems.append(
                f"split.{name}_seeds must be {list(SPLIT_SEEDS[name])}, got "
                f"{list(recorded)}")
    budget = config.get("budget") or {}
    for key, expected in (("epochs", DEFAULT_EPOCHS),
                          ("batch_size", DEFAULT_BATCH_SIZE),
                          ("grad_clip", DEFAULT_GRAD_CLIP),
                          ("eval_batch_size", DEFAULT_EVAL_BATCH_SIZE)):
        actual = budget.get(key)
        if actual is None or int(actual) != int(expected):
            problems.append(f"budget.{key} must be {expected}")
    for key, expected in (("lr", DEFAULT_LR), ("weight_decay", DEFAULT_WEIGHT_DECAY)):
        actual = budget.get(key)
        if actual is None or abs(float(actual) - expected) > 1e-12:
            problems.append(f"budget.{key} must be {expected}")
    if budget.get("optimizer") != "AdamW":
        problems.append("budget.optimizer must be AdamW")
    if budget.get("run_full_epoch") is not True:
        problems.append("budget.run_full_epoch must be true")
    model = config.get("model") or {}
    for arm, expected in (("B0", B0_PARAMETERS), ("B1", B1_PARAMETERS)):
        entry = model.get(arm) or {}
        if int(entry.get("parameters", -1)) != expected:
            problems.append(f"model.{arm}.parameters must be {expected}")
    if int((model.get("B0") or {}).get("bomb_head", 1)) != 0:
        problems.append("model.B0.bomb_head must be false")
    if (model.get("B1") or {}).get("bomb_head") is not True:
        problems.append("model.B1.bomb_head must be true")
    if problems:
        raise BCError(
            "pre-registration config mismatch (the frozen label rule / split / "
            "budget must not change between WP04.0 and WP04.1):\n  - "
            + "\n  - ".join(problems))
    return dict(config)


def load_arm_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the pre-registration config (default: the in-code copy)."""

    if path is None:
        return canonical_preregistration()
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BCError(f"{path}: config is not a JSON object")
    return validate_arm_config(deep_merge(canonical_preregistration(), payload))


# ---------------------------------------------------------------------------
# seed-grouped 70/15/15 split
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SplitPlan:
    """Which whole seeds belong to which split."""

    seeds: Mapping[str, tuple[int, ...]]
    fractions: tuple[float, ...]
    method: str

    def name_of(self, seed: int) -> str:
        for name in SPLIT_NAMES:
            if int(seed) in self.seeds[name]:
                return name
        raise BCError(f"seed {seed} is not in any split")

    @property
    def all_seeds(self) -> tuple[int, ...]:
        return tuple(seed for name in SPLIT_NAMES for seed in self.seeds[name])

    def as_json(self) -> dict[str, Any]:
        return {
            "method": self.method,
            "by": "seed",
            "fractions": dict(zip(SPLIT_NAMES, list(self.fractions))),
            "seeds": {name: list(seeds) for name, seeds in self.seeds.items()},
            "counts": {name: len(seeds) for name, seeds in self.seeds.items()},
            "shard_atomic": True,
            "note": ("every split entry is a whole seed (whole trajectories); no "
                     "shard or row slice is ever shared between splits"),
        }


def plan_split(seeds: Iterable[int], *,
               fractions: Sequence[float] = SPLIT_FRACTIONS) -> SplitPlan:
    """Assign whole seeds to train/val/test in ascending order (70/15/15).

    Contiguous seed blocks, so a seed's trajectories never straddle a split.
    When the input is the 20-seed D410-S1 train band the result must equal the
    frozen :data:`SPLIT_SEEDS` (train 1-14 / val 15-17 / test 18-20); any drift
    raises instead of silently re-cutting the split.
    """

    seed_list = [int(seed) for seed in seeds]
    unique = sorted(set(seed_list))
    if len(unique) != len(seed_list):
        raise BCError("the seed list contains duplicates; a split must partition it")
    total = len(unique)
    if total < 3:
        raise BCError(f"{total} seed(s) cannot be cut into 3 non-empty splits")
    val_fraction, test_fraction = float(fractions[1]), float(fractions[2])
    n_val = max(1, int(round(total * val_fraction)))
    n_test = max(1, int(round(total * test_fraction)))
    n_train = total - n_val - n_test
    if n_train < 1:
        raise BCError(
            f"{total} seed(s): the 70/15/15 cut leaves no train seed "
            f"({n_train} train / {n_val} val / {n_test} test)")
    assigned = {
        "train": tuple(unique[:n_train]),
        "val": tuple(unique[n_train:n_train + n_val]),
        "test": tuple(unique[n_train + n_val:]),
    }
    plan = SplitPlan(seeds=assigned, fractions=tuple(float(v) for v in fractions),
                     method=(f"ascending seed order, whole seeds, "
                             f"round(n*{val_fraction:g})/round(n*{test_fraction:g}) "
                             f"val/test"))
    if set(unique) == set(SPLIT_SEEDS["train"]):
        drifted = {name: assigned[name] for name in SPLIT_NAMES
                   if assigned[name] != SPLIT_SEEDS[name]}
        if drifted:
            raise BCError(
                "the 20-seed D410-S1 band must cut to train 1-14 / val 15-17 / "
                f"test 18-20, got {drifted}")
    return plan


def assert_shard_atomic(refs: Sequence[ShardRef], plan: SplitPlan) -> dict[str, Any]:
    """Fail closed if a shard could belong to two splits."""

    split_of_seed: dict[int, str] = {}
    for name in SPLIT_NAMES:
        for seed in plan.seeds[name]:
            if seed in split_of_seed:
                raise BCError(f"seed {seed} appears in two splits")
            split_of_seed[seed] = name
    shards: dict[str, list[str]] = {name: [] for name in SPLIT_NAMES}
    per_split_shards: dict[str, int] = {name: 0 for name in SPLIT_NAMES}
    for ref in refs:
        name = split_of_seed.get(int(ref.seed))
        if name is None:
            raise BCError(f"shard {ref.shard}: seed {ref.seed} is not in the split plan")
        if ref.shard in shards[name]:
            raise BCError(f"shard {ref.shard} appears twice in split {name}")
        shards[name].append(ref.shard)
        per_split_shards[name] += 1
    return {
        "shards": {name: sorted(items) for name, items in shards.items()},
        "shards_per_split": per_split_shards,
        "seeds_per_shard": 1,
        "shard_atomic": True,
        "cross_split_shards": 0,
    }


def load_split_plan(audit_path: str | Path, *, repo_root: str | Path = DEFAULT_REPO_ROOT,
                    require_all: bool = True) -> tuple[list[ShardRef], SplitPlan]:
    """Read the WP03 audit, apply the seed policy and cut the split."""

    refs = s1_data.load_shards(audit_path, repo_root=repo_root, require_all=require_all)
    plan = plan_split(ref.seed for ref in refs)
    return refs, plan


# ---------------------------------------------------------------------------
# targets
# ---------------------------------------------------------------------------
def one_hot_targets(targets: Sequence[int] | np.ndarray) -> np.ndarray:
    """``(N,)`` chosen actions -> ``(N,18)`` float32 one-hot.

    Negative / out-of-range entries are refused: a row without a chosen action is
    excluded by the caller *before* this point, never remapped onto a class (that
    is what "unknown is not a negative example" means here).
    """

    array = np.asarray(targets, dtype=np.int64)
    if array.ndim != 1:
        raise BCError(f"targets must be 1-D, got shape {array.shape}")
    if array.size and (array.min() < 0 or array.max() >= N_ACTIONS):
        raise BCError(
            f"targets must be in [0,{N_ACTIONS}), got range "
            f"[{int(array.min())},{int(array.max())}]; rows without a target must "
            "be filtered out, not clamped")
    onehot = np.zeros((array.size, N_ACTIONS), dtype=np.float32)
    onehot[np.arange(array.size), array] = 1.0
    return onehot


def _check_bomb(bombs: np.ndarray) -> np.ndarray:
    array = np.asarray(bombs, dtype=np.float32)
    if array.ndim != 1:
        raise BCError(f"bomb labels must be 1-D, got shape {array.shape}")
    if array.size and not np.all((array == 0.0) | (array == 1.0)):
        raise BCError("bomb labels must be 0/1")
    return array


# ---------------------------------------------------------------------------
# data: seed-grouped mem-mapped loaders
# ---------------------------------------------------------------------------
@dataclass
class BCBatch:
    """One packed batch: normalised obs-v3 planes plus the two label targets."""

    play: np.ndarray        # float32 (N,4,112,96)
    hud: np.ndarray         # float32 (N,1,56,160)
    act_hist: np.ndarray    # float32 (N,144)
    target: np.ndarray      # int64   (N,)
    onehot: np.ndarray      # float32 (N,18)
    bomb: np.ndarray        # float32 (N,)
    keys: tuple[tuple[str, int], ...]
    seed_of_row: np.ndarray

    def __len__(self) -> int:
        return int(self.target.shape[0])

    def tensors(self, device: torch.device) -> dict[str, torch.Tensor]:
        return {
            "play": torch.from_numpy(self.play).to(device),
            "hud": torch.from_numpy(self.hud).to(device),
            "act_hist": torch.from_numpy(self.act_hist).to(device),
            "target": torch.from_numpy(self.target).to(device),
            "onehot": torch.from_numpy(self.onehot).to(device),
            "bomb": torch.from_numpy(self.bomb).to(device),
        }


class S1BCLoader:
    """One split of D410-S1: mem-mapped planes, one-hot chosen targets.

    Rows stay grouped by seed because the split is a seed split: the loader only
    ever opens the shards that belong to its own split, so reading the train
    split cannot touch a validation or test shard.
    """

    def __init__(self, *, split: str, refs: Sequence[ShardRef],
                 keys: Sequence[tuple[str, int]], targets: np.ndarray,
                 bombs: np.ndarray, label_diagnostics: Mapping[str, Any],
                 mmap: bool = True) -> None:
        if split not in SPLIT_NAMES:
            raise BCError(f"unknown split {split!r}")
        self.split = str(split)
        self.refs = list(refs)
        self.keys = tuple((str(shard), int(row)) for shard, row in keys)
        self.targets = np.asarray(targets, dtype=np.int64)
        self.bombs = _check_bomb(np.asarray(bombs))
        if self.targets.shape[0] != len(self.keys) or self.bombs.shape[0] != len(self.keys):
            raise BCError("keys / targets / bombs length mismatch")
        self.onehot = one_hot_targets(self.targets)
        self._shards = [ref.shard for ref in self.refs]
        shard_position = {shard: index for index, shard in enumerate(self._shards)}
        self._shard_pos = np.asarray([shard_position[shard] for shard, _ in self.keys],
                                     dtype=np.int64)
        self._rows = np.asarray([row for _, row in self.keys], dtype=np.int64)
        self._seeds = np.asarray([ref.seed for ref in self.refs], dtype=np.int64)
        self.seed_of_row = self._seeds[self._shard_pos]
        self._planes = [ShardPlanes(ref, mmap=mmap) for ref in self.refs]
        self.label_diagnostics = dict(label_diagnostics)
        self.timings: dict[str, float] = {"data_seconds": 0.0}
        self.batches_yielded = 0

    # -- introspection ------------------------------------------------------
    def __len__(self) -> int:
        return int(self.targets.shape[0])

    @property
    def samples(self) -> int:
        return len(self)

    @property
    def seeds(self) -> tuple[int, ...]:
        return tuple(int(value) for value in sorted(set(self.seed_of_row.tolist())))

    @property
    def shards(self) -> tuple[str, ...]:
        return tuple(self._shards)

    def summary(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "samples": self.samples,
            "seeds": list(self.seeds),
            "shards": list(self.shards),
            "seed_count": len(self.seeds),
            "shard_count": len(self._shards),
            "rows_per_shard": {ref.shard: int(ref.decisions) for ref in self.refs},
            "target_counts": self._target_counts(),
            "majority_baseline_top1": self._majority(),
            "label_diagnostics": self.label_diagnostics,
        }

    def _target_counts(self) -> dict[str, int]:
        counts = np.bincount(self.targets, minlength=N_ACTIONS)
        return {str(action): int(count) for action, count in enumerate(counts)
                if int(count) > 0}

    def _majority(self) -> float:
        if not len(self):
            return 0.0
        counts = np.bincount(self.targets, minlength=N_ACTIONS)
        return float(counts.max() / max(1, counts.sum()))

    # -- batches ------------------------------------------------------------
    def order(self, *, shuffle: bool, seed: int, epoch: int) -> np.ndarray:
        """The row order of one epoch (deterministic in ``(seed, epoch)``)."""

        total = len(self)
        if not shuffle:
            return np.arange(total, dtype=np.int64)
        generator = torch.Generator().manual_seed(
            (int(seed) * 1_000_003 + int(epoch) * 7919) % (2 ** 31 - 1))
        return torch.randperm(total, generator=generator).numpy().astype(np.int64)

    def iter_batches(self, *, batch_size: int = DEFAULT_BATCH_SIZE,
                     shuffle: bool = False, seed: int = 0, epoch: int = 0,
                     limit: int | None = None) -> Iterator[BCBatch]:
        if batch_size < 1:
            raise BCError(f"batch_size must be positive, got {batch_size}")
        order = self.order(shuffle=shuffle, seed=seed, epoch=epoch)
        if limit is not None:
            order = order[: int(limit)]
        for start in range(0, order.size, batch_size):
            index = order[start:start + batch_size]
            yield self._gather(index)

    def _gather(self, index: np.ndarray) -> BCBatch:
        started = time.perf_counter()
        count = int(index.size)
        play = np.empty((count, *PLAY_SHAPE), dtype=np.uint8)
        hud = np.empty((count, *HUD_SHAPE), dtype=np.uint8)
        act_hist = np.empty((count, *ACT_HIST_SHAPE), dtype=np.uint8)
        positions = self._shard_pos[index]
        rows = self._rows[index]
        for position in np.unique(positions):
            mask = positions == position
            arrays = self._planes[int(position)].take(rows[mask].tolist())
            play[mask] = arrays["play"]
            hud[mask] = arrays["hud"]
            act_hist[mask] = arrays["act_hist"]
        packed = pack_batch(play, hud, act_hist)
        self.timings["data_seconds"] += time.perf_counter() - started
        self.batches_yielded += 1
        return BCBatch(
            play=packed["play"], hud=packed["hud"], act_hist=packed["act_hist"],
            target=self.targets[index], onehot=self.onehot[index],
            bomb=self.bombs[index],
            keys=tuple(self.keys[int(position)] for position in index),
            seed_of_row=self.seed_of_row[index],
        )

    def close(self) -> None:
        self._planes.clear()


def _read_split_targets(ref: ShardRef, *, rows_per_shard: int | None
                        ) -> tuple[list[tuple[str, int]], np.ndarray, np.ndarray,
                                   dict[str, Any]]:
    """Read one shard's calibrated labels into targets + bomb + diagnostics.

    The label file is parsed by the WP03.1c reader (:func:`s1_data.read_label_rows`),
    so mask/survival contradictions are caught by the same validator the
    diagnostics used.  Rows whose ``chosen_plan`` is absent get ``target = -1``
    and are **excluded**, never mapped to a class and never turned into a
    negative example.
    """

    rows = s1_data.read_label_rows(ref)
    if rows_per_shard is not None:
        if rows_per_shard < 1:
            raise BCError(f"rows_per_shard must be positive, got {rows_per_shard}")
        rows = rows[: int(rows_per_shard)]
    keys: list[tuple[str, int]] = []
    targets: list[int] = []
    bombs: list[int] = []
    verified_candidates = 0
    dead_candidates = 0
    alive_candidates = 0
    chosen_verified = 0
    for index, sample in enumerate(rows):
        if sample.bomb not in (0, 1):
            raise BCError(f"{ref.shard}:{index}: bomb {sample.bomb!r} is not 0/1")
        if sample.chosen >= 0:
            keys.append((ref.shard, index))
            targets.append(int(sample.chosen))
            bombs.append(int(sample.bomb))
        verified_candidates += sample.n_verified
        alive_candidates += int(sample.alive_mask.sum())
        dead_candidates += int(sample.dead_mask.sum())
        chosen_verified += int(sample.chosen_verified)
    diagnostics = {
        "rows": len(rows),
        "rows_with_target": len(targets),
        "rows_without_target": len(rows) - len(targets),
        "chosen_verified_rows": chosen_verified,
        "verified_candidates": verified_candidates,
        "alive_candidates": alive_candidates,
        "dead_candidates": dead_candidates,
        "bomb_positive_rows": int(sum(bombs)),
        "bomb_negative_rows": int(len(bombs) - sum(bombs)),
        "target_rule": "chosen_plan.first_action as a one-hot cross entropy",
        "unknown_role": "diagnostic only (never a negative label, never a loss weight)",
    }
    return (keys, np.asarray(targets, dtype=np.int64),
            np.asarray(bombs, dtype=np.float32), diagnostics)


def _merge_diagnostics(parts: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    for part in parts:
        for key, value in part.items():
            if isinstance(value, int):
                merged[key] = int(merged.get(key, 0)) + int(value)
            elif key not in merged:
                merged[key] = value
    return merged


def build_split_loader(split: str, refs: Sequence[ShardRef], *,
                       rows_per_shard: int | None = None,
                       mmap: bool = True) -> S1BCLoader:
    """Build one split's loader (each shard's labels parsed exactly once)."""

    if not refs:
        raise BCError(f"split {split!r} has no shard")
    keys: list[tuple[str, int]] = []
    targets: list[np.ndarray] = []
    bombs: list[np.ndarray] = []
    diagnostics: list[Mapping[str, Any]] = []
    for ref in refs:
        shard_keys, shard_targets, shard_bombs, shard_diag = _read_split_targets(
            ref, rows_per_shard=rows_per_shard)
        keys.extend(shard_keys)
        targets.append(shard_targets)
        bombs.append(shard_bombs)
        diagnostics.append(shard_diag)
    if not keys:
        raise BCError(f"split {split!r} has no row with a chosen action")
    return S1BCLoader(
        split=split, refs=refs, keys=keys,
        targets=np.concatenate(targets), bombs=np.concatenate(bombs),
        label_diagnostics=_merge_diagnostics(diagnostics), mmap=mmap)


def make_loaders(audit_path: str | Path, split: str | Sequence[str], *,
                 repo_root: str | Path = DEFAULT_REPO_ROOT,
                 mmap: bool = True, rows_per_shard: int | None = None,
                 require_all: bool = True) -> dict[str, S1BCLoader]:
    """Build the requested split loaders from the WP03 audit.

    ``split`` is one name or a sequence of names out of ``train``/``val``/``test``;
    the return value is always ``{split_name: S1BCLoader}``.  Only the shards of
    the requested splits are opened, so ``make_loaders(audit, ("train", "val"))``
    cannot read the test shards.  Each shard is parsed once because every seed
    belongs to exactly one split.
    """

    names = [split] if isinstance(split, str) else [str(name) for name in split]
    if not names:
        raise BCError("make_loaders needs at least one split name")
    for name in names:
        if name not in SPLIT_NAMES:
            raise BCError(f"unknown split {name!r}; expected one of {list(SPLIT_NAMES)}")
    if len(set(names)) != len(names):
        raise BCError(f"duplicate split name in {names}")
    refs, plan = load_split_plan(audit_path, repo_root=repo_root, require_all=require_all)
    grouped: dict[str, list[ShardRef]] = {name: [] for name in names}
    for ref in refs:
        name = plan.name_of(ref.seed)
        if name in grouped:
            grouped[name].append(ref)
    return {name: build_split_loader(name, grouped[name], rows_per_shard=rows_per_shard,
                                     mmap=mmap) for name in names}


# ---------------------------------------------------------------------------
# loss
# ---------------------------------------------------------------------------
def bc_loss(logits: torch.Tensor, onehot: torch.Tensor, *,
            bomb_logits: torch.Tensor | None = None,
            bomb: torch.Tensor | None = None,
            bomb_aux_weight: float = 0.0) -> tuple[torch.Tensor, dict[str, float]]:
    """``CE(chosen one-hot) [+ w * BCE(bomb)]``.

    The cross entropy is over the **one-hot chosen action**; the 18-way softmax
    denominator is the only place the other candidates (verified or ``unknown``)
    appear, and no candidate-level mask, weight or ranking term exists.  The bomb
    term is an auxiliary binary cross entropy on the row's own ``bomb`` label.
    """

    weight = float(bomb_aux_weight)
    if weight < 0.0:
        raise BCError(f"bomb_aux_weight must be >= 0, got {weight}")
    if weight > 0.0 and (bomb_logits is None or bomb is None):
        raise BCError("bomb_aux_weight > 0 requires the bomb head and the bomb labels")
    if weight == 0.0 and bomb_logits is not None:
        raise BCError("a bomb head with bomb_aux_weight == 0 is not a defined arm")
    ce = F.cross_entropy(logits, onehot)
    parts = {"ce": float(ce.detach()), "bomb_bce": 0.0, "bomb_aux_weight": weight}
    total = ce
    if weight > 0.0:
        assert bomb_logits is not None and bomb is not None
        aux = F.binary_cross_entropy_with_logits(bomb_logits, bomb)
        parts["bomb_bce"] = float(aux.detach())
        total = ce + weight * aux
    parts["total"] = float(total.detach())
    return total, parts


def clip_gradients(model: nn.Module, max_norm: float) -> float:
    """Clip the gradient norm in place and return the post-clip norm."""

    torch.nn.utils.clip_grad_norm_(model.parameters(), float(max_norm))
    return grad_norm(model)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def confusion_matrix(predictions: Sequence[int] | np.ndarray,
                     targets: Sequence[int] | np.ndarray) -> np.ndarray:
    """``(18,18)`` int64 matrix: rows are targets, columns are predictions."""

    predicted = np.asarray(predictions, dtype=np.int64)
    truth = np.asarray(targets, dtype=np.int64)
    if predicted.shape != truth.shape or predicted.ndim != 1:
        raise BCError(
            f"predictions/targets must be same-shape 1-D, got {predicted.shape} / "
            f"{truth.shape}")
    for name, array in (("predictions", predicted), ("targets", truth)):
        if array.size and (array.min() < 0 or array.max() >= N_ACTIONS):
            raise BCError(f"{name} outside [0,{N_ACTIONS})")
    matrix = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.int64)
    np.add.at(matrix, (truth, predicted), 1)
    return matrix


def metrics_from_confusion(matrix: np.ndarray, *, loss: float | None = None,
                           extra: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Top-1, macro recall, per-class recall and the distributions of a matrix."""

    conf = np.asarray(matrix, dtype=np.int64)
    if conf.shape != (N_ACTIONS, N_ACTIONS):
        raise BCError(f"confusion matrix must be {(N_ACTIONS, N_ACTIONS)}, got "
                      f"{conf.shape}")
    support = conf.sum(axis=1)
    predicted = conf.sum(axis=0)
    samples = int(conf.sum())
    correct = int(np.trace(conf))
    present = [int(action) for action in np.nonzero(support)[0]]
    recalled = [int(action) for action in present if support[action] > 0]
    per_class = {
        str(action): float(conf[action, action] / support[action])
        for action in recalled
    }
    macro = float(np.mean([per_class[str(action)] for action in recalled])) if recalled else 0.0
    metrics: dict[str, Any] = {
        "samples": samples,
        "top1": float(correct / samples) if samples else 0.0,
        "macro_recall": macro,
        "macro_recall_classes": len(recalled),
        "classes_present": present,
        "classes_absent": [action for action in range(N_ACTIONS) if action not in present],
        "per_class_recall": per_class,
        "per_class_support": {str(action): int(support[action]) for action in present},
        "target_distribution": {str(action): float(support[action] / max(1, samples))
                                for action in present},
        "predicted_distribution": {str(action): float(predicted[action] / max(1, samples))
                                   for action in range(N_ACTIONS) if predicted[action] > 0},
        "majority_baseline_top1": float(support.max() / samples) if samples else 0.0,
        "confusion_matrix": conf.tolist(),
        "confusion_matrix_orientation": "rows = target action, columns = predicted action",
    }
    if loss is not None:
        metrics["loss"] = float(loss)
    if extra:
        metrics.update(dict(extra))
    return metrics


@torch.no_grad()
def evaluate(model: nn.Module, loader: S1BCLoader, *, device: torch.device,
             batch_size: int = DEFAULT_EVAL_BATCH_SIZE,
             bomb_aux_weight: float = 0.0) -> dict[str, Any]:
    """Evaluate one split: CE, top-1, macro recall, confusion, action distributions.

    The evaluation consumes exactly the training labels (chosen one-hot + bomb);
    ``query_status`` / ``survival_status`` are not read, so an ``unknown``
    candidate can never become a negative example of the evaluation either.  A
    fixed batch size keeps the number reproducible (WP04.0 measured a ~4e-4 CUDA
    difference between batch sizes 1 and 8).
    """

    model.eval()
    reports_bomb = has_bomb_head(model)
    conf = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.int64)
    loss_sum = 0.0
    bomb_loss_sum = 0.0
    bomb_correct = 0
    bomb_positive = 0
    samples = 0
    started = time.perf_counter()
    for batch in loader.iter_batches(batch_size=int(batch_size), shuffle=False):
        tensors = batch.tensors(device)
        logits, bomb_logits = forward_logits(model, tensors)
        _, parts = bc_loss(logits, tensors["onehot"], bomb_logits=bomb_logits,
                           bomb=tensors["bomb"], bomb_aux_weight=bomb_aux_weight)
        count = len(batch)
        conf += confusion_matrix(logits.argmax(dim=1).cpu().numpy(),
                                 batch.target)
        loss_sum += parts["ce"] * count
        samples += count
        if bomb_logits is not None:
            bomb_loss_sum += parts["bomb_bce"] * count
            predicted_bomb = (bomb_logits > 0).float()
            bomb_correct += int((predicted_bomb == tensors["bomb"]).sum().item())
            bomb_positive += int(tensors["bomb"].sum().item())
    seconds = time.perf_counter() - started
    metrics = metrics_from_confusion(conf, loss=loss_sum / max(1, samples))
    metrics.update({
        "split": loader.split,
        "seeds": list(loader.seeds),
        "batch_size": int(batch_size),
        "loss_kind": "cross_entropy(chosen one-hot)",
        "excluded_rows_without_target": int(loader.label_diagnostics.get(
            "rows_without_target", 0)),
        "seconds": seconds,
        "samples_per_second": float(samples / seconds) if seconds > 0 else 0.0,
        "data_seconds": float(loader.timings["data_seconds"]),
        "aux": {
            "bomb_aux_weight": float(bomb_aux_weight),
            "bomb_bce": (bomb_loss_sum / samples)
                        if samples and reports_bomb else 0.0,
            "bomb_accuracy": (bomb_correct / samples)
                             if samples and reports_bomb else 0.0,
            "bomb_positive_rate": (bomb_positive / samples) if samples else 0.0,
        },
    })
    return metrics


# ---------------------------------------------------------------------------
# training
# ---------------------------------------------------------------------------
def _cuda_peak(device: torch.device) -> dict[str, Any]:
    if device.type != "cuda":
        return {"device": str(device), "cuda": False,
                "peak_memory_note": "CPU run: torch.cuda memory counters are empty"}
    peak_allocated = int(torch.cuda.max_memory_allocated(device))
    peak_reserved = int(torch.cuda.max_memory_reserved(device))
    return {
        "device": str(device),
        "cuda": True,
        "device_name": torch.cuda.get_device_name(device),
        "max_memory_allocated_bytes": peak_allocated,
        "max_memory_reserved_bytes": peak_reserved,
        "max_memory_allocated_mib": round(peak_allocated / (1024 ** 2), 2),
        "max_memory_reserved_mib": round(peak_reserved / (1024 ** 2), 2),
        "total_memory_mib": round(torch.cuda.get_device_properties(device).total_memory
                                  / (1024 ** 2), 2),
        "peak_memory_note": ("torch.cuda.max_memory_{allocated,reserved} over the "
                             "training and validation loops of this run; the counters "
                             "are reset immediately before the first step"),
    }


def _fit(model: nn.Module, spec: ArmSpec, *, train_loader: S1BCLoader,
         val_loader: S1BCLoader, seed: int, epochs: int, batch_size: int,
         eval_batch_size: int, device: torch.device, lr: float,
         weight_decay: float, grad_clip: float,
         log: Any = None) -> dict[str, Any]:
    """The measured training loop: fixed steps per epoch, train/val separated."""

    def emit(message: str) -> None:
        if log is not None:
            log(message)

    train_loader.timings["data_seconds"] = 0.0
    val_loader.timings["data_seconds"] = 0.0
    torch.manual_seed(int(seed))
    np.random.seed(int(seed) % (2 ** 32))
    model.to(device)
    optimiser = torch.optim.AdamW(model.parameters(), lr=float(lr),
                                  weight_decay=float(weight_decay))
    steps_per_epoch = int(math.ceil(train_loader.samples / batch_size))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    step_seconds: list[float] = []
    grad_pre: list[float] = []
    grad_post: list[float] = []
    samples_seen = 0
    steps = 0
    first_step_seconds: float | None = None
    started = time.perf_counter()
    for epoch in range(int(epochs)):
        epoch_started = time.perf_counter()
        model.train()
        conf = np.zeros((N_ACTIONS, N_ACTIONS), dtype=np.int64)
        loss_sum = 0.0
        aux_sum = 0.0
        epoch_samples = 0
        epoch_steps = 0
        for batch in train_loader.iter_batches(batch_size=int(batch_size), shuffle=True,
                                               seed=int(seed), epoch=epoch):
            step_started = time.perf_counter()
            tensors = batch.tensors(device)
            logits, bomb_logits = forward_logits(model, tensors)
            loss, parts = bc_loss(logits, tensors["onehot"], bomb_logits=bomb_logits,
                                  bomb=tensors["bomb"],
                                  bomb_aux_weight=spec.bomb_aux_weight)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            norm_before = grad_norm(model)
            norm_after = clip_gradients(model, grad_clip) if grad_clip > 0 else norm_before
            optimiser.step()
            count = len(batch)
            conf += confusion_matrix(logits.argmax(dim=1).cpu().numpy(), batch.target)
            loss_sum += parts["ce"] * count
            aux_sum += parts["bomb_bce"] * count
            epoch_samples += count
            epoch_steps += 1
            steps += 1
            samples_seen += count
            grad_pre.append(norm_before)
            grad_post.append(norm_after)
            elapsed = time.perf_counter() - step_started
            step_seconds.append(elapsed)
            if first_step_seconds is None:
                first_step_seconds = elapsed
        epoch_seconds = time.perf_counter() - epoch_started
        metrics = metrics_from_confusion(conf, loss=loss_sum / max(1, epoch_samples))
        metrics.update({
            "epoch": epoch + 1,
            "steps": epoch_steps,
            "samples": epoch_samples,
            "seconds": epoch_seconds,
            "samples_per_second": (epoch_samples / epoch_seconds
                                   if epoch_seconds > 0 else 0.0),
            "steps_per_second": epoch_steps / epoch_seconds if epoch_seconds > 0 else 0.0,
            "bomb_bce": aux_sum / max(1, epoch_samples),
            "grad_norm_preclip_mean": float(np.mean(grad_pre[-epoch_steps:])),
            "grad_norm_postclip_mean": float(np.mean(grad_post[-epoch_steps:])),
        })
        history.append(metrics)
        evaluation = evaluate(model, val_loader, device=device,
                              batch_size=eval_batch_size,
                              bomb_aux_weight=spec.bomb_aux_weight)
        val_history.append({
            "epoch": epoch + 1,
            "loss": float(evaluation["loss"]),
            "top1": float(evaluation["top1"]),
            "macro_recall": float(evaluation["macro_recall"]),
            "seconds": float(evaluation["seconds"]),
            "samples": int(evaluation["samples"]),
            "bomb_bce": float(evaluation["aux"]["bomb_bce"]),
            "bomb_accuracy": float(evaluation["aux"]["bomb_accuracy"]),
        })
        emit(f"[{spec.name}] epoch {epoch + 1}/{epochs}: "
             f"train loss {metrics['loss']:.4f} top1 {metrics['top1']:.4f} "
             f"macroR {metrics['macro_recall']:.4f} | "
             f"val loss {evaluation['loss']:.4f} top1 {evaluation['top1']:.4f} "
             f"macroR {evaluation['macro_recall']:.4f} | "
             f"{epoch_steps} steps {epoch_seconds:.2f}s "
             f"({metrics['samples_per_second']:.1f} samples/s)")
    train_seconds = time.perf_counter() - started
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    peak = _cuda_peak(device)
    expected_steps = steps_per_epoch * int(epochs)
    if steps != expected_steps:
        raise BCError(
            f"ran {steps} steps, the fixed budget is {expected_steps} "
            f"({epochs} x ceil({train_loader.samples}/{batch_size})); the step "
            "budget must be run in full")
    return {
        "history": history,
        "val_history": val_history,
        "train": history[-1] if history else {},
        "val": evaluate(model, val_loader, device=device,
                        batch_size=eval_batch_size,
                        bomb_aux_weight=spec.bomb_aux_weight),
        "steps": steps,
        "steps_per_epoch": steps_per_epoch,
        "samples_seen": samples_seen,
        "train_seconds": train_seconds,
        "data_seconds": float(train_loader.timings["data_seconds"]),
        "eval_seconds": float(sum(item["seconds"] for item in val_history)),
        "eval_data_seconds": float(val_loader.timings["data_seconds"]),
        "step_seconds": step_seconds,
        "first_step_seconds": first_step_seconds,
        "grad_norm_preclip": grad_pre,
        "grad_norm_postclip": grad_post,
        "gpu": peak,
        "optimiser": {"name": "AdamW", "lr": float(lr),
                      "weight_decay": float(weight_decay),
                      "grad_clip": float(grad_clip)},
        "evaluated_at": utc_now(),
    }


def _throughput(fit: Mapping[str, Any], *, epochs: int, train_samples: int,
                val_samples: int) -> dict[str, Any]:
    steps = int(fit["steps"])
    train_loop_seconds = float(sum(item["seconds"] for item in fit["history"]))
    wall_seconds = float(fit["train_seconds"])
    step_seconds = list(fit["step_seconds"])
    per_epoch = [
        {
            "epoch": item["epoch"], "steps": item["steps"], "samples": item["samples"],
            "seconds": round(float(item["seconds"]), 4),
            "samples_per_second": round(float(item["samples_per_second"]), 2),
        }
        for item in fit["history"]
    ]
    steady = step_seconds[1:] if len(step_seconds) > 1 else step_seconds
    return {
        "epochs": int(epochs),
        "steps": steps,
        "steps_per_epoch": int(fit["steps_per_epoch"]),
        "train_samples": int(train_samples),
        "val_samples": int(val_samples),
        "samples_seen": int(fit["samples_seen"]),
        "train_loop_seconds": round(train_loop_seconds, 4),
        "wall_seconds": round(wall_seconds, 4),
        "samples_per_second": round(float(fit["samples_seen"] / train_loop_seconds), 2)
                              if train_loop_seconds > 0 else 0.0,
        "steps_per_second": round(steps / train_loop_seconds, 2)
                            if train_loop_seconds > 0 else 0.0,
        "data_seconds": round(float(fit["data_seconds"]), 4),
        "data_fraction_of_train": round(float(fit["data_seconds"] / train_loop_seconds), 4)
                                   if train_loop_seconds > 0 else 0.0,
        "eval_seconds": round(float(fit["eval_seconds"]), 4),
        "eval_samples_per_second": round(
            float(val_samples * epochs / fit["eval_seconds"]), 2)
            if fit["eval_seconds"] > 0 else 0.0,
        "first_step_seconds": round(float(fit["first_step_seconds"]), 4)
                              if fit["first_step_seconds"] is not None else None,
        "median_step_seconds": round(float(np.median(step_seconds)), 4)
                               if step_seconds else None,
        "steady_median_step_seconds": round(float(np.median(steady)), 4) if steady else None,
        "per_epoch": per_epoch,
        "note": ("samples/s and data_fraction use train_loop_seconds (the batch loop "
                 "only); wall_seconds additionally contains the in-loop validation "
                 "passes, and eval_seconds is the validation time on its own"),
    }


def _grad_summary(fit: Mapping[str, Any], *, epoch_steps: int) -> dict[str, Any]:
    pre = list(fit["grad_norm_preclip"])
    post = list(fit["grad_norm_postclip"])
    clip = float(fit["optimiser"]["grad_clip"])
    return {
        "scope": "every optimisation step of every epoch",
        "steps": len(pre),
        "first": float(pre[0]) if pre else None,
        "last": float(pre[-1]) if pre else None,
        "mean": float(np.mean(pre)) if pre else None,
        "min": float(np.min(pre)) if pre else None,
        "max": float(np.max(pre)) if pre else None,
        "nonzero_steps": int(sum(1 for value in pre if value > 0.0)),
        "nan_steps": int(sum(1 for value in pre if not math.isfinite(value))),
        "clip": clip,
        "clipped_steps": int(sum(1 for value in pre if value > clip)),
        "postclip_max": float(np.max(post)) if post else None,
        "first_epoch_mean": (float(np.mean(pre[:epoch_steps]))
                             if pre and epoch_steps else None),
    }


def _checkpoint_payload(model: nn.Module, spec: ArmSpec, *, seed: int, epochs: int,
                        plan: SplitPlan, config: Mapping[str, Any],
                        fit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA_CHECKPOINT,
        "wp": "WP04.1",
        "created_at": utc_now(),
        "arm": spec.name,
        "arm_spec": spec.as_json(),
        "seed": int(seed),
        "epochs": int(epochs),
        "last_epoch": int(fit["train"].get("epoch", epochs)),
        "model_class": spec.model_class,
        "model_config": model_config_of(model),
        "parameters": int(parameters_count(model)),
        "state_dict": {key: value.detach().cpu()
                       for key, value in model.state_dict().items()},
        "optimiser": dict(fit["optimiser"]),
        "split": plan.as_json(),
        "budget": {
            "epochs": int(epochs),
            "batch_size": int(fit["batch_size"]),
            "steps_per_epoch": int(fit["steps_per_epoch"]),
            "steps": int(fit["steps"]),
            "samples_seen": int(fit["samples_seen"]),
        },
        "metrics": {
            "train": {key: fit["train"].get(key) for key in
                      ("loss", "top1", "macro_recall", "samples", "steps")},
            "val": {key: fit["val"].get(key) for key in
                    ("loss", "top1", "macro_recall", "samples")},
        },
        "config": dict(config),
    }


def train_arm(arm: str, seed: int, epochs: int = DEFAULT_EPOCHS, *,
              audit_path: str | Path = DEFAULT_AUDIT,
              repo_root: str | Path = DEFAULT_REPO_ROOT,
              config_path: str | Path | None = DEFAULT_ARM_CONFIG,
              out: str | Path | None = None,
              workdir: str | Path = DEFAULT_WORKDIR,
              device: str = "auto",
              batch_size: int | None = None,
              eval_batch_size: int | None = None,
              rows_per_shard: int | None = None,
              save_checkpoint: bool = True,
              argv: Sequence[str] | None = None,
              log: Any = None) -> dict[str, Any]:
    """Train one arm for ``seed`` on the pre-registered split and report it.

    Train and validation are measured separately; the test split is part of the
    plan but is **never read**.  On CUDA out-of-memory the run is repeated once
    with :data:`FALLBACK_BATCH_SIZE` and the fallback is recorded (the
    pre-registration stays at 128).
    """

    started = time.perf_counter()
    recorded_argv = list(sys.argv[1:] if argv is None else argv)
    spec = arm_spec(arm)
    epochs = int(epochs)
    if epochs < 1:
        raise BCError(f"epochs must be >= 1, got {epochs}")
    repo_root = Path(repo_root)
    resolved_config = Path(config_path) if config_path is not None else None
    if resolved_config is not None and not resolved_config.is_absolute():
        candidate = repo_root / resolved_config
        resolved_config = candidate if candidate.is_file() else resolved_config
    config = load_arm_config(resolved_config)
    audit = Path(audit_path)
    if not audit.is_absolute():
        audit = repo_root / audit
    if not audit.is_file():
        raise BCError(f"missing WP03 audit: {audit}")
    batch_size = int(batch_size if batch_size is not None
                     else config["budget"]["batch_size"])
    eval_batch_size = int(eval_batch_size if eval_batch_size is not None
                          else config["budget"]["eval_batch_size"])
    if batch_size < 1 or eval_batch_size < 1:
        raise BCError("batch sizes must be positive")
    resolved_device = resolve_device(str(device))
    if resolved_device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if log is not None:
        log(f"[{spec.name}] device={resolved_device} batch={batch_size} "
            f"eval_batch={eval_batch_size} epochs={epochs} seed={seed}")

    refs, plan = load_split_plan(audit, repo_root=repo_root)
    integrity = assert_shard_atomic(refs, plan)
    loaders = make_loaders(audit, ("train", "val"), repo_root=repo_root,
                           rows_per_shard=rows_per_shard)
    train_loader, val_loader = loaders["train"], loaders["val"]
    test_seeds = list(plan.seeds["test"])
    test_samples = 0
    for plan_seed in test_seeds:
        test_samples += sum(ref.decisions for ref in refs if ref.seed == plan_seed)
    if rows_per_shard is not None:
        # The test split is never read, so its row count can only be scaled.
        test_samples = min(test_samples, len(test_seeds) * int(rows_per_shard))

    fallback: dict[str, Any] = {"used": False}
    attempt_batch = batch_size
    while True:
        try:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2 ** 32))
            model = build_model(spec.name)
            fit = _fit(model, spec, train_loader=train_loader, val_loader=val_loader,
                       seed=int(seed), epochs=epochs, batch_size=attempt_batch,
                       eval_batch_size=eval_batch_size, device=resolved_device,
                       lr=float(config["budget"]["lr"]),
                       weight_decay=float(config["budget"]["weight_decay"]),
                       grad_clip=float(config["budget"]["grad_clip"]),
                       log=log)
            break
        except RuntimeError as exc:                      # pragma: no cover - GPU only
            out_of_memory = "out of memory" in str(exc).lower()
            if (out_of_memory and resolved_device.type == "cuda"
                    and attempt_batch > FALLBACK_BATCH_SIZE):
                torch.cuda.empty_cache()
                fallback = {"used": True, "from": int(attempt_batch),
                            "to": FALLBACK_BATCH_SIZE,
                            "reason": f"cuda out of memory: {exc}".strip()[:400]}
                if log is not None:
                    log(f"[{spec.name}] OOM at batch {attempt_batch}: retrying with "
                        f"{FALLBACK_BATCH_SIZE} (recorded in the evidence)")
                attempt_batch = FALLBACK_BATCH_SIZE
                continue
            raise
    fit["batch_size"] = int(attempt_batch)
    if device != "cpu":
        fit["gpu"] = {**fit["gpu"], **{key: value for key, value in
                                       device_report(resolved_device).items()
                                       if key not in fit["gpu"]}}

    checkpoint: dict[str, Any] | None = None
    if save_checkpoint:
        directory = Path(workdir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{spec.name.lower()}_seed{int(seed)}_last.pt"
        torch.save(_checkpoint_payload(model, spec, seed=int(seed), epochs=epochs,
                                       plan=plan, config=config, fit=fit), path)
        checkpoint = {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "format": "torch.save (schema v410-wp04-bc-checkpoint/1)",
            "content": "last-epoch state_dict + model config + arm + split + budget + "
                       "metrics + pre-registration config",
            "in_repo": False,
            "gitignored": True,
        }

    epoch_steps = int(fit["steps_per_epoch"])
    report: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "kind": "bc-run",
        "wp": "WP04.1",
        "version": "4.1.0",
        "generated_at": utc_now(),
        "tool": "python -m touhou_rl.v410.student.bc",
        "command": " ".join([Path(sys.executable).name, "-m",
                             "touhou_rl.v410.student.bc", *recorded_argv]),
        "argv": recorded_argv,
        "arm": spec.name,
        "arm_spec": spec.as_json(),
        "seed": int(seed),
        "epochs": epochs,
        "device": {**device_report(resolved_device), "requested": str(device),
                   "runtime_device": str(resolved_device)},
        "config": config,
        "config_source": {
            "path": str(resolved_config) if resolved_config is not None else "in-code",
            "sha256": (sha256_file(resolved_config)
                       if resolved_config is not None and resolved_config.is_file()
                       else None),
        },
        "model": {
            "class": spec.model_class,
            "config": model_config_of(model),
            "parameters": int(parameters_count(model)),
            "pinned_parameters": int(spec.parameters),
            "bomb_head": bool(spec.bomb_head),
            "bomb_aux_weight": float(spec.bomb_aux_weight),
        },
        "split": {
            **plan.as_json(),
            "integrity": integrity,
            "audit": str(audit),
            "audit_sha256": sha256_file(audit),
            "samples": {"train": train_loader.samples, "val": val_loader.samples,
                        "test": int(test_samples)},
            "train": train_loader.summary(),
            "val": val_loader.summary(),
            "test_split_read": False,
        },
        "samples": {"train": train_loader.samples, "val": val_loader.samples,
                    "test": int(test_samples),
                    "total_dataset": int(sum(ref.decisions for ref in refs)),
                    "train_loader_rows_without_target": int(
                        train_loader.label_diagnostics.get("rows_without_target", 0)),
                    "val_loader_rows_without_target": int(
                        val_loader.label_diagnostics.get("rows_without_target", 0))},
        "budget": {
            "epochs": epochs,
            "preregistered_epochs": int(config["budget"]["epochs"]),
            "full_preregistered_budget": bool(epochs >= int(config["budget"]["epochs"])),
            "batch_size": int(attempt_batch),
            "preregistered_batch_size": int(config["budget"]["batch_size"]),
            "batch_size_fallback": fallback,
            "eval_batch_size": int(eval_batch_size),
            "steps_per_epoch": int(fit["steps_per_epoch"]),
            "steps": int(fit["steps"]),
            "samples_seen": int(fit["samples_seen"]),
            **{key: config["budget"][key] for key in
               ("optimizer", "lr", "weight_decay", "grad_clip", "augmentation")},
        },
        "train": {
            "loss": float(fit["train"]["loss"]),
            "top1": float(fit["train"]["top1"]),
            "macro_recall": float(fit["train"]["macro_recall"]),
            "loss_first_epoch": float(fit["history"][0]["loss"]),
            "loss_last_epoch": float(fit["history"][-1]["loss"]),
            "samples": int(fit["train"]["samples"]),
            "steps": int(fit["train"]["steps"]),
            "bomb_bce": float(fit["train"].get("bomb_bce", 0.0)),
            "per_class_recall": fit["train"]["per_class_recall"],
            "majority_baseline_top1": float(fit["train"]["majority_baseline_top1"]),
            "history": [
                {key: item[key] for key in
                 ("epoch", "loss", "top1", "macro_recall", "steps", "samples",
                  "seconds", "samples_per_second", "bomb_bce")}
                | {"grad_norm_preclip_mean": item["grad_norm_preclip_mean"],
                   "grad_norm_postclip_mean": item["grad_norm_postclip_mean"]}
                for item in fit["history"]
            ],
        },
        "val": fit["val"],
        "val_history": fit["val_history"],
        "grad_norm": _grad_summary(fit, epoch_steps=epoch_steps),
        "throughput": _throughput(fit, epochs=epochs,
                                  train_samples=train_loader.samples,
                                  val_samples=val_loader.samples),
        "gpu": fit["gpu"],
        "label_rule": {
            "primary_target": "chosen_onehot_ce",
            "soft_target": False,
            "loss": "cross_entropy(logits, one_hot(chosen_plan.first_action))",
            "bomb_aux_weight": float(spec.bomb_aux_weight),
            "unknown_used_as_negative": False,
            "query_status_used": False,
            "survival_status_used": False,
            "rows_without_target": int(
                train_loader.label_diagnostics.get("rows_without_target", 0)),
            "note": ("the only place a non-chosen candidate enters the objective is "
                     "the CE softmax denominator; no candidate mask, class weight, "
                     "margin or ranking term is applied"),
        },
        "checkpoint": checkpoint,
        "scope": {
            "purpose": "WP04.1 minimal behaviour-cloning smoke (train/val only)",
            "formal_four_arm": False,
            "formal_four_arm_trained": False,
            "data_collection": False,
            "game_launched": False,
            "test_split_read": False,
            "engine_connected": False,
            "epochs_requested": epochs,
            "smoke_rows_per_shard": rows_per_shard,
            "one_seed_per_arm": True,
        },
        "not_claimed": [
            "not a WP04 pass: this is one seed and a partial epoch budget per arm, "
            "not the pre-registered 20-epoch x 3-seed four-arm protocol",
            "not G410-2: no closed-loop run, no survival metric, the game is never "
            "launched",
            "the test split (seeds 18-20) is recorded in the plan but never read, so "
            "no test metric exists for this run",
            "the B1 bomb auxiliary label is constant 0 on every D410-S1 row, so the "
            "auxiliary BCE degenerates to the negative prior and B1 vs B0 cannot "
            "demonstrate a label benefit",
            "one training seed (0) per arm: no seed-variance estimate",
            "the checkpoint is the last epoch's state_dict, not a converged model",
        ],
    }
    report["elapsed_seconds"] = time.perf_counter() - started
    payload = jsonable(report)
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        report["out"] = str(out_path)
    train_loader.close()
    val_loader.close()
    return payload


def headline(payload: Mapping[str, Any]) -> str:
    """One-line-per-fact summary printed by ``--summary``."""

    if payload.get("schema") == SCHEMA_ARMS:
        rows = [
            f"{payload['schema']} wp={payload['wp']} "
            f"runs={payload['budget']['runs_recorded']}"
            f"/{payload['budget']['runs_expected']} partial={payload['partial']}",
            f"samples train={payload['samples']['train']} "
            f"val={payload['samples']['val']} test={payload['samples']['test']} "
            f"(test never read)",
        ]
        for arm in payload.get("order", []):
            entry = payload["arms"].get(arm) or {}
            if not entry.get("runs"):
                rows.append(f"{arm}: missing")
                continue
            agg = entry["aggregate"]
            macro = agg["val_macro_recall"]["mean"]
            top1 = agg["val_top1"]["mean"]
            rows.append(
                f"{arm} ({entry['parameters']} params, {entry['runs']} seeds): "
                f"val top1 {top1:.4f} macroR "
                f"{'n/a' if macro is None else f'{macro:.4f}'} | "
                f"{agg['samples_per_second']['mean']:.1f} samples/s | "
                f"gpu {agg['gpu_peak_allocated_mib']['max']:.0f} MiB")
        return "\n".join(rows)
    if payload.get("schema") == SCHEMA_SMOKE:
        device = payload.get("device") or {}
        device_name = (device.get("device_name") or device.get("device")
                       if isinstance(device, dict) else device)
        rows = [f"{payload['schema']} device={device_name}",
                f"samples train={payload['samples']['train']} "
                f"val={payload['samples']['val']} test={payload['samples']['test']} "
                f"(test never read)"]
        for arm, entry in payload["arms"].items():
            rows.append(
                f"{arm}: train loss {entry['train']['loss']:.4f} "
                f"top1 {entry['train']['top1']:.4f} | val loss {entry['val']['loss']:.4f} "
                f"top1 {entry['val']['top1']:.4f} macroR {entry['val']['macro_recall']:.4f} "
                f"| {entry['budget']['steps']} steps "
                f"{entry['throughput']['samples_per_second']:.1f} samples/s "
                f"| gpu {entry['gpu'].get('max_memory_allocated_mib', 'n/a')} MiB")
        return "\n".join(rows)
    train = payload["train"]
    val = payload["val"]
    thr = payload["throughput"]
    return "\n".join([
        f"{payload['schema']} arm={payload['arm']} seed={payload['seed']} "
        f"epochs={payload['epochs']} device={payload['device']['device']}",
        f"samples train={payload['samples']['train']} val={payload['samples']['val']} "
        f"test={payload['samples']['test']} (never read)",
        f"params={payload['model']['parameters']} "
        f"steps={payload['budget']['steps']} "
        f"({payload['budget']['steps_per_epoch']}/epoch)",
        f"train loss {train['loss']:.4f} top1 {train['top1']:.4f} "
        f"macroR {train['macro_recall']:.4f}",
        f"val   loss {val['loss']:.4f} top1 {val['top1']:.4f} "
        f"macroR {val['macro_recall']:.4f}",
        f"throughput {thr['samples_per_second']:.1f} samples/s "
        f"({thr['steps_per_second']:.2f} steps/s, data {thr['data_fraction_of_train']:.2%})",
        f"gpu peak {payload['gpu'].get('max_memory_allocated_mib', 'n/a')} MiB "
        f"/ reserved {payload['gpu'].get('max_memory_reserved_mib', 'n/a')} MiB",
        f"checkpoint {payload['checkpoint']['path'] if payload['checkpoint'] else 'none'}",
    ])


# ---------------------------------------------------------------------------
# smoke evidence assembly
# ---------------------------------------------------------------------------
def assemble_smoke(run_paths: Sequence[str | Path], out: str | Path | None = None, *,
                   generated_at: str | None = None) -> dict[str, Any]:
    """Merge the per-arm run JSONs into ``evidence/WP04/bc_smoke.json``.

    The assembled file is the *machine-readable* WP04.1 smoke evidence: it keeps
    the pre-registration, the split, the sample counts, both arms' train/val
    metrics, throughput and GPU numbers, and an explicit ``not_claimed`` list.
    """

    runs: list[dict[str, Any]] = []
    for path in run_paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload.get("schema") != SCHEMA_RUN:
            raise BCError(
                f"{path}: schema {payload.get('schema')!r} is not {SCHEMA_RUN!r}")
        payload["_source"] = str(path)
        runs.append(payload)
    if not runs:
        raise BCError("assemble_smoke needs at least one run JSON")
    arms = [run["arm"] for run in runs]
    if len(set(arms)) != len(arms):
        raise BCError(f"duplicate arm in the assembled runs: {arms}")
    split_seeds = {name: list(runs[0]["split"]["seeds"][name]) for name in SPLIT_NAMES}
    for run in runs[1:]:
        other = {name: list(run["split"]["seeds"][name]) for name in SPLIT_NAMES}
        if other != split_seeds:
            raise BCError(
                f"{run['_source']}: split seeds differ from {runs[0]['_source']} "
                f"({other} vs {split_seeds}); the arms are not comparable")
    batch_sizes = {run["arm"]: int(run["budget"]["batch_size"]) for run in runs}
    epochs = {run["arm"]: int(run["epochs"]) for run in runs}
    rows_per_shard = {run["arm"]: run["scope"].get("smoke_rows_per_shard")
                      for run in runs}
    if len(set(rows_per_shard.values())) != 1:
        raise BCError(f"the arms read different smoke row limits: {rows_per_shard}")
    if any(run.get("scope", {}).get("test_split_read") for run in runs):
        raise BCError("a run reports that it read the test split")
    arm_entries: dict[str, Any] = {}
    for run in runs:
        arm_entries[run["arm"]] = {
            "source": run["_source"],
            "exit_code": 0,
            "arm_spec": run["arm_spec"],
            "model": run["model"],
            "seed": int(run["seed"]),
            "epochs": int(run["epochs"]),
            "budget": {
                "steps": int(run["budget"]["steps"]),
                "steps_per_epoch": int(run["budget"]["steps_per_epoch"]),
                "batch_size": int(run["budget"]["batch_size"]),
                "batch_size_fallback": run["budget"]["batch_size_fallback"],
                "samples_seen": int(run["budget"]["samples_seen"]),
                "lr": run["budget"]["lr"],
                "weight_decay": run["budget"]["weight_decay"],
                "grad_clip": run["budget"]["grad_clip"],
            },
            "train": {key: run["train"][key] for key in
                      ("loss", "top1", "macro_recall", "loss_first_epoch",
                       "loss_last_epoch", "steps", "samples", "majority_baseline_top1")},
            "val": {key: run["val"][key] for key in
                    ("loss", "top1", "macro_recall", "samples", "batch_size",
                     "classes_present", "per_class_recall", "per_class_support",
                     "target_distribution", "predicted_distribution",
                     "majority_baseline_top1", "aux", "confusion_matrix")},
            "grad_norm": run["grad_norm"],
            "throughput": run["throughput"],
            "gpu": run["gpu"],
            "checkpoint": run["checkpoint"],
            "elapsed_seconds": run["elapsed_seconds"],
            "label_rule": run["label_rule"],
            "not_claimed": run["not_claimed"],
        }
    first = runs[0]
    payload: dict[str, Any] = {
        "schema": SCHEMA_SMOKE,
        "kind": "bc-smoke",
        "wp": "WP04.1",
        "version": "4.1.0",
        "generated_at": generated_at or utc_now(),
        "tool": "python -m touhou_rl.v410.student.bc --assemble",
        "commands": [run["command"] for run in runs],
        "argv": [run["argv"] for run in runs],
        "purpose": ("WP04.1 fixed label rule + step budget smoke: B0/B1, one seed, "
                    "one epoch, train/val metrics on D410-S1"),
        "preregistration": first["config"],
        "config": first["config"],
        "preregistration_source": first["config_source"],
        "device": first["device"],
        "implementation": {
            "module": "touhou_rl.v410.student.bc",
            "config": "configs/v410/bc_s1_arm.json",
            "data_adapter": "touhou_rl.v410.student.s1_data",
            "model_source": "touhou_rl.v410.student.diagnostics.ProbeNet",
            "device": first["device"],
        },
        "split_seeds": {
            "by": "seed",
            "train": split_seeds["train"],
            "val": split_seeds["val"],
            "test": split_seeds["test"],
            "fractions": first["split"]["fractions"],
            "shard_atomic": True,
            "test_split_read": False,
            "integrity": first["split"]["integrity"],
        },
        "samples": {
            "train": int(first["samples"]["train"]),
            "val": int(first["samples"]["val"]),
            "test": int(first["samples"]["test"]),
            "total_dataset": int(first["samples"]["total_dataset"]),
            "rows_without_target": int(first["samples"]["train_loader_rows_without_target"])
                                   + int(first["samples"]["val_loader_rows_without_target"]),
            "train_label_diagnostics": first["split"]["train"]["label_diagnostics"],
        },
        "arms": arm_entries,
        "order": [run["arm"] for run in runs],
        "throughput": {arm: entry["throughput"] for arm, entry in arm_entries.items()},
        "gpu": {arm: entry["gpu"] for arm, entry in arm_entries.items()},
        "checks": {
            "same_split": True,
            "run_json_implies_exit_zero": True,
            "same_epochs": len(set(epochs.values())) == 1,
            "same_batch_size": len(set(batch_sizes.values())) == 1,
            "same_smoke_row_limit": True,
            "test_split_read": False,
            "test_split_used_for_tuning": False,
            "val_used_for_tuning": False,
            "formal_four_arm_trained": False,
            "engine_connected": False,
            "data_collection": False,
            "game_launched": False,
            "checkpoints_in_repo": False,
            "arms": sorted(arm_entries),
            "epochs": epochs,
            "batch_sizes": batch_sizes,
        },
        "not_claimed": [
            "not a WP04 pass: one seed x one epoch per arm on train/val is a link "
            "check, not the pre-registered 20-epoch x 3-seed four-arm protocol",
            "not G410-2: nothing here is a closed-loop, survival or control result; "
            "the game was never launched",
            "the test split (seeds 18-20) was never read: no test metric exists",
            "single training seed (0) per arm: no seed-variance estimate",
            "the B1 bomb auxiliary label is constant 0 on all 66,143 D410-S1 rows, so "
            "the aux BCE degenerates to the negative prior; B1 vs B0 is not evidence "
            "about an auxiliary-label benefit",
            "B2/B3 (2.6 M parameters) were not trained",
            "checkpoints are run artefacts in .tmp_v410_wp04_bc/ and are not evidence",
        ],
    }
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(jsonable(payload), indent=1, ensure_ascii=False)
                            + "\n", encoding="utf-8")
        payload["out"] = str(out_path)
    return payload


# ---------------------------------------------------------------------------
# WP04.2 — the formal four-arm layer (B0/B1/B2/B3 x 3 seeds x 20 epochs)
# ---------------------------------------------------------------------------
#: Schema of the four-arm pre-registration (``configs/v410/bc_s1_arms.json``).
SCHEMA_ARMS_CONFIG = "v410-bc-s1-arms/1"
#: Schema of one formal arm x seed run JSON.
SCHEMA_ARMS_RUN = "v410-wp04-bc-arm-run/1"
#: Schema written inside every formal-arm checkpoint.
SCHEMA_ARM_CHECKPOINT = "v410-wp04-bc-arm-checkpoint/1"
#: Schema of the assembled ``evidence/WP04/arms.json``.
SCHEMA_ARMS = "v410-wp04-bc-arms/1"
#: Schema of the manifest ``--arms`` writes next to the run JSONs.
SCHEMA_ARMS_MANIFEST = "v410-wp04-bc-arms-manifest/1"

DEFAULT_ARMS_CONFIG = "configs/v410/bc_s1_arms.json"
DEFAULT_ARMS_WORKDIR = ".tmp_v410_wp04_arms"
#: The three training seeds, pre-registered (never tuned).
DEFAULT_ARMS_SEEDS: tuple[int, ...] = (0, 1, 2)
#: The four arms, in reporting order.
ARM_NAMES: tuple[str, ...] = ("B0", "B1", "B2", "B3")

#: Row counts and the step budget derived from them (D410-S1, WP03/WP04.1).
EXPECTED_TRAIN_SAMPLES = 46_397
EXPECTED_VAL_SAMPLES = 9_874
EXPECTED_STEPS_PER_EPOCH = 363

#: The canonical spatial student's parameter count, measured on this box
#: (``model_v3.StudentV3()`` with the canonical config, perception heads included).
SPATIAL_BASE_PARAMETERS = 2_602_490
#: ``Linear(trunk=512, 1)``: the binary bomb head of B3.
SPATIAL_BOMB_HEAD_PARAMETERS = 513
#: B2 = the canonical base minus its 2-way bomb head (1,026) and value head (513).
B2_PARAMETERS = 2_600_951
#: B3 = B2 + the 513-parameter binary bomb head.
B3_PARAMETERS = 2_601_464
#: The parameter band a spatial arm must land in (13-P3 §2.3 / T4 card).
SPATIAL_PARAMETER_BAND: tuple[int, int] = (2_000_000, 6_000_000)


@dataclass(frozen=True)
class FormalArm:
    """One arm of the pre-registered WP04.2 four-arm matrix."""

    name: str
    family: str          # "probe" (WP04.0 ProbeNet) | "spatial" (model_v3 adapter)
    parameters: int
    bomb_head: bool
    bomb_aux_weight: float
    base: str
    model_class: str
    description: str

    def as_json(self) -> dict[str, Any]:
        return {
            "arm": self.name,
            "family": self.family,
            "base": self.base,
            "model_class": self.model_class,
            "parameters": int(self.parameters),
            "bomb_head": bool(self.bomb_head),
            "bomb_aux_weight": float(self.bomb_aux_weight),
            "description": self.description,
        }


FORMAL_ARMS: dict[str, FormalArm] = {
    "B0": FormalArm(
        name="B0", family="probe", parameters=B0_PARAMETERS, bomb_head=False,
        bomb_aux_weight=0.0, base="B0",
        model_class="touhou_rl.v410.student.diagnostics.ProbeNet",
        description=("731,802-parameter ProbeNet, chosen one-hot CE only; no "
                     "auxiliary head and no auxiliary loss")),
    "B1": FormalArm(
        name="B1", family="probe", parameters=B1_PARAMETERS, bomb_head=True,
        bomb_aux_weight=0.5, base="B0",
        model_class="touhou_rl.v410.student.bc.BombAuxNet",
        description=("B0 + a 129-parameter bomb head (731,931 total) + bomb BCE "
                     "auxiliary loss at weight 0.5")),
    "B2": FormalArm(
        name="B2", family="spatial", parameters=B2_PARAMETERS, bomb_head=False,
        bomb_aux_weight=0.0, base="B2",
        model_class="touhou_rl.v410.student.bc.SpatialBombNet",
        description=("model_v3 canonical spatial student (2,602,490 parameters) "
                     "adapted to the WP04.1 label rule: policy head only, its "
                     "2-way bomb head and value head removed (2,600,951), no aux")),
    "B3": FormalArm(
        name="B3", family="spatial", parameters=B3_PARAMETERS, bomb_head=True,
        bomb_aux_weight=0.5, base="B2",
        model_class="touhou_rl.v410.student.bc.SpatialBombNet",
        description=("B2 + a 513-parameter binary bomb head (2,601,464 total) + "
                     "bomb BCE auxiliary loss at weight 0.5")),
}


def formal_arm_spec(arm: str) -> FormalArm:
    """Normalise an arm name for the WP04.2 four-arm layer (fail closed).

    This is deliberately a *separate* accessor from :func:`arm_spec`: the WP04.1
    smoke contract (B0/B1 implemented, B2/B3 refused) is frozen and must keep
    raising on B2/B3, so the four-arm matrix is addressed through this entry
    point instead.
    """

    key = str(arm).strip().upper()
    if key in FORMAL_ARMS:
        return FORMAL_ARMS[key]
    raise BCError(f"unknown WP04.2 arm {arm!r}; the pre-registered matrix is "
                  f"{list(ARM_NAMES)}")


class SpatialBombNet(nn.Module):
    """WP04.2 adapter: the canonical spatial student under the WP04.1 label rule.

    ``model_v3.StudentV3`` is imported read-only and never modified on disk.  The
    adapter only re-wires the *heads* the BC arms need:

    * the play/HUD/action-history encoders, the spatial readout and the 512-wide
      trunk are the canonical ones, untouched;
    * the value head is deleted for **every** spatial arm (no value label exists
      on D410-S1);
    * B2 has no bomb head at all; B3 replaces the canonical 2-way bomb head with
      a :class:`torch.nn.Linear` ``(512, 1)`` binary head (513 parameters), so
      B3 - B2 is exactly the 513-parameter head plus the 0.5-weighted aux loss.

    ``forward_heads`` returns ``(move_logits (B,18), bomb_logits (B,) | None)``,
    the same contract as :class:`BombAuxNet`, so the trainer, the loss and the
    evaluator are shared with the WP04.1 arms.
    """

    def __init__(self, base: nn.Module, *, arm: str, bomb_head: bool,
                 bomb_aux_weight: float) -> None:
        super().__init__()
        self.base = base
        self.bc_arm = str(arm)
        self.bc_bomb_head = bool(bomb_head)
        self.bc_bomb_aux_weight = float(bomb_aux_weight)

    def config(self) -> dict[str, Any]:
        return {
            "adapter": "touhou_rl.v410.student.bc.SpatialBombNet",
            "source": "touhou_rl.v400.student.model_v3.StudentV3",
            "arm": self.bc_arm,
            "bomb_head": self.bc_bomb_head,
            "base": self.base.config(),
        }

    def forward_heads(self, play: torch.Tensor, hud: torch.Tensor,
                      act_hist: torch.Tensor
                      ) -> tuple[torch.Tensor, torch.Tensor | None]:
        features = self.base.play(play)
        trunk_input = torch.cat([
            self.base.readout(features),
            self.base.hud(hud),
            self.base.history(act_hist),
        ], dim=1)
        hidden = self.base.trunk(trunk_input)
        bomb = (self.base.bomb_head(hidden).squeeze(-1)
                if self.bc_bomb_head else None)
        return self.base.move_head(hidden), bomb

    def forward(self, play: torch.Tensor, hud: torch.Tensor,
                act_hist: torch.Tensor) -> torch.Tensor:
        return self.forward_heads(play, hud, act_hist)[0]


def spatial_base() -> nn.Module:
    """Build the canonical ``model_v3.StudentV3`` (read-only import) and pin it."""

    from touhou_rl.v400.student import model_v3   # read-only import, no v400 edits

    base = model_v3.StudentV3()
    count = parameters_count(base)
    if count != SPATIAL_BASE_PARAMETERS:
        raise BCError(
            f"the canonical spatial base built {count} parameters, this box "
            f"measured {SPATIAL_BASE_PARAMETERS}; the v400 model space drifted")
    return base


def _build_spatial_arm(spec: FormalArm) -> nn.Module:
    base = spatial_base()
    trunk = int(base.trunk_width)
    if hasattr(base, "value_head"):
        del base.value_head
    if spec.bomb_head:
        base.bomb_head = nn.Linear(trunk, 1)
        if parameters_count(base.bomb_head) != SPATIAL_BOMB_HEAD_PARAMETERS:
            raise BCError("the spatial bomb head is not the pinned 513 parameters")
    elif hasattr(base, "bomb_head"):
        del base.bomb_head
    model = SpatialBombNet(base, arm=spec.name, bomb_head=spec.bomb_head,
                           bomb_aux_weight=spec.bomb_aux_weight)
    count = parameters_count(model)
    if count != spec.parameters:
        raise BCError(
            f"{spec.name}: the spatial adapter built {count} parameters, the "
            f"pre-registration pins {spec.parameters}")
    low, high = SPATIAL_PARAMETER_BAND
    if not low <= count <= high:
        raise BCError(
            f"{spec.name}: {count:,} parameters is outside the {low:,}-{high:,} "
            f"band the spatial arm must stay in")
    return model


def build_formal_model(arm: str) -> nn.Module:
    """Build one WP04.2 arm's network (fail closed on a parameter drift).

    B0/B1 go through :func:`build_model`, i.e. exactly the WP04.1 model space;
    B2/B3 go through the spatial adapter.  No seeding happens here: the caller
    owns the RNG state.
    """

    spec = formal_arm_spec(arm)
    if spec.family == "probe":
        return build_model(spec.name)
    model = _build_spatial_arm(spec)
    model.bc_arm = spec.name     # type: ignore[assignment]
    return model


# -- the four-arm pre-registration -------------------------------------------------
def canonical_arms_preregistration() -> dict[str, Any]:
    """The in-code WP04.2 pre-registration (the fail-closed reference)."""

    return json.loads(json.dumps(ARMS_PREREGISTRATION))


ARMS_PREREGISTRATION: dict[str, Any] = {
    "schema": SCHEMA_ARMS_CONFIG,
    "wp": "WP04.2",
    "version": "4.1.0",
    "labels": {
        "primary_target": "chosen_onehot_ce",
        "soft_target": False,
        "bomb_aux": "binary_cross_entropy_with_logits",
        "bomb_aux_weight": {"B0": 0.0, "B1": 0.5, "B2": 0.0, "B3": 0.5},
        "unknown_used_as_negative": False,
        "unknown_role": "diagnostic_only",
        "query_status_role": "diagnostic_only",
        "survival_status_role": "diagnostic_only",
        "rows_without_chosen": "excluded_and_counted",
    },
    "split": {
        "by": "seed",
        "fractions": {"train": 0.70, "val": 0.15, "test": 0.15},
        "shard_atomic": True,
        "train_seeds": list(SPLIT_SEEDS["train"]),
        "val_seeds": list(SPLIT_SEEDS["val"]),
        "test_seeds": list(SPLIT_SEEDS["test"]),
        "test_role": "never_read_in_wp04.2",
    },
    "budget": {
        "epochs": DEFAULT_EPOCHS,
        "batch_size": DEFAULT_BATCH_SIZE,
        "train_samples": EXPECTED_TRAIN_SAMPLES,
        "val_samples": EXPECTED_VAL_SAMPLES,
        "steps_per_epoch": EXPECTED_STEPS_PER_EPOCH,
        "steps_per_epoch_rule": "ceil(train_samples / batch_size)",
        "optimizer": "AdamW",
        "lr": DEFAULT_LR,
        "weight_decay": DEFAULT_WEIGHT_DECAY,
        "grad_clip": DEFAULT_GRAD_CLIP,
        "augmentation": False,
        "eval_batch_size": DEFAULT_EVAL_BATCH_SIZE,
        "fallback_batch_size": FALLBACK_BATCH_SIZE,
        "seeds": list(DEFAULT_ARMS_SEEDS),
        "runs": len(ARM_NAMES) * len(DEFAULT_ARMS_SEEDS),
    },
    "model": {arm: {"family": spec.family, "parameters": spec.parameters,
                    "bomb_head": spec.bomb_head, "base": spec.base,
                    "class": spec.model_class}
              for arm, spec in FORMAL_ARMS.items()},
}


def _as_int(value: Any) -> int | None:
    """``int(value)`` or ``None`` — so a tampered config fails closed as a BCError."""

    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def validate_arms_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Refuse a four-arm config that drifted from the frozen pre-registration."""

    problems: list[str] = []
    if config.get("schema") != SCHEMA_ARMS_CONFIG:
        problems.append(f"schema {config.get('schema')!r} != {SCHEMA_ARMS_CONFIG!r}")
    labels = config.get("labels") or {}
    if labels.get("primary_target") != "chosen_onehot_ce":
        problems.append("labels.primary_target must be 'chosen_onehot_ce'")
    if labels.get("soft_target") is not False:
        problems.append("labels.soft_target must be false (S1 soft targets degenerate)")
    if labels.get("unknown_used_as_negative") is not False:
        problems.append("labels.unknown_used_as_negative must be false")
    weights = labels.get("bomb_aux_weight") or {}
    for arm in ARM_NAMES:
        expected = float(FORMAL_ARMS[arm].bomb_aux_weight)
        actual = weights.get(arm)
        if actual is None or abs(float(actual) - expected) > 1e-12:
            problems.append(f"labels.bomb_aux_weight[{arm}] must be {expected}")
    split = config.get("split") or {}
    if split.get("by") != "seed" or split.get("shard_atomic") is not True:
        problems.append("split must be by whole seed and shard-atomic")
    for name in SPLIT_NAMES:
        recorded = tuple(_as_int(seed) for seed in (split.get(f"{name}_seeds") or ()))
        if recorded != SPLIT_SEEDS[name]:
            problems.append(f"split.{name}_seeds must be {list(SPLIT_SEEDS[name])}, "
                            f"got {list(recorded)}")
    budget = config.get("budget") or {}
    for key, expected in (("epochs", DEFAULT_EPOCHS),
                          ("batch_size", DEFAULT_BATCH_SIZE),
                          ("eval_batch_size", DEFAULT_EVAL_BATCH_SIZE),
                          ("train_samples", EXPECTED_TRAIN_SAMPLES),
                          ("val_samples", EXPECTED_VAL_SAMPLES)):
        actual = _as_int(budget.get(key))
        if actual is None or actual != int(expected):
            problems.append(f"budget.{key} must be {expected}")
    steps = _as_int(budget.get("steps_per_epoch"))
    if steps is None or steps != math.ceil(EXPECTED_TRAIN_SAMPLES / DEFAULT_BATCH_SIZE):
        problems.append(
            f"budget.steps_per_epoch must be "
            f"{math.ceil(EXPECTED_TRAIN_SAMPLES / DEFAULT_BATCH_SIZE)}")
    for key, expected in (("lr", DEFAULT_LR), ("weight_decay", DEFAULT_WEIGHT_DECAY),
                          ("grad_clip", DEFAULT_GRAD_CLIP)):
        actual = budget.get(key)
        try:
            matches = actual is not None and abs(float(actual) - float(expected)) <= 1e-12
        except (TypeError, ValueError):
            matches = False
        if not matches:
            problems.append(f"budget.{key} must be {expected}")
    if budget.get("optimizer") != "AdamW":
        problems.append("budget.optimizer must be AdamW")
    if budget.get("augmentation") is not False:
        problems.append("budget.augmentation must be false")
    seeds = tuple(_as_int(seed) for seed in (budget.get("seeds") or ()))
    if seeds != DEFAULT_ARMS_SEEDS:
        problems.append(f"budget.seeds must be {list(DEFAULT_ARMS_SEEDS)}, got "
                        f"{list(seeds)}")
    model = config.get("model") or {}
    for arm in ARM_NAMES:
        entry = model.get(arm) or {}
        expected = FORMAL_ARMS[arm]
        if _as_int(entry.get("parameters")) != expected.parameters:
            problems.append(f"model.{arm}.parameters must be {expected.parameters}")
        if bool(entry.get("bomb_head")) is not expected.bomb_head:
            problems.append(f"model.{arm}.bomb_head must be {expected.bomb_head}")
        if entry.get("family") != expected.family:
            problems.append(f"model.{arm}.family must be {expected.family!r}")
    if problems:
        raise BCError(
            "WP04.2 four-arm config mismatch (the frozen label rule / split / "
            "budget / model space must not change mid-protocol):\n  - "
            + "\n  - ".join(problems))
    return dict(config)


def load_arms_config(path: str | Path | None = None) -> dict[str, Any]:
    """Load the four-arm pre-registration (default: the in-code copy)."""

    if path is None:
        return canonical_arms_preregistration()
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise BCError(f"{path}: the four-arm config is not a JSON object")
    return validate_arms_config(deep_merge(canonical_arms_preregistration(), payload))


# -- one arm x seed -----------------------------------------------------------------
def _gradient_coverage(spec: FormalArm, train_loader: S1BCLoader, *,
                       device: torch.device, batch_size: int) -> dict[str, Any]:
    """Which parameters actually receive a gradient on a real batch.

    A spatial arm keeps the canonical perception heads in its parameter count even
    though no BC arm trains them; this probe records the numerator (*parameters
    with a non-zero gradient*) so the evidence cannot imply the whole network is
    supervised.  It runs on a throw-away model before the training seed is
    applied, so it cannot perturb the arm's initialisation.
    """

    torch.manual_seed(0)
    model = build_formal_model(spec.name).to(device).train()
    try:
        batch = next(train_loader.iter_batches(batch_size=int(batch_size),
                                               shuffle=False))
        tensors = batch.tensors(device)
        logits, bomb_logits = forward_logits(model, tensors)
        loss, _ = bc_loss(logits, tensors["onehot"], bomb_logits=bomb_logits,
                          bomb=tensors["bomb"],
                          bomb_aux_weight=spec.bomb_aux_weight)
        loss.backward()
        total = parameters_count(model)
        active = sum(parameter.numel() for parameter in model.parameters()
                     if parameter.grad is not None
                     and bool(parameter.grad.abs().sum().item() > 0.0))
        return {
            "parameters_total": int(total),
            "parameters_with_nonzero_grad": int(active),
            "fraction": float(active / total) if total else 0.0,
            "method": ("one forward/backward on the first train batch of a "
                       "throw-away model of the same arm before the training seed "
                       "is applied; parameters with a non-zero gradient"),
            "note": ("a spatial arm's parameter count includes the canonical "
                     "perception heads, which no BC arm trains"),
        }
    finally:
        model.to("cpu")
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _arm_checkpoint_payload(model: nn.Module, spec: FormalArm, *, seed: int,
                            epochs: int, plan: SplitPlan,
                            config: Mapping[str, Any],
                            fit: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "schema": SCHEMA_ARM_CHECKPOINT,
        "wp": "WP04.2",
        "created_at": utc_now(),
        "arm": spec.name,
        "arm_spec": spec.as_json(),
        "family": spec.family,
        "seed": int(seed),
        "epochs": int(epochs),
        "last_epoch": int(fit["train"].get("epoch", epochs)),
        "model_class": spec.model_class,
        "model_config": model_config_of(model),
        "parameters": int(parameters_count(model)),
        "state_dict": {key: value.detach().cpu()
                       for key, value in model.state_dict().items()},
        "optimiser": dict(fit["optimiser"]),
        "split": plan.as_json(),
        "budget": {
            "epochs": int(epochs),
            "batch_size": int(fit["batch_size"]),
            "steps_per_epoch": int(fit["steps_per_epoch"]),
            "steps": int(fit["steps"]),
            "samples_seen": int(fit["samples_seen"]),
        },
        "metrics": {
            "train": {key: fit["train"].get(key) for key in
                      ("loss", "top1", "macro_recall", "samples", "steps")},
            "val": {key: fit["val"].get(key) for key in
                    ("loss", "top1", "macro_recall", "samples")},
        },
        "config": dict(config),
    }


def train_run(arm: str, seed: int, epochs: int | None = None, *,
              audit_path: str | Path = DEFAULT_AUDIT,
              repo_root: str | Path = DEFAULT_REPO_ROOT,
              config_path: str | Path | None = DEFAULT_ARMS_CONFIG,
              out: str | Path | None = None,
              workdir: str | Path = DEFAULT_ARMS_WORKDIR,
              device: str = "auto",
              batch_size: int | None = None,
              eval_batch_size: int | None = None,
              rows_per_shard: int | None = None,
              save_checkpoint: bool = True,
              probe_gradient_coverage: bool = True,
              argv: Sequence[str] | None = None,
              log: Any = None) -> dict[str, Any]:
    """Train one WP04.2 arm x seed on the pre-registered split and report it.

    Everything is measured: real ``samples_seen``, ``steps``, samples/s, GPU peak,
    parameter count, train/val loss, top-1, macro recall, action distributions and
    the bomb auxiliary.  The test split is never read.  On CUDA out-of-memory the
    run is repeated once at :data:`FALLBACK_BATCH_SIZE` and the fallback is
    recorded for that arm and seed, exactly as the pre-registration allows.
    """

    started = time.perf_counter()
    recorded_argv = list(sys.argv[1:] if argv is None else argv)
    spec = formal_arm_spec(arm)
    repo_root = Path(repo_root)
    resolved_config = Path(config_path) if config_path is not None else None
    if resolved_config is not None and not resolved_config.is_absolute():
        candidate = repo_root / resolved_config
        resolved_config = candidate if candidate.is_file() else resolved_config
    config = load_arms_config(resolved_config)
    epochs = int(config["budget"]["epochs"] if epochs is None else epochs)
    if epochs < 1:
        raise BCError(f"epochs must be >= 1, got {epochs}")
    audit = Path(audit_path)
    if not audit.is_absolute():
        audit = repo_root / audit
    if not audit.is_file():
        raise BCError(f"missing WP03 audit: {audit}")
    batch_size = int(batch_size if batch_size is not None
                     else config["budget"]["batch_size"])
    eval_batch_size = int(eval_batch_size if eval_batch_size is not None
                          else config["budget"]["eval_batch_size"])
    if batch_size < 1 or eval_batch_size < 1:
        raise BCError("batch sizes must be positive")
    resolved_device = resolve_device(str(device))
    if resolved_device.type == "cuda":
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    if log is not None:
        log(f"[{spec.name}] WP04.2 run seed={seed} epochs={epochs} "
            f"device={resolved_device} batch={batch_size} "
            f"eval_batch={eval_batch_size} parameters={spec.parameters}")

    refs, plan = load_split_plan(audit, repo_root=repo_root)
    integrity = assert_shard_atomic(refs, plan)
    loaders = make_loaders(audit, ("train", "val"), repo_root=repo_root,
                          rows_per_shard=rows_per_shard)
    train_loader, val_loader = loaders["train"], loaders["val"]
    test_seeds = list(plan.seeds["test"])
    test_samples = 0
    for plan_seed in test_seeds:
        test_samples += sum(ref.decisions for ref in refs if ref.seed == plan_seed)
    if rows_per_shard is not None:
        test_samples = min(test_samples, len(test_seeds) * int(rows_per_shard))

    steps_per_epoch = int(math.ceil(train_loader.samples / batch_size))
    if rows_per_shard is None:
        # Fail closed *before* spending GPU time on a drifted dataset.
        if train_loader.samples != EXPECTED_TRAIN_SAMPLES:
            raise BCError(
                f"train split has {train_loader.samples} rows, the pre-registration "
                f"pins {EXPECTED_TRAIN_SAMPLES}")
        if val_loader.samples != EXPECTED_VAL_SAMPLES:
            raise BCError(
                f"val split has {val_loader.samples} rows, the pre-registration "
                f"pins {EXPECTED_VAL_SAMPLES}")
        if steps_per_epoch != EXPECTED_STEPS_PER_EPOCH:
            raise BCError(
                f"steps/epoch would be {steps_per_epoch}, the pre-registration "
                f"pins {EXPECTED_STEPS_PER_EPOCH} "
                f"(ceil({train_loader.samples}/{batch_size}))")

    coverage = None
    if probe_gradient_coverage:
        coverage = _gradient_coverage(spec, train_loader, device=resolved_device,
                                      batch_size=batch_size)
        if log is not None:
            log(f"[{spec.name}] gradient coverage "
                f"{coverage['parameters_with_nonzero_grad']}/"
                f"{coverage['parameters_total']} parameters")

    fallback: dict[str, Any] = {"used": False}
    attempt_batch = batch_size
    while True:
        try:
            torch.manual_seed(int(seed))
            np.random.seed(int(seed) % (2 ** 32))
            model = build_formal_model(spec.name)
            fit = _fit(model, spec, train_loader=train_loader, val_loader=val_loader,
                       seed=int(seed), epochs=epochs, batch_size=attempt_batch,
                       eval_batch_size=eval_batch_size, device=resolved_device,
                       lr=float(config["budget"]["lr"]),
                       weight_decay=float(config["budget"]["weight_decay"]),
                       grad_clip=float(config["budget"]["grad_clip"]),
                       log=log)
            break
        except RuntimeError as exc:                      # pragma: no cover - GPU only
            out_of_memory = "out of memory" in str(exc).lower()
            if (out_of_memory and resolved_device.type == "cuda"
                    and attempt_batch > FALLBACK_BATCH_SIZE):
                torch.cuda.empty_cache()
                fallback = {"used": True, "from": int(attempt_batch),
                            "to": FALLBACK_BATCH_SIZE,
                            "reason": f"cuda out of memory: {exc}".strip()[:400]}
                if log is not None:
                    log(f"[{spec.name}] OOM at batch {attempt_batch}: retrying with "
                        f"{FALLBACK_BATCH_SIZE} (recorded for this arm and seed)")
                attempt_batch = FALLBACK_BATCH_SIZE
                continue
            raise
    fit["batch_size"] = int(attempt_batch)
    if device != "cpu":
        fit["gpu"] = {**fit["gpu"], **{key: value for key, value in
                                       device_report(resolved_device).items()
                                       if key not in fit["gpu"]}}

    checkpoint: dict[str, Any] | None = None
    if save_checkpoint:
        directory = Path(workdir)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{spec.name.lower()}_seed{int(seed)}_last.pt"
        torch.save(_arm_checkpoint_payload(model, spec, seed=int(seed),
                                           epochs=epochs, plan=plan,
                                           config=config, fit=fit), path)
        checkpoint = {
            "path": str(path),
            "bytes": int(path.stat().st_size),
            "sha256": sha256_file(path),
            "format": "torch.save (schema v410-wp04-bc-arm-checkpoint/1)",
            "content": ("last-epoch state_dict + model config + arm + split + "
                        "budget + metrics + four-arm pre-registration"),
            "in_repo": False,
            "gitignored": True,
        }

    epoch_steps = int(fit["steps_per_epoch"])
    report: dict[str, Any] = {
        "schema": SCHEMA_ARMS_RUN,
        "kind": "bc-arm-run",
        "wp": "WP04.2",
        "version": "4.1.0",
        "run_id": f"{spec.name}_s{int(seed)}",
        "generated_at": utc_now(),
        "tool": "python -m touhou_rl.v410.student.bc",
        "command": " ".join([Path(sys.executable).name, "-m",
                             "touhou_rl.v410.student.bc", *recorded_argv]),
        "argv": recorded_argv,
        "arm": spec.name,
        "arm_spec": spec.as_json(),
        "family": spec.family,
        "seed": int(seed),
        "epochs": epochs,
        "device": {**device_report(resolved_device), "requested": str(device),
                   "runtime_device": str(resolved_device)},
        "config": config,
        "config_source": {
            "path": str(resolved_config) if resolved_config is not None else "in-code",
            "sha256": (sha256_file(resolved_config)
                       if resolved_config is not None and resolved_config.is_file()
                       else None),
        },
        "model": {
            "class": spec.model_class,
            "family": spec.family,
            "config": model_config_of(model),
            "parameters": int(parameters_count(model)),
            "pinned_parameters": int(spec.parameters),
            "parameter_band": list(SPATIAL_PARAMETER_BAND)
                              if spec.family == "spatial" else None,
            "bomb_head": bool(spec.bomb_head),
            "bomb_aux_weight": float(spec.bomb_aux_weight),
            "gradient_coverage": coverage,
        },
        "split": {
            **plan.as_json(),
            "integrity": integrity,
            "audit": str(audit),
            "audit_sha256": sha256_file(audit),
            "samples": {"train": train_loader.samples, "val": val_loader.samples,
                        "test": int(test_samples)},
            "train": train_loader.summary(),
            "val": val_loader.summary(),
            "test_split_read": False,
        },
        "samples": {"train": train_loader.samples, "val": val_loader.samples,
                    "test": int(test_samples),
                    "total_dataset": int(sum(ref.decisions for ref in refs)),
                    "train_loader_rows_without_target": int(
                        train_loader.label_diagnostics.get("rows_without_target", 0)),
                    "val_loader_rows_without_target": int(
                        val_loader.label_diagnostics.get("rows_without_target", 0))},
        "budget": {
            "epochs": epochs,
            "preregistered_epochs": int(config["budget"]["epochs"]),
            "full_preregistered_budget": bool(epochs >= int(config["budget"]["epochs"])),
            "batch_size": int(attempt_batch),
            "preregistered_batch_size": int(config["budget"]["batch_size"]),
            "batch_size_fallback": fallback,
            "eval_batch_size": int(eval_batch_size),
            "steps_per_epoch": int(fit["steps_per_epoch"]),
            "preregistered_steps_per_epoch": int(config["budget"]["steps_per_epoch"]),
            "steps": int(fit["steps"]),
            "samples_seen": int(fit["samples_seen"]),
            **{key: config["budget"][key] for key in
               ("optimizer", "lr", "weight_decay", "grad_clip", "augmentation")},
        },
        "train": {
            "loss": float(fit["train"]["loss"]),
            "top1": float(fit["train"]["top1"]),
            "macro_recall": float(fit["train"]["macro_recall"]),
            "loss_first_epoch": float(fit["history"][0]["loss"]),
            "loss_last_epoch": float(fit["history"][-1]["loss"]),
            "samples": int(fit["train"]["samples"]),
            "steps": int(fit["train"]["steps"]),
            "bomb_bce": float(fit["train"].get("bomb_bce", 0.0)),
            "per_class_recall": fit["train"]["per_class_recall"],
            "majority_baseline_top1": float(fit["train"]["majority_baseline_top1"]),
            "history": [
                {key: item[key] for key in
                 ("epoch", "loss", "top1", "macro_recall", "steps", "samples",
                  "seconds", "samples_per_second", "bomb_bce")}
                | {"grad_norm_preclip_mean": item["grad_norm_preclip_mean"],
                   "grad_norm_postclip_mean": item["grad_norm_postclip_mean"]}
                for item in fit["history"]
            ],
        },
        "val": fit["val"],
        "val_history": fit["val_history"],
        "grad_norm": _grad_summary(fit, epoch_steps=epoch_steps),
        "throughput": _throughput(fit, epochs=epochs,
                                  train_samples=train_loader.samples,
                                  val_samples=val_loader.samples),
        "gpu": fit["gpu"],
        "label_rule": {
            "primary_target": "chosen_onehot_ce",
            "soft_target": False,
            "loss": "cross_entropy(logits, one_hot(chosen_plan.first_action))",
            "bomb_aux_weight": float(spec.bomb_aux_weight),
            "unknown_used_as_negative": False,
            "query_status_used": False,
            "survival_status_used": False,
            "rows_without_target": int(
                train_loader.label_diagnostics.get("rows_without_target", 0)),
            "note": ("the only place a non-chosen candidate enters the objective is "
                     "the CE softmax denominator; no candidate mask, class weight, "
                     "margin or ranking term is applied"),
        },
        "checkpoint": checkpoint,
        "scope": {
            "purpose": ("WP04.2 formal controlled behaviour-cloning four-arm run on "
                        "D410-S1 (offline train/val only)"),
            "formal_four_arm": True,
            "formal_four_arm_trained": False,
            "arm": spec.name,
            "seed": int(seed),
            "data_collection": False,
            "game_launched": False,
            "engine_connected": False,
            "test_split_read": False,
            "rows_per_shard": rows_per_shard,
            "one_seed_per_arm": False,
            "hyperparameter_search": False,
            "model_selection": "none: the last epoch of the fixed 20 is reported",
            "epochs_requested": epochs,
        },
        "not_claimed": [
            "not G410-2: no closed-loop run, no survival metric, no engine; the "
            "game is never launched and no data is collected",
            "not the final student: this is one arm x one training seed of the "
            "WP04.2 matrix, evaluated offline on the val split only",
            "the test split (seeds 18-20) is recorded in the plan and never read, "
            "so no test metric exists for this run",
            "the bomb label is constant 0 on every D410-S1 row, so the auxiliary "
            "BCE degenerates to the negative prior; B1 vs B0 and B3 vs B2 cannot "
            "demonstrate an auxiliary-label benefit",
            "no early stopping, no learning-rate schedule, no hyper-parameter "
            "search and no val-based model selection: epoch 20 is reported",
            "the checkpoint is the last epoch's state_dict in a gitignored run "
            "directory; it is a run artefact, not evidence of convergence",
        ],
    }
    report["elapsed_seconds"] = time.perf_counter() - started
    payload = jsonable(report)
    if out is not None:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        payload["out"] = str(out_path)
    train_loader.close()
    val_loader.close()
    return payload


# -- the matrix and the assembled evidence ------------------------------------------
def run_matrix(arms: Sequence[str] = ARM_NAMES,
               seeds: Sequence[int] = DEFAULT_ARMS_SEEDS, *,
               epochs: int | None = None,
               audit_path: str | Path = DEFAULT_AUDIT,
               repo_root: str | Path = DEFAULT_REPO_ROOT,
               config_path: str | Path | None = DEFAULT_ARMS_CONFIG,
               workdir: str | Path = DEFAULT_ARMS_WORKDIR,
               runs_dir: str | Path | None = None,
               device: str = "auto",
               batch_size: int | None = None,
               eval_batch_size: int | None = None,
               rows_per_shard: int | None = None,
               save_checkpoint: bool = True,
               resume: bool = True,
               argv: Sequence[str] | None = None,
               log: Any = None) -> dict[str, Any]:
    """Run the arm x seed matrix and write one run JSON + a manifest per run.

    Every run is attempted; a failing run is recorded with its real exit code and
    the loop continues, so the evidence never has to invent a missing number.  The
    manifest is rewritten after every run, so an interrupted matrix still leaves a
    truthful partial record.
    """

    started = utc_now()
    recorded_argv = list(sys.argv[1:] if argv is None else argv)
    arms = [formal_arm_spec(arm).name for arm in arms]
    seeds = [int(seed) for seed in seeds]
    if not arms or not seeds:
        raise BCError("the matrix needs at least one arm and one seed")
    directory = Path(runs_dir if runs_dir is not None else workdir)
    directory.mkdir(parents=True, exist_ok=True)
    manifest_path = directory / "arms_manifest.json"
    manifest: dict[str, Any] = {
        "schema": SCHEMA_ARMS_MANIFEST,
        "kind": "bc-arms-manifest",
        "wp": "WP04.2",
        "version": "4.1.0",
        "generated_at": started,
        "updated_at": started,
        "tool": "python -m touhou_rl.v410.student.bc",
        "command": " ".join([Path(sys.executable).name, "-m",
                             "touhou_rl.v410.student.bc", *recorded_argv]),
        "argv": recorded_argv,
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device_report(resolve_device(str(device))),
        "config_source": {
            "path": str(config_path) if config_path is not None else "in-code",
            "sha256": (sha256_file(Path(config_path))
                       if config_path is not None and Path(config_path).is_file()
                       else None),
        },
        "arms": arms,
        "seeds": seeds,
        "runs": [],
    }
    for arm in arms:
        for seed in seeds:
            run_id = f"{arm}_s{seed}"
            out = directory / f"{run_id}.json"
            entry: dict[str, Any] = {"run_id": run_id, "arm": arm, "seed": seed,
                                     "out": str(out)}
            if resume and out.is_file():
                try:
                    existing = json.loads(out.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    existing = {}
                if (existing.get("schema") == SCHEMA_ARMS_RUN
                        and existing.get("arm") == arm
                        and int(existing.get("seed", -1)) == seed):
                    entry.update(status="ok", exit_code=0, reused=True,
                                 seconds=float(existing.get("elapsed_seconds", 0.0)))
                    manifest["runs"].append(entry)
                    if log is not None:
                        log(f"[{arm}] seed {seed}: reusing {out}")
                    _write_json(manifest_path, manifest)
                    continue
            entry["started_at"] = utc_now()
            run_started = time.perf_counter()
            try:
                payload = train_run(
                    arm, seed, epochs, audit_path=audit_path, repo_root=repo_root,
                    config_path=config_path, out=out, workdir=workdir,
                    device=device, batch_size=batch_size,
                    eval_batch_size=eval_batch_size, rows_per_shard=rows_per_shard,
                    save_checkpoint=save_checkpoint, argv=recorded_argv, log=log)
                entry.update(status="ok", exit_code=0,
                             elapsed_seconds=float(payload["elapsed_seconds"]),
                             val_top1=float(payload["val"]["top1"]),
                             val_macro_recall=float(payload["val"]["macro_recall"]),
                             val_loss=float(payload["val"]["loss"]))
            except (BCError, S1DataError) as exc:
                entry.update(status="failed", exit_code=2,
                             error=f"{type(exc).__name__}: {exc}"[:800])
            except Exception as exc:                 # noqa: BLE001 - recorded, not hidden
                entry.update(status="failed", exit_code=1,
                             error=f"{type(exc).__name__}: {exc}"[:800])
            entry["seconds"] = round(time.perf_counter() - run_started, 2)
            entry["finished_at"] = utc_now()
            manifest["runs"].append(entry)
            _write_json(manifest_path, manifest)
            if log is not None:
                log(f"[{arm}] seed {seed}: {entry['status']} "
                    f"(exit {entry['exit_code']}, {entry['seconds']:.1f}s)")
    manifest["updated_at"] = utc_now()
    manifest["failed"] = [run["run_id"] for run in manifest["runs"]
                          if run.get("status") != "ok"]
    manifest["partial"] = bool(manifest["failed"]) or len(manifest["runs"]) < (
        len(arms) * len(seeds))
    manifest_path.write_text(
        json.dumps(jsonable(manifest), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")
    manifest["out"] = str(manifest_path)
    return manifest


def _write_json(path: str | Path, payload: Mapping[str, Any]) -> None:
    Path(path).write_text(
        json.dumps(jsonable(payload), indent=1, ensure_ascii=False) + "\n",
        encoding="utf-8")


def _stat(values: Sequence[float]) -> dict[str, Any]:
    """Descriptive statistics of a 3-value seed set (no inferential claim)."""

    array = np.asarray([float(value) for value in values], dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean": None, "std": None, "min": None, "max": None}
    return {
        "n": int(array.size),
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if array.size > 1 else None,
        "min": float(array.min()),
        "max": float(array.max()),
        "values": [float(value) for value in array],
    }


def _arm_seed_entry(run: Mapping[str, Any], source: str) -> dict[str, Any]:
    val = run["val"]
    return {
        "source": source,
        "run_json_sha256": sha256_file(source),
        "seed": int(run["seed"]),
        "parameters": int(run["model"]["parameters"]),
        "epochs": int(run["epochs"]),
        "budget": {
            "batch_size": int(run["budget"]["batch_size"]),
            "batch_size_fallback": run["budget"]["batch_size_fallback"],
            "steps_per_epoch": int(run["budget"]["steps_per_epoch"]),
            "steps": int(run["budget"]["steps"]),
            "samples_seen": int(run["budget"]["samples_seen"]),
            "lr": run["budget"]["lr"],
            "weight_decay": run["budget"]["weight_decay"],
            "grad_clip": run["budget"]["grad_clip"],
        },
        "train": {key: run["train"][key] for key in
                  ("loss", "top1", "macro_recall", "loss_first_epoch",
                   "loss_last_epoch", "steps", "samples",
                   "majority_baseline_top1", "bomb_bce")},
        "val": {
            "loss": float(val["loss"]),
            "top1": float(val["top1"]),
            "macro_recall": float(val["macro_recall"]),
            "macro_recall_classes": int(val["macro_recall_classes"]),
            "samples": int(val["samples"]),
            "batch_size": int(val["batch_size"]),
            "majority_baseline_top1": float(val["majority_baseline_top1"]),
            "per_class_recall": val["per_class_recall"],
            "per_class_support": val["per_class_support"],
            "target_distribution": val["target_distribution"],
            "predicted_distribution": val["predicted_distribution"],
            "aux": val["aux"],
            "confusion_matrix": val["confusion_matrix"],
            "confusion_matrix_orientation": val["confusion_matrix_orientation"],
        },
        "val_history": [
            {key: item[key] for key in
             ("epoch", "loss", "top1", "macro_recall", "bomb_bce", "bomb_accuracy")}
            for item in run["val_history"]
        ],
        "grad_norm": run["grad_norm"],
        "throughput": run["throughput"],
        "gpu": run["gpu"],
        "checkpoint": run["checkpoint"],
        "gradient_coverage": run["model"].get("gradient_coverage"),
        "label_rule": run["label_rule"],
        "elapsed_seconds": run["elapsed_seconds"],
        "not_claimed": run["not_claimed"],
    }


def assemble_arms(run_paths: Sequence[str | Path], out: str | Path | None = None, *,
                  manifest_path: str | Path | None = None,
                  expected_arms: Sequence[str] = ARM_NAMES,
                  expected_seeds: Sequence[int] = DEFAULT_ARMS_SEEDS,
                  generated_at: str | None = None) -> dict[str, Any]:
    """Merge the per-run JSONs into ``evidence/WP04/arms.json``.

    Nothing is recomputed and nothing is invented: every number is copied from a
    run JSON that a real training process wrote, and a missing (arm, seed) cell is
    reported as missing instead of being filled in.  The exit codes come from the
    manifest the matrix runner wrote, so a failed run can never look like a pass.
    """

    runs: list[dict[str, Any]] = []
    required = ("run_id", "arm", "seed", "epochs", "config", "split", "samples",
                "budget", "train", "val", "val_history", "model", "throughput",
                "gpu", "grad_norm", "label_rule", "not_claimed", "scope",
                "elapsed_seconds")
    for path in run_paths:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("schema") != SCHEMA_ARMS_RUN:
            raise BCError(
                f"{path}: schema {payload.get('schema') if isinstance(payload, dict) else None!r} "
                f"is not {SCHEMA_ARMS_RUN!r}")
        missing_keys = [key for key in required if key not in payload]
        if missing_keys:
            raise BCError(f"{path}: not a WP04.2 run JSON, missing {missing_keys}")
        payload["_source"] = str(path)
        runs.append(payload)
    if not runs:
        raise BCError("assemble_arms needs at least one run JSON")
    seen: set[tuple[str, int]] = set()
    for run in runs:
        key = (str(run["arm"]), int(run["seed"]))
        if key in seen:
            raise BCError(f"duplicate run for arm {key[0]} seed {key[1]}")
        seen.add(key)
        if run.get("scope", {}).get("test_split_read"):
            raise BCError(f"{run['_source']} reports that it read the test split")
    first = runs[0]
    split_seeds = {name: list(first["split"]["seeds"][name]) for name in SPLIT_NAMES}
    for run in runs[1:]:
        other = {name: list(run["split"]["seeds"][name]) for name in SPLIT_NAMES}
        if other != split_seeds:
            raise BCError(
                f"{run['_source']}: split seeds differ from {first['_source']} "
                f"({other} vs {split_seeds}); the arms are not comparable")
    epochs = {run["run_id"]: int(run["epochs"]) for run in runs}
    steps_per_epoch = {run["run_id"]: int(run["budget"]["steps_per_epoch"])
                       for run in runs}
    batch_sizes = {run["run_id"]: int(run["budget"]["batch_size"]) for run in runs}

    exit_codes: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if manifest_path is not None and Path(manifest_path).is_file():
        manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
        for entry in manifest.get("runs", []):
            exit_codes[str(entry.get("run_id"))] = {
                "exit_code": entry.get("exit_code"),
                "status": entry.get("status"),
                "error": entry.get("error"),
                "seconds": entry.get("seconds"),
            }

    grouped: dict[str, dict[int, dict[str, Any]]] = {arm: {} for arm in expected_arms}
    for run in runs:
        arm = str(run["arm"])
        grouped.setdefault(arm, {})[int(run["seed"])] = _arm_seed_entry(
            run, run["_source"])

    arm_entries: dict[str, Any] = {}
    for arm in expected_arms:
        seeds = grouped.get(arm) or {}
        if not seeds:
            arm_entries[arm] = {"arm": arm, "runs": 0, "missing_seeds": list(expected_seeds),
                                "status": "missing"}
            continue
        spec = FORMAL_ARMS[arm].as_json()
        ordered = [seeds[seed] for seed in sorted(seeds)]
        val_top1 = [entry["val"]["top1"] for entry in ordered]
        val_macro = [entry["val"]["macro_recall"] for entry in ordered]
        val_loss = [entry["val"]["loss"] for entry in ordered]
        train_top1 = [entry["train"]["top1"] for entry in ordered]
        arm_entries[arm] = {
            "arm": arm,
            "arm_spec": spec,
            "family": spec["family"],
            "parameters": int(spec["parameters"]),
            "bomb_head": bool(spec["bomb_head"]),
            "bomb_aux_weight": float(spec["bomb_aux_weight"]),
            "runs": len(ordered),
            "missing_seeds": [int(seed) for seed in expected_seeds if seed not in seeds],
            "status": "complete" if len(ordered) == len(expected_seeds) else "partial",
            "seeds": {str(entry["seed"]): entry for entry in ordered},
            "aggregate": {
                "val_top1": _stat(val_top1),
                "val_macro_recall": _stat(val_macro),
                "val_loss": _stat(val_loss),
                "train_top1": _stat(train_top1),
                "bomb_bce_val": _stat([entry["val"]["aux"]["bomb_bce"]
                                       for entry in ordered]),
                "bomb_accuracy_val": _stat([entry["val"]["aux"]["bomb_accuracy"]
                                            for entry in ordered]),
                "samples_per_second": _stat([entry["throughput"]["samples_per_second"]
                                             for entry in ordered]),
                "steps_per_second": _stat([entry["throughput"]["steps_per_second"]
                                           for entry in ordered]),
                "wall_seconds": _stat([entry["throughput"]["wall_seconds"]
                                       for entry in ordered]),
                "gpu_peak_allocated_mib": _stat(
                    [float(entry["gpu"].get("max_memory_allocated_mib") or 0.0)
                     for entry in ordered]),
            },
            "epoch_curves": {
                str(entry["seed"]): entry["val_history"] for entry in ordered},
        }
    present_arms = [arm for arm in expected_arms if arm_entries.get(arm, {}).get("runs")]
    deltas: dict[str, Any] = {}
    for higher, lower in (("B1", "B0"), ("B3", "B2")):
        if higher in present_arms and lower in present_arms:
            high = arm_entries[higher]["aggregate"]
            low = arm_entries[lower]["aggregate"]
            deltas[f"{higher}_minus_{lower}"] = {
                "val_top1_mean": (None if high["val_top1"]["mean"] is None
                                  or low["val_top1"]["mean"] is None
                                  else high["val_top1"]["mean"] - low["val_top1"]["mean"]),
                "val_macro_recall_mean": (
                    None if high["val_macro_recall"]["mean"] is None
                    or low["val_macro_recall"]["mean"] is None
                    else high["val_macro_recall"]["mean"]
                    - low["val_macro_recall"]["mean"]),
                "val_loss_mean": (None if high["val_loss"]["mean"] is None
                                  or low["val_loss"]["mean"] is None
                                  else high["val_loss"]["mean"] - low["val_loss"]["mean"]),
                "per_seed": {
                    seed: {
                        "val_top1": (arm_entries[higher]["seeds"][seed]["val"]["top1"]
                                     - arm_entries[lower]["seeds"][seed]["val"]["top1"]),
                        "val_macro_recall": (
                            arm_entries[higher]["seeds"][seed]["val"]["macro_recall"]
                            - arm_entries[lower]["seeds"][seed]["val"]["macro_recall"]),
                        "val_loss": (arm_entries[higher]["seeds"][seed]["val"]["loss"]
                                     - arm_entries[lower]["seeds"][seed]["val"]["loss"]),
                    }
                    for seed in arm_entries[higher]["seeds"]
                    if seed in arm_entries[lower]["seeds"]
                },
                "interpretation": ("descriptive difference only: 3 paired seeds, no "
                                   "significance test, and the arms differ in "
                                   "parameter count as well as in the aux term"),
            }
    expected_runs = [f"{arm}_s{seed}" for arm in expected_arms for seed in expected_seeds]
    missing = [run_id for run_id in expected_runs if run_id not in
               {run["run_id"] for run in runs}]
    failed = {run_id: value for run_id, value in exit_codes.items()
              if value.get("exit_code") not in (0, None)}
    bomb_positive = 0
    for run in runs:
        bomb_positive += int(run["split"]["train"]["label_diagnostics"].get(
            "bomb_positive_rows", 0))
        bomb_positive += int(run["split"]["val"]["label_diagnostics"].get(
            "bomb_positive_rows", 0))
    payload: dict[str, Any] = {
        "schema": SCHEMA_ARMS,
        "kind": "bc-arms",
        "wp": "WP04.2",
        "version": "4.1.0",
        "generated_at": generated_at or utc_now(),
        "tool": "python -m touhou_rl.v410.student.bc --assemble-arms",
        "purpose": ("WP04.2 formal controlled behaviour-cloning four-arm on D410-S1: "
                    "B0/B1 (ProbeNet space) and B2/B3 (canonical spatial adapter), "
                    "3 training seeds x 20 pre-registered epochs, offline train/val"),
        "preregistration": first["config"],
        "preregistration_source": first["config_source"],
        "split_seeds": {
            "by": "seed",
            "train": split_seeds["train"],
            "val": split_seeds["val"],
            "test": split_seeds["test"],
            "fractions": first["split"]["fractions"],
            "shard_atomic": True,
            "test_split_read": False,
            "integrity": first["split"]["integrity"],
        },
        "samples": {
            "train": int(first["samples"]["train"]),
            "val": int(first["samples"]["val"]),
            "test": int(first["samples"]["test"]),
            "total_dataset": int(first["samples"]["total_dataset"]),
            "rows_without_target_train": int(
                first["samples"]["train_loader_rows_without_target"]),
            "rows_without_target_val": int(
                first["samples"]["val_loader_rows_without_target"]),
            "val_majority_baseline_top1": float(
                first["val"]["majority_baseline_top1"]),
            "train_majority_baseline_top1": float(
                first["train"]["majority_baseline_top1"]),
        },
        "budget": {
            "epochs": int(first["epochs"]),
            "steps_per_epoch": sorted(set(steps_per_epoch.values())),
            "batch_sizes": sorted(set(batch_sizes.values())),
            "seeds": list(expected_seeds),
            "runs_expected": len(expected_runs),
            "runs_recorded": len(runs),
            "optimizer": first["config"]["budget"]["optimizer"],
            "lr": first["config"]["budget"]["lr"],
            "weight_decay": first["config"]["budget"]["weight_decay"],
            "grad_clip": first["config"]["budget"]["grad_clip"],
            "augmentation": first["config"]["budget"]["augmentation"],
        },
        "bomb_label": {
            "positive_rows_seen": int(bomb_positive),
            "note": ("the bomb label is 0 on every D410-S1 row, so both aux arms "
                     "learn the negative prior; the aux loss is reported but the "
                     "B1-vs-B0 and B3-vs-B2 comparisons cannot show a label benefit"),
        },
        "arms": arm_entries,
        "order": list(expected_arms),
        "deltas": deltas,
        "runs": [
            {
                "run_id": run["run_id"],
                "arm": run["arm"],
                "seed": int(run["seed"]),
                "source": run["_source"],
                **({"exit_code": exit_codes[run["run_id"]]["exit_code"],
                    "runner_status": exit_codes[run["run_id"]]["status"]}
                   if run["run_id"] in exit_codes else {"exit_code": None,
                                                        "runner_status": "no manifest"}),
            }
            for run in runs
        ],
        "missing_runs": missing,
        "failed_runs": failed,
        "partial": bool(missing or failed),
        "manifest": str(manifest_path) if manifest_path is not None else None,
        "manifest_source": ({"path": str(manifest_path),
                             "sha256": sha256_file(Path(manifest_path))}
                            if manifest_path is not None
                            and Path(manifest_path).is_file() else None),
        "device": first["device"],
        "implementation": {
            "module": "touhou_rl.v410.student.bc",
            "config": "configs/v410/bc_s1_arms.json",
            "data_adapter": "touhou_rl.v410.student.s1_data",
            "models": {arm: FORMAL_ARMS[arm].model_class for arm in expected_arms},
            "spatial_base": "touhou_rl.v400.student.model_v3.StudentV3 (read-only)",
        },
        "checks": {
            "same_split": True,
            "same_epochs": len(set(epochs.values())) == 1,
            "same_steps_per_epoch": len(set(steps_per_epoch.values())) == 1,
            "batch_sizes": batch_sizes,
            "batch_size_fallbacks": {
                run["run_id"]: run["budget"]["batch_size_fallback"] for run in runs
                if run["budget"]["batch_size_fallback"].get("used")},
            "test_split_read": False,
            "test_split_used_for_tuning": False,
            "val_used_for_tuning": False,
            "formal_four_arm_trained": not bool(missing or failed),
            "engine_connected": False,
            "data_collection": False,
            "game_launched": False,
            "checkpoints_in_repo": False,
            "parameter_band_ok": {
                arm: (SPATIAL_PARAMETER_BAND[0] <= int(FORMAL_ARMS[arm].parameters)
                      <= SPATIAL_PARAMETER_BAND[1])
                for arm in expected_arms if FORMAL_ARMS[arm].family == "spatial"},
        },
        "not_claimed": [
            "not G410-2: no closed-loop evaluation, no survival/score metric, no "
            "engine and no game launch; this is an offline train/val BC result",
            "not the final student model: these arms are the WP04.2 controlled "
            "comparison, not a deployable policy",
            "the test split (seeds 18-20) is never read, so no test metric exists "
            "and no test-split tuning happened",
            "B0/B1 (731,802 / 731,931) and B2/B3 (2,600,951 / 2,601,464) differ in "
            "capacity as well as in the auxiliary term, so a B0-vs-B2 gap confounds "
            "model space and training recipe; only B1-B0 and B3-B2 isolate the aux "
            "term inside one model space",
            "the bomb label is constant 0, so the auxiliary BCE degenerates to the "
            "negative prior and no auxiliary-label benefit can be shown here",
            "three training seeds per arm: the mean/std are descriptive, not a "
            "confidence statement, and no significance test is performed",
            "no hyper-parameter search, no early stopping, no val-based checkpoint "
            "selection: epoch 20 is reported as-is",
            "the closed-loop (development-game) value of these policies is unknown "
            "until the engine evaluation of a later work package",
        ],
    }
    if out is not None:
        _write_json(out, payload)
        payload["out"] = str(out)
    return jsonable(payload)


# ---------------------------------------------------------------------------
# command line
# ---------------------------------------------------------------------------
def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.student.bc",
        description="WP04.1 minimal BC trainer on D410-S1 (train/val smoke; no "
                    "formal four-arm training, no engine, no data collection)")
    parser.add_argument("--arm", choices=sorted(ARMS), default="B0",
                        help="B0 = chosen one-hot CE; B1 = B0 + bomb BCE aux 0.5")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=None,
                        help=f"epochs to run (default: the pre-registered "
                             f"{DEFAULT_EPOCHS})")
    parser.add_argument("--audit", default=DEFAULT_AUDIT,
                        help="WP03 D410-S1 audit JSON")
    parser.add_argument("--repo-root", default=DEFAULT_REPO_ROOT)
    parser.add_argument("--config", default=DEFAULT_ARM_CONFIG,
                        help="pre-registration config (validated against the code)")
    parser.add_argument("--out", default=None,
                        help="run JSON (default: <workdir>/<arm>_seed<seed>.json)")
    parser.add_argument("--workdir", default=DEFAULT_WORKDIR,
                        help="checkpoint directory (gitignored run artefacts)")
    parser.add_argument("--device", default="auto", help="auto | cpu | cuda")
    parser.add_argument("--batch-size", type=int, default=None,
                        help=f"override the batch size (pre-registered: "
                             f"{DEFAULT_BATCH_SIZE}; {FALLBACK_BATCH_SIZE} only under OOM)")
    parser.add_argument("--eval-batch-size", type=int, default=None)
    parser.add_argument("--rows-per-shard", type=int, default=None,
                        help="SMOKE ONLY: read at most N label rows per shard")
    parser.add_argument("--no-checkpoint", action="store_true",
                        help="do not write the last-epoch checkpoint")
    parser.add_argument("--assemble", nargs="+", metavar="RUN_JSON", default=None,
                        help="assemble run JSONs into the WP04.1 smoke evidence")
    parser.add_argument("--summary", action="store_true",
                        help="print the headline numbers")
    # -- WP04.2 four-arm matrix (deliberately separate from --arm/--assemble) --
    parser.add_argument("--arms", nargs="+", choices=list(ARM_NAMES), default=None,
                        metavar="ARM",
                        help="WP04.2 formal matrix: train these arms (B0 B1 B2 B3) "
                             "for every --seeds entry and write one run JSON each")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        metavar="SEED",
                        help=f"training seeds of the matrix (pre-registered: "
                             f"{list(DEFAULT_ARMS_SEEDS)})")
    parser.add_argument("--arms-config", default=DEFAULT_ARMS_CONFIG,
                        help="four-arm pre-registration config")
    parser.add_argument("--runs-dir", default=None,
                        help="directory of the per-run JSONs and the manifest "
                             "(default: --workdir)")
    parser.add_argument("--assemble-arms", nargs="+", metavar="RUN_JSON", default=None,
                        help="assemble WP04.2 run JSONs into the four-arm evidence")
    parser.add_argument("--manifest", default=None,
                        help="matrix manifest whose exit codes are copied into the "
                             "four-arm evidence (default: <runs-dir>/arms_manifest.json)")
    parser.add_argument("--no-resume", action="store_true",
                        help="re-run cells whose run JSON already exists")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:                     # argparse already printed usage
        return int(exc.code or 0)
    try:
        if args.assemble_arms:
            manifest = args.manifest
            if manifest is None:
                for path in args.assemble_arms:
                    candidate = Path(path).parent / "arms_manifest.json"
                    if candidate.is_file():
                        manifest = str(candidate)
                        break
            payload = assemble_arms(args.assemble_arms, args.out,
                                    manifest_path=manifest)
            if args.summary:
                print(headline(payload))
            else:
                print(f"wrote {payload.get('out')} ({', '.join(payload['order'])}) "
                      f"runs={payload['budget']['runs_recorded']}"
                      f"/{payload['budget']['runs_expected']} "
                      f"partial={payload['partial']}")
            return 0
        if args.arms:
            seeds = ([int(seed) for seed in args.seeds] if args.seeds
                     else list(DEFAULT_ARMS_SEEDS))
            manifest = run_matrix(
                args.arms, seeds, epochs=args.epochs,
                audit_path=args.audit, repo_root=args.repo_root,
                config_path=args.arms_config, workdir=args.workdir,
                runs_dir=args.runs_dir, device=args.device,
                batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
                rows_per_shard=args.rows_per_shard,
                save_checkpoint=not args.no_checkpoint,
                resume=not args.no_resume,
                argv=list(argv) if argv is not None else None, log=print)
            ok = [run["run_id"] for run in manifest["runs"]
                  if run.get("status") == "ok"]
            print(f"matrix: {len(ok)}/{len(manifest['runs'])} run(s) ok; "
                  f"manifest {manifest.get('out')}")
            if manifest.get("failed"):
                print(f"failed: {', '.join(manifest['failed'])}", file=sys.stderr)
            return 0 if not manifest.get("failed") else 1
        if args.assemble:
            payload = assemble_smoke(args.assemble, args.out)
            if args.summary:
                print(headline(payload))
            else:
                print(f"wrote {payload.get('out')} ({', '.join(payload['order'])})")
            return 0
        epochs = int(args.epochs if args.epochs is not None else DEFAULT_EPOCHS)
        out = args.out
        if out is None:
            out = str(Path(args.workdir) / f"{args.arm.lower()}_seed{int(args.seed)}.json")
        payload = train_arm(
            args.arm, int(args.seed), epochs,
            audit_path=args.audit, repo_root=args.repo_root, config_path=args.config,
            out=out, workdir=args.workdir, device=args.device,
            batch_size=args.batch_size, eval_batch_size=args.eval_batch_size,
            rows_per_shard=args.rows_per_shard,
            save_checkpoint=not args.no_checkpoint,
            argv=list(argv) if argv is not None else None, log=print)
        if args.summary:
            print(headline(payload))
        return 0
    except (BCError, S1DataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


__all__ = [
    "ARM_NAMES",
    "ARMS",
    "ARMS_PREREGISTRATION",
    "ArmSpec",
    "B2_PARAMETERS",
    "B3_PARAMETERS",
    "BCBatch",
    "BCError",
    "BombAuxNet",
    "DEFAULT_ARM_CONFIG",
    "DEFAULT_ARMS_CONFIG",
    "DEFAULT_ARMS_SEEDS",
    "DEFAULT_ARMS_WORKDIR",
    "DEFAULT_AUDIT",
    "DEFAULT_BATCH_SIZE",
    "DEFAULT_EPOCHS",
    "DEFAULT_WORKDIR",
    "EXPECTED_STEPS_PER_EPOCH",
    "EXPECTED_TRAIN_SAMPLES",
    "EXPECTED_VAL_SAMPLES",
    "FALLBACK_BATCH_SIZE",
    "FORMAL_ARMS",
    "FormalArm",
    "N_ACTIONS",
    "OUT_OF_SCOPE_ARMS",
    "PREREGISTRATION",
    "ProbeNet",
    "S1BCLoader",
    "SCHEMA_ARM_CHECKPOINT",
    "SCHEMA_ARMS",
    "SCHEMA_ARMS_CONFIG",
    "SCHEMA_ARMS_MANIFEST",
    "SCHEMA_ARMS_RUN",
    "SCHEMA_CHECKPOINT",
    "SCHEMA_CONFIG",
    "SCHEMA_RUN",
    "SCHEMA_SMOKE",
    "SPATIAL_BASE_PARAMETERS",
    "SPATIAL_BOMB_HEAD_PARAMETERS",
    "SPATIAL_PARAMETER_BAND",
    "SPLIT_FRACTIONS",
    "SPLIT_NAMES",
    "SPLIT_SEEDS",
    "SpatialBombNet",
    "SplitPlan",
    "UnsupportedArmError",
    "arm_spec",
    "assemble_arms",
    "assemble_smoke",
    "assert_shard_atomic",
    "bc_loss",
    "build_arg_parser",
    "build_formal_model",
    "build_model",
    "build_split_loader",
    "canonical_arms_preregistration",
    "clip_gradients",
    "confusion_matrix",
    "evaluate",
    "formal_arm_spec",
    "forward_logits",
    "has_bomb_head",
    "headline",
    "load_arm_config",
    "load_arms_config",
    "load_split_plan",
    "main",
    "make_loaders",
    "metrics_from_confusion",
    "model_config_of",
    "one_hot_targets",
    "parameters_count",
    "plan_split",
    "run_matrix",
    "spatial_base",
    "train_arm",
    "train_run",
    "validate_arm_config",
    "validate_arms_config",
]


if __name__ == "__main__":  # pragma: no cover - CLI entry point
    raise SystemExit(main())
