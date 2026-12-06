"""v4.1.0 WP04.5 — real-engine development evaluation of the four WP04.2 arms.

This is the closed-loop ruler for the v4.1.0 behaviour-cloned students.  It loads
a **WP04.1/WP04.2 BC checkpoint** (``v410-wp04-bc-arm-checkpoint/1``) and builds
the checkpoint's *own* arm from the checkpoint's arm claim and ``model_config``:

* **B0** — ``ProbeNet`` (731,802 parameters), 18 move logits, no bomb head;
* **B1** — ``BombAuxNet`` (731,931 = B0 + a 129-parameter ``Linear(128,1)`` head);
* **B2** — ``SpatialBombNet`` wrapping the canonical ``model_v3.StudentV3``
  (2,600,951 parameters: value head and bomb head removed), no bomb head;
* **B3** — the same spatial adapter plus a 513-parameter binary bomb head
  (2,601,464 parameters).

The arm, family, ``model_class``, ``model_config``, ``bomb_aux_weight`` and
parameter count are all claimed by the checkpoint and re-checked against the
in-code WP04.2 pre-registration (``touhou_rl.v410.student.bc.FORMAL_ARMS``); the
state dict is loaded with ``strict=True``.  Nothing about the model is inferred
from the filename: an arm/model/parameter disagreement is a refusal, never a
partial load.

Observation and actuation are the WP04.3 contract, unchanged:

* policy input: the frozen **obs-v3** contract — ``play96x112`` 4-frame stack
  ``(4,112,96)``, HUD strip ``(1,56,160)`` and the ``act_hist`` grid ``(8,18)`` of
  the policy's own last eight decisions.  Nothing privileged is fed to the model;
  the engine ``STATE`` reply is used only as the referee (death / stage / score),
* one decision every ``DECISION_FRAMES = 2`` game frames, action = ``argmax`` of the
  18 move logits (no sampling, no temperature),
* the bomb head of B1/B3 is **read and recorded, never actuated**: this ruler's
  deployment action space has no bomb channel, so every arm plays the same
  ``(cand, bomb=0)`` rule and the four arms stay comparable.  The recorded bomb
  logits show what the auxiliary head learned; on D410-S1 the bomb label is 0 on
  all 66,143 rows, so the head can only reproduce the negative prior,
* the S1N ruler of ``tools/rl/v400_student_eval.py`` / ``bench/scoreboard.md``:
  ``--stage 0`` (0-based, Stage 1), ``--difficulty normal``, ``--max-frames 19887``,
  ``--stop-on-death`` ends the episode at the first death, a stage advance ends it
  as ``stage_clear``.

Two modes:

* **single arm** (``--checkpoint``): one JSON per arm, schema
  ``v410-student-eval-smoke/1`` — the B0-compatible output of WP04.3, extended with
  an ``arm_summary`` block (episodes, clears, Wilson interval, frames mean/median,
  action distribution);
* **merged** (``--merge-summaries B0.json B1.json B2.json B3.json``): one
  ``v410-student-eval-arms/1`` payload with the per-arm descriptive summaries and
  all episode records.  The merge refuses duplicate arms, mixed engines/suites,
  mixed seed lists and non-dev seeds.

**What this is not.**  Twenty dev episodes per arm is a descriptive development
measurement: not a gate, not a development score, not a pass rate, not G410-2 and
not a four-arm gate matrix.  There is no pre-registered decision rule, no confirm
split and no threshold; the Wilson intervals are descriptive only.

Seed policy (fail closed, no override flag):

* allowed: **dev seeds 1000-1099** only;
* refused: the confirm split **60000-60199** and the D410-S1 corpus seeds **1-20**
  (train 1-14 / val 15-17 / test 18-20) — a checkpoint that trained on a seed must
  never be scored on it.

Run inside WSL (``xvfb-run`` for the SDL window)::

    xvfb-run -a -s "-screen 0 1024x768x24" /root/v400-venv/bin/python \\
      tools/rl/v410_student_eval.py \\
      --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \\
      --data-dir /root/v400-data/game \\
      --checkpoint .tmp_v410_wp04_arms/b1_seed0_last.pt \\
      --seeds 1000-1019 --stage 0 --difficulty normal \\
      --max-frames 19887 --stop-on-death \\
      --out .tmp_v410_wp04_eval_arms/B1_seed0_20.json

    # merge the four per-arm runs into one evidence file
    /root/v400-venv/bin/python tools/rl/v410_student_eval.py \\
      --merge-summaries .tmp_v410_wp04_eval_arms/B0_seed0_20.json ... \\
      --out Document/Update/Alpha/v4.1.0/evidence/WP04/eval_arms_seed0_20.json

Exit codes: ``0`` every episode reached a real stop reason, ``1`` at least one
episode failed (``error`` / ``reset_failed``), ``2`` the invocation was refused
before any engine was started (bad seed, bad checkpoint, bad merge input, missing
engine/data).
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Mapping, NamedTuple, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from touhou_rl.v400.gym import actions as gym_actions  # noqa: E402
from touhou_rl.v400.gym.shm import FLAG_PIXELS_VALID, SharedBlock  # noqa: E402
from touhou_rl.v400.labels.state import state_from_reply  # noqa: E402
from touhou_rl.v400.student import obs_spec, obs_spec_v3  # noqa: E402
from touhou_rl.v400.student.obs_spec_v2 import ActionHistoryBuffer  # noqa: E402
from touhou_rl.v410.student import bc as v410_bc  # noqa: E402
from touhou_rl.v410.student.diagnostics import ProbeNet  # noqa: E402

EPISODE_SCHEMA = "v410-student-eval-episode/1"
SUMMARY_SCHEMA = "v410-student-eval-smoke/1"
#: The merged four-arm payload produced by ``--merge-summaries``.
ARMS_SUMMARY_SCHEMA = "v410-student-eval-arms/1"

#: The only seeds a development episode may use.  ``--seeds 1000-1099`` is the
#: whole dev pool; anything outside it is refused (see :func:`check_seed_policy`).
DEV_SEEDS: tuple[int, int] = (1000, 1099)
#: The confirm split.  Never read by this entry point: a two-episode smoke has no
#: business touching the split the G410-2 gate will be measured on.
CONFIRM_SEEDS: tuple[int, int] = (60000, 60199)
#: The 20 whole seeds of the D410-S1 corpus the checkpoints were trained on
#: (``configs/v410/bc_s1_arms.json``: train 1-14, val 15-17, test 18-20).
CORPUS_SEEDS: frozenset[int] = frozenset(range(1, 21))
#: A whole dev pool is the largest run this entry point schedules; a mistyped
#: ``--seeds 1000-9999`` is refused instead of launching 9,000 real episodes.
MAX_SEEDS = DEV_SEEDS[1] - DEV_SEEDS[0] + 1

#: Checkpoint schemas this entry point reads.  ``...-bc-arm-checkpoint/1`` is the
#: WP04.2 four-arm writer; ``...-bc-checkpoint/1`` is the WP04.1 single-arm writer.
CHECKPOINT_SCHEMAS: frozenset[str] = frozenset({
    "v410-wp04-bc-arm-checkpoint/1",
    "v410-wp04-bc-checkpoint/1",
})
REQUIRED_CHECKPOINT_KEYS: tuple[str, ...] = (
    "schema", "arm", "model_config", "state_dict", "seed", "epochs")
#: The WP04.0/WP04.1 probe-family ``model_config`` block (B0, B1).
MODEL_KEYS: tuple[str, ...] = (
    "play_width", "hud_width", "hist_hidden", "readout", "trunk", "groups")
#: The WP04.2 spatial adapter's ``model_config`` block (B2, B3).
SPATIAL_MODEL_KEYS: tuple[str, ...] = (
    "adapter", "source", "arm", "bomb_head", "base")
#: The canonical ``model_v3.StudentV3`` config block nested under ``base``.
SPATIAL_BASE_KEYS: tuple[str, ...] = (
    "arch", "stage_channels", "residual_blocks", "trunk", "readout_channels",
    "hud_width", "hud_hidden", "hist_hidden", "aux_channels", "aux_horizons",
    "dropout", "play_spatial_shape", "play_features", "readout_flat_features",
    "aux_shape", "trunk_input_features")

PROBE_MODEL_CLASS = "touhou_rl.v410.student.diagnostics.ProbeNet"
BOMB_AUX_MODEL_CLASS = "touhou_rl.v410.student.bc.BombAuxNet"
SPATIAL_MODEL_CLASS = "touhou_rl.v410.student.bc.SpatialBombNet"
#: The four WP04.2 arms this entry point implements, in pre-registered order.
SUPPORTED_ARMS: tuple[str, ...] = tuple(v410_bc.FORMAL_ARMS)
if SUPPORTED_ARMS != ("B0", "B1", "B2", "B3"):  # pragma: no cover - frozen table
    raise RuntimeError(f"unexpected WP04.2 arm table: {SUPPORTED_ARMS}")
#: The in-code pre-registration every checkpoint is re-checked against.
ARM_PINS = {name: v410_bc.formal_arm_spec(name) for name in SUPPORTED_ARMS}
#: The frozen WP04.0 probe model config (B0/B1); a checkpoint may not drift from it.
PROBE_MODEL_CONFIG: dict[str, int] = {
    key: int(v410_bc.DIAG_DEFAULT_CONFIG["model"][key]) for key in MODEL_KEYS}

#: Candidate id -> human label (``cand = focus * 9 + move``; move 0 is idle).
MOVE_NAMES: tuple[str, ...] = ("idle", "N", "NE", "E", "SE", "S", "SW", "W", "NW")
ACTION_LABELS: tuple[str, ...] = tuple(
    (f"focus-{MOVE_NAMES[move]}" if focus else MOVE_NAMES[move])
    for focus in (0, 1) for move in range(len(MOVE_NAMES)))

N_ACTIONS = obs_spec.N_MOVE_CLASSES
if N_ACTIONS != gym_actions.N_CAND:  # pragma: no cover - frozen tables
    raise RuntimeError(
        f"obs_spec.N_MOVE_CLASSES ({N_ACTIONS}) != gym_actions.N_CAND "
        f"({gym_actions.N_CAND})")
if len(ACTION_LABELS) != N_ACTIONS:  # pragma: no cover - frozen table
    raise RuntimeError(f"ACTION_LABELS has {len(ACTION_LABELS)} entries")

OBS_SHAPES: dict[str, list[int]] = {
    "play": [obs_spec_v3.FRAME_STACK, *obs_spec_v3.PLAY_SHAPE],
    "hud": [1, *obs_spec_v3.HUD_SHAPE],
    "act_hist": list(obs_spec_v3.ACTION_HISTORY_SHAPE),
}
VALID_STOP_REASONS = frozenset({
    "game_over", "death_stop", "stage_clear", "frame_cap", "engine_exit",
    "reset_failed", "error",
})
FAILED_STOP_REASONS = frozenset({"reset_failed", "error"})
VALID_EXITS = frozenset({"game_over", "controller", "engine_exit", "none"})


class EvalError(RuntimeError):
    """The invocation, checkpoint or episode violates the evaluation contract."""


# ---------------------------------------------------------------------------
# read-only reuse of the v4.0.0 S1N runner
# ---------------------------------------------------------------------------
def _load_v400_eval() -> ModuleType:
    """Import ``tools/rl/v400_student_eval.py`` **without modifying it**.

    Only three helpers are reused — :class:`EnvHarnessClient` (the engine ``env``
    role), :func:`decision_steps` (the two observation windows) and the
    ``DIFFICULTIES`` / ``OBS_WINDOWS`` tables — so the v410 ruler spends exactly the
    same frames per decision as the v400 S1N rows.  The v410 checkpoint, model and
    observation contract are this file's own; the v400 runner is not called.
    """

    path = REPO_ROOT / "tools" / "rl" / "v400_student_eval.py"
    if not path.is_file():
        raise EvalError(f"missing read-only reference runner: {path}")
    spec = importlib.util.spec_from_file_location(
        "v410_reuse_v400_student_eval", path)
    if spec is None or spec.loader is None:  # pragma: no cover - defensive
        raise EvalError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_V400 = _load_v400_eval()
EnvHarnessClient = _V400.EnvHarnessClient
decision_steps = _V400.decision_steps
DIFFICULTIES = tuple(_V400.DIFFICULTIES)
OBS_WINDOWS = tuple(_V400.OBS_WINDOWS)


# ---------------------------------------------------------------------------
# seed policy
# ---------------------------------------------------------------------------
def check_seed_policy(seed: int) -> int:
    """Return ``seed`` if it is a dev seed; fail closed otherwise.

    Checked in order so the error names the *reason*: the confirm split first
    (never touch it), then the D410-S1 corpus seeds (never score a checkpoint on a
    seed it trained on), then the dev window.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise EvalError(f"seed must be an int, got {seed!r}")
    if CONFIRM_SEEDS[0] <= seed <= CONFIRM_SEEDS[1]:
        raise EvalError(
            f"seed {seed} is in the confirm split {CONFIRM_SEEDS[0]}-"
            f"{CONFIRM_SEEDS[1]}; this entry point never reads confirm seeds")
    if seed in CORPUS_SEEDS:
        raise EvalError(
            f"seed {seed} is a D410-S1 corpus seed (1-20: train 1-14 / val 15-17 / "
            f"test 18-20); refusing to evaluate a checkpoint on a seed it trained on")
    if not DEV_SEEDS[0] <= seed <= DEV_SEEDS[1]:
        raise EvalError(
            f"seed {seed} is not a dev seed; only {DEV_SEEDS[0]}-{DEV_SEEDS[1]} "
            f"are allowed (confirm {CONFIRM_SEEDS[0]}-{CONFIRM_SEEDS[1]} and the "
            f"corpus seeds 1-20 are refused)")
    return seed


def parse_seeds(spec: str) -> list[int]:
    """``"1000,1001"`` / ``"1000-1004"`` / ``"1000,1002-1003"`` -> dev seeds.

    Order is preserved and duplicates are dropped (first occurrence wins).  Every
    seed goes through :func:`check_seed_policy`, so one bad entry refuses the whole
    invocation instead of silently running a subset.
    """

    text = str(spec or "").strip()
    if not text:
        raise EvalError("no seeds given")
    seeds: list[int] = []
    seen: set[int] = set()
    for part in text.split(","):
        piece = part.strip()
        if not piece:
            continue
        if "-" in piece:
            bounds = piece.split("-")
            if len(bounds) != 2:
                raise EvalError(f"seed range {piece!r} is not 'lo-hi'")
            lo_text, hi_text = bounds[0].strip(), bounds[1].strip()
            if not lo_text.isdigit() or not hi_text.isdigit():
                raise EvalError(f"seed range {piece!r} is not numeric")
            lo, hi = int(lo_text), int(hi_text)
            if hi < lo:
                raise EvalError(f"seed range {piece!r} is reversed")
            if hi - lo + 1 > MAX_SEEDS:
                raise EvalError(
                    f"seed range {piece!r} covers {hi - lo + 1} seeds, the cap is "
                    f"{MAX_SEEDS} (the whole dev pool)")
            values: Sequence[int] = range(lo, hi + 1)
        else:
            if not piece.isdigit():
                raise EvalError(f"seed {piece!r} is not a non-negative integer")
            values = (int(piece),)
        for value in values:
            if value in seen:
                continue
            seen.add(value)
            seeds.append(check_seed_policy(int(value)))
    if not seeds:
        raise EvalError("no seeds given")
    if len(seeds) > MAX_SEEDS:
        raise EvalError(f"{len(seeds)} seeds requested, the cap is {MAX_SEEDS}")
    if len(set(seeds)) != len(seeds):  # pragma: no cover - dedupe above
        raise EvalError("duplicate seeds survived parsing")
    return seeds


# ---------------------------------------------------------------------------
# checkpoint loading (fail closed)
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> str:
    """sha256 of a file's bytes; used for the checkpoint and the engine."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


class CheckpointInfo(NamedTuple):
    """The parts of a v410 checkpoint an episode record must carry.

    ``parameters`` is the measured parameter count of the built network and
    ``parameters_pinned`` the WP04.2 pre-registration it was checked against;
    ``bomb_head`` / ``bomb_aux_weight`` describe the auxiliary head claim.  The
    three trailing fields carry defaults so a caller that only knows the WP04.3
    shape (B0) can still construct the tuple.
    """

    path: str
    sha256: str
    schema: str
    arm: str
    family: str
    model_class: str
    model_config: dict[str, Any]
    parameters: int
    seed: int
    epochs: int
    last_epoch: int | None
    metrics: dict[str, Any]
    bomb_head: bool = False
    bomb_aux_weight: float = 0.0
    parameters_pinned: int = 0

    def as_json(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "sha256": self.sha256,
            "schema": self.schema,
            "arm": self.arm,
            "family": self.family,
            "model_class": self.model_class,
            "model_config": dict(self.model_config),
            "parameters": self.parameters,
            "parameters_pinned": (self.parameters_pinned or self.parameters),
            "bomb_head": bool(self.bomb_head),
            "bomb_aux_weight": float(self.bomb_aux_weight),
            "train_seed": self.seed,
            "epochs": self.epochs,
            "last_epoch": self.last_epoch,
            "metrics": self.metrics,
            "role": "BC baseline (behaviour cloning), not an RL-trained policy",
        }


def _checkpoint_payload(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise EvalError(f"checkpoint does not exist: {path}")
    if not path.is_file():
        raise EvalError(f"checkpoint is not a file: {path}")
    try:
        payload = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as exc:  # noqa: BLE001 - any failure is a refusal
        raise EvalError(
            f"checkpoint {path} is not a readable torch file: "
            f"{type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(
            f"checkpoint {path} must be a dict, got {type(payload).__name__}")
    missing = [key for key in REQUIRED_CHECKPOINT_KEYS if key not in payload]
    if missing:
        raise EvalError(f"checkpoint {path} is missing fields: {missing}")
    schema = payload.get("schema")
    if schema not in CHECKPOINT_SCHEMAS:
        raise EvalError(
            f"checkpoint schema {schema!r} is not one of "
            f"{sorted(CHECKPOINT_SCHEMAS)}")
    return payload


def _require_int(value: Any, *, what: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise EvalError(f"{what} must be an int, got {value!r}")
    return int(value)


def _require_float(value: Any, *, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise EvalError(f"{what} must be a number, got {value!r}")
    return float(value)


def _validate_model_config(config: Any, *, spec: Any, resolved: Path
                           ) -> dict[str, Any]:
    """Validate the checkpoint's ``model_config`` against the arm's builder.

    Probe arms (B0/B1) must describe the frozen WP04.0 probe space, spatial arms
    (B2/B3) must describe the canonical ``model_v3.StudentV3`` adapter.  The
    spatial block is additionally compared against the *built* model's own config
    by :func:`load_v410_checkpoint`, so a checkpoint cannot claim one adapter and
    load another.
    """

    if not isinstance(config, Mapping):
        raise EvalError(
            f"checkpoint {resolved} model_config must be a dict, got {config!r}")

    if spec.family == "probe":
        malformed = [key for key in MODEL_KEYS if key not in config]
        if malformed:
            raise EvalError(f"checkpoint model_config is missing keys: {malformed}")
        unexpected = sorted(set(config) - set(MODEL_KEYS))
        if unexpected:
            raise EvalError(
                f"checkpoint model_config has keys the {spec.name} probe space does "
                f"not take: {unexpected}")
        values: dict[str, int] = {}
        for key in MODEL_KEYS:
            values[key] = _require_int(
                config[key], what=f"checkpoint model_config[{key!r}]")
        if values != PROBE_MODEL_CONFIG:
            raise EvalError(
                f"checkpoint model_config {values} does not match the frozen WP04.0 "
                f"probe space {PROBE_MODEL_CONFIG}")
        return dict(values)

    malformed = [key for key in SPATIAL_MODEL_KEYS if key not in config]
    if malformed:
        raise EvalError(f"checkpoint model_config is missing keys: {malformed}")
    unexpected = sorted(set(config) - set(SPATIAL_MODEL_KEYS))
    if unexpected:
        raise EvalError(
            f"checkpoint model_config has keys the spatial adapter does not take: "
            f"{unexpected}")
    if config["adapter"] != SPATIAL_MODEL_CLASS:
        raise EvalError(
            f"checkpoint model_config adapter {config['adapter']!r} != "
            f"{SPATIAL_MODEL_CLASS!r}")
    if config["source"] != "touhou_rl.v400.student.model_v3.StudentV3":
        raise EvalError(
            f"checkpoint model_config source {config['source']!r} is not the "
            f"canonical model_v3.StudentV3")
    if str(config["arm"]).strip().upper() != spec.name:
        raise EvalError(
            f"checkpoint model_config arm {config['arm']!r} != checkpoint arm "
            f"{spec.name!r}")
    if not isinstance(config["bomb_head"], bool):
        raise EvalError(
            f"checkpoint model_config bomb_head must be a bool, got "
            f"{config['bomb_head']!r}")
    if config["bomb_head"] is not spec.bomb_head:
        raise EvalError(
            f"checkpoint model_config bomb_head {config['bomb_head']} != the "
            f"pre-registered {spec.bomb_head} for arm {spec.name}")
    base = config["base"]
    if not isinstance(base, Mapping):
        raise EvalError(
            f"checkpoint model_config base must be a dict, got {type(base).__name__}")
    missing_base = [key for key in SPATIAL_BASE_KEYS if key not in base]
    if missing_base:
        raise EvalError(
            f"checkpoint model_config base is missing keys: {missing_base}")
    if base["arch"] != "v3":
        raise EvalError(
            f"checkpoint model_config base.arch {base['arch']!r} is not 'v3'")
    return {key: config[key] for key in SPATIAL_MODEL_KEYS}


def load_v410_checkpoint(path: str | Path, *, device: str = "cpu"
                         ) -> tuple[CheckpointInfo, Any]:
    """Load a v410 BC checkpoint into the matching WP04.2 arm model.

    Fail-closed checks, in order: file readable -> schema -> arm pre-registration
    (B0 probe / B1 probe + bomb head / B2/B3 spatial adapter) -> ``model_class``
    pin -> ``family`` claim -> ``model_config`` against the arm's builder ->
    ``arm_spec`` claims -> build -> built class and spatial config equality ->
    parameter count in three places (checkpoint, ``arm_spec``, built model, all
    against the in-code pin) -> strict ``load_state_dict``.  A checkpoint that
    disagrees with any of these is an error, never a partial load.
    """

    resolved = Path(path)
    payload = _checkpoint_payload(resolved)
    arm = str(payload.get("arm") or "").strip()
    if not arm:
        raise EvalError(f"checkpoint {resolved} has no arm name")
    try:
        spec = v410_bc.formal_arm_spec(arm)
    except Exception as exc:  # noqa: BLE001 - BCError/ValueError -> refusal
        raise EvalError(
            f"checkpoint {resolved} arm {arm!r} is not a WP04.2 arm: "
            f"{type(exc).__name__}: {exc}") from exc
    if spec.name not in SUPPORTED_ARMS:  # pragma: no cover - formal_arm_spec pins it
        raise EvalError(f"arm {spec.name!r} is not one of {SUPPORTED_ARMS}")

    model_class = str(payload.get("model_class") or spec.model_class)
    if model_class != spec.model_class:
        raise EvalError(
            f"checkpoint model_class {model_class!r} != pre-registered "
            f"{spec.model_class!r} for arm {spec.name}")
    if model_class not in (PROBE_MODEL_CLASS, BOMB_AUX_MODEL_CLASS,
                           SPATIAL_MODEL_CLASS):
        raise EvalError(
            f"checkpoint model_class {model_class!r} is not one of the four WP04.2 "
            f"arm classes")
    family_claim = payload.get("family")
    if family_claim is not None and str(family_claim) != spec.family:
        raise EvalError(
            f"checkpoint family {family_claim!r} != pre-registered {spec.family!r} "
            f"for arm {spec.name}")

    model_config = _validate_model_config(
        payload.get("model_config"), spec=spec, resolved=resolved)

    arm_spec = payload.get("arm_spec")
    if arm_spec is not None and not isinstance(arm_spec, Mapping):
        raise EvalError(
            f"checkpoint arm_spec must be a dict, got {type(arm_spec).__name__}")
    if isinstance(arm_spec, Mapping):
        if "arm" in arm_spec and str(arm_spec["arm"]).strip().upper() != spec.name:
            raise EvalError(
                f"checkpoint arm_spec.arm {arm_spec['arm']!r} != checkpoint arm "
                f"{spec.name!r}")
        if "family" in arm_spec and str(arm_spec["family"]) != spec.family:
            raise EvalError(
                f"checkpoint arm_spec.family {arm_spec['family']!r} != "
                f"{spec.family!r} for arm {spec.name}")
        if ("model_class" in arm_spec
                and str(arm_spec["model_class"]) != model_class):
            raise EvalError(
                f"checkpoint arm_spec.model_class {arm_spec['model_class']!r} != "
                f"checkpoint model_class {model_class!r}")
        if "parameters" in arm_spec:
            pinned = _require_int(
                arm_spec["parameters"], what="checkpoint arm_spec.parameters")
            if pinned != spec.parameters:
                raise EvalError(
                    f"checkpoint arm_spec pins {pinned} parameters, the WP04.2 "
                    f"pre-registration pins {spec.parameters} for arm {spec.name}")
        if "bomb_head" in arm_spec:
            if not isinstance(arm_spec["bomb_head"], bool):
                raise EvalError("checkpoint arm_spec.bomb_head must be a bool")
            if arm_spec["bomb_head"] is not spec.bomb_head:
                raise EvalError(
                    f"checkpoint arm_spec.bomb_head {arm_spec['bomb_head']} != the "
                    f"pre-registered {spec.bomb_head} for arm {spec.name}")
        if "bomb_aux_weight" in arm_spec:
            weight = _require_float(
                arm_spec["bomb_aux_weight"], what="checkpoint arm_spec.bomb_aux_weight")
            if weight != spec.bomb_aux_weight:
                raise EvalError(
                    f"checkpoint arm_spec.bomb_aux_weight {weight} != the "
                    f"pre-registered {spec.bomb_aux_weight} for arm {spec.name}")

    try:
        if spec.family == "probe":
            model = v410_bc.build_model(spec.name, model_config=dict(model_config))
        else:
            model = v410_bc.build_formal_model(spec.name)
    except Exception as exc:  # noqa: BLE001 - BCError -> refusal
        raise EvalError(
            f"cannot build the arm {spec.name} model from the checkpoint's "
            f"model_config: {type(exc).__name__}: {exc}") from exc

    built_class = f"{type(model).__module__}.{type(model).__name__}"
    if built_class != model_class:
        raise EvalError(
            f"built model {built_class!r} is not the checkpoint's {model_class!r}")
    if spec.family == "spatial":
        built_config = v410_bc.model_config_of(model)
        if built_config != dict(payload["model_config"]):
            raise EvalError(
                f"checkpoint model_config does not describe the built {spec.name} "
                f"spatial adapter (built {built_config!r})")

    built = sum(parameter.numel() for parameter in model.parameters())
    if built != spec.parameters:
        raise EvalError(
            f"the built {spec.name} model has {built} parameters, the WP04.2 "
            f"pre-registration pins {spec.parameters}")
    recorded = payload.get("parameters")
    if recorded is None:
        raise EvalError(f"checkpoint {resolved} is missing field 'parameters'")
    recorded_count = _require_int(recorded, what="checkpoint parameters")
    if recorded_count != built:
        raise EvalError(
            f"checkpoint records {recorded_count} parameters, the built "
            f"{spec.name} {type(model).__name__} has {built}")

    state_dict = payload.get("state_dict")
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise EvalError(f"checkpoint state_dict must be a non-empty dict, got "
                        f"{type(state_dict).__name__}")
    for key, value in state_dict.items():
        if not isinstance(key, str) or not torch.is_tensor(value):
            raise EvalError(
                f"checkpoint state_dict entry {key!r} is not a tensor")
    try:
        model.load_state_dict(dict(state_dict), strict=True)
    except Exception as exc:  # noqa: BLE001 - shape/key mismatch -> refusal
        raise EvalError(
            f"checkpoint state_dict does not match the {spec.name} "
            f"{type(model).__name__}: {type(exc).__name__}: {exc}") from exc

    if device != "cpu":
        if not torch.cuda.is_available() and device.startswith("cuda"):
            raise EvalError(f"device {device!r} requested but CUDA is unavailable")
    model.to(torch.device(device))
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    metrics = payload.get("metrics") if isinstance(payload.get("metrics"), dict) else {}
    info = CheckpointInfo(
        path=str(resolved),
        sha256=sha256_file(resolved),
        schema=str(payload["schema"]),
        arm=spec.name,
        family=str(spec.family),
        model_class=model_class,
        model_config=model_config,
        parameters=built,
        seed=int(payload["seed"]),
        epochs=int(payload["epochs"]),
        last_epoch=(int(payload["last_epoch"])
                    if payload.get("last_epoch") is not None else None),
        metrics=dict(metrics),
        bomb_head=bool(spec.bomb_head),
        bomb_aux_weight=float(spec.bomb_aux_weight),
        parameters_pinned=int(spec.parameters),
    )
    return info, model


# ---------------------------------------------------------------------------
# policy
# ---------------------------------------------------------------------------
def argmax_action(logits: Any) -> int:
    """``(1,18)`` / ``(18,)`` logits -> the argmax candidate.

    Deterministic by contract: no sampling, no temperature, and ties resolve to the
    lowest index (``torch.argmax``'s first-maximum rule).  Non-finite logits are
    refused instead of being turned into an action.
    """

    tensor = torch.as_tensor(logits)
    if tensor.ndim == 2:
        if tensor.shape[0] != 1:
            raise EvalError(
                f"logits batch must be 1 for a decision, got {tuple(tensor.shape)}")
        tensor = tensor[0]
    if tensor.ndim != 1 or tensor.shape[0] != N_ACTIONS:
        raise EvalError(
            f"logits must be ({N_ACTIONS},) or (1,{N_ACTIONS}), got "
            f"{tuple(tensor.shape)}")
    if not bool(torch.isfinite(tensor).all()):
        raise EvalError("logits contain NaN/Inf; refusing to act on a broken policy")
    return int(torch.argmax(tensor).item())


class ProbePolicy:
    """A WP04.2 arm in deployment mode: pixels in, one candidate action out.

    Covers all four arms: ``ProbeNet`` (B0), ``BombAuxNet`` (B1) and
    ``SpatialBombNet`` (B2/B3).  The move head is always the 18-way logits; when
    the arm carries a bomb head its single logit is read too (recorded, never
    actuated — this ruler's deployment action space has no bomb channel).  The
    wrapper owns the ``torch.no_grad`` / ``eval()`` discipline, the batch
    dimension, the dtype/shape checks and the argmax, so :func:`run_episode` never
    has to know about torch.
    """

    def __init__(self, model: Any, *, device: str = "cpu") -> None:
        if not isinstance(model, (ProbeNet, v410_bc.BombAuxNet,
                                  v410_bc.SpatialBombNet)):
            raise EvalError(
                f"policy model must be ProbeNet/BombAuxNet/SpatialBombNet, got "
                f"{type(model).__name__}")
        self.model = model
        self.device = torch.device(device)
        self.model.eval()
        self.decisions = 0
        self.bomb_decisions = 0
        self.bomb_head = bool(v410_bc.has_bomb_head(model))

    @torch.no_grad()
    def act_with_bomb(self, play: np.ndarray, hud: np.ndarray,
                     act_hist: np.ndarray) -> tuple[int, float | None]:
        """One deterministic decision plus the arm's bomb logit, if it has one."""

        play = np.asarray(play)
        hud = np.asarray(hud)
        act_hist = np.asarray(act_hist)
        if play.shape != (obs_spec_v3.FRAME_STACK, *obs_spec_v3.PLAY_SHAPE):
            raise EvalError(
                f"play input must be {OBS_SHAPES['play']}, got {list(play.shape)}")
        if hud.shape not in ((1, *obs_spec_v3.HUD_SHAPE), obs_spec_v3.HUD_SHAPE):
            raise EvalError(
                f"hud input must be {OBS_SHAPES['hud']}, got {list(hud.shape)}")
        if act_hist.shape not in (obs_spec_v3.ACTION_HISTORY_SHAPE,
                                  (int(np.prod(obs_spec_v3.ACTION_HISTORY_SHAPE)),)):
            raise EvalError(
                f"act_hist input must be {OBS_SHAPES['act_hist']}, got "
                f"{list(act_hist.shape)}")
        play_t = torch.from_numpy(np.ascontiguousarray(play, dtype=np.float32))
        hud_t = torch.from_numpy(np.ascontiguousarray(hud, dtype=np.float32))
        hist_t = torch.from_numpy(np.ascontiguousarray(act_hist, dtype=np.float32))
        if play_t.ndim == 3:
            play_t = play_t.unsqueeze(0)
        if hud_t.ndim == 3:
            hud_t = hud_t.unsqueeze(0)
        if hist_t.ndim == 2:
            hist_t = hist_t.unsqueeze(0)
        play_t = play_t.to(self.device)
        hud_t = hud_t.to(self.device)
        hist_t = hist_t.to(self.device)
        bomb_t = None
        if self.bomb_head:
            logits, bomb_t = self.model.forward_heads(play_t, hud_t, hist_t)
        else:
            logits = self.model(play_t, hud_t, hist_t)
        cand = argmax_action(logits.detach().cpu())
        bomb_value = None
        if bomb_t is not None:
            bomb_flat = bomb_t.detach().cpu().reshape(-1)
            if bomb_flat.numel() != 1:
                raise EvalError(
                    f"bomb head must emit one logit, got {tuple(bomb_t.shape)}")
            if not bool(torch.isfinite(bomb_flat).all()):
                raise EvalError(
                    "bomb logits contain NaN/Inf; refusing to record a broken policy")
            bomb_value = float(bomb_flat[0].item())
            self.bomb_decisions += 1
        self.decisions += 1
        return cand, bomb_value

    def act(self, play: np.ndarray, hud: np.ndarray, act_hist: np.ndarray) -> int:
        """One deterministic decision from the three obs-v3 planes."""

        cand, _bomb = self.act_with_bomb(play, hud, act_hist)
        return cand


# ---------------------------------------------------------------------------
# one episode
# ---------------------------------------------------------------------------
def _readings(state: Mapping[str, Any]) -> dict[str, float]:
    return {
        "deaths": float(state["deaths"]),
        "lives": float(state["lives_remaining"]),
        "bombs": float(state["bombs_remaining"]),
        "score": int(state["score"]),
    }


def _window_alignment(obs_window: str) -> dict[str, Any]:
    renders = obs_spec_v3.DECISION_FRAMES if obs_window == "consecutive" else 1
    return {
        "mode": obs_window,
        "frames_per_decision": obs_spec_v3.DECISION_FRAMES,
        "renders_per_decision": renders,
        "stack_span_frames": (obs_spec_v3.FRAME_STACK if obs_window == "consecutive"
                              else obs_spec_v3.FRAME_STACK * obs_spec_v3.DECISION_FRAMES),
        "matches_training_obs": obs_window == "consecutive",
        "training_window": (
            "the D410-S1 shards store frames[t-3..t], four consecutive game frames; "
            "one decision = two frames = two renders, so the stack is consecutive"),
    }


def _bomb_block(checkpoint: CheckpointInfo, bomb_logits: Sequence[float],
                steps: int) -> dict[str, Any]:
    """The auxiliary head's deployment readout (never an actuated action).

    On D410-S1 the bomb label is 0 on all 66,143 rows, so a B1/B3 head can only
    reproduce the negative prior; recording the logits makes that visible instead
    of asserting it.  The block is descriptive and does not enter the action.
    """

    values = np.asarray(list(bomb_logits), dtype=np.float64)
    present = bool(checkpoint.bomb_head)
    if present:
        note = ("the checkpoint carries a bomb head; its single logit is recorded "
                "but never actuated (bomb=0), so B1/B3 play the same move-only "
                "action rule as B0/B2")
    else:
        note = "the arm has no bomb head; there is no auxiliary logit to read"
    return {
        "head_present": present,
        "actuated": False,
        "decisions_read": int(values.size),
        "decisions": int(steps),
        "mean_logit": float(values.mean()) if values.size else None,
        "sd_logit": float(values.std(ddof=1)) if values.size > 1 else None,
        "min_logit": float(values.min()) if values.size else None,
        "max_logit": float(values.max()) if values.size else None,
        "share_positive": (float(np.mean(values > 0.0)) if values.size else None),
        "note": note,
    }


def run_episode(
    *,
    engine: str,
    data_dir: str,
    checkpoint: CheckpointInfo,
    policy: ProbePolicy,
    seed: int,
    stage: int,
    difficulty: str,
    max_frames: int,
    shm_name: str,
    stop_on_death: bool = False,
    timeout: float = 240.0,
    obs_window: str = "consecutive",
) -> dict[str, Any]:
    """One real S1N episode; returns a validated v410 episode record.

    The loop is the v400 S1N ruler (``tools/rl/v400_student_eval.py``, read-only):
    one decision every ``DECISION_FRAMES`` frames, a ``STATE`` reply after every
    stepped frame, ``stop_on_death`` ends on the first death, a stage advance ends
    as ``stage_clear``, and the frame cap ends as ``frame_cap``.  A failed episode
    is still a recorded episode (``stop_reason`` ``error`` / ``reset_failed``).
    """

    check_seed_policy(seed)
    if obs_window not in OBS_WINDOWS:
        raise EvalError(f"obs_window {obs_window!r} not in {list(OBS_WINDOWS)}")
    if difficulty not in DIFFICULTIES:
        raise EvalError(f"difficulty {difficulty!r} not in {list(DIFFICULTIES)}")
    if int(stage) < 0:
        raise EvalError(f"stage must be >= 0, got {stage!r}")
    if int(max_frames) <= 0:
        raise EvalError(f"max_frames must be >= 1, got {max_frames!r}")

    started = time.monotonic()
    spec_version = obs_spec_v3.OBS_SPEC_VERSION
    spec_digest = obs_spec_v3.obs_spec_v3_digest()
    identity = {
        "schema": EPISODE_SCHEMA,
        "controller": "tools/rl/v410_student_eval.py",
        "checkpoint": checkpoint.path,
        "checkpoint_sha256": checkpoint.sha256,
        "checkpoint_schema": checkpoint.schema,
        "arm": checkpoint.arm,
        "arm_family": checkpoint.family,
        "model_class": checkpoint.model_class,
        "parameters": checkpoint.parameters,
        "arm_parameters_pinned": int(checkpoint.parameters_pinned
                                     or ARM_PINS[checkpoint.arm].parameters),
        "arm_bomb_head": bool(checkpoint.bomb_head),
        "arm_bomb_aux_weight": float(checkpoint.bomb_aux_weight),
        "action_rule": ("argmax over the 18 move logits; the bomb channel is never "
                        "actuated (bomb=0 for every decision) so all four arms share "
                        "one actuation rule"),
        "checkpoint_train_seed": checkpoint.seed,
        "checkpoint_epochs": checkpoint.epochs,
        "obs_spec_version": spec_version,
        "obs_spec_digest": spec_digest,
        "obs_shapes": {key: list(value) for key, value in OBS_SHAPES.items()},
        "seed": int(seed),
        "seed_role": "dev",
        "suite": "S1N",
        "stage": int(stage),
        "difficulty": difficulty,
        "max_frames": int(max_frames),
        "decision_frames": int(obs_spec_v3.DECISION_FRAMES),
        "obs_window": obs_window,
        "window_alignment": _window_alignment(obs_window),
        "stage_argument_semantics": "RESET stage is 0-based; S1N = stage 0 (Stage1)",
        "stop_on_death": bool(stop_on_death),
        "privilege": "deploy_pixel",
        "policy_input": ("play96x112 4-frame stack + hud 56x160 + act_hist 8x18 "
                         "one-hot of the policy's own last 8 decisions; no privileged "
                         "state"),
        "referee_state_source": "engine STATE reply after each stepped frame",
        "engine": str(engine),
        "engine_sha256": sha256_file(engine),
        "not_a_gate": True,
        "not_a_dev_score": True,
        "not_the_confirm_split": True,
    }

    client = None
    shm = None
    frames = 0
    steps = 0
    renders = 0
    zero_advances = 0
    pixels_warmup_frames = 0
    action_counts = np.zeros(N_ACTIONS, dtype=np.int64)
    bomb_logits: list[float] = []
    action_digest = hashlib.sha256()
    obs_digest = hashlib.sha256()
    stop_reason = "error"
    exit_reason = "none"
    error: str | None = None
    start = None
    previous = None
    end_state = None
    state = None
    stage_start = None
    hello_role = None
    try:
        client = EnvHarnessClient(str(engine), str(data_dir), shm_name=shm_name,
                                  timeout=timeout)
        client.start()
        hello = client.hello()
        hello_role = hello.get("role")
        client.attach_shm()
        client.readback(True)
        shm = SharedBlock(client.shm_name or shm_name)
        reply = client.reset(stage=int(stage),
                             difficulty=DIFFICULTIES.index(difficulty),
                             team=0, seed=int(seed))
        if reply.get("ready") != "1":
            raise EvalError(f"RESET did not reach a playable state: {reply}")
        state = state_from_reply(client.request("STATE"))
        start = _readings(state)
        previous = start
        stage_start = int(state["stage"])
        if not (shm.header()["flags"] & FLAG_PIXELS_VALID):
            # The collector needed one step before the first valid readback; do the
            # same and record how many frames it cost, never hide them.
            warm = client.step(gym_actions.cand_to_mask(0, 0), 1)
            pixels_warmup_frames += int(warm.get("advanced", 0))
            frames += pixels_warmup_frames
            state = state_from_reply(client.request("STATE"))
            previous = _readings(state)
            stage_start = int(state["stage"])
        buffer = obs_spec_v3.ObservationBufferV3()
        history = ActionHistoryBuffer()
        play, hud = obs_spec_v3.encode_planes_v3(shm.pixels())
        buffer.push(play, hud)
        renders = 1

        while frames < max_frames:
            play_u8 = buffer.stack()
            hud_u8 = buffer.hud()
            hist_u8 = history.rows()
            for plane in (play_u8, hud_u8, hist_u8):
                obs_digest.update(np.ascontiguousarray(plane).tobytes())
            cand, bomb_logit = policy.act_with_bomb(
                obs_spec_v3.normalize_play(play_u8),
                obs_spec_v3.normalize_hud(hud_u8),
                obs_spec_v3.normalize_action_history(hist_u8).reshape(
                    obs_spec_v3.ACTION_HISTORY_SHAPE),
            )
            if bomb_logit is not None:
                bomb_logits.append(float(bomb_logit))
            mask = gym_actions.cand_to_mask(cand, 0)
            action_counts[int(cand)] += 1
            action_digest.update(np.asarray([cand], dtype=np.uint8).tobytes())
            budget = min(obs_spec_v3.DECISION_FRAMES, max_frames - frames)
            units, want = decision_steps(obs_window, budget)
            steps += 1
            ended: tuple[str, str] | None = None
            for _unit in range(units):
                step_reply = client.step(mask, want)
                advanced = int(step_reply.get("advanced", 0))
                frames += advanced
                if advanced <= 0:
                    zero_advances += 1
                    if zero_advances >= 3 and step_reply.get("exit") != "1":
                        raise EvalError(f"STEP advanced no frames: {step_reply}")
                else:
                    zero_advances = 0
                if step_reply.get("exit") == "1":
                    if step_reply.get("game_over") == "1":
                        ended = ("game_over", "game_over")
                    else:
                        ended = ("engine_exit", "engine_exit")
                    break
                state = state_from_reply(client.request("STATE"))
                current = _readings(state)
                if int(state["stage"]) > stage_start:
                    # The stage counter advanced: Stage 1 was cleared.  Stop here so
                    # ``frames`` stays Stage-1 time (same rule as EXP-P1-012).
                    ended = ("stage_clear", "controller")
                    break
                if current["deaths"] > previous["deaths"]:
                    if current["lives"] <= 0:
                        ended = ("game_over", "game_over")
                        break
                    if stop_on_death:
                        ended = ("death_stop", "controller")
                        break
                previous = current
                play, hud = obs_spec_v3.encode_planes_v3(shm.pixels())
                buffer.push(play, hud)
                renders += 1
            # The history at decision t must hold a[0..t-1]; push only after the
            # action has been applied, so the current decision can never leak in.
            history.push(cand)
            if ended is not None:
                stop_reason, exit_reason = ended
                break
        else:
            stop_reason = "frame_cap"
            exit_reason = "controller"
        try:
            end_state = state_from_reply(client.request("STATE"))
        except BaseException:  # noqa: BLE001 - keep the last real reading, say so
            end_state = state
    except BaseException as exc:  # noqa: BLE001 - a failed episode is a recorded episode
        error = f"{type(exc).__name__}: {exc}"
        stop_reason = "reset_failed" if start is None else "error"
    finally:
        if shm is not None:
            try:
                shm.close()
            except BaseException:  # noqa: BLE001
                pass
        if client is not None:
            try:
                client.close()
            except BaseException:  # noqa: BLE001
                pass
        for path in Path("/dev/shm").glob(f"{shm_name}*"):
            try:
                path.unlink()
            except OSError:
                pass

    finish = (_readings(end_state) if end_state is not None
              else (start or {"deaths": 0.0, "lives": 0.0, "bombs": 0.0, "score": 0}))
    stage_end = int(end_state["stage"]) if end_state is not None else 0
    if stage_start is None:
        stage_start = stage_end
    if exit_reason == "none" and stop_reason not in FAILED_STOP_REASONS:
        exit_reason = "controller"
    record = dict(identity)
    record.update(
        frames=int(frames),
        steps=int(steps),
        renders=int(renders),
        pixels_warmup_frames=int(pixels_warmup_frames),
        deaths=float(finish["deaths"]),
        lives_end=float(finish["lives"]),
        bombs_start=float(start["bombs"]) if start else None,
        bombs_end=float(finish["bombs"]),
        bombs_used=(round(start["bombs"] - finish["bombs"], 6) if start else None),
        score=int(finish["score"]),
        score_start=int(start["score"]) if start else None,
        state_frame=int(end_state["frame"]) if end_state is not None else 0,
        gameplay_frame=int(end_state["gameplay_frame"]) if end_state is not None else 0,
        stage_start=int(stage_start),
        stage_end=int(stage_end),
        stage_clear=bool(stage_end > stage_start),
        stop_reason=stop_reason,
        exit=exit_reason,
        actions={
            "histogram": [int(value) for value in action_counts],
            "decisions": int(steps),
            "action0_share": (float(action_counts[0] / action_counts.sum())
                              if action_counts.sum() else 0.0),
            "unique_actions": int(np.count_nonzero(action_counts)),
            "labels": list(ACTION_LABELS),
            "idle_definition": "candidate 0 = focus 0 + move 0 (no direction held)",
            "no_bomb": (
                "B1/B3 carry a bomb head, but this ruler never actuates it: every "
                "action is (cand, bomb=0)"
                if checkpoint.bomb_head else
                "B0/B2 have no bomb head; every action is (cand, bomb=0)"),
            "bomb": _bomb_block(checkpoint, bomb_logits, steps),
        },
        action_sequence_sha256=action_digest.hexdigest(),
        policy_input_sha256=obs_digest.hexdigest(),
        wall_s=round(time.monotonic() - started, 3),
        harness_role=hello_role,
        error=error,
    )
    validate_episode_record(record, expected_spec=(spec_version, spec_digest))
    return record


# ---------------------------------------------------------------------------
# record validation
# ---------------------------------------------------------------------------
REQUIRED_EPISODE_FIELDS: dict[str, Any] = {
    "schema": str,
    "controller": str,
    "checkpoint": str,
    "checkpoint_sha256": str,
    "checkpoint_schema": str,
    "arm": str,
    "arm_family": str,
    "model_class": str,
    "parameters": int,
    "arm_parameters_pinned": int,
    "arm_bomb_head": bool,
    "arm_bomb_aux_weight": float,
    "obs_spec_version": str,
    "obs_spec_digest": str,
    "obs_shapes": dict,
    "seed": int,
    "seed_role": str,
    "suite": str,
    "stage": int,
    "difficulty": str,
    "max_frames": int,
    "decision_frames": int,
    "obs_window": str,
    "stop_on_death": bool,
    "privilege": str,
    "policy_input": str,
    "engine": str,
    "engine_sha256": str,
    "frames": int,
    "steps": int,
    "renders": int,
    "deaths": float,
    "score": int,
    "stage_start": int,
    "stage_end": int,
    "stage_clear": bool,
    "stop_reason": str,
    "exit": str,
    "actions": dict,
    "action_sequence_sha256": str,
    "policy_input_sha256": str,
    "wall_s": float,
    "not_a_gate": bool,
    "not_a_dev_score": bool,
    "not_the_confirm_split": bool,
}


def _field_type_ok(value: Any, expected: Any) -> bool:
    if expected is float:
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if expected is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if expected is bool:
        return isinstance(value, bool)
    return isinstance(value, expected)


def validate_episode_record(record: Mapping[str, Any], *,
                            expected_spec: tuple[str, str] | None = None) -> None:
    """Fail closed on a malformed, privilege-dirty or non-dev episode record.

    Beyond the field types this re-checks the properties a reader would otherwise
    have to trust: the observed spec is the checkpoint's, the seed is a dev seed,
    the action histogram accounts for every decision, ``stage_clear`` agrees with
    the stage counters, and a failed episode carries its error string.
    """

    missing = [key for key in REQUIRED_EPISODE_FIELDS if key not in record]
    if missing:
        raise EvalError(f"episode record missing fields: {missing}")
    for key, expected in REQUIRED_EPISODE_FIELDS.items():
        if not _field_type_ok(record[key], expected):
            raise EvalError(
                f"episode field {key} is not {getattr(expected, '__name__', expected)}: "
                f"{record[key]!r}")
    if record["schema"] != EPISODE_SCHEMA:
        raise EvalError(f"episode schema {record['schema']!r} != {EPISODE_SCHEMA!r}")
    if record["controller"] != "tools/rl/v410_student_eval.py":
        raise EvalError(f"unexpected controller {record['controller']!r}")
    if record["stop_reason"] not in VALID_STOP_REASONS:
        raise EvalError(
            f"episode stop_reason {record['stop_reason']!r} not in "
            f"{sorted(VALID_STOP_REASONS)}")
    if record["exit"] not in VALID_EXITS:
        raise EvalError(f"episode exit {record['exit']!r} not in {sorted(VALID_EXITS)}")
    if record["privilege"] != "deploy_pixel":
        raise EvalError(f"episode privilege {record['privilege']!r} is not deploy_pixel")
    if record["not_a_gate"] is not True:
        raise EvalError("episode must be labelled not_a_gate=True")
    if record["not_a_dev_score"] is not True:
        raise EvalError("episode must be labelled not_a_dev_score=True")
    if record["not_the_confirm_split"] is not True:
        raise EvalError("episode must be labelled not_the_confirm_split=True")
    if record["seed_role"] != "dev":
        raise EvalError(f"episode seed_role {record['seed_role']!r} is not 'dev'")
    check_seed_policy(int(record["seed"]))
    arm = str(record["arm"])
    if arm not in ARM_PINS:
        raise EvalError(
            f"episode arm {arm!r} is not one of the WP04.2 arms {list(SUPPORTED_ARMS)}")
    pin = ARM_PINS[arm]
    if record["arm_family"] != pin.family:
        raise EvalError(
            f"episode arm_family {record['arm_family']!r} != the pre-registered "
            f"{pin.family!r} for arm {arm}")
    if record["model_class"] != pin.model_class:
        raise EvalError(
            f"episode model_class {record['model_class']!r} != the pre-registered "
            f"{pin.model_class!r} for arm {arm}")
    if record["parameters"] != pin.parameters:
        raise EvalError(
            f"episode parameters {record['parameters']} != the pre-registered "
            f"{pin.parameters} for arm {arm}")
    if record["arm_parameters_pinned"] != pin.parameters:
        raise EvalError(
            f"episode arm_parameters_pinned {record['arm_parameters_pinned']} != "
            f"{pin.parameters} for arm {arm}")
    if record["arm_bomb_head"] is not pin.bomb_head:
        raise EvalError(
            f"episode arm_bomb_head {record['arm_bomb_head']} != the pre-registered "
            f"{pin.bomb_head} for arm {arm}")
    if float(record["arm_bomb_aux_weight"]) != pin.bomb_aux_weight:
        raise EvalError(
            f"episode arm_bomb_aux_weight {record['arm_bomb_aux_weight']} != "
            f"{pin.bomb_aux_weight} for arm {arm}")
    if record["obs_window"] not in OBS_WINDOWS:
        raise EvalError(
            f"episode obs_window {record['obs_window']!r} not in {list(OBS_WINDOWS)}")
    expected_shapes = {key: list(value) for key, value in OBS_SHAPES.items()}
    if record["obs_shapes"] != expected_shapes:
        raise EvalError(
            f"episode obs_shapes {record['obs_shapes']!r} != {expected_shapes!r}")
    if int(record["decision_frames"]) != int(obs_spec_v3.DECISION_FRAMES):
        raise EvalError(
            f"episode decision_frames {record['decision_frames']} != "
            f"{obs_spec_v3.DECISION_FRAMES}")
    version, digest = expected_spec or (obs_spec_v3.OBS_SPEC_VERSION,
                                        obs_spec_v3.obs_spec_v3_digest())
    if record["obs_spec_version"] != version:
        raise EvalError(
            f"episode observed obs spec {record['obs_spec_version']!r}, the "
            f"checkpoint is {version!r}")
    if record["obs_spec_digest"] != digest:
        raise EvalError("episode observed a different obs spec digest")
    if not _is_sha256(record["checkpoint_sha256"]):
        raise EvalError("episode checkpoint_sha256 is not a sha256 hex digest")
    if not _is_sha256(record["engine_sha256"]):
        raise EvalError("episode engine_sha256 is not a sha256 hex digest")
    for key in ("action_sequence_sha256", "policy_input_sha256"):
        if not _is_sha256(record[key]):
            raise EvalError(f"episode {key} is not a sha256 hex digest")
    if record["frames"] < 0 or record["max_frames"] <= 0:
        raise EvalError("episode frame counters are invalid")
    if record["frames"] > record["max_frames"]:
        raise EvalError(
            f"episode frames {record['frames']} exceeded max_frames "
            f"{record['max_frames']}")
    if record["stage_clear"] != (record["stage_end"] > record["stage_start"]):
        raise EvalError(
            "episode stage_clear disagrees with the stage counter: "
            f"start={record['stage_start']} end={record['stage_end']} "
            f"stage_clear={record['stage_clear']}")
    actions = record["actions"]
    if "histogram" not in actions or "decisions" not in actions:
        raise EvalError("episode actions block is missing histogram/decisions")
    histogram = actions["histogram"]
    if not isinstance(histogram, list) or len(histogram) != N_ACTIONS:
        raise EvalError(f"action histogram must be {N_ACTIONS} ints, got {histogram!r}")
    if any((not isinstance(value, int) or isinstance(value, bool) or value < 0)
           for value in histogram):
        raise EvalError(f"action histogram has a non-count entry: {histogram!r}")
    if int(actions["decisions"]) != record["steps"]:
        raise EvalError(
            f"action decisions {actions['decisions']} != steps {record['steps']}")
    if sum(histogram) != record["steps"]:
        raise EvalError(
            f"action histogram sums to {sum(histogram)}, steps is {record['steps']}")
    bomb = actions.get("bomb")
    if bomb is not None:
        if not isinstance(bomb, Mapping):
            raise EvalError(f"episode actions.bomb must be a dict, got {bomb!r}")
        if bomb.get("head_present") is not pin.bomb_head:
            raise EvalError(
                f"episode actions.bomb.head_present {bomb.get('head_present')!r} != "
                f"the pre-registered {pin.bomb_head} for arm {arm}")
        if bomb.get("actuated") is not False:
            raise EvalError("episode actions.bomb.actuated must be False")
        read = bomb.get("decisions_read")
        if not isinstance(read, int) or isinstance(read, bool) or read < 0:
            raise EvalError(
                f"episode actions.bomb.decisions_read must be a count, got {read!r}")
        if read > record["steps"]:
            raise EvalError(
                f"episode actions.bomb.decisions_read {read} > steps "
                f"{record['steps']}")
        if not pin.bomb_head and read != 0:
            raise EvalError(
                f"arm {arm} has no bomb head but read {read} bomb logits")
        if pin.bomb_head and record["stop_reason"] not in FAILED_STOP_REASONS:
            if read != record["steps"]:
                raise EvalError(
                    f"arm {arm} has a bomb head but read {read} logits for "
                    f"{record['steps']} decisions")
    error = record.get("error")
    if error is not None and not isinstance(error, str):
        raise EvalError(f"episode error must be None or str, got {error!r}")
    if record["stop_reason"] in FAILED_STOP_REASONS:
        if not error:
            raise EvalError(
                f"episode stop_reason {record['stop_reason']!r} must carry its error")
    elif error is not None:
        raise EvalError(
            f"episode ended {record['stop_reason']!r} but carries error {error!r}")


# ---------------------------------------------------------------------------
# summary (explicitly not a result)
# ---------------------------------------------------------------------------
LIMITS: tuple[str, ...] = (
    "This is a descriptive dev ruler, not a development score and not a gate: a "
    "handful of dev episodes is only a SMOKE, and even 20 episodes per arm has no "
    "pre-registered decision rule, no interval-based arm comparison and no pass/fail "
    "verdict.",
    "The checkpoint is a WP04.2 behaviour-cloning baseline (chosen one-hot CE on "
    "D410-S1, last epoch only), not an RL-trained policy and not the final student.",
    "No G410-2 conclusion: the confirm split 60000-60199 is never read, there is no "
    "G410-2 protocol, no four-arm gate matrix and no pass rate. Frames, deaths, "
    "stop_reason, clear count and the action distribution are descriptive only.",
    "The Wilson intervals are descriptive, computed over the scheduled episodes (a "
    "failed episode counts as a non-clear); they are not a confidence interval for "
    "any pre-registered pass rate.",
    "B1/B3 carry a bomb head but this ruler has no bomb channel: the head is read "
    "and recorded, never actuated, so all four arms play the same move-only rule. "
    "On D410-S1 the bomb label is 0 on every row, so the auxiliary term has no "
    "positive class to learn.",
    "The confirm split is refused by check_seed_policy and the D410-S1 corpus seeds "
    "1-20 are refused too, so a checkpoint can never be scored on a seed it saw.",
    "The policy sees only pixels + its own action history; the engine STATE reply is "
    "a referee for death/stage/score, never an input.",
)
NOT_CLAIMED: tuple[str, ...] = (
    "not G410-2",
    "not a development-game score",
    "not a clear rate",
    "not a four-arm gate comparison",
    "not evidence that the WP04.2 BC matrix works in closed loop",
    "not evidence that the bomb auxiliary head helps (its label is constant 0)",
    "not a confirm-split measurement",
)


def describe_frames(values: Sequence[int]) -> dict[str, Any]:
    """Descriptive statistics only — no interval below 20 episodes.

    With n=2 a percentile bootstrap would produce a number that looks like an
    interval and means nothing, so this deliberately reports n/min/max/mean and
    states that no CI is reportable.
    """

    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean": None, "min": None, "max": None,
                "sd": None, "ci_reportable": False,
                "note": "no measured episode"}
    n = int(array.size)
    return {
        "n": n,
        "mean": float(array.mean()),
        "min": int(array.min()),
        "max": int(array.max()),
        "sd": (float(array.std(ddof=1)) if n > 1 else None),
        "ci_reportable": bool(n >= 20),
        "note": ("descriptive only; n < 20 -> no confidence interval and no claim"
                 if n < 20 else
                 "n >= 20: an interval is still not computed by this smoke tool"),
    }


def wilson_interval(successes: int, n: int,
                    z: float = 1.959963984540054) -> dict[str, Any]:
    """Wilson score interval for ``successes/n`` — descriptive only.

    The point estimate and its interval are reported because a 0/20 clear count
    alone hides its own uncertainty.  This is *not* a pre-registered pass-rate
    interval: no threshold exists and the confirm split is untouched.
    """

    if n <= 0:
        return {
            "successes": int(successes), "n": 0, "rate": None,
            "low": None, "high": None,
            "method": "Wilson score interval, 95%, descriptive only",
            "descriptive_only": True,
        }
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = (z / denom) * float(np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)))
    return {
        "successes": int(successes),
        "n": int(n),
        "rate": float(p),
        "low": float(max(0.0, centre - half)),
        "high": float(min(1.0, centre + half)),
        "method": "Wilson score interval, 95%, descriptive only",
        "basis": ("all scheduled episodes; a failed episode counts as a non-clear"),
        "descriptive_only": True,
    }


def describe_median(values: Sequence[int]) -> dict[str, Any]:
    """n / mean / median / min / max / sd for the first-death frame counts."""

    array = np.asarray(list(values), dtype=np.float64)
    if array.size == 0:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None,
                "sd": None}
    n = int(array.size)
    return {
        "n": n,
        "mean": float(array.mean()),
        "median": float(np.median(array)),
        "min": int(array.min()),
        "max": int(array.max()),
        "sd": (float(array.std(ddof=1)) if n > 1 else None),
        "note": "descriptive only; no confidence interval is attached",
    }


def action_distribution(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pooled action histogram and share for one arm's episodes.

    Candidate 0 is ``focus=0, move=idle``; the 18 labels are ``ACTION_LABELS``.
    Pooling across episodes weights each decision equally, exactly like the WP04.4
    B0 report, so the idle share is comparable across arms.
    """

    histogram = np.zeros(N_ACTIONS, dtype=np.int64)
    per_episode_idle: list[float] = []
    unique: list[int] = []
    for record in records:
        actions = record["actions"]
        counts = np.asarray(actions["histogram"], dtype=np.int64)
        histogram += counts
        per_episode_idle.append(float(actions["action0_share"]))
        unique.append(int(actions["unique_actions"]))
    decisions = int(histogram.sum())
    share = (histogram.astype(np.float64) / decisions if decisions
             else np.zeros(N_ACTIONS, dtype=np.float64))
    return {
        "decisions": decisions,
        "histogram": [int(value) for value in histogram],
        "share": [round(float(value), 6) for value in share],
        "labels": list(ACTION_LABELS),
        "idle_share": (float(share[0]) if decisions else None),
        "idle_share_by_episode_mean": (float(np.mean(per_episode_idle))
                                       if per_episode_idle else None),
        "unique_actions_mean": float(np.mean(unique)) if unique else None,
        "idle_definition": "candidate 0 = focus 0 + move 0 (no direction held)",
        "note": "pooled over the arm's episodes; descriptive only",
    }


def bomb_summary(records: Sequence[Mapping[str, Any]]) -> dict[str, Any] | None:
    """Aggregate of the auxiliary bomb logits, when the arm has a bomb head."""

    blocks = [record["actions"].get("bomb") for record in records]
    blocks = [block for block in blocks
              if isinstance(block, Mapping) and block.get("head_present") is True]
    if not blocks:
        return None
    reads = sum(int(block["decisions_read"]) for block in blocks)
    if reads == 0:  # pragma: no cover - a bomb head always reads
        return None

    def weighted(key: str) -> float | None:
        total = 0.0
        weight = 0
        for block in blocks:
            value = block.get(key)
            count = int(block["decisions_read"])
            if value is None or count == 0:
                continue
            total += float(value) * count
            weight += count
        return (total / weight) if weight else None

    mins = [float(block["min_logit"]) for block in blocks
            if block.get("min_logit") is not None]
    maxs = [float(block["max_logit"]) for block in blocks
            if block.get("max_logit") is not None]
    return {
        "head_present": True,
        "actuated": False,
        "decisions_read": reads,
        "mean_logit": weighted("mean_logit"),
        "min_logit": min(mins) if mins else None,
        "max_logit": max(maxs) if maxs else None,
        "share_positive": weighted("share_positive"),
        "note": ("read but never actuated; the bomb label is 0 on all 66,143 "
                 "D410-S1 rows, so this is the negative prior, not an action"),
    }


def summarise_arm(records: Sequence[Mapping[str, Any]], *, arm: str
                  ) -> dict[str, Any]:
    """The descriptive per-arm block: episodes, clears, Wilson, frames, actions.

    It has ``not_a_gate`` / ``not_a_development_score`` / ``not_g410_2`` set to
    ``True`` on purpose: the numbers are measurements, not a verdict.
    """

    if arm not in ARM_PINS:
        raise EvalError(f"cannot summarise unknown arm {arm!r}")
    pin = ARM_PINS[arm]
    measured = [record for record in records
                if record["stop_reason"] not in FAILED_STOP_REASONS]
    n = len(records)
    clears = int(sum(1 for record in records if record["stage_clear"]))
    stop_counts: dict[str, int] = {}
    for record in records:
        key = str(record["stop_reason"])
        stop_counts[key] = stop_counts.get(key, 0) + 1
    frames = [int(record["frames"]) for record in measured]
    return {
        "arm": arm,
        "family": pin.family,
        "base": pin.base,
        "model_class": pin.model_class,
        "parameters": int(pin.parameters),
        "bomb_head": bool(pin.bomb_head),
        "bomb_aux_weight": float(pin.bomb_aux_weight),
        "n_episodes": n,
        "n_measured": len(measured),
        "clears": clears,
        "clear_rate": (float(clears) / n if n else None),
        "wilson_95": wilson_interval(clears, n),
        "frames": describe_median(frames),
        "deaths_mean": (float(np.mean([record["deaths"] for record in measured]))
                        if measured else None),
        "stop_reasons": stop_counts,
        "actions": action_distribution(records),
        "bomb": bomb_summary(records),
        "not_a_gate": True,
        "not_a_development_score": True,
        "not_g410_2": True,
        "note": ("descriptive per-arm dev summary; 20 episodes, seed0 checkpoint, "
                 "last epoch, no pre-registered decision rule"),
    }


def summarise(records: Sequence[Mapping[str, Any]], *, checkpoint: CheckpointInfo,
              seeds: Sequence[int], engine: str, engine_sha256: str,
              stage: int, difficulty: str, max_frames: int, stop_on_death: bool,
              obs_window: str, argv: Sequence[str], device: str) -> dict[str, Any]:
    """The per-arm JSON payload: episodes, descriptors and the limits.

    The schema and ``wp`` stay ``v410-student-eval-smoke/1`` / ``WP04.3`` so the
    WP04.3/WP04.4 B0 artefacts keep comparing bit for bit; the extended
    ``arm_summary`` block and the top-level ``not_a_gate`` /
    ``not_a_development_score`` flags are additive.  There is no pass/fail field
    on purpose.
    """

    measured = [record for record in records
                if record["stop_reason"] not in FAILED_STOP_REASONS]
    for record in records:
        if record["arm"] != checkpoint.arm:
            raise EvalError(
                f"episode arm {record['arm']!r} does not belong to the "
                f"{checkpoint.arm} checkpoint")
    frames = [int(record["frames"]) for record in measured]
    stop_counts: dict[str, int] = {}
    for record in records:
        stop_counts[str(record["stop_reason"])] = (
            stop_counts.get(str(record["stop_reason"]), 0) + 1)
    per_seed = [
        {
            "seed": int(record["seed"]),
            "frames": int(record["frames"]),
            "deaths": float(record["deaths"]),
            "stop_reason": str(record["stop_reason"]),
            "stage_clear": bool(record["stage_clear"]),
            "score": int(record["score"]),
            "steps": int(record["steps"]),
            "action0_share": round(float(record["actions"]["action0_share"]), 6),
            "unique_actions": int(record["actions"]["unique_actions"]),
            "error": record.get("error"),
        }
        for record in records
    ]
    summary = {
        "schema": SUMMARY_SCHEMA,
        "kind": "dev-smoke",
        "wp": "WP04.3",
        "version": "4.1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool": "tools/rl/v410_student_eval.py",
        "command": " ".join(["python", "tools/rl/v410_student_eval.py", *map(str, argv)]),
        "argv": [str(value) for value in argv],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "platform": platform.platform(),
        "checkpoint": checkpoint.as_json(),
        "engine": {
            "path": str(engine),
            "sha256": str(engine_sha256),
            "role": "env (pixels + state)",
        },
        "obs_spec": {
            "version": obs_spec_v3.OBS_SPEC_VERSION,
            "digest": obs_spec_v3.obs_spec_v3_digest(),
            "play_shape": list(OBS_SHAPES["play"]),
            "hud_shape": list(OBS_SHAPES["hud"]),
            "act_hist_shape": list(OBS_SHAPES["act_hist"]),
            "decision_frames": int(obs_spec_v3.DECISION_FRAMES),
            "note": "frozen obs-v3: 4x112x96 playfield + 56x160 HUD + 8x18 action "
                    "history; the checkpoint was trained on this contract",
        },
        "suite": {
            "name": "S1N",
            "stage": int(stage),
            "stage_argument_semantics": "RESET stage is 0-based; S1N = stage 0",
            "difficulty": difficulty,
            "max_frames": int(max_frames),
            "stop_on_death": bool(stop_on_death),
            "obs_window": obs_window,
            "window_alignment": _window_alignment(obs_window),
        },
        "seed_policy": {
            "allowed": f"{DEV_SEEDS[0]}-{DEV_SEEDS[1]} (dev)",
            "refused": [f"{CONFIRM_SEEDS[0]}-{CONFIRM_SEEDS[1]} (confirm)",
                        "1-20 (D410-S1 corpus: train 1-14 / val 15-17 / test 18-20)"],
            "seeds_requested": [int(seed) for seed in seeds],
            "all_dev": True,
        },
        "episodes": [dict(record) for record in records],
        "per_seed": per_seed,
        "arm_summary": summarise_arm(records, arm=checkpoint.arm),
        "aggregate": {
            "n": len(records),
            "n_measured": len(measured),
            "frames": frames,
            "frames_stats": describe_frames(frames),
            "deaths": [float(record["deaths"]) for record in measured],
            "deaths_mean": (float(np.mean([record["deaths"] for record in measured]))
                            if measured else None),
            "clears": int(sum(1 for record in records if record["stage_clear"])),
            "clear_rate": (float(sum(1 for record in records if record["stage_clear"]))
                           / len(records) if records else None),
            "stop_reasons": stop_counts,
            "note": "descriptive only: this block is not a development score and "
                    "its clear_rate is not a pass rate",
        },
        "verdict": {
            "what_this_is": "smoke: the v410 checkpoint ran in the real engine under "
                            "the S1N dev ruler",
            "is_a_gate": False,
            "is_a_development_score": False,
            "is_a_pass_rate": False,
            "is_a_four_arm_comparison": False,
            "conclusion_allowed": False,
        },
        "not_a_gate": True,
        "not_a_development_score": True,
        "not_g410_2": True,
        "limits": list(LIMITS),
        "not_claimed": list(NOT_CLAIMED),
    }
    return summary


# ---------------------------------------------------------------------------
# merge: four per-arm summaries -> one descriptive four-arm payload
# ---------------------------------------------------------------------------
def load_arm_summary(path: str | Path) -> dict[str, Any]:
    """Read and validate one per-arm ``--out`` JSON; fail closed on any drift."""

    resolved = Path(path)
    if not resolved.is_file():
        raise EvalError(f"summary does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except Exception as exc:  # noqa: BLE001 - any decode failure is a refusal
        raise EvalError(
            f"summary {resolved} is not valid JSON: {type(exc).__name__}: {exc}") from exc
    if not isinstance(payload, dict):
        raise EvalError(f"summary {resolved} must be a JSON object")
    if payload.get("schema") != SUMMARY_SCHEMA:
        raise EvalError(
            f"summary {resolved} schema {payload.get('schema')!r} != "
            f"{SUMMARY_SCHEMA!r}; --merge-summaries reads per-arm runs only")
    checkpoint = payload.get("checkpoint")
    if not isinstance(checkpoint, Mapping):
        raise EvalError(f"summary {resolved} has no checkpoint block")
    arm = str(checkpoint.get("arm") or "")
    if arm not in ARM_PINS:
        raise EvalError(
            f"summary {resolved} arm {arm!r} is not one of {list(SUPPORTED_ARMS)}")
    episodes = payload.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise EvalError(f"summary {resolved} has no episodes")
    if len(episodes) > MAX_SEEDS:
        raise EvalError(
            f"summary {resolved} carries {len(episodes)} episodes, the cap is "
            f"{MAX_SEEDS}")
    for record in episodes:
        if not isinstance(record, Mapping):
            raise EvalError(f"summary {resolved} has a non-dict episode")
        if record.get("arm") != arm:
            raise EvalError(
                f"summary {resolved} episode arm {record.get('arm')!r} != "
                f"checkpoint arm {arm!r}")
        validate_episode_record(record)
    payload["_source_path"] = str(resolved)
    payload["_source_sha256"] = sha256_file(resolved)
    return payload


def _comparable(summary: Mapping[str, Any], key: str) -> Any:
    value = summary.get(key)
    return json.loads(json.dumps(value, ensure_ascii=False, sort_keys=True))


def build_arms_summary(paths: Sequence[str | Path], *,
                       argv: Sequence[str]) -> dict[str, Any]:
    """Merge per-arm summaries into ``v410-student-eval-arms/1`` (fail closed).

    Every input must be a single-arm ``v410-student-eval-smoke/1`` payload whose
    episodes are valid dev records.  Duplicate arms, mixed engines/obs specs/
    suites/seed lists and an arm whose episode seeds differ from the requested
    list are refused: a merged file may not silently compare incomparable runs.
    """

    if not paths:
        raise EvalError("--merge-summaries needs at least one summary")
    summaries: list[dict[str, Any]] = []
    by_arm: dict[str, dict[str, Any]] = {}
    for path in paths:
        summary = load_arm_summary(path)
        arm = str(summary["checkpoint"]["arm"])
        if arm in by_arm:
            raise EvalError(
                f"arm {arm} appears in two summaries ({by_arm[arm]['_source_path']} "
                f"and {summary['_source_path']}); merge one run per arm")
        by_arm[arm] = summary
        summaries.append(summary)

    reference = summaries[0]
    for summary in summaries[1:]:
        for key in ("engine", "obs_spec", "suite", "seed_policy"):
            left = _comparable(reference, key)
            right = _comparable(summary, key)
            if key == "seed_policy":
                left = left.get("seeds_requested")
                right = right.get("seeds_requested")
            if left != right:
                raise EvalError(
                    f"summaries disagree on {key}: "
                    f"{summary['_source_path']} is not comparable with "
                    f"{reference['_source_path']}")
    seeds = [int(seed) for seed in
             (reference.get("seed_policy") or {}).get("seeds_requested") or []]
    if not seeds:
        raise EvalError(
            f"summary {reference['_source_path']} has no seed_policy.seeds_requested")
    for seed in seeds:
        check_seed_policy(seed)
    if len(set(seeds)) != len(seeds):
        raise EvalError("the merged seed list has duplicates")

    arm_order = [arm for arm in SUPPORTED_ARMS if arm in by_arm]
    episodes_by_arm: dict[str, list[dict[str, Any]]] = {}
    for arm in arm_order:
        records = sorted((dict(record) for record in by_arm[arm]["episodes"]),
                         key=lambda record: int(record["seed"]))
        if [int(record["seed"]) for record in records] != seeds:
            raise EvalError(
                f"arm {arm} covered seeds "
                f"{[int(record['seed']) for record in records]}, the merged list is "
                f"{seeds}")
        episodes_by_arm[arm] = records

    all_records = [record for arm in arm_order for record in episodes_by_arm[arm]]
    failed = [record for record in all_records
              if record["stop_reason"] in FAILED_STOP_REASONS]
    clears = int(sum(1 for record in all_records if record["stage_clear"]))
    arms = {arm: summarise_arm(episodes_by_arm[arm], arm=arm) for arm in arm_order}
    checkpoints = {arm: dict(by_arm[arm]["checkpoint"]) for arm in arm_order}
    payload = {
        "schema": ARMS_SUMMARY_SCHEMA,
        "kind": "dev-arms-descriptive",
        "wp": "WP04.5",
        "version": "4.1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool": "tools/rl/v410_student_eval.py",
        "command": " ".join(["python", "tools/rl/v410_student_eval.py",
                             *map(str, argv)]),
        "argv": [str(value) for value in argv],
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": reference.get("device"),
        "platform": platform.platform(),
        "source_summaries": [
            {
                "path": summary["_source_path"],
                "sha256": summary["_source_sha256"],
                "arm": str(summary["checkpoint"]["arm"]),
                "exit_code": summary.get("exit_code"),
                "episodes": len(summary["episodes"]),
                "checkpoint": dict(summary["checkpoint"]),
                "aggregate": dict(summary.get("aggregate") or {}),
            }
            for summary in summaries
        ],
        "checkpoints": checkpoints,
        "engine": dict(reference["engine"]),
        "obs_spec": dict(reference["obs_spec"]),
        "suite": dict(reference["suite"]),
        "seed_policy": {
            "allowed": reference["seed_policy"].get("allowed"),
            "refused": reference["seed_policy"].get("refused"),
            "seeds_requested": seeds,
            "all_dev": True,
        },
        "arm_order": arm_order,
        "arms": arms,
        "episodes": episodes_by_arm,
        "aggregate": {
            "arms": len(arm_order),
            "complete_arm_matrix": len(arm_order) == len(SUPPORTED_ARMS),
            "n_episodes": len(all_records),
            "n_measured": len(all_records) - len(failed),
            "clears": clears,
            "clear_rate": (float(clears) / len(all_records) if all_records else None),
            "failed_episodes": len(failed),
            "note": "descriptive only: not a development score, not a gate, and "
                    "the clear count is not a pass rate",
        },
        "verdict": {
            "what_this_is": "descriptive four-arm development run: seed0 B0/B1/B2/B3 "
                            "checkpoints, identical dev seeds and S1N ruler",
            "is_a_gate": False,
            "is_a_development_score": False,
            "is_a_pass_rate": False,
            "is_a_four_arm_gate_matrix": False,
            "is_a_g410_2_measurement": False,
            "conclusion_allowed": False,
            "not_a_gate": True,
            "not_a_development_score": True,
        },
        "limits": list(LIMITS) + [
            "Only one checkpoint per arm (BC training seed0) and only the last epoch "
            "were evaluated; there is no training-seed variance and no epoch "
            "selection.",
            "The four arms differ in capacity and recipe as well as in the auxiliary "
            "term: B1-B0 and B3-B2 isolate the (constant-0) bomb aux inside one model "
            "space, B0-vs-B2 confounds model space with the spatial recipe.",
        ],
        "not_claimed": list(NOT_CLAIMED),
        "exit_code": (1 if failed else 0),
    }
    return payload


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    out_path = Path(path)
    if out_path.parent and not out_path.parent.exists():
        out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
                        encoding="utf-8")
    return out_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--engine",
                        help="th08-modern binary (rl_v3 build) run in the env role")
    parser.add_argument("--data-dir",
                        help="game data directory passed to the engine")
    parser.add_argument("--checkpoint",
                        help="v410 BC checkpoint (.pt) to evaluate; the arm is read "
                             "from the checkpoint (B0/B1/B2/B3)")
    parser.add_argument("--seeds", default="1000,1001",
                        help="dev seeds only: '1000,1001' or '1000-1004' "
                             "(allowed 1000-1099; confirm 60000-60199 and corpus "
                             "1-20 are refused)")
    parser.add_argument("--stage", type=int, default=0,
                        help="RESET stage argument (0-based); S1N = 0")
    parser.add_argument("--difficulty", default="normal", choices=DIFFICULTIES)
    parser.add_argument("--max-frames", type=int, default=19887,
                        help="19887 = human_reference cap for S1N")
    parser.add_argument("--stop-on-death", action="store_true",
                        help="end the episode on the first death (G1's rule)")
    parser.add_argument("--obs-window", choices=OBS_WINDOWS, default="consecutive",
                        help="'consecutive' renders every game frame so the 4-frame "
                             "stack matches the training window (default)")
    parser.add_argument("--device", default="cpu",
                        help="torch device for the policy (cpu or cuda)")
    parser.add_argument("--timeout", type=float, default=240.0,
                        help="per-request harness timeout in seconds")
    parser.add_argument("--shm-prefix", default="v410eval",
                        help="shared-memory name prefix for the episodes")
    parser.add_argument("--merge-summaries", nargs="+", default=None, metavar="JSON",
                        help="merge per-arm --out JSONs into one "
                             "v410-student-eval-arms/1 payload (no engine is "
                             "started); use with --out")
    parser.add_argument("--out", required=True,
                        help="output JSON path (e.g. .../WP04/eval_smoke.json)")
    return parser


def main(argv: list[str] | None = None) -> int:
    recorded_argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(recorded_argv)

    if args.merge_summaries:
        # Merge mode never starts an engine: it reads the per-arm JSONs and writes
        # one descriptive payload.  A drift between the inputs is a refusal.
        try:
            if args.engine or args.data_dir or args.checkpoint:
                raise EvalError(
                    "--merge-summaries cannot be combined with --engine/--data-dir/"
                    "--checkpoint")
            merged = build_arms_summary(args.merge_summaries, argv=recorded_argv)
        except EvalError as exc:
            print(f"v410_student_eval: refused: {exc}", file=sys.stderr, flush=True)
            return 2
        out_path = write_json(args.out, merged)
        print(json.dumps(merged["aggregate"], indent=2, ensure_ascii=False),
              flush=True)
        print(f"wrote {out_path} (exit {merged['exit_code']})", flush=True)
        return int(merged["exit_code"])

    # Fail closed *before* any engine process exists: a confirm/corpus seed, a
    # missing checkpoint or a bad frame budget must cost nothing but the refusal.
    try:
        if int(args.max_frames) <= 0:
            raise EvalError(f"--max-frames must be >= 1, got {args.max_frames!r}")
        if int(args.stage) < 0:
            raise EvalError(f"--stage must be >= 0, got {args.stage!r}")
        seeds = parse_seeds(args.seeds)
        if not args.engine:
            raise EvalError("--engine is required (or use --merge-summaries)")
        engine = Path(args.engine)
        if not engine.is_file():
            raise EvalError(f"engine binary does not exist: {engine}")
        if not args.data_dir:
            raise EvalError("--data-dir is required (or use --merge-summaries)")
        data_dir = Path(args.data_dir)
        if not data_dir.is_dir():
            raise EvalError(f"data dir does not exist: {data_dir}")
        if not args.checkpoint:
            raise EvalError("--checkpoint is required (or use --merge-summaries)")
        checkpoint, model = load_v410_checkpoint(args.checkpoint, device=args.device)
        policy = ProbePolicy(model, device=args.device)
    except EvalError as exc:
        print(f"v410_student_eval: refused: {exc}", file=sys.stderr, flush=True)
        return 2

    engine_sha256 = sha256_file(engine)
    print(json.dumps({
        "checkpoint": checkpoint.as_json(),
        "seeds": seeds,
        "seed_policy": f"dev only {DEV_SEEDS[0]}-{DEV_SEEDS[1]}",
        "engine_sha256": engine_sha256,
        "suite": {"stage": args.stage, "difficulty": args.difficulty,
                  "max_frames": args.max_frames,
                  "stop_on_death": bool(args.stop_on_death),
                  "obs_window": args.obs_window},
        "not_a_gate": True,
        "not_a_development_score": True,
    }, ensure_ascii=False), flush=True)

    records: list[dict[str, Any]] = []
    for seed in seeds:
        shm_name = (f"{args.shm_prefix}-{os.getpid()}-{seed}-"
                    f"{int(time.time() * 1000) % 100000}")
        record = run_episode(
            engine=str(engine),
            data_dir=str(data_dir),
            checkpoint=checkpoint,
            policy=policy,
            seed=seed,
            stage=int(args.stage),
            difficulty=str(args.difficulty),
            max_frames=int(args.max_frames),
            shm_name=shm_name,
            stop_on_death=bool(args.stop_on_death),
            timeout=float(args.timeout),
            obs_window=str(args.obs_window),
        )
        records.append(record)
        print(json.dumps({key: record.get(key) for key in
                          ("arm", "seed", "frames", "steps", "deaths",
                           "stop_reason", "stage_clear", "stage_start", "stage_end",
                           "score", "wall_s", "harness_role", "error")},
                         ensure_ascii=False), flush=True)

    summary = summarise(
        records,
        checkpoint=checkpoint,
        seeds=seeds,
        engine=str(engine),
        engine_sha256=engine_sha256,
        stage=int(args.stage),
        difficulty=str(args.difficulty),
        max_frames=int(args.max_frames),
        stop_on_death=bool(args.stop_on_death),
        obs_window=str(args.obs_window),
        argv=recorded_argv,
        device=str(args.device),
    )
    failed = [record for record in records
              if record["stop_reason"] in FAILED_STOP_REASONS]
    summary["exit_code"] = (1 if failed else 0)
    out_path = write_json(args.out, summary)
    print(json.dumps(summary["aggregate"], indent=2, ensure_ascii=False), flush=True)
    print(json.dumps(summary["arm_summary"], indent=2, ensure_ascii=False), flush=True)
    print(f"wrote {out_path} (exit {summary['exit_code']})", flush=True)
    return int(summary["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
