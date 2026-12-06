#!/usr/bin/env python3
"""v6.0.0 OBS-PIPE-001 — K = 12 vs K = 48 on the **complete v4.5.0 pipeline**.

What this is
------------
The executor for `Document/Update/Alpha/v6.0.0/PREREGISTRATION_OBS_PIPE_001.md`
(FROZEN 2026-11-22).  v5.8.0 changed the observation (12 -> 48 nearest live
bullets) on a *different* pipeline (2,400 states, **no DAgger**), so its result
mixed two factors: data volume and observation.  This round puts the observation
factor back inside the **v4.5.0 pipeline**:

    R0 uniform-random behaviour -> label -> train
    R1 round-0-policy greedy rollout -> label -> train (rounds 0..1)
    R2 round-1-policy greedy rollout -> label -> train (rounds 0..2)
    4 training windows (13-16), anchor frame 8,663, H = 120, 18 candidates,
    300-decision trajectories, ~5,000 states -- exactly v4.5.0's protocol.

The **only** change is that every labelled state now stores the raw observation:
**up to 64 live bullets sorted by distance** plus state/enemies/laser and the
engine's own counts.  Both feature vectors (K = 12 -> 106 dims, K = 48 -> 322
dims) are recomputed **offline from the same stored row**, so "data" is held
frozen and the two arms differ only in the observation.

DAgger behaviour policies are the **K = 12** round-(r-1) checkpoints, exactly as
v4.5.0 (`tools/rl/v450_cf_label.py --mode collect --behavior policy`), because
the K = 12 arm is the pipeline-fidelity control of prereg §2 (P3): if its
behaviour policy came from the K = 48 arm, the control would no longer be
v4.5.0's pipeline.  The K = 48 arm trains on the *same* rows.

Modes
-----
=================================  =============================================
``--mode preflight``                pins (sha256 of every imported script),
                                    feature dims, the v4.5.0 reference recount.
``--mode selfcheck``                two hard gates:
                                    (1) **S-label** — H = 600 on the 18 candidates
                                    at frame 8,663 reproduces R24's 18
                                    ``first_death_offset`` bit for bit;
                                    (2) **K = 12 fidelity** — on >= 200 live
                                    states ``build_features_k(k=12)`` equals
                                    ``v431_arm_a.build_features`` element for
                                    element (``np.array_equal`` +
                                    ``features_sha256``), before and after the
                                    stored-observation round trip.
``--mode collect --round {0,1,2} --seed {0,1,2}``
                                    one DAgger round: for each training window a
                                    brand-new parked parent (prefix walk) and one
                                    trajectory, labelled at every decision until
                                    death or the 300-decision cap.  Behaviour:
                                    round 0 ``random.Random(seed)``; rounds 1/2
                                    the previous round's K = 12 greedy policy.
``--mode merge``                    pool the nine label files into
                                    ``labels_pipe.jsonl`` + ``labels_stats.json``.
``--mode train --k {12,48} --seed S --round R``
                                    per-candidate BCE over the labels of rounds
                                    0..R: Adam 1e-3, batch 256, 200 epochs, no
                                    early stopping, dev never read, every stored
                                    ``features_sha256`` reproduced first.
``--mode train-summary``            ``train_k12.json`` / ``train_k48.json``.
``--mode eval --k {12,48} --mode-kind {stochastic,greedy} --seed S``
                                    the frozen v4.5.0 episode
                                    (``v432_fork_arm.run_episode``) with
                                    K-parameterised features: 4 dev windows,
                                    300 episodes per (seed, window), 300-decision
                                    cap; ``stochastic`` = softmax(z/1) sample,
                                    ``greedy`` = argmax z.
``--mode eval-merge``               pool the per-seed eval files.
``--mode diagnostics``              per (seed, window) and pooled success / mean /
                                    median / distinct-value tables, K = 12 vs
                                    K = 48 side by side, and the v4.5.0 ``S``
                                    numbers next to them.  **No test, no
                                    interval, no p-value.**
``--mode audit``                    decode every ``th08.cfg`` this run created and
                                    count this run's own engine processes
                                    (AGENTS.md §9.3); never writes a shared file.
``--mode publish``                  copy the artifacts into
                                    ``Document/Update/Alpha/v6.0.0/evidence/OBSP/``
                                    and write ``manifest.json`` (sha256 of every
                                    file plus the checkpoints that stay in
                                    ``.tmp_v600_obsp/``).

Reused, never re-implemented (imported by path, sha256 pinned, mismatch = exit 2)
-------------------------------------------------------------------------------
* ``tools/rl/v450_cf_label.py`` — ``label_state`` (the labeller S-label validates),
  ``start_parent`` (HELLO + 2,165-checkpoint prefix + PARK + DEBUG),
  ``prepare_env`` (dummy audio / no display), ``prepare_data_dir``,
  ``masks_for``, ``policy_action``, ``check_engine``, ``features_sha256``;
* ``tools/rl/v432_fork_arm.py`` — ``ForkParent`` (warm RESET, SPAWN/CHILD/QUIT,
  ``walk_prefix``), ``build_private_data_dir`` (muted ``th08.cfg`` regenerated
  and inspected before every engine start), ``run_episode`` (the frozen
  evaluation episode);
* ``tools/rl/v431_arm_a.py`` — ``build_features`` (the K = 12 reference) and
  ``Policy`` (the frozen 2-layer model);
* ``tools/rl/v431_dense_driver.py`` — the recorded prefix masks/hashes;
* ``touhou_rl/v420/counterfactual._terminal_of`` — the death rule of R24/C4.

Copied, not imported (see ``V580_SOURCE`` below)
------------------------------------------------
``tools/rl/v580_obs48.py``'s observation code — ``build_features_k`` (the
K-parameterised builder whose K = 12 case is proven equal to ``build_features``),
``compact_observation`` (64-bullet raw storage), ``rebuild_hazards``,
``features_of``, ``feature_dim``, ``load_policy_k`` and ``_compare_k12_rows`` —
is a **verbatim copy** in this file, because a concurrent v5.8.0 process edited
that file mid-run (its sha256 moved) and the copy keeps this round's provenance
inside one reviewable file.  The copy is re-proved twice: the selfcheck compares
K = 12 against ``v431_arm_a.build_features`` on 240 live states, and every train
step refuses to run unless it reproduces the ``features_sha256_k12``/``_k48``
that the *original* code stored during collection.


Failure policy (fail closed)
----------------------------
* a pinned import whose sha256 moved -> exit 2, nothing runs;
* labeller selfcheck != 18/18, or K = 12 features != ``build_features`` on any
  of the >= 200 live states -> exit 2 (the round is void, S-label);
* a prefix hash mismatch, a PARK frame != the read state, a spawn/quit
  shortfall, a ``safe``/``alive_frames`` inconsistency, or a stored
  ``features_sha256`` that does not reproduce -> abort (rc 4) and the partial
  file stays ``*.partial``;
* fewer than 4,000 collected states -> rc 4 and the report says so (S-label);
* nothing is ever retried into a plausible-looking number.

Not in this file
----------------
* No statistics: counts, means, medians, rates and distinct-value counts only.
  P1/P2/P3 belong to the independent analysis pass.
* No pixel arm, no parameter search, no dev reading during collection or
  training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import pathlib
import random
import statistics
import sys
import time
from typing import Any, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v600_obsp"
PUBLISH = REPO / "Document" / "Update" / "Alpha" / "v6.0.0" / "evidence" / "OBSP"

# -- pinned imports: the whole round is void if any of these moved ------------
PINNED = {
    "tools/rl/v450_cf_label.py":
        "978c7cca4bb551509c30b1cae58967f1ceca21051bbb464b5f8c6e6744eb9420",
    "tools/rl/v432_fork_arm.py":
        "c018758b0ecdb8510067bcedb2d0dd543d0e89cf19476d560dfbd3fedb1fb10d",
    "tools/rl/v431_arm_a.py":
        "96923930fed5d1df6ea398e858aa9fb123ed39a455c3ad7e2706230432445503",
    "tools/rl/v431_dense_driver.py":
        "1079d93a46ed77c72c9d684112da9ed8d6810797f8e16fc9e789c2fed3fb4f25",
}

# -- provenance of the K-parameterised observation ---------------------------
# `tools/rl/v580_obs48.py` was being edited by a concurrent v5.8.0 process while
# this round ran, so it is **not** used as an import: its observation code
# (`build_features_k`, `compact_observation`, `rebuild_hazards`, `features_of`,
# `feature_dim`, `load_policy_k`, the four cursor classes and
# `_compare_k12_rows`) is copied below **verbatim** from the version read at the
# start of this run (sha256 56a1c696e73a2815ebf7a6ba3da4009118c3e247963b475ce5fc86773391fd0a).
# The copy is not trusted on faith: `--mode selfcheck` proves K = 12 equals
# `v431_arm_a.build_features` on 240 live states, and `--mode train` refuses to
# train unless every stored `features_sha256_k12`/`_k48` (all computed by the
# original code during collection) is reproduced from the stored observation.
V580_SOURCE = {
    "path": "tools/rl/v580_obs48.py",
    "sha256_read_at_start":
        "56a1c696e73a2815ebf7a6ba3da4009118c3e247963b475ce5fc86773391fd0a",
    "sha256_after_concurrent_edit":
        "ab45f82162d84d8cede75c860134792e1f8f092779dbe70fc9d7db841fa50507",
    "why_not_imported": ("the file changed under this run (a concurrent v5.8.0 "
                         "process); its observation functions are byte-identical "
                         "in both versions, and the copy is re-proved by the "
                         "selfcheck gate and by every train step's hash check"),
    "what_changed_upstream": "9 lines after mode_publish (not the observation)",
}


SCHEMA_LABEL = "v600-obsp-label/1"
SCHEMA_SELFCHECK = "v600-obsp-selfcheck/1"
SCHEMA_COLLECT = "v600-obsp-collect/1"
SCHEMA_MERGE = "v600-obsp-merge/1"
SCHEMA_LABEL_STATS = "v600-obsp-label-stats/1"
SCHEMA_TRAIN = "v600-obsp-train/1"
SCHEMA_TRAIN_SUMMARY = "v600-obsp-train-summary/1"
SCHEMA_EVAL = "v600-obsp-eval/1"
SCHEMA_EVAL_SUMMARY = "v600-obsp-eval-summary/1"
SCHEMA_EVAL_MERGE = "v600-obsp-eval-merge/1"
SCHEMA_DIAG = "v600-obsp-diagnostics/1"
SCHEMA_AUDIT = "v600-obsp-audio-audit/1"
SCHEMA_MANIFEST = "v600-obsp-manifest/1"
SCHEMA_PREFLIGHT = "v600-obsp-preflight/1"
PRODUCER = "tools/rl/v600_obs_pipe.py (live engine, HarnessClient role=shadow)"
PREREG = "Document/Update/Alpha/v6.0.0/PREREGISTRATION_OBS_PIPE_001.md"

ENGINE_DEFAULT = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
DATA_SOURCE_DEFAULT = "/root/v400-data/game"

# -- frozen geometry (unchanged from v4.5.0) --------------------------------
PREFIX_FRAMES = 8663            # engine frame the parent PARKs at
CHECKPOINTS_IN_PREFIX = 2165    # recorded hashes checked by every prefix walk
R24_SEED = 12                   # the fidelity/selfcheck window
R24_OFFSETS: tuple[int, ...] = (
    195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520,
    391, 304,
)
R24_SOURCE = "Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json"

# -- frozen split ------------------------------------------------------------
TRAIN_WINDOWS: tuple[int, ...] = (13, 14, 15, 16)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)

# -- frozen design (prereg §1) ----------------------------------------------
N_CAND = 18
DECISION_FRAMES = 2
DECISIONS = 300                 # trajectory / evaluation cap
H_DEFAULT = 120                 # every collect label (20 decisions)
H_SELFCHECK = 600               # the R24 comparison only
TRAIN_SEEDS: tuple[int, ...] = (0, 1, 2)
ROUNDS: tuple[int, ...] = (0, 1, 2)
LR = 1e-3
BATCH = 256
EPOCHS = 200
HIDDEN = 64
TEMPERATURE = 1.0               # stochastic evaluation only
K_SWEEP: tuple[int, ...] = (12, 48)
K_REFERENCE = 12                # the v4.3.1/v4.5.0 frozen observation
K_TREATMENT = 48                # this round's single factor
M_ENEMIES = 4
PLAY_W = 384.0
PLAY_H = 448.0
MAX_BULLETS_STORED = 64         # prereg §1: raw list kept, 64 deep
EQUIV_ROWS_MIN = 200            # the K = 12 equality proof's minimum sample
MIN_STATES = 4000               # prereg §2.1 S-label: below this the round is void
STATE_KEYS = ("frame", "player_x", "player_y", "player_power", "lives_remaining",
              "bombs_remaining", "graze", "deaths", "stage", "score")

# -- the v4.5.0 `S` reference this round is compared to (no test, just numbers)
V450_EVIDENCE = REPO / "Document" / "Update" / "Alpha" / "v4.5.0" / "evidence" / "CF"
V450_TMP = REPO / ".tmp_v450_cf"
V450_S_REFERENCE = {
    "arm": "v4.5.0 `S` (counterfactual labels, 3-round DAgger, H = 120, "
           "300-decision coverage)",
    "states": 5166,
    "stochastic": {"episodes": 3600, "survived": 484, "success_rate": 0.134444},
    "greedy": {"episodes": 3600, "survived": 900, "success_rate": 0.25,
               "success_cells": 3, "cells": 12},
    "source": "Document/Update/Alpha/v4.5.0/evidence/CF/"
              "eval_{stochastic,greedy}_summary.json",
}

_LOG_FH: Any = None


# --------------------------------------------------------------------------- #
# errors / logging / small helpers
# --------------------------------------------------------------------------- #
class PipeError(RuntimeError):
    """The run cannot continue as specified."""


def log(message: str) -> None:
    line = f"[v600] {message}"
    print(line, flush=True)
    if _LOG_FH is not None:
        _LOG_FH.write(line + "\n")
        _LOG_FH.flush()


def sha256_file(path: pathlib.Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_module(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise PipeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_M450: Any = None
_M432: Any = None
_ARM: Any = None


def v450():
    """``tools/rl/v450_cf_label.py`` — imported, pinned, never modified."""

    global _M450
    if _M450 is None:
        _M450 = load_module("v450_cf_label", REPO / "tools" / "rl" / "v450_cf_label.py")
        _M450._LOG_FH = _LOG_FH
        _M450.m432()._LOG_FH = _LOG_FH
    return _M450


def m432():
    global _M432
    if _M432 is None:
        _M432 = load_module("v432_fork_arm", REPO / "tools" / "rl" / "v432_fork_arm.py")
        _M432._LOG_FH = _LOG_FH
    return _M432


def arm_a():
    """``tools/rl/v431_arm_a.py`` — the frozen K = 12 observation and model."""

    global _ARM
    if _ARM is None:
        _ARM = load_module("v431_arm_a", REPO / "tools" / "rl" / "v431_arm_a.py")
    return _ARM


def check_pins() -> dict[str, Any]:
    """Every imported file must still hash to the pinned value (fail closed)."""

    out: dict[str, Any] = {"pinned": {}, "all_match": True}
    for rel, expected in PINNED.items():
        path = REPO / rel
        got = sha256_file(path) if path.is_file() else None
        out["pinned"][rel] = {"sha256": got, "expected": expected,
                              "match": got == expected}
        if got != expected:
            out["all_match"] = False
    if not out["all_match"]:
        raise PipeError("a pinned import changed; refusing to run: "
                        + json.dumps(out["pinned"], ensure_ascii=False)[:1200])
    return out


def pin_status() -> dict[str, Any]:
    """Record, do not refuse: used only by ``--mode publish``/``--mode audit``.

    Publishing bytes and decoding a cfg compute nothing, so an import that a
    concurrent agent edited **after** this round's production steps must be
    reported, not turned into an unpublished result.  Every mode that computes a
    datum (selfcheck/collect/train/eval/merge/diagnostics/preflight) still calls
    :func:`check_pins` and refuses.
    """

    out: dict[str, Any] = {"pinned": {}, "all_match": True,
                           "checked_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                           "refusing": False}
    for rel, expected in PINNED.items():
        path = REPO / rel
        got = sha256_file(path) if path.is_file() else None
        out["pinned"][rel] = {"sha256": got, "expected": expected,
                              "match": got == expected}
        if got != expected:
            out["all_match"] = False
    out["note"] = (
        "pins recorded, not enforced, in publish/audit: this mode copies bytes or "
        "decodes a cfg.  The production steps (selfcheck/collect/train/eval) each "
        "called check_pins() at their own start and stored the verified hashes in "
        "their own report; see preflight.json, collect_seed*_round*.json and "
        "eval_k*_seed*.summary.json.")
    return out



def write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n",
                    encoding="utf-8")


def write_jsonl_line(handle: Any, record: dict[str, Any]) -> None:
    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    handle.flush()


def quantiles(values: Sequence[float]) -> dict[str, Any]:
    if not values:
        return {"n": 0, "mean": None, "median": None, "min": None, "max": None}
    data = sorted(float(v) for v in values)
    return {"n": len(data), "mean": round(statistics.fmean(data), 4),
            "median": round(statistics.median(data), 4),
            "min": round(data[0], 4), "max": round(data[-1], 4)}


def histogram(values: Sequence[int], edges: Sequence[int]) -> dict[str, int]:
    """Counts per bucket, ``edges`` being the exclusive upper bounds."""

    out: dict[str, int] = {}
    for edge in edges:
        out[f"<{int(edge)}"] = sum(1 for v in values if int(v) < int(edge))
    out[f">={int(edges[-1])}"] = sum(1 for v in values if int(v) >= int(edges[-1]))
    return out


def read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def read_json(path: pathlib.Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def features_sha256(feats: Any) -> str:
    import numpy as np

    array = np.asarray(feats, dtype=np.float32)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


# --------------------------------------------------------------------------- #
# the observation: K-parameterised, provably identical to v431 at K = 12
# --------------------------------------------------------------------------- #
# Verbatim copy of `tools/rl/v580_obs48.py` (see V580_SOURCE above for the
# sha256 of the version read at the start of this run and the reason it is a
# copy rather than an import).
class _Bullet:
    __slots__ = ("position", "velocity", "half_width", "lethal")

    def __init__(self, position, velocity, half_width, lethal) -> None:
        self.position = position
        self.velocity = velocity
        self.half_width = half_width
        self.lethal = lethal


class _Enemy:
    __slots__ = ("position", "lethal_half_extent", "life", "has_collision")

    def __init__(self, position, lethal_half_extent, life) -> None:
        self.position = position
        self.lethal_half_extent = lethal_half_extent
        self.life = life
        self.has_collision = True


class _Laser:
    __slots__ = ("position", "current_width", "in_use", "damageable")

    def __init__(self, position, current_width, damageable) -> None:
        self.position = position
        self.current_width = current_width
        self.in_use = 1
        self.damageable = damageable


class _Hazards:
    __slots__ = ("frame", "bullet_count", "laser_count", "enemy_count",
                 "bullets", "lasers", "enemies")

    def __init__(self, frame, bullet_count, laser_count, enemy_count,
                 bullets, lasers, enemies) -> None:
        self.frame = frame
        self.bullet_count = bullet_count
        self.laser_count = laser_count
        self.enemy_count = enemy_count
        self.bullets = bullets
        self.lasers = lasers
        self.enemies = enemies


def feature_dim(k: int) -> int:
    """``10`` player/global + ``6 * K`` bullets + ``5 * 4`` enemies + ``4`` laser."""

    return 10 + 6 * int(k) + 5 * M_ENEMIES + 4


def build_features_k(*, state: dict[str, Any], hazards: Any, decision_index: int,
                     k: int) -> tuple[Any, dict[str, Any]]:
    """The frozen ``v431_arm_a.build_features`` body with ``K_BULLETS`` -> ``k``.

    Element-for-element equal to ``v431_arm_a.build_features`` when ``k == 12``;
    ``--mode selfcheck`` proves it on >= 200 live states with ``np.array_equal``
    and ``features_sha256``.  Pure: no engine, no side effects.
    """

    import numpy as np

    px = float(state.get("player_x") or 0.0)
    py = float(state.get("player_y") or 0.0)
    feats: list[float] = [
        px / PLAY_W,
        py / PLAY_H,
        (float(state.get("player_power") or 0.0) - 64.0) / 64.0,
        float(state.get("lives_remaining") or 0.0) / 8.0,
        float(state.get("bombs_remaining") or 0.0) / 8.0,
        min(float(state.get("graze") or 0), 2000.0) / 2000.0,
        float(hazards.bullet_count) / 300.0,
        float(hazards.laser_count) / 10.0,
        float(hazards.enemy_count) / 20.0,
        decision_index / 300.0,
    ]

    def rel(pos: tuple[float, ...]) -> tuple[float, float]:
        return (float(pos[0]) - px) / PLAY_W, (float(pos[1]) - py) / PLAY_H

    live = [b for b in hazards.bullets if b.lethal]
    live.sort(key=lambda b: (float(b.position[0]) - px) ** 2
              + (float(b.position[1]) - py) ** 2)
    detail: dict[str, Any] = {"live_bullets": len(live), "used_bullets": 0,
                              "used_enemies": 0}
    for b in live[:int(k)]:
        dx, dy = rel(b.position)
        vx = float(b.velocity[0]) / 10.0
        vy = float(b.velocity[1]) / 10.0
        hw = (b.half_width or 0.0) / 16.0
        # closing speed toward the player, in playfield-normalised units per frame
        dist = max(math.hypot(dx, dy), 1e-6)
        closing = -(dx * vx + dy * vy) / dist
        feats.extend([dx, dy, vx, vy, hw, max(-4.0, min(4.0, closing))])
        detail["used_bullets"] += 1
    for _ in range(int(k) - detail["used_bullets"]):
        feats.extend([0.0] * 6)

    ents = [e for e in hazards.enemies if e.has_collision]
    ents.sort(key=lambda e: (float(e.position[0]) - px) ** 2
              + (float(e.position[1]) - py) ** 2)
    for e in ents[:M_ENEMIES]:
        dx, dy = rel(e.position)
        half = e.lethal_half_extent or (0.0, 0.0)
        feats.extend([dx, dy, half[0] / PLAY_W, half[1] / PLAY_H,
                      min(float(e.life), 5000.0) / 5000.0])
        detail["used_enemies"] += 1
    for _ in range(M_ENEMIES - detail["used_enemies"]):
        feats.extend([0.0] * 5)

    lasers = [lz for lz in hazards.lasers if getattr(lz, "in_use", False)]
    if lasers:
        lz = min(lasers, key=lambda l: (float(l.position[0]) - px) ** 2
                 + (float(l.position[1]) - py) ** 2)
        dx, dy = rel(lz.position)
        feats.extend([dx, dy, float(lz.current_width) / 64.0,
                      1.0 if getattr(lz, "damageable", False) else 0.0])
    else:
        feats.extend([0.0, 0.0, 0.0, 0.0])

    return np.asarray(feats, dtype=np.float32), detail


def compact_observation(state: dict[str, Any], hazards: Any, *,
                        max_bullets: int = MAX_BULLETS_STORED) -> dict[str, Any]:
    """The raw observation every downstream K is recomputed from.

    Unlike v4.5.0's ``compact_observation`` (12 bullets, lossless only for the
    frozen 106-dim vector) this keeps **up to 64 live bullets sorted by distance**
    and the engine's own ``bullet_count``/``laser_count``/``enemy_count``, so a
    K = 48 vector is reproducible from the stored row, not just a K = 12 one.
    Storing the *sorted* prefix is lossless for both builders because each of them
    re-sorts with the same stable distance key.
    """

    px = float(state.get("player_x") or 0.0)
    py = float(state.get("player_y") or 0.0)

    def dist(pos: Sequence[float]) -> float:
        return (float(pos[0]) - px) ** 2 + (float(pos[1]) - py) ** 2

    live = [b for b in hazards.bullets if b.lethal]
    live.sort(key=lambda b: dist(b.position))
    stored = live[:int(max_bullets)]
    bullets = [[float(b.position[0]), float(b.position[1]),
                float(b.velocity[0]), float(b.velocity[1]),
                float(b.half_width or 0.0)] for b in stored]

    ents = [e for e in hazards.enemies if e.has_collision]
    ents.sort(key=lambda e: dist(e.position))
    enemies = []
    for e in ents[:M_ENEMIES]:
        half = e.lethal_half_extent or (0.0, 0.0)
        enemies.append([float(e.position[0]), float(e.position[1]),
                        float(half[0]), float(half[1]), int(e.life)])

    lasers = [lz for lz in hazards.lasers if getattr(lz, "in_use", False)]
    laser = None
    if lasers:
        near = min(lasers, key=lambda lz: dist(lz.position))
        laser = [float(near.position[0]), float(near.position[1]),
                 float(near.current_width),
                 1 if getattr(near, "damageable", False) else 0]

    return {
        "state": {key: state.get(key) for key in STATE_KEYS},
        "hazards": {
            "frame": int(getattr(hazards, "frame", 0) or 0),
            "bullet_count": int(hazards.bullet_count),
            "laser_count": int(hazards.laser_count),
            "enemy_count": int(hazards.enemy_count),
            "bullets": bullets, "enemies": enemies, "laser": laser},
        "selection": {
            "max_bullets_stored": int(max_bullets),
            "bullets_rows_received": len(hazards.bullets),
            "live_bullets_available": len(live),
            "bullets_stored": len(bullets),
            "enemies_stored": len(enemies),
            "laser_stored": 0 if laser is None else 1,
        },
    }


def rebuild_hazards(obs: dict[str, Any]) -> Any:
    """Inverse of :func:`compact_observation` (counts come from the row, not len())."""

    hz = obs["hazards"]
    bullets = tuple(_Bullet((float(x), float(y), 0.0),
                            (float(vx), float(vy)), float(hw), True)
                    for x, y, vx, vy, hw in hz["bullets"])
    enemies = tuple(_Enemy((float(x), float(y), 0.0), (float(hx), float(hy)),
                           int(life))
                    for x, y, hx, hy, life in hz["enemies"])
    lasers: tuple[Any, ...] = ()
    if hz["laser"] is not None:
        x, y, width, damageable = hz["laser"]
        lasers = (_Laser((float(x), float(y), 0.0), float(width), int(damageable)),)
    return _Hazards(hz.get("frame", 0), int(hz["bullet_count"]),
                    int(hz["laser_count"]), int(hz["enemy_count"]),
                    bullets, lasers, enemies)


def features_of(obs: dict[str, Any], decision: int, k: int) -> Any:
    """``build_features_k`` on a stored observation (the train-time recompute)."""

    feats, _detail = build_features_k(
        state=obs["state"], hazards=rebuild_hazards(obs),
        decision_index=int(decision), k=int(k))
    return feats


def load_policy_k(ckpt: pathlib.Path, *, k: int, seed: int) -> Any:
    import torch

    path = pathlib.Path(ckpt)
    if not path.is_file():
        raise PipeError(f"policy checkpoint not found: {path}")
    torch.manual_seed(int(seed))
    policy = arm_a().Policy(feature_dim(k), HIDDEN)
    policy.load_state_dict(torch.load(str(path), map_location="cpu",
                                      weights_only=True))
    policy.eval()
    return policy


def policy_action(policy: Any, feats: Any, kind: str, generator: Any = None) -> int:
    return int(v450().policy_action(policy, feats, kind, generator))


def compare_k12_rows(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Recompute both sides from the stored rows; every one must be bit-identical."""

    import numpy as np

    arm = arm_a()
    equal = 0
    k48_roundtrip = 0
    k12_length_ok = 0
    k48_length_ok = 0
    first_bad: dict[str, Any] | None = None
    for index, row in enumerate(rows):
        obs = row["obs"]
        k12 = features_of(obs, int(row["decision"]), K_REFERENCE)
        k48 = features_of(obs, int(row["decision"]), K_TREATMENT)
        sha12 = features_sha256(k12)
        sha48 = features_sha256(k48)
        same = sha12 == row["features_sha256_k12_ref"]
        equal += int(same)
        k12_length_ok += int(k12.shape[0] == int(arm.feature_dim()))
        k48_roundtrip += int(sha48 == row["features_sha256_k48"])
        k48_length_ok += int(k48.shape[0] == feature_dim(K_TREATMENT))
        if not same and first_bad is None:
            first_bad = {"row": index, "window": row.get("window"),
                         "decision": row.get("decision"),
                         "sha_k12_from_stored": sha12,
                         "sha_k12_reference": row["features_sha256_k12_ref"]}
    checks = {"rows": len(rows), "k12_bit_equal": equal,
              "k12_bit_equal_fraction": round(equal / len(rows), 6) if rows else None,
              "k12_rows_with_106_dims": k12_length_ok,
              "k48_roundtrip_equal": k48_roundtrip,
              "k48_rows_with_322_dims": k48_length_ok,
              "first_mismatch": first_bad}
    checks["all_pass"] = bool(rows and equal == len(rows)
                              and k48_roundtrip == len(rows)
                              and k12_length_ok == len(rows)
                              and k48_length_ok == len(rows))
    return checks



# --------------------------------------------------------------------------- #
# paths
# --------------------------------------------------------------------------- #
def labels_seed_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return root / "labels" / f"seed{int(seed)}" / f"labels_round{int(rnd)}.jsonl"


def pooled_labels_path(root: pathlib.Path) -> pathlib.Path:
    return root / "labels_pipe.jsonl"


def collect_summary_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return root / "collect" / f"seed{int(seed)}" / f"round{int(rnd)}.json"


def ckpt_path(root: pathlib.Path, k: int, seed: int, rnd: int) -> pathlib.Path:
    return root / "ckpt" / f"k{int(k)}" / f"seed{int(seed)}" / f"round{int(rnd)}.pt"


def train_report_path(root: pathlib.Path, k: int, seed: int,
                      rnd: int) -> pathlib.Path:
    return root / "train" / f"k{int(k)}" / f"seed{int(seed)}" / f"round{int(rnd)}.json"


def train_summary_path(root: pathlib.Path, k: int) -> pathlib.Path:
    return root / f"train_k{int(k)}.json"


def eval_path(root: pathlib.Path, k: int, kind: str, seed: int) -> pathlib.Path:
    return root / "eval" / f"eval_k{int(k)}_{kind}_seed{int(seed)}.jsonl"


def pooled_eval_path(root: pathlib.Path, k: int, kind: str) -> pathlib.Path:
    return root / f"eval_k{int(k)}_{kind}.jsonl"


# --------------------------------------------------------------------------- #
# mode: preflight (pins + dims + the v4.5.0 reference recount; no engine)
# --------------------------------------------------------------------------- #
def mode_preflight(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    rec: dict[str, Any] = {
        "schema": SCHEMA_PREFLIGHT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "pins": check_pins(),
        "launch_env": v450().prepare_env(),
        "feature_dims": {str(k): int(feature_dim(k)) for k in K_SWEEP},
        "reference_dim_v431": int(arm_a().feature_dim()),
        "dim_checks": {"k12_equals_v431": int(feature_dim(12))
                       == int(arm_a().feature_dim()),
                       "k48_is_322": int(feature_dim(48)) == 322},
        "frozen": {
            "TRAIN_WINDOWS": list(TRAIN_WINDOWS),
            "DEV_WINDOWS": list(DEV_WINDOWS),
            "rounds": list(ROUNDS), "train_seeds": list(TRAIN_SEEDS),
            "H_default": H_DEFAULT, "H_selfcheck": H_SELFCHECK,
            "decisions": DECISIONS, "decision_frames": DECISION_FRAMES,
            "lr": LR, "batch": BATCH, "epochs": EPOCHS, "hidden": HIDDEN,
            "temperature": TEMPERATURE,
            "max_bullets_stored": MAX_BULLETS_STORED,
            "n_candidates": N_CAND,
        },
        "v450_S_reference": dict(V450_S_REFERENCE),
        "v450_reference_recount": {},
        "daggers_behaviour_policy": ("rounds 1/2 roll out the previous round's "
                                     "K=12 greedy checkpoint (v4.5.0 protocol); "
                                     "K=48 trains on the same rows"),
        "engine": {"path": args.engine},
    }
    for kind in ("stochastic", "greedy"):
        path = V450_EVIDENCE / f"eval_{kind}_summary.json"
        if path.is_file():
            summary = read_json(path)
            rec["v450_reference_recount"][kind] = {
                "path": str(path), "sha256": sha256_file(path),
                "pooled": summary.get("pooled"),
                "per_seed": {seed: {key: value[key] for key in (
                    "episodes_total", "survived_total", "pooled_success_rate")}
                    for seed, value in (summary.get("seeds") or {}).items()},
            }
    rec["all_pass"] = bool(rec["pins"]["all_match"]
                           and all(rec["dim_checks"].values()))
    write_json(pathlib.Path(args.out) if args.out else root / "preflight.json", rec)
    log(f"preflight: pins={rec['pins']['all_match']} dims={rec['dim_checks']} "
        f"-> {args.out or (root / 'preflight.json')}")
    return 0 if rec["all_pass"] else 2


# --------------------------------------------------------------------------- #
# mode: selfcheck (S-label gate + K = 12 equality gate)
# --------------------------------------------------------------------------- #
def mode_selfcheck(args: argparse.Namespace) -> int:
    """Gate 1: R24's 18 offsets at H = 600.  Gate 2: K = 12 == v431.build_features."""

    import numpy as np

    v = v450()
    arm = arm_a()
    out_path = pathlib.Path(args.out) if args.out else WORK / "labeller_selfcheck.json"
    tag = args.tag or f"v600-selfcheck-{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    rows_out = (pathlib.Path(args.raw_out) if args.raw_out
                else pathlib.Path(args.work_dir) / "selfcheck" / "equiv_rows.jsonl")
    rows_out.parent.mkdir(parents=True, exist_ok=True)
    target_rows = max(int(args.equiv_rows), EQUIV_ROWS_MIN)
    engine = v.check_engine(args.engine)
    data_dir, data_info = v.prepare_data_dir(data_root, R24_SEED, args.data_source)
    log(f"selfcheck: data dir {data_dir} cfg muted="
        f"{data_info['cfg']['muted_four_zero']}")

    rec: dict[str, Any] = {
        "schema": SCHEMA_SELFCHECK, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": PREREG + " §2.1 (S-label) and §1 (K = 12 fidelity)",
        "requirement": {
            "S-label": ("H = 600 on the 18 candidates at frame 8,663 must reproduce "
                        "R24's first_death_offset bit for bit"),
            "K12-fidelity": (f"on >= {EQUIV_ROWS_MIN} live states, build_features_k(k=12) "
                             f"must equal tools/rl/v431_arm_a.build_features element "
                             f"for element (np.array_equal + features_sha256), before "
                             f"and after the stored-observation round trip"),
        },
        "pins": check_pins(), "engine": engine,
        "data": data_info, "launch_env": v.prepare_env(),
        "window": R24_SEED, "park_frame_expected": PREFIX_FRAMES,
        "H": H_SELFCHECK, "reference": list(R24_OFFSETS),
        "reference_source": R24_SOURCE,
        "feature_dim": {str(K_REFERENCE): int(arm.feature_dim()),
                        str(K_TREATMENT): feature_dim(K_TREATMENT)},
        "rows": [], "matched": 0,
        "k12_equivalence": {"rows": 0, "all_pass": False},
        "all_pass": False, "error": None, "wall_s": None,
    }
    started = time.perf_counter()
    parent = None
    equiv_handle = None
    try:
        parent, gate = v.start_parent(slot=0, window=R24_SEED, engine=args.engine,
                                      data_dir=data_dir, log_dir=run_dir)
        rec["gate"] = gate
        state, state_reply = parent.state()
        rec["parent_state"] = state
        rec["parent_state_reply"] = state_reply
        if int(state["frame"]) != PREFIX_FRAMES:
            raise PipeError(f"parked parent reports frame {state['frame']}, "
                            f"expected {PREFIX_FRAMES}")

        # ---- gate 1: the labeller, H = 600 --------------------------------
        block, children = v.label_state(parent, state=state, horizon=H_SELFCHECK,
                                        park_reply=gate["park_reply"])
        rec["block"] = {key: block[key] for key in (
            "park_reply", "frame", "horizon", "child_replies_digest",
            "child_reply_lines", "safe", "alive_frames", "label_wall_s",
            "max_concurrent_children", "child_slots_used", "child_slots_cap")}
        rows = []
        for row in children:
            offset = row["alive_frames"] if row["safe"] == 0 else None
            rows.append({
                "cand": row["cand"], "mask": row["mask"], "handle": row["handle"],
                "first_death_offset": offset, "r24_offset": R24_OFFSETS[row["cand"]],
                "match": offset == R24_OFFSETS[row["cand"]],
                "alive_frames": row["alive_frames"], "safe": row["safe"],
                "frames_executed": row["frames_executed"],
                "terminal": row["terminal"], "baseline_frame": row["baseline_frame"],
                "baseline_state_equal_parent": row["baseline_state_equal_parent"],
                "spawn_reply": row["spawn_reply"], "quit_reply": row["quit_reply"],
                "error": row["error"], "wall_s": row["wall_s"]})
        rec["rows"] = rows
        rec["children_block"] = block["children"]
        rec["matched"] = sum(1 for row in rows if row["match"])
        rec["labeller_all_pass"] = bool(rec["matched"] == N_CAND
                                        and all(row["error"] is None
                                                for row in children))
        for row in rows:
            log(f"  selfcheck cand {row['cand']:2d}: offset="
                f"{row['first_death_offset']} r24={row['r24_offset']} "
                f"match={row['match']}")
        if not rec["labeller_all_pass"]:
            raise PipeError(f"S-label failed: {rec['matched']}/{N_CAND} offsets match")

        # ---- gate 2: K = 12 == v431.build_features on live states ---------
        from touhou_rl.v400.gym import protocol as P
        from touhou_rl.v420 import contracts as C
        from touhou_rl.v420 import counterfactual as cf

        masks, hashes, mask_meta = v.masks_for(R24_SEED)
        rec["equivalence"] = {
            "window": R24_SEED, "target_rows": target_rows,
            "masks": mask_meta, "rows_path": str(rows_out),
            "live_compare": {"rows": 0, "array_equal": 0, "sha_equal": 0,
                             "shape_ok": 0, "first_mismatch": None},
            "stored": [], "episodes": 0, "deaths": 0,
        }
        equiv_handle = rows_out.open("w", encoding="utf-8")
        rng = random.Random(int(args.seed))
        n_rows = 0
        episode = 0
        live = rec["equivalence"]["live_compare"]
        max_episodes = int(args.equiv_episodes)
        while n_rows < target_rows and episode < max_episodes:
            if episode > 0:
                prefix = parent.walk_prefix(masks, hashes, R24_SEED)
                rec["equivalence"].setdefault("walks", []).append(
                    {key: prefix[key] for key in (
                        "hash_checks", "hash_mismatches", "final_frame", "wall_s")})
                state, _reply = parent.state()
            episode += 1
            rec["equivalence"]["episodes"] = episode
            deaths0 = float(state["deaths"] or 0.0)
            stage0 = int(state["stage"] or 0)
            ended = False
            for decision in range(DECISIONS):
                if n_rows >= target_rows:
                    break
                hazards = P.parse_hazards_reply(parent.ask("HAZARDS"))
                ref, _detail = arm.build_features(state=state, hazards=hazards,
                                                  decision_index=decision)
                mine, _detail2 = build_features_k(state=state, hazards=hazards,
                                                  decision_index=decision,
                                                  k=K_REFERENCE)
                shape_ok = tuple(ref.shape) == tuple(mine.shape) == (arm.feature_dim(),)
                same = bool(np.array_equal(ref, mine))
                sha_ref = features_sha256(ref)
                sha_mine = features_sha256(mine)
                obs = compact_observation(state, hazards)
                k48_live, _ = build_features_k(state=state, hazards=hazards,
                                               decision_index=decision,
                                               k=K_TREATMENT)
                row = {
                    "schema": "v600-obsp-selfcheck-row/1",
                    "window": R24_SEED, "episode": episode - 1,
                    "decision": int(decision),
                    "frame": int(state["frame"]),
                    "features_sha256_k12_ref": sha_ref,
                    "features_sha256_k12": sha_mine,
                    "features_sha256_k48": features_sha256(k48_live),
                    "array_equal": same, "shape_ok": bool(shape_ok),
                    "bullets_stored": int(obs["selection"]["bullets_stored"]),
                    "obs": obs,
                }
                write_jsonl_line(equiv_handle, row)
                live["rows"] += 1
                live["array_equal"] += int(same)
                live["sha_equal"] += int(sha_ref == sha_mine)
                live["shape_ok"] += int(shape_ok)
                if not (same and sha_ref == sha_mine) and live["first_mismatch"] is None:
                    live["first_mismatch"] = {
                        "row": live["rows"] - 1, "decision": int(decision),
                        "frame": int(state["frame"]),
                        "array_equal": same, "shape_ok": bool(shape_ok),
                        "sha_ref": sha_ref, "sha_mine": sha_mine}
                n_rows += 1
                action = int(rng.randrange(N_CAND))
                mask = int(C.cand_to_mask(action))
                for _frame in range(DECISION_FRAMES):
                    step = parent.step(mask)
                    reading, _reply = parent.state()
                    term = cf._terminal_of(
                        reading, deaths_start=deaths0, stage0=stage0,
                        hash_hex=(step["hash"] or ""),
                        frame=int(reading["frame"]), exited=step["exited"],
                        game_over=step["game_over"])
                    state = reading
                    if term is not None:
                        ended = True
                        break
                if ended:
                    rec["equivalence"]["deaths"] += 1
                    break
            if (n_rows % 50) == 0 and n_rows:
                log(f"  equivalence: {n_rows}/{target_rows} rows compared, "
                    f"live array_equal={live['array_equal']}")
        equiv_handle.close()
        equiv_handle = None
        if n_rows < target_rows:
            raise PipeError(f"only {n_rows} of {target_rows} equivalence rows could be "
                            f"collected in {episode} episodes; the K = 12 proof "
                            f"needs >= {EQUIV_ROWS_MIN}")
        rec["equivalence"]["rows"] = n_rows
        rec["equivalence"]["rows_sha256"] = sha256_file(rows_out)
        rec["equivalence"]["rows_bytes"] = rows_out.stat().st_size
        rec["equivalence"]["live_all_pass"] = bool(
            live["rows"] == n_rows and live["array_equal"] == n_rows
            and live["sha_equal"] == n_rows and live["shape_ok"] == n_rows)
        stored_rows = read_jsonl(rows_out)
        stored = compare_k12_rows(stored_rows)
        rec["equivalence"]["stored"] = stored
        rec["equivalence"]["all_pass"] = bool(rec["equivalence"]["live_all_pass"]
                                             and stored["all_pass"])
        rec["k12_equivalence"] = {
            "rows": n_rows, "live_array_equal": live["array_equal"],
            "live_sha_equal": live["sha_equal"],
            "stored_bit_equal": stored["k12_bit_equal"],
            "stored_k48_roundtrip": stored["k48_roundtrip_equal"],
            "reference": "tools/rl/v431_arm_a.py::build_features",
            "feature_dim_k12": int(arm.feature_dim()),
            "feature_dim_k48": feature_dim(K_TREATMENT),
            "rows_path": str(rows_out),
            "rows_sha256": rec["equivalence"]["rows_sha256"],
            "all_pass": bool(rec["equivalence"]["all_pass"]),
        }
        log(f"  K=12 equivalence: {live['array_equal']}/{n_rows} live array_equal, "
            f"{stored['k12_bit_equal']}/{n_rows} stored-roundtrip bit equal, "
            f"k48 roundtrip {stored['k48_roundtrip_equal']}/{n_rows}")
        rec["all_pass"] = bool(rec["labeller_all_pass"]
                               and rec["k12_equivalence"]["all_pass"])
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["all_pass"] = False
    finally:
        if equiv_handle is not None:
            equiv_handle.close()
        if parent is not None:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
    rec["verdict"] = (
        f"PASS: labeller {rec['matched']}/{N_CAND} at H={H_SELFCHECK} and K=12 == "
        f"build_features on {rec.get('k12_equivalence', {}).get('rows')} rows"
        if rec["all_pass"] else
        f"FAIL: labeller {rec['matched']}/{N_CAND}; k12_equivalence="
        f"{json.dumps(rec.get('k12_equivalence', {}), ensure_ascii=False)[:400]}; "
        f"{rec['error'] or 'mismatch'}")
    write_json(out_path, rec)
    log(f"selfcheck matched={rec['matched']}/{N_CAND} all_pass={rec['all_pass']} "
        f"-> {out_path} ({rec['wall_s']}s)")
    log(rec["verdict"])
    return 0 if rec["all_pass"] else 2


# --------------------------------------------------------------------------- #
# mode: collect (one DAgger round: 1 trajectory per training window)
# --------------------------------------------------------------------------- #
def mode_collect(args: argparse.Namespace) -> int:
    """v4.5.0's collect: 4 windows, one trajectory each, labels at H = 120.

    Round 0 rolls out ``random.Random(seed)``; rounds 1/2 roll out the previous
    round's **K = 12** greedy checkpoint (the v4.5.0 behaviour policy).  Every
    labelled row now also stores the raw observation (up to 64 live bullets),
    from which K = 12 and K = 48 vectors are recomputed offline.
    """

    v = v450()
    from touhou_rl.v400.gym import protocol as P
    from touhou_rl.v420 import contracts as C
    from touhou_rl.v420 import counterfactual as cf

    rnd = int(args.round)
    seed = int(args.seed)
    horizon = int(args.horizon)
    if rnd not in ROUNDS:
        raise PipeError(f"--round must be one of {ROUNDS}, got {rnd}")
    if seed not in TRAIN_SEEDS:
        raise PipeError(f"--seed must be one of {TRAIN_SEEDS}, got {seed}")
    if horizon != H_DEFAULT:
        raise PipeError(f"prereg §1 fixes H = {H_DEFAULT} for every label; got "
                        f"{horizon}")
    if args.limit_states and not args.labels_out:
        raise PipeError("--limit-states is a diagnostic; it needs an explicit "
                        "--labels-out so it can never write into a production file")

    pins = check_pins()
    engine = v.check_engine(args.engine)
    policy = None
    ckpt_info = None
    if rnd > 0:
        ckpt = (pathlib.Path(args.policy_ckpt) if args.policy_ckpt
                else ckpt_path(pathlib.Path(args.work_dir), K_REFERENCE, seed, rnd - 1))
        policy = load_policy_k(ckpt, k=K_REFERENCE, seed=seed)
        ckpt_info = {"path": str(ckpt), "sha256": sha256_file(ckpt)}
        log(f"behaviour policy (K=12 round {rnd - 1}) {ckpt} "
            f"sha256={ckpt_info['sha256'][:16]}… (greedy)")

    windows = tuple(int(part) for part in str(args.windows).split(",") if part.strip())
    for window in windows:
        if window not in TRAIN_WINDOWS:
            raise PipeError(f"prereg §1 fixes the collection windows to "
                            f"{TRAIN_WINDOWS}, got {window}")
        C.assert_seed_allowed(int(window), "train")

    tag = args.tag or (f"v600-collect-s{seed}-r{rnd}-"
                       f"{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    labels = (pathlib.Path(args.labels_out) if args.labels_out
              else labels_seed_path(pathlib.Path(args.work_dir), seed, rnd))
    labels.parent.mkdir(parents=True, exist_ok=True)
    partial = labels.with_suffix(labels.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    summary_path = (pathlib.Path(args.summary_out) if args.summary_out
                    else collect_summary_path(pathlib.Path(args.work_dir), seed, rnd))

    rng = random.Random(seed)          # round 0's uniform behaviour only
    started = time.perf_counter()
    rec: dict[str, Any] = {
        "schema": SCHEMA_COLLECT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "round": rnd, "seed": seed,
        "behavior": ("uniform_random" if rnd == 0
                     else f"policy_greedy_k{K_REFERENCE}_round{rnd - 1}"),
        "behavior_policy_ckpt": ckpt_info,
        "daggers": ("rounds 1/2 roll out the previous round's K=12 greedy policy; "
                    "the K=48 arm reuses these identical rows"),
        "H": horizon, "decisions_cap": DECISIONS,
        "decision_frames": DECISION_FRAMES, "windows": list(windows),
        "raw_observation": {"max_bullets_stored": MAX_BULLETS_STORED,
                            "sort": "distance from the player, ascending",
                            "also_stored": ["state", "enemies", "laser",
                                            "bullet_count", "laser_count",
                                            "enemy_count"]},
        "k_sweep": list(K_SWEEP),
        "feature_dims": {str(k): feature_dim(k) for k in K_SWEEP},
        "pins": pins, "engine": engine, "launch_env": v.prepare_env(),
        "labels_path": str(labels), "rng": {
            "kind": "random.Random", "seed": seed,
            "use": "round-0 behaviour actions only (v4.5.0 §2.2)"},
        "status": "failed", "error": None, "windows_detail": [],
        "rows_written": 0, "survived": 0, "states_all_safe": 0,
        "states_all_unsafe": 0, "limit_states": int(args.limit_states),
        "state_costs_s": [], "wall_s": None,
    }
    handle = partial.open("w", encoding="utf-8")
    parents: list[Any] = []
    try:
        for traj_index, window in enumerate(windows):
            data_dir, data_info = v.prepare_data_dir(data_root, window,
                                                    args.data_source)
            log(f"round {rnd} seed {seed} window {window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']}")
            parent, gate = v.start_parent(slot=traj_index, window=window,
                                          engine=args.engine, data_dir=data_dir,
                                          log_dir=run_dir)
            parents.append(parent)
            state, state_reply = parent.state()
            if int(state["frame"]) != PREFIX_FRAMES:
                raise PipeError(f"window {window}: parked parent at frame "
                                f"{state['frame']}, expected {PREFIX_FRAMES}")
            deaths0 = float(state["deaths"] or 0.0)
            stage0 = int(state["stage"] or 0)
            window_rec: dict[str, Any] = {
                "window": int(window), "traj_index": int(traj_index),
                "cfg": data_info["cfg"],
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"], "data_dir": str(data_dir),
                "states": 0, "decisions_executed": 0, "survived": False,
                "first_death_offset": None, "first_death_frame": None,
                "terminal": None, "frames_executed": 0,
                "safe_rate": None, "bullets_stored": None,
            }
            frames_executed = 0
            died = False
            window_costs: list[float] = []
            window_safe: list[int] = []
            window_bullets: list[int] = []
            for decision in range(DECISIONS):
                if args.limit_states and decision >= int(args.limit_states):
                    break
                hazards = P.parse_hazards_reply(parent.ask("HAZARDS"))
                ref12, _dref = arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                feats12, _d12 = build_features_k(
                    state=state, hazards=hazards, decision_index=decision,
                    k=K_REFERENCE)
                sha12_ref = features_sha256(ref12)
                sha12 = features_sha256(feats12)
                if sha12 != sha12_ref:
                    raise PipeError(
                        f"window {window} decision {decision}: "
                        f"build_features_k(k=12) {sha12[:16]} != "
                        f"v431.build_features {sha12_ref[:16]}; refusing to label a "
                        f"state whose K=12 features are not exact")
                feats48, _d48 = build_features_k(
                    state=state, hazards=hazards, decision_index=decision,
                    k=K_TREATMENT)
                sha48 = features_sha256(feats48)
                if policy is None:
                    action = int(rng.randrange(N_CAND))
                else:
                    action = policy_action(policy, feats12, "greedy")
                park_reply = parent.park()
                got_frame = m432().fields(park_reply).get("frame")
                if got_frame != str(int(state["frame"])):
                    raise PipeError(
                        f"window {window} decision {decision}: PARK reports frame "
                        f"{got_frame}, the read state is at {state['frame']}")
                block, _children = v.label_state(parent, state=state,
                                                 horizon=horizon,
                                                 park_reply=park_reply)
                for cand, safe in enumerate(block["safe"]):
                    alive = int(block["alive_frames"][cand])
                    if (int(safe) == 1) != (alive == horizon):
                        raise PipeError(
                            f"window {window} decision {decision} cand {cand}: "
                            f"safe={safe} but alive_frames={alive} at H={horizon}; "
                            f"the label is inconsistent")
                obs = compact_observation(state, hazards)
                row = {
                    "schema": SCHEMA_LABEL, "round": rnd, "seed": seed,
                    "window": int(window), "traj_index": int(traj_index),
                    "state_index": int(decision), "decision": int(decision),
                    "frame": int(state["frame"]), "H": int(horizon),
                    "features_sha256_k12_ref": sha12_ref,
                    "features_sha256_k12": sha12,
                    "features_sha256_k48": sha48,
                    "safe": block["safe"],
                    "alive_frames": block["alive_frames"],
                    "behavior": ("uniform_random" if rnd == 0 else "policy_greedy"),
                    "behavior_action": int(action),
                    "behavior_mask": int(C.cand_to_mask(action)),
                    "park_reply": block["park_reply"],
                    "child_replies_digest": block["child_replies_digest"],
                    "child_reply_lines": block["child_reply_lines"],
                    "children": block["children"],
                    "child_slots_used": block["child_slots_used"],
                    "max_concurrent_children": block["max_concurrent_children"],
                    "obs": obs,
                    "state_reply": (state_reply if decision == 0 else None),
                    "label_wall_s": block["label_wall_s"],
                }
                write_jsonl_line(handle, row)
                rec["rows_written"] += 1
                window_rec["states"] += 1
                rec["state_costs_s"].append(float(block["label_wall_s"]))
                window_costs.append(float(block["label_wall_s"]))
                window_safe.extend(int(bit) for bit in block["safe"])
                window_bullets.append(int(obs["selection"]["bullets_stored"]))
                if all(block["safe"]):
                    rec["states_all_safe"] += 1
                if not any(block["safe"]):
                    rec["states_all_unsafe"] += 1
                # ---- the parent takes the behaviour action for 2 frames ----
                mask = int(C.cand_to_mask(action))
                for _frame in range(DECISION_FRAMES):
                    step = parent.step(mask)
                    if step["advanced"] == 1:
                        frames_executed += 1
                    reading, _reply = parent.state()
                    term = cf._terminal_of(
                        reading, deaths_start=deaths0, stage0=stage0,
                        hash_hex=(step["hash"] or ""), frame=int(reading["frame"]),
                        exited=step["exited"], game_over=step["game_over"])
                    state = reading
                    if term is not None:
                        window_rec["terminal"] = str(term.get("terminal"))
                        if term.get("engine_dead"):
                            died = True
                        break
                window_rec["decisions_executed"] = int(decision) + 1
                if died:
                    break
                if (decision + 1) % 25 == 0:
                    log(f"  w{window} d{decision + 1}: states={window_rec['states']} "
                        f"mean_label={statistics.fmean(rec['state_costs_s']):.3f}s")
            window_rec["frames_executed"] = int(frames_executed)
            window_rec["survived"] = bool(not died
                                          and window_rec["decisions_executed"]
                                          >= DECISIONS)
            window_rec["first_death_offset"] = (None if not died
                                                else int(frames_executed) - 1)
            window_rec["first_death_frame"] = (None if not died
                                               else PREFIX_FRAMES
                                               + int(frames_executed))
            window_rec["mean_state_cost_s"] = (
                round(statistics.fmean(window_costs), 4) if window_costs else None)
            window_rec["state_cost_s"] = quantiles(window_costs)
            window_rec["safe_rate"] = (round(statistics.fmean(window_safe), 6)
                                       if window_safe else None)
            window_rec["bullets_stored"] = quantiles(window_bullets)
            rec["windows_detail"].append(window_rec)
            if window_rec["survived"]:
                rec["survived"] += 1
            log(f"round {rnd} seed {seed} window {window}: {window_rec['states']} "
                f"states, decisions={window_rec['decisions_executed']}, "
                f"survived={window_rec['survived']}, "
                f"terminal={window_rec['terminal']}")
            parent.close()
            parents.remove(parent)
        rec["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["status"] = "failed"
        log(f"COLLECT FAILED round {rnd} seed {seed}: {rec['error']}")
    finally:
        handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
        rec["states"] = int(rec["rows_written"])
        rec["state_cost"] = quantiles(rec["state_costs_s"])
        del rec["state_costs_s"]
        rec["states_all_unsafe_fraction"] = (
            round(rec["states_all_unsafe"] / rec["rows_written"], 4)
            if rec["rows_written"] else None)
        rec["states_all_safe_fraction"] = (
            round(rec["states_all_safe"] / rec["rows_written"], 4)
            if rec["rows_written"] else None)
        if rec["status"] == "complete":
            if labels.exists():
                labels.unlink()
            partial.rename(labels)
            rec["labels_sha256"] = sha256_file(labels)
            rec["labels_bytes"] = labels.stat().st_size
        write_json(summary_path, rec)
    log(f"collect round {rnd} seed {seed}: status={rec['status']} "
        f"rows={rec['rows_written']} survived={rec['survived']}/{len(windows)} "
        f"mean_state_cost={rec['state_cost']['mean']}s wall={rec['wall_s']}s")
    return 0 if rec["status"] == "complete" else 4


# --------------------------------------------------------------------------- #
# mode: merge (labels) + label statistics
# --------------------------------------------------------------------------- #
def _concat_jsonl(sources: Sequence[pathlib.Path],
                  dest: pathlib.Path) -> dict[str, Any]:
    rows = 0
    entries = []
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".partial")
    with tmp.open("w", encoding="utf-8") as out:
        for path in sources:
            if not path.is_file():
                raise PipeError(f"cannot merge: {path} is missing")
            entries.append({"path": str(path), "sha256": sha256_file(path),
                            "bytes": path.stat().st_size})
            count = 0
            with path.open("r", encoding="utf-8") as source:
                for line in source:
                    if line.strip():
                        out.write(line if line.endswith("\n") else line + "\n")
                        count += 1
            rows += count
            entries[-1]["rows"] = count
    if dest.exists():
        dest.unlink()
    tmp.rename(dest)
    return {"rows": rows, "sources": entries, "path": str(dest),
            "sha256": sha256_file(dest), "bytes": dest.stat().st_size}


def label_stats(path: pathlib.Path, rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    safe_bits = [int(bit) for row in rows for bit in row["safe"]]
    alive = [int(v) for row in rows for v in row["alive_frames"]]
    stored = [int(row["obs"]["selection"]["bullets_stored"]) for row in rows]
    available = [int(row["obs"]["selection"]["live_bullets_available"])
                 for row in rows]
    received = [int(row["obs"]["selection"]["bullets_rows_received"])
                for row in rows]
    engine_counts = [int(row["obs"]["hazards"]["bullet_count"]) for row in rows]
    costs = [float(row["label_wall_s"]) for row in rows]

    def block(window_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        bits = [int(bit) for row in window_rows for bit in row["safe"]]
        return {
            "states": len(window_rows),
            "candidates": len(bits),
            "safe_rate": round(statistics.fmean(bits), 6) if bits else None,
            "all_safe_states": sum(1 for row in window_rows if all(row["safe"])),
            "all_unsafe_states": sum(1 for row in window_rows
                                     if not any(row["safe"])),
            "alive_frames": quantiles([int(v) for row in window_rows
                                       for v in row["alive_frames"]]),
            "bullets_stored": quantiles([int(row["obs"]["selection"]
                                             ["bullets_stored"])
                                        for row in window_rows]),
            "live_bullets_available": quantiles(
                [int(row["obs"]["selection"]["live_bullets_available"])
                 for row in window_rows]),
        }

    per_window = {str(w): block([row for row in rows if int(row["window"]) == w])
                  for w in TRAIN_WINDOWS
                  if any(int(row["window"]) == w for row in rows)}
    per_round = {str(r): block([row for row in rows if int(row["round"]) == r])
                 for r in ROUNDS if any(int(row["round"]) == r for row in rows)}
    per_seed_round: dict[str, Any] = {}
    for seed in TRAIN_SEEDS:
        for rnd in ROUNDS:
            group = [row for row in rows
                     if int(row["seed"]) == seed and int(row["round"]) == rnd]
            if group:
                per_seed_round[f"s{seed}_r{rnd}"] = block(group)
    stats: dict[str, Any] = {
        "schema": SCHEMA_LABEL_STATS, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "labels": str(path), "labels_sha256": sha256_file(path),
        "labels_bytes": path.stat().st_size,
        "states": len(rows), "candidates": len(rows) * N_CAND,
        "H": sorted({int(row["H"]) for row in rows}),
        "windows": sorted({int(row["window"]) for row in rows}),
        "seeds": sorted({int(row["seed"]) for row in rows}),
        "rounds": sorted({int(row["round"]) for row in rows}),
        "behaviours": sorted({str(row["behavior"]) for row in rows}),
        "safe_rate": round(statistics.fmean(safe_bits), 6) if safe_bits else None,
        "states_all_safe": sum(1 for row in rows if all(row["safe"])),
        "states_all_unsafe": sum(1 for row in rows if not any(row["safe"])),
        "safe_candidates_total": int(sum(safe_bits)),
        "alive_frames": quantiles(alive),
        "alive_frames_histogram": histogram(alive, (1, 12, 24, 48, 60, 120)),
        "raw_bullets": {
            "max_bullets_stored_cap": MAX_BULLETS_STORED,
            "bullets_stored": quantiles(stored),
            "bullets_stored_histogram": histogram(
                stored, (1, 12, 24, 48, MAX_BULLETS_STORED)),
            "bullets_stored_exactly_64": sum(1 for v in stored
                                             if v == MAX_BULLETS_STORED),
            "live_bullets_available": quantiles(available),
            "live_bullets_available_histogram": histogram(
                available, (1, 12, 24, 48, MAX_BULLETS_STORED)),
            "engine_bullet_count": quantiles(engine_counts),
            "states_with_at_least_12": sum(1 for v in available if v >= 12),
            "states_with_at_least_48": sum(1 for v in available if v >= 48),
            "states_with_fewer_than_48": sum(1 for v in available if v < 48),
            "rows_received_lt_engine_count": sum(
                1 for got, total in zip(received, engine_counts) if got < total),
            "note": ("bullets_stored counts the *live* (lethal) bullets kept in the "
                     "row, capped at 64; live_bullets_available is how many live "
                     "bullets the engine frame carried; engine_bullet_count is "
                     "HAZARDS nb (the frozen globals term)"),
        },
        "label_cost_s": quantiles(costs),
        "per_window": per_window, "per_round": per_round,
        "per_seed_round": per_seed_round,
    }
    # trajectories: one per (seed, round, window); the survival flag of each
    # trajectory lives in its collect summary (merge.json -> per_cell).
    traj: dict[str, Any] = {}
    for seed in TRAIN_SEEDS:
        for rnd in ROUNDS:
            for window in TRAIN_WINDOWS:
                group = [row for row in rows if int(row["seed"]) == seed
                         and int(row["round"]) == rnd
                         and int(row["window"]) == window]
                if group:
                    traj[f"s{seed}_r{rnd}_w{window}"] = {
                        "states": len(group),
                        "first_frame": int(group[0]["frame"]),
                        "last_frame": int(group[-1]["frame"]),
                        "last_decision": int(group[-1]["decision"]),
                        "last_alive_frames": int(group[-1]["alive_frames"][0]),
                        "behaviour": str(group[0]["behavior"]),
                    }
    stats["trajectories"] = traj
    return stats


def mode_merge(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    summaries: dict[str, Any] = {}
    for seed in TRAIN_SEEDS:
        for rnd in ROUNDS:
            path = collect_summary_path(root, seed, rnd)
            if not path.is_file():
                raise PipeError(f"collect summary missing for seed {seed} round "
                                f"{rnd}: {path}")
            summary = read_json(path)
            if summary.get("status") != "complete":
                raise PipeError(f"seed {seed} round {rnd}: collection did not "
                                f"complete ({summary.get('status')}, "
                                f"{summary.get('error')})")
            labels = labels_seed_path(root, seed, rnd)
            if not labels.is_file():
                raise PipeError(f"seed {seed} round {rnd}: labels missing: {labels}")
            digest = sha256_file(labels)
            if digest != summary.get("labels_sha256"):
                raise PipeError(f"seed {seed} round {rnd}: labels sha256 "
                                f"{digest[:16]} != the recorded "
                                f"{str(summary.get('labels_sha256'))[:16]}")
            summaries[f"s{seed}_r{rnd}"] = summary
    sources = [labels_seed_path(root, seed, rnd)
               for seed in TRAIN_SEEDS for rnd in ROUNDS]
    merged = _concat_jsonl(sources, pooled_labels_path(root))
    rows = read_jsonl(pooled_labels_path(root))
    if merged["rows"] != len(rows):
        raise PipeError(f"merge wrote {merged['rows']} rows but read back {len(rows)}")
    stats = label_stats(pooled_labels_path(root), rows)
    write_json(root / "labels_stats.json", stats)
    per_cell = {key: {
        "states": int(summary["rows_written"]),
        "survived_trajectories": int(summary["survived"]),
        "window_states": [int(entry["states"])
                          for entry in summary.get("windows_detail", [])],
        "window_survived": [bool(entry.get("survived"))
                            for entry in summary.get("windows_detail", [])],
        "labels_sha256": summary.get("labels_sha256"),
        "wall_s": summary.get("wall_s"),
        "state_cost_s": summary.get("state_cost"),
    } for key, summary in summaries.items()}
    rec = {
        "schema": SCHEMA_MERGE, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "expected_states_target": "~5,000 (v4.5.0 collected 5,166)",
        "min_states_gate": MIN_STATES,
        "pooled": merged, "per_cell": per_cell,
        "states": len(rows),
        "states_by_round": {str(r): sum(1 for row in rows if int(row["round"]) == r)
                            for r in ROUNDS},
        "states_by_seed": {str(s): sum(1 for row in rows if int(row["seed"]) == s)
                           for s in TRAIN_SEEDS},
        "labels_stats": {"path": str(root / "labels_stats.json"),
                         "sha256": sha256_file(root / "labels_stats.json")},
        "all_pass": bool(len(rows) >= MIN_STATES),
        "deviations": [],
    }
    if not rec["all_pass"]:
        rec["deviations"].append(
            f"only {len(rows)} states < the {MIN_STATES} S-label floor; prereg §2.1 "
            f"says the round is void and must be reported, not trained on")
    write_json(root / "merge.json", rec)
    log(f"merge: {merged['rows']} rows, safe_rate={stats['safe_rate']:.4f}, "
        f"states/round={rec['states_by_round']}, "
        f"labels_sha256={merged['sha256'][:16]}…")
    return 0 if rec["all_pass"] else 4


# --------------------------------------------------------------------------- #
# mode: train (BCE, Adam 1e-3, batch 256, 200 epochs, 3 seeds, rounds 0..R)
# --------------------------------------------------------------------------- #
def load_labelled_rows(root: pathlib.Path, seed: int,
                       upto_round: int) -> list[dict[str, Any]]:
    """Rows of rounds 0..``upto_round`` for one seed, each behind its summary."""

    rows: list[dict[str, Any]] = []
    for rnd in range(int(upto_round) + 1):
        summary_path = collect_summary_path(root, seed, rnd)
        labels = labels_seed_path(root, seed, rnd)
        if not summary_path.is_file():
            raise PipeError(f"no collect summary for seed {seed} round {rnd}: "
                            f"{summary_path}")
        summary = read_json(summary_path)
        if summary.get("status") != "complete":
            raise PipeError(f"seed {seed} round {rnd}: collection did not complete "
                            f"({summary.get('status')}, {summary.get('error')})")
        if not labels.is_file():
            raise PipeError(f"no labels file for seed {seed} round {rnd}: {labels}")
        digest = sha256_file(labels)
        if summary.get("labels_sha256") and digest != summary["labels_sha256"]:
            raise PipeError(f"seed {seed} round {rnd}: labels sha256 {digest[:16]}… "
                            f"!= the recorded {summary['labels_sha256'][:16]}…")
        count = 0
        for line in labels.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rows.append(json.loads(line))
            count += 1
        if count != int(summary["rows_written"]):
            raise PipeError(f"seed {seed} round {rnd}: {count} label rows != the "
                            f"{summary['rows_written']} the summary recorded")
        log(f"train: seed {seed} round {rnd} -> {count} rows from {labels}")
    return rows


def build_arrays(rows: Sequence[dict[str, Any]],
                 k: int) -> tuple[Any, Any, dict[str, Any]]:
    """Feature matrix for ``k``, refusing to train unless every hash reproduces."""

    import numpy as np

    feats = np.zeros((len(rows), feature_dim(k)), dtype=np.float32)
    labels = np.zeros((len(rows), N_CAND), dtype=np.float32)
    mismatched: list[int] = []
    ref_mismatched: list[int] = []
    for index, row in enumerate(rows):
        vector = features_of(row["obs"], int(row["decision"]), k)
        feats[index] = vector
        if features_sha256(vector) != row[f"features_sha256_k{int(k)}"]:
            mismatched.append(index)
        if int(k) == K_REFERENCE and \
                features_sha256(vector) != row["features_sha256_k12_ref"]:
            ref_mismatched.append(index)
        labels[index] = np.asarray(row["safe"], dtype=np.float32)
    if mismatched:
        raise PipeError(f"k={k}: {len(mismatched)} of {len(rows)} rows do not "
                        f"reproduce their recorded features_sha256 (first "
                        f"{mismatched[0]}); refusing to train")
    if ref_mismatched:
        raise PipeError(f"k={k}: {len(ref_mismatched)} rows differ from the "
                        f"v431.build_features reference hash (first "
                        f"{ref_mismatched[0]})")
    info = {"rows": len(rows), "feature_dim": int(feature_dim(k)),
            "feature_sha256_reproduced": len(rows) - len(mismatched),
            "reference_sha256_reproduced": (len(rows) - len(ref_mismatched)
                                            if int(k) == K_REFERENCE else None),
            "reference": ("tools/rl/v431_arm_a.py::build_features"
                          if int(k) == K_REFERENCE else None),
            "rows_by_round": {str(r): sum(1 for row in rows
                                          if int(row["round"]) == r)
                              for r in ROUNDS},
            "rows_by_window": {str(w): sum(1 for row in rows
                                           if int(row["window"]) == w)
                               for w in TRAIN_WINDOWS},
            "positive_rate": round(float(labels.mean()), 6)}
    return feats, labels, info


def mode_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    k = int(args.k)
    if k not in K_SWEEP:
        raise PipeError(f"--k must be one of {K_SWEEP}, got {k}")
    seed = int(args.seed)
    rnd = int(args.round)
    if seed not in TRAIN_SEEDS:
        raise PipeError(f"--seed must be one of {TRAIN_SEEDS}, got {seed}")
    if rnd not in ROUNDS:
        raise PipeError(f"--round must be one of {ROUNDS}, got {rnd}")
    root = pathlib.Path(args.work_dir)
    pins = check_pins()
    rows = load_labelled_rows(root, seed, rnd)
    if not rows:
        raise PipeError("no labelled rows")
    feats, labels, info = build_arrays(rows, k)
    log(f"train k={k} seed={seed} round={rnd}: {len(rows)} states x {N_CAND} "
        f"candidates, dim={feature_dim(k)}, every features_sha256 reproduced")
    if k == K_REFERENCE:
        log(f"train k=12: every row also reproduces the v431.build_features "
            f"reference hash ({info['reference_sha256_reproduced']}/{len(rows)})")

    x = torch.from_numpy(feats)
    y = torch.from_numpy(labels)
    torch.manual_seed(seed)
    policy = arm_a().Policy(feature_dim(k), HIDDEN)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    epoch_losses: list[float] = []
    batch = int(args.batch)
    started = time.perf_counter()
    for _epoch in range(int(EPOCHS)):
        perm = torch.from_numpy(rng.permutation(len(rows)))
        total = 0.0
        policy.train()
        for start in range(0, len(rows), batch):
            index = perm[start:start + batch]
            logits = policy(x.index_select(0, index))
            loss = loss_fn(logits, y.index_select(0, index))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * int(index.numel())
        epoch_losses.append(total / len(rows))
    wall = round(time.perf_counter() - started, 3)

    policy.eval()
    with torch.no_grad():
        logits = policy(x)
        final_bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y))
        predicted = (torch.sigmoid(logits) >= 0.5).float()
        overall_acc = float((predicted == y).float().mean())
        per_candidate_acc = [float((predicted[:, cand] == y[:, cand]).float().mean())
                             for cand in range(N_CAND)]

    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else ckpt_path(root, k, seed, rnd))
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), str(ckpt))
    report_path = (pathlib.Path(args.out) if args.out
                   else train_report_path(root, k, seed, rnd))
    report: dict[str, Any] = {
        "schema": SCHEMA_TRAIN, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "k": k, "feature_dim": int(feature_dim(k)),
        "observation": (f"{k} nearest live bullets x 6 dims + 10 player/global + "
                        f"20 enemy + 4 laser"),
        "seed": seed, "round": rnd, "rounds_used": list(range(rnd + 1)),
        "states": len(rows), "labels": int(len(rows) * N_CAND),
        "features": info,
        "optimizer": {"name": "Adam", "lr": LR, "batch": batch, "epochs": EPOCHS,
                      "early_stopping": None,
                      "shuffle": "numpy default_rng(seed), one permutation/epoch"},
        "loss": "per-candidate BCEWithLogitsLoss, mean over batch and 18 outputs",
        "init": {"torch_manual_seed": seed, "hidden": HIDDEN,
                 "feature_dim": int(feature_dim(k))},
        "epoch_losses": [round(value, 6) for value in epoch_losses],
        "loss_first_epoch": round(epoch_losses[0], 6),
        "loss_last_epoch": round(epoch_losses[-1], 6),
        "final_train_bce": round(final_bce, 6),
        "train_accuracy": round(overall_acc, 6),
        "train_accuracy_per_candidate": [round(v, 6) for v in per_candidate_acc],
        "ckpt": {"path": str(ckpt), "sha256": sha256_file(ckpt),
                 "bytes": ckpt.stat().st_size},
        "pins": pins, "wall_s": wall, "deviations": [],
    }
    write_json(report_path, report)
    log(f"train k={k} seed={seed} round={rnd}: states={len(rows)} loss "
        f"{report['loss_first_epoch']:.4f} -> {report['loss_last_epoch']:.4f} "
        f"(BCE {report['final_train_bce']:.4f}, acc {overall_acc:.3f}) "
        f"wall={wall}s -> {ckpt} sha256={report['ckpt']['sha256'][:16]}…")
    return 0


def mode_train_summary(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    out: dict[str, Any] = {
        "schema": SCHEMA_TRAIN_SUMMARY, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "design": ("BCE, Adam 1e-3, batch 256, 200 epochs, 3 seeds; the only "
                   "difference between the two files is K (12 vs 48) and therefore "
                   "the feature dimension (106 vs 322)"),
        "labels_sha256": (sha256_file(pooled_labels_path(root))
                          if pooled_labels_path(root).is_file() else None),
        "labels_rows": (len(read_jsonl(pooled_labels_path(root)))
                        if pooled_labels_path(root).is_file() else None),
        "arms": {}, "all_pass": True,
    }
    for k in K_SWEEP:
        arm: dict[str, Any] = {"k": k, "feature_dim": int(feature_dim(k)),
                               "seeds": {}, "missing": []}
        for seed in TRAIN_SEEDS:
            per_round: dict[str, Any] = {}
            for rnd in ROUNDS:
                path = train_report_path(root, k, seed, rnd)
                if not path.is_file():
                    arm["missing"].append(str(path))
                    out["all_pass"] = False
                    continue
                report = read_json(path)
                per_round[str(rnd)] = {
                    "states": report["states"],
                    "rounds_used": report["rounds_used"],
                    "loss_first_epoch": report["loss_first_epoch"],
                    "loss_last_epoch": report["loss_last_epoch"],
                    "final_train_bce": report["final_train_bce"],
                    "train_accuracy": report["train_accuracy"],
                    "positive_rate": report["features"]["positive_rate"],
                    "ckpt": report["ckpt"],
                    "wall_s": report["wall_s"],
                }
            final = per_round.get("2")
            arm["seeds"][str(seed)] = {
                "final_round": 2,
                "states_round2": final["states"] if final else None,
                "loss_first_epoch": final["loss_first_epoch"] if final else None,
                "loss_last_epoch": final["loss_last_epoch"] if final else None,
                "final_train_bce": final["final_train_bce"] if final else None,
                "train_accuracy": final["train_accuracy"] if final else None,
                "ckpt": final["ckpt"] if final else None,
                "per_round": per_round,
            }
        arm["summary"] = {
            key: [arm["seeds"][str(seed)][key] for seed in TRAIN_SEEDS
                  if str(seed) in arm["seeds"]]
            for key in ("states_round2", "loss_first_epoch", "loss_last_epoch",
                        "final_train_bce", "train_accuracy")}
        out["arms"][str(k)] = arm
        write_json(train_summary_path(root, k), {
            "schema": SCHEMA_TRAIN_SUMMARY, "producer": PRODUCER,
            "created_at": out["created_at"], "prereg": PREREG,
            "k": k, "feature_dim": int(feature_dim(k)), "arms": arm,
            "labels_sha256": out["labels_sha256"],
        })
        log(f"train-summary k={k}: bce {arm['summary']['final_train_bce']} "
            f"acc {arm['summary']['train_accuracy']}")
    write_json(root / "train_summary.json", out)
    return 0 if out["all_pass"] else 4


# --------------------------------------------------------------------------- #
# mode: eval (the frozen v4.5.0 episode, K-parameterised features)
# --------------------------------------------------------------------------- #
def mode_eval(args: argparse.Namespace) -> int:
    import torch

    v = v450()
    k = int(args.k)
    if k not in K_SWEEP:
        raise PipeError(f"--k must be one of {K_SWEEP}, got {k}")
    seed = int(args.seed)
    kind = str(args.mode_kind)
    split = str(args.split)
    decisions = int(args.decisions)
    if kind not in ("greedy", "stochastic"):
        raise PipeError(f"--mode-kind must be greedy or stochastic, got {kind!r}")
    windows = DEV_WINDOWS if split == "dev" else TRAIN_WINDOWS
    root = pathlib.Path(args.work_dir)
    pins = check_pins()
    engine = v.check_engine(args.engine)
    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else ckpt_path(root, k, seed, 2))
    if not ckpt.is_file():
        raise PipeError(f"checkpoint not found: {ckpt}")
    ckpt_info = {"path": str(ckpt), "sha256": sha256_file(ckpt)}
    policy = load_policy_k(ckpt, k=k, seed=seed)

    tag = args.tag or (f"v600-eval-k{k}-{kind}-s{seed}-"
                       f"{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    out_path = (pathlib.Path(args.out) if args.out
                else eval_path(root, k, kind, seed))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    generator = None
    if kind == "stochastic":
        generator = torch.Generator()
        generator.manual_seed(seed * 1000 + 7)

    m = m432()
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "schema": SCHEMA_EVAL_SUMMARY, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "k": k, "feature_dim": int(feature_dim(k)),
        "seed": seed, "mode_kind": kind, "split": split,
        "windows": list(windows), "episodes_per_window": int(args.episodes),
        "decisions_cap": decisions,
        "ckpt": ckpt_info, "engine": engine, "launch_env": v.prepare_env(),
        "temperature": TEMPERATURE if kind == "stochastic" else None,
        "sampler": ({"kind": "torch.multinomial", "generator_seed": seed * 1000 + 7}
                    if kind == "stochastic" else {"kind": "argmax"}),
        "episode": ("v432_fork_arm.run_episode (SPAWN -> decisions x 2 frames -> "
                    "QUIT, R24 death rule)"),
        "out": str(out_path), "per_window": {}, "status": "failed",
        "error": None, "wall_s": None, "pins": pins,
    }
    parents: list[Any] = []
    handle = out_path.open("w", encoding="utf-8")
    try:
        for slot, window in enumerate(windows):
            from touhou_rl.v420 import contracts as C

            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = v.prepare_data_dir(data_root, window,
                                                    args.data_source)
            parent, gate = v.start_parent(slot=slot, window=window,
                                          engine=args.engine, data_dir=data_dir,
                                          log_dir=run_dir)
            parents.append(parent)

            def decide(state: dict[str, Any], hazards: Any,
                       decision: int) -> tuple[int, Any]:
                feats, _detail = build_features_k(
                    state=state, hazards=hazards, decision_index=decision, k=k)
                return policy_action(policy, feats, kind, generator), None

            rows = []
            for episode in range(int(args.episodes)):
                record = m.run_episode(
                    parent, mode="eval", episode=episode, policy_seed=seed,
                    decisions=decisions, decide=decide, learn=None)
                record.update({"schema": SCHEMA_EVAL, "k": k, "seed": seed,
                               "mode_kind": kind, "split": split,
                               "ckpt_sha256": ckpt_info["sha256"],
                               "feature_dim": int(feature_dim(k))})
                record.pop("terminal_reply", None)
                write_jsonl_line(handle, record)
                rows.append(record)
                if record.get("invalid"):
                    raise PipeError(f"seed {seed} k {k} window {window} episode "
                                    f"{episode} is invalid: {record.get('error')}")
                if (episode + 1) % 50 == 0:
                    done = sum(1 for row in rows if row["survived"])
                    log(f"  eval k{k} {kind} s{seed} w{window}: {episode + 1}/"
                        f"{args.episodes}, survived={done}")
            survived = sum(1 for row in rows if row["survived"])
            returns = [float(row["return_decisions"]) for row in rows]
            offsets = [int(row["first_death_offset"]) for row in rows
                       if row["first_death_offset"] is not None]
            summary["per_window"][str(window)] = {
                "window": int(window), "episodes": len(rows),
                "survived": survived,
                "success_rate": round(survived / len(rows), 6) if rows else None,
                "return_decisions": quantiles(returns),
                "first_death_offset": quantiles([float(vv) for vv in offsets]),
                "distinct_outcomes": len({(row["survived"],
                                           row["return_decisions"],
                                           row["first_death_offset"])
                                          for row in rows}),
                "cfg_muted": data_info["cfg"]["muted_four_zero"],
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"],
            }
            log(f"eval k{k} {kind} seed {seed} window {window}: survived "
                f"{survived}/{len(rows)}")
            parent.close()
            parents.remove(parent)
        summary["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        log(f"EVAL FAILED k{k} seed {seed} {kind}: {summary['error']}")
    finally:
        handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        summary["wall_s"] = round(time.perf_counter() - started, 3)
        episodes = sum(int(vv["episodes"]) for vv in summary["per_window"].values())
        survived = sum(int(vv["survived"]) for vv in summary["per_window"].values())
        summary["episodes_total"] = episodes
        summary["survived_total"] = survived
        summary["pooled_success_rate"] = (round(survived / episodes, 6)
                                          if episodes else None)
        if out_path.is_file():
            summary["out_sha256"] = sha256_file(out_path)
            summary["out_bytes"] = out_path.stat().st_size
        write_json(out_path.with_suffix(".summary.json"), summary)
    log(f"eval k{k} {kind} seed {seed}: status={summary['status']} survived="
        f"{summary['survived_total']}/{summary['episodes_total']} "
        f"wall={summary['wall_s']}s -> {out_path}")
    return 0 if summary["status"] == "complete" else 4


def mode_eval_merge(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    rec: dict[str, Any] = {
        "schema": SCHEMA_EVAL_MERGE, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "combos": {}, "missing": [],
    }
    for k in K_SWEEP:
        for kind in ("stochastic", "greedy"):
            paths = [eval_path(root, k, kind, seed) for seed in TRAIN_SEEDS]
            if not all(path.is_file() for path in paths):
                rec["missing"].append({"k": k, "mode_kind": kind})
                continue
            merged = _concat_jsonl(paths, pooled_eval_path(root, k, kind))
            rows = read_jsonl(pooled_eval_path(root, k, kind))
            survived = sum(1 for row in rows if row["survived"])
            rec["combos"][f"k{k}_{kind}"] = {
                "pooled": merged, "episodes": len(rows), "survived": survived,
                "success_rate": round(survived / len(rows), 6) if rows else None,
                "decisions_cap": sorted({int(row["decisions_cap"]) for row in rows}),
                "windows": sorted({int(row["window"]) for row in rows}),
                "invalid_rows": sum(1 for row in rows if row.get("invalid")),
            }
            log(f"eval-merge k{k} {kind}: {survived}/{len(rows)} = "
                f"{rec['combos'][f'k{k}_{kind}']['success_rate']}")
    required = ("k12_stochastic", "k48_stochastic", "k48_greedy")
    rec["required_combos"] = list(required)
    rec["all_pass"] = all(name in rec["combos"] for name in required)
    write_json(root / "eval_merge.json", rec)
    return 0 if rec["all_pass"] else 4


# --------------------------------------------------------------------------- #
# mode: diagnostics (descriptive only; no test, no interval)
# --------------------------------------------------------------------------- #
def _return_stats(returns: Sequence[float], *, cap: int) -> dict[str, Any]:
    data = [float(value) for value in returns]
    if not data:
        return {"n": 0}
    successes = sum(1 for value in data if value == cap)
    return {
        "n": len(data),
        "successes": successes,
        "success_rate": round(successes / len(data), 6),
        "mean": round(statistics.fmean(data), 4),
        "median": round(statistics.median(data), 4),
        "min": round(min(data), 4),
        "max": round(max(data), 4),
        "distinct_values": len(set(data)),
    }


def _rows_to_stats(rows: Sequence[dict[str, Any]], cap: int) -> dict[str, Any]:
    block: dict[str, Any] = {
        "rows": len(rows),
        "invalid_rows": sum(1 for row in rows if row.get("invalid")),
        "pooled": _return_stats([float(r["return_decisions"]) for r in rows], cap=cap),
        "cells": {},
    }
    cells: dict[str, list[float]] = {}
    for row in rows:
        cells.setdefault(f"s{int(row['seed'])}_w{int(row['window'])}", []).append(
            float(row["return_decisions"]))
    for key, values in sorted(cells.items(), key=lambda kv: kv[0]):
        block["cells"][key] = _return_stats(values, cap=cap)
    return block


def mode_diagnostics(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    cap = int(args.decisions)
    rec: dict[str, Any] = {
        "schema": SCHEMA_DIAG, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "note": ("descriptive raw statistics only: success = return_decisions == "
                 f"{cap}, plus mean/median/distinct-value counts.  No hypothesis "
                 "test, no interval, no p-value: P1/P2/P3 belong to the independent "
                 "analysis pass."),
        "decisions_cap": cap, "windows": list(DEV_WINDOWS),
        "episodes_per_cell": int(args.episodes),
        "arms": {}, "side_by_side": {}, "baseline_v450_S": dict(V450_S_REFERENCE),
        "ckpt_vs_v450": {},
    }
    for k in K_SWEEP:
        for kind in ("stochastic", "greedy"):
            per_seed_rows: list[list[dict[str, Any]]] = []
            sources: list[str] = []
            for seed in TRAIN_SEEDS:
                path = eval_path(root, k, kind, seed)
                if not path.is_file():
                    break
                per_seed_rows.append(read_jsonl(path))
                sources.append(str(path))
            if len(per_seed_rows) != len(TRAIN_SEEDS):
                continue
            rows = [row for group in per_seed_rows for row in group]
            block: dict[str, Any] = {
                "k": k, "feature_dim": int(feature_dim(k)),
                "mode_kind": kind, "rows": len(rows), "sources": sources,
                "source_sha256": [sha256_file(pathlib.Path(p)) for p in sources],
                "decisions_cap": sorted({int(row["decisions_cap"]) for row in rows}),
                "ckpt_sha256": sorted({str(row["ckpt_sha256"]) for row in rows}),
                "invalid_rows": sum(1 for row in rows if row.get("invalid")),
                "pooled": _return_stats([float(r["return_decisions"]) for r in rows],
                                        cap=cap),
                "per_seed": {}, "cells": {},
            }
            for seed, seed_rows in zip(TRAIN_SEEDS, per_seed_rows):
                block["per_seed"][str(seed)] = _return_stats(
                    [float(r["return_decisions"]) for r in seed_rows], cap=cap)
                by_window: dict[str, list[float]] = {}
                for row in seed_rows:
                    by_window.setdefault(str(int(row["window"])), []).append(
                        float(row["return_decisions"]))
                for window, values in sorted(by_window.items(),
                                             key=lambda kv: int(kv[0])):
                    block["cells"][f"s{seed}_w{window}"] = {
                        "seed": seed, "window": int(window),
                        "stats": _return_stats(values, cap=cap)}
            rec["arms"][f"k{k}_{kind}"] = block

    # ---- v4.5.0's own eval rows, recomputed here (descriptive, same formula)
    v450_block: dict[str, Any] = {}
    for kind in ("stochastic", "greedy"):
        path = V450_EVIDENCE / f"eval_{kind}.jsonl"
        if not path.is_file():
            continue
        rows = read_jsonl(path)
        v450_block[kind] = {"path": str(path), "sha256": sha256_file(path),
                            **_rows_to_stats(rows, cap)}
    rec["v450_rerun_of_evidence"] = v450_block

    # ---- side by side (raw numbers only)
    def pooled(name: str) -> dict[str, Any] | None:
        return (rec["arms"].get(name) or {}).get("pooled")

    stoch12, stoch48 = pooled("k12_stochastic"), pooled("k48_stochastic")
    greedy12, greedy48 = pooled("k12_greedy"), pooled("k48_greedy")
    if stoch12 and stoch48:
        rec["side_by_side"]["pooled_stochastic"] = {
            "k12": stoch12, "k48": stoch48,
            "difference_k48_minus_k12_success_rate": round(
                float(stoch48["success_rate"]) - float(stoch12["success_rate"]), 6),
            "difference_k48_minus_k12_mean": round(
                float(stoch48["mean"]) - float(stoch12["mean"]), 4),
        }

        def window_table(arm_name: str) -> dict[str, Any]:
            block = rec["arms"].get(arm_name) or {}
            out: dict[str, Any] = {}
            for cell in (block.get("cells") or {}).values():
                window = str(int(cell["window"]))
                agg = out.setdefault(window, {"episodes": 0, "successes": 0})
                agg["episodes"] += int(cell["stats"]["n"])
                agg["successes"] += int(cell["stats"]["successes"])
            for agg in out.values():
                agg["success_rate"] = (round(agg["successes"] / agg["episodes"], 6)
                                       if agg["episodes"] else None)
            return out

        table12, table48 = window_table("k12_stochastic"), window_table("k48_stochastic")
        rec["side_by_side"]["per_window_stochastic"] = {
            window: {
                "k12": table12.get(window), "k48": table48.get(window),
                "difference_success_rate": (
                    round(float(table48[window]["success_rate"])
                          - float(table12[window]["success_rate"]), 6)
                    if window in table12 and window in table48 else None),
            }
            for window in sorted(set(table12) | set(table48), key=int)}
        rec["side_by_side"]["per_seed_stochastic"] = {
            str(seed): {
                "k12": (rec["arms"]["k12_stochastic"]["per_seed"] or {}).get(str(seed)),
                "k48": (rec["arms"]["k48_stochastic"]["per_seed"] or {}).get(str(seed)),
                "difference_success_rate": round(
                    float(rec["arms"]["k48_stochastic"]["per_seed"][str(seed)]
                          ["success_rate"])
                    - float(rec["arms"]["k12_stochastic"]["per_seed"][str(seed)]
                            ["success_rate"]), 6),
            }
            for seed in TRAIN_SEEDS
            if str(seed) in rec["arms"]["k12_stochastic"]["per_seed"]
            and str(seed) in rec["arms"]["k48_stochastic"]["per_seed"]}
        rec["side_by_side"]["vs_v450_S"] = {
            "k12_stochastic_success_rate": stoch12["success_rate"],
            "k48_stochastic_success_rate": stoch48["success_rate"],
            "v450_S_stochastic_success_rate": V450_S_REFERENCE["stochastic"]
            ["success_rate"],
            "k48_minus_S_success_rate": round(
                float(stoch48["success_rate"])
                - float(V450_S_REFERENCE["stochastic"]["success_rate"]), 6),
            "k12_minus_S_success_rate": round(
                float(stoch12["success_rate"])
                - float(V450_S_REFERENCE["stochastic"]["success_rate"]), 6),
        }
        rec["side_by_side"]["greedy_pooled"] = {
            "k12": greedy12, "k48": greedy48,
            "v450_S_greedy": dict(V450_S_REFERENCE["greedy"]),
        }

    for name in ("k12_greedy", "k48_greedy"):
        block = rec["arms"].get(name)
        if not block:
            continue
        cells = list(block["cells"].values())
        rec.setdefault("greedy_cells", {})[name] = {
            "cells": len(cells),
            "success_cells": sum(1 for cell in cells
                                 if int(cell["stats"]["successes"]) > 0),
            "per_cell": {key: {"window": cell["window"],
                               "successes": cell["stats"]["successes"],
                               "success_rate": cell["stats"]["success_rate"],
                               "mean": cell["stats"]["mean"],
                               "median": cell["stats"]["median"],
                               "distinct_values": cell["stats"]["distinct_values"]}
                         for key, cell in block["cells"].items()},
        }
    if "greedy_cells" in rec:
        rec["greedy_cells"]["v450_S_success_cells"] = V450_S_REFERENCE["greedy"][
            "success_cells"]

    # ---- checkpoint identity vs v4.5.0 (a pipeline-fidelity datum, not a test)
    for k in K_SWEEP:
        for seed in TRAIN_SEEDS:
            for rnd in ROUNDS:
                mine = ckpt_path(root, k, seed, rnd)
                other = V450_TMP / "ckpt" / f"seed{seed}" / f"round{rnd}.pt"
                entry: dict[str, Any] = {
                    "mine": {"path": str(mine), "sha256": (sha256_file(mine)
                                                           if mine.is_file() else None)},
                    "v450": {"path": str(other), "sha256": (sha256_file(other)
                                                            if other.is_file() else None)},
                }
                entry["identical"] = bool(entry["mine"]["sha256"]
                                          and entry["mine"]["sha256"]
                                          == entry["v450"]["sha256"])
                rec["ckpt_vs_v450"].setdefault(f"k{k}", {})[
                    f"seed{seed}_round{rnd}"] = entry

    rec["all_pass"] = bool(rec["arms"].get("k12_stochastic")
                           and rec["arms"].get("k48_stochastic")
                           and rec["arms"].get("k48_greedy"))
    write_json(pathlib.Path(args.out) if args.out
               else root / "diagnostics.json", rec)
    for name, block in rec["arms"].items():
        pooled_values = block["pooled"]
        log(f"diagnostics {name}: n={pooled_values['n']} "
            f"success={pooled_values['successes']} "
            f"({100.0 * pooled_values['success_rate']:.4f}%) "
            f"mean={pooled_values['mean']} median={pooled_values['median']} "
            f"distinct={pooled_values['distinct_values']}")
    for name, block in (rec.get("greedy_cells") or {}).items():
        if isinstance(block, dict):
            log(f"diagnostics {name}: {block.get('success_cells')}/{block.get('cells')}"
                f" cells with a success")
    return 0 if rec["all_pass"] else 4


# --------------------------------------------------------------------------- #
# mode: audit (AGENTS.md §9.3, this run's own data dirs and processes only)
# --------------------------------------------------------------------------- #
def _run_processes(needle: str) -> dict[str, Any]:
    """Count this run's *engine* processes: argv carries both ``--data-dir`` and
    the needle (the private data dir lives under this run's work dir)."""

    import subprocess

    try:
        out = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True,
                             text=True)
    except OSError as exc:
        return {"error": f"{type(exc).__name__}: {exc}", "matching": 0}
    lines = [line for line in out.stdout.splitlines()
             if "th08-modern" in line and needle in line and "--data-dir" in line
             and "ps -eo" not in line and "grep" not in line]
    runners = [line for line in out.stdout.splitlines()
               if needle in line and "v600_obs_pipe.py" in line
               and "grep" not in line]
    return {"needle": needle, "filter": "th08-modern AND --data-dir AND needle",
            "matching": len(lines), "lines": lines,
            "runner_processes": len(runners), "runner_lines": runners,
            "all_engine_processes": sum(1 for line in out.stdout.splitlines()
                                        if "th08-modern --data-dir" in line
                                        and "grep" not in line)}


def mode_audit(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    cfgs = sorted((root / "data").rglob("th08.cfg")) if (root / "data").is_dir() \
        else []
    rows = []
    for path in cfgs:
        try:
            decoded = module.decode(path)
        except OSError as exc:
            decoded = {"path": str(path), "error": str(exc)}
        if decoded:
            decoded["root"] = str(path.parent.parent.name)
            rows.append(decoded)
    ok = [row for row in rows if "error" not in row]
    muted = [row for row in ok if row["muted"]]
    audible = [row for row in ok if not row["muted"]]
    proc = _run_processes(str(root))
    payload = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0, "
                        "and no engine process of this run may survive"),
        "scope": str(root / "data"),
        "shared_audit_untouched":
            "Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json",
        "launch_env": v450().prepare_env(),
        "counts": {"cfg_files": len(rows), "decoded": len(ok),
                   "errors": len(rows) - len(ok), "muted": len(muted),
                   "audible": len(audible)},
        "audible": audible, "by_root": {}, "processes": proc,
        "all_muted": bool(ok and not audible and len(ok) == len(rows)),
        "own_processes_zero": proc.get("matching") == 0,
    }
    for row in ok:
        bucket = payload["by_root"].setdefault(row["root"], {"muted": 0,
                                                             "audible": 0})
        bucket["muted" if row["muted"] else "audible"] += 1
    out = pathlib.Path(args.out) if args.out else root / "audio_audit.json"
    write_json(out, payload)
    log(f"audit: {payload['counts']} processes(own)={proc.get('matching')} -> {out}")
    return 0 if (payload["all_muted"] and payload["own_processes_zero"]) else 5


# --------------------------------------------------------------------------- #
# mode: publish (evidence copy + manifest; ckpts stay in .tmp and are registered)
# --------------------------------------------------------------------------- #
def mode_publish(args: argparse.Namespace) -> int:
    root = pathlib.Path(args.work_dir)
    dest = pathlib.Path(args.dest) if args.dest else PUBLISH
    dest.mkdir(parents=True, exist_ok=True)
    files: list[tuple[pathlib.Path, str]] = [
        (pooled_labels_path(root), "labels_pipe.jsonl"),
        (root / "labels_stats.json", "labels_stats.json"),
        (root / "merge.json", "merge.json"),
        (root / "labeller_selfcheck.json", "labeller_selfcheck.json"),
        (root / "selfcheck" / "equiv_rows.jsonl", "selfcheck_equiv_rows.jsonl"),
        (root / "fidelity_d3.json", "fidelity_d3.json"),
        (root / "preflight.json", "preflight.json"),
        (root / "audio_audit.json", "audio_audit.json"),
        (root / "train_summary.json", "train_summary.json"),
        (root / "train_k12.json", "train_k12.json"),
        (root / "train_k48.json", "train_k48.json"),
        (root / "eval_merge.json", "eval_merge.json"),
        (root / "diagnostics.json", "diagnostics.json"),
        (root / "RUN.md", "RUN.md"),
    ]
    for k in K_SWEEP:
        for kind in ("stochastic", "greedy"):
            files.append((pooled_eval_path(root, k, kind),
                          f"eval_k{k}_{kind}.jsonl"))
        for seed in TRAIN_SEEDS:
            for rnd in ROUNDS:
                files.append((train_report_path(root, k, seed, rnd),
                              f"train_k{k}_seed{seed}_round{rnd}.json"))
            for kind in ("stochastic", "greedy"):
                files.append((eval_path(root, k, kind, seed).with_suffix(
                    ".summary.json"), f"eval_k{k}_{kind}_seed{seed}.summary.json"))
    for seed in TRAIN_SEEDS:
        for rnd in ROUNDS:
            files.append((collect_summary_path(root, seed, rnd),
                          f"collect_seed{seed}_round{rnd}.json"))
    manifest: dict[str, Any] = {
        "schema": SCHEMA_MANIFEST, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "prereg": PREREG,
        "pins_at_publish": pin_status(), "files": {}, "missing": [],
        "checkpoints": {}, "source_root": str(root), "dest": str(dest),
    }
    for path, name in files:
        if not path.is_file():
            manifest["missing"].append(name)
            continue
        target = dest / name
        target.write_bytes(path.read_bytes())
        manifest["files"][name] = {
            "bytes": target.stat().st_size, "sha256": sha256_file(target),
            "source": str(path), "source_sha256": sha256_file(path)}
    for k in K_SWEEP:
        for seed in TRAIN_SEEDS:
            for rnd in ROUNDS:
                ckpt = ckpt_path(root, k, seed, rnd)
                if ckpt.is_file():
                    manifest["checkpoints"][f"k{k}_seed{seed}_round{rnd}"] = {
                        "path": str(ckpt), "sha256": sha256_file(ckpt),
                        "bytes": ckpt.stat().st_size,
                        "kept_in": ".tmp_v600_obsp (assets are not copied into "
                                   "Document/)"}
    write_json(dest / "manifest.json", manifest)
    log(f"publish: {len(manifest['files'])} files -> {dest}, "
        f"missing={manifest['missing']}, ckpts={len(manifest['checkpoints'])}")
    return 0 if not manifest["missing"] else 6


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v6.0.0 OBS-PIPE-001: K = 12 vs K = 48 on the v4.5.0 pipeline")
    parser.add_argument("--mode", required=True,
                        choices=("preflight", "selfcheck", "collect", "merge",
                                 "train", "train-summary", "eval", "eval-merge",
                                 "diagnostics", "audit", "publish"))
    parser.add_argument("--k", type=int, default=K_TREATMENT, choices=K_SWEEP,
                        help="bullets in the observation: 12 (v4.5.0 control) or "
                             "48 (this round's treatment)")
    parser.add_argument("--seed", type=int, default=0,
                        help="collect/train/eval: the pipeline seed (0/1/2)")
    parser.add_argument("--round", type=int, default=0,
                        help="collect: DAgger round 0/1/2; train: rounds 0..R")
    parser.add_argument("--windows", default="13,14,15,16",
                        help="collect: training windows (prereg §1)")
    parser.add_argument("--horizon", type=int, default=H_DEFAULT)
    parser.add_argument("--equiv-rows", type=int, default=240,
                        help=f"selfcheck: K=12 equality rows (min {EQUIV_ROWS_MIN})")
    parser.add_argument("--equiv-episodes", type=int, default=16)
    parser.add_argument("--raw-out", default="")
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--policy-ckpt", default="",
                        help="collect: override the previous round's checkpoint")
    parser.add_argument("--mode-kind", default="stochastic",
                        choices=("greedy", "stochastic"))
    parser.add_argument("--split", default="dev", choices=("dev", "train"))
    parser.add_argument("--episodes", type=int, default=300)
    parser.add_argument("--decisions", type=int, default=DECISIONS)
    parser.add_argument("--limit-states", type=int, default=0,
                        help="collect diagnostic only: per-window cap, needs "
                             "--labels-out")
    parser.add_argument("--out", default="")
    parser.add_argument("--labels-out", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--dest", default="")
    parser.add_argument("--engine", default=ENGINE_DEFAULT)
    parser.add_argument("--data-source", default=DATA_SOURCE_DEFAULT)
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    engine_modes = ("selfcheck", "collect", "eval")
    if args.mode in engine_modes:
        v450().prepare_env()
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tag = args.tag or f"{args.mode}-{stamp}"
        args.tag = tag
        log_dir = pathlib.Path(args.work_dir) / "runs" / tag
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FH = (log_dir / "run.log").open("a", encoding="utf-8")
        v450()._LOG_FH = _LOG_FH
        v450().m432()._LOG_FH = _LOG_FH

    try:
        if args.mode == "preflight":
            return mode_preflight(args)
        if args.mode == "selfcheck":
            return mode_selfcheck(args)
        if args.mode == "collect":
            return mode_collect(args)
        if args.mode == "merge":
            return mode_merge(args)
        if args.mode == "train":
            return mode_train(args)
        if args.mode == "train-summary":
            return mode_train_summary(args)
        if args.mode == "eval":
            return mode_eval(args)
        if args.mode == "eval-merge":
            return mode_eval_merge(args)
        if args.mode == "diagnostics":
            return mode_diagnostics(args)
        if args.mode == "audit":
            return mode_audit(args)
        return mode_publish(args)
    except PipeError as exc:
        log(f"FAILED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
