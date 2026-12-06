#!/usr/bin/env python3
"""v4.5.0 CF-001 — the fork counterfactual labeller, DAgger rounds and evaluations.

What this is
------------
The executor for `Document/Update/Alpha/v4.5.0/PREREGISTRATION_CF_001.md`
(frozen 2026-11-21).  v4.3.2/v4.3.3 learned from **one episode-level scalar**
shared by 300 decisions; this arm replaces that credit assignment with a
**per-decision, per-candidate label** measured by the fork machinery itself:

    for every visited state, spawn one child per candidate, hold that candidate
    for H frames, and ask "did the deaths counter move?"  safe(c) = it did not.

Modes
-----
=================================  ================================================
``--mode selfcheck``               prereg §2.1's **labeller hard gate**: PARK at
                                   frame 8663 on window 12 and label the 18
                                   candidates with **H = 600**; the 18
                                   ``first_death_offset`` values must equal R24's
                                   bit for bit, else exit 2 (S-label: the whole
                                   round is void).
``--mode collect``                 one DAgger round: ``reset -> walk_prefix`` once
                                   per training window, then per decision
                                   ``STATE+HAZARDS -> PARK -> 18 labelled children
                                   -> QUIT each -> parent takes the behaviour
                                   action for 2 frames`` until death or 300
                                   decisions.
``--mode train``                   per-candidate BCE over the labels accumulated to
                                   that round (rounds 0..k), 18 independent
                                   sigmoids, Adam 1e-3, batch 256, **200 epochs,
                                   no early stopping, dev never read**.
``--mode eval``                    one parked parent per dev window, 300 episodes
                                   per (training seed, window); ``greedy`` =
                                   argmax sigma, ``stochastic`` = sample from
                                   ``softmax(z / T)`` with T = 1.0.
``--mode audit``                   decode every ``th08.cfg`` this run created and
                                   refuse to call the run muted unless all four
                                   audio fields are 0 (AGENTS.md §9.3).

Red lines this file keeps (imported, never re-implemented)
----------------------------------------------------------
* observation ``tools/rl/v431_arm_a.py::build_features`` (106 dims) and model
  ``v431_arm_a.Policy`` (106 -> 64 -> 18) — imported;
* the parked parent, its ``SPAWN``/``CHILD``/``QUIT`` transport, the muted
  private data dir, the prefix walk with its 2,165 recorded hashes and the
  five-assertion fidelity gate — ``tools/rl/v432_fork_arm.py`` (imported as a
  module; **not modified**);
* prefix masks and recorded hashes ``tools/rl/v431_dense_driver.py::build_masks``;
* death semantics ``touhou_rl/v420/counterfactual.py::_terminal_of`` — a first
  death is the frame where ``globals.deaths`` increments and the reported offset
  *excludes* that frame, so ``frames_executed == offset + 1``;
* the evaluation episode (spawn one child, 2 frames per decision, 300-decision
  cap, R24's death rule, always quit) is ``v432_fork_arm.run_episode`` verbatim.

Two horizons, never mixed (prereg §2.1 / §2.2)
----------------------------------------------
``H_SELFCHECK = 600``  only ``--mode selfcheck``; it is the R24 comparison.
``H_DEFAULT   = 120``  every label in ``--mode collect`` (20 decisions).
A state's label is *one* number per candidate: ``safe`` and ``alive_frames``.

``--decision-frames N`` (v7.0.0 CTRLFREQ-001, added 2026-11-22)
---------------------------------------------------------------
**Evaluation path only.**  ``DECISION_FRAMES = 2`` stays the module default and the
argument's default, so every v4.5.0/v5.x invocation reproduces its records field
for field.  ``--mode eval`` now hands the value to
``v432_fork_arm.run_episode``'s ``decision_frames``; the behaviour policy, the
observation, the 4 dev windows, the 300 episodes per window and the RNG rule
(``torch.Generator().manual_seed(seed * 1000 + 7)``, ``softmax(z / 1.0)``) are
untouched.  ``--mode collect`` deliberately keeps the frozen
:data:`DECISION_FRAMES` on the parent's own 2-frame advance and ``--mode train``
never executes a frame, so the labelling and training arithmetic of v4.5.0/§2.2
cannot move (see the RUN.md of v7.0.0).

Failure policy (fail closed)
---------------------------
* a labeler selfcheck mismatch exits 2 and voids the round (prereg S-label);
* a fidelity failure on any window exits 2 and voids the round (S-fork);
* any wire error inside a label or an episode aborts the run with rc 4 and the
  partial label file is left as ``*.partial`` — ``--mode train`` refuses to read
  anything but a completed ``.jsonl`` next to a ``status: complete`` summary,
  so a half-collected round can never be trained on;
* nothing is ever retried into a plausible-looking number.

Not in this file
----------------
* No statistics.  Rates, counts and raw per-episode rows only; the endpoint
  tests of prereg §3.1 live in the analysis pass, not here.
* No pixel arm (PARK refuses under the GL path), no parameter search, no dev
  reading during collection or training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import random
import statistics
import sys
import time
from typing import Any, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v450_cf"
PY = "/root/v400-venv/bin/python"

SCHEMA_LABEL = "v450-cf-label/1"
SCHEMA_SELFCHECK = "v450-cf-labeller-selfcheck/1"
SCHEMA_COLLECT = "v450-cf-collect/1"
SCHEMA_TRAIN = "v450-cf-train/1"
SCHEMA_EVAL = "v450-cf-eval/1"
SCHEMA_EVAL_SUMMARY = "v450-cf-eval-summary/1"
SCHEMA_AUDIT = "v450-cf-audio-audit/1"
PRODUCER = "tools/rl/v450_cf_label.py (live engine, HarnessClient role=shadow)"

ENGINE_DEFAULT = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
ENGINE_SHA256 = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
DATA_SOURCE_DEFAULT = "/root/v400-data/game"

# -- frozen geometry (prereg §1: unchanged from v4.3.2 FORK-001)
PREFIX_FRAMES = 8663          # engine frame to PARK at
TARGET_FRAME = 8664           # R24's recorded decision frame
CHECKPOINTS_IN_PREFIX = 2165  # recorded hash checkpoints at frames 1..8663
R24_SEED = 12
R24_OFFSETS: tuple[int, ...] = (
    195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520,
    391, 304,
)
R24_SOURCE = "Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json"

# -- frozen split (prereg §1: R28's qualified windows)
TRAIN_WINDOWS: tuple[int, ...] = (13, 14, 15, 16)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)

# -- frozen design (prereg §1/§2)
N_CAND = 18
DECISION_FRAMES = 2
DECISIONS = 300
HIDDEN = 64
H_SELFCHECK = 600             # §2.1 only
H_DEFAULT = 120               # §2.2, 20 decisions
H_FALLBACK = 60               # only if the measured per-state cost forces it
TRAIN_SEEDS = (0, 1, 2)
LR = 1e-3
BATCH = 256
EPOCHS = 200
TEMPERATURE = 1.0             # §2.3 stochastic evaluation only
MAX_CHILD_SLOTS = 32          # the template's hard cap (fork.cpp)
DEFAULT_TIMEOUT = 300.0

_LOG_FH: Any = None


# --------------------------------------------------------------------------- #
# errors / logging / small helpers
# --------------------------------------------------------------------------- #
class CfError(RuntimeError):
    """The run cannot continue as specified."""


def log(message: str) -> None:
    line = f"[v450] {message}"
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
    """Import a repo script by path (the tools/rl modules are scripts)."""

    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise CfError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_M432: Any = None
_ARM: Any = None


def m432():
    """``tools/rl/v432_fork_arm.py`` — imported, never modified."""

    global _M432
    if _M432 is None:
        _M432 = load_module("v432_fork_arm", REPO / "tools" / "rl" / "v432_fork_arm.py")
        _M432._LOG_FH = _LOG_FH
    return _M432


def arm_a():
    """``tools/rl/v431_arm_a.py`` — the frozen observation and model."""

    global _ARM
    if _ARM is None:
        _ARM = load_module("v431_arm_a", REPO / "tools" / "rl" / "v431_arm_a.py")
    return _ARM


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


def features_sha256(feats: Any) -> str:
    import numpy as np

    array = np.asarray(feats, dtype=np.float32)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


class Digest:
    """Ordered digest of every child reply of one state (hex, sha256)."""

    def __init__(self) -> None:
        self._h = hashlib.sha256()
        self.lines = 0

    def add(self, text: str) -> None:
        self._h.update(str(text).encode("utf-8", "replace"))
        self._h.update(b"\n")
        self.lines += 1

    def hexdigest(self) -> str:
        return self._h.hexdigest()


# --------------------------------------------------------------------------- #
# compact observation: enough to rebuild build_features() exactly, and to check it
# --------------------------------------------------------------------------- #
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


def compact_observation(state: dict[str, Any], hazards: Any) -> dict[str, Any]:
    """The exact subset ``build_features`` reads, as plain JSON numbers.

    ``build_features`` sorts the live bullets/enemies by distance to the player
    and keeps the first 12/4, so storing **that selected prefix in that order**
    is lossless: rebuilding it and letting ``build_features`` sort again produces
    the identical feature vector (verified by ``features_sha256`` at train time).
    The full ``HAZARDS`` line (12.8 KB) is deliberately not stored; 3,600 states
    would make the label files unreadable and the frozen 106-dim vector is the
    only thing training consumes.
    """

    px = float(state.get("player_x") or 0.0)
    py = float(state.get("player_y") or 0.0)

    def dist(pos: Sequence[float]) -> float:
        return (float(pos[0]) - px) ** 2 + (float(pos[1]) - py) ** 2

    live = [b for b in hazards.bullets if b.lethal]
    live.sort(key=lambda b: dist(b.position))
    bullets = [[float(b.position[0]), float(b.position[1]),
                float(b.velocity[0]), float(b.velocity[1]),
                float(b.half_width or 0.0)] for b in live[:12]]

    ents = [e for e in hazards.enemies if e.has_collision]
    ents.sort(key=lambda e: dist(e.position))
    enemies = []
    for e in ents[:4]:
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
        "state": {key: state.get(key) for key in (
            "frame", "player_x", "player_y", "player_power", "lives_remaining",
            "bombs_remaining", "graze", "deaths", "stage", "score")},
        "hazards": {
            "frame": int(getattr(hazards, "frame", 0) or 0),
            "bullet_count": int(hazards.bullet_count),
            "laser_count": int(hazards.laser_count),
            "enemy_count": int(hazards.enemy_count),
            "bullets": bullets, "enemies": enemies, "laser": laser},
        "selection": {"bullets_stored": len(bullets), "enemies_stored": len(enemies),
                      "laser_stored": 0 if laser is None else 1},
    }


def rebuild_hazards(obs: dict[str, Any]) -> Any:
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


def features_of(obs: dict[str, Any], decision: int) -> Any:
    """``build_features`` on a stored observation (the train-time recompute)."""

    feats, _detail = arm_a().build_features(
        state=obs["state"], hazards=rebuild_hazards(obs),
        decision_index=int(decision))
    return feats


# --------------------------------------------------------------------------- #
# environment / engine / data dir
# --------------------------------------------------------------------------- #
def prepare_env() -> dict[str, Any]:
    """AGENTS.md §9.3: dummy audio driver, no display, recorded for the report."""

    import os

    os.environ["SDL_AUDIODRIVER"] = "dummy"
    os.environ.pop("DISPLAY", None)
    os.environ.pop("WAYLAND_DISPLAY", None)
    return {"SDL_AUDIODRIVER": os.environ.get("SDL_AUDIODRIVER"),
            "DISPLAY": os.environ.get("DISPLAY"),
            "WAYLAND_DISPLAY": os.environ.get("WAYLAND_DISPLAY")}


def check_engine(path: str) -> dict[str, Any]:
    from touhou_rl.v400.teacher.engine import check_engine_binary

    gate = dict(check_engine_binary(path, expected=ENGINE_SHA256))
    if not gate.get("match"):
        raise CfError(f"engine sha256 mismatch: {gate}")
    return gate


def data_dir_for(root: pathlib.Path, window: int) -> pathlib.Path:
    return root / f"w{int(window)}"


def prepare_data_dir(root: pathlib.Path, window: int, source: str) -> tuple[pathlib.Path,
                                                                          dict[str, Any]]:
    dst = data_dir_for(root, window)
    info = m432().build_private_data_dir(dst, pathlib.Path(source))
    return dst, info


def masks_for(window: int) -> tuple[list[int], dict[int, str], dict[str, Any]]:
    drv = load_module("v431_dense_driver", REPO / "tools" / "rl" / "v431_dense_driver.py")
    return drv.build_masks(int(window), TARGET_FRAME)


def start_parent(*, slot: int, window: int, engine: str, data_dir: pathlib.Path,
                 log_dir: pathlib.Path) -> tuple[Any, dict[str, Any]]:
    """One parked shadow parent: start, HELLO, prefix walk, PARK, DEBUG.

    This is the per-window part of prereg §1's fidelity gate (assertions 1, 2, 3
    and 5 of FORK-001 §2).  Assertion 4 — R24's 18 constants — is the separate
    ``--mode selfcheck`` gate, which is run once before any collection and whose
    failure voids the round (prereg S-label).
    """

    m = m432()
    parent = m.ForkParent(slot=int(slot), window=int(window), engine=engine,
                          data_dir=data_dir, log_dir=log_dir,
                          timeout=DEFAULT_TIMEOUT)
    parent.start()
    gate: dict[str, Any] = {"window": int(window), "pid": parent.pid,
                            "data_dir": str(data_dir)}
    hello = parent.hello()
    gate["hello"] = hello
    gate["hello_role_shadow"] = m.fields(hello).get("role") == "shadow"
    masks, hashes, meta = masks_for(window)
    gate["source"] = meta
    prefix = parent.walk_prefix(masks, hashes, window)
    gate["prefix"] = {key: prefix[key] for key in (
        "hash_checks", "hash_mismatches", "first_mismatch", "final_frame",
        "final_step_hash", "reset_hash", "reset_hash_expected", "wall_s")}
    park = parent.park()
    gate["park_reply"] = park
    gate["park_frame"] = m.fields(park).get("frame")
    gate["park_ok"] = bool(park.startswith("OK park=1")
                           and gate["park_frame"] == str(PREFIX_FRAMES))
    debug = parent.debug()
    gate["debug_after_park"] = debug
    gate["threads_1"] = m.fields(debug).get("threads") == "1"
    gate["all_pass"] = bool(gate["hello_role_shadow"] and gate["park_ok"]
                            and gate["threads_1"]
                            and prefix["hash_checks"] == CHECKPOINTS_IN_PREFIX
                            and prefix["hash_mismatches"] == 0
                            and prefix["final_frame"] == PREFIX_FRAMES)
    if not gate["all_pass"]:
        parent.close()
        raise CfError(f"window {window}: fidelity gate failed: "
                      f"{json.dumps(gate, ensure_ascii=False)[:1500]}")
    log(f"window {window}: parent up pid={parent.pid} prefix "
        f"{prefix['hash_checks']}/{CHECKPOINTS_IN_PREFIX} checkpoints, "
        f"{prefix['hash_mismatches']} mismatches, PARK frame={gate['park_frame']}, "
        f"threads=1")
    return parent, gate


# --------------------------------------------------------------------------- #
# the labeller: 18 children, H frames each, one constant mask per child
# --------------------------------------------------------------------------- #
def label_child(parent: Any, handle: int, cand: int, mask: int, horizon: int,
                digest: Digest, *, parent_state: dict[str, Any] | None = None,
                state_frame: int | None = None) -> dict[str, Any]:
    """Hold candidate ``cand`` for up to ``horizon`` frames and report the death.

    ``safe = 1`` iff ``deaths`` did not increase inside the horizon (prereg
    §2.1); ``alive_frames`` is the number of frames executed **before** the first
    death, and ``horizon`` when there was none.  R24's rule is reused through
    ``counterfactual._terminal_of``: the reported offset excludes the death
    frame, so ``alive_frames == frames_executed - 1`` on a death.
    """

    from touhou_rl.v400.labels.state import state_from_reply
    from touhou_rl.v420 import counterfactual as cf

    m = m432()
    out: dict[str, Any] = {
        "cand": int(cand), "mask": int(mask), "handle": int(handle),
        "safe": None, "alive_frames": None, "frames_executed": 0,
        "terminal": None, "baseline_frame": None, "deaths_start": None,
        "baseline_state_equal_parent": None, "error": None, "wall_s": None}
    started = time.perf_counter()
    try:
        reading, reply = parent.child_state(handle)
        digest.add(reply)
        deaths0 = float(reading["deaths"] or 0.0)
        stage0 = int(reading["stage"] or 0)
        out["deaths_start"] = deaths0
        out["baseline_frame"] = int(reading["frame"])
        if state_frame is not None:
            out["baseline_frame_ok"] = out["baseline_frame"] == int(state_frame)
            if not out["baseline_frame_ok"]:
                raise CfError(
                    f"cand {cand}: child starts at frame {out['baseline_frame']}, "
                    f"the parked parent is at {state_frame}")
        if parent_state is not None:
            out["baseline_state_equal_parent"] = dict(reading) == dict(parent_state)
        died = False
        for index in range(1, int(horizon) + 1):
            reply = parent.child(handle, f"STEP {int(mask)} 1")
            digest.add(reply)
            step = m._step_fields(reply)
            if step["advanced"] == 1:
                out["frames_executed"] = index
            elif not (step["exited"] or step["game_over"]):
                raise CfError(f"cand {cand}: CHILD STEP advanced "
                              f"{step['advanced']} frames: {reply!r}")
            state_reply = parent.child(handle, "STATE")
            digest.add(state_reply)
            reading = cf._require_state(state_reply, state_from_reply)
            term = cf._terminal_of(
                reading, deaths_start=deaths0, stage0=stage0,
                hash_hex=(step["hash"] or ""), frame=int(reading["frame"]),
                exited=step["exited"], game_over=step["game_over"])
            if term is not None:
                out["terminal"] = str(term.get("terminal"))
                if term.get("engine_dead"):
                    died = True
                    out["alive_frames"] = int(out["frames_executed"]) - 1
                else:
                    # stage_clear: no death inside the horizon, but the segment
                    # ended.  Recorded explicitly; never silently called a death.
                    out["alive_frames"] = int(horizon)
                break
        if out["alive_frames"] is None:
            out["alive_frames"] = int(horizon)
        out["safe"] = 0 if died else 1
    except Exception as exc:                                          # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["safe"] = None
        out["alive_frames"] = None
    out["wall_s"] = round(time.perf_counter() - started, 4)
    return out


def label_state(parent: Any, *, state: dict[str, Any], horizon: int,
                park_reply: str) -> tuple[dict[str, Any], Any]:
    """One state: 18 spawns, 18 constant-mask horizons, 18 quits, one digest."""

    from touhou_rl.v420 import contracts as C

    m = m432()
    digest = Digest()
    state_frame = int(state["frame"])
    children: list[dict[str, Any]] = []
    slots: list[int] = []
    started = time.perf_counter()
    for cand in range(N_CAND):
        mask = int(C.cand_to_mask(cand))
        handle, spawn_reply = parent.spawn()
        digest.add(spawn_reply)
        slots.append(int(handle))
        run = label_child(parent, handle, cand, mask, horizon, digest,
                          parent_state=state, state_frame=state_frame)
        quit_reply = parent.quit_child(handle)
        digest.add(quit_reply)
        run["spawn_reply"] = spawn_reply
        run["quit_reply"] = quit_reply
        if run["error"] is not None:
            raise CfError(f"cand {cand} on frame {state_frame}: {run['error']}")
        children.append(run)
    wall = round(time.perf_counter() - started, 4)
    spawn_ok = sum(1 for row in children
                   if str(row["spawn_reply"]).startswith("OK spawned=1"))
    quit_ok = sum(1 for row in children if str(row["quit_reply"]) == "OK bye")
    block = {
        "park_reply": park_reply,
        "frame": state_frame,
        "horizon": int(horizon),
        "child_replies_digest": digest.hexdigest(),
        "child_reply_lines": digest.lines,
        # the label itself: index c is candidate c (prereg §2.1)
        "safe": [int(row["safe"]) for row in children],
        "alive_frames": [int(row["alive_frames"]) for row in children],
        # the audit trail of the 18 spawns/horizons/quits, in candidate order
        "children": {
            "handles": [row["handle"] for row in children],
            "masks": [row["mask"] for row in children],
            "frames_executed": [row["frames_executed"] for row in children],
            "terminals": [row["terminal"] for row in children],
            "baseline_frames": [row["baseline_frame"] for row in children],
            "wall_s": [row["wall_s"] for row in children],
            "spawn_ok": spawn_ok,
            "quit_ok": quit_ok,
            "baseline_frame_ok": sum(1 for row in children
                                     if row.get("baseline_frame_ok")),
            "baseline_state_equal_parent": sum(
                1 for row in children if row["baseline_state_equal_parent"]),
            "spawn_reply_example": children[0]["spawn_reply"] if children else None,
            "quit_reply_example": children[0]["quit_reply"] if children else None,
        },
        "label_wall_s": wall,
        "max_concurrent_children": 1,
        "child_slots_used": len(slots),
        "child_slots_cap": MAX_CHILD_SLOTS,
    }
    if spawn_ok != N_CAND or quit_ok != N_CAND:
        raise CfError(f"frame {state_frame}: {spawn_ok}/{N_CAND} spawns and "
                      f"{quit_ok}/{N_CAND} quits succeeded; every child must be "
                      f"quit before the next PARK releases the template")
    return block, children


# --------------------------------------------------------------------------- #
# behaviour policies
# --------------------------------------------------------------------------- #
def load_policy(ckpt: pathlib.Path, *, seed: int) -> Any:
    import torch

    arm = arm_a()
    path = pathlib.Path(ckpt)
    if not path.is_file():
        raise CfError(f"policy checkpoint not found: {path}")
    torch.manual_seed(int(seed))
    policy = arm.Policy(arm.feature_dim(), HIDDEN)
    policy.load_state_dict(torch.load(str(path), map_location="cpu",
                                      weights_only=True))
    policy.eval()
    return policy


def policy_action(policy: Any, feats: Any, kind: str,
                  generator: Any = None) -> int:
    """``greedy`` = argmax sigma (ties to the smallest index); ``stochastic`` = softmax."""

    import torch

    with torch.no_grad():
        logits = policy(torch.from_numpy(feats).unsqueeze(0))[0]
        if kind == "greedy":
            return int(torch.argmax(logits).item())
        if kind != "stochastic":
            raise CfError(f"unknown action kind {kind!r}")
        probs = torch.softmax(logits / TEMPERATURE, dim=-1)
        if generator is None:
            return int(torch.multinomial(probs, 1).item())
        return int(torch.multinomial(probs, 1, generator=generator).item())


# --------------------------------------------------------------------------- #
# label / summary paths
# --------------------------------------------------------------------------- #
def labels_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "labels" / f"seed{int(seed)}" / f"labels_round{int(rnd)}.jsonl"


def collect_summary_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "collect" / f"seed{int(seed)}" / f"round{int(rnd)}.json"


def ckpt_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "ckpt" / f"seed{int(seed)}" / f"round{int(rnd)}.pt"


def train_report_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "train" / f"seed{int(seed)}" / f"round{int(rnd)}.json"


def eval_path(root: pathlib.Path, seed: int, kind: str, split: str) -> pathlib.Path:
    return pathlib.Path(root) / "eval" / f"seed{int(seed)}" / f"eval_{kind}_{split}.jsonl"


# --------------------------------------------------------------------------- #
# mode: selfcheck (prereg §2.1, S-label)
# --------------------------------------------------------------------------- #
def mode_selfcheck(args: argparse.Namespace) -> int:
    """H = 600 on window 12 at frame 8663; the 18 offsets must be R24's."""

    out_path = pathlib.Path(args.out) if args.out else WORK / "labeller_selfcheck.json"
    run_dir = pathlib.Path(args.work_dir) / "runs" / (args.tag or
                                                     f"selfcheck-{time.strftime('%Y%m%d-%H%M%S')}")
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / run_dir.name
    engine = check_engine(args.engine)
    data_dir, data_info = prepare_data_dir(data_root, R24_SEED, args.data_source)
    log(f"selfcheck: data dir {data_dir} cfg muted="
        f"{data_info['cfg']['muted_four_zero']} "
        f"sha256={data_info['cfg']['sha256'][:16]}…")

    rec: dict[str, Any] = {
        "schema": SCHEMA_SELFCHECK, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.5.0/PREREGISTRATION_CF_001.md §2.1",
        "requirement": ("H = 600 on the 18 candidates at frame 8663 must reproduce "
                        "R24's first_death_offset bit for bit (S-label)"),
        "engine": engine, "engine_expected_sha256": ENGINE_SHA256,
        "data": data_info, "launch_env": prepare_env(),
        "window": R24_SEED, "park_frame_expected": PREFIX_FRAMES,
        "H": H_SELFCHECK, "reference": list(R24_OFFSETS),
        "reference_source": R24_SOURCE,
        "rows": [], "matched": 0, "all_pass": False, "error": None,
        "wall_s": None, "deviations": [],
    }
    started = time.perf_counter()
    parent = None
    try:
        parent, gate = start_parent(slot=0, window=R24_SEED, engine=args.engine,
                                    data_dir=data_dir, log_dir=run_dir)
        rec["gate"] = gate
        state, state_reply = parent.state()
        rec["parent_state"] = state
        rec["parent_state_reply"] = state_reply
        if int(state["frame"]) != PREFIX_FRAMES:
            raise CfError(f"parked parent reports frame {state['frame']}, "
                          f"expected {PREFIX_FRAMES}")
        block, children = label_state(parent, state=state, horizon=H_SELFCHECK,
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
                "first_death_offset": offset,
                "r24_offset": R24_OFFSETS[row["cand"]],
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
        rec["all_pass"] = bool(rec["matched"] == N_CAND
                               and all(row["error"] is None for row in children))
        for row in rows:
            log(f"  selfcheck cand {row['cand']:2d}: offset={row['first_death_offset']} "
                f"r24={row['r24_offset']} match={row['match']} "
                f"frames={row['frames_executed']}")
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["all_pass"] = False
    finally:
        if parent is not None:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
    rec["verdict"] = (f"PASS: labeller reproduces R24 {N_CAND}/{N_CAND} at H="
                      f"{H_SELFCHECK}" if rec["all_pass"] else
                      f"FAIL: {rec['matched']}/{N_CAND} offsets match; "
                      f"{rec['error'] or 'mismatch'}")
    write_json(out_path, rec)
    log(f"selfcheck {rec['matched']}/{N_CAND} -> {out_path} ({rec['wall_s']}s)")
    log(rec["verdict"])
    return 0 if rec["all_pass"] else 2


# --------------------------------------------------------------------------- #
# mode: collect (one DAgger round)
# --------------------------------------------------------------------------- #
def mode_collect(args: argparse.Namespace) -> int:
    from touhou_rl.v400.gym import protocol as P
    from touhou_rl.v420 import contracts as C
    from touhou_rl.v420 import counterfactual as cf

    rnd = int(args.round)
    seed = int(args.seed)
    behavior = str(args.behavior)
    horizon = int(args.horizon)
    if rnd not in (0, 1, 2):
        raise CfError(f"--round must be 0, 1 or 2, got {rnd}")
    if rnd == 0 and behavior != "random":
        raise CfError("prereg §2.2: round 0's behaviour policy is uniform random")
    if rnd > 0 and behavior != "policy":
        raise CfError(f"prereg §2.2: round {rnd}'s behaviour policy is round "
                      f"{rnd - 1}'s greedy policy")
    if args.limit_states and not args.labels_out:
        raise CfError("--limit-states is a diagnostic; it needs an explicit "
                      "--labels-out so it can never write into a production file")
    if horizon not in (H_DEFAULT, H_FALLBACK):
        raise CfError(f"prereg §2.2 fixes H = {H_DEFAULT} (fallback {H_FALLBACK}); "
                      f"got {horizon}")

    engine = check_engine(args.engine)
    policy = None
    ckpt_info = None
    if behavior == "policy":
        ckpt = (pathlib.Path(args.policy_ckpt) if args.policy_ckpt
                else ckpt_path(pathlib.Path(args.work_dir), seed, rnd - 1))
        policy = load_policy(ckpt, seed=seed)
        ckpt_info = {"path": str(ckpt), "sha256": sha256_file(ckpt)}
        log(f"behaviour policy {ckpt} sha256={ckpt_info['sha256'][:16]}… (greedy)")

    windows = TRAIN_WINDOWS
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"collect-s{seed}-r{rnd}-{stamp}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag

    labels = (pathlib.Path(args.labels_out) if args.labels_out
              else labels_path(pathlib.Path(args.work_dir), seed, rnd))
    labels.parent.mkdir(parents=True, exist_ok=True)
    partial = labels.with_suffix(labels.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    summary_path = pathlib.Path(args.summary_out) if args.summary_out else \
        collect_summary_path(pathlib.Path(args.work_dir), seed, rnd)

    rng = random.Random(seed)          # §2.2 round 0: uniform over the 18
    started = time.perf_counter()
    rec: dict[str, Any] = {
        "schema": SCHEMA_COLLECT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.5.0/PREREGISTRATION_CF_001.md §2.2",
        "round": rnd, "seed": seed, "behavior": behavior,
        "behavior_policy_ckpt": ckpt_info,
        "H": horizon, "decisions_cap": DECISIONS, "decision_frames": DECISION_FRAMES,
        "windows": list(windows), "engine": engine,
        "launch_env": prepare_env(), "labels_path": str(labels),
        "rng": {"kind": "random.Random", "seed": seed,
                "use": "round-0 behaviour actions only"},
        "status": "failed", "error": None, "windows_detail": [],
        "rows_written": 0, "survived": 0, "states_all_safe": 0,
        "states_all_unsafe": 0, "state_costs_s": [], "limit_states": int(args.limit_states),
        "wall_s": None,
    }
    rows_handle = partial.open("w", encoding="utf-8")
    parents: list[Any] = []
    try:
        for traj_index, window in enumerate(windows):
            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = prepare_data_dir(data_root, window, args.data_source)
            log(f"round {rnd} seed {seed} window {window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']} "
                f"sha256={data_info['cfg']['sha256'][:16]}…")
            parent, gate = start_parent(slot=traj_index, window=window,
                                        engine=args.engine, data_dir=data_dir,
                                        log_dir=run_dir)
            parents.append(parent)
            state, _state_reply = parent.state()
            deaths0 = float(state["deaths"] or 0.0)
            stage0 = int(state["stage"] or 0)
            window_rec: dict[str, Any] = {
                "window": int(window), "traj_index": int(traj_index),
                "gate": {key: gate[key] for key in (
                    "hello_role_shadow", "park_ok", "park_frame", "threads_1",
                    "all_pass")},
                "gate_prefix": gate["prefix"], "cfg": data_info["cfg"],
                "data_dir": str(data_dir), "states": 0,
                "decisions_executed": 0, "survived": False,
                "first_death_offset": None, "first_death_frame": None,
                "terminal": None, "frames_executed": 0,
            }
            frames_executed = 0
            died = False
            window_costs: list[float] = []
            for decision in range(DECISIONS):
                if args.limit_states and decision >= int(args.limit_states):
                    break
                hazards = P.parse_hazards_reply(parent.ask("HAZARDS"))
                feats, _detail = arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                fsha = features_sha256(feats)
                if policy is None:
                    action = int(rng.randrange(N_CAND))
                else:
                    action = policy_action(policy, feats, "greedy")
                park_reply = parent.park()
                if m432().fields(park_reply).get("frame") != str(int(state["frame"])):
                    raise CfError(
                        f"window {window} decision {decision}: PARK reports frame "
                        f"{m432().fields(park_reply).get('frame')}, the read state "
                        f"is at {state['frame']}")
                block, _children = label_state(parent, state=state, horizon=horizon,
                                               park_reply=park_reply)
                row = {
                    "schema": SCHEMA_LABEL, "round": rnd, "seed": seed,
                    "window": int(window), "traj_index": int(traj_index),
                    "state_index": int(decision), "decision": int(decision),
                    "frame": int(state["frame"]),
                    "features_sha256": fsha,
                    "safe": block["safe"], "alive_frames": block["alive_frames"],
                    "behavior": behavior, "behavior_action": int(action),
                    "behavior_mask": int(C.cand_to_mask(action)),
                    "park_reply": block["park_reply"],
                    "child_replies_digest": block["child_replies_digest"],
                    "child_reply_lines": block["child_reply_lines"],
                    "children": block["children"],
                    "child_slots_used": block["child_slots_used"],
                    "max_concurrent_children": block["max_concurrent_children"],
                    "H": int(horizon),
                    "obs": compact_observation(state, hazards),
                    "state_reply": _state_reply if decision == 0 else None,
                    "label_wall_s": block["label_wall_s"],
                }
                write_jsonl_line(rows_handle, row)
                rec["rows_written"] += 1
                window_rec["states"] += 1
                rec["state_costs_s"].append(block["label_wall_s"])
                window_costs.append(block["label_wall_s"])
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
                    reading, reply = parent.state()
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
                                          and window_rec["decisions_executed"] >= DECISIONS)
            window_rec["first_death_offset"] = (None if not died
                                               else int(frames_executed) - 1)
            window_rec["first_death_frame"] = (None if not died
                                              else PREFIX_FRAMES + int(frames_executed))
            window_rec["mean_state_cost_s"] = (
                round(statistics.fmean(window_costs), 4) if window_costs else None)
            window_rec["state_cost_s"] = quantiles(window_costs)
            rec["windows_detail"].append(window_rec)
            if window_rec["survived"]:
                rec["survived"] += 1
            log(f"round {rnd} seed {seed} window {window}: {window_rec['states']} "
                f"states, decisions={window_rec['decisions_executed']}, "
                f"survived={window_rec['survived']}, "
                f"terminal={window_rec['terminal']}")
        rec["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["status"] = "failed"
        log(f"COLLECT FAILED round {rnd} seed {seed}: {rec['error']}")
    finally:
        rows_handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
        rec["states"] = int(rec["rows_written"])
        rec["state_cost"] = quantiles(rec["state_costs_s"])
        rec["states_all_unsafe_fraction"] = (
            round(rec["states_all_unsafe"] / rec["rows_written"], 4)
            if rec["rows_written"] else None)
        rec["states_all_safe_fraction"] = (
            round(rec["states_all_safe"] / rec["rows_written"], 4)
            if rec["rows_written"] else None)
        del rec["state_costs_s"]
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
# mode: train (per-candidate BCE, fixed 200 epochs, dev never read)
# --------------------------------------------------------------------------- #
def load_labelled_rows(root: pathlib.Path, seed: int,
                       upto_round: int) -> list[dict[str, Any]]:
    """Rows of rounds 0..``upto_round``, each behind a completed collect summary."""

    rows: list[dict[str, Any]] = []
    for rnd in range(int(upto_round) + 1):
        summary_path = collect_summary_path(root, seed, rnd)
        labels = labels_path(root, seed, rnd)
        if not summary_path.is_file():
            raise CfError(f"no collect summary for seed {seed} round {rnd}: "
                          f"{summary_path}")
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        if summary.get("status") != "complete":
            raise CfError(f"seed {seed} round {rnd}: collection did not complete "
                          f"({summary.get('status')}, {summary.get('error')})")
        if not labels.is_file():
            raise CfError(f"no labels file for seed {seed} round {rnd}: {labels}")
        digest = sha256_file(labels)
        if summary.get("labels_sha256") and digest != summary["labels_sha256"]:
            raise CfError(f"seed {seed} round {rnd}: labels sha256 {digest[:16]}… "
                          f"!= the recorded {summary['labels_sha256'][:16]}…")
        count = 0
        for line in labels.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            row["_round"] = rnd
            row["_source"] = str(labels)
            rows.append(row)
            count += 1
        if count != int(summary["rows_written"]):
            raise CfError(f"seed {seed} round {rnd}: {count} label rows != the "
                          f"{summary['rows_written']} the summary recorded")
        log(f"train: seed {seed} round {rnd} -> {count} rows from {labels}")
    return rows


def mode_train(args: argparse.Namespace) -> int:
    import numpy as np
    import torch

    rnd = int(args.round)
    seed = int(args.seed)
    if rnd not in (0, 1, 2):
        raise CfError(f"--round must be 0, 1 or 2, got {rnd}")
    rows = load_labelled_rows(pathlib.Path(args.work_dir), seed, rnd)
    if not rows:
        raise CfError("no labelled rows")

    feats = np.zeros((len(rows), arm_a().feature_dim()), dtype=np.float32)
    labels = np.zeros((len(rows), N_CAND), dtype=np.float32)
    mismatched: list[int] = []
    for index, row in enumerate(rows):
        vector = features_of(row["obs"], int(row["decision"]))
        feats[index] = vector
        got = features_sha256(vector)
        if got != row["features_sha256"]:
            mismatched.append(index)
        labels[index] = np.asarray(row["safe"], dtype=np.float32)
    if mismatched:
        raise CfError(f"{len(mismatched)} of {len(rows)} rows do not reproduce "
                      f"their recorded features_sha256 (first: {mismatched[0]}); "
                      f"the observation rebuild is not exact, refusing to train")
    log(f"train: {len(rows)} states x {N_CAND} candidates, every "
        f"features_sha256 reproduced from the stored observation")

    x = torch.from_numpy(feats)
    y = torch.from_numpy(labels)
    torch.manual_seed(seed)
    arm = arm_a()
    policy = arm.Policy(arm.feature_dim(), HIDDEN)
    opt = torch.optim.Adam(policy.parameters(), lr=LR)
    loss_fn = torch.nn.BCEWithLogitsLoss()
    rng = np.random.default_rng(seed)
    epoch_losses: list[float] = []
    started = time.perf_counter()
    batch = int(BATCH)
    for epoch in range(int(EPOCHS)):
        perm = torch.from_numpy(rng.permutation(len(rows)))
        total = 0.0
        batches = 0
        policy.train()
        for start in range(0, len(rows), batch):
            index = perm[start:start + batch]
            logits = policy(x.index_select(0, index))
            loss = loss_fn(logits, y.index_select(0, index))
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * int(index.numel())
            batches += 1
        epoch_losses.append(total / len(rows))
    wall = round(time.perf_counter() - started, 3)
    policy.eval()
    with torch.no_grad():
        logits = policy(x)
        final_bce = float(torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y))
        probs = torch.sigmoid(logits)
        predicted = (probs >= 0.5).float()
        per_candidate_acc = [
            float((predicted[:, cand] == y[:, cand]).float().mean())
            for cand in range(N_CAND)]
        overall_acc = float((predicted == y).float().mean())

    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else ckpt_path(pathlib.Path(args.work_dir), seed, rnd))
    ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(policy.state_dict(), str(ckpt))
    positives = float(labels.mean())
    report: dict[str, Any] = {
        "schema": SCHEMA_TRAIN, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.5.0/PREREGISTRATION_CF_001.md §2.3",
        "seed": seed, "round": rnd,
        "rounds_used": list(range(rnd + 1)),
        "states": len(rows), "labels": int(len(rows) * N_CAND),
        "rows_by_round": {str(k): sum(1 for row in rows if row["_round"] == k)
                          for k in range(rnd + 1)},
        "rows_by_window": {str(w): sum(1 for row in rows if int(row["window"]) == w)
                           for w in TRAIN_WINDOWS},
        "positive_rate": round(positives, 6),
        "per_candidate_positive_rate": [round(float(labels[:, c].mean()), 6)
                                        for c in range(N_CAND)],
        "loss": "per-candidate BCEWithLogitsLoss, mean over batch and 18 outputs",
        "optimizer": {"name": "Adam", "lr": LR, "batch": batch,
                      "epochs": EPOCHS, "early_stopping": None,
                      "shuffle": "numpy default_rng(seed), one permutation/epoch"},
        "init": {"torch_manual_seed": seed, "hidden": HIDDEN,
                 "feature_dim": arm_a().feature_dim()},
        "epoch_losses": [round(value, 6) for value in epoch_losses],
        "loss_first_epoch": round(epoch_losses[0], 6),
        "loss_last_epoch": round(epoch_losses[-1], 6),
        "final_train_bce": round(final_bce, 6),
        "train_accuracy": round(overall_acc, 6),
        "train_accuracy_per_candidate": [round(v, 6) for v in per_candidate_acc],
        "ckpt": {"path": str(ckpt), "sha256": sha256_file(ckpt),
                 "bytes": ckpt.stat().st_size},
        "labels_sha256_verified": len(rows),
        "wall_s": wall,
        "deviations": [],
    }
    write_json(train_report_path(pathlib.Path(args.work_dir), seed, rnd), report)
    log(f"train seed {seed} round {rnd}: states={len(rows)} "
        f"loss {report['loss_first_epoch']:.4f} -> {report['loss_last_epoch']:.4f} "
        f"(BCE {report['final_train_bce']:.4f}, acc {overall_acc:.3f}) "
        f"wall={wall}s -> {ckpt} sha256={report['ckpt']['sha256'][:16]}…")
    return 0


# --------------------------------------------------------------------------- #
# mode: eval (300 episodes per (seed, window), greedy and stochastic)
# --------------------------------------------------------------------------- #
def mode_eval(args: argparse.Namespace) -> int:
    import torch

    seed = int(args.seed)
    kind = str(args.mode_kind)
    split = str(args.split)
    # v5.2.0 XLADDER-001: --decisions is a NEW switch whose default is DECISIONS
    # (300), so every v4.5.0 invocation reproduces its arithmetic bit for bit; it
    # only raises this run's episode cap (the v5.2.0 evaluation budget, 600).
    decisions = int(getattr(args, "decisions", DECISIONS))
    # v7.0.0 CTRLFREQ-001 §1: --decision-frames is a NEW switch whose default is
    # DECISION_FRAMES (2), so every earlier invocation reproduces its episodes bit
    # for bit; only --mode eval reads it (collect/train keep the frozen 2 frames).
    frames_per_decision = int(getattr(args, "decision_frames", DECISION_FRAMES))
    if frames_per_decision < 1:
        raise CfError(f"--decision-frames must be >= 1, got {frames_per_decision}")
    if kind not in ("greedy", "stochastic"):
        raise CfError(f"--mode-kind must be greedy or stochastic, got {kind!r}")
    windows = DEV_WINDOWS if split == "dev" else TRAIN_WINDOWS
    engine = check_engine(args.engine)
    ckpt = (pathlib.Path(args.ckpt) if args.ckpt
            else ckpt_path(pathlib.Path(args.work_dir), seed, 2))
    policy = load_policy(ckpt, seed=seed)
    ckpt_info = {"path": str(ckpt), "sha256": sha256_file(ckpt)}

    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"eval-{kind}-{split}-s{seed}-{stamp}"
    run_dir = pathlib.Path(args.work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(args.work_dir) / "data" / tag
    out_path = (pathlib.Path(args.out) if args.out
                else eval_path(pathlib.Path(args.work_dir), seed, kind, split))
    out_path.parent.mkdir(parents=True, exist_ok=True)

    generator = None
    if kind == "stochastic":
        generator = torch.Generator()
        generator.manual_seed(seed * 1000 + 7)

    m = m432()
    started = time.perf_counter()
    summary: dict[str, Any] = {
        "schema": SCHEMA_EVAL_SUMMARY, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.5.0/PREREGISTRATION_CF_001.md §2.3/§3.1",
        "seed": seed, "mode_kind": kind, "split": split,
        "windows": list(windows), "episodes_per_window": int(args.episodes),
        "decisions_cap": decisions,
        "decision_frames": frames_per_decision,
        "ckpt": ckpt_info, "engine": engine, "launch_env": prepare_env(),
        "temperature": TEMPERATURE if kind == "stochastic" else None,
        "sampler": ({"kind": "torch.multinomial", "generator_seed": seed * 1000 + 7}
                    if kind == "stochastic" else {"kind": "argmax"}),
        "out": str(out_path), "per_window": {}, "status": "failed",
        "error": None, "wall_s": None,
    }
    parents: list[Any] = []
    handle = out_path.open("w", encoding="utf-8")
    try:
        for slot, window in enumerate(windows):
            from touhou_rl.v420 import contracts as C

            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = prepare_data_dir(data_root, window, args.data_source)
            parent, gate = start_parent(slot=slot, window=window, engine=args.engine,
                                        data_dir=data_dir, log_dir=run_dir)
            parents.append(parent)

            def decide(state: dict[str, Any], hazards: Any, decision: int) -> tuple[int, Any]:
                feats, _detail = arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                return policy_action(policy, feats, kind, generator), None

            rows = []
            for episode in range(int(args.episodes)):
                record = m.run_episode(
                    parent, mode="eval", episode=episode, policy_seed=seed,
                    decisions=decisions, decide=decide, learn=None,
                    decision_frames=frames_per_decision)
                record.update({"schema": SCHEMA_EVAL, "seed": seed,
                               "mode_kind": kind, "split": split,
                               "ckpt_sha256": ckpt_info["sha256"]})
                record.pop("terminal_reply", None)
                write_jsonl_line(handle, record)
                rows.append(record)
                if record.get("invalid"):
                    raise CfError(f"seed {seed} window {window} episode {episode} "
                                  f"is invalid: {record.get('error')}")
                if (episode + 1) % 50 == 0:
                    done = sum(1 for row in rows if row["survived"])
                    log(f"  eval {kind} s{seed} w{window}: {episode + 1}/"
                        f"{args.episodes} episodes, survived={done}")
            survived = sum(1 for row in rows if row["survived"])
            returns = [float(row["return_decisions"]) for row in rows]
            offsets = [int(row["first_death_offset"]) for row in rows
                       if row["first_death_offset"] is not None]
            summary["per_window"][str(window)] = {
                "window": int(window), "episodes": len(rows),
                "survived": survived,
                "success_rate": round(survived / len(rows), 6) if rows else None,
                "return_decisions": quantiles(returns),
                "first_death_offset": quantiles([float(v) for v in offsets]),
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
            log(f"eval {kind} seed {seed} window {window}: survived {survived}/"
                f"{len(rows)} mean_return={summary['per_window'][str(window)]['return_decisions']['mean']}")
        summary["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        summary["error"] = f"{type(exc).__name__}: {exc}"
        summary["status"] = "failed"
        log(f"EVAL FAILED seed {seed} {kind} {split}: {summary['error']}")
    finally:
        handle.close()
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        summary["wall_s"] = round(time.perf_counter() - started, 3)
        episodes = sum(int(v["episodes"]) for v in summary["per_window"].values())
        survived = sum(int(v["survived"]) for v in summary["per_window"].values())
        summary["episodes_total"] = episodes
        summary["survived_total"] = survived
        summary["pooled_success_rate"] = (round(survived / episodes, 6)
                                          if episodes else None)
        if out_path.is_file():
            summary["out_sha256"] = sha256_file(out_path)
            summary["out_bytes"] = out_path.stat().st_size
        write_json(out_path.with_suffix(".summary.json"), summary)
    log(f"eval {kind} seed {seed} {split}: status={summary['status']} "
        f"survived={summary.get('survived_total')}/{summary.get('episodes_total')} "
        f"wall={summary['wall_s']}s -> {out_path}")
    return 0 if summary["status"] == "complete" else 4


# --------------------------------------------------------------------------- #
# mode: audit (AGENTS.md §9.3, this run's own data dirs only)
# --------------------------------------------------------------------------- #
def mode_audit(args: argparse.Namespace) -> int:
    """Decode every th08.cfg this run created.  Never touches a shared audit file."""

    root = pathlib.Path(args.work_dir)
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    cfgs = sorted((root / "data").rglob("th08.cfg")) if (root / "data").is_dir() else []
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
    payload = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0"),
        "scope": str(root / "data"),
        "shared_audit_untouched":
            "Document/Update/Alpha/v4.3.1/evidence/R14/audio_cfg_audit.json",
        "counts": {"cfg_files": len(rows), "decoded": len(ok),
                   "errors": len(rows) - len(ok), "muted": len(muted),
                   "audible": len(audible)},
        "audible": audible, "muted_paths": [row["path"] for row in muted],
        "by_root": {},
        "all_muted": bool(ok and not audible and len(ok) == len(rows)),
    }
    for row in ok:
        bucket = payload["by_root"].setdefault(row["root"], {"muted": 0, "audible": 0})
        bucket["muted" if row["muted"] else "audible"] += 1
    out = pathlib.Path(args.out) if args.out else root / "audio_audit.json"
    write_json(out, payload)
    log(f"audit: {payload['counts']} -> {out}")
    return 0 if payload["all_muted"] else 5


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v4.5.0 CF-001: fork counterfactual labeller + DAgger rounds")
    parser.add_argument("--mode", required=True,
                        choices=("selfcheck", "collect", "train", "eval", "audit"))
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0,
                        help="training seed (0/1/2): its own data RNG, init and ckpt")
    parser.add_argument("--behavior", default="random", choices=("random", "policy"),
                        help="collect: round 0 is random, rounds 1/2 the previous policy")
    parser.add_argument("--policy-ckpt", default="",
                        help="collect/eval: override the checkpoint path")
    parser.add_argument("--ckpt", default="", help="train/eval: checkpoint path")
    parser.add_argument("--horizon", type=int, default=H_DEFAULT,
                        help=f"collect only: label horizon H (prereg §2.2: {H_DEFAULT})")
    parser.add_argument("--mode-kind", default="greedy",
                        choices=("greedy", "stochastic"))
    parser.add_argument("--split", default="dev", choices=("dev", "train"))
    parser.add_argument("--episodes", type=int, default=DECISIONS)
    parser.add_argument("--decisions", type=int, default=DECISIONS,
                        help="eval only: per-episode decision cap (v5.2.0 added "
                             f"this switch; default is the frozen {DECISIONS})")
    parser.add_argument("--decision-frames", type=int, default=DECISION_FRAMES,
                        help="eval only: frames executed per decision (v7.0.0 §1's "
                             f"single factor; default is the frozen {DECISION_FRAMES}). "
                             "collect/train always keep "
                             f"{DECISION_FRAMES}")
    parser.add_argument("--limit-states", type=int, default=0,
                        help="diagnostic only: stop each window after N states; "
                             "requires --labels-out")
    parser.add_argument("--out", default="")
    parser.add_argument("--labels-out", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--engine", default=ENGINE_DEFAULT)
    parser.add_argument("--data-source", default=DATA_SOURCE_DEFAULT)
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    engine_modes = ("selfcheck", "collect", "eval")
    if args.mode in engine_modes:
        prepare_env()
    if args.mode in ("selfcheck", "collect", "eval"):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        tag = args.tag or f"{args.mode}-{stamp}"
        args.tag = tag
        log_dir = pathlib.Path(args.work_dir) / "runs" / tag
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FH = (log_dir / "run.log").open("a", encoding="utf-8")
        m432()._LOG_FH = _LOG_FH

    try:
        if args.mode == "selfcheck":
            return mode_selfcheck(args)
        if args.mode == "collect":
            return mode_collect(args)
        if args.mode == "train":
            return mode_train(args)
        if args.mode == "eval":
            return mode_eval(args)
        return mode_audit(args)
    except CfError as exc:
        log(f"FAILED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
