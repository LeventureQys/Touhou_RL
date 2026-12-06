#!/usr/bin/env python3
"""v4.8.0 HZ-001 — label horizon 240 (single scientific factor) with a **parallel** labeller.

What this is
------------
The executor for `Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md`
(FROZEN 2026-11-21).  Exactly one scientific factor moves relative to v4.5.0:

    label horizon H : 120 frames (20 decisions)  ->  240 frames (40 decisions)

plus one **implementation** change that must not move a single label:

    the 18 candidates of one state are executed **concurrently** (<= 18 live
    children behind one parked parent, round-robin) instead of one at a time.

Everything else is imported from v4.5.0, never re-implemented:

``tools/rl/v450_cf_label.py`` (sha256 pinned, refused if it changed)
    ``compact_observation`` / ``rebuild_hazards`` / ``features_of`` /
    ``features_sha256`` (the exact 106-dim observation rebuild),
    ``start_parent`` (HELLO + 2,165-checkpoint prefix walk + PARK + DEBUG, the
    five-assertion gate), ``prepare_data_dir`` (muted private data dir),
    ``load_policy`` / ``policy_action`` (greedy + softmax T = 1.0),
    ``Digest``, and — for training and evaluation — **its own CLI**, run as a
    subprocess (`--mode train`, `--mode eval`), so the BCE/Adam/batch/epoch
    loop and `run_episode` cannot drift from v4.5.0 by one line.
``tools/rl/v432_fork_arm.py`` (sha256 pinned)
    ``ForkParent``, ``SPAWN``/``CHILD``/``QUIT`` transport, ``_step_fields``,
    ``run_episode``, muted data dir, the D3 fidelity gate (also run through its
    own frozen CLI).
``touhou_rl/v420/counterfactual.py::_terminal_of`` / ``_require_state``
    the death rule of ``R24``/``C4``.
``touhou_rl/v420/contracts.py::cand_to_mask``
    candidate -> 9-bit mask.
``tools/rl/v431_arm_a.py``
    ``build_features`` (106 dims) and ``Policy(106, 64, 18)``.

Label semantics (identical to v4.5.0, prereg §1)
------------------------------------------------
For one state and candidate ``c``: spawn a child at the parked frame, hold the
constant mask ``cand_to_mask(c)`` for up to ``H`` frames, and ask whether
``globals.deaths`` moved.

    ``safe(c) = 1`` iff ``deaths`` did not increase inside the ``H`` frames;
    ``alive_frames(c)`` = number of frames executed **before** the first death,
    ``H`` when nothing died inside the horizon;
    ``frames_executed == alive_frames + 1`` on a death (the reported offset
    excludes the death frame — ``counterfactual._terminal_of``'s rule).

A ``stage_clear`` inside the horizon is *not* a death: it stops the child,
records ``terminal = "stage_clear"`` and keeps ``safe = 1`` / ``alive = H``,
exactly as v4.5.0's ``label_child`` does.

How the parallel labeller stays bit-identical (prereg §2)
---------------------------------------------------------
Each child is its own ``fork()`` of the parked template, so no child can see
another child (no shared RNG, no shared frame counter, no shared ``deaths``).
The only thing that changes is the **order of the wire commands**:

    serial   (``--parallel 1``): spawn c0 -> H x (STEP,STATE) -> QUIT c0 -> c1 ...
    parallel (``--parallel 18``): spawn c0..c17 -> per frame: 18 x STEP, then
                                  18 x STATE -> QUIT all

A candidate's own command sequence is still ``baseline STATE`` then
``(STEP, STATE)`` per frame, in that order, so its label cannot move.  This is
proved, not asserted: ``--mode parallel-check`` labels the same states with
``--parallel 1`` and ``--parallel 18`` (and, additionally, with v4.5.0's own
``label_state``) and demands per-candidate bit equality of
``safe`` / ``alive_frames`` / ``frames_executed`` / ``terminal``.

Two horizons, never mixed (prereg §1)
-------------------------------------
``H_SELFCHECK = 600``  only ``--mode selfcheck``: the R24 18/18 gate.  It is
                       **not** run at 240 (the gate is a comparison with R24's
                       recorded offsets, which are 600-frame offsets).
``--horizon``           every label in ``--mode collect`` (default **240**).

Failure policy (fail closed)
----------------------------
* a selfcheck mismatch exits 2 and voids the round (prereg S-label);
* a serial/parallel or v4.5.0/this-run label mismatch exits 3 and voids the
  round (prereg S-label);
* a fidelity failure exits 2 (S-fork);
* any wire error inside a label aborts the run with rc 4 and leaves the label
  file as ``*.partial``; every spawned child is QUIT in a ``finally`` block
  before the next PARK releases the template;
* ``--mode train`` refuses anything but a completed ``.jsonl`` behind a
  ``status: complete`` summary whose ``labels_sha256`` matches;
* nothing is ever retried into a plausible-looking number.

Not in this file
----------------
No statistics (no p-value, no interval, no verdict): rates, counts and raw
per-episode rows only.  No pixel arm, no parameter search, dev never read
during collection or training.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import random
import statistics
import subprocess
import sys
import time
from typing import Any, Sequence

REPO = pathlib.Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

WORK = REPO / ".tmp_v480_hz"
PY = "/root/v400-venv/bin/python"

V450_PATH = REPO / "tools" / "rl" / "v450_cf_label.py"
V432_PATH = REPO / "tools" / "rl" / "v432_fork_arm.py"
V450_SHA256 = "b18ce9045e19f40d193c04452bf22b6bc0ab64bfef62f1605fffdcc30772f09a"
V432_SHA256 = "ae43ec9c63fdf03a4672e511d929dbf8af94cb8ce70bf6219c4a93b014df547b"

SCHEMA_LABEL = "v480-hz-label/1"
SCHEMA_SELFCHECK = "v480-hz-labeller-selfcheck/1"
SCHEMA_PARALLEL = "v480-hz-parallel-vs-serial/1"
SCHEMA_COLLECT = "v480-hz-collect/1"
SCHEMA_STATS = "v480-hz-labels-stats/1"
SCHEMA_AUDIT = "v480-hz-audio-audit/1"
SCHEMA_PUBLISH = "v480-hz-publish/1"
PRODUCER = "tools/rl/v480_hz_label.py (live engine, HarnessClient role=shadow)"

ENGINE_DEFAULT = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern"
ENGINE_SHA256 = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"
DATA_SOURCE_DEFAULT = "/root/v400-data/game"

# -- frozen geometry (prereg §1: unchanged from v4.3.2/v4.5.0)
PREFIX_FRAMES = 8663
TARGET_FRAME = 8664
CHECKPOINTS_IN_PREFIX = 2165
R24_SEED = 12
R24_OFFSETS: tuple[int, ...] = (
    195, 124, 58, 306, 286, 201, 315, 310, 176, 256, 118, 60, 361, 286, 269, 520,
    391, 304,
)
R24_SOURCE = "Document/Update/Alpha/v4.3.1/evidence/R24/c4_dense.json"

# -- frozen split (prereg §1: R28's qualified windows)
TRAIN_WINDOWS: tuple[int, ...] = (13, 14, 15, 16)
DEV_WINDOWS: tuple[int, ...] = (11, 12, 17, 18)

# -- the one factor that moves, and the implementation knob (prereg §2)
H_DEFAULT = 240
H_SELFCHECK = 600
PARALLEL_DEFAULT = 18
MAX_PARALLEL = 18          # prereg §2: at most 18 children alive at one time
MAX_CHILD_SLOTS = 32       # the template's hard cap (fork.cpp)

# -- unchanged design (asserted equal to v4.5.0's module at import time)
N_CAND = 18
DECISION_FRAMES = 2
DECISIONS = 300
HIDDEN = 64
LR = 1e-3
BATCH = 256
EPOCHS = 200
TEMPERATURE = 1.0
TRAIN_SEEDS = (0, 1, 2)
DEFAULT_TIMEOUT = 300.0

EVIDENCE = REPO / "Document" / "Update" / "Alpha" / "v4.8.0" / "evidence" / "HZ"

_LOG_FH: Any = None


# --------------------------------------------------------------------------- #
# errors / logging / helpers
# --------------------------------------------------------------------------- #
class HzError(RuntimeError):
    """The run cannot continue as specified."""


def log(message: str) -> None:
    line = f"[v480] {message}"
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
        raise HzError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_V450: Any = None


def v450():
    """``tools/rl/v450_cf_label.py`` — imported, sha256 pinned, never modified."""

    global _V450
    if _V450 is None:
        got = sha256_file(V450_PATH)
        if got != V450_SHA256:
            raise HzError(f"tools/rl/v450_cf_label.py sha256 {got} != the frozen "
                          f"{V450_SHA256}; this executor's label semantics are "
                          f"defined against that exact file, refusing to run")
        _V450 = load_module("v450_cf_label", V450_PATH)
        _V450._LOG_FH = _LOG_FH
    return _V450


def check_frozen_modules() -> dict[str, Any]:
    """Pin both imported modules; the constants must equal v4.5.0's."""

    got432 = sha256_file(V432_PATH)
    if got432 != V432_SHA256:
        raise HzError(f"tools/rl/v432_fork_arm.py sha256 {got432} != the frozen "
                      f"{V432_SHA256}; refusing to run")
    mod = v450()
    wanted = {"H_DEFAULT": (mod.H_DEFAULT, 120), "N_CAND": (mod.N_CAND, N_CAND),
              "DECISION_FRAMES": (mod.DECISION_FRAMES, DECISION_FRAMES),
              "DECISIONS": (mod.DECISIONS, DECISIONS), "HIDDEN": (mod.HIDDEN, HIDDEN),
              "LR": (mod.LR, LR), "BATCH": (mod.BATCH, BATCH),
              "EPOCHS": (mod.EPOCHS, EPOCHS), "TEMPERATURE": (mod.TEMPERATURE, TEMPERATURE),
              "PREFIX_FRAMES": (mod.PREFIX_FRAMES, PREFIX_FRAMES),
              "R24_SEED": (mod.R24_SEED, R24_SEED),
              "TRAIN_WINDOWS": (tuple(mod.TRAIN_WINDOWS), TRAIN_WINDOWS),
              "DEV_WINDOWS": (tuple(mod.DEV_WINDOWS), DEV_WINDOWS),
              "R24_OFFSETS": (tuple(mod.R24_OFFSETS), R24_OFFSETS)}
    drift = {key: {"v450": pair[0], "v480": pair[1]}
             for key, pair in wanted.items() if pair[0] != pair[1]}
    if drift:
        raise HzError(f"the frozen design drifted from v4.5.0: {drift}")
    return {"v450_sha256": V450_SHA256, "v432_sha256": V432_SHA256,
            "v450_horizon": mod.H_DEFAULT, "v480_horizon": H_DEFAULT,
            "v450_constants_equal": True,
            "engine_expected_sha256": ENGINE_SHA256}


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


def attach_log() -> None:
    global _V450
    if _V450 is not None:
        _V450._LOG_FH = _LOG_FH
        if _V450._M432 is not None:
            _V450._M432._LOG_FH = _LOG_FH


# --------------------------------------------------------------------------- #
# the parallel labeller (prereg §2: same label, different wire order)
# --------------------------------------------------------------------------- #
def _new_child_run(cand: int, handle: int, mask: int) -> dict[str, Any]:
    return {
        "cand": int(cand), "mask": int(mask), "handle": int(handle),
        "safe": None, "alive_frames": None, "frames_executed": 0,
        "terminal": None, "baseline_frame": None, "deaths_start": None,
        "stage0": None, "baseline_state_equal_parent": None,
        "baseline_frame_ok": None, "died": False, "error": None,
        "wall_s": None, "spawn_reply": None, "quit_reply": None,
        "first_frame_after_quit": None,
    }


def label_state_parallel(parent: Any, *, state: dict[str, Any], horizon: int,
                         park_reply: str, parallel: int) -> tuple[dict[str, Any], Any]:
    """One state labelled with at most ``parallel`` children alive at one time.

    ``parallel == 1`` reproduces v4.5.0's serial order exactly (spawn -> H x
    (STEP, STATE) -> QUIT, one candidate at a time); ``parallel == 18`` spawns
    all 18 first and then advances them round-robin, one frame each per round.
    Both paths run the **same** per-candidate command sequence.
    """

    from touhou_rl.v400.labels.state import state_from_reply
    from touhou_rl.v420 import counterfactual as cf
    from touhou_rl.v420 import contracts as C

    m = v450().m432()
    digest = v450().Digest()
    state_frame = int(state["frame"])
    parallel = max(1, min(int(parallel), MAX_PARALLEL, N_CAND))
    horizon = int(horizon)
    runs: list[dict[str, Any] | None] = [None] * N_CAND
    started = time.perf_counter()
    commands_before = parent.child_commands
    max_live = 0

    for start in range(0, N_CAND, parallel):
        batch = list(range(start, min(start + parallel, N_CAND)))
        spawned: dict[int, int] = {}
        try:
            # ---- 1. spawn every candidate of this batch, then read its baseline
            for cand in batch:
                handle, spawn_reply = parent.spawn()
                spawned[cand] = int(handle)
                digest.add(spawn_reply)
                run = _new_child_run(cand, handle, int(C.cand_to_mask(cand)))
                run["spawn_reply"] = spawn_reply
                run["_t0"] = time.perf_counter()
                runs[cand] = run
                reading, reply = parent.child_state(handle)
                digest.add(reply)
                run["deaths_start"] = float(reading["deaths"] or 0.0)
                run["stage0"] = int(reading["stage"] or 0)
                run["baseline_frame"] = int(reading["frame"])
                run["baseline_frame_ok"] = run["baseline_frame"] == state_frame
                run["baseline_state_equal_parent"] = dict(reading) == dict(state)
                if not run["baseline_frame_ok"]:
                    raise HzError(
                        f"cand {cand}: child starts at frame {run['baseline_frame']}, "
                        f"the parked parent is at {state_frame}")
            max_live = max(max_live, len(batch))

            # ---- 2. round-robin: one frame per live child per round
            live = set(batch)
            for index in range(1, horizon + 1):
                if not live:
                    break
                steps: dict[int, dict[str, Any]] = {}
                for cand in sorted(live):
                    reply = parent.child(spawned[cand],
                                         f"STEP {runs[cand]['mask']} 1")
                    digest.add(reply)
                    step = m._step_fields(reply)
                    if step["advanced"] == 1:
                        runs[cand]["frames_executed"] = index
                    elif not (step["exited"] or step["game_over"]):
                        raise HzError(f"cand {cand}: CHILD STEP advanced "
                                      f"{step['advanced']} frames: {reply!r}")
                    steps[cand] = step
                for cand in sorted(live):
                    state_reply = parent.child(spawned[cand], "STATE")
                    digest.add(state_reply)
                    reading = cf._require_state(state_reply, state_from_reply)
                    term = cf._terminal_of(
                        reading, deaths_start=runs[cand]["deaths_start"],
                        stage0=runs[cand]["stage0"],
                        hash_hex=(steps[cand]["hash"] or ""),
                        frame=int(reading["frame"]), exited=steps[cand]["exited"],
                        game_over=steps[cand]["game_over"])
                    if term is not None:
                        runs[cand]["terminal"] = str(term.get("terminal"))
                        if term.get("engine_dead"):
                            runs[cand]["died"] = True
                            runs[cand]["alive_frames"] = int(
                                runs[cand]["frames_executed"]) - 1
                        else:
                            # stage_clear: the segment ended, no death inside H.
                            runs[cand]["alive_frames"] = int(horizon)
                        live.discard(cand)
            for cand in batch:
                run = runs[cand]
                if run["alive_frames"] is None:
                    run["alive_frames"] = int(horizon)
                run["safe"] = 0 if run["died"] else 1
        finally:
            # ---- 3. every spawned child is QUIT before the next PARK releases
            #         the template (prereg §2; a leaked child would be orphaned)
            for cand in sorted(spawned):
                reply = parent.quit_child(spawned[cand])
                digest.add(reply)
                run = runs[cand]
                if run is not None:
                    run["quit_reply"] = reply
                    if run.get("_t0") is not None:
                        run["wall_s"] = round(time.perf_counter() - run.pop("_t0"), 4)

    wall = round(time.perf_counter() - started, 4)
    children = [runs[cand] for cand in range(N_CAND)]
    if any(run is None for run in children):
        raise HzError(f"frame {state_frame}: a candidate run is missing")
    spawn_ok = sum(1 for run in children
                   if str(run["spawn_reply"]).startswith("OK spawned=1"))
    quit_ok = sum(1 for run in children if str(run["quit_reply"]) == "OK bye")
    block = {
        "park_reply": park_reply,
        "frame": state_frame,
        "horizon": int(horizon),
        "parallel": int(parallel),
        "child_replies_digest": digest.hexdigest(),
        "child_reply_lines": digest.lines,
        # the label itself: index c is candidate c (prereg §1)
        "safe": [int(run["safe"]) for run in children],
        "alive_frames": [int(run["alive_frames"]) for run in children],
        # audit trail of the 18 spawns/horizons/quits, in candidate order
        "children": {
            "handles": [run["handle"] for run in children],
            "masks": [run["mask"] for run in children],
            "frames_executed": [run["frames_executed"] for run in children],
            "terminals": [run["terminal"] for run in children],
            "baseline_frames": [run["baseline_frame"] for run in children],
            "wall_s": [run["wall_s"] for run in children],
            "spawn_ok": spawn_ok,
            "quit_ok": quit_ok,
            "baseline_frame_ok": sum(1 for run in children
                                     if run.get("baseline_frame_ok")),
            "baseline_state_equal_parent": sum(
                1 for run in children if run["baseline_state_equal_parent"]),
            "spawn_reply_example": children[0]["spawn_reply"],
            "quit_reply_example": children[0]["quit_reply"],
        },
        "label_wall_s": wall,
        "max_concurrent_children": int(max_live),
        "child_slots_used": N_CAND,
        "child_slots_cap": MAX_CHILD_SLOTS,
        "child_commands": int(parent.child_commands) - int(commands_before),
    }
    if spawn_ok != N_CAND or quit_ok != N_CAND:
        raise HzError(f"frame {state_frame}: {spawn_ok}/{N_CAND} spawns and "
                      f"{quit_ok}/{N_CAND} quits succeeded; every child must be "
                      f"quit before the next PARK releases the template")
    return block, children


def label_signature(block_or_children: Any, index: int | None = None) -> dict[str, Any]:
    """The comparable part of a label: safe / alive_frames / frames_executed / terminal."""

    if isinstance(block_or_children, dict):
        return {"safe": list(block_or_children["safe"]),
                "alive_frames": list(block_or_children["alive_frames"]),
                "frames_executed": list(block_or_children["children"]["frames_executed"]),
                "terminals": list(block_or_children["children"]["terminals"])}
    raise HzError("label_signature expects a label block")


def labels_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return all(left[key] == right[key] for key in
               ("safe", "alive_frames", "frames_executed", "terminals"))


# --------------------------------------------------------------------------- #
# environment / engine / data dirs (all imported from v4.5.0)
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
        raise HzError(f"engine sha256 mismatch: {gate}")
    return gate


def labels_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "labels" / f"seed{int(seed)}" / f"labels_round{int(rnd)}.jsonl"


def collect_summary_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "collect" / f"seed{int(seed)}" / f"round{int(rnd)}.json"


def train_report_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "train" / f"seed{int(seed)}" / f"round{int(rnd)}.json"


def ckpt_path(root: pathlib.Path, seed: int, rnd: int) -> pathlib.Path:
    return pathlib.Path(root) / "ckpt" / f"seed{int(seed)}" / f"round{int(rnd)}.pt"


def eval_path(root: pathlib.Path, seed: int, kind: str, split: str) -> pathlib.Path:
    return pathlib.Path(root) / "eval" / f"seed{int(seed)}" / f"eval_{kind}_{split}.jsonl"


def _run_dir(work_dir: pathlib.Path, tag: str) -> tuple[pathlib.Path, pathlib.Path]:
    run_dir = pathlib.Path(work_dir) / "runs" / tag
    run_dir.mkdir(parents=True, exist_ok=True)
    data_root = pathlib.Path(work_dir) / "data" / tag
    return run_dir, data_root


# --------------------------------------------------------------------------- #
# mode: selfcheck (prereg §1: the R24 gate, H = 600, never 240)
# --------------------------------------------------------------------------- #
def mode_selfcheck(args: argparse.Namespace) -> int:
    """H = 600 on window 12 at frame 8663: the 18 offsets must be R24's."""

    work = pathlib.Path(args.work_dir)
    out_path = pathlib.Path(args.out) if args.out else work / "labeller_selfcheck.json"
    tag = args.tag or "selfcheck-h600"
    run_dir, data_root = _run_dir(work, tag)
    engine = check_engine(args.engine)
    data_dir, data_info = v450().prepare_data_dir(data_root, R24_SEED, args.data_source)
    log(f"selfcheck: data dir {data_dir} cfg muted="
        f"{data_info['cfg']['muted_four_zero']} "
        f"sha256={data_info['cfg']['sha256'][:16]}…")

    parallel = int(args.parallel)
    if not 1 <= parallel <= MAX_PARALLEL:
        raise HzError(f"--parallel must be 1..{MAX_PARALLEL}, got {parallel}")
    rec: dict[str, Any] = {
        "schema": SCHEMA_SELFCHECK, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1/§3.3",
        "requirement": ("H = 600 on the 18 candidates at frame 8663 must reproduce "
                        "R24's first_death_offset bit for bit (S-label). The gate "
                        "is a 600-frame comparison; H = 240 is never used here."),
        "implementation": "v4.8.0 parallel labeller (label_state_parallel)",
        "modules": {"v450_sha256": V450_SHA256, "v432_sha256": V432_SHA256},
        "engine": engine, "data": data_info, "launch_env": prepare_env(),
        "window": R24_SEED, "park_frame_expected": PREFIX_FRAMES,
        "H": H_SELFCHECK, "parallel": parallel, "reference": list(R24_OFFSETS),
        "reference_source": R24_SOURCE,
        "rows": [], "matched": 0, "all_pass": False, "error": None,
        "wall_s": None, "deviations": [],
    }
    started = time.perf_counter()
    parent = None
    try:
        parent, gate = v450().start_parent(slot=0, window=R24_SEED, engine=args.engine,
                                           data_dir=data_dir, log_dir=run_dir)
        rec["gate"] = gate
        state, state_reply = parent.state()
        rec["parent_state"] = state
        rec["parent_state_reply"] = state_reply
        if int(state["frame"]) != PREFIX_FRAMES:
            raise HzError(f"parked parent reports frame {state['frame']}, "
                          f"expected {PREFIX_FRAMES}")
        started_label = time.perf_counter()
        block, children = label_state_parallel(
            parent, state=state, horizon=H_SELFCHECK,
            park_reply=gate["park_reply"], parallel=parallel)
        rec["block"] = {key: block[key] for key in (
            "park_reply", "frame", "horizon", "parallel", "child_replies_digest",
            "child_reply_lines", "safe", "alive_frames", "label_wall_s",
            "max_concurrent_children", "child_slots_used", "child_slots_cap",
            "child_commands")}
        rec["labelling_wall_s"] = round(time.perf_counter() - started_label, 4)
        rows = []
        for run in children:
            offset = run["alive_frames"] if run["safe"] == 0 else None
            rows.append({
                "cand": run["cand"], "mask": run["mask"], "handle": run["handle"],
                "first_death_offset": offset,
                "r24_offset": R24_OFFSETS[run["cand"]],
                "match": offset == R24_OFFSETS[run["cand"]],
                "alive_frames": run["alive_frames"], "safe": run["safe"],
                "frames_executed": run["frames_executed"],
                "terminal": run["terminal"], "baseline_frame": run["baseline_frame"],
                "baseline_state_equal_parent": run["baseline_state_equal_parent"],
                "spawn_reply": run["spawn_reply"], "quit_reply": run["quit_reply"],
                "error": run["error"], "wall_s": run["wall_s"]})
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
    rec["verdict"] = (f"PASS: the v4.8.0 parallel labeller reproduces R24 "
                      f"{N_CAND}/{N_CAND} at H={H_SELFCHECK} (parallel="
                      f"{parallel})" if rec["all_pass"] else
                      f"FAIL: {rec['matched']}/{N_CAND} offsets match; "
                      f"{rec['error'] or 'mismatch'}")
    write_json(out_path, rec)
    log(f"selfcheck {rec['matched']}/{N_CAND} -> {out_path} ({rec['wall_s']}s)")
    log(rec["verdict"])
    return 0 if rec["all_pass"] else 2


def mode_selfcheck_v450(args: argparse.Namespace) -> int:
    """v4.5.0's own ``--mode selfcheck`` (H = 600), run as a subprocess.

    This is the second half of the S-label gate: the frozen path itself must
    still reproduce R24 from this run's private data dir, so the gate cannot be
    passed by a mistake in the new file's selfcheck harness.
    """

    work = pathlib.Path(args.work_dir)
    out_path = (pathlib.Path(args.out) if args.out
                else work / "labeller_selfcheck_v450.json")
    tag = args.tag or "selfcheck-v450-h600"
    sub_work = work / "v450_selfcheck"
    sub_work.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(V450_PATH), "--mode", "selfcheck",
           "--work-dir", str(sub_work), "--out", str(out_path),
           "--engine", args.engine, "--data-source", args.data_source,
           "--tag", tag]
    log(f"v4.5.0 selfcheck: {' '.join(cmd)}")
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = round(time.perf_counter() - started, 3)
    tail = (proc.stdout or "").strip().splitlines()[-6:]
    for line in tail:
        log(f"  | {line}")
    rec: dict[str, Any] = {
        "schema": SCHEMA_SELFCHECK, "producer": "tools/rl/v450_cf_label.py --mode selfcheck",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1",
        "requirement": "the frozen v4.5.0 labeller itself must reproduce R24 18/18 at H = 600",
        "command": cmd, "rc": proc.returncode, "wall_s": wall,
        "stdout_tail": tail, "stderr_tail": (proc.stderr or "").strip().splitlines()[-6:],
        "out": str(out_path), "all_pass": False,
    }
    if out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        rec["matched"] = cached.get("matched")
        rec["all_pass"] = bool(cached.get("all_pass"))
        rec["selfcheck_sha256"] = sha256_file(out_path)
    write_json(out_path.with_name("labeller_selfcheck_v450_wrapper.json"), rec)
    log(f"v4.5.0 selfcheck rc={proc.returncode} all_pass={rec['all_pass']} "
        f"({wall}s)")
    return 0 if (proc.returncode == 0 and rec["all_pass"]) else 2


# --------------------------------------------------------------------------- #
# mode: parallel-check (prereg §2: serial vs parallel tags, >= 20 states)
# --------------------------------------------------------------------------- #
def mode_parallel_check(args: argparse.Namespace) -> int:
    """Label the same states with --parallel 1, --parallel 18 and v4.5.0 serial."""

    work = pathlib.Path(args.work_dir)
    out_path = (pathlib.Path(args.out) if args.out
                else work / "parallel_vs_serial_tags.json")
    tag = args.tag or "parallel-check"
    run_dir, data_root = _run_dir(work, tag)
    engine = check_engine(args.engine)
    horizon = int(args.horizon)
    want = int(args.states)
    parallel = int(args.parallel)
    if want < 20:
        raise HzError(f"prereg §2 requires >= 20 states, got {want}")
    if not 2 <= parallel <= MAX_PARALLEL:
        raise HzError(f"the comparison needs 2 <= --parallel <= {MAX_PARALLEL}")
    with_v450 = not args.no_v450_serial

    windows = [int(part) for part in str(args.windows).split(",") if part.strip()]
    rng = random.Random(args.compare_seed)
    rec: dict[str, Any] = {
        "schema": SCHEMA_PARALLEL, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §2",
        "requirement": ("the same implementation with --parallel 1 and --parallel "
                        f"{parallel} must produce bit-identical labels for >= 20 "
                        "states; additionally compared against v4.5.0's own "
                        "label_state"),
        "horizon": horizon, "parallel": parallel, "states_requested": want,
        "compare_seed": int(args.compare_seed), "windows": windows,
        "engine": engine, "modules": {"v450_sha256": V450_SHA256,
                                      "v432_sha256": V432_SHA256},
        "launch_env": prepare_env(), "comparison": ["safe", "alive_frames",
                                                   "frames_executed", "terminals"],
        "rows": [], "states_checked": 0, "states_identical": 0,
        "states_v450_checked": 0, "states_v450_identical": 0,
        "label_pairs": 0, "identical_labels": 0,
        "v450_label_pairs": 0, "v450_identical_labels": 0,
        "all_identical": False, "status": "failed", "error": None, "wall_s": None,
    }
    started = time.perf_counter()
    parents: list[Any] = []
    try:
        for traj_index, window in enumerate(windows):
            if rec["states_checked"] >= want:
                break
            data_dir, data_info = v450().prepare_data_dir(data_root, window,
                                                         args.data_source)
            log(f"parallel-check window {window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']}")
            parent, gate = v450().start_parent(
                slot=traj_index, window=window, engine=args.engine,
                data_dir=data_dir, log_dir=run_dir)
            parents.append(parent)
            from touhou_rl.v420 import contracts as C
            from touhou_rl.v420 import counterfactual as cf

            state, _reply = parent.state()
            deaths0 = float(state["deaths"] or 0.0)
            stage0 = int(state["stage"] or 0)
            died = False
            local_index = 0
            while rec["states_checked"] < want and not died:
                cand = int(rng.randrange(N_CAND))
                mask = int(C.cand_to_mask(cand))
                park_reply = parent.park()
                if v450().m432().fields(park_reply).get("frame") != str(int(state["frame"])):
                    raise HzError(f"window {window} state {local_index}: PARK frame "
                                  f"mismatch")
                frame = int(state["frame"])
                block_serial, _ = label_state_parallel(
                    parent, state=state, horizon=horizon, park_reply=park_reply,
                    parallel=1)
                block_parallel, _ = label_state_parallel(
                    parent, state=state, horizon=horizon, park_reply=park_reply,
                    parallel=parallel)
                sig_s = label_signature(block_serial)
                sig_p = label_signature(block_parallel)
                same = labels_equal(sig_s, sig_p)
                row: dict[str, Any] = {
                    "state_index": int(rec["states_checked"]),
                    "window": int(window), "local_index": int(local_index),
                    "frame": int(frame), "park_reply": park_reply,
                    "horizon": int(horizon), "parallel": int(parallel),
                    "serial": sig_s, "parallel_18": sig_p,
                    "identical": bool(same),
                    "serial_wall_s": block_serial["label_wall_s"],
                    "parallel_wall_s": block_parallel["label_wall_s"],
                    "serial_child_commands": block_serial["child_commands"],
                    "parallel_child_commands": block_parallel["child_commands"],
                    "serial_max_concurrent_children":
                        block_serial["max_concurrent_children"],
                    "parallel_max_concurrent_children":
                        block_parallel["max_concurrent_children"],
                }
                if with_v450:
                    v450_block, _ = v450().label_state(
                        parent, state=state, horizon=horizon,
                        park_reply=park_reply)
                    sig_v = label_signature(
                        {"safe": v450_block["safe"],
                         "alive_frames": v450_block["alive_frames"],
                         "children": v450_block["children"]})
                    row["v450_serial"] = sig_v
                    row["v450_serial_identical_to_this_serial"] = bool(
                        labels_equal(sig_v, sig_s))
                    row["v450_serial_identical_to_this_parallel"] = bool(
                        labels_equal(sig_v, sig_p))
                    row["v450_wall_s"] = v450_block["label_wall_s"]
                    rec["states_v450_checked"] += 1
                    rec["v450_label_pairs"] += N_CAND
                    rec["v450_identical_labels"] += sum(
                        1 for cand in range(N_CAND)
                        if sig_v["safe"][cand] == sig_s["safe"][cand]
                        and sig_v["alive_frames"][cand] == sig_s["alive_frames"][cand])
                    if row["v450_serial_identical_to_this_parallel"]:
                        rec["states_v450_identical"] += 1
                rec["rows"].append(row)
                rec["states_checked"] += 1
                rec["label_pairs"] += N_CAND
                if same:
                    rec["states_identical"] += 1
                    rec["identical_labels"] += N_CAND
                else:
                    rec["identical_labels"] += sum(
                        1 for c in range(N_CAND)
                        if sig_s["safe"][c] == sig_p["safe"][c]
                        and sig_s["alive_frames"][c] == sig_p["alive_frames"][c])
                log(f"  state {rec['states_checked']:2d} w{window} frame {frame}: "
                    f"identical={same} serial={row['serial_wall_s']}s "
                    f"parallel={row['parallel_wall_s']}s "
                    f"(max_live {block_serial['max_concurrent_children']} -> "
                    f"{block_parallel['max_concurrent_children']})")
                local_index += 1
                # advance the parked parent with one uniform-random behaviour
                # action (2 frames), exactly like v4.5.0's round 0
                for _frame in range(DECISION_FRAMES):
                    step = parent.step(mask)
                    reading, _r = parent.state()
                    term = cf._terminal_of(
                        reading, deaths_start=deaths0, stage0=stage0,
                        hash_hex=(step["hash"] or ""), frame=int(reading["frame"]),
                        exited=step["exited"], game_over=step["game_over"])
                    state = reading
                    if term is not None:
                        died = True
                        break
                if died:
                    log(f"  window {window}: the walked parent died after "
                        f"{local_index} states")
        rec["status"] = "complete"
    except Exception as exc:                                          # noqa: BLE001
        rec["error"] = f"{type(exc).__name__}: {exc}"
        rec["status"] = "failed"
        log(f"PARALLEL-CHECK FAILED: {rec['error']}")
    finally:
        for parent in parents:
            try:
                parent.close()
            except Exception:                                         # noqa: BLE001
                pass
        rec["wall_s"] = round(time.perf_counter() - started, 3)
        serial_costs = [row["serial_wall_s"] for row in rec["rows"]]
        parallel_costs = [row["parallel_wall_s"] for row in rec["rows"]]
        v450_costs = [row["v450_wall_s"] for row in rec["rows"] if "v450_wall_s" in row]
        rec["cost"] = {
            "serial": quantiles(serial_costs),
            "parallel": quantiles(parallel_costs),
            "v450_serial": quantiles(v450_costs),
            "speedup_serial_over_parallel": (
                round(statistics.fmean(serial_costs) / statistics.fmean(parallel_costs), 3)
                if serial_costs and parallel_costs
                and statistics.fmean(parallel_costs) > 0 else None),
        }
        rec["all_identical"] = bool(
            rec["status"] == "complete"
            and rec["states_checked"] >= want
            and rec["states_identical"] == rec["states_checked"]
            and (not with_v450
                 or rec["states_v450_identical"] == rec["states_v450_checked"]))
        rec["verdict"] = (
            f"PASS: {rec['states_identical']}/{rec['states_checked']} states "
            f"bit-identical between --parallel 1 and --parallel {parallel}"
            + (f"; v4.5.0's own label_state also identical on "
               f"{rec['states_v450_identical']}/{rec['states_v450_checked']}"
               if with_v450 else "")
            if rec["all_identical"] else
            f"FAIL: {rec['states_identical']}/{rec['states_checked']} identical, "
            f"v4.5.0 {rec['states_v450_identical']}/{rec['states_v450_checked']}; "
            f"{rec['error'] or 'a label differs'}")
    write_json(out_path, rec)
    log(f"parallel-check -> {out_path}")
    log(rec["verdict"])
    if rec["status"] != "complete":
        return 4
    return 0 if rec["all_identical"] else 3


# --------------------------------------------------------------------------- #
# mode: collect (one DAgger round; v4.5.0's loop, parallel labeller)
# --------------------------------------------------------------------------- #
def mode_collect(args: argparse.Namespace) -> int:
    from touhou_rl.v400.gym import protocol as P
    from touhou_rl.v420 import contracts as C
    from touhou_rl.v420 import counterfactual as cf

    mod = v450()
    work = pathlib.Path(args.work_dir)
    rnd = int(args.round)
    seed = int(args.seed)
    behavior = str(args.behavior)
    horizon = int(args.horizon)
    parallel = int(args.parallel)
    if rnd not in (0, 1, 2):
        raise HzError(f"--round must be 0, 1 or 2, got {rnd}")
    if rnd == 0 and behavior != "random":
        raise HzError("prereg §1: round 0's behaviour policy is uniform random")
    if rnd > 0 and behavior != "policy":
        raise HzError(f"prereg §1: round {rnd}'s behaviour policy is round "
                      f"{rnd - 1}'s greedy policy")
    if not 1 <= horizon <= 100000:
        raise HzError(f"--horizon must be 1..100000, got {horizon}")
    if not 1 <= parallel <= MAX_PARALLEL:
        raise HzError(f"--parallel must be 1..{MAX_PARALLEL}, got {parallel}")
    if args.limit_states and not args.labels_out:
        raise HzError("--limit-states is a diagnostic; it needs an explicit "
                      "--labels-out so it can never write into a production file")

    engine = check_engine(args.engine)
    policy = None
    ckpt_info = None
    if behavior == "policy":
        ckpt = (pathlib.Path(args.policy_ckpt) if args.policy_ckpt
                else ckpt_path(work, seed, rnd - 1))
        policy = mod.load_policy(ckpt, seed=seed)
        ckpt_info = {"path": str(ckpt), "sha256": sha256_file(ckpt)}
        log(f"behaviour policy {ckpt} sha256={ckpt_info['sha256'][:16]}… (greedy)")

    windows = TRAIN_WINDOWS
    stamp = time.strftime("%Y%m%d-%H%M%S")
    tag = args.tag or f"collect-s{seed}-r{rnd}-{stamp}"
    run_dir, data_root = _run_dir(work, tag)

    labels = (pathlib.Path(args.labels_out) if args.labels_out
              else labels_path(work, seed, rnd))
    labels.parent.mkdir(parents=True, exist_ok=True)
    partial = labels.with_suffix(labels.suffix + ".partial")
    if partial.exists():
        partial.unlink()
    summary_path = pathlib.Path(args.summary_out) if args.summary_out else \
        collect_summary_path(work, seed, rnd)

    rng = random.Random(seed)          # §1 round 0: uniform over the 18, one stream
    started = time.perf_counter()
    rec: dict[str, Any] = {
        "schema": SCHEMA_COLLECT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1",
        "round": rnd, "seed": seed, "behavior": behavior,
        "behavior_policy_ckpt": ckpt_info,
        "H": horizon, "parallel": parallel, "decisions_cap": DECISIONS,
        "decision_frames": DECISION_FRAMES, "windows": list(windows),
        "engine": engine, "modules": {"v450_sha256": V450_SHA256,
                                      "v432_sha256": V432_SHA256},
        "launch_env": prepare_env(), "labels_path": str(labels),
        "rng": {"kind": "random.Random", "seed": seed,
                "use": "round-0 behaviour actions only"},
        "status": "failed", "error": None, "windows_detail": [],
        "rows_written": 0, "survived": 0, "states_all_safe": 0,
        "states_all_unsafe": 0, "state_costs_s": [], "safe_labels": 0,
        "total_labels": 0, "limit_states": int(args.limit_states),
        "wall_s": None,
    }
    rows_handle = partial.open("w", encoding="utf-8")
    parents: list[Any] = []
    try:
        for traj_index, window in enumerate(windows):
            C.assert_seed_allowed(int(window), "train")
            data_dir, data_info = mod.prepare_data_dir(data_root, window,
                                                       args.data_source)
            log(f"round {rnd} seed {seed} window {window}: cfg muted="
                f"{data_info['cfg']['muted_four_zero']} "
                f"sha256={data_info['cfg']['sha256'][:16]}…")
            parent, gate = mod.start_parent(slot=traj_index, window=window,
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
                feats, _detail = mod.arm_a().build_features(
                    state=state, hazards=hazards, decision_index=decision)
                fsha = mod.features_sha256(feats)
                if policy is None:
                    action = int(rng.randrange(N_CAND))
                else:
                    action = mod.policy_action(policy, feats, "greedy")
                park_reply = parent.park()
                if mod.m432().fields(park_reply).get("frame") != str(int(state["frame"])):
                    raise HzError(
                        f"window {window} decision {decision}: PARK reports frame "
                        f"{mod.m432().fields(park_reply).get('frame')}, the read "
                        f"state is at {state['frame']}")
                block, _children = label_state_parallel(
                    parent, state=state, horizon=horizon, park_reply=park_reply,
                    parallel=parallel)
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
                    "parallel": int(parallel),
                    "H": int(horizon),
                    "obs": mod.compact_observation(state, hazards),
                    "state_reply": _state_reply if decision == 0 else None,
                    "label_wall_s": block["label_wall_s"],
                }
                write_jsonl_line(rows_handle, row)
                rec["rows_written"] += 1
                window_rec["states"] += 1
                rec["state_costs_s"].append(block["label_wall_s"])
                window_costs.append(block["label_wall_s"])
                rec["safe_labels"] += sum(int(v) for v in block["safe"])
                rec["total_labels"] += N_CAND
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
        rec["safe_rate"] = (round(rec["safe_labels"] / rec["total_labels"], 6)
                            if rec["total_labels"] else None)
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
# mode: train / eval (v4.5.0's own CLI, unchanged, on this run's labels)
# --------------------------------------------------------------------------- #
def _v450_subprocess(args_list: list[str]) -> int:
    cmd = [sys.executable, str(V450_PATH)] + args_list
    log(f"v4.5.0 CLI: {' '.join(cmd)}")
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = round(time.perf_counter() - started, 3)
    for line in (proc.stdout or "").strip().splitlines()[-8:]:
        log(f"  | {line}")
    if proc.returncode != 0:
        log(f"  ! stderr: {(proc.stderr or '').strip()[-1200:]}")
    log(f"v4.5.0 CLI rc={proc.returncode} wall={wall}s")
    return int(proc.returncode)


def mode_train(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    rnd, seed = int(args.round), int(args.seed)
    summary = collect_summary_path(work, seed, rnd)
    if not summary.is_file():
        raise HzError(f"no collect summary for seed {seed} round {rnd}: {summary}")
    rc = _v450_subprocess(["--mode", "train", "--round", str(rnd), "--seed",
                           str(seed), "--work-dir", str(work)])
    report = train_report_path(work, seed, rnd)
    rec = {
        "schema": "v480-hz-train-wrapper/1", "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1",
        "seed": seed, "round": rnd, "rc": rc,
        "executor": "tools/rl/v450_cf_label.py --mode train (verbatim subprocess)",
        "report": str(report), "report_sha256": (sha256_file(report)
                                                 if report.is_file() else None),
    }
    write_json(work / "train" / f"seed{seed}" / f"wrapper_round{rnd}.json", rec)
    return rc


def mode_eval(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    seed, kind, split = int(args.seed), str(args.mode_kind), str(args.split)
    rnd = int(args.round) if args.round else 2
    ckpt = pathlib.Path(args.ckpt) if args.ckpt else ckpt_path(work, seed, rnd)
    if not ckpt.is_file():
        raise HzError(f"checkpoint not found: {ckpt}")
    out = (pathlib.Path(args.out) if args.out
           else eval_path(work, seed, kind, "dev"))
    out.parent.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"eval-{kind}-{split}-s{seed}"
    rc = _v450_subprocess(["--mode", "eval", "--mode-kind", kind, "--seed",
                           str(seed), "--episodes", str(int(args.episodes)),
                           "--split", split, "--ckpt", str(ckpt), "--out", str(out),
                           "--work-dir", str(work), "--tag", tag,
                           "--engine", args.engine])
    summary = out.with_suffix(".summary.json")
    rec = {
        "schema": "v480-hz-eval-wrapper/1", "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1/§3.1",
        "seed": seed, "mode_kind": kind, "split": split, "round": rnd, "rc": rc,
        "ckpt": str(ckpt), "ckpt_sha256": sha256_file(ckpt),
        "executor": "tools/rl/v450_cf_label.py --mode eval (verbatim subprocess)",
        "out": str(out), "summary": str(summary),
        "out_sha256": sha256_file(out) if out.is_file() else None,
    }
    write_json(out.with_suffix(".wrapper.json"), rec)
    return rc


# --------------------------------------------------------------------------- #
# mode: stats (raw label counts; no statistics)
# --------------------------------------------------------------------------- #
def mode_stats(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    out_path = pathlib.Path(args.out) if args.out else work / "labels_stats.json"
    rec: dict[str, Any] = {
        "schema": SCHEMA_STATS, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1",
        "note": "raw counts only; no p-value, no interval, no verdict",
        "horizon": None, "parallel": None, "seeds": {},
        "totals": {}, "by_round": {}, "safe_count_histogram": {},
    }
    all_costs: list[float] = []
    all_alive: list[int] = []
    grand = {"states": 0, "labels": 0, "safe": 0, "all_unsafe": 0, "all_safe": 0}
    hist_by_round: dict[str, list[int]] = {}
    for seed in TRAIN_SEEDS:
        seed_rec: dict[str, Any] = {"rounds": {}}
        for rnd in (0, 1, 2):
            labels = labels_path(work, seed, rnd)
            summary = collect_summary_path(work, seed, rnd)
            if not labels.is_file() or not summary.is_file():
                raise HzError(f"missing labels/summary for seed {seed} round {rnd}")
            rows = [json.loads(line) for line in
                    labels.read_text(encoding="utf-8").splitlines() if line.strip()]
            info = json.loads(summary.read_text(encoding="utf-8"))
            if info.get("status") != "complete":
                raise HzError(f"seed {seed} round {rnd} is not complete")
            if sha256_file(labels) != info.get("labels_sha256"):
                raise HzError(f"seed {seed} round {rnd}: labels sha256 != recorded")
            hist = [0] * (N_CAND + 1)
            safe = 0
            costs: list[float] = []
            alive: list[int] = []
            all_unsafe = all_safe = 0
            for row in rows:
                n_safe = int(sum(int(v) for v in row["safe"]))
                hist[n_safe] += 1
                safe += n_safe
                if n_safe == 0:
                    all_unsafe += 1
                if n_safe == N_CAND:
                    all_safe += 1
                costs.append(float(row["label_wall_s"]))
                alive.extend(int(v) for v in row["alive_frames"])
                if rec["horizon"] is None:
                    rec["horizon"] = int(row["H"])
                if rec["parallel"] is None:
                    rec["parallel"] = int(row.get("parallel") or 0)
                if int(row["H"]) != int(rec["horizon"]):
                    raise HzError(f"mixed horizons: {row['H']} vs {rec['horizon']}")
            cell = {
                "seed": seed, "round": rnd, "states": len(rows),
                "labels": len(rows) * N_CAND, "safe_labels": safe,
                "safe_rate": round(safe / (len(rows) * N_CAND), 6),
                "states_all_unsafe": all_unsafe,
                "states_all_unsafe_fraction": round(all_unsafe / len(rows), 4),
                "states_all_safe": all_safe,
                "cost_s": quantiles(costs),
                "alive_frames": quantiles([float(v) for v in alive]),
                "frames": [int(min(row["frame"] for row in rows)),
                           int(max(row["frame"] for row in rows))],
                "states_by_window": {str(w): sum(1 for row in rows
                                                 if int(row["window"]) == w)
                                     for w in TRAIN_WINDOWS},
                "labels_sha256": sha256_file(labels),
                "decisions_per_window": {str(v["window"]): int(v["decisions_executed"])
                                         for v in info.get("windows_detail", [])},
                "survived_windows": int(info.get("survived", 0)),
            }
            seed_rec["rounds"][str(rnd)] = cell
            all_costs.extend(costs)
            all_alive.extend(alive)
            grand["states"] += len(rows)
            grand["labels"] += len(rows) * N_CAND
            grand["safe"] += safe
            grand["all_unsafe"] += all_unsafe
            grand["all_safe"] += all_safe
            bucket = rec["by_round"].setdefault(str(rnd), {
                "states": 0, "labels": 0, "safe": 0, "all_unsafe": 0,
                "costs": []})
            bucket["states"] += len(rows)
            bucket["labels"] += len(rows) * N_CAND
            bucket["safe"] += safe
            bucket["all_unsafe"] += all_unsafe
            bucket["costs"].extend(costs)
            hist_round = hist_by_round.setdefault(str(rnd), [0] * (N_CAND + 1))
            for index, value in enumerate(hist):
                hist_round[index] += value
        rec["seeds"][str(seed)] = seed_rec
    for key, bucket in rec["by_round"].items():
        bucket["safe_rate"] = round(bucket["safe"] / bucket["labels"], 6)
        bucket["states_all_unsafe_fraction"] = round(
            bucket["all_unsafe"] / bucket["states"], 4)
        bucket["cost_s"] = quantiles(bucket.pop("costs"))
    rec["safe_count_histogram"] = hist_by_round
    rec["totals"] = {
        "states": grand["states"], "labels": grand["labels"],
        "safe_labels": grand["safe"],
        "safe_rate": round(grand["safe"] / grand["labels"], 6),
        "states_all_unsafe": grand["all_unsafe"],
        "states_all_unsafe_fraction": round(grand["all_unsafe"] / grand["states"], 4),
        "states_all_safe": grand["all_safe"],
        "cost_s": quantiles(all_costs),
        "alive_frames": quantiles([float(v) for v in all_alive]),
        "seeds": list(TRAIN_SEEDS), "windows": list(TRAIN_WINDOWS),
        "below_5000_warning": bool(grand["states"] < 5000),
    }
    rec["cost_total_s"] = round(sum(all_costs), 1)
    write_json(out_path, rec)
    log(f"stats: {grand['states']} states / {grand['labels']} labels / "
        f"safe {rec['totals']['safe_rate']} / all-unsafe "
        f"{rec['totals']['states_all_unsafe_fraction']} / cost "
        f"{rec['totals']['cost_s']['mean']}s -> {out_path}")
    if grand["states"] < 5000:
        log("WARNING: fewer than 5,000 labelled states (prereg §4) — must be "
            "reported in RUN.md with the mechanical reason")
    return 0


# --------------------------------------------------------------------------- #
# mode: fidelity (v4.3.2's own D3 gate, run as a subprocess)
# --------------------------------------------------------------------------- #
def mode_fidelity(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    out_path = pathlib.Path(args.out) if args.out else work / "d3" / "fidelity.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tag = args.tag or "fidelity-d3"
    cmd = [sys.executable, str(V432_PATH), "--mode", "fidelity", "--seeds",
           "12", "--work-dir", str(work / "d3"), "--out", str(out_path),
           "--engine", args.engine, "--data-source", args.data_source,
           "--tag", tag]
    log(f"D3 fidelity: {' '.join(cmd)}")
    started = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = round(time.perf_counter() - started, 3)
    for line in (proc.stdout or "").strip().splitlines()[-10:]:
        log(f"  | {line}")
    if proc.returncode != 0:
        log(f"  ! stderr: {(proc.stderr or '').strip()[-1500:]}")
    rec: dict[str, Any] = {
        "schema": "v480-hz-fidelity-wrapper/1", "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §1/§3.3",
        "requirement": "the five FORK-001 §2 assertions (S-fork)",
        "command": cmd, "rc": proc.returncode, "wall_s": wall,
        "report": str(out_path), "all_pass": False,
        "report_sha256": sha256_file(out_path) if out_path.is_file() else None,
    }
    if out_path.is_file():
        cached = json.loads(out_path.read_text(encoding="utf-8"))
        rec["all_pass"] = bool(cached.get("all_pass"))
        rec["assertions"] = {name: bool(value.get("passed"))
                             for name, value in (cached.get("assertions") or {}).items()}
        rec["prefix"] = {key: (cached.get("prefix") or {}).get(key)
                         for key in ("hash_checks", "hash_mismatches", "final_frame")}
        rec["park"] = cached.get("raw", {}).get("PARK")
        rec["post_park_parent"] = cached.get("post_park_parent")
    write_json(work / "d3" / "fidelity_wrapper.json", rec)
    log(f"D3 fidelity rc={proc.returncode} all_pass={rec['all_pass']} ({wall}s)")
    return 0 if (proc.returncode == 0 and rec["all_pass"]) else 2


# --------------------------------------------------------------------------- #
# mode: audit (AGENTS.md §9.3, this run's own tree only)
# --------------------------------------------------------------------------- #
def mode_audit(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    module = load_module("v431_audio_cfg_audit",
                         REPO / "tools" / "rl" / "v431_audio_cfg_audit.py")
    cfgs = sorted(work.rglob("th08.cfg"))
    rows = []
    for path in cfgs:
        try:
            decoded = module.decode(path)
        except OSError as exc:
            decoded = {"path": str(path), "error": str(exc)}
        if decoded:
            decoded["root"] = str(path.relative_to(work).parent)
            rows.append(decoded)
    ok = [row for row in rows if "error" not in row]
    muted = [row for row in ok if row["muted"]]
    audible = [row for row in ok if not row["muted"]]
    payload = {
        "schema": SCHEMA_AUDIT, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "requirement": ("AGENTS.md §9.3: every private data dir of this run must "
                        "carry musicMode=0 playSounds=0 musicVolume=0 sfxVolume=0"),
        "scope": str(work),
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
    out = pathlib.Path(args.out) if args.out else work / "audio_audit.json"
    write_json(out, payload)
    log(f"audit: {payload['counts']} -> {out}")
    return 0 if payload["all_muted"] else 5


# --------------------------------------------------------------------------- #
# mode: publish (copies + a manifest of sha256)
# --------------------------------------------------------------------------- #
def _concat(parts: Sequence[pathlib.Path], out: pathlib.Path) -> dict[str, Any]:
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = 0
    with out.open("wb") as handle:
        for part in parts:
            data = part.read_bytes()
            handle.write(data)
            rows += sum(1 for line in data.splitlines() if line.strip())
    return {"path": str(out), "bytes": out.stat().st_size, "rows": rows,
            "sha256": sha256_file(out), "sources": [str(p) for p in parts],
            "source_sha256": [sha256_file(p) for p in parts]}


def mode_publish(args: argparse.Namespace) -> int:
    work = pathlib.Path(args.work_dir)
    dest = pathlib.Path(args.evidence_dir) if args.evidence_dir else EVIDENCE
    dest.mkdir(parents=True, exist_ok=True)
    entries: list[dict[str, Any]] = []

    def copy_one(src: pathlib.Path, name: str | None = None) -> dict[str, Any]:
        if not src.is_file():
            raise HzError(f"publish: missing artifact {src}")
        target = dest / (name or src.name)
        target.write_bytes(src.read_bytes())
        entry = {"file": target.name, "source": str(src),
                 "bytes": target.stat().st_size, "sha256": sha256_file(target),
                 "source_sha256": sha256_file(src),
                 "identical": sha256_file(target) == sha256_file(src)}
        entries.append(entry)
        return entry

    # ---- per-round label files (concatenation of the three seeds, in seed order)
    label_files = {}
    for rnd in (0, 1, 2):
        parts = [labels_path(work, seed, rnd) for seed in TRAIN_SEEDS]
        info = _concat(parts, work / "publish" / f"labels_round{rnd}.jsonl")
        entry = copy_one(work / "publish" / f"labels_round{rnd}.jsonl",
                         f"labels_round{rnd}.jsonl")
        entry.update({"rows": info["rows"], "sources": info["sources"],
                      "source_sha256": info["source_sha256"]})
        label_files[f"labels_round{rnd}.jsonl"] = info

    # ---- evaluation rows (concatenation of the three seeds, in seed order)
    eval_files = {}
    for kind in ("greedy", "stochastic"):
        parts = [eval_path(work, seed, kind, "dev") for seed in TRAIN_SEEDS]
        info = _concat(parts, work / "publish" / f"eval_{kind}.jsonl")
        entry = copy_one(work / "publish" / f"eval_{kind}.jsonl",
                         f"eval_{kind}.jsonl")
        entry.update({"rows": info["rows"], "sources": info["sources"],
                      "source_sha256": info["source_sha256"]})
        eval_files[f"eval_{kind}.jsonl"] = info

    # ---- combined eval summaries
    for kind in ("greedy", "stochastic"):
        combined = {"schema": "v480-hz-eval-summary/1", "producer": PRODUCER,
                    "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                    "kind": kind, "split": "dev", "seeds": list(TRAIN_SEEDS),
                    "windows": list(DEV_WINDOWS), "per_seed": {},
                    "by_window": {}, "by_seed": {},
                    "survived_total": 0, "episodes_total": 0}
        for window in DEV_WINDOWS:
            combined["by_window"][str(window)] = {"survived": 0, "episodes": 0}
        for seed in TRAIN_SEEDS:
            summary_path = eval_path(work, seed, kind, "dev").with_suffix(".summary.json")
            if not summary_path.is_file():
                raise HzError(f"publish: missing eval summary {summary_path}")
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            combined["per_seed"][str(seed)] = summary
            survived = int(summary["survived_total"])
            episodes = int(summary["episodes_total"])
            combined["survived_total"] += survived
            combined["episodes_total"] += episodes
            combined["by_seed"][str(seed)] = {"survived": survived,
                                             "episodes": episodes,
                                             "rate": round(survived / episodes, 6)}
            for window, cell in summary["per_window"].items():
                combined["by_window"][str(window)]["survived"] += int(cell["survived"])
                combined["by_window"][str(window)]["episodes"] += int(cell["episodes"])
        for window, cell in combined["by_window"].items():
            cell["rate"] = (round(cell["survived"] / cell["episodes"], 6)
                            if cell["episodes"] else None)
        combined["pooled_success_rate"] = round(
            combined["survived_total"] / combined["episodes_total"], 6)
        path = work / "publish" / f"eval_{kind}_summary.json"
        write_json(path, combined)
        copy_one(path, f"eval_{kind}_summary.json")

    # ---- the single-file artifacts
    copy_one(work / "labeller_selfcheck.json")
    copy_one(work / "labeller_selfcheck_v450_wrapper.json")
    copy_one(work / "parallel_vs_serial_tags.json")
    copy_one(work / "labels_stats.json")
    copy_one(work / "audio_audit.json")
    copy_one(work / "d3" / "fidelity.json", "fidelity_d3.json")

    # ---- per (seed, round) train reports + collect summaries + an index
    train_index: dict[str, Any] = {"schema": "v480-hz-train-index/1",
                                   "producer": PRODUCER, "train": {}, "collect": {}}
    for seed in TRAIN_SEEDS:
        for rnd in (0, 1, 2):
            report = train_report_path(work, seed, rnd)
            copy_one(report, f"train/seed{seed}_round{rnd}.json")
            payload = json.loads(report.read_text(encoding="utf-8"))
            train_index["train"][f"seed{seed}_round{rnd}"] = {
                "states": payload["states"], "labels": payload["labels"],
                "positive_rate": payload["positive_rate"],
                "loss_first_epoch": payload["loss_first_epoch"],
                "loss_last_epoch": payload["loss_last_epoch"],
                "final_train_bce": payload["final_train_bce"],
                "train_accuracy": payload["train_accuracy"],
                "ckpt_sha256": payload["ckpt"]["sha256"],
                "wall_s": payload["wall_s"],
                "rows_by_round": payload["rows_by_round"],
                "report_sha256": sha256_file(report)}
            summary = json.loads(collect_summary_path(work, seed, rnd)
                                 .read_text(encoding="utf-8"))
            train_index["collect"][f"seed{seed}_round{rnd}"] = {
                "states": summary["states"],
                "safe_rate": summary["safe_rate"],
                "states_all_unsafe": summary["states_all_unsafe"],
                "states_all_unsafe_fraction": summary["states_all_unsafe_fraction"],
                "cost_s": summary["state_cost"],
                "wall_s": summary["wall_s"],
                "survived": summary["survived"],
                "labels_sha256": summary["labels_sha256"],
                "H": summary["H"], "parallel": summary["parallel"],
                "windows_detail": [
                    {key: cell[key] for key in (
                        "window", "states", "decisions_executed", "survived",
                        "terminal", "first_death_frame", "mean_state_cost_s")}
                    for cell in summary["windows_detail"]],
            }
    path = work / "publish" / "train_index.json"
    write_json(path, train_index)
    copy_one(path, "train_index.json")

    # ---- checkpoints stay in .tmp_v480_hz; their hashes go to the manifest
    ckpts = {}
    for seed in TRAIN_SEEDS:
        for rnd in (0, 1, 2):
            path = ckpt_path(work, seed, rnd)
            if path.is_file():
                ckpts[f"seed{seed}/round{rnd}.pt"] = {
                    "path": str(path), "bytes": path.stat().st_size,
                    "sha256": sha256_file(path)}

    manifest = {
        "schema": SCHEMA_PUBLISH, "producer": PRODUCER,
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "prereg": "Document/Update/Alpha/v4.8.0/PREREGISTRATION_HZ_001.md §4",
        "source_work_dir": str(work), "evidence_dir": str(dest),
        "modules": {"v450_sha256": V450_SHA256, "v432_sha256": V432_SHA256,
                    "v480_sha256": sha256_file(pathlib.Path(__file__).resolve())},
        "engine_expected_sha256": ENGINE_SHA256,
        "files": entries, "checkpoints": ckpts,
        "label_files": {key: {k: v for k, v in info.items() if k != "sources"}
                        for key, info in label_files.items()},
        "eval_files": {key: {k: v for k, v in info.items() if k != "sources"}
                       for key, info in eval_files.items()},
    }
    write_json(dest / "manifest.json", manifest)
    entries.append({"file": "manifest.json", "source": "(generated)",
                    "bytes": (dest / "manifest.json").stat().st_size,
                    "sha256": sha256_file(dest / "manifest.json")})
    log(f"publish: {len(entries)} files -> {dest}")
    for entry in entries:
        log(f"  {entry['sha256'][:16]}…  {entry['bytes']:>10,d}  {entry['file']}")
    return 0


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    global _LOG_FH

    parser = argparse.ArgumentParser(
        description="v4.8.0 HZ-001: H=240 parallel counterfactual labeller + DAgger")
    parser.add_argument("--mode", required=True,
                        choices=("fidelity", "selfcheck", "selfcheck-v450",
                                 "parallel-check", "collect", "train", "eval",
                                 "stats", "audit", "publish"))
    parser.add_argument("--horizon", type=int, default=H_DEFAULT,
                        help=f"label horizon H in frames (prereg §2: {H_DEFAULT})")
    parser.add_argument("--parallel", type=int, default=PARALLEL_DEFAULT,
                        help=f"live children per state, 1..{MAX_PARALLEL} "
                             f"(1 = v4.5.0's serial order)")
    parser.add_argument("--round", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0,
                        help="training seed (0/1/2): own data RNG, init and ckpt")
    parser.add_argument("--behavior", default="random", choices=("random", "policy"))
    parser.add_argument("--policy-ckpt", default="")
    parser.add_argument("--ckpt", default="")
    parser.add_argument("--mode-kind", default="greedy",
                        choices=("greedy", "stochastic"))
    parser.add_argument("--split", default="dev", choices=("dev", "train"))
    parser.add_argument("--episodes", type=int, default=DECISIONS)
    parser.add_argument("--states", type=int, default=22,
                        help="parallel-check: how many states to compare (>= 20)")
    parser.add_argument("--windows", default="12",
                        help="parallel-check: comma list of windows to sample from")
    parser.add_argument("--compare-seed", type=int, default=480)
    parser.add_argument("--no-v450-serial", action="store_true",
                        help="parallel-check: skip the v4.5.0 label_state cross-check")
    parser.add_argument("--limit-states", type=int, default=0,
                        help="diagnostic only: stop each window after N states; "
                             "requires --labels-out")
    parser.add_argument("--out", default="")
    parser.add_argument("--labels-out", default="")
    parser.add_argument("--summary-out", default="")
    parser.add_argument("--evidence-dir", default="")
    parser.add_argument("--engine", default=ENGINE_DEFAULT)
    parser.add_argument("--data-source", default=DATA_SOURCE_DEFAULT)
    parser.add_argument("--work-dir", default=str(WORK))
    parser.add_argument("--tag", default="")
    args = parser.parse_args(argv)

    engine_modes = ("fidelity", "selfcheck", "selfcheck-v450", "parallel-check",
                    "collect", "eval")
    if args.mode in engine_modes:
        prepare_env()
    if args.mode in ("selfcheck", "selfcheck-v450", "parallel-check", "collect",
                     "eval", "fidelity"):
        stamp = time.strftime("%Y%m%d-%H%M%S")
        args.tag = args.tag or f"{args.mode}-{stamp}"
        log_dir = pathlib.Path(args.work_dir) / "runs" / args.tag
        log_dir.mkdir(parents=True, exist_ok=True)
        _LOG_FH = (log_dir / "run.log").open("a", encoding="utf-8")

    try:
        frozen = check_frozen_modules()
        log(f"frozen modules: v450 {V450_SHA256[:16]}… v432 {V432_SHA256[:16]}… "
            f"(constants equal: {frozen['v450_constants_equal']})")
        attach_log()
        if args.mode == "fidelity":
            return mode_fidelity(args)
        if args.mode == "selfcheck":
            return mode_selfcheck(args)
        if args.mode == "selfcheck-v450":
            return mode_selfcheck_v450(args)
        if args.mode == "parallel-check":
            return mode_parallel_check(args)
        if args.mode == "collect":
            return mode_collect(args)
        if args.mode == "train":
            return mode_train(args)
        if args.mode == "eval":
            return mode_eval(args)
        if args.mode == "stats":
            return mode_stats(args)
        if args.mode == "audit":
            return mode_audit(args)
        return mode_publish(args)
    except HzError as exc:
        log(f"FAILED: {exc}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
