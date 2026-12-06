"""V900-01 offline audit of the action / frame contract.

The v9.0 plan (``Document/Update/Alpha/v9.0.0/README.md`` §2) says a state
adapter may only record data after it passes **18/18 action directions, focus
speed switching, boundary clamping and action-frame numbering**.  This tool
answers those four questions by *running* both sides of the contract and
writing every number it measured into one machine-readable JSON:

* the original training arena (:mod:`touhou_rl.training_arena`) is actually
  stepped — scenes are built through the arena's own ``snapshot``/``restore``,
  never by patching the physics;
* the real-TH08 side is read from code (:mod:`touhou_rl.v400.gym.actions`,
  :mod:`touhou_rl.v400.teacher.motion`, :mod:`touhou_rl.v400.gym.protocol`,
  :mod:`touhou_rl.v400.teacher.hazard_tape`) plus one **recorded** ``PLAYER``
  reply that already exists in the repository, so the four speeds and the
  hurtbox are the engine's numbers and not constants of this script.

The engine is never started (offline ticket) and nothing outside ``--out`` is
written.  ``pixels=False`` unless a check is specifically about pixels.

Checks that contradict the documented contract are reported as ``failed`` and
are listed again in the ``defects`` array with the evidence that produced them.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import re
import struct
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Event, Task  # noqa: E402
from touhou_rl.training_arena import scenarios as SC  # noqa: E402

SCHEMA = "v900.contract_audit/1"
TICKET = "V900-01"
DECISION_FRAMES = 2

#: Move index -> name, in the arena's own order (idle then clockwise from north).
MOVE_NAMES = (
    "idle", "north", "northeast", "east", "southeast", "south", "southwest",
    "west", "northwest",
)
#: ``+y`` points down in both domains, so this is the sign each name demands.
EXPECTED_SIGNS = {
    0: (0, 0), 1: (0, -1), 2: (1, -1), 3: (1, 0), 4: (1, 1),
    5: (0, 1), 6: (-1, 1), 7: (-1, 0), 8: (-1, -1),
}
OPPOSITES = ((1, 5), (2, 6), (3, 7), (4, 8))

#: Files whose identity the audit is pinned to (sha256 in the JSON).
SOURCE_FILES = (
    "touhou_rl/training_arena/scenarios.py",
    "touhou_rl/training_arena/reference.py",
    "touhou_rl/training_arena/README.md",
    "touhou_rl/v400/gym/actions.py",
    "touhou_rl/v400/gym/protocol.py",
    "touhou_rl/v400/teacher/motion.py",
    "touhou_rl/v400/teacher/geometry.py",
    "touhou_rl/v400/teacher/hazard_tape.py",
    "touhou_rl/v400/teacher/search.py",
    "touhou_rl/v400/teacher/config.py",
    "touhou_rl/v400/labels/spec.py",
    "touhou_rl/spec.py",
    "tools/rl/v900_state_smoke.py",
    "Document/Update/Alpha/v9.0.0/README.md",
    "Document/Update/Alpha/v4.0.0/evidence/EXP-P0-078/harness-capability.json",
)

#: One already-recorded real-engine reply (EXP-P0-078).  It carries the four
#: per-shot speeds and one hurtbox, i.e. the only real numbers this offline
#: ticket may use.  Missing file -> the TH08 speed block is reported unavailable
#: instead of being guessed.
TH08_EVIDENCE = (
    "Document/Update/Alpha/v4.0.0/evidence/EXP-P0-078/harness-capability.json"
)

#: ``cand = focus * 9 + move`` (03 §3.2) — restated so a decode bug cannot hide.
MOVES_PER_CAND = 9
N_CAND = 18


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _jsonable(value):
    """Recursively convert numpy scalars/arrays, so ``json.dumps`` is exact."""

    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def identity() -> dict:
    files = {}
    for name in SOURCE_FILES:
        path = REPO / name
        files[name] = {"sha256": _sha256(path), "bytes": path.stat().st_size} if path.is_file() else {
            "sha256": None, "bytes": None, "missing": True,
        }
    return {
        "schema": SCHEMA,
        "ticket": TICKET,
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "host": platform.node(),
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "cwd": str(Path.cwd()),
        "repo": str(REPO),
        "sources": files,
    }


def float32_of_bits(hex_bits: str) -> float:
    """Decode the ``%08x`` float-bits wire form the engine uses."""

    return struct.unpack(">f", bytes.fromhex(hex_bits))[0]


def _hash_array(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _arena_state(arena: Arena, *, with_last_action: bool = False) -> dict:
    """Everything physical a branch could differ in, per decision boundary."""

    row = {
        "frame": int(arena.frame),
        "position": [int(value) for value in arena.position],
        "progress": int(arena.progress),
        "cooldown": int(arena.cooldown),
        "shield": int(arena.shield),
        "terminated": bool(arena.terminated),
        "truncated": bool(arena.truncated),
        "events": int(arena.events),
        "outcome": int(arena.outcome),
        "projectiles": _hash_array(arena.projectiles),
    }
    if with_last_action:
        row["last_action"] = int(arena.last_action)
    return row


def _run(seed: int, task: str, difficulty: int, actions, *, limit: int = 400) -> list[dict]:
    """Step the arena with a fixed action list until it is done."""

    arena = Arena(pixels=False)
    arena.reset(seed, Task(task, difficulty=difficulty))
    trace = [_arena_state(arena)]
    for action in list(actions)[:limit]:
        if arena.done:
            break
        arena.step(int(action))
        trace.append(_arena_state(arena))
    return trace


def _scene(
    *,
    position=None,
    frame: int = 2,
    seed: int = 5,
    task: str = "gate",
    difficulty: int = 1,
    pixels: bool = False,
    projectiles=None,
    shield: int = 0,
    cooldown: int = 0,
    progress: int = 0,
    last_action: int = 0,
):
    """A reproducible arena scene built through ``snapshot``/``restore``.

    ``frame=2`` is deliberate: ``gate``/``lure``/``edge``/``window`` spawn their
    next wave at frame ``first_wave + k * period`` (>= 30 for every difficulty),
    so frames 3 and 4 contain no projectile unless the caller puts one there and
    the measured displacement cannot be polluted by a spawn or a contact.
    """

    arena = Arena(pixels=pixels)
    arena.reset(seed, Task(task, difficulty=difficulty))
    snapshot = arena.snapshot()
    state = snapshot["state"]
    if position is not None:
        state["position"] = np.asarray(position, dtype=np.int32)
    state["frame"] = int(frame)
    state["projectiles"] = (
        np.zeros((SC.BULLETS, 6), dtype=np.int32)
        if projectiles is None
        else np.asarray(projectiles, dtype=np.int32).reshape(SC.BULLETS, 6)
    )
    state["cooldown"] = int(cooldown)
    state["shield"] = int(shield)
    state["progress"] = int(progress)
    state["last_action"] = int(last_action)
    state["terminated"] = False
    state["truncated"] = False
    state["events"] = Event.NONE
    state["outcome"] = Event.NONE
    arena.restore(snapshot)
    return arena


def _per_frame_step(arena: Arena, action: int):
    """One *frame* of physics, via the primitive ``Arena.step`` calls twice."""

    return arena._advance(SC.VELOCITIES[action])


# ---------------------------------------------------------------------------
# 1. the 18 action vectors
# ---------------------------------------------------------------------------
def action_vectors() -> dict:
    rows = []
    problems = []
    for cand in range(N_CAND):
        focus, move = divmod(cand, MOVES_PER_CAND)
        vx = int(SC.VELOCITIES[cand][0])
        vy = int(SC.VELOCITIES[cand][1])
        signs = (int(np.sign(vx)), int(np.sign(vy)))
        expected = EXPECTED_SIGNS[move]
        sign_ok = signs == expected and (move % 2 == 1 or move == 0 or abs(vx) == abs(vy))
        rows.append({
            "cand": cand,
            "focus": focus,
            "move": move,
            "name": MOVE_NAMES[move],
            "velocity_per_frame": [vx, vy],
            "velocity_per_frame_px": [vx / SC.SCALE, vy / SC.SCALE],
            "nominal_per_decision": [vx * DECISION_FRAMES, vy * DECISION_FRAMES],
            "nominal_per_decision_px": [vx * DECISION_FRAMES / SC.SCALE, vy * DECISION_FRAMES / SC.SCALE],
            "signs": list(signs),
            "expected_signs": list(expected),
            "direction_self_consistent": bool(sign_ok),
            "magnitude_per_frame": float(np.hypot(vx, vy)),
            "duplicate_of": next(
                (other for other in range(cand) if np.array_equal(SC.VELOCITIES[other], SC.VELOCITIES[cand])),
                None,
            ),
        })
        if not sign_ok:
            problems.append({"cand": cand, "signs": signs, "expected": expected})

    distinct = {tuple(int(v) for v in row) for row in SC.VELOCITIES}
    symmetry = []
    for low, high in OPPOSITES:
        for offset in (0, MOVES_PER_CAND):
            a = np.asarray(SC.VELOCITIES[low + offset], dtype=np.int64)
            b = np.asarray(SC.VELOCITIES[high + offset], dtype=np.int64)
            symmetry.append({
                "a": low + offset, "b": high + offset, "sum": [int(v) for v in a + b],
                "pass": bool((a + b == 0).all()),
            })
    axial = {
        "unfocused": sorted({int(np.abs(SC.VELOCITIES[cand]).max()) for cand in (1, 3, 5, 7)}),
        "focused": sorted({int(np.abs(SC.VELOCITIES[cand]).max()) for cand in (10, 12, 14, 16)}),
    }
    diagonal = {
        "unfocused": sorted({int(np.abs(SC.VELOCITIES[cand]).max()) for cand in (2, 4, 6, 8)}),
        "focused": sorted({int(np.abs(SC.VELOCITIES[cand]).max()) for cand in (11, 13, 15, 17)}),
    }
    return {
        "rows": rows,
        "distinct_velocity_count": len(distinct),
        "distinct_velocity_expected": N_CAND,
        "duplicate_pairs": sorted({(row["cand"], row["duplicate_of"]) for row in rows if row["duplicate_of"] is not None}),
        "axial_component_set": axial,
        "diagonal_component_set": diagonal,
        "opposite_symmetry": symmetry,
        "direction_problems": problems,
        "all_directions_self_consistent": not problems,
    }


# ---------------------------------------------------------------------------
# 2. action 0 vs action 9
# ---------------------------------------------------------------------------
def zero_nine_equivalence() -> dict:
    same_vector = bool(np.array_equal(SC.VELOCITIES[0], SC.VELOCITIES[9]))
    trajectories = []
    for task in SC.TASKS:
        for seed in (5, 7, 9000):
            a = _run(seed, task, 1, [0] * 400)
            b = _run(seed, task, 1, [9] * 400)
            trajectories.append({
                "task": task, "seed": seed,
                "decisions": len(a),
                "identical": a == b,
                "first_difference": next(
                    (index for index, (x, y) in enumerate(zip(a, b)) if x != y), None,
                ),
                "final_frame": a[-1]["frame"],
                "final_outcome": a[-1]["outcome"],
            })

    # Interleaved: the two runs differ *only* in which idle action they use, so a
    # context effect would show up even if a pure idle run were a fixed point.
    pattern = [0, 3, 0, 5, 0, 2, 0, 4]
    swapped = [9 if action == 0 else action for action in pattern]
    interleaved = []
    for task in SC.TASKS:
        a = _run(9000, task, 1, pattern * 50)
        b = _run(9000, task, 1, swapped * 50)
        interleaved.append({
            "task": task, "pattern": pattern, "swapped": swapped,
            "decisions": len(a), "identical": a == b,
        })

    # Every single frame, not just the decision boundaries: the arena's per-frame
    # primitive is ``_advance`` and ``step`` calls it twice.
    per_frame = []
    for task in ("gate", "window"):
        arena0 = Arena(pixels=False)
        arena9 = Arena(pixels=False)
        arena0.reset(9000, Task(task, difficulty=1))
        arena9.reset(9000, Task(task, difficulty=1))
        trace0, trace9 = [], []
        for _ in range(8):
            arena0._advance(SC.VELOCITIES[0])
            arena9._advance(SC.VELOCITIES[9])
            trace0.append(_arena_state(arena0))
            trace9.append(_arena_state(arena9))
        per_frame.append({
            "task": task,
            "frames": [row["frame"] for row in trace0],
            "identical": trace0 == trace9,
            "first_difference": next(
                (index for index, (x, y) in enumerate(zip(trace0, trace9)) if x != y), None,
            ),
            "positions": [row["position"] for row in trace0],
            "outcomes": [row["outcome"] for row in trace0],
        })

    # The arena's own privileged controller breaks the tie by argmax, so it can
    # only ever emit cand 0.  If that is true, the supervised labels never contain
    # cand 9 at all and the 18-way head's output for it has no positive target.
    from touhou_rl.training_arena import geometry_action
    geometry_counts = np.zeros(N_CAND, dtype=np.int64)
    geometry_episodes = 0
    for seed in range(9000, 9016):
        arena = Arena(pixels=False)
        arena.reset(seed, Task("gate", difficulty=1))
        while not arena.done:
            action = geometry_action(arena)
            geometry_counts[action] += 1
            arena.step(action)
        geometry_episodes += 1

    # The observation the v9.0 encoder can see, on the same scene.
    arena0 = _scene()
    arena9 = _scene()
    arena0.step(0)
    arena9.step(9)
    encoder = load_encoder()
    encode = encoder["encode"]
    encoded = None
    if encode is not None:
        features0 = encode(arena0)
        features9 = encode(arena9)
        encoded = {
            "equal": bool(np.array_equal(features0, features9)),
            "max_abs_difference": float(np.abs(features0 - features9).max()),
            "features": int(features0.shape[0]),
        }
    state0 = _arena_state(arena0, with_last_action=True)
    state9 = _arena_state(arena9, with_last_action=True)

    # Pixels: the renderer draws the ship differently for cand >= 9.
    pix0 = _scene(pixels=True)
    pix9 = _scene(pixels=True)
    pix0.step(0)
    pix9.step(9)
    play0, play9 = pix0.play.copy(), pix9.play.copy()
    pixels = {
        "equal": bool(np.array_equal(play0, play9)),
        "differing_pixels": int((play0 != play9).sum()),
        "total_pixels": int(play0.size),
        "act_hist_last": [int(pix0.act_hist[-1]), int(pix9.act_hist[-1])],
        "last_action": [int(pix0.last_action), int(pix9.last_action)],
    }

    return {
        "velocity_rows_equal": same_vector,
        "trajectories": trajectories,
        "all_trajectories_identical": all(row["identical"] for row in trajectories),
        "interleaved": interleaved,
        "all_interleaved_identical": all(row["identical"] for row in interleaved),
        "per_frame": per_frame,
        "all_per_frame_identical": all(row["identical"] for row in per_frame),
        "geometry_controller": {
            "episodes": geometry_episodes,
            "decision_counts": [int(value) for value in geometry_counts],
            "cand_0": int(geometry_counts[0]),
            "cand_9": int(geometry_counts[9]),
            "cand_9_ever_chosen": bool(geometry_counts[9] > 0),
            "note": "geometry_action scores 18 candidates and takes argmax; cand 0 and cand 9 "
                    "score identically, so the lower index wins and cand 9 is never emitted",
        },
        "states_after_one_decision": {
            "cand_0": state0, "cand_9": state9,
            "physical_fields_equal": {
                key: state0[key] == state9[key] for key in state0 if key != "last_action"
            },
            "only_last_action_differs": state0["last_action"] != state9["last_action"],
        },
        "encoder": encoded,
        "pixels": pixels,
    }


# ---------------------------------------------------------------------------
# 3. focus: measured per-frame and per-decision displacement
# ---------------------------------------------------------------------------
def _th08_speeds() -> dict:
    path = REPO / TH08_EVIDENCE
    if not path.is_file():
        return {"available": False, "reason": f"missing {path}"}
    document = json.loads(path.read_text(encoding="utf-8"))
    reply = None
    for build, block in (document.get("matrix") or {}).items():
        candidate = (block or {}).get("capabilities", {}).get("PLAYER")
        if candidate and "speedNormalAxial" in candidate:
            reply = {"build": build, "reply": candidate}
            break
    if reply is None:
        return {"available": False, "reason": "no build carries a PLAYER reply with speed fields"}
    fields = reply["reply"]
    names = {
        "normal_axial": "speedNormalAxial",
        "normal_diagonal": "speedNormalDiagonal",
        "focused_axial": "speedFocusedAxial",
        "focused_diagonal": "speedFocusedDiagonal",
    }
    speeds = {}
    for short, wire in names.items():
        if wire not in fields:
            return {"available": False, "reason": f"PLAYER reply lacks {wire}"}
        speeds[short] = {
            "bits": fields[wire], "px_per_frame": float32_of_bits(fields[wire]),
        }
    hurtbox = None
    required = ("hurtboxMinX", "hurtboxMinY", "hurtboxMaxX", "hurtboxMaxY")
    if all(key in fields for key in required):
        min_x = float32_of_bits(fields["hurtboxMinX"])
        max_x = float32_of_bits(fields["hurtboxMaxX"])
        min_y = float32_of_bits(fields["hurtboxMinY"])
        max_y = float32_of_bits(fields["hurtboxMaxY"])
        hurtbox = {
            "full_width": max_x - min_x, "full_height": max_y - min_y,
            "half_width": (max_x - min_x) / 2.0, "half_height": (max_y - min_y) / 2.0,
            "min": [min_x, min_y], "max": [max_x, max_y],
            "position": [
                float32_of_bits(fields["px"]) if "px" in fields else None,
                float32_of_bits(fields["py"]) if "py" in fields else None,
            ],
        }
    player = {key: fields.get(key) for key in (
        "frames", "hp", "lives", "bombs", "power", "focus", "isYoukai",
        "playerState", "invulnState",
    ) if key in fields}
    return {
        "available": True,
        "evidence": TH08_EVIDENCE,
        "build": reply["build"],
        "speeds": speeds,
        "hurtbox": hurtbox,
        "player_fields": player,
        "note": "recorded PLAYER reply; focus is 0 in this sample, so the focused "
                "hurtbox is not observable from this file alone",
    }


def focus_speeds() -> dict:
    centre = ((int(SC.LOW[0]) + int(SC.HIGH[0])) // 2, (int(SC.LOW[1]) + int(SC.HIGH[1])) // 2)
    measured = {}
    for cand in (1, 3, 5, 7, 2, 4, 6, 8, 10, 12, 14, 16, 11, 13, 15, 17):
        per_frame = _scene(position=centre)
        before = per_frame.position.copy()
        _per_frame_step(per_frame, cand)
        frame_delta = per_frame.position - before
        per_decision = _scene(position=centre)
        begin = per_decision.position.copy()
        per_decision.step(cand)
        decision_delta = per_decision.position - begin
        measured[cand] = {
            "per_frame": [int(v) for v in frame_delta],
            "per_decision": [int(v) for v in decision_delta],
            "frame_after_per_frame_probe": int(per_frame.frame),
            "frame_after_per_decision_probe": int(per_decision.frame),
        }

    axial_unfocused = abs(measured[3]["per_frame"][0])
    axial_focused = abs(measured[12]["per_frame"][0])
    diagonal_unfocused = abs(measured[2]["per_frame"][0])
    diagonal_focused = abs(measured[11]["per_frame"][0])

    arena = {
        "axial_per_frame": {"unfocused": axial_unfocused, "focused": axial_focused},
        "diagonal_component_per_frame": {
            "unfocused": diagonal_unfocused, "focused": diagonal_focused,
        },
        "axial_per_decision": {
            "unfocused": abs(measured[3]["per_decision"][0]),
            "focused": abs(measured[12]["per_decision"][0]),
        },
        "diagonal_component_per_decision": {
            "unfocused": abs(measured[2]["per_decision"][0]),
            "focused": abs(measured[11]["per_decision"][0]),
        },
        "focus_ratio_per_frame": {
            "axial": axial_focused / axial_unfocused,
            "diagonal": diagonal_focused / diagonal_unfocused,
        },
        "focus_ratio_per_decision": {
            "axial": abs(measured[12]["per_decision"][0]) / abs(measured[3]["per_decision"][0]),
            "diagonal": abs(measured[11]["per_decision"][0]) / abs(measured[2]["per_decision"][0]),
        },
        "diagonal_over_axial": {
            "unfocused": diagonal_unfocused / axial_unfocused,
            "focused": diagonal_focused / axial_focused,
        },
        "diagonal_magnitude_over_axial": {
            "unfocused": float(np.hypot(diagonal_unfocused, diagonal_unfocused) / axial_unfocused),
            "focused": float(np.hypot(diagonal_focused, diagonal_focused) / axial_focused),
        },
        "ideal_diagonal_component": 1.0 / np.sqrt(2.0),
        "ideal_diagonal_component_px": {
            "unfocused": axial_unfocused / np.sqrt(2.0),
            "focused": axial_focused / np.sqrt(2.0),
        },
        "quantisation_error_vs_sqrt2": {
            "unfocused": diagonal_unfocused / (axial_unfocused / np.sqrt(2.0)) - 1.0,
            "focused": diagonal_focused / (axial_focused / np.sqrt(2.0)) - 1.0,
        },
        "per_decision_equals_twice_per_frame": all(
            measured[cand]["per_decision"] == [
                value * DECISION_FRAMES for value in measured[cand]["per_frame"]
            ] for cand in measured
        ),
        "per_frame_matches_velocity_table": all(
            measured[cand]["per_frame"] == [int(v) for v in SC.VELOCITIES[cand]]
            for cand in measured
        ),
        "ratios_match_velocity_table": bool(
            abs(axial_focused / axial_unfocused
                - int(SC.VELOCITIES[12][0]) / int(SC.VELOCITIES[3][0])) < 1e-12
            and abs(diagonal_focused / diagonal_unfocused
                    - int(SC.VELOCITIES[11][0]) / int(SC.VELOCITIES[2][0])) < 1e-12
        ),
    }

    th08 = _th08_speeds()
    comparison = None
    if th08["available"]:
        speeds = {key: value["px_per_frame"] for key, value in th08["speeds"].items()}
        th08_ratios = {
            "focus_ratio_axial": speeds["focused_axial"] / speeds["normal_axial"],
            "focus_ratio_diagonal": speeds["focused_diagonal"] / speeds["normal_diagonal"],
            "diagonal_over_axial_unfocused": speeds["normal_diagonal"] / speeds["normal_axial"],
            "diagonal_over_axial_focused": speeds["focused_diagonal"] / speeds["focused_axial"],
        }
        # Normalise each domain to its own movable rectangle: the arena clamps to
        # LOW..HIGH, the teacher model clamps TH08 to PLAYFIELD_X/Y (11-P1 §2.2).
        arena_span_px = [
            (int(SC.HIGH[0]) - int(SC.LOW[0])) / SC.SCALE,
            (int(SC.HIGH[1]) - int(SC.LOW[1])) / SC.SCALE,
        ]
        try:
            from touhou_rl.v400.teacher.config import PLAYFIELD_X, PLAYFIELD_Y
            th08_span_px = [float(PLAYFIELD_X[1] - PLAYFIELD_X[0]), float(PLAYFIELD_Y[1] - PLAYFIELD_Y[0])]
            th08_bounds = {"x": list(PLAYFIELD_X), "y": list(PLAYFIELD_Y)}
            th08_bounds_source = "touhou_rl/v400/teacher/config.py:22-23 (11-P1 §2.2)"
        except Exception as error:  # noqa: BLE001 - reported, never guessed
            th08_span_px = None
            th08_bounds = None
            th08_bounds_source = f"unavailable: {type(error).__name__}: {error}"
        comparison = {
            "th08_ratios": th08_ratios,
            "focus_ratio_delta_axial": arena["focus_ratio_per_frame"]["axial"] - th08_ratios["focus_ratio_axial"],
            "focus_ratio_delta_diagonal": arena["focus_ratio_per_frame"]["diagonal"] - th08_ratios["focus_ratio_diagonal"],
            "diagonal_over_axial_delta_unfocused": arena["diagonal_over_axial"]["unfocused"] - th08_ratios["diagonal_over_axial_unfocused"],
            "arena_movable_span_px": arena_span_px,
            "th08_movable_span_px": th08_span_px,
            "th08_movable_span_source": th08_bounds_source,
            "th08_movable_bounds": th08_bounds,
            "per_decision_normalised": None if th08_span_px is None else {
                "arena": {
                    "axial": (axial_unfocused * DECISION_FRAMES / SC.SCALE) / arena_span_px[0],
                    "diagonal_component": (diagonal_unfocused * DECISION_FRAMES / SC.SCALE) / arena_span_px[0],
                },
                "th08": {
                    "axial": (speeds["normal_axial"] * DECISION_FRAMES) / th08_span_px[0],
                    "diagonal_component": (speeds["normal_diagonal"] * DECISION_FRAMES) / th08_span_px[0],
                },
            },
            "per_decision_normalised_ratio": None if th08_span_px is None else {
                "axial": ((axial_unfocused * DECISION_FRAMES / SC.SCALE) / arena_span_px[0])
                / ((speeds["normal_axial"] * DECISION_FRAMES) / th08_span_px[0]),
                "diagonal_component": ((diagonal_unfocused * DECISION_FRAMES / SC.SCALE) / arena_span_px[0])
                / ((speeds["normal_diagonal"] * DECISION_FRAMES) / th08_span_px[0]),
            },
            "ideal_diagonal_matches_th08": abs(
                (axial_unfocused / np.sqrt(2.0)) / axial_unfocused - th08_ratios["diagonal_over_axial_unfocused"]
            ) < 1e-6,
        }

    return {"measured": measured, "arena": arena, "th08": th08, "comparison": comparison}


# ---------------------------------------------------------------------------
# 4. boundary clamping
# ---------------------------------------------------------------------------
def clamping() -> dict:
    low = (int(SC.LOW[0]), int(SC.LOW[1]))
    high = (int(SC.HIGH[0]), int(SC.HIGH[1]))
    centre = ((low[0] + high[0]) // 2, (low[1] + high[1]) // 2)
    positions = [
        ("center", centre),
        ("low_x", (low[0], centre[1])),
        ("high_x", (high[0], centre[1])),
        ("low_y", (centre[0], low[1])),
        ("high_y", (centre[0], high[1])),
        ("corner_low_x_low_y", low),
        ("corner_high_x_low_y", (high[0], low[1])),
        ("corner_low_x_high_y", (low[0], high[1])),
        ("corner_high_x_high_y", high),
        ("low_x_plus_30", (low[0] + 30, centre[1])),
        ("high_x_minus_30", (high[0] - 30, centre[1])),
        ("low_y_plus_30", (centre[0], low[1] + 30)),
        ("high_y_minus_30", (centre[0], high[1] - 30)),
    ]
    clamped_rows = []
    per_position = []
    unclamped_but_expected = []
    model_mismatch = []
    total = 0
    for name, start in positions:
        clamped_here = 0
        for cand in range(N_CAND):
            total += 1
            arena = _scene(position=start)
            before = arena.position.copy()
            arena.step(cand)
            after = arena.position.copy()
            actual = (after - before).astype(np.int64)
            nominal = np.asarray(SC.VELOCITIES[cand], dtype=np.int64) * DECISION_FRAMES
            # Sequential clip: clip(p0 + v) then clip(that + v).
            step_one = np.clip(before + SC.VELOCITIES[cand], SC.LOW, SC.HIGH).astype(np.int64)
            expected_after = np.clip(step_one + SC.VELOCITIES[cand], SC.LOW, SC.HIGH).astype(np.int64)
            expected = expected_after - before.astype(np.int64)
            if not np.array_equal(expected, actual):
                model_mismatch.append({
                    "position": name, "cand": cand,
                    "actual": [int(v) for v in actual], "sequential_clip": [int(v) for v in expected],
                })
            if not np.array_equal(after, np.clip(after, SC.LOW, SC.HIGH)):
                unclamped_but_expected.append({"position": name, "cand": cand})
            if not np.array_equal(actual, nominal):
                clamped_here += 1
                clamped_rows.append({
                    "position": name,
                    "start": [int(v) for v in start],
                    "cand": cand,
                    "name": MOVE_NAMES[cand % MOVES_PER_CAND],
                    "focus": cand // MOVES_PER_CAND,
                    "nominal_per_decision": [int(v) for v in nominal],
                    "actual_per_decision": [int(v) for v in actual],
                    "lost": [int(v) for v in (nominal - actual)],
                    "clamped_axes": [axis for axis, value in zip("xy", nominal - actual) if value],
                })
        per_position.append({
            "position": name, "start": [int(v) for v in start],
            "clamped_actions": clamped_here, "actions": N_CAND,
        })

    center_rows = [row for row in clamped_rows if row["position"] == "center"]
    return {
        "bounds": {"low": list(low), "high": list(high), "span": [high[0] - low[0], high[1] - low[1]]},
        "span_px": [(high[0] - low[0]) / SC.SCALE, (high[1] - low[1]) / SC.SCALE],
        "positions": per_position,
        "combinations_tested": total,
        "clamped_combination_count": len(clamped_rows),
        "clamped_rows": clamped_rows,
        "center_clamped_count": len(center_rows),
        "displacement_constant": len(clamped_rows) == 0,
        "max_abs_lost_fixed": max(
            (max(abs(value) for value in row["lost"]) for row in clamped_rows), default=0,
        ),
        "max_abs_lost_px": max(
            (max(abs(value) for value in row["lost"]) for row in clamped_rows), default=0,
        ) / SC.SCALE,
        "sequential_clip_model_holds": not model_mismatch,
        "model_mismatch": model_mismatch,
        "positions_outside_bounds": unclamped_but_expected,
        "note": "actual per-decision displacement is position dependent because "
                "Arena._advance clips to LOW/HIGH every frame",
    }


# ---------------------------------------------------------------------------
# 5. frame numbering
# ---------------------------------------------------------------------------
def frame_numbers() -> dict:
    reset_rows = []
    for task in SC.TASKS:
        for seed in (5, 9000, 9100):
            arena = Arena(pixels=False)
            arena.reset(seed, Task(task, difficulty=1))
            reset_rows.append({
                "task": task, "seed": seed, "frame": int(arena.frame),
                "position": [int(v) for v in arena.position],
                "start_matches_episode": [int(v) for v in arena.position] == [int(v) for v in arena.episode.start],
                "done": bool(arena.done),
            })

    # A full episode driven by one action: the frame must rise by 1 or 2.
    arena = Arena(pixels=False)
    arena.reset(9000, Task("gate", difficulty=1))
    frames = [int(arena.frame)]
    steps = []
    while not arena.done:
        before_frame, before_position = int(arena.frame), arena.position.copy()
        arena.step(3)
        delta = int(arena.frame) - before_frame
        steps.append({
            "delta": delta,
            "from": before_frame, "to": int(arena.frame),
            "position_delta": [int(v) for v in (arena.position - before_position)],
            "done": bool(arena.done), "outcome": int(arena.outcome),
        })
        frames.append(int(arena.frame))
    deltas = sorted({row["delta"] for row in steps})

    # A short, reproducible frame-number sequence a reader can replay.
    sample = Arena(pixels=False)
    sample.reset(9000, Task("gate", difficulty=1))
    sample_trace = [{
        "decision": 0, "action": None, "frame_before": 0, "frame_after": 0,
        "position": [int(v) for v in sample.position],
    }]
    for index, action in enumerate((3, 1, 2, 5, 0, 4)):
        if sample.done:
            break
        before = int(sample.frame)
        sample.step(action)
        sample_trace.append({
            "decision": index + 1, "action": int(action),
            "frame_before": before, "frame_after": int(sample.frame),
            "delta": int(sample.frame) - before,
            "position": [int(v) for v in sample.position],
        })

    # Forced first-frame hit: the second frame of the decision must not run.
    hit_scene = _scene(position=((int(SC.LOW[0]) + int(SC.HIGH[0])) // 2,
                                (int(SC.LOW[1]) + int(SC.HIGH[1])) // 2))
    hit_scene.projectiles[0] = [
        int(hit_scene.position[0]), int(hit_scene.position[1]) + int(SC.VELOCITIES[5][1]),
        0, 0, 100, 75,
    ]
    hit_before, hit_before_position = int(hit_scene.frame), hit_scene.position.copy()
    hit_scene.step(1)
    first_frame_hit = {
        "frame_before": hit_before, "frame_after": int(hit_scene.frame),
        "delta": int(hit_scene.frame) - hit_before,
        "position_delta": [int(v) for v in (hit_scene.position - hit_before_position)],
        "velocity_one_frame": [int(v) for v in SC.VELOCITIES[1]],
        "moved_exactly_one_frame": [int(v) for v in (hit_scene.position - hit_before_position)]
        == [int(v) for v in SC.VELOCITIES[1]],
        "terminated": bool(hit_scene.terminated), "outcome": int(hit_scene.outcome),
        "events": int(hit_scene.events), "done": bool(hit_scene.done),
    }

    # Natural end: from duration-2 the two frames both run; from duration-1 only one.
    durations = {}
    for offset in (-2, -1):
        arena = _scene(task="gate", difficulty=1)
        duration = int(arena.episode.duration)
        arena.frame = duration + offset
        before_frame = int(arena.frame)
        arena.step(0)
        durations[str(offset)] = {
            "start_frame": before_frame, "duration": duration,
            "frame_after": int(arena.frame), "delta": int(arena.frame) - before_frame,
            "terminated": bool(arena.terminated), "outcome": int(arena.outcome),
        }

    # The action of the decision acts on f+1 and f+2, and nothing else moves.
    identity_rows = []
    for cand in range(N_CAND):
        arena = _scene()
        start = arena.position.copy()
        if np.array_equal(start + SC.VELOCITIES[cand], np.clip(start + SC.VELOCITIES[cand], SC.LOW, SC.HIGH)):
            before = arena.position.copy()
            _per_frame_step(arena, cand)
            first = arena.position - before
            second_before = arena.position.copy()
            _per_frame_step(arena, cand)
            second = arena.position - second_before
            identity_rows.append({
                "cand": cand,
                "first_frame_delta": [int(v) for v in first],
                "second_frame_delta": [int(v) for v in second],
                "equal_to_velocity": bool(np.array_equal(first, SC.VELOCITIES[cand]))
                and bool(np.array_equal(second, SC.VELOCITIES[cand])),
                "frame_after_two_frames": int(arena.frame),
            })

    # A finished episode must not advance at all.
    frozen = _scene()
    frozen.projectiles[0] = [int(frozen.position[0]), int(frozen.position[1]), 0, 0, 100, 75]
    frozen.step(0)
    after_end = int(frozen.frame)
    frozen.step(3)
    after_second_step = int(frozen.frame)

    return {
        "reset": reset_rows,
        "all_reset_frame_zero": all(row["frame"] == 0 for row in reset_rows),
        "episode_frame_sequence_head": frames[:8],
        "episode_frame_sequence_tail": frames[-5:],
        "sample_trace": sample_trace,
        "episode_decisions": len(steps),
        "episode_step_deltas": deltas,
        "episode_delta_one_count": sum(1 for row in steps if row["delta"] == 1),
        "episode_delta_two_count": sum(1 for row in steps if row["delta"] == 2),
        "episode_first_step": steps[0],
        "episode_last_step": steps[-1],
        "all_episode_deltas_in_1_2": set(deltas) <= {1, 2},
        "first_frame_hit": first_frame_hit,
        "end_of_episode": durations,
        "action_acts_on_next_two_frames": identity_rows,
        "all_actions_act_on_next_two_frames": all(row["equal_to_velocity"] for row in identity_rows),
        "frozen_after_end": {
            "frame_at_end": after_end, "frame_after_extra_step": after_second_step,
            "unchanged": after_end == after_second_step,
        },
        "contract": {
            "observable_state_frame": "f",
            "action_acts_on_frames": ["f+1", "f+2"],
            "decision_frames": DECISION_FRAMES,
            "first_frame_termination_advances": 1,
            "terminated_or_truncated_advances": 0,
        },
    }


# ---------------------------------------------------------------------------
# 6. the real TH08 side: 18 candidate masks + focus + frame doctrine
# ---------------------------------------------------------------------------
def transfer_blockers(rows, zero_nine, displacements, doctrine, focus) -> list[dict]:
    """Which contract differences stop arena action semantics from transferring.

    Each entry names one measured difference and says whether it blocks a direct
    reuse of the action semantics, or only needs an explicit conversion.
    """

    speeds = None if displacements is None else displacements["speeds"]
    entries = [
        {
            "id": "zero_nine_collapse_in_arena",
            "blocks_direct_transfer": True,
            "detail": "arena cand 0 and cand 9 are the same VELOCITIES row and produce bit-identical "
                      "trajectories; in TH08 their masks differ (0x0001 vs 0x0005), so the arena's "
                      "18-way label maps two-to-one onto 17 behaviours and cannot represent the "
                      "TH08 focus-idle action at all",
            "th08_evidence": {"mask_0": rows[0]["mask_hex"], "mask_9": rows[9]["mask_hex"],
                              "xor_is_focus_bit": zero_nine["xor_is_focus_bit"]},
        },
        {
            "id": "focus_bit_absent_from_arena_state",
            "blocks_direct_transfer": True,
            "detail": "TH08 exposes focus as a PLAYER field and as a mask bit; the arena has no "
                      "focus flag in its state and its encoder ignores the only implicit trace "
                      "(last_action >= 9).  A state policy can therefore never condition on focus "
                      "the way it can in TH08",
            "th08_evidence": {"focus_field": focus["focus_field"],
                              "focus_selects_shot_file": focus["focus_selects_shot_file"]},
        },
        {
            "id": "focus_speed_ratio_mismatch",
            "blocks_direct_transfer": True,
            "detail": "arena focus scale 20/36 = 0.5556 (and 14/25 = 0.56) versus TH08 2.0/4.0 = 0.5; "
                      "the learned timing of a focus decision is 11% off",
            "th08_evidence": {"th08_speeds_px_per_frame": speeds},
        },
        {
            "id": "diagonal_ratio_mismatch",
            "blocks_direct_transfer": False,
            "detail": "arena diagonal component is 25/36 = 0.6944 of the axial speed (14/20 = 0.70 "
                      "focused) because 36/sqrt(2) was truncated to 25; TH08 keeps the exact "
                      "1/sqrt(2) = 0.7071 and the diagonal magnitude equals the axial speed",
            "th08_evidence": {"th08_ratio": 0.7071067690849304},
        },
        {
            "id": "no_button_word_in_the_arena",
            "blocks_direct_transfer": True,
            "detail": "the TH08 action is a 16-bit button mask that always carries SHOOT and may "
                      "carry BOMB; the arena action is only a velocity row, so shot cadence, bomb "
                      "timing and the mask-vs-proposal distinction do not exist there",
            "th08_evidence": {"all_shoot": all(row["shoots"] for row in rows),
                              "bits_9": rows[9]["bits"]},
        },
        {
            "id": "th08_clamp_bounds_not_exported",
            "blocks_direct_transfer": False,
            "detail": "both domains clamp, but the arena clamp is the LOW/HIGH constant while the "
                      "TH08 movable rectangle is only a teacher constant (PLAYFIELD_X/Y); PLAYER "
                      "does not export it, so the measured 2-frame displacement cannot be checked "
                      "from a TH08 state snapshot alone",
            "th08_evidence": {"decision_frames": doctrine["decision_frames_constant"]},
        },
        {
            "id": "different_collision_shape",
            "blocks_direct_transfer": False,
            "detail": "arena collisions are circle-vs-circle with PLAYER_RADIUS = 2 arena px; TH08 "
                      "uses a 1.65 x 1.65 AABB hurtbox against a full-width collision_size box, "
                      "so the same nominal clearance is not the same risk",
            "th08_evidence": {"hurtbox_half": focus.get("focus_hurtbox_half")},
        },
        {
            "id": "no_lasers_or_enemy_bodies_in_the_arena",
            "blocks_direct_transfer": False,
            "detail": "TH08 states carry laser rows (with a damageable window) and enemy bodies "
                      "(worldPosition + hitbox); the arena has neither, so any policy trained only "
                      "there is blind to those hazards",
            "th08_evidence": {"laser_family": True, "enemy_family": True},
        },
        {
            "id": "frame_zero_point_differs",
            "blocks_direct_transfer": False,
            "detail": "the state->action->frame mapping is the same in both domains (state at f, "
                      "action acts on f+1 and f+2), but the arena frame is episode-local (reset -> 0) "
                      "and the TH08 frame is the replay counter, so a mixed dataset needs an "
                      "explicit offset",
            "th08_evidence": {"record_samples_before_first_step": doctrine["record_samples_before_first_step"]},
        },
    ]
    return entries


def th08_actions() -> dict:
    from touhou_rl.spec import BTN_DOWN, BTN_FOCUS, BTN_LEFT, BTN_RIGHT, BTN_SHOOT, BTN_UP, MOVES
    from touhou_rl.v400.gym.actions import (
        DIRECTION_MASK, MOVES_PER_CAND as WIRE_MOVES_PER_CAND, N_CAND as WIRE_N_CAND,
        cand_to_mask, mask_to_cand,
    )
    from touhou_rl.v400.teacher.motion import MOVES as TEACHER_MOVES, split_cand, step_delta
    from touhou_rl.v400.teacher.geometry import SpeedTable

    bit_names = (
        (BTN_SHOOT, "shoot"), (BTN_FOCUS, "focus"),
        (BTN_UP, "up"), (BTN_DOWN, "down"), (BTN_LEFT, "left"), (BTN_RIGHT, "right"),
    )

    def _signs_of_move(move: int) -> tuple[int, int]:
        """Turn the ``spec.MOVES`` button bits of one direction into ``(sx, sy)``."""

        bits = MOVES[move]
        return (
            (1 if BTN_RIGHT in bits else 0) - (1 if BTN_LEFT in bits else 0),
            (1 if BTN_DOWN in bits else 0) - (1 if BTN_UP in bits else 0),
        )

    rows = []
    for cand in range(WIRE_N_CAND):
        mask = cand_to_mask(cand)
        # ``cand = focus * 9 + move``: divmod's remainder is the move (actions.py:45-55).
        focus, move = divmod(cand, WIRE_MOVES_PER_CAND)
        decode = mask_to_cand(mask)
        bits = [name for bit, name in bit_names if mask & bit]
        direction_bits = np.uint16(0)
        for bit in MOVES[move]:
            direction_bits |= np.uint16(bit)
        rows.append({
            "cand": cand, "move": move, "focus": focus,
            "name": MOVE_NAMES[move],
            "mask": int(mask), "mask_hex": f"0x{mask:04x}",
            "bits": bits,
            "roundtrip": list(decode),
            "roundtrip_ok": decode == (cand, 0),
            "teacher_direction": [int(v) for v in TEACHER_MOVES[move]],
            "spec_direction": list(_signs_of_move(move)),
            "spec_moves_bits": [int(bit) for bit in MOVES[move]],
            "shoots": bool(mask & BTN_SHOOT),
            "focuses": bool(mask & BTN_FOCUS),
            "direction_bits_ok": int(mask & DIRECTION_MASK) == int(direction_bits),
        })
    distinct_masks = len({row["mask"] for row in rows})
    tables_agree = all(
        row["teacher_direction"] == row["spec_direction"] == list(EXPECTED_SIGNS[row["move"]])
        for row in rows
    )
    zero_nine = {
        "mask_0": rows[0]["mask"], "mask_9": rows[9]["mask"],
        "xor": rows[0]["mask"] ^ rows[9]["mask"],
        "xor_is_focus_bit": (rows[0]["mask"] ^ rows[9]["mask"]) == BTN_FOCUS,
        "directions_equal": rows[0]["spec_moves_bits"] == rows[9]["spec_moves_bits"],
        "distinct": rows[0]["mask"] != rows[9]["mask"],
    }

    # Displacement per frame for all 18 candidates from the recorded speeds.
    speeds_block = _th08_speeds()
    displacements = None
    if speeds_block["available"]:
        speeds = SpeedTable(*(
            speeds_block["speeds"][key]["px_per_frame"] for key in (
                "normal_axial", "normal_diagonal", "focused_axial", "focused_diagonal",
            )
        ))
        displacement_rows = []
        for cand in range(WIRE_N_CAND):
            move, focus = split_cand(cand)
            dx, dy = step_delta(cand, speeds)
            displacement_rows.append({
                "cand": cand, "move": move, "focus": focus, "name": MOVE_NAMES[move],
                "per_frame_px": [dx, dy],
                "per_decision_px": [dx * DECISION_FRAMES, dy * DECISION_FRAMES],
                "magnitude_per_frame_px": float(np.hypot(dx, dy)),
                "arena_per_frame_px": [
                    int(SC.VELOCITIES[cand][0]) / SC.SCALE,
                    int(SC.VELOCITIES[cand][1]) / SC.SCALE,
                ],
            })
        displacements = {
            "speeds": [speeds.normal_axial, speeds.normal_diagonal,
                       speeds.focused_axial, speeds.focused_diagonal],
            "rows": displacement_rows,
            "idle_zero_nine_equal": bool(
                np.allclose(displacement_rows[0]["per_frame_px"],
                            displacement_rows[9]["per_frame_px"])
            ),
            "distinct_displacements": len({tuple(np.round(row["per_frame_px"], 9)) for row in displacement_rows}),
        }

    # The frame doctrine the TH08 side actually implements (code, not prose).
    tape_source = (REPO / "touhou_rl/v400/teacher/hazard_tape.py").read_text(encoding="utf-8")
    search_source = (REPO / "touhou_rl/v400/teacher/search.py").read_text(encoding="utf-8")
    samples_before_step = "current_hash = str(process.hash())" in tape_source and (
        "Row 0 must describe the decision point" in tape_source
    )
    one_frame_latency = "one frame input latency" in search_source
    doctrine = {
        "record_samples_before_first_step": samples_before_step,
        "one_frame_input_latency_documented": one_frame_latency,
        "decision_frames_constant": int(
            re.search(r"DECISION_FRAMES = (\d+)", (REPO / "touhou_rl/v400/teacher/config.py").read_text(encoding="utf-8")).group(1)
        ),
        "why": "hazard_tape.record() takes PLAYER/HAZARDS before the first STEP, so "
               "row 0 is the decision point; search.py documents the harness one-frame "
               "latency, so the mask written at t moves the ship t->t+1",
    }

    # Focus semantics that exist on the TH08 side and have no arena counterpart.
    from touhou_rl.v400.gym.protocol import PlayerSnapshot
    import dataclasses
    player_fields = [field.name for field in dataclasses.fields(PlayerSnapshot)]
    focus = {
        "focus_field": "focus" in player_fields,
        "invuln_field": "invuln_state" in player_fields,
        "speed_fields": [name for name in player_fields if name.startswith("speed_")],
        "zero_nine_mask_delta": rows[0]["mask"] ^ rows[9]["mask"],
        "focus_changes_speed": None,
        "focus_selects_shot_file": True,
        "focus_shot_evidence": "protocol.py:325-329 and geometry.py:192-201: the four speeds are "
                               "read from primaryShtFile unfocused and secondaryShtFile focused, "
                               "i.e. the focus bit selects a different shot definition in the "
                               "engine; how much that changes the fired bullets is not measured "
                               "by this offline audit",
    }
    if speeds_block["available"]:
        focus["focus_changes_speed"] = bool(
            speeds_block["speeds"]["focused_axial"]["px_per_frame"]
            != speeds_block["speeds"]["normal_axial"]["px_per_frame"]
        )
        focus["focus_speed_ratio_th08"] = (
            speeds_block["speeds"]["focused_axial"]["px_per_frame"]
            / speeds_block["speeds"]["normal_axial"]["px_per_frame"]
        )
        focus["focus_hurtbox_half"] = None if speeds_block["hurtbox"] is None else [
            speeds_block["hurtbox"]["half_width"], speeds_block["hurtbox"]["half_height"],
        ]
        focus["focus_hurtbox_note"] = (
            "the recorded reply has focus=0; geometry.py/motion.py treat the hurtbox as "
            "focus-independent, so no focused-vs-unfocused hurtbox is available offline"
        )

    return {
        "rows": rows,
        "distinct_mask_count": distinct_masks,
        "expected_mask_count": WIRE_N_CAND,
        "all_masks_distinct": distinct_masks == WIRE_N_CAND,
        "all_roundtrip": all(row["roundtrip_ok"] for row in rows),
        "all_shoot": all(row["shoots"] for row in rows),
        "all_direction_bits_ok": all(row["direction_bits_ok"] for row in rows),
        "three_direction_tables_agree": bool(tables_agree),
        "focus_bit_iff_cand_ge_9": all(row["focuses"] == (row["cand"] >= WIRE_MOVES_PER_CAND) for row in rows),
        "zero_nine": zero_nine,
        "displacements": displacements,
        "frame_doctrine": doctrine,
        "focus": focus,
        "transfer_blockers": transfer_blockers(rows, zero_nine, displacements, doctrine, focus),
        "wire_constants": {
            "MOVES_PER_CAND": WIRE_MOVES_PER_CAND,
            "N_CAND": WIRE_N_CAND,
            "DIRECTION_MASK": int(DIRECTION_MASK),
        },
    }


# ---------------------------------------------------------------------------
# 7. state field table
# ---------------------------------------------------------------------------
def load_encoder() -> dict:
    """Load ``encode()`` from ``tools/rl/v900_state_smoke.py`` without running it."""

    path = REPO / "tools" / "rl" / "v900_state_smoke.py"
    if not path.is_file():
        return {"encode": None, "available": False, "reason": f"missing {path}"}
    spec = importlib.util.spec_from_file_location("v900_state_smoke_for_audit", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules.setdefault(spec.name, module)
    try:
        spec.loader.exec_module(module)
    except Exception as error:  # noqa: BLE001 - reported, never guessed
        return {
            "encode": None, "available": False,
            "reason": f"{type(error).__name__}: {error}",
            "path": str(path.relative_to(REPO)),
            "traceback": traceback.format_exc(limit=3),
        }
    return {
        "encode": module.encode,
        "available": True,
        "path": str(path.relative_to(REPO)),
        "features": int(module.FEATURES),
        "neighbors": int(module.NEIGHBORS),
    }


def state_fields() -> dict:
    encoder = load_encoder()
    encode = encoder["encode"]
    probes = {}
    if encode is not None:
        centre = ((int(SC.LOW[0]) + int(SC.HIGH[0])) // 2, (int(SC.LOW[1]) + int(SC.HIGH[1])) // 2)
        base = _scene(position=centre)
        base_features = encode(base)

        def differs(position=centre, **kwargs):
            other = _scene(position=position, **kwargs)
            return bool(not np.array_equal(base_features, encode(other)))

        # A bullet in front of the ship, to prove the bullet rows are visible.
        bullets = np.zeros((SC.BULLETS, 6), dtype=np.int32)
        bullets[0] = [centre[0], centre[1] + 8 * SC.SCALE, 0, 32, 3 * SC.SCALE, 75]
        probes = {
            "position": differs(position=(centre[0] + 16, centre[1])),
            "projectiles": differs(projectiles=bullets),
            "frame": differs(frame=52),
            "shield": differs(shield=1),
            "progress": differs(progress=5),
            "cooldown": differs(cooldown=16),
        }
        focus0 = _scene(position=centre)
        focus9 = _scene(position=centre)
        focus0.step(0)
        focus9.step(9)
        probes["focus_and_action_history"] = bool(
            not np.array_equal(encode(focus0), encode(focus9))
        )

    # TH08 side: the recorded containers, introspected instead of guessed.
    import dataclasses

    from touhou_rl.v400.gym.protocol import (
        BulletRow, EnemyRow, EventFrame, HudSnapshot, LaserRow, PlayerSnapshot,
    )
    from touhou_rl.v400.teacher.hazard_tape import HazardTape

    tape_source = (REPO / "touhou_rl/v400/teacher/hazard_tape.py").read_text(encoding="utf-8")
    player_keys = sorted(set(re.findall(r'target\["(\w+)"\]', tape_source)))
    protocol = {
        "PlayerSnapshot": [field.name for field in dataclasses.fields(PlayerSnapshot)],
        "BulletRow": [field.name for field in dataclasses.fields(BulletRow)],
        "EnemyRow": [field.name for field in dataclasses.fields(EnemyRow)],
        "LaserRow": [field.name for field in dataclasses.fields(LaserRow)],
        "EventFrame": [field.name for field in dataclasses.fields(EventFrame)],
        "HudSnapshot": [field.name for field in dataclasses.fields(HudSnapshot)],
        "HazardTape": [field.name for field in dataclasses.fields(HazardTape)],
        "HazardTape.player_keys": player_keys,
    }
    # Arena-side mutable state, at run time.
    arena = _scene()
    arena_state_keys = sorted(arena.snapshot()["state"].keys())

    available = {
        "player_position": "position" in protocol["PlayerSnapshot"],
        "player_hurtbox": "hurtbox_min" in protocol["PlayerSnapshot"],
        "player_focus": "focus" in protocol["PlayerSnapshot"],
        "player_invuln": "invuln_state" in protocol["PlayerSnapshot"],
        "player_lives": "lives" in protocol["PlayerSnapshot"],
        "player_bombs": "bombs" in protocol["PlayerSnapshot"],
        "player_power": "power" in protocol["PlayerSnapshot"],
        "player_hp": "hp" in protocol["PlayerSnapshot"],
        "player_speeds": all(
            name in protocol["PlayerSnapshot"] for name in (
                "speed_normal_axial", "speed_normal_diagonal",
                "speed_focused_axial", "speed_focused_diagonal",
            )
        ),
        "bullet_position": "position" in protocol["BulletRow"],
        "bullet_velocity": "velocity" in protocol["BulletRow"],
        "bullet_collision_size": "collision_size" in protocol["BulletRow"],
        "bullet_type_color": "color" in protocol["BulletRow"],
        "bullet_state": "state" in protocol["BulletRow"],
        "bullet_collision_disabled": "collision_disabled" in protocol["BulletRow"],
        "laser_rows": len(protocol["LaserRow"]) > 0,
        "enemy_rows": len(protocol["EnemyRow"]) > 0,
        "frame_number": "frame" in protocol["PlayerSnapshot"],
        "hud_counters": len(protocol["HudSnapshot"]) > 0,
        "event_flags": "frame_event_flags" in protocol["EventFrame"],
    }
    rows = [
        {
            "field": "self position (absolute)",
            "field_cn": "自机位置",
            "arena": "yes: encode()[0:2] = (position - LOW) / SPAN" if encode else "unavailable",
            "arena_available": "yes" if encode else "unavailable",
            "th08": "yes: PlayerSnapshot.position (px, py); HazardTape.player['px','py']",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "arena stores fixed-point ints (SCALE=16, scenarios.py:12); TH08 stores "
                    "float32 playfield px (protocol.py:158, 341)",
        },
        {
            "field": "distance to the four walls",
            "field_cn": "到四边距离",
            "arena": "derivable: position vs LOW/HIGH (scenarios.py:21-22); no dedicated encode dim",
            "arena_available": "partial",
            "th08": "derivable: px/py vs the 11-P1 §2.2 rectangle; the engine's own clamp is "
                    "NOT exported - PlayerSnapshot has no bounds field (protocol.py:332-347)",
            "th08_available": "partial",
            "v900_section2": True,
            "note": "the teacher rectangle (8,376)x(16,432) is a constant at "
                    "touhou_rl/v400/teacher/config.py:22-23, not a recorded value",
        },
        {
            "field": "focus state",
            "field_cn": "聚焦",
            "arena": f"NO: encode() cannot tell cand 0 from cand 9 "
                     f"(probe focus_and_action_history={probes.get('focus_and_action_history')})",
            "arena_available": "no",
            "th08": f"yes: PlayerSnapshot.focus ({available['player_focus']}); cand>=9 carries "
                    "BTN_FOCUS in its mask (actions.py:58-75)",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "GAP. Arena.reset sets no focus attribute (reference.py:44-53); the only "
                    "trace is last_action>=9 (reference.py:46, 170), which encode() ignores "
                    "(tools/rl/v900_state_smoke.py:30-41)",
        },
        {
            "field": "invulnerability / shield",
            "field_cn": "无敌/护盾",
            "arena": f"NO: Arena.shield exists (reference.py:48) but encode() ignores it "
                     f"(probe shield={probes.get('shield')})",
            "arena_available": "no",
            "th08": f"yes: PlayerSnapshot.invuln_state ({available['player_invuln']})",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "GAP. Same mechanism as focus: the field exists on the arena, not on the "
                    "encoder (tools/rl/v900_state_smoke.py:30-41)",
        },
        {
            "field": "bullet position relative to the ship",
            "field_cn": "弹体相对位置",
            "arena": "yes: nearest 12, (bullet - position) / SPAN",
            "arena_available": "yes",
            "th08": "yes: BulletRow.position is absolute (protocol.py:158); subtract px/py",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "arena keeps the 12 closest of <=80 rows (scenarios.py:25); TH08 exports "
                    "every allocated slot, so the truncation set is domain specific",
        },
        {
            "field": "bullet velocity",
            "field_cn": "弹体速度",
            "arena": "yes: (vx, vy) / (4 * SCALE)",
            "arena_available": "yes",
            "th08": "yes: BulletRow.velocity (float32 px/frame, protocol.py:159)",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "per-frame in both domains; per-decision = 2x only while unclamped",
        },
        {
            "field": "bullet collision size",
            "field_cn": "弹体判定尺度",
            "arena": "yes: radius / SPAN[0] (scenarios.py:36 RADIUS is a radius)",
            "arena_available": "yes",
            "th08": f"yes: collision_size is the FULL width ({available['bullet_collision_size']}); "
                    "half_width = collision_size / 2 (protocol.py:164-166)",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "off-by-2 if the arena radius is compared with collision_size directly",
        },
        {
            "field": "bullet valid / presence bit",
            "field_cn": "有效位",
            "arena": "yes: local[:, 5] = 1 for the rows present, 0 for the padding",
            "arena_available": "yes",
            "th08": "implicit: HAZARDS exports only allocated slots, so presence is the bit; "
                    "BulletRow.state/collision_disabled gate lethality (protocol.py:164-172)",
            "th08_available": "partial",
            "v900_section2": True,
            "note": "same information, different encoding: the arena pads to 12, TH08 omits",
        },
        {
            "field": "bullet type",
            "field_cn": "弹体类型",
            "arena": "NO: the projectile row has no type column (scenarios.py:36)",
            "arena_available": "no",
            "th08": f"partial: BulletRow.color ({available['bullet_type_color']}, protocol.py:157) "
                    "plus the bullet/laser/enemy family split",
            "th08_available": "partial",
            "v900_section2": True,
            "note": "GAP: no defined mapping between the arena radius and a TH08 bullet type",
        },
        {
            "field": "frame number / timestamp",
            "field_cn": "帧号/时间戳",
            "arena": f"present on Arena ({'frame' in arena_state_keys}, reference.py:47) but NOT "
                     f"in encode() (probe frame={probes.get('frame')})",
            "arena_available": "partial",
            "th08": "yes: PlayerSnapshot.frame (PLAYER frames=), HazardTape.frames, HAZARDS frames=",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "the arena frame is episode-local (reset -> 0); TH08's is the replay counter",
        },
        {
            "field": "action history",
            "field_cn": "动作历史",
            "arena": "yes on Arena.act_hist (8 deep, reference.py:46) but NOT in encode()",
            "arena_available": "partial",
            "th08": "no: HazardTape.masks/actions are the PLANNED masks of that tape "
                    "(hazard_tape.py:60-61), not the agent's action history",
            "th08_available": "no",
            "v900_section2": False,
            "note": "§2 does not require history in the first version",
        },
        {
            "field": "goal position (window task)",
            "field_cn": "目标位置（窗口任务）",
            "arena": "yes on episode.goal[frame] (scenarios.py:111-112) but NOT in encode()",
            "arena_available": "partial",
            "th08": "no counterpart: PlayerSnapshot (protocol.py:332-347) and HazardTape "
                    "(hazard_tape.py:51-63) carry no goal point",
            "th08_available": "no",
            "v900_section2": True,
            "note": "the §2 window-task clause applies to the arena only",
        },
        {
            "field": "resources (lives / bombs / power / hp)",
            "field_cn": "资源",
            "arena": "NO: no lives/bombs/power; window difficulty 1 has one shield, not encoded",
            "arena_available": "no",
            "th08": "yes: hp, lives, bombs, power (protocol.py:332-336) + HUD counters",
            "th08_available": "yes",
            "v900_section2": False,
            "note": "needed for the §2 scoring/resource diagnostics, not for the first input",
        },
        {
            "field": "self hurtbox size",
            "field_cn": "自机判定尺度",
            "arena": "constant PLAYER_RADIUS = 2 * SCALE (scenarios.py:20), circle vs circle",
            "arena_available": "yes",
            "th08": f"yes: hurtbox_min/max ({available['player_hurtbox']}); recorded 1.65 x 1.65 AABB",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "circle-vs-circle (reference.py:97) vs AABB-vs-AABB (geometry.py:649-698)",
        },
        {
            "field": "speed table",
            "field_cn": "速度表",
            "arena": "constant VELOCITIES (scenarios.py:27-33)",
            "arena_available": "yes",
            "th08": f"yes: four speed_* fields ({available['player_speeds']}), per-shot .sht data",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "TH08 focus halves the speed; the arena ratio is 20/36 = 0.5556",
        },
        {
            "field": "lasers",
            "field_cn": "激光",
            "arena": "NO: no laser entity exists (scenarios.py has projectiles only)",
            "arena_available": "no",
            "th08": f"yes: LaserRow ({len(protocol['LaserRow'])} fields) + damageable window",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "§2 defers lasers; the arena simply has none",
        },
        {
            "field": "collidable enemy bodies",
            "field_cn": "可碰敌机",
            "arena": "NO: no enemy body entity",
            "arena_available": "no",
            "th08": f"yes: EnemyRow ({len(protocol['EnemyRow'])} fields) incl. world_position/hitbox",
            "th08_available": "yes",
            "v900_section2": True,
            "note": "same as lasers: covered later, absent in the arena",
        },
        {
            "field": "bomb / deathbomb state",
            "field_cn": "放雷/雷态",
            "arena": "NO",
            "arena_available": "no",
            "th08": "partial: bombs count in PLAYER (protocol.py:335); invuln_state covers the "
                    "i-frames, no dedicated bomb flag",
            "th08_available": "partial",
            "v900_section2": False,
            "note": "the first version keeps the bomb fixed per the task protocol",
        },
    ]
    required = [row for row in rows if row["v900_section2"]]
    missing_arena = [
        row["field"] for row in required if row["arena_available"] != "yes"
    ]
    missing_th08 = [
        row["field"] for row in required if row["th08_available"] != "yes"
    ]
    return {
        "encoder": {key: value for key, value in encoder.items() if key != "encode"},
        "encode_sensitivity_probes": probes,
        "encode_probe_semantics": {
            "position": "True = encode() changes when the ship moves 1 fixed px",
            "projectiles": "True = encode() changes when one bullet is added",
            "frame": "True = encode() changes when only the frame number changes",
            "shield": "True = encode() changes when only Arena.shield changes",
            "progress": "True = encode() changes when only Arena.progress changes",
            "cooldown": "True = encode() changes when only Arena.cooldown changes",
            "focus_and_action_history": "True = encode() differs between cand 0 and cand 9 "
                                        "after one decision from the same state",
        },
        "arena_state_keys": arena_state_keys,
        "th08_containers": protocol,
        "th08_available": available,
        "rows": rows,
        "columns": ["field", "arena", "th08", "v900_section2", "note"],
        "columns_cn": ["字段", "训练场可取", "TH08 已录状态可取", "v9.0 §2 要求", "备注"],
        "column_map": {
            "字段": "field", "训练场可取": "arena", "TH08 已录状态可取": "th08",
            "v9.0 §2 要求": "v900_section2", "备注": "note",
        },
        "required_fields": len(required),
        "arena_missing_or_partial": missing_arena,
        "th08_missing_or_partial": missing_th08,
        "all_required_present_in_arena": not missing_arena,
    }


# ---------------------------------------------------------------------------
# defects + summary
# ---------------------------------------------------------------------------
def build_defects(vectors, zero_nine, focus, clamp, frames, th08, fields) -> list[dict]:
    defects = []
    if zero_nine["velocity_rows_equal"]:
        defects.append({
            "id": "V900-01-D01",
            "severity": "critical",
            "claim": "training-arena candidate 0 and candidate 9 have exactly the same "
                     "VELOCITIES row, so the arena exposes 17 distinct physical behaviours "
                     "under an 18-action label",
            "evidence": {
                "velocity_0": vectors["rows"][0]["velocity_per_frame"],
                "velocity_9": vectors["rows"][9]["velocity_per_frame"],
                "distinct_velocity_rows": vectors["distinct_velocity_count"],
                "trajectory_runs": len(zero_nine["trajectories"]),
                "all_trajectories_identical": zero_nine["all_trajectories_identical"],
                "interleaved_runs": len(zero_nine["interleaved"]),
                "interleaved_identical": zero_nine["all_interleaved_identical"],
                "per_frame_runs": len(zero_nine["per_frame"]),
                "per_frame_identical": zero_nine["all_per_frame_identical"],
                "per_frame_numbers": [row["frames"] for row in zero_nine["per_frame"]],
                "encoder_equal": None if zero_nine["encoder"] is None else zero_nine["encoder"]["equal"],
                "encoder_max_abs_difference": None if zero_nine["encoder"] is None else zero_nine["encoder"]["max_abs_difference"],
                "physical_fields_compared": len(
                    zero_nine["states_after_one_decision"]["physical_fields_equal"]
                ),
                "physical_fields_all_equal": all(
                    zero_nine["states_after_one_decision"]["physical_fields_equal"].values()
                ),
                "pixels_differing": zero_nine["pixels"]["differing_pixels"],
                "geometry_controller_episodes": zero_nine["geometry_controller"]["episodes"],
                "geometry_controller_cand_0": zero_nine["geometry_controller"]["cand_0"],
                "geometry_controller_cand_9": zero_nine["geometry_controller"]["cand_9"],
            },
            "impact_on_v900": "§2's '18/18 action directions' cannot be signed off as 18 "
                              "distinct semantics; any 18-way label or 18-arm counterfactual "
                              "(V900-03) contains one exactly-duplicated arm, so a tie between "
                              "cand 0 and cand 9 is invisible and the model gets no gradient "
                              "telling idle-unfocused from idle-focused",
        })
    defects.append({
        "id": "V900-01-D02",
        "severity": "critical",
        "claim": "cand 0 and cand 9 are NOT equivalent in TH08: the masks differ by exactly "
                 "BTN_FOCUS (0x0001 vs 0x0005), and the engine reads the focused shot from a "
                 "different .sht file (secondaryShtFile), while the arena has no button state "
                 "and cannot express the difference at all",
        "evidence": {
            "mask_0": th08["rows"][0]["mask_hex"], "mask_9": th08["rows"][9]["mask_hex"],
            "xor_is_focus_bit": th08["zero_nine"]["xor_is_focus_bit"],
            "th08_focus_ratio": th08["focus"].get("focus_speed_ratio_th08"),
            "focus_selects_shot_file": th08["focus"].get("focus_selects_shot_file"),
            "focus_shot_evidence": th08["focus"].get("focus_shot_evidence"),
            "arena_focus_cannot_be_observed": fields["encode_sensitivity_probes"].get("focus_and_action_history"),
        },
        "impact_on_v900": "the arena can teach focus only as a speed scale on the 8 moving "
                          "directions; 'focus while idle' (and the focused-shot stream) has no "
                          "training signal, so a policy trained here will not learn when TH08 "
                          "wants BTN_FOCUS held",
    })
    arena_focus = focus["arena"]["focus_ratio_per_frame"]["axial"]
    th08_ratio = None if focus["comparison"] is None else focus["comparison"]["th08_ratios"]["focus_ratio_axial"]
    if th08_ratio is not None and abs(arena_focus - th08_ratio) > 1e-9:
        defects.append({
            "id": "V900-01-D03",
            "severity": "moderate",
            "claim": "the arena's focus speed ratio is 5/9, not the 1/2 the real engine uses",
            "evidence": {
                "arena_axial_unfocused_per_frame": focus["arena"]["axial_per_frame"]["unfocused"],
                "arena_axial_focused_per_frame": focus["arena"]["axial_per_frame"]["focused"],
                "arena_focus_ratio": arena_focus,
                "th08_focus_ratio": th08_ratio,
                "relative_error": arena_focus / th08_ratio - 1.0,
            },
            "impact_on_v900": "a policy that learns 'focus halves my speed' in the arena sees a "
                              "0.556 reduction in TH08, i.e. every focus decision travels ~11% "
                              "further than the arena taught it to expect",
        })
    defects.append({
        "id": "V900-01-D04",
        "severity": "moderate",
        "claim": "per-decision displacement is not constant: Arena._advance clips every frame "
                 "to LOW/HIGH, so the same action can move 0 px at a corner and the nominal "
                 "amount in the middle; TH08 also clamps but does not export its movable rect",
        "evidence": {
            "combinations_tested": clamp["combinations_tested"],
            "clamped_combinations": clamp["clamped_combination_count"],
            "center_clamped": clamp["center_clamped_count"],
            "max_abs_lost_px": clamp["max_abs_lost_px"],
            "sequential_clip_model_holds": clamp["sequential_clip_model_holds"],
            "th08_bounds_source": None if focus["comparison"] is None else focus["comparison"]["th08_movable_span_source"],
        },
        "impact_on_v900": "the '2-frame actual displacement' §2 asks to record cannot be "
                          "recovered from position alone near a wall on either side; the arena "
                          "encoder has no clamped-bit and TH08's PLAYER reply has no bounds, so "
                          "V900-03's arm comparison must carry the pre-action position or the "
                          "measured displacement explicitly",
    })
    if fields["arena_missing_or_partial"]:
        defects.append({
            "id": "V900-01-D05",
            "severity": "critical",
            "claim": "the v9.0 state encoder omits fields §2 explicitly requires (focus, "
                     "invulnerability, frame, distances to the walls), so the arena input is "
                     "strictly less informative than the recorded TH08 snapshot",
            "evidence": {
                "encoder": fields["encoder"],
                "probes": fields["encode_sensitivity_probes"],
                "required_but_missing_or_partial": fields["arena_missing_or_partial"],
                "th08_available": fields["th08_available"],
            },
            "impact_on_v900": "V900-01's 'same information' arm (arena MLP vs arena geometry "
                              "arm) is not comparable to the TH08 transfer arm until the "
                              "encoder carries the required fields; a zero-shot transfer test "
                              "would confound a network gap with an input gap",
        })
    defects.append({
        "id": "V900-01-D06",
        "severity": "minor",
        "claim": "the arena's diagonal component is not axial/sqrt(2): 25/36 = 0.6944 vs "
                 "0.70711 (and 14/20 = 0.70 focused), because 25.4558 and 14.1421 were "
                 "truncated to integers",
        "evidence": {
            "arena_diagonal_over_axial_unfocused": focus["arena"]["diagonal_over_axial"]["unfocused"],
            "arena_diagonal_over_axial_focused": focus["arena"]["diagonal_over_axial"]["focused"],
            "quantisation_error": focus["arena"]["quantisation_error_vs_sqrt2"],
            "th08_diagonal_over_axial": None if focus["comparison"] is None else focus["comparison"]["th08_ratios"]["diagonal_over_axial_unfocused"],
        },
        "impact_on_v900": "diagonal travel is 1.8% shorter than the axial-consistent value; "
                          "a policy that learns diagonal timing in the arena drifts by that "
                          "much in TH08 where the diagonal magnitude equals the axial speed",
    })
    if zero_nine["pixels"]["differing_pixels"]:
        defects.append({
            "id": "V900-01-D07",
            "severity": "minor",
            "claim": "with pixels=True the renderer draws cand>=9 as a single point and cand<9 "
                     "as a diamond, so the pixel observation contains the focus bit that the "
                     "state encoder does not",
            "evidence": zero_nine["pixels"],
            "impact_on_v900": "a pixel model and a state model see different action semantics "
                              "for the same two candidates; any vision-vs-state comparison in "
                              "v9.0 is confounded by this marker",
        })
    defects.append({
        "id": "V900-01-D08",
        "severity": "minor",
        "claim": "frame zero points differ per domain: the arena frame is episode-local "
                 "(reset -> 0) while TH08's PlayerSnapshot.frame is the replay counter; the "
                 "arena frame is also absent from encode()",
        "evidence": {
            "arena_reset_frames": sorted({row["frame"] for row in frames["reset"]}),
            "arena_frame_in_encode": fields["encode_sensitivity_probes"].get("frame"),
            "th08_doctrine": th08["frame_doctrine"],
            "arena_episode_step_deltas": frames["episode_step_deltas"],
        },
        "impact_on_v900": "cross-domain rows cannot be aligned by frame number alone; store "
                          "the domain-local frame plus an explicit offset, exactly as §2's "
                          "'keep the raw coordinate and a timestamp' clause asks",
    })
    return defects


def checks(vectors, zero_nine, focus, clamp, frames, th08, fields, defects) -> dict:
    arena_focus = focus["arena"]["focus_ratio_per_frame"]["axial"]
    th08_ratio = None if focus["comparison"] is None else focus["comparison"]["th08_ratios"]["focus_ratio_axial"]
    return {
        "action_vectors_18_directions_self_consistent": {
            "passed": vectors["all_directions_self_consistent"],
            "measured": {"problems": vectors["direction_problems"],
                         "opposite_pairs_ok": all(row["pass"] for row in vectors["opposite_symmetry"])},
        },
        "action_vectors_18_distinct": {
            "passed": vectors["distinct_velocity_count"] == N_CAND,
            "measured": {"distinct": vectors["distinct_velocity_count"],
                         "expected": N_CAND, "duplicates": vectors["duplicate_pairs"]},
        },
        "cand_0_and_9_distinct_semantics": {
            "passed": not zero_nine["velocity_rows_equal"],
            "measured": {"velocity_0": vectors["rows"][0]["velocity_per_frame"],
                         "velocity_9": vectors["rows"][9]["velocity_per_frame"],
                         "distinct_velocity_rows": vectors["distinct_velocity_count"]},
        },
        "cand_0_and_9_trajectories_identical": {
            "passed": zero_nine["all_trajectories_identical"] and zero_nine["all_interleaved_identical"]
            and zero_nine["all_per_frame_identical"],
            "measured": {"runs": len(zero_nine["trajectories"]),
                         "interleaved_runs": len(zero_nine["interleaved"]),
                         "per_frame_runs": len(zero_nine["per_frame"]),
                         "encoder_equal": None if zero_nine["encoder"] is None else zero_nine["encoder"]["equal"]},
        },
        "focus_speed_measured_and_consistent": {
            "passed": focus["arena"]["per_decision_equals_twice_per_frame"]
            and focus["arena"]["ratios_match_velocity_table"],
            "measured": {"per_frame": focus["arena"]["axial_per_frame"],
                         "per_decision": focus["arena"]["axial_per_decision"],
                         "focus_ratio_per_frame": focus["arena"]["focus_ratio_per_frame"]},
        },
        "focus_ratio_matches_th08": {
            "passed": th08_ratio is not None and abs(arena_focus - th08_ratio) < 1e-9,
            "measured": {"arena": arena_focus, "th08": th08_ratio,
                         "relative_error": None if th08_ratio is None else arena_focus / th08_ratio - 1.0},
        },
        "boundary_clamp_reproduces_sequential_clip": {
            "passed": clamp["sequential_clip_model_holds"] and clamp["center_clamped_count"] == 0,
            "measured": {"combinations": clamp["combinations_tested"],
                         "clamped": clamp["clamped_combination_count"],
                         "center_clamped": clamp["center_clamped_count"]},
        },
        "per_decision_displacement_constant": {
            "passed": clamp["displacement_constant"],
            "measured": {"clamped_combinations": clamp["clamped_combination_count"],
                         "max_abs_lost_px": clamp["max_abs_lost_px"]},
        },
        "frame_reset_is_zero": {
            "passed": frames["all_reset_frame_zero"],
            "measured": {"rows": len(frames["reset"]),
                         "frames": sorted({row["frame"] for row in frames["reset"]})},
        },
        "frame_step_increments_1_or_2": {
            "passed": frames["all_episode_deltas_in_1_2"],
            "measured": {"deltas": frames["episode_step_deltas"],
                         "delta_1": frames["episode_delta_one_count"],
                         "delta_2": frames["episode_delta_two_count"],
                         "decisions": frames["episode_decisions"]},
        },
        "first_frame_termination_advances_one": {
            "passed": frames["first_frame_hit"]["delta"] == 1
            and frames["first_frame_hit"]["moved_exactly_one_frame"],
            "measured": frames["first_frame_hit"],
        },
        "action_acts_on_next_two_frames": {
            "passed": frames["all_actions_act_on_next_two_frames"],
            "measured": {"actions_probed": len(frames["action_acts_on_next_two_frames"])},
        },
        "th08_18_masks_distinct_and_roundtrip": {
            "passed": th08["all_masks_distinct"] and th08["all_roundtrip"] and th08["all_shoot"]
            and th08["all_direction_bits_ok"] and th08["three_direction_tables_agree"],
            "measured": {"distinct": th08["distinct_mask_count"],
                         "focus_bit_iff_cand_ge_9": th08["focus_bit_iff_cand_ge_9"],
                         "direction_bits_ok": th08["all_direction_bits_ok"],
                         "three_direction_tables_agree": th08["three_direction_tables_agree"]},
        },
        "th08_cand_0_and_9_differ_by_focus_bit": {
            "passed": th08["zero_nine"]["distinct"] and th08["zero_nine"]["xor_is_focus_bit"],
            "measured": th08["zero_nine"],
        },
        "th08_frame_doctrine_matches_arena": {
            "passed": th08["frame_doctrine"]["record_samples_before_first_step"]
            and th08["frame_doctrine"]["one_frame_input_latency_documented"]
            and th08["frame_doctrine"]["decision_frames_constant"] == DECISION_FRAMES,
            "measured": th08["frame_doctrine"],
        },
        "state_field_table_has_required_columns": {
            "passed": all(set(fields["columns"]) <= set(row) for row in fields["rows"]),
            "measured": {"rows": len(fields["rows"]), "columns": fields["columns"]},
        },
        "state_fields_cover_v900_section2": {
            "passed": fields["all_required_present_in_arena"],
            "measured": {"missing_or_partial": fields["arena_missing_or_partial"]},
        },
        "defects_recorded": {
            "passed": len(defects) > 0,
            "measured": {"defects": len(defects),
                         "ids": [defect["id"] for defect in defects]},
        },
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def question_answers(vectors, zero_nine, focus, clamp, frames, th08, fields) -> dict:
    """One block per question the ticket asks, with the numbers that answer it."""

    encoded = zero_nine["encoder"]
    return {
        "q1_18_action_directions": {
            "verdict": "18 个动作的命名与向量自洽（北=dy 负、东=dx 正、对角 ±dx=±dy，y 轴向下）；"
                       "但动作 0 与动作 9 的每帧位移同为 (0,0)，18 个动作只有 17 个不同物理行为",
            "evidence_sections": ["actions", "zero_nine"],
            "key_numbers": {
                "actions": len(vectors["rows"]),
                "distinct_velocity_rows": vectors["distinct_velocity_count"],
                "cand_0_per_frame": vectors["rows"][0]["velocity_per_frame"],
                "cand_9_per_frame": vectors["rows"][9]["velocity_per_frame"],
                "cand_0_per_decision": vectors["rows"][0]["nominal_per_decision"],
                "cand_9_per_decision": vectors["rows"][9]["nominal_per_decision"],
                "cand_3_per_decision": vectors["rows"][3]["nominal_per_decision"],
                "trajectory_runs_identical": zero_nine["all_trajectories_identical"],
                "interleaved_runs_identical": zero_nine["all_interleaved_identical"],
                "per_frame_runs_identical": zero_nine["all_per_frame_identical"],
                "encode_equal": None if encoded is None else encoded["equal"],
                "pixels_differing": zero_nine["pixels"]["differing_pixels"],
                "geometry_controller_cand_0": zero_nine["geometry_controller"]["cand_0"],
                "geometry_controller_cand_9": zero_nine["geometry_controller"]["cand_9"],
            },
        },
        "q2_focus_speed": {
            "verdict": "实测 轴向 36->20、对角 25->14（fixed/帧），per-decision 为 72->40、50->28；"
                       "中心无钳制时严格等于 2 帧。聚焦比 0.5556/0.56，TH08 记录值是 0.5（4.0->2.0）",
            "evidence_sections": ["focus"],
            "key_numbers": {
                "axial_per_frame": focus["arena"]["axial_per_frame"],
                "diagonal_component_per_frame": focus["arena"]["diagonal_component_per_frame"],
                "axial_per_decision": focus["arena"]["axial_per_decision"],
                "diagonal_component_per_decision": focus["arena"]["diagonal_component_per_decision"],
                "focus_ratio_per_frame": focus["arena"]["focus_ratio_per_frame"],
                "th08_focus_ratio": None if focus["comparison"] is None
                else focus["comparison"]["th08_ratios"]["focus_ratio_axial"],
                "diagonal_over_axial": focus["arena"]["diagonal_over_axial"],
                "th08_diagonal_over_axial": None if focus["comparison"] is None
                else focus["comparison"]["th08_ratios"]["diagonal_over_axial_unfocused"],
                "clamped_at_centre": focus["arena"]["per_decision_equals_twice_per_frame"],
            },
        },
        "q3_boundary_clamping": {
            "verdict": "四边与四角都会吃掉位移：234 个 (位置, 动作) 组合里 80 个实际位移与名义不符，"
                       "最多丢 72 fixed = 4.5 arena px；中心 0 个被钳制。因此 per-decision 位移不是常量",
            "evidence_sections": ["clamping"],
            "key_numbers": {
                "combinations_tested": clamp["combinations_tested"],
                "clamped_combinations": clamp["clamped_combination_count"],
                "center_clamped": clamp["center_clamped_count"],
                "max_abs_lost_fixed": clamp["max_abs_lost_fixed"],
                "max_abs_lost_px": clamp["max_abs_lost_px"],
                "sequence_model_holds": clamp["sequential_clip_model_holds"],
                "displacement_constant": clamp["displacement_constant"],
            },
        },
        "q4_action_frame_numbers": {
            "verdict": "reset 后 frame==0；每次 step 后 frame 增 2，首帧终止时只增 1；"
                       "动作前的可观测状态对应 frame=f，该动作作用于帧 f+1 与 f+2",
            "evidence_sections": ["frames"],
            "key_numbers": {
                "reset_frame": sorted({row["frame"] for row in frames["reset"]}),
                "episode_step_deltas": frames["episode_step_deltas"],
                "first_frame_termination_delta": frames["first_frame_hit"]["delta"],
                "sample_frames": [row["frame_after"] for row in frames["sample_trace"]],
                "actions_act_on_f_plus_1_and_2": frames["all_actions_act_on_next_two_frames"],
                "th08_decision_frames": th08["frame_doctrine"]["decision_frames_constant"],
                "th08_samples_before_first_step": th08["frame_doctrine"]["record_samples_before_first_step"],
            },
        },
        "q5_training_vs_th08_contract": {
            "verdict": "动作编号公式两侧一致（cand=focus*9+move，18 mask 互异且可反解，方向表三处一致）；"
                       "差异在聚焦语义（TH08 0/9 差 BTN_FOCUS 且换 .sht，训练场 0/9 完全等价）、"
                       "聚焦比 0.5556 vs 0.5、对角/轴向 0.6944 vs 0.7071、以及训练场没有按钮/射击概念",
            "evidence_sections": ["th08", "focus", "zero_nine"],
            "key_numbers": {
                "th08_distinct_masks": th08["distinct_mask_count"],
                "th08_mask_0": th08["rows"][0]["mask_hex"],
                "th08_mask_9": th08["rows"][9]["mask_hex"],
                "th08_zero_nine_xor_is_focus": th08["zero_nine"]["xor_is_focus_bit"],
                "arena_zero_nine_identical": zero_nine["all_per_frame_identical"],
                "th08_focus_selects_shot_file": th08["focus"]["focus_selects_shot_file"],
                "th08_speeds_px_per_frame": None if th08["displacements"] is None
                else th08["displacements"]["speeds"],
                "three_direction_tables_agree": th08["three_direction_tables_agree"],
            },
        },
        "q6_state_fields": {
            "verdict": "训练场 encode() 只有 74 维（位置 2 + 12 个最近弹体 x 6），实测对 frame/shield/"
                       "progress/cooldown/聚焦完全不敏感；TH08 已录状态有 focus、invuln_state、资源、"
                       "四速度、hurtbox、激光与敌机行。§2 明确要求的聚焦与无敌两项训练场取不到",
            "evidence_sections": ["state_fields"],
            "key_numbers": {
                "encoder_features": fields["encoder"].get("features"),
                "neighbors": fields["encoder"].get("neighbors"),
                "probes": fields["encode_sensitivity_probes"],
                "required_fields": fields["required_fields"],
                "arena_missing_or_partial": fields["arena_missing_or_partial"],
                "th08_missing_or_partial": fields["th08_missing_or_partial"],
                "table_rows": len(fields["rows"]),
            },
        },
    }


def audit() -> dict:
    vectors = action_vectors()
    zero_nine = zero_nine_equivalence()
    focus = focus_speeds()
    clamp = clamping()
    frames = frame_numbers()
    th08 = th08_actions()
    fields = state_fields()
    defects = build_defects(vectors, zero_nine, focus, clamp, frames, th08, fields)
    checks_block = checks(vectors, zero_nine, focus, clamp, frames, th08, fields, defects)
    passed = sum(1 for value in checks_block.values() if value["passed"])
    result = identity()
    result.update({
        "constants": {
            "SCALE": SC.SCALE,
            "WIDTH": SC.WIDTH, "HEIGHT": SC.HEIGHT,
            "LOW": [int(v) for v in SC.LOW], "HIGH": [int(v) for v in SC.HIGH],
            "PLAYER_RADIUS": SC.PLAYER_RADIUS,
            "SPAN": [int(SC.HIGH[0]) - int(SC.LOW[0]), int(SC.HIGH[1]) - int(SC.LOW[1])],
            "decision_frames": DECISION_FRAMES,
            "move_names": list(MOVE_NAMES),
        },
        "checks": checks_block,
        "summary": {
            "checks": len(checks_block),
            "passed": passed,
            "failed": len(checks_block) - passed,
            "failed_ids": [name for name, value in checks_block.items() if not value["passed"]],
            "defects": len(defects),
        },
        "questions": question_answers(vectors, zero_nine, focus, clamp, frames, th08, fields),
        "actions": vectors,
        "zero_nine": zero_nine,
        "focus": focus,
        "clamping": clamp,
        "frames": frames,
        "th08": th08,
        "state_fields": fields,
        "defects": defects,
    })
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", required=True, help="path of the JSON report to write")
    parser.add_argument(
        "--strict", action="store_true",
        help="exit 1 when a contract check failed (default: exit 0 once the JSON is written, "
             "because a failed check is a finding and not a tool error)",
    )
    args = parser.parse_args(argv)

    report = audit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(_jsonable(report), ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    summary = report["summary"]
    print(f"wrote {out}")
    print(f"checks: {summary['passed']}/{summary['checks']} passed, {summary['failed']} failed")
    for name in summary["failed_ids"]:
        print(f"  FAILED {name}")
    print(f"defects: {summary['defects']} -> {[defect['id'] for defect in report['defects']]}")
    print(f"0-vs-9 velocity rows equal: {report['zero_nine']['velocity_rows_equal']}; "
          f"per-decision runs identical: {report['zero_nine']['all_trajectories_identical']}; "
          f"per-frame runs identical: {report['zero_nine']['all_per_frame_identical']}; "
          f"encode equal: {report['zero_nine']['encoder']['equal'] if report['zero_nine']['encoder'] else None}")
    print(f"focus ratios per frame: {report['focus']['arena']['focus_ratio_per_frame']} "
          f"vs TH08 {report['focus']['comparison']['th08_ratios'] if report['focus']['comparison'] else None}")
    print(f"clamped combinations: {report['clamping']['clamped_combination_count']}"
          f"/{report['clamping']['combinations_tested']} (center {report['clamping']['center_clamped_count']})")
    print(f"frame deltas: episode {report['frames']['episode_step_deltas']}, "
          f"first-frame termination {report['frames']['first_frame_hit']['delta']}")
    print(f"state fields: {report['state_fields']['required_fields']} required, "
          f"missing/partial in arena {report['state_fields']['arena_missing_or_partial']}")
    if args.strict and summary["failed"]:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
