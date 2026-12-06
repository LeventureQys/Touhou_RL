#!/usr/bin/env python3
"""v4.1.0 WP01.2b: non-learning baselines on the real engine.

Four fixed policies (``random``, ``still``, ``fixed_east``, ``fixed_west``) are
run through the same protocol as the v4.1.0 policy contract will use: one
:class:`~touhou_rl.v400.gym.env.Th08Env` per ``(policy, seed)``, a
:class:`~touhou_rl.v400.gym.env.StageStart` with ``resources="standard"`` and a
decision period of two logic frames.  The point is to measure the *floor* of the
protocol -- how long an episode lasts, how it ends, and how fast the engine
steps -- not to learn anything.

What it deliberately does **not** do: it never trains, never records a dataset,
never writes into ``touhou_rl/v400`` or any v4.0.0 evidence, and never launches
more than one engine at a time.

Termination evidence
--------------------
Termination is read from **engine state** (the ``game_over`` reply flag,
``F_DEATHS`` and ``F_STAGE`` of the 25-field state block) and then mapped onto
the pixel-event names :func:`touhou_rl.v410.boundary.classify_termination`
already reads, so the precedence is exactly the boundary module's
(``game_over`` > ``stage_clear`` > ``first_death`` > ``cap``) without
re-implementing it.  The environment is therefore constructed with
``privileged=True``, and every report records
``privilege = "engine_state_readonly"``.  **This is an engine-state baseline,
not a strict-pixel capability measurement**: nothing here claims the eventual
pixel-only policy can see deaths or stage clears.

Examples
--------
Short smoke (WSL, from the repository root)::

    xvfb-run -a /root/v400-venv/bin/python tools/rl/v410_baselines.py \\
        --engine /root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern \\
        --data-dir /root/v400-data/game \\
        --seeds 1 --policies still --max-frames 100 --out /tmp/v410_base_smoke.json

Main slice::

    xvfb-run -a /root/v400-venv/bin/python tools/rl/v410_baselines.py \\
        --engine ... --data-dir ... \\
        --seeds 1,2,3 --policies random,still,fixed_east,fixed_west \\
        --max-frames 19887 --out Document/Update/Alpha/v4.1.0/evidence/WP01/baselines.json

Exit codes: ``0`` every episode completed without an anomaly, ``1`` a run
reported an anomaly (engine exit, stalled frame counter, exception), ``2``
unusable arguments (missing engine/data dir, unknown policy, bad cap).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import statistics
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v400.gym.actions import N_CAND  # noqa: E402
from touhou_rl.v400.gym.env import (  # noqa: E402
    F_BOMBS,
    F_DEATHS,
    F_LIVES,
    F_SCORE,
    F_STAGE,
    StageStart,
    Th08Env,
    _f32_bits,
)
from touhou_rl.v410.boundary import classify_termination  # noqa: E402
from touhou_rl.v410.protocol import DECISION_FRAMES  # noqa: E402
from touhou_rl.v410.runtime import sha256_file  # noqa: E402

#: JSON schema tag written to every report.
SCHEMA = "v410-baselines/1"

#: Work package this tool belongs to.
WP = "WP01.2b"

#: The four non-learning policies, in canonical order.
POLICIES = ("random", "still", "fixed_east", "fixed_west")

#: Fixed ``(cand, bomb)`` per deterministic policy: cand 3 = E, 7 = W.
FIXED_ACTIONS: dict[str, tuple[int, int]] = {
    "still": (0, 0),
    "fixed_east": (3, 0),
    "fixed_west": (7, 0),
}

#: ``random`` draws candidate ids uniformly from ``0..N_CAND-1`` with this RNG
#: stream: ``numpy.random.default_rng(seed * RNG_STRIDE + RNG_SALT)``.
RNG_STRIDE = 1000
RNG_SALT = 17

#: How the report describes its own privilege level.
PRIVILEGE = "engine_state_readonly"

#: The default cap: one Touhou 8 stage is 19887 logic frames.
DEFAULT_MAX_FRAMES = 19887

#: Resources of a natural start (03 §5); practice starts are a different suite.
RESOURCES = "standard"


class BaselinesError(RuntimeError):
    """The slice cannot be executed as asked (bad argument, missing engine...)."""


# ---------------------------------------------------------------------------
# Policies
# ---------------------------------------------------------------------------
def make_rng(seed: int) -> np.random.Generator:
    """Return the per-``(policy, seed)`` RNG stream of the ``random`` policy.

    Deterministic by construction: the same ``seed`` gives the same candidate
    sequence in every process, which is what makes the baseline reproducible.
    """

    return np.random.default_rng(int(seed) * RNG_STRIDE + RNG_SALT)


def policy_choice(policy: str, rng: np.random.Generator | None = None) -> tuple[int, int]:
    """Return ``(cand, bomb)`` for one decision of ``policy``.

    ``still`` idles, ``fixed_east``/``fixed_west`` hold one direction and
    ``random`` draws a uniform candidate id from ``0..N_CAND-1``.  Bombing is
    always off: the baselines deliberately exclude it so the action space is
    exactly the 18 candidates.
    """

    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {list(POLICIES)}")
    if policy == "random":
        if rng is None:
            raise ValueError("the random policy needs an np.random.Generator")
        return int(rng.integers(0, N_CAND)), 0
    cand, bomb = FIXED_ACTIONS[policy]
    return int(cand), int(bomb)


# ---------------------------------------------------------------------------
# Termination
# ---------------------------------------------------------------------------
def termination_events(
    *,
    game_over: bool = False,
    stage_clear: bool = False,
    death: bool = False,
) -> dict[str, bool]:
    """Map engine-state termination facts onto the classifier's event names.

    The keys are the pixel-event names
    :func:`~touhou_rl.v410.boundary.classify_termination` accepts, so the
    precedence is the boundary module's and not a second copy of it.  The
    *evidence* behind the flags is engine state, which is why the report calls
    this an engine-state baseline; ``menu_visible``/``paused_visible`` are
    always false because a shadow episode is never in a menu.
    """

    return {
        "game_over_visible": bool(game_over),
        "stage_clear_visible": bool(stage_clear),
        "death_visible": bool(death),
        "menu_visible": False,
        "paused_visible": False,
    }


def classify_engine_termination(
    events: Mapping[str, Any], *, frame: int, cap: int
) -> str | None:
    """Return the termination type for one decision step, or ``None``.

    Thin, documented delegation to
    :func:`touhou_rl.v410.boundary.classify_termination`:
    ``game_over`` > ``stage_clear`` > ``first_death`` > ``cap``, and ``cap``
    only when no terminal event is observed at ``frame >= cap``.
    """

    return classify_termination(events, frame, cap)


# ---------------------------------------------------------------------------
# Episode
# ---------------------------------------------------------------------------
def _read_state(state: Mapping[int, int] | None) -> dict[str, float | int]:
    """Decode the tracked fields this tool logs (deaths/lives/bombs are floats)."""

    if state is None:
        raise RuntimeError("privileged state block is empty; cannot read engine state")
    return {
        "stage": int(state[F_STAGE]),
        "deaths": float(_f32_bits(int(state[F_DEATHS]))),
        "lives": float(_f32_bits(int(state[F_LIVES]))),
        "bombs": float(_f32_bits(int(state[F_BOMBS]))),
        "score": int(state[F_SCORE]),
    }


def _blank_result(policy: str, seed: int, max_frames: int) -> dict[str, Any]:
    """Return the result skeleton (JSON-stable even when a run fails early)."""

    return {
        "policy": policy,
        "seed": int(seed),
        "max_frames": int(max_frames),
        "end": None,
        "end_frame": None,
        "first_death_frame": None,
        "stage_clear_frame": None,
        "game_over_frame": None,
        "terminal_events": [],
        "frames": 0,
        "decisions": 0,
        "engine_frame_start": None,
        "engine_frame_end": None,
        "start": None,
        "final": None,
        "deaths_delta": None,
        "cand_counts": {},
        "reset_seconds": 0.0,
        "loop_seconds": 0.0,
        "wall_seconds": 0.0,
        "fps_frames": 0.0,
        "fps_decisions": 0.0,
        "anomalies": [],
        "status": "ok",
    }


def _finish_timing(result: dict[str, Any], started: float, clock: Callable[[], float]) -> None:
    """Fill wall clock and both throughput figures (fps over the decision loop)."""

    result["wall_seconds"] = round(max(0.0, clock() - started), 6)
    loop = float(result["loop_seconds"])
    frames = int(result["frames"])
    decisions = int(result["decisions"])
    result["fps_frames"] = round(frames / loop, 3) if loop > 0.0 else 0.0
    result["fps_decisions"] = round(decisions / loop, 3) if loop > 0.0 else 0.0


def run_episode(
    env: Any,
    *,
    policy: str,
    seed: int,
    max_frames: int = DEFAULT_MAX_FRAMES,
    stage: int = 0,
    difficulty: str = "normal",
    team: int = 0,
    resources: str = RESOURCES,
    decision_frames: int = DECISION_FRAMES,
    clock: Callable[[], float] = time.perf_counter,
    rng: np.random.Generator | None = None,
) -> dict[str, Any]:
    """Reset once and step ``env`` until a terminal type or the frame cap.

    ``env`` is duck-typed on the :class:`Th08Env` gym surface
    (``reset(start) -> (obs, info)``, ``step(cand, bomb) -> (obs, reward,
    terminated, truncated, info)``), so the loop is testable with a fake and
    never has to start the engine for the unit tests.  Every number in the
    returned dict comes from the engine replies of this run; nothing is filled
    in by hand.
    """

    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; expected one of {list(POLICIES)}")
    if int(max_frames) <= 0:
        raise ValueError(f"max_frames must be positive, got {max_frames}")
    if int(decision_frames) <= 0:
        raise ValueError(f"decision_frames must be positive, got {decision_frames}")

    rng = rng if rng is not None else make_rng(seed)
    result = _blank_result(policy, seed, max_frames)
    started = clock()

    reset_started = clock()
    try:
        _obs, info = env.reset(
            StageStart(
                stage=int(stage),
                difficulty=str(difficulty),
                team=int(team),
                seed=int(seed),
                resources=str(resources),
            )
        )
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        result["status"] = "fail"
        result["end"] = "error"
        result["anomalies"].append(f"reset failed: {type(exc).__name__}: {exc}")
        result["reset_seconds"] = round(max(0.0, clock() - reset_started), 6)
        _finish_timing(result, started, clock)
        return result
    result["reset_seconds"] = round(max(0.0, clock() - reset_started), 6)

    try:
        start_state = _read_state(info.state)
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        result["status"] = "fail"
        result["end"] = "error"
        result["anomalies"].append(f"state unreadable after reset: {type(exc).__name__}: {exc}")
        _finish_timing(result, started, clock)
        return result

    frame_start = int(getattr(info, "frame", 0) or 0)
    result["engine_frame_start"] = frame_start
    result["start"] = start_state
    result["final"] = dict(start_state)
    cand_counts: Counter[int] = Counter()

    loop_started = clock()
    frames = 0
    try:
        while True:
            cand, bomb = policy_choice(policy, rng)
            cand_counts[int(cand)] += 1
            _obs, _reward, terminated, truncated, info = env.step(cand, bomb)
            result["decisions"] += 1

            engine_frame = int(getattr(info, "frame", frame_start) or 0)
            frames = engine_frame - frame_start
            stalled = frames <= 0 or (
                result["decisions"] > 1 and frames <= int(result["frames"])
            )
            if stalled:
                # A shadow engine must publish an advancing frame counter.  If it
                # does not, stop instead of spinning: a stalled counter is an
                # anomaly, not survival.
                result["status"] = "fail"
                result["anomalies"].append(
                    f"decision {result['decisions']}: frame counter did not advance "
                    f"(start {frame_start}, now {engine_frame})"
                )
                result["end"] = result["end"] or "engine_stall"
                result["end_frame"] = frames
                break
            result["frames"] = frames
            result["engine_frame_end"] = engine_frame

            state = _read_state(info.state)
            result["final"] = state
            events = list(getattr(info, "events", ()) or ())
            game_over = bool(
                terminated
                or getattr(info, "game_over", False)
                or "game_over" in events
            )
            stage_clear = state["stage"] != start_state["stage"]
            first_death = state["deaths"] > start_state["deaths"]

            kind = classify_engine_termination(
                termination_events(
                    game_over=game_over, stage_clear=stage_clear, death=first_death
                ),
                frame=frames,
                cap=int(max_frames),
            )
            if kind is None and "exit" in events and not game_over:
                result["status"] = "fail"
                result["anomalies"].append(f"frame {frames}: engine exit reply")
                kind = "engine_exit"
            if kind is None and bool(truncated):
                kind = "cap"
            if kind is None:
                continue

            result["end"] = kind
            result["end_frame"] = frames
            result["terminal_events"] = events
            if kind == "first_death":
                result["first_death_frame"] = frames
            elif kind == "stage_clear":
                result["stage_clear_frame"] = frames
            elif kind == "game_over":
                result["game_over_frame"] = frames
            break
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        result["status"] = "fail"
        result["end"] = "error"
        result["anomalies"].append(f"step failed: {type(exc).__name__}: {exc}")
    finally:
        result["loop_seconds"] = round(max(0.0, clock() - loop_started), 6)
        result["cand_counts"] = {str(key): int(cand_counts[key]) for key in sorted(cand_counts)}
        final = result["final"] or {}
        if final and result["start"]:
            result["deaths_delta"] = round(
                float(final["deaths"]) - float(result["start"]["deaths"]), 6
            )
        _finish_timing(result, started, clock)
    return result


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------
def _mean(values: Sequence[float]) -> float:
    return round(float(sum(values)) / len(values), 3) if values else 0.0


def summarize(results: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return per-policy (and overall) frame/end/throughput aggregates."""

    summary: dict[str, Any] = {}
    for policy in POLICIES:
        rows = [row for row in results if row["policy"] == policy]
        if not rows:
            continue
        frames = [int(row["frames"]) for row in rows]
        loop = sum(float(row["loop_seconds"]) for row in rows)
        decisions = sum(int(row["decisions"]) for row in rows)
        total_frames = sum(frames)
        ends = Counter(str(row["end"]) for row in rows)
        summary[policy] = {
            "runs": len(rows),
            "seeds": [int(row["seed"]) for row in rows],
            "frames": {
                "mean": _mean(frames),
                "median": round(float(statistics.median(frames)), 3),
                "min": min(frames),
                "max": max(frames),
            },
            "ends": {key: int(ends[key]) for key in sorted(ends)},
            "decisions": decisions,
            "decisions_per_second": round(decisions / loop, 3) if loop > 0 else 0.0,
            "frames_per_second": round(total_frames / loop, 3) if loop > 0 else 0.0,
            "wall_seconds": round(sum(float(row["wall_seconds"]) for row in rows), 6),
            "mean_deaths": _mean([float((row["final"] or {}).get("deaths", 0.0)) for row in rows]),
            "status": "pass" if all(row["status"] == "ok" for row in rows) else "fail",
        }

    all_frames = [int(row["frames"]) for row in results]
    all_loop = sum(float(row["loop_seconds"]) for row in results)
    all_decisions = sum(int(row["decisions"]) for row in results)
    ends = Counter(str(row["end"]) for row in results)
    summary["overall"] = {
        "runs": len(results),
        "policies": len({row["policy"] for row in results}),
        "frames": {
            "mean": _mean(all_frames),
            "median": round(float(statistics.median(all_frames)), 3) if all_frames else 0.0,
            "min": min(all_frames) if all_frames else 0,
            "max": max(all_frames) if all_frames else 0,
        },
        "ends": {key: int(ends[key]) for key in sorted(ends)},
        "decisions": all_decisions,
        "decisions_per_second": round(all_decisions / all_loop, 3) if all_loop > 0 else 0.0,
        "frames_per_second": round(sum(all_frames) / all_loop, 3) if all_loop > 0 else 0.0,
        "status": "pass" if all(row["status"] == "ok" for row in results) else "fail",
    }
    return summary


def _default_env_factory(
    engine: str | os.PathLike[str],
    data_dir: str | os.PathLike[str],
    *,
    shm_name: str,
    role: str,
    max_frames: int,
) -> Th08Env:
    """One privileged shadow engine per episode; nothing else is shared."""

    return Th08Env(
        engine,
        data_dir,
        shm_name=shm_name,
        privileged=True,
        decision_frames=DECISION_FRAMES,
        max_frames=int(max_frames),
        role=role,
    )


def build_report(
    *,
    engine: str | os.PathLike[str],
    data_dir: str | os.PathLike[str],
    seeds: Sequence[int],
    policies: Sequence[str],
    max_frames: int,
    stage: int,
    difficulty: str,
    team: int,
    role: str,
    results: Sequence[Mapping[str, Any]],
    engine_sha256: str | None = None,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Assemble the ``v410-baselines/1`` report around already-run results."""

    engine_path = Path(engine)
    sha = engine_sha256 if engine_sha256 is not None else sha256_file(engine_path)
    summary = summarize(results)
    status = "pass" if all(row["status"] == "ok" for row in results) else "fail"
    return {
        "schema": SCHEMA,
        "wp": WP,
        "generated_at": generated_at
        or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "engine": {"path": str(engine_path), "sha256": sha},
        "role": str(role),
        "privilege": PRIVILEGE,
        "boundary": {
            "termination_source": (
                "engine state: the game_over reply flag, F_DEATHS and F_STAGE of "
                "the 25-field state block"
            ),
            "classifier": "touhou_rl.v410.boundary.classify_termination",
            "classifier_input": (
                "pixel-event names filled from engine-state evidence: "
                "game_over_visible / stage_clear_visible / death_visible; "
                "menu_visible and paused_visible are always false"
            ),
            "precedence": ["game_over", "stage_clear", "first_death", "cap"],
            "strict_pixel_evidence": False,
            "note": (
                "engine-state baseline, not a strict-pixel capability measurement; "
                "privileged=True is used only for termination and resource logging"
            ),
        },
        "config": {
            "engine": str(engine_path),
            "data_dir": str(data_dir),
            "seeds": [int(seed) for seed in seeds],
            "policies": [str(policy) for policy in policies],
            "max_frames": int(max_frames),
            "stage": int(stage),
            "difficulty": str(difficulty),
            "team": int(team),
            "decision_frames": DECISION_FRAMES,
            "resources": RESOURCES,
            "role": str(role),
            "rng": (
                f"numpy.random.default_rng(seed * {RNG_STRIDE} + {RNG_SALT}); "
                "one stream per (policy, seed) episode"
            ),
            "policies_desc": {
                "random": f"uniform candidate id in 0..{N_CAND - 1} per decision, bomb=0",
                "still": "cand=0 (idle), bomb=0",
                "fixed_east": "cand=3 (E), bomb=0",
                "fixed_west": "cand=7 (W), bomb=0",
            },
        },
        "host": {
            "hostname": socket.gethostname(),
            "python": platform.python_version(),
            "platform": platform.platform(),
            "numpy": np.__version__,
        },
        "results": [dict(row) for row in results],
        "summary": summary,
        "status": status,
        "limitations": [
            "engine-state baseline: termination is read from engine state (deaths/"
            "stage/game_over), not from pixels, so it is not a strict-pixel "
            "capability measurement",
            "stage 0 on difficulty normal with standard resources only; other "
            "stages/difficulties/resources are not covered",
            "one decision period of two frames and bomb=0 only; the 36-action "
            "student action space is not exercised",
            "a baseline floor is not a capability gate: no minimum survival "
            "requirement is asserted or implied by these numbers",
        ],
    }


def run_baselines(
    *,
    engine: str | os.PathLike[str],
    data_dir: str | os.PathLike[str],
    seeds: Sequence[int] = (1, 2, 3),
    policies: Sequence[str] = POLICIES,
    max_frames: int = DEFAULT_MAX_FRAMES,
    stage: int = 0,
    difficulty: str = "normal",
    team: int = 0,
    role: str = "shadow",
    out: str | os.PathLike[str] | None = None,
    quiet: bool = False,
    env_factory: Callable[..., Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    generated_at: str | None = None,
) -> dict[str, Any]:
    """Run every ``(policy, seed)`` episode and return the finished report.

    ``env_factory(engine, data_dir, shm_name=..., role=..., max_frames=...)``
    is the test injection point; the default constructs a privileged
    :class:`Th08Env` shadow engine.  ``out`` also writes the report as JSON.
    """

    engine_path = Path(engine)
    data_path = Path(data_dir)
    try:
        seed_list = [int(seed) for seed in seeds]
    except (TypeError, ValueError) as exc:
        raise BaselinesError(f"--seeds must hold integers: {exc}") from exc
    policy_list = [str(policy) for policy in policies]
    if not policy_list:
        raise BaselinesError("--policies must name at least one policy")
    for policy in policy_list:
        if policy not in POLICIES:
            raise BaselinesError(
                f"unknown policy {policy!r}; expected one of {list(POLICIES)}"
            )
    if not seed_list:
        raise BaselinesError("--seeds must name at least one seed")
    for seed in seed_list:
        if not 0 <= seed <= 0xFFFF:
            raise BaselinesError(f"seed out of range 0..65535: {seed}")
    if int(max_frames) <= 0:
        raise BaselinesError(f"--max-frames must be positive, got {max_frames}")
    if not engine_path.is_file():
        raise BaselinesError(f"engine binary not found: {engine_path}")
    if not data_path.is_dir():
        raise BaselinesError(f"data directory not found: {data_path}")

    def log(message: str) -> None:
        if not quiet:
            print(f"[v410b] {message}", file=sys.stderr, flush=True)

    factory = env_factory or _default_env_factory
    engine_sha = sha256_file(engine_path)
    log(f"engine {engine_path} sha256={engine_sha}")
    results: list[dict[str, Any]] = []
    counter = 0
    for policy in policy_list:
        for seed in seed_list:
            counter += 1
            shm_name = f"v410b-{os.getpid()}-{policy}-{seed}-{counter}"
            log(f"run {counter}/{len(policy_list) * len(seed_list)} {policy} seed={seed}")
            try:
                env = factory(
                    engine_path,
                    data_path,
                    shm_name=shm_name,
                    role=role,
                    max_frames=int(max_frames),
                )
                with env:
                    result = run_episode(
                        env,
                        policy=policy,
                        seed=seed,
                        max_frames=int(max_frames),
                        stage=int(stage),
                        difficulty=str(difficulty),
                        team=int(team),
                        clock=clock,
                    )
            except Exception as exc:  # noqa: BLE001 - the failure is the evidence
                result = _blank_result(policy, seed, int(max_frames))
                result["status"] = "fail"
                result["end"] = "error"
                result["anomalies"].append(
                    f"environment failed: {type(exc).__name__}: {exc}"
                )
            results.append(result)
            log(
                f"{policy} seed={seed} end={result['end']} frames={result['frames']} "
                f"decisions={result['decisions']} fps={result['fps_frames']}"
            )

    report = build_report(
        engine=engine_path,
        data_dir=data_path,
        seeds=seed_list,
        policies=policy_list,
        max_frames=int(max_frames),
        stage=int(stage),
        difficulty=str(difficulty),
        team=int(team),
        role=role,
        results=results,
        engine_sha256=engine_sha,
        generated_at=generated_at,
    )
    if out is not None:
        write_report(report, out)
        log(f"wrote {out}")
    return report


def write_report(report: Mapping[str, Any], out: str | os.PathLike[str]) -> Path:
    """Write ``report`` as indented UTF-8 JSON and return the path written."""

    path = Path(out)
    if path.parent and not path.parent.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return path


def report_exit_code(report: Mapping[str, Any]) -> int:
    """``0`` for a clean run, ``1`` when any episode reported an anomaly."""

    return 0 if report.get("status") == "pass" else 1


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def parse_seeds(text: str) -> list[int]:
    """``"1,2,3"`` -> ``[1, 2, 3]`` (whitespace tolerated, order preserved)."""

    values: list[int] = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            values.append(int(chunk))
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"not an integer: {chunk!r}") from exc
    if not values:
        raise argparse.ArgumentTypeError("no seed given")
    return values


def parse_policies(text: str) -> list[str]:
    """``"random,still"`` -> ``["random", "still"]``, validated against POLICIES."""

    values: list[str] = []
    for chunk in str(text).split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        if chunk not in POLICIES:
            raise argparse.ArgumentTypeError(
                f"unknown policy {chunk!r}; expected one of {list(POLICIES)}"
            )
        values.append(chunk)
    if not values:
        raise argparse.ArgumentTypeError("no policy given")
    return values


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v410_baselines",
        description=(
            "WP01.2b non-learning baselines (random/still/fixed) on the real "
            "engine; no training, no dataset capture"
        ),
    )
    parser.add_argument("--engine", required=True,
                        help="path to the th08-modern harness binary")
    parser.add_argument("--data-dir", required=True,
                        help="game data directory handed to the engine")
    parser.add_argument("--seeds", type=parse_seeds, default=parse_seeds("1,2,3"),
                        help="comma separated stage seeds (default: 1,2,3)")
    parser.add_argument("--policies", type=parse_policies,
                        default=parse_policies("random,still,fixed_east,fixed_west"),
                        help="comma separated policies from "
                             "random,still,fixed_east,fixed_west")
    parser.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES,
                        help=f"frame cap per episode (default: {DEFAULT_MAX_FRAMES})")
    parser.add_argument("--stage", type=int, default=0,
                        help="stage index 0..8 (default: 0)")
    parser.add_argument("--difficulty", default="normal",
                        help="easy|normal|hard|lunatic (default: normal)")
    parser.add_argument("--team", type=int, default=0,
                        help="team 0..11 (default: 0)")
    parser.add_argument("--role", choices=("shadow", "env"), default="shadow",
                        help="engine role: shadow (null device) or env (renders)")
    parser.add_argument("--out", default=None,
                        help="write the report JSON here (default: stdout summary)")
    parser.add_argument("--quiet", action="store_true",
                        help="suppress per-episode progress lines on stderr")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        report = run_baselines(
            engine=args.engine,
            data_dir=args.data_dir,
            seeds=args.seeds,
            policies=args.policies,
            max_frames=args.max_frames,
            stage=args.stage,
            difficulty=args.difficulty,
            team=args.team,
            role=args.role,
            out=args.out,
            quiet=args.quiet,
        )
    except BaselinesError as exc:
        print(f"v410_baselines: {exc}", file=sys.stderr)
        return 2

    summary = {
        "status": report["status"],
        "schema": report["schema"],
        "engine_sha256": report["engine"]["sha256"],
        "role": report["role"],
        "privilege": report["privilege"],
        "out": args.out,
        "results": [
            {
                "policy": row["policy"],
                "seed": row["seed"],
                "end": row["end"],
                "end_frame": row["end_frame"],
                "frames": row["frames"],
                "decisions": row["decisions"],
                "fps_frames": row["fps_frames"],
                "status": row["status"],
            }
            for row in report["results"]
        ],
        "summary": report["summary"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return report_exit_code(report)


if __name__ == "__main__":
    raise SystemExit(main())
