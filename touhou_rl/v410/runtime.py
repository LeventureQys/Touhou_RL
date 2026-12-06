"""v4.1.0 WP01.1b: real-engine consistency slice primitives.

This module is the importable half of ``tools/rl/v410_consistency.py``.  It
drives one :class:`~touhou_rl.v400.gym.env.Th08Env` per (seed, reset) pair,
records the engine's own 25-field hash for every advanced frame, and decides
whether repeated entries into the same stage are bit-identical.

What it does *not* do: it never takes a decision, never records a dataset,
never writes into ``touhou_rl/v400`` and never touches the v4.0.0 evidence.
The engine is reached through a duck-typed environment object (``reset`` /
``advance`` / ``last_reset_hash`` / ``shm`` / context manager), so the
comparison logic is testable without launching the game (see
``tests/test_v410_consistency.py``).

Determinism contract
--------------------
For one seed, every reset must produce the *same ordered list of frame hashes*
and the same ``RESET`` hash.  A different seed is expected to diverge; that
divergence is recorded (``cross_seed``) but is not a failure.  ``status`` is
``pass`` only when every same-seed repetition agrees byte-for-byte and no run
reported an error, a stale frame counter, or -- when pixel checking is on --
a differing observation digest.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import socket
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

#: JSON schema tag written to every report.
SCHEMA = "v410-consistency/1"

#: Pixel planes are compared every N frames when ``--pixel-check`` is on.
PIXEL_EVERY = 25

#: How many differing frames are kept per repetition (the count is exact).
MAX_DETAILS = 20

ROLES = ("env", "shadow")
PATTERNS = ("idle", "cycle")


class ConsistencyError(RuntimeError):
    """The slice cannot be executed as asked (bad argument, missing engine...)."""


# ---------------------------------------------------------------------------
# digests
# ---------------------------------------------------------------------------
def sha256_file(path: str | os.PathLike[str], chunk_size: int = 1 << 20) -> str:
    """SHA256 of a whole file, read in chunks (used for the engine binary)."""

    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            block = handle.read(chunk_size)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def sha256_lines(lines: Iterable[str]) -> str:
    """SHA256 of newline-terminated UTF-8 lines, in order.

    The trailing newline is part of the encoding on purpose: it keeps
    ``["ab", "c"]`` and ``["a", "bc"]`` distinct without a length prefix.
    """

    digest = hashlib.sha256()
    for line in lines:
        digest.update(str(line).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


def sequence_sha256(hashes: Sequence[str]) -> str:
    """Digest of one repetition's ordered per-frame hash sequence."""

    return sha256_lines(hashes)


def normalize_hash(value: Any) -> str | None:
    """Lowercase, stripped engine hash; ``None`` when the reply carried none."""

    if isinstance(value, bytes):
        try:
            value = value.decode("ascii")
        except UnicodeDecodeError:
            return None
    if not isinstance(value, str):
        return None
    text = value.strip().lower()
    return text or None


# ---------------------------------------------------------------------------
# action pattern
# ---------------------------------------------------------------------------
def action_mask(pattern: str, frame_index: int) -> int:
    """The raw button mask committed on frame ``frame_index`` (0-based).

    ``idle`` repeats the neutral mask (nothing held).  ``cycle`` walks the 18
    movement candidates every two frames with shooting always on, exactly as
    ``cand_to_mask((frame // 2) % 18, 0)``; the v4.0 helper is imported lazily
    so importing this module never pulls in the engine stack.
    """

    if pattern == "idle":
        return 0
    if pattern == "cycle":
        from touhou_rl.v400.gym.actions import cand_to_mask

        return int(cand_to_mask((int(frame_index) // 2) % 18, 0))
    raise ConsistencyError(f"unknown pattern: {pattern!r} (known: {PATTERNS})")


# ---------------------------------------------------------------------------
# comparisons
# ---------------------------------------------------------------------------
def compare_sequence_pair(
    base: Sequence[str],
    other: Sequence[str],
    *,
    ignore_length: bool = False,
) -> dict[str, Any]:
    """Compare one repetition against the seed's baseline, frame by frame.

    ``first_mismatch_frame`` is a 0-based index into the hash sequence, i.e.
    frame number ``index + 1`` of the slice.  A pure length difference (an
    aborted repetition) counts as a mismatch at the first missing frame unless
    ``ignore_length`` is set for a wall-clock-budget cut.
    """

    expected = list(base)
    actual = list(other)
    limit = min(len(expected), len(actual))
    mismatch = 0
    first: int | None = None
    details: list[dict[str, Any]] = []
    for index in range(limit):
        if expected[index] != actual[index]:
            mismatch += 1
            if first is None:
                first = index
            if len(details) < MAX_DETAILS:
                details.append(
                    {"frame": index, "expected": expected[index], "actual": actual[index]}
                )
    if not ignore_length and len(expected) != len(actual):
        mismatch += abs(len(expected) - len(actual))
        if first is None:
            first = limit
        if len(details) < MAX_DETAILS:
            details.append(
                {
                    "frame": limit,
                    "length_mismatch": True,
                    "expected_frames": len(expected),
                    "actual_frames": len(actual),
                }
            )
    return {
        "mismatch_count": mismatch,
        "first_mismatch_frame": first,
        "details": details,
        "expected_frames": len(expected),
        "actual_frames": len(actual),
    }


def first_divergence(base: Sequence[str], other: Sequence[str]) -> int | None:
    """0-based frame index of the first difference, or ``None`` if identical.

    A prefix relationship diverges at the first frame the shorter side does
    not have (``min(len)``), not at ``0``.
    """

    a = list(base)
    b = list(other)
    for index in range(min(len(a), len(b))):
        if a[index] != b[index]:
            return index
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


# ---------------------------------------------------------------------------
# journal
# ---------------------------------------------------------------------------
@dataclass
class ResetRun:
    """One ``reset`` + ``frames`` advance loop, with its own journal."""

    seed: int
    index: int
    shm_name: str
    iteration: int = 0
    requested_frames: int = 0
    reset_hash: str | None = None
    hashes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    stale: int = 0
    game_over_frame: int | None = None
    exit_frame: int | None = None
    budget_cut: bool = False
    wall_seconds: float = 0.0
    reset_wall_seconds: float = 0.0
    pixel_sequence_sha: str | None = None
    pixel_samples: int = 0
    mismatch: int = 0
    first_mismatch_frame: int | None = None

    @property
    def frames(self) -> int:
        return len(self.hashes)

    @property
    def fps(self) -> float:
        return self.frames / self.wall_seconds if self.wall_seconds > 0 else 0.0

    def as_record(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "reset": self.index,
            "iteration": self.iteration,
            "shm_name": self.shm_name,
            "requested_frames": self.requested_frames,
            "frames": self.frames,
            "hash_count": len(self.hashes),
            "wall_seconds": round(self.wall_seconds, 6),
            "reset_wall_seconds": round(self.reset_wall_seconds, 6),
            "fps": round(self.fps, 3),
            "sequence_sha256": sequence_sha256(self.hashes),
            "reset_hash": self.reset_hash,
            "mismatch": self.mismatch,
            "first_mismatch_frame": self.first_mismatch_frame,
            "stale": self.stale,
            "errors": list(self.errors),
            "game_over_frame": self.game_over_frame,
            "exit_frame": self.exit_frame,
            "budget_cut": self.budget_cut,
            "pixel_sequence_sha": self.pixel_sequence_sha,
            "pixel_samples": self.pixel_samples,
        }


# ---------------------------------------------------------------------------
# engine driving
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _host_info() -> dict[str, Any]:
    return {
        "fqdn": socket.gethostname(),
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "pid": os.getpid(),
    }


def _pixel_digests(env: Any) -> tuple[str, str]:
    """SHA256 of the encoded ``play`` and ``hud`` planes of the last frame."""

    shm = getattr(env, "shm", None)
    if shm is None:
        raise RuntimeError("environment exposes no shared block for pixel readback")
    from touhou_rl.v400.student.obs_spec_v3 import encode_planes_v3

    play, hud = encode_planes_v3(shm.pixels())
    return (
        hashlib.sha256(play.tobytes()).hexdigest(),
        hashlib.sha256(hud.tobytes()).hexdigest(),
    )


def _make_start(start_factory: Any, *, stage: int, difficulty: str, team: int,
                seed: int) -> Any:
    kwargs = {
        "stage": stage,
        "difficulty": difficulty,
        "team": team,
        "seed": seed,
        "resources": "standard",
    }
    if start_factory is not None:
        return start_factory(**kwargs)
    from touhou_rl.v400.gym.env import StageStart

    return StageStart(**kwargs)


def _drive_env(
    env: Any,
    *,
    seed: int,
    index: int,
    shm_name: str,
    frames: int,
    pattern: str,
    pixel_check: bool,
    deadline: float | None,
    clock: Callable[[], float],
    stage: int,
    difficulty: str,
    team: int,
    start_factory: Any,
) -> ResetRun:
    """Reset once and advance up to ``frames`` frames, journalling anomalies."""

    run = ResetRun(seed=seed, index=index, shm_name=shm_name, requested_frames=frames)
    started = clock()
    try:
        env.reset(
            _make_start(
                start_factory, stage=stage, difficulty=difficulty, team=team, seed=seed
            )
        )
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        run.wall_seconds = clock() - started
        run.errors.append(f"reset failed: {type(exc).__name__}: {exc}")
        return run
    run.reset_wall_seconds = clock() - started
    run.reset_hash = normalize_hash(getattr(env, "last_reset_hash", None))

    prev_frame: int | None = None
    pixel_lines: list[str] = []
    try:
        for frame_index in range(frames):
            if deadline is not None and clock() >= deadline:
                run.budget_cut = True
                break
            reply = env.advance(action_mask(pattern, frame_index), 1)
            advanced = int(getattr(reply, "advanced", 0))
            engine_frame = int(getattr(reply, "frame", -1))
            digest = normalize_hash(getattr(reply, "hash", None))
            if bool(getattr(reply, "exit", False)):
                run.exit_frame = frame_index
                run.errors.append(
                    f"frame {frame_index}: engine exit reply at frame {engine_frame}"
                )
                break
            if advanced != 1:
                run.errors.append(
                    f"frame {frame_index}: advanced={advanced} (expected 1)"
                )
                break
            if digest is None:
                run.errors.append(f"frame {frame_index}: empty engine hash")
                break
            if prev_frame is not None and engine_frame != prev_frame + advanced:
                run.stale += 1
                run.errors.append(
                    f"frame {frame_index}: frame counter {prev_frame} -> {engine_frame} "
                    f"(expected {prev_frame + advanced})"
                )
                break
            prev_frame = engine_frame
            run.hashes.append(digest)
            if bool(getattr(reply, "game_over", False)):
                run.game_over_frame = frame_index
                break
            if pixel_check and (frame_index + 1) % PIXEL_EVERY == 0:
                play_sha, hud_sha = _pixel_digests(env)
                pixel_lines.append(f"{frame_index + 1}:{play_sha}:{hud_sha}")
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        run.errors.append(f"advance failed: {type(exc).__name__}: {exc}")
    finally:
        run.wall_seconds = clock() - started
    if pixel_check and pixel_lines:
        run.pixel_sequence_sha = sha256_lines(pixel_lines)
        run.pixel_samples = len(pixel_lines)
    return run


def _default_env_factory(
    engine: str | os.PathLike[str],
    data_dir: str | os.PathLike[str],
    shm_name: str,
    role: str,
) -> Any:
    from touhou_rl.v400.gym.env import Th08Env

    return Th08Env(engine, data_dir, shm_name=shm_name, role=role, max_frames=200_000)


def _open_and_drive(
    factory: Callable[..., Any],
    *,
    engine: str,
    data_dir: str,
    seed: int,
    index: int,
    shm_name: str,
    frames: int,
    pattern: str,
    pixel_check: bool,
    deadline: float | None,
    clock: Callable[[], float],
    role: str,
    stage: int,
    difficulty: str,
    team: int,
    start_factory: Any,
) -> ResetRun:
    run = ResetRun(seed=seed, index=index, shm_name=shm_name, requested_frames=frames)
    started = clock()
    try:
        env = factory(engine, data_dir, shm_name, role)
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        run.wall_seconds = clock() - started
        run.errors.append(f"env start failed: {type(exc).__name__}: {exc}")
        return run
    try:
        with env:
            run = _drive_env(
                env,
                seed=seed,
                index=index,
                shm_name=shm_name,
                frames=frames,
                pattern=pattern,
                pixel_check=pixel_check,
                deadline=deadline,
                clock=clock,
                stage=stage,
                difficulty=difficulty,
                team=team,
                start_factory=start_factory,
            )
    except Exception as exc:  # noqa: BLE001 - the failure is the evidence
        run.errors.append(f"env run failed: {type(exc).__name__}: {exc}")
        if run.wall_seconds <= 0:
            run.wall_seconds = clock() - started
    return run


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------
def build_report(
    *,
    engine: str,
    engine_sha256: str,
    engine_size: int,
    data_dir: str,
    config: dict[str, Any],
    mode: str,
    runs_by_seed: dict[int, list[ResetRun]],
    wall_seconds: float,
    started_utc: str,
    pixel_check: bool,
    minutes: float,
) -> dict[str, Any]:
    """Fold the per-repetition journals into the schema-tagged report."""

    seeds_out: list[dict[str, Any]] = []
    failures: list[str] = []
    cross_seed: list[dict[str, Any]] = []
    first_sequences: dict[int, list[str]] = {}
    totals = {"frames": 0, "resets": 0, "errors": 0, "stale": 0}
    pixel_state = {"enabled": bool(pixel_check), "every": PIXEL_EVERY,
                   "identical": None if not pixel_check else True, "samples": 0}

    for seed in config["seeds"]:
        runs = runs_by_seed.get(seed, [])
        if not runs:
            failures.append(f"seed {seed}: no repetition recorded")
            seeds_out.append(
                {
                    "seed": seed,
                    "resets": [],
                    "frames": 0,
                    "sequence_sha256": None,
                    "identical": False,
                    "mismatch_count": 0,
                    "first_mismatch_frame": None,
                    "mismatch_details": [],
                    "reset_hash_mismatch": False,
                    "errors": 1,
                    "stale": 0,
                    "pixel_sequence_sha256": None,
                    "pixel_identical": None,
                }
            )
            totals["errors"] += 1
            continue

        base_run = runs[0]
        base = base_run.hashes
        first_sequences[seed] = list(base)
        base_run.mismatch = 0
        base_run.first_mismatch_frame = None

        reset_hashes = [run.reset_hash for run in runs]
        known_reset_hashes = [value for value in reset_hashes if value is not None]
        reset_hash_mismatch = len(set(known_reset_hashes)) > 1

        total_mismatch = 0
        first_mismatch: int | None = None
        mismatch_details: list[dict[str, Any]] = []
        for position, run in enumerate(runs):
            run.iteration = position
            if position == 0:
                continue
            comparison = compare_sequence_pair(
                base, run.hashes, ignore_length=run.budget_cut
            )
            run.mismatch = comparison["mismatch_count"]
            run.first_mismatch_frame = comparison["first_mismatch_frame"]
            if run.mismatch:
                total_mismatch += run.mismatch
                mismatch_details.append(
                    {
                        "iteration": position,
                        "reset": run.index,
                        "first_mismatch_frame": run.first_mismatch_frame,
                        "mismatch_count": run.mismatch,
                    }
                )
                if run.first_mismatch_frame is not None and (
                    first_mismatch is None or run.first_mismatch_frame < first_mismatch
                ):
                    first_mismatch = run.first_mismatch_frame

        seed_errors = sum(len(run.errors) for run in runs)
        seed_stale = sum(run.stale for run in runs)
        seed_frames = sum(run.frames for run in runs)
        totals["frames"] += seed_frames
        totals["resets"] += len(runs)
        totals["errors"] += seed_errors
        totals["stale"] += seed_stale

        pixel_hashes = [run.pixel_sequence_sha for run in runs if run.pixel_sequence_sha]
        pixel_samples = sum(run.pixel_samples for run in runs)
        pixel_identical: bool | None = None
        if pixel_check:
            pixel_identical = len(pixel_hashes) == len(runs) and len(set(pixel_hashes)) <= 1
            pixel_state["samples"] += pixel_samples
            if not pixel_identical:
                pixel_state["identical"] = False

        identical = (
            total_mismatch == 0
            and not reset_hash_mismatch
            and seed_errors == 0
            and seed_stale == 0
            and pixel_identical is not False
        )

        for run in runs:
            if run.errors:
                failures.append(
                    f"seed {seed} reset {run.index}: {len(run.errors)} error(s): "
                    f"{run.errors[0]}"
                )
            if run.mismatch:
                failures.append(
                    f"seed {seed} reset {run.index} (iteration {run.iteration}): "
                    f"{run.mismatch} frame hash mismatch(es), first at frame index "
                    f"{run.first_mismatch_frame}"
                )
        if reset_hash_mismatch:
            failures.append(f"seed {seed}: RESET hash differs across repetitions")
        if pixel_identical is False:
            failures.append(f"seed {seed}: pixel plane digest differs across repetitions")

        seeds_out.append(
            {
                "seed": seed,
                "resets": [run.as_record() for run in runs],
                "frames": seed_frames,
                "sequence_sha256": sequence_sha256(base),
                "identical": identical,
                "mismatch_count": total_mismatch,
                "first_mismatch_frame": first_mismatch,
                "mismatch_details": mismatch_details,
                "reset_hash_mismatch": reset_hash_mismatch,
                "errors": seed_errors,
                "stale": seed_stale,
                "pixel_sequence_sha256": pixel_hashes[0] if pixel_hashes else None,
                "pixel_identical": pixel_identical,
            }
        )

    ordered_seeds = [seed for seed in config["seeds"] if seed in first_sequences]
    for left in range(len(ordered_seeds)):
        for right in range(left + 1, len(ordered_seeds)):
            a = ordered_seeds[left]
            b = ordered_seeds[right]
            sequence_a = first_sequences[a]
            sequence_b = first_sequences[b]
            divergence = first_divergence(sequence_a, sequence_b)
            cross_seed.append(
                {
                    "a": a,
                    "b": b,
                    "first_divergence_frame": divergence,
                    "identical": divergence is None,
                    "frames": [len(sequence_a), len(sequence_b)],
                }
            )

    all_seed_identical = len(seeds_out) == len(config["seeds"]) and all(
        item["identical"] for item in seeds_out
    )
    status = (
        "pass"
        if all_seed_identical and totals["errors"] == 0 and totals["stale"] == 0
        else "fail"
    )
    if pixel_check and pixel_state["identical"] is False and status == "pass":
        status = "fail"

    report: dict[str, Any] = {
        "schema": SCHEMA,
        "status": status,
        "generated_utc": _utc_now(),
        "started_utc": started_utc,
        "wall_seconds": round(wall_seconds, 3),
        "mode": mode,
        "engine": {
            "path": str(engine),
            "sha256": engine_sha256,
            "size_bytes": int(engine_size),
        },
        "data_dir": str(data_dir),
        "host": _host_info(),
        "config": config,
        "seeds": seeds_out,
        "cross_seed": cross_seed,
        "pixel_check": pixel_state,
        "totals": totals,
        "failures": failures,
    }
    if mode == "stability":
        report["stability"] = {
            "minutes": minutes,
            "iterations": totals["resets"],
            "frames": totals["frames"],
            "errors": totals["errors"],
            "stale": totals["stale"],
            "wall_seconds": round(wall_seconds, 3),
            "seeds_identical": all_seed_identical,
        }
    return report


def report_exit_code(report: dict[str, Any]) -> int:
    """``0`` for a passing slice, ``1`` for a consistency failure."""

    return 0 if report.get("status") == "pass" else 1


# ---------------------------------------------------------------------------
# entry point
# ---------------------------------------------------------------------------
def run_consistency(
    *,
    engine: str | os.PathLike[str],
    data_dir: str | os.PathLike[str],
    seeds: Sequence[int],
    resets: int = 3,
    frames: int = 1000,
    role: str = "shadow",
    pattern: str = "idle",
    pixel_check: bool = False,
    minutes: float = 0.0,
    out: str | os.PathLike[str] | None = None,
    stage: int = 0,
    difficulty: str = "normal",
    team: int = 0,
    env_factory: Callable[..., Any] | None = None,
    start_factory: Callable[..., Any] | None = None,
    clock: Callable[[], float] = time.perf_counter,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the WP01.1b consistency slice and return (optionally write) its report.

    ``minutes > 0`` switches to wall-clock stability mode: the seed/reset plan
    repeats until the budget is spent, and the last repetition may be cut short
    (``budget_cut``).  ``env_factory(engine, data_dir, shm_name, role)`` and
    ``start_factory(**stage_start_kwargs)`` are injection points for tests; the
    defaults construct the real :class:`Th08Env` and :class:`StageStart`.
    """

    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ConsistencyError("at least one seed is required")
    if len(set(seed_list)) != len(seed_list):
        raise ConsistencyError(f"duplicate seeds: {seed_list}")
    if role not in ROLES:
        raise ConsistencyError(f"unknown role: {role!r} (known: {ROLES})")
    if pattern not in PATTERNS:
        raise ConsistencyError(f"unknown pattern: {pattern!r} (known: {PATTERNS})")
    if pixel_check and role != "env":
        raise ConsistencyError(
            "--pixel-check needs --role env: a shadow engine has no rendered pixels"
        )
    if int(resets) < 1:
        raise ConsistencyError(f"resets must be >= 1, got {resets}")
    if int(frames) < 1:
        raise ConsistencyError(f"frames must be >= 1, got {frames}")
    if float(minutes) < 0:
        raise ConsistencyError(f"minutes must be >= 0, got {minutes}")
    for seed in seed_list:
        if not 0 <= seed <= 0xFFFF:
            raise ConsistencyError(f"seed out of range: {seed}")
    engine_path = Path(engine)
    if not engine_path.is_file():
        raise ConsistencyError(f"engine binary not found: {engine_path}")
    data_path = Path(data_dir)
    if not data_path.is_dir():
        raise ConsistencyError(f"game data dir not found: {data_path}")

    factory = env_factory or _default_env_factory
    started = clock()
    started_utc = _utc_now()
    engine_sha = sha256_file(engine_path)
    engine_size = engine_path.stat().st_size
    budget = float(minutes) * 60.0
    deadline = started + budget if budget > 0 else None
    mode = "stability" if deadline is not None else "frames"

    config: dict[str, Any] = {
        "seeds": seed_list,
        "resets": int(resets),
        "frames": int(frames),
        "role": role,
        "pattern": pattern,
        "pixel_check": bool(pixel_check),
        "minutes": float(minutes),
        "stage": int(stage),
        "difficulty": difficulty,
        "team": int(team),
    }

    runs_by_seed: dict[int, list[ResetRun]] = {seed: [] for seed in seed_list}
    counter = 0
    cycle = 0
    stop = False
    while not stop:
        if deadline is not None and clock() >= deadline:
            break
        progressed = False
        for seed in seed_list:
            if stop:
                break
            for index in range(int(resets)):
                if deadline is not None and clock() >= deadline:
                    stop = True
                    break
                counter += 1
                shm_name = f"v410c-{os.getpid()}-{seed}-{index}-{counter}"
                run = _open_and_drive(
                    factory,
                    engine=str(engine_path),
                    data_dir=str(data_path),
                    seed=seed,
                    index=index,
                    shm_name=shm_name,
                    frames=int(frames),
                    pattern=pattern,
                    pixel_check=bool(pixel_check),
                    deadline=deadline,
                    clock=clock,
                    role=role,
                    stage=int(stage),
                    difficulty=difficulty,
                    team=int(team),
                    start_factory=start_factory,
                )
                runs_by_seed[seed].append(run)
                progressed = True
                if log is not None:
                    log(
                        f"seed={seed} reset={index} iteration={len(runs_by_seed[seed]) - 1} "
                        f"frames={run.frames}/{int(frames)} wall={run.wall_seconds:.3f}s "
                        f"fps={run.fps:.1f} errors={len(run.errors)} stale={run.stale} "
                        f"sequence={sequence_sha256(run.hashes)}"
                    )
        if deadline is None:
            break
        if not progressed:
            break
        cycle += 1
        if cycle >= 100_000:  # pragma: no cover - absurd clock only
            break

    wall_seconds = clock() - started
    report = build_report(
        engine=str(engine_path),
        engine_sha256=engine_sha,
        engine_size=engine_size,
        data_dir=str(data_path),
        config=config,
        mode=mode,
        runs_by_seed=runs_by_seed,
        wall_seconds=wall_seconds,
        started_utc=started_utc,
        pixel_check=bool(pixel_check),
        minutes=float(minutes),
    )
    if out is not None:
        write_report(report, out)
    return report


def write_report(report: dict[str, Any], out: str | os.PathLike[str]) -> Path:
    """Write ``report`` as UTF-8 JSON, creating parent directories."""

    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(report, indent=2, sort_keys=False, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return path
