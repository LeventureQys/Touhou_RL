"""Deterministic, original projectile patterns for the training arena."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntFlag
from numbers import Integral

import numpy as np

TASKS = ("gate", "lure", "edge", "window")
FAMILIES = ("train", "holdout")
SCALE = 16
WIDTH, HEIGHT = 128, 144
PLAY_HEIGHT, PLAY_WIDTH = HEIGHT // 2, WIDTH // 2
HUD_HEIGHT = 6
HISTORY = 8
STACK = 4
SATURATION = 32767
PLAYER_RADIUS = 2 * SCALE
LOW = (4 * SCALE, 32 * SCALE)
HIGH = (124 * SCALE, 137 * SCALE)
SLOTS_PER_WAVE = 16
WAVE_BLOCKS = 5
BULLETS = SLOTS_PER_WAVE * WAVE_BLOCKS
# (dx, dy) per frame, from idle clockwise starting at north. Focus adds 9.
VELOCITIES = np.asarray(
    [(0, 0), (0, -36), (25, -25), (36, 0), (25, 25), (0, 36),
     (-25, 25), (-36, 0), (-25, -25),
     (0, 0), (0, -20), (14, -14), (20, 0), (14, 14), (0, 20),
     (-14, 14), (-20, 0), (-14, -14)],
    dtype=np.int32,
)

# Projectile rows carry x, y, vx, vy, radius, remaining frames, and aim-at-spawn.
X, Y, VX, VY, RADIUS, TTL, AIM = range(7)


class Event(IntFlag):
    NONE = 0
    HIT = 1
    SHIELD = 2
    DAMAGE = 4
    REACHED = 8
    SUCCESS = 16
    TIMEOUT = 32
    GOAL_MISSED = 64
    SECTOR = 128
    ENCOUNTER = 256


@dataclass(frozen=True)
class Task:
    name: str
    difficulty: int = 1
    family: str = "train"
    frame_limit: int | None = None

    def __post_init__(self):
        if self.name not in TASKS or self.family not in FAMILIES:
            raise ValueError(f"expected task in {TASKS} and family in {FAMILIES}")
        if type(self.difficulty) is not int or self.difficulty not in (1, 2, 3):
            raise ValueError("difficulty must be 1, 2 or 3")
        if self.frame_limit is not None and (
            type(self.frame_limit) is not int or not 1 <= self.frame_limit <= SATURATION
        ):
            raise ValueError("frame_limit must be a positive integer <= 32767")


@dataclass(frozen=True)
class Episode:
    task: Task
    seed: int
    start: tuple[int, int]
    duration: int
    limit: int
    period: int
    first_wave: int
    quota: int
    shield: int
    goal: np.ndarray
    open_window: np.ndarray
    waves: np.ndarray


def normalize_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, Integral) or not 0 <= seed < 2**63:
        raise ValueError("seed must be a nonnegative integer less than 2**63")
    return int(seed)


def _fixed(value: float) -> int:
    return round(value * SCALE)


def _row(x, y, vx, vy, radius=2, ttl=75, aimed=False):
    return [_fixed(v) for v in (x, y, vx, vy, radius)] + [ttl, int(aimed)]


def make_episode(seed: int, task: Task) -> Episode:
    if task.name == "approach":
        from .approach import make_approach

        return make_approach(seed, task)
    seed = normalize_seed(seed)
    difficulty = task.difficulty
    holdout = task.family == "holdout"
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi)
    side = rng.choice((-1, 1))
    duration = 204 + 12 * difficulty
    period = 32 - 3 * difficulty
    first_wave = 22 - 3 * difficulty if task.name == "edge" else 1
    frames = np.arange(duration + 1)
    wave_frames = range(first_wave, duration + 1, period)
    waves = np.zeros((len(wave_frames), SLOTS_PER_WAVE, 7), dtype=np.int32)
    goal = np.zeros((duration + 1, 2), dtype=np.int32)
    goal[:] = (64 * SCALE, 105 * SCALE)
    window = np.zeros(duration + 1, dtype=bool)
    start = (int(rng.integers(52, 77)), int(rng.integers(105, 120)))
    quota = 0
    shield = 0

    def path(t, center, amplitude, rate):
        angle = np.asarray(t) * rate + phase
        motion = (2 / np.pi) * np.arcsin(np.sin(angle)) if holdout else np.sin(angle)
        return center + amplitude * motion

    if task.name == "gate":
        speed = 2 + .23 * difficulty
        travel = round((105 - 16) / speed)
        for i, frame in enumerate(wave_frames):
            drift = side * (.23 if holdout else .13) * (-1)**i
            center = path(frame, 64, 26 + 3 * difficulty, .026)
            gap = 23 - 3 * difficulty
            rows = [
                _row(x, 16, drift, speed, 3.6)
                for x in range(0, WIDTH + 1, 9)
                if abs(x - center) >= gap
            ]
            waves[i, :len(rows)] = rows
        crossing = np.clip(np.ceil((frames - travel - 1) / period), 0, len(wave_frames) - 1)
        goal[:, X] = np.rint(
            (path(1 + crossing * period, 64, 26 + 3 * difficulty, .026)
             + side * (.23 if holdout else .13) * (-1)**crossing * travel) * SCALE
        ).astype(np.int32)
    elif task.name == "lure":
        for i, frame in enumerate(wave_frames):
            origin = path(frame, 64, 44 if holdout else 30, .035)
            spread = min(difficulty, 2)
            rows = [
                _row(origin + j * 9, 16 + (j % 2) * 9, j * .35, 2 + .32 * difficulty,
                     2.7, aimed=True)
                for j in range(-spread, spread + 1)
            ]
            if holdout:
                rows.append(_row(13 if i % 2 else 115, 55, 0, 2.4, aimed=True))
            waves[i, :len(rows)] = rows
        goal[:, X] = np.rint(path(frames, 64, 37, .041) * SCALE).astype(np.int32)
    elif task.name == "edge":
        start = (9 if side < 0 else 119, 116)
        goal[:] = (64 * SCALE, 85 * SCALE)
        for i, frame in enumerate(wave_frames):
            start_x = 0 if side < 0 else WIDTH - 1
            center = path(frame, 94, 12 + 2 * difficulty, .07)
            drift = (1 if i % 2 else -1) * (.05 + .06 * difficulty) if holdout else 0
            rows = [
                _row(start_x, y, -side * (2.3 + .34 * difficulty), drift, 3.5)
                for y in range(34, 144, 9) if abs(y - center) >= 25 - 3 * difficulty
            ]
            waves[i, :len(rows)] = rows
        quota = 1
    else:
        quota = (39, 51, 62)[difficulty - 1]
        shield = int(difficulty == 1)
        goal[:, X] = np.rint(path(frames, 64, 32 if holdout else 26, .047) * SCALE)
        window[:] = (frames + (9 if holdout else 0)) % 44 < 29
        for i, frame in enumerate(wave_frames):
            origin = path(frame, 64, 37, .052)
            rows = [
                _row(x, 19, (j - 2) * .38, 2 + .26 * difficulty, 3.1, aimed=(j == 2))
                for j, x in enumerate(np.linspace(origin - 27, origin + 27, difficulty + 3))
            ]
            if holdout:
                rows.append(_row(119 if i % 2 else 9, 44, 0, 2.5, aimed=True))
            waves[i, :len(rows)] = rows

    start = tuple(_fixed(v) for v in start)
    for array in (goal, window, waves):
        array.flags.writeable = False
    return Episode(task, seed, start, duration, min(task.frame_limit or duration, duration),
                   period, first_wave, quota, shield, goal, window, waves)


def event_names(bits: int) -> list[str]:
    return [event.name.lower() for event in Event if event & bits]
