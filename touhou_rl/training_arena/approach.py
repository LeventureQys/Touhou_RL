"""Original continuous-stage generator for the first encounter milestone."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar

import numpy as np

from .scenarios import Episode, HEIGHT, SCALE, SLOTS_PER_WAVE, WIDTH, _row, normalize_seed

HORIZONS = {"short": 640, "medium": 1472, "full": 2936}
APPROACH_FAMILIES = ("train", "holdout", "crosswind")
PERIOD = 32
FIRST_WAVE = 17


@dataclass(frozen=True)
class ApproachTask:
    difficulty: int = 1
    family: str = "train"
    horizon: str = "full"
    frame_limit: int | None = None
    name: ClassVar[str] = "approach"

    def __post_init__(self):
        if type(self.difficulty) is not int or self.difficulty not in (1, 2, 3):
            raise ValueError("difficulty must be 1, 2 or 3")
        if self.family not in APPROACH_FAMILIES or self.horizon not in HORIZONS:
            raise ValueError("unknown approach family or horizon")
        if self.frame_limit is not None and (type(self.frame_limit) is not int or self.frame_limit < 1):
            raise ValueError("frame_limit must be a positive integer")


@dataclass(frozen=True)
class ApproachEpisode(Episode):
    seams: tuple[int, int]


def make_approach(seed: int, task: ApproachTask) -> ApproachEpisode:
    seed = normalize_seed(seed)
    rng = np.random.default_rng(seed)
    difficulty = task.difficulty
    duration = HORIZONS[task.horizon]
    first_seam = (duration // 3 // PERIOD) * PERIOD
    second_seam = (2 * duration // 3 // PERIOD) * PERIOD
    seam_times = first_seam, second_seam
    times = np.arange(duration + 1)
    wave_times = np.arange(FIRST_WAVE, duration + 1, PERIOD)
    waves = np.zeros((len(wave_times), SLOTS_PER_WAVE, 7), dtype=np.int32)
    goal = np.empty((duration + 1, 2), dtype=np.float64)
    phase = rng.uniform(0, 2 * np.pi, size=3)
    side = int(rng.choice((-1, 1)))
    start = (int(rng.integers(53, 76)) * SCALE, 113 * SCALE)
    travel_y = 93

    def motion(t, section):
        rate = (.020, .023, .025)[section]
        angle = rate * t + phase[section]
        if task.family == "holdout":
            return np.arcsin(np.sin(angle)) * (2 / np.pi)
        if task.family == "crosswind":
            return .73 * np.sin(angle + .7 * np.sin(.41 * angle)) + .27 * np.cos(1.91 * angle)
        return np.sin(angle)

    # The visible route mark follows the lateral corridor, falling gaps, then
    # the lure path. Before each seam the previous section stays live.
    goal[:, 0] = 64
    goal[:, 1] = travel_y
    mask = times < first_seam
    goal[mask, 1] = 96 + (11 + 3 * difficulty) * motion(times[mask], 0)
    falling_speed = 2.0 + .20 * difficulty + (.23 if task.family == "crosswind" else 0)
    fall_frames = round((travel_y - 13) / falling_speed)
    mask = (times >= first_seam) & (times < second_seam)
    wave_indices = np.clip(np.rint((times[mask] - fall_frames - FIRST_WAVE) / PERIOD),
                           np.searchsorted(wave_times, first_seam),
                           np.searchsorted(wave_times, second_seam) - 1).astype(int)
    goal[mask, 0] = 64 + (24 + 3 * difficulty) * motion(wave_times[wave_indices], 1)
    mask = times >= second_seam
    goal[mask, 0] = 64 + (31 + 3 * difficulty) * motion(times[mask], 2)
    goal[mask, 1] = 102

    for i, frame in enumerate(wave_times):
        if frame < first_seam:
            direction = side * (-1 if (i // 5) % 2 else 1)
            drift = (.22 * (-1 if i % 2 else 1)) if task.family == "crosswind" else 0
            origin = 0 if direction > 0 else WIDTH - 1
            corridor = goal[frame, 1]
            rows = [_row(origin, y, direction * (2.4 + .22 * difficulty), drift, 3.0)
                    for y in range(32, HEIGHT, 9)
                    if abs(y - corridor) >= 26 - 2 * difficulty]
        elif frame < second_seam:
            corridor = 64 + (24 + 3 * difficulty) * motion(frame, 1)
            rows = [_row(x, 13, 0, falling_speed, 3.25)
                    for x in range(1, WIDTH, 9)
                    if abs(x - corridor) >= 26 - 2 * difficulty]
        else:
            bank = 64 - 36 * motion(frame, 2)
            rows = [_row(bank + dx, 24, dx * .018, 2.15 + .22 * difficulty, 2.5, aimed=True)
                    for dx in (-19, 0, 19)]
            if task.family == "crosswind" or difficulty >= 2:
                direction = 1 if i % 2 else -1
                origin = 7 if direction > 0 else WIDTH - 7
                rows.append(_row(origin, 54, direction * .28, 1.9, 2.6, aimed=True))
        waves[i, :len(rows)] = rows

    goal = np.rint(goal * SCALE).astype(np.int32)
    open_window = np.zeros(duration + 1, dtype=bool)
    for array in (goal, open_window, waves):
        array.flags.writeable = False
    return ApproachEpisode(task, seed, start, duration, min(task.frame_limit or duration, duration),
                           PERIOD, FIRST_WAVE, 2, 0, goal, open_window, waves, seam_times)
