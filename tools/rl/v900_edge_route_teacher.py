"""Simulator-only planner for the edge task's deterministic projectile waves."""

from __future__ import annotations

from weakref import WeakKeyDictionary

import numpy as np

from touhou_rl.training_arena.scenarios import (
    AIM, HEIGHT, HIGH, LOW, PLAYER_RADIUS, SCALE, TTL, VELOCITIES, WAVE_BLOCKS, WIDTH,
)

GRID_STEP = 2 * SCALE
GRID_X = np.arange(LOW[0], HIGH[0] + 1, GRID_STEP, dtype=np.int32)
GRID_Y = np.append(np.arange(LOW[1], HIGH[1], GRID_STEP, dtype=np.int32), HIGH[1]).astype(np.int32)
GRID = np.stack(np.meshgrid(GRID_X, GRID_Y), axis=-1).reshape(-1, 2)
GOAL_TOLERANCE = 7 * SCALE


def grid_index(positions):
    cells = (positions - LOW + GRID_STEP // 2) // GRID_STEP
    return cells[..., 1].clip(0, len(GRID_Y) - 1) * len(GRID_X) + cells[..., 0].clip(0, len(GRID_X) - 1)


FIRST_POSITIONS = np.clip(GRID + VELOCITIES[:, None], LOW, HIGH).astype(np.int32)
SECOND_POSITIONS = np.clip(FIRST_POSITIONS + VELOCITIES[:, None], LOW, HIGH).astype(np.int32)
FIRST_INDEX = grid_index(FIRST_POSITIONS)
SECOND_INDEX = grid_index(SECOND_POSITIONS)
MOVE_COST = (VELOCITIES != 0).any(axis=1) * 0.018


def hazards_for(episode):
    """Record each projectile at its actual collision frame, including the last TTL tick."""
    frames = [[] for _ in range(episode.duration + 1)]
    if episode.task.name != "edge" or np.any(episode.waves[..., AIM]):
        raise ValueError("only fixed, non-aimed edge waves are supported")
    if int(episode.waves[..., TTL].max()) > episode.period * WAVE_BLOCKS:
        raise ValueError("the schedule can overwrite a still-live wave")
    low = np.array((-8, -8)) * SCALE
    high = np.array((WIDTH + 8, HEIGHT + 8)) * SCALE
    for index, wave in enumerate(episode.waves):
        first = episode.first_wave + index * episode.period
        for x, y, vx, vy, radius, ttl, _ in wave[wave[:, TTL] > 0]:
            for age in range(1, min(int(ttl), episode.duration - first + 1) + 1):
                position = np.array((x + vx * age, y + vy * age))
                frames[first + age - 1].append((*position, radius + PLAYER_RADIUS))
                if (position < low).any() or (position > high).any():
                    break
    return [np.asarray(frame, dtype=np.int32).reshape(-1, 3) for frame in frames]


def collisions(positions, hazards, margin=0):
    deltas = positions[..., None, :] - hazards[:, :2]
    return ((deltas * deltas).sum(axis=-1) <= (hazards[:, 2] + margin) ** 2).any(axis=-1)


def danger_mask(hazards, margin):
    occupied = np.zeros(len(GRID), dtype=bool)
    if not len(hazards):
        return occupied
    radius = hazards[:, 2] + margin
    padding = (int(radius.max()) + GRID_STEP - 1) // GRID_STEP + 1
    offset = np.arange(-padding, padding + 1)
    offsets = np.stack(np.meshgrid(offset, offset), axis=-1).reshape(-1, 2)
    cells = (hazards[:, :2] - LOW)[:, None] // GRID_STEP + offsets
    x = cells[..., 0].clip(0, len(GRID_X) - 1)
    y = cells[..., 1].clip(0, len(GRID_Y) - 1)
    indices = y * len(GRID_X) + x
    delta = GRID[indices] - hazards[:, None, :2]
    occupied[indices[(delta * delta).sum(axis=-1) <= radius[:, None] ** 2]] = True
    return occupied


def reaches(positions, goal, margin=0):
    return (np.abs(positions - goal) <= GOAL_TOLERANCE - margin).all(axis=-1)


class EdgeRouteTeacher:
    """Backward planning on a 2 px lattice, with exact two-frame action checks."""

    def __init__(self, margin_px=1.25):
        self.margin = round(margin_px * SCALE)
        self.plans = WeakKeyDictionary()

    def plan(self, arena):
        episode = arena.episode
        hazards = hazards_for(episode)
        danger = np.stack([danger_mask(frame, self.margin) for frame in hazards])
        goal = episode.goal[0]
        reaches_goal = (reaches(FIRST_POSITIONS, goal, SCALE)
                        | reaches(SECOND_POSITIONS, goal, SCALE))
        before = np.empty((len(hazards) // 2 + 1, len(GRID)), dtype=np.float32)
        after = np.empty_like(before)
        before[-1] = -35.0
        after[-1] = 0.0
        position_bias = (np.abs(GRID[:, 0] - goal[0]) + np.abs(GRID[:, 1] - 94 * SCALE)) / SCALE / 4000
        for frame in range(episode.duration - 2, -1, -2):
            step = frame // 2
            hit = danger[frame + 1, FIRST_INDEX] | danger[frame + 2, SECOND_INDEX]
            cost = 14.0 * hit + MOVE_COST[:, None] + position_bias
            later = after[step + 1, SECOND_INDEX]
            after[step] = (later - cost).max(axis=0)
            before[step] = (np.where(reaches_goal, later, before[step + 1, SECOND_INDEX]) - cost - .025).max(axis=0)
        return episode, hazards, before, after

    def __call__(self, arena):
        stored = self.plans.get(arena)
        if stored is None or stored[0] is not arena.episode:
            stored = self.plans[arena] = self.plan(arena)
        episode, hazards, before, after = stored
        frame = arena.frame
        first = np.clip(arena.position + VELOCITIES, LOW, HIGH)
        second = np.clip(first + VELOCITIES, LOW, HIGH)
        endpoint = grid_index(second)
        reached = (bool(arena.progress) | reaches(first, episode.goal[frame + 1])
                   | reaches(second, episode.goal[frame + 2]))
        hit = collisions(first, hazards[frame + 1]) | collisions(second, hazards[frame + 2])
        near = (collisions(first, hazards[frame + 1], self.margin)
                | collisions(second, hazards[frame + 2], self.margin))
        step = frame // 2 + 1
        merit = np.where(reached, after[step, endpoint], before[step, endpoint] - .025)
        return int(np.argmax(merit - 200.0 * hit - .7 * near - MOVE_COST))
