"""Exact reference for original edge on a restricted five-action lattice."""

from __future__ import annotations

from weakref import WeakKeyDictionary

import numpy as np

from tools.rl.v900_edge_route_teacher import hazards_for, reaches
from touhou_rl.training_arena.scenarios import HIGH, LOW, SCALE, VELOCITIES

ACTIONS = np.asarray((0, 1, 3, 5, 7))
VELOCITY = VELOCITIES[ACTIONS]
STRIDE = int(VELOCITY.max()) * 2


def axis_coordinates(origin, low, high):
    """Include every coset reachable after boundary clipping."""
    starts = [low + (value - low) % STRIDE for value in (origin, low, high)]
    return np.unique(np.concatenate([np.arange(value, high + 1, STRIDE) for value in starts]))


def positions_to_index(positions, x, y):
    return np.searchsorted(y, positions[..., 1]) * len(x) + np.searchsorted(x, positions[..., 0])


def rasterize(hazards, x, y, margin):
    danger = np.zeros(len(x) * len(y), dtype=bool)
    if not len(hazards):
        return danger
    radius = hazards[:, 2] + margin
    x_lo = np.searchsorted(x, hazards[:, 0] - radius)
    x_hi = np.searchsorted(x, hazards[:, 0] + radius, side="right")
    y_lo = np.searchsorted(y, hazards[:, 1] - radius)
    y_hi = np.searchsorted(y, hazards[:, 1] + radius, side="right")
    cols = x_lo[:, None] + np.arange((x_hi - x_lo).max())
    rows = y_lo[:, None] + np.arange((y_hi - y_lo).max())
    valid = (cols[:, None, :] < x_hi[:, None, None]) & (rows[:, :, None] < y_hi[:, None, None])
    cols = cols.clip(0, len(x) - 1)
    rows = rows.clip(0, len(y) - 1)
    dx = x[cols] - hazards[:, 0, None]
    dy = y[rows] - hazards[:, 1, None]
    valid &= (dx[:, None, :] ** 2 + dy[:, :, None] ** 2) <= radius[:, None, None] ** 2
    danger[(rows[:, :, None] * len(x) + cols[:, None, :])[valid]] = True
    return danger


class CardinalTeacher:
    """Plan from the observed handoff position with collision checks on both frames."""

    def __init__(self, margin_px=0.0):
        self.margin = round(margin_px * SCALE)
        self.routes = WeakKeyDictionary()

    def plan(self, arena):
        episode = arena.episode
        x, y = [axis_coordinates(coord, lower, upper)
                for coord, lower, upper in zip(arena.position, LOW, HIGH, strict=True)]
        field = np.stack(np.meshgrid(x, y), axis=-1).reshape(-1, 2)
        first = np.clip(field + VELOCITY[:, None], LOW, HIGH)
        second = np.clip(first + VELOCITY[:, None], LOW, HIGH)
        second_index = positions_to_index(second, x, y)
        if not np.array_equal(field[second_index], second):
            raise RuntimeError("cardinal lattice is not closed")
        half_x = np.unique(first[..., 0])
        half_y = np.unique(first[..., 1])
        first_index = positions_to_index(first, half_x, half_y)
        schedule = hazards_for(episode)
        reached = reaches(first, episode.goal[0]) | reaches(second, episode.goal[0])
        start = arena.frame
        choices = np.zeros((episode.duration // 2, 2, len(field)), dtype=np.uint8)
        before = np.full(len(field), -250, dtype=np.float32)
        after = np.zeros(len(field), dtype=np.float32)
        action_cost = np.asarray((0, .01, .01, .01, .01), dtype=np.float32)[:, None]
        location_cost = (np.abs(field[:, 0] - 64 * SCALE) + np.abs(field[:, 1] - 94 * SCALE)) / (4000 * SCALE)
        for frame in range(episode.duration - 2, start - 1, -2):
            half_hit = rasterize(schedule[frame + 1], half_x, half_y, self.margin)[first_index]
            end_hit = rasterize(schedule[frame + 2], x, y, self.margin)[second_index]
            death = -1000 - (episode.duration - frame)
            future = after[second_index]
            after_choices = np.where(half_hit | end_hit, death, future - action_cost - location_cost)
            before_choices = np.where(half_hit | end_hit, death,
                                      np.where(reached, future, before[second_index] - .035) - action_cost - location_cost)
            step = frame // 2
            choices[step, 0] = before_choices.argmax(axis=0)
            choices[step, 1] = after_choices.argmax(axis=0)
            before, after = before_choices.max(axis=0), after_choices.max(axis=0)
        return episode, x, y, choices

    def __call__(self, arena):
        plan = self.routes.get(arena)
        if plan is None or plan[0] is not arena.episode:
            plan = self.routes[arena] = self.plan(arena)
        _, x, y, choices = plan
        if arena.position[0] not in x or arena.position[1] not in y:
            raise ValueError("position left the cardinal plan during rollout")
        index = positions_to_index(arena.position, x, y)
        return int(ACTIONS[choices[arena.frame // 2, int(bool(arena.progress)), index]])
