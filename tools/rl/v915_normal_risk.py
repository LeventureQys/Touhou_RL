"""Geometry-derived action observations for a learned Normal campaign controller."""

import math
import numpy as np

from tools.rl.v904_logic_learning import VELOCITY
from touhou_rl.v400.teacher.geometry import enemy_boxes, laser_rectangle, laser_half_thickness
from touhou_rl.v400.teacher.engine import ENEMY_FLAG_BOSS

RISK_FEATURES = 394


def laser_path_hits(paths, beam):
    if beam.in_use == 0 or not beam.carries_hitbox:
        return np.zeros(paths.shape[0], dtype=bool)
    dtype = np.dtype("float32")
    ox, oy, cx, half_length = laser_rectangle(beam, dtype)
    half_thick = np.float32(laser_half_thickness(beam, dtype))
    low, high = paths-np.float32(1.825), paths+np.float32(1.825)
    center, half = (low+high)/np.float32(2), (high-low)/np.float32(2)
    dx, dy = center[..., 0]-np.float32(ox), center[..., 1]-np.float32(oy)
    cosine, sine = np.float32(math.cos(-beam.angle)), np.float32(math.sin(-beam.angle))
    px = np.float32(ox)+(dx*cosine-dy*sine)
    py = np.float32(oy)+(dx*sine+dy*cosine)
    along = np.abs(px-np.float32(cx)) <= half[..., 0]+np.float32(half_length)
    across = np.abs(py-np.float32(oy)) <= half[..., 1]+half_thick
    return (along & across).any(-1)


def action_observations(state, world, physical, recipe, cooldown):
    player, positions, velocity, radius = physical
    times = np.array((2, 4, 8, 12, 16, 24, 32, 48), dtype=np.float32)
    times = times[times <= recipe.horizon]
    paths = player + VELOCITY[:, None] * times[None, :, None]
    paths[:, :, 0].clip(8, 376, out=paths[:, :, 0])
    paths[:, :, 1].clip(16, 432, out=paths[:, :, 1])
    margin = np.full(18, 24., dtype=np.float32)
    if len(positions):
        predicted = positions[None] + times[:, None, None] * velocity
        gaps = (np.abs(paths[:, :, None] - predicted[None]) - radius[None, None, :, None] - 1.825).max(-1)
        margin = gaps.min((1, 2)).clip(-12, 24)
    bodies = enemy_boxes(world.enemies)
    if len(bodies):
        gap = np.maximum(bodies.mins[None, None]-paths[:, :, None], paths[:, :, None]-bodies.maxs[None, None]).max(-1)-1.825
        margin = np.minimum(margin, gap.min((1, 2)))
    for beam in world.lasers:
        hits = laser_path_hits(paths, beam)
        margin[hits] = np.minimum(margin[hits], -6.)
    bosses = [enemy for enemy in world.enemies if enemy.flags1 & ENEMY_FLAG_BOSS and 0 < enemy.life < 2**31]
    target_x = (bosses[0].world_position or bosses[0].position)[0] if bosses else 192.
    distance = (np.abs(paths[:, -1]-np.array((target_x, recipe.target_y))) * np.array((1., .7))).sum(-1)
    focus = np.array([1.] * 9 + [0.] * 9, dtype=np.float32)
    observations = np.column_stack(((margin-recipe.margin).clip(-12, 16)/16, distance/448, focus)).astype(np.float32)
    utility = (margin-recipe.margin).clip(-12, 16) - recipe.aim * distance - .12 * focus
    return np.concatenate((observations.ravel(), np.array([cooldown/32], dtype=np.float32))), utility.astype(np.float32)
