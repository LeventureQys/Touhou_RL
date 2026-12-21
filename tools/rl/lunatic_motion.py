"""Re-rank dangerous moves using a two-part path through visible projectiles."""

from dataclasses import dataclass
import math

import numpy as np

from tools.rl.v904_logic_learning import VELOCITY


@dataclass(frozen=True)
class MotionRecipe:
    horizon: int
    gate: float
    gain: float
    bomb: float | None = None
    target_y: float | None = None
    sweep_frames: int = 240


RECIPES = {
    "short": MotionRecipe(12, 4., 1.5),
    "medium": MotionRecipe(18, 6., 1.8),
    "long": MotionRecipe(24, 9., 2.2),
    "medium-bomb": MotionRecipe(18, 6., 1.8, .5),
    "sweep-low": MotionRecipe(18, 6., 1.8, target_y=372.),
    "sweep-mid": MotionRecipe(18, 6., 1.8, target_y=304.),
    "sweep-high": MotionRecipe(18, 6., 1.8, target_y=234.),
    "sweep-slow": MotionRecipe(18, 6., 1.8, target_y=340., sweep_frames=360),
}


def plan_clearance(x, horizon, previous, delay):
    """Estimate AABB clearances under current projectile velocities only."""
    bullets = np.concatenate((x[20:140].reshape(20, 6), x[171:243].reshape(12, 6)))
    sampled = np.array([t for t in (1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 21, 24) if t <= horizon], dtype=np.float32)
    rows = bullets[(bullets[:, 5] > .5) & (np.hypot(bullets[:, 0], bullets[:, 1]) < .8)]
    if not len(rows):
        return None
    origin = x[:2] * np.array([384., 448.], dtype=np.float32)
    first = np.minimum(4, np.maximum(0, sampled-delay))
    second = np.maximum(0, sampled-delay-4)
    committed = origin + (VELOCITY[previous] if delay else 0.)
    pivot = (committed + 4. * VELOCITY).clip([8., 16.], [376., 432.])
    initial = committed + first[:, None, None, None] * VELOCITY[None, :, None, :]
    follow = pivot[None, :, None, :] + second[:, None, None, None] * VELOCITY[None, None, :, :]
    ship = np.where((second > 0)[:, None, None, None], follow, initial)
    ship = ship.clip([8., 16.], [376., 432.]).astype(np.float32)
    ship[0] = np.clip(origin + VELOCITY[previous], [8., 16.], [376., 432.]) if delay else ship[0]
    threat = origin + 192. * rows[None, :, :2] + sampled[:, None, None] * 6. * rows[None, :, 2:4]
    ax = np.abs(ship[..., 0, None] - threat[:, None, None, :, 0])
    ay = np.abs(ship[..., 1, None] - threat[:, None, None, :, 1])
    distance = np.maximum(ax, ay) - (rows[None, None, None, :, 4] * 12. + 1.825)
    return distance.min(axis=(0, 3)).max(axis=-1)


class MotionAdvisor:
    def __init__(self, recipe, start_stage, phases=()):
        self.recipe = recipe
        self.start_stage = start_stage
        self.phases = phases
        self.queries = 0
        self.changes = 0

    def adjust(self, state, x, logits):
        if state["player_state"] != 0 or state["stage"] < self.start_stage:
            return logits
        if self.phases:
            context = x[394:490].reshape(4, 24)
            bosses = context[(context[:, 0] > .5) & (context[:, 1] > .5)]
            if not len(bosses) or round(float(bosses[0, 8]) * 512) not in self.phases:
                return logits
        original = int(logits.argmax())
        native = x[339:393:3] * 16. + 4.
        if self.recipe.target_y is not None:
            angle = math.tau * (state["gameplay_frame"] % self.recipe.sweep_frames) / self.recipe.sweep_frames
            target_x = 192. + 106. * math.sin(angle)
            dx = target_x-state["player_x"]
            dy = self.recipe.target_y-state["player_y"]
            gain = math.hypot(dx, dy) - np.hypot(dx - 5.*VELOCITY[:, 0], dy - 5.*VELOCITY[:, 1])
            adjustment = np.maximum(0., gain) * np.minimum(1., np.maximum(0., native-2.) / 7.)
            logits = logits + .4 * logits.new_tensor(adjustment).repeat_interleave(4)
        current = int(logits.argmax())
        if native[current // 4] >= self.recipe.gate or x[13] == 0.:
            self.changes += int(current != original)
            return logits
        previous = round(float(x[12]) * 71) // 4
        planned = plan_clearance(x, self.recipe.horizon, previous, state["stage"] >= 3)
        if planned is None:
            self.changes += int(current != original)
            return logits
        self.queries += 1
        # Retain the native beam/body guard and prefer alternatives with an escape turn.
        safety = planned.clip(-8., 6.) + .6 * native.clip(-8., 5.)
        shift = logits.new_tensor(safety).repeat_interleave(4) * self.recipe.gain
        adjusted = logits + shift
        if (self.recipe.bomb is not None and max(planned) <= self.recipe.bomb
                and state["bombs_remaining"] > 0 and x[393] == 0.):
            adjusted[1::2] += 12.
        self.changes += int(int(adjusted.argmax()) != original)
        return adjusted
