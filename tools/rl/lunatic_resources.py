"""Current-state item collection for a Lunatic training teacher."""

from dataclasses import dataclass
import math
import struct

import numpy as np

from tools.rl.v904_logic_learning import VELOCITY
from touhou_rl.v400.gym.protocol import _parse


@dataclass(frozen=True)
class ResourceRecipe:
    strength: float
    min_items: int
    safe_margin: float
    point_line: float = 116.
    refresh_frames: int = 16


RECIPES = {
    "direct": ResourceRecipe(9., 120, 8.),
    "safe-poc": ResourceRecipe(10., 5, 8.),
    "poc": ResourceRecipe(14., 3, 5.),
    "poc-short": ResourceRecipe(19., 3, 4., refresh_frames=10),
}


def live_items(env):
    env.disconnect()
    offset = 0
    items = []
    while True:
        fields = _parse(env.client.request(f"ITEMS {offset} 16"))
        if int(fields["frames"]) != env.frames:
            raise RuntimeError("The read-only item observation changed the campaign clock")
        for item in filter(None, fields["items"].split(",")):
            _, kind, state, x, y, _, _ = item.split(":")
            kind = int(kind)
            if kind in (0, 1, 2, 3, 4, 5, 8) and int(state) in (0, 2):
                items.append((kind, struct.unpack(">f", bytes.fromhex(x))[0], struct.unpack(">f", bytes.fromhex(y))[0]))
        offset += 16
        if offset >= int(fields["count"]):
            return items


class ResourceAdvisor:
    def __init__(self, recipe):
        self.recipe = recipe
        self.stage = -1
        self.next_refresh = 0
        self.items = []
        self.observations = 0
        self.changes = 0

    def adjust(self, env, state, features, logits):
        if state["player_state"] not in (0, 3):
            return logits
        clearance = features[339:393:3]
        safe = clearance * 16. >= self.recipe.safe_margin
        if not safe.any():
            return logits
        if env.frames >= self.next_refresh or state["stage"] != self.stage:
            self.items = live_items(env)
            self.observations += 1
            self.stage = state["stage"]
            self.next_refresh = env.frames + self.recipe.refresh_frames
        if not self.items:
            return logits

        x, y, power = state["player_x"], state["player_y"], state["player_power"]
        worth = (1.5, 2., 5., 12., 16., 18., 0., 0., 1.5)
        items = [(kind, tx, ty) for kind, tx, ty in self.items if -8 <= tx <= 392 and 32 <= ty <= 433
                 and (kind not in (0, 2, 4) or power < 128.)]
        if not items:
            return logits
        targets = [(kind, tx, min(430., ty + 5.)) for kind, tx, ty in items if math.hypot(tx-x, ty-y) <= 110.]
        boss = features[140:160].reshape(4, 5)
        boss_live = bool(np.any((boss[:, 3] > .5) & (boss[:, 4] > .5)))
        dive = (not boss_live or state["player_state"] == 3) and len(items) >= self.recipe.min_items
        if dive and y > self.recipe.point_line:
            dx, dy = min(max(x, 52.), 332.) - x, self.recipe.point_line-y
        elif targets:
            kind, tx, ty = max(targets, key=lambda item: worth[item[0]] / (20. + math.hypot(item[1]-x, item[2]-y)))
            dx, dy = tx-x, ty-y
        else:
            return logits

        distance = math.hypot(dx, dy)
        if distance < 3.:
            return logits
        progress = (distance - np.hypot(dx - 5.*VELOCITY[:, 0], dy - 5.*VELOCITY[:, 1])) / 20.
        if dive and power < 128.:
            progress[:9] *= .55
        correction = np.where(safe & (progress > 0), progress, 0.).astype(np.float32)
        updated = logits + self.recipe.strength * logits.new_tensor(correction).repeat_interleave(4)
        self.changes += int(int(updated.argmax()) != int(logits.argmax()))
        return updated
