"""Pixel-only geometric reference for the continuous approach simulator."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask
from touhou_rl.training_arena.scenarios import HIGH, LOW, SCALE, VELOCITIES


def centers(image):
    mask = image == 166
    p = np.pad(mask, 1, mode="constant", constant_values=True)
    center = mask & p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:]
    return np.argwhere(center)[:, ::-1] * 2.0 + 1.0


def tracked_velocities(stack, present, player, sector):
    tracked = present.copy()
    span = np.zeros(len(tracked))
    live = np.ones(len(tracked), dtype=bool)
    for old in stack[-2::-1]:
        positions = centers(old)
        if not positions.size:
            break
        dist = ((tracked[:, None] - positions[None]) ** 2).sum(axis=2)
        closest = dist.argmin(axis=1)
        live &= dist[np.arange(len(tracked)), closest] < 58
        tracked[live] = positions[closest[live]]
        span[live] += 2
    delta = player - present
    if sector == 0:
        fallback = np.column_stack((np.where(present[:, 0] < 64, 2.65, -2.65), np.zeros(len(present))))
    elif sector == 1:
        fallback = np.column_stack((np.zeros(len(present)), np.full(len(present), 2.25)))
    else:
        fallback = delta * (2.4 / np.abs(delta).max(axis=1).clip(1))[:, None]
    return np.where(span[:, None] > 0, (present - tracked) / span[:, None].clip(1), fallback)


class PixelReference:
    def __init__(self, horizon, margin, pull):
        self.horizon = np.arange(1, horizon + 1)
        self.margin, self.pull = margin, pull
        self.guide = np.array((64., 94.))

    def __call__(self, obs, *, target=None, target_y=None):
        screen = obs.play[-1]
        player = np.argwhere(screen == 255).mean(axis=0)[::-1] * 2 + 1
        guide_pixels = np.argwhere(screen == 92)
        if len(guide_pixels) >= 2:
            self.guide = np.median(guide_pixels, axis=0)[::-1] * 2 + 1
        present = centers(screen)
        paths = np.clip(player + (VELOCITIES[:, None] / SCALE) * self.horizon.clip(max=6)[None, :, None],
                        np.asarray(LOW) / SCALE, np.asarray(HIGH) / SCALE)
        safety = np.zeros(len(paths))
        if len(present):
            visible_progress = int((obs.hud[0, 2] != 18).sum()) // 32
            velocities = tracked_velocities(obs.play, present, player, visible_progress)
            forecast = present[None] + self.horizon[:, None, None] * velocities
            clearance = np.linalg.norm(paths[:, :, None] - forecast, axis=-1) - self.margin
            safety = clearance.min(axis=(1, 2)).clip(-12, 14)
        goal = self.guide if target is None else np.asarray(target)
        if target_y is not None:
            goal = np.array((goal[0], target_y))
        target_cost = np.linalg.norm(paths[:, -1] - goal, axis=-1)
        return int(np.argmax(safety * 4 - self.pull * target_cost))


def measure(root, family, params):
    arena = Arena()
    obs = arena.reset(root, ApproachTask(family=family))
    observer = PixelReference(*params)
    while not arena.done:
        obs = arena.step(observer(obs)).observation
    return {"root": root, "family": family, "horizon": "full", "frames": arena.frame,
            "seams": arena.progress, "arrived": arena.outcome == Event.SUCCESS,
            "outcome": arena.outcome.name.lower()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    dev_roots, eval_roots = list(range(109500, 109508)), list(range(110000, 110040))
    variants = {"balanced": (15, 6.0, 1.0), "wider_margin": (16, 7.5, .9),
                "earlier_dodge": (20, 6.25, .65)}
    with ThreadPoolExecutor(max_workers=2) as pool:
        development = {}
        for name, params in variants.items():
            development[name] = list(pool.map(lambda root: measure(root, "train", params), dev_roots))
            print(name, sum(r["arrived"] for r in development[name]), "/", len(dev_roots), flush=True)
        winner = max(variants, key=lambda k: (sum(r["arrived"] for r in development[k]),
                                              sum(r["seams"] for r in development[k]),
                                              sum(r["frames"] for r in development[k])))
        final = {}
        for family in APPROACH_FAMILIES:
            final[family] = list(pool.map(lambda root: measure(root, family, variants[winner]), eval_roots))
            print(winner, family, sum(r["arrived"] for r in final[family]), "/", len(eval_roots), flush=True)
    with (args.out / "results.json").open("x", encoding="utf-8") as output:
        json.dump({"dev": development, "eval": final, "chosen": winner, "parameters": variants,
                   "inputs": ["rendered pose", "rendered tracks", "visible HUD"],
                   "real_engine_episodes": 0}, output, indent=2)
        output.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
