"""Fit a final-sector control tactic from complete simulator outcomes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl.v900_approach_pixel_reference import PixelReference
from tools.rl.v900_approach_policy_search import (
    BASELINE, TRAIN_FAMILIES, SectorPolicy, atomic_json, counts, evaluate, paired, prefix, visible_sector,
)
from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES

# Each alternative changes only action selection after the second seam.
TACTICS = {
    "reference": {},
    "low_guide": {"target_y": 124},
    "low_center": {"fixed": (64, 124)},
    "hold_x_low": {"target_y": 124, "hold_x": True},
    "patrol": {"rails": (34, 94), "target_y": 124},
    "wide_patrol": {"rails": (22, 106), "target_y": 124},
    "wide_patrol_high": {"rails": (22, 106), "target_y": 106},
    "tight_patrol": {"rails": (44, 84), "target_y": 127},
}
FIT_ROOTS = list(range(112000, 112020))
DEV_ROOTS = list(range(112100, 112124))
CHECK_ROOTS = list(range(112300, 112364))


class LurePolicy:
    def __init__(self, recipe, tactic, guide):
        self.tactic = TACTICS[tactic]
        self.shared = SectorPolicy(recipe)
        self.shared.observer.guide = guide.copy()
        self.tail = PixelReference(*recipe[-1])
        self.tail.guide = guide.copy()
        self.rail_index = None

    def __call__(self, obs):
        if self.tactic and visible_sector(obs) == 2:
            rails = self.tactic.get("rails")
            target_y = self.tactic.get("target_y")
            if rails or self.tactic.get("hold_x"):
                x = np.argwhere(obs.play[-1] == 255)[:, 1].mean() * 2 + 1
                if rails:
                    if self.rail_index is None:
                        self.rail_index = int(x <= sum(rails) / 2)
                    if abs(x - rails[self.rail_index]) <= 8:
                        self.rail_index = 1 - self.rail_index
                    x = rails[self.rail_index]
                return self.tail(obs, target=(x, target_y))
            return self.tail(obs, target=self.tactic.get("fixed"), target_y=target_y)
        action = self.shared(obs)
        self.tail.guide = self.shared.observer.guide.copy()
        return action


def rollout_from_seam(job):
    root, family, state, guide, recipe, tactic = job
    arena = Arena()
    obs = arena.restore(state)
    policy = LurePolicy(recipe, tactic, guide)
    at_seam = not arena.done
    origin = arena.frame
    while not arena.done:
        obs = arena.step(policy(obs)).observation
    return {"root": root, "family": family, "arrived": arena.outcome == Event.SUCCESS,
            "frames": arena.frame, "outcome": arena.outcome.name.lower(), "seams": arena.progress,
            "alive_at_seam": at_seam, "suffix_frames": arena.frame - origin}


def reference_entries(pool, roots, families, recipe):
    return list(pool.map(prefix, ((root, f, recipe, 2) for f in families for root in roots), chunksize=2))


def compare_options(pool, starts, recipe, names, families):
    rows = list(pool.map(rollout_from_seam, ((*start, recipe, tactic) for tactic in names for start in starts),
                         chunksize=2))
    options = {}
    for i, option in enumerate(names):
        block = rows[i * len(starts):(i + 1) * len(starts)]
        options[option] = {family: [r for r in block if r["family"] == family] for family in families}
    return options


def score(candidate, baseline):
    before, after = counts(baseline), counts(candidate)
    gains = [after[f] - before[f] for f in before]
    return min(gains), sum(gains)


def run(source, out, workers):
    args = json.loads((source / "results.json").read_text(encoding="utf-8"))
    parent = tuple(tuple(params) for params in args["candidate"])
    started = time.perf_counter()
    plan = {"schema": "v900.approach_lure_control/1", "source": str(source), "parent": parent,
            "fit_roots": FIT_ROOTS, "development_roots": DEV_ROOTS, "confirmation_roots": CHECK_ROOTS,
            "tactics": TACTICS, "training_families": TRAIN_FAMILIES,
            "confirmation_families": APPROACH_FAMILIES, "real_engine_episodes": 0,
            "selection": "improve worst family, then total, with no family regression on development"}
    atomic_json(out / "plan.json", plan)
    report = dict(plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        starts = reference_entries(pool, FIT_ROOTS, TRAIN_FAMILIES, parent)
        fit = compare_options(pool, starts, parent, TACTICS, TRAIN_FAMILIES)
        competitors = sorted(
            (option for option in TACTICS if option != "reference"),
            key=lambda option: score(fit[option], fit["reference"]), reverse=True,
        )[:3]
        report["fit"] = fit
        print("fit", {option: counts(cells) for option, cells in fit.items()}, flush=True)
        starts = reference_entries(pool, DEV_ROOTS, TRAIN_FAMILIES, parent)
        dev = compare_options(pool, starts, parent, ("reference", *competitors), TRAIN_FAMILIES)
        scores = {option: score(dev[option], dev["reference"]) for option in competitors}
        admitted = [option for option in competitors if scores[option][0] >= 0 and scores[option][1] > 0]
        winner = max(admitted, key=lambda option: scores[option]) if admitted else "reference"
        report["development"], report["candidate"] = dev, winner
        print("dev", {option: counts(cells) for option, cells in dev.items()}, "selected", winner, flush=True)
        atomic_json(out / "progress.json", report)

        starts = reference_entries(pool, CHECK_ROOTS, APPROACH_FAMILIES, parent)
        variants = ("reference", winner) if winner != "reference" else ("reference",)
        confirm = compare_options(pool, starts, parent, variants, APPROACH_FAMILIES)
        # Also re-test the initial all-sector controller from its natural opening.
        fixed = evaluate(pool, CHECK_ROOTS, APPROACH_FAMILIES, (BASELINE,) * 3)
    report["confirmation"] = {"initial": fixed, "sectors": confirm["reference"], "lure": confirm[winner]}
    report["paired_sectors_vs_initial"] = {f: paired(fixed[f], confirm["reference"][f]) for f in APPROACH_FAMILIES}
    report["paired_lure_vs_sectors"] = {f: paired(confirm["reference"][f], confirm[winner][f])
                                      for f in APPROACH_FAMILIES}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print("confirmation", {key: counts(cells) for key, cells in report["confirmation"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--replay-from", type=Path, help="replay one episode using a finished results.json")
    parser.add_argument("--seed", type=int, default=112300)
    parser.add_argument("--family", choices=APPROACH_FAMILIES, default="crosswind")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if args.replay_from is not None:
        if args.out is not None or args.source is not None:
            parser.error("--replay-from runs a single episode without a training output directory")
        locked = json.loads(args.replay_from.read_text(encoding="utf-8"))
        recipe, tactic = locked["parent"], locked["candidate"]
        start = prefix((args.seed, args.family, recipe, 2))
        print(json.dumps(rollout_from_seam((*start, recipe, tactic)), indent=2))
        return
    if args.out is None or args.source is None:
        parser.error("--out and --source are required for the policy search")
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.source, args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
