"""Select stage-dependent visual control parameters using full-episode outcomes."""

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
from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask

BASELINE = (20, 6.25, .65)
VARIANTS = (
    BASELINE, (15, 6, 1), (20, 8, .65), (12, 6.5, .85),
    (20, 7, .32), (27, 7.5, .55), (16, 8, .4), (23, 7.75, .95),
)
TRAIN_FAMILIES = APPROACH_FAMILIES[:2]


def visible_sector(obs):
    return int(np.count_nonzero(obs.hud[0, 2] != 18)) // 32


class SectorPolicy:
    def __init__(self, recipe):
        self.recipe = tuple(tuple(params) for params in recipe)
        self.observer = PixelReference(*self.recipe[0])
        self.sector = 0

    def __call__(self, obs):
        current = visible_sector(obs)
        if self.sector != current:
            horizon, margin, pull = self.recipe[current]
            self.observer.horizon = np.arange(1, horizon + 1)
            self.observer.margin = margin
            self.observer.pull = pull
            self.sector = current
        return self.observer(obs)


def prefix(job):
    root, family, recipe, sector = job
    arena = Arena()
    obs = arena.reset(root, ApproachTask(family=family))
    policy = SectorPolicy(recipe)
    start = 0 if sector == 0 else arena.episode.seams[sector - 1]
    while not arena.done and arena.frame < start:
        obs = arena.step(policy(obs)).observation
    return root, family, arena.snapshot(), policy.observer.guide.copy()


def run_suffix(job):
    root, family, state, guide, recipe = job
    arena = Arena()
    obs = arena.restore(state)
    policy = SectorPolicy(recipe)
    policy.observer.guide = guide.copy()
    while not arena.done:
        obs = arena.step(policy(obs)).observation
    return {"root": root, "family": family, "arrived": arena.outcome == Event.SUCCESS,
            "frames": arena.frame, "seams": arena.progress, "outcome": arena.outcome.name.lower(),
            "simulated_frames": arena.frame - state["state"]["frame"]}


def evaluate(pool, roots, families, recipe):
    starts = list(pool.map(prefix, ((root, family, recipe, 0) for family in families for root in roots),
                           chunksize=2))
    rows = list(pool.map(run_suffix, ((*state, recipe) for state in starts), chunksize=2))
    return {family: [row for row in rows if row["family"] == family] for family in families}


def counts(cells):
    return {family: sum(row["arrived"] for row in rows) for family, rows in cells.items()}


def paired(before, after):
    if [r["root"] for r in before] != [r["root"] for r in after]:
        raise ValueError("different roots in a paired comparison")
    delta = np.array([int(b["arrived"]) - int(a["arrived"])
                      for a, b in zip(before, after, strict=True)])
    random = np.random.default_rng(9300)
    samples = random.integers(len(delta), size=(20_000, len(delta)))
    low, high = np.quantile(delta[samples].mean(1), (.025, .975))
    return {"wins": int((delta == 1).sum()), "losses": int((delta == -1).sum()),
            "delta": float(delta.mean()), "paired_95": [float(low), float(high)]}


def atomic_json(path, report):
    draft = path.with_suffix(".partial")
    draft.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    draft.replace(path)


def run_search(out, workers):
    started = time.perf_counter()
    train = list(range(111000, 111012))
    dev = list(range(111100, 111124))
    confirm = list(range(111300, 111348))
    baseline = (BASELINE,) * 3
    recipe = list(baseline)
    plan = {"schema": "v900.approach_policy_search/1", "training_roots": train,
            "development_roots": dev, "confirmation_roots": confirm, "training_families": TRAIN_FAMILIES,
            "variants": VARIANTS, "baseline": baseline, "confirmation_families": APPROACH_FAMILIES,
            "selection": "maximize worst family then total arrival, require at most one training loss per family",
            "real_engine_episodes": 0}
    atomic_json(out / "plan.json", plan)
    report = {**plan, "training": []}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for sector in range(3):
            starts = list(pool.map(prefix, ((root, family, recipe, sector)
                                            for family in TRAIN_FAMILIES for root in train), chunksize=2))
            candidates = [tuple(recipe[:sector] + [action] + recipe[sector + 1:]) for action in VARIANTS]
            rows = list(pool.map(run_suffix, ((*start, candidate) for candidate in candidates
                                             for start in starts), chunksize=2))
            options = []
            for i, candidate in enumerate(candidates):
                subset = rows[i * len(starts):(i + 1) * len(starts)]
                cells = {f: [row for row in subset if row["family"] == f] for f in TRAIN_FAMILIES}
                options.append({"recipe": candidate, "cells": cells, "counts": counts(cells),
                                "total_frames": sum(row["frames"] for row in subset)})
            current = candidates.index(tuple(recipe))
            old = options[current]["counts"]
            qualified = [row for row in options if all(row["counts"][f] >= old[f] - 1 for f in TRAIN_FAMILIES)]
            best = max(qualified, key=lambda row: (min(row["counts"].values()), sum(row["counts"].values()),
                                                  row["recipe"] == tuple(recipe), row["total_frames"]))
            recipe = list(best["recipe"])
            report["training"].append({"sector": sector, "options": options, "selected": recipe})
            atomic_json(out / "progress.json", report)
            print("sector", sector, "baseline", old, "selected", best["counts"], recipe[sector], flush=True)
        report["candidate"] = recipe
        report["development"] = {
            "baseline": evaluate(pool, dev, TRAIN_FAMILIES, baseline),
            "candidate": evaluate(pool, dev, TRAIN_FAMILIES, recipe),
        }
        print("dev", {arm: counts(value) for arm, value in report["development"].items()}, flush=True)
        atomic_json(out / "progress.json", report)
        report["confirmation"] = {
            "baseline": evaluate(pool, confirm, APPROACH_FAMILIES, baseline),
            "candidate": evaluate(pool, confirm, APPROACH_FAMILIES, recipe),
        }
    report["confirmation_paired"] = {f: paired(report["confirmation"]["baseline"][f],
                                               report["confirmation"]["candidate"][f])
                                     for f in APPROACH_FAMILIES}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print("confirm", {arm: counts(value) for arm, value in report["confirmation"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    args.out.mkdir(parents=True, exist_ok=False)
    run_search(args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
