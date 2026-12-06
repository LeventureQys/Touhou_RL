"""Test whether frozen short-horizon corrections work when deployed once."""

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

from tools.rl.v900_approach_counterfactual import Corrector
from tools.rl.v900_approach_policy_search import TRAIN_FAMILIES, atomic_json, counts, paired
from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask

DEVELOPMENT_ROOTS = list(range(113100, 113124))
CHECK_ROOTS = list(range(113300, 113348))
MODES = {
    "baseline": {},
    "single": {"max_overrides": 1},
    "single_tail": {"max_overrides": 1, "sector": 2},
    "spaced_tail": {"cooldown": 56, "sector": 2},
    "last_chance": {"max_overrides": 1, "sector": 2, "immediate_risk": .62},
}


def measure(job):
    root, family, models, gate, mode = job
    env = Arena()
    observation = env.reset(root, ApproachTask(family=family))
    policy = Corrector(None if mode == "baseline" else models, gate, **MODES[mode])
    while not env.done:
        observation = env.step(policy(observation)).observation
    return {"root": root, "family": family, "frames": env.frame, "arrived": env.outcome == Event.SUCCESS,
            "outcome": env.outcome.name.lower(), "overrides": policy.overrides, "seams": env.progress}


def evaluate(pool, roots, families, models, gate, modes):
    jobs = ((root, family, models, gate, mode) for mode in modes for family in families for root in roots)
    rows = list(pool.map(measure, jobs, chunksize=2))
    width = len(roots) * len(families)
    return {mode: {f: [r for r in rows[i * width:(i + 1) * width] if r["family"] == f]
                   for f in families}
            for i, mode in enumerate(modes)}


def load_models(source):
    weights = []
    for seed in range(3):
        with np.load(source / f"model_{seed}.npz", allow_pickle=False) as data:
            weights.append(tuple(data[f"arr_{i}"] for i in range(6)))
    return weights


def run(source, out, workers):
    initial = json.loads((source / "results.json").read_text(encoding="utf-8"))
    models = load_models(source)
    gate = initial["selected_gate"]
    started = time.perf_counter()
    plan = {"schema": "v900.approach_control_gate/1", "source": str(source), "gate": gate,
            "development_roots": DEVELOPMENT_ROOTS, "confirmation_roots": CHECK_ROOTS,
            "development_families": TRAIN_FAMILIES, "confirmation_families": APPROACH_FAMILIES,
            "modes": MODES, "real_engine_episodes": 0}
    atomic_json(out / "plan.json", plan)
    report = dict(plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        dev = evaluate(pool, DEVELOPMENT_ROOTS, TRAIN_FAMILIES, models, gate, tuple(MODES))
        report["development"] = dev
        reference = counts(dev["baseline"])
        summary = {key: counts(value) for key, value in dev.items()}
        print("development", summary, flush=True)
        gains = {mode: [score[f] - reference[f] for f in TRAIN_FAMILIES] for mode, score in summary.items()
                 if mode != "baseline"}
        chosen = max(gains, key=lambda mode: (min(gains[mode]), sum(gains[mode])))
        report["candidate"] = chosen
        atomic_json(out / "progress.json", report)
        confirmation = evaluate(pool, CHECK_ROOTS, APPROACH_FAMILIES, models, gate, ("baseline", chosen))
    report["confirmation"] = confirmation
    report["confirmation_paired"] = {f: paired(confirmation["baseline"][f], confirmation[chosen][f])
                                     for f in APPROACH_FAMILIES}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print("confirmation", chosen, {key: counts(value) for key, value in confirmation.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.source, args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
