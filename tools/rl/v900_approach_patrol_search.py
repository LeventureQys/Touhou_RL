"""Search the patrol geometry and local action planner against complete returns."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl.v900_approach_lure_control import LurePolicy, TACTICS
from tools.rl.v900_approach_pixel_reference import PixelReference
from tools.rl.v900_approach_policy_search import TRAIN_FAMILIES, atomic_json, paired
from tools.rl.v900_approach_tactic_router import ENTRY_OFFSET
from tools.rl.v900_approach_temporal_policy import full_result, group
from touhou_rl.training_arena import Arena
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask

FIT_ROOTS = range(116000, 116024)
DEV_ROOTS = range(116200, 116232)
CHECK_ROOTS = range(116400, 116496)


def capture(job):
    root, family, difficulty, recipe, parent = job
    arena = Arena()
    obs = arena.reset(root, ApproachTask(difficulty=difficulty, family=family))
    control = LurePolicy(recipe, parent, np.array((64., 94.)))
    cut = arena.episode.seams[-1] + ENTRY_OFFSET
    while not arena.done and arena.frame < cut:
        obs = arena.step(control(obs)).observation
    return root, family, difficulty, arena.snapshot(), control.tail.guide


def suffix(job):
    entry, recipe, fixed, variant = job
    root, family, difficulty, snapshot, guide = entry
    env = Arena()
    obs = env.restore(snapshot)
    policy = LurePolicy(recipe, fixed, guide)
    radius, y, horizon, margin, pull = variant
    policy.tactic = {"rails": (64 - radius, 64 + radius), "target_y": y}
    policy.tail = PixelReference(horizon, margin, pull)
    policy.tail.guide = guide.copy()
    while not env.done:
        obs = env.step(policy(obs)).observation
    return {"root": root, "family": family, "difficulty": difficulty, **full_result(env)}


def variants(baseline):
    radius, y, horizon, margin, pull = baseline
    layout = [(r, z, horizon, margin, pull)
              for r, z in product((22, 30, 38, 46), (114, 120, 124))]
    planners = [(radius, y, h, m, p) for h, m, p in (
        (12, 6.5, .65), (16, 6, .8), (16, 10, .8), (20, 7, .65),
        (20, 9, .45), (24, 8, .30), (24, 10, .55), (28, 10, .7))]
    combined = [(r, z, h, m, p) for (r, z), (h, m, p) in product(
        ((22, 120), (38, 120), (38, 124)), ((20, 9, .45), (24, 8, .30)))]
    return tuple(dict.fromkeys((baseline, *layout, *planners, *combined)))


def measure(pool, roots, families, levels, recipe, parent, fixed, candidates):
    starts = list(pool.map(capture, ((*job, recipe, parent) for job in product(roots, families, levels)),
                           chunksize=2))
    outcomes = {}
    for variant in candidates:
        rows = list(pool.map(suffix, ((entry, recipe, fixed, variant) for entry in starts), chunksize=3))
        outcomes[variant] = group(rows)
    return outcomes


def successes(rows):
    return {cell: sum(row["arrived"] for row in episodes) for cell, episodes in rows.items()}


def rank(outcomes, baseline):
    base = successes(outcomes[baseline])

    def score(variant):
        counts = successes(outcomes[variant])
        gains = {cell: count - base[cell] for cell, count in counts.items()}
        return min(gains.values()), sum(gains.values()), sum(gains[cell] for cell in gains if cell.endswith(":1"))

    return sorted(outcomes, key=score, reverse=True)


def run(source, out, workers):
    locked = json.loads(source.read_text(encoding="utf-8"))
    recipe, parent, fixed = locked["recipe"], locked["parent"], locked["fixed_option"]
    rails = TACTICS[fixed]["rails"]
    if sum(rails) != 128:
        raise ValueError("this search requires a symmetric fixed patrol baseline")
    baseline = (rails[1] - 64, TACTICS[fixed]["target_y"], *recipe[-1])
    options = variants(baseline)
    started = time.perf_counter()
    report = {"schema": "v900.approach_patrol_search/1", "source": str(source), "recipe": recipe,
              "parent": parent, "fixed": fixed, "baseline": baseline, "variants": options,
              "fit_roots": list(FIT_ROOTS), "development_roots": list(DEV_ROOTS),
              "confirmation_roots": list(CHECK_ROOTS), "train_families": TRAIN_FAMILIES,
              "levels": (1, 2), "real_engine_episodes": 0}
    atomic_json(out / "plan.json", report)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        initial = measure(pool, FIT_ROOTS, TRAIN_FAMILIES, (1, 2), recipe, parent, fixed, options)
        selected_on_fit = [candidate for candidate in rank(initial, baseline) if candidate != baseline][:5]
        report["fit"] = [{"variant": option, "arrivals": successes(initial[option])} for option in options]
        report["top_five"] = selected_on_fit
        atomic_json(out / "fit.json", report)
        print("fit shortlist", selected_on_fit, flush=True)
        dev = measure(pool, DEV_ROOTS, TRAIN_FAMILIES, (1, 2), recipe, parent, fixed,
                      (baseline, *selected_on_fit))
        winner = rank(dev, baseline)[0]
        report["development"] = [{"variant": option, "arrivals": successes(rows)} for option, rows in dev.items()]
        report["selected"] = winner
        atomic_json(out / "selection.json", report)
        print("selected", winner, successes(dev[baseline]), successes(dev[winner]), flush=True)
        checks = measure(pool, CHECK_ROOTS, APPROACH_FAMILIES, (1, 2), recipe, parent, fixed,
                         tuple(dict.fromkeys((baseline, winner))))
    report["confirmation"] = {"baseline": checks[baseline], "candidate": checks[winner]}
    report["paired"] = {cell: paired(checks[baseline][cell], checks[winner][cell]) for cell in checks[baseline]}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print({key: successes(value) for key, value in report["confirmation"].items()}, flush=True)


def verify_profile(source, out, workers, refinement=None):
    locked = json.loads(source.read_text(encoding="utf-8"))
    roots = list(range(116700, 116748) if refinement is None else range(117100, 117196))
    used = set(locked.get("fit_roots", []) + locked.get("development_roots", []) + locked["confirmation_roots"])
    if used.intersection(roots):
        raise ValueError("verification roots intersect the source experiment")
    baseline, winner = tuple(locked["baseline"]), tuple(locked["selected"])
    options = {"baseline": baseline, "candidate": winner}
    if refinement is None:
        for i, name in enumerate(("radius", "target_y", "horizon", "margin", "pull")):
            if winner[i] != baseline[i]:
                options["restore_" + name] = winner[:i] + (baseline[i],) + winner[i+1:]
    else:
        options[refinement] = tuple(locked["variants"][refinement])
    started = time.perf_counter()
    report = {"schema": "v900.approach_patrol_ablation/1", "source": str(source),
              "recipe": locked["recipe"], "parent": locked["parent"], "fixed": locked["fixed"],
              "selected": winner if refinement is None else options[refinement], "baseline": baseline,
              "variants": options, "refinement": refinement, "confirmation_roots": roots,
              "levels": (1, 2), "real_engine_episodes": 0}
    atomic_json(out / "plan.json", report)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        measured = measure(pool, roots, APPROACH_FAMILIES, (1, 2), locked["recipe"], locked["parent"],
                           locked["fixed"], tuple(dict.fromkeys(options.values())))
    outcomes = {key: measured[params] for key, params in options.items()}
    report["confirmation"] = outcomes
    reference = "candidate" if refinement is None else refinement
    report["paired"] = {key: {cell: paired(rows, outcomes[reference][cell]) for cell, rows in cells.items()}
                        for key, cells in outcomes.items() if key != reference}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print({key: successes(value) for key, value in outcomes.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=8)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--ablate", action="store_true")
    mode.add_argument("--confirm-variant", help="use fresh roots to test one named ablation variant")
    mode.add_argument("--replay", action="store_true")
    parser.add_argument("--seed", type=int, default=116400)
    parser.add_argument("--family", choices=APPROACH_FAMILIES, default="crosswind")
    parser.add_argument("--difficulty", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if args.replay:
        if args.out is not None or args.seed < 0:
            parser.error("replay requires a nonnegative seed and runs without --out")
        locked = json.loads(args.source.read_text(encoding="utf-8"))
        entry = capture((args.seed, args.family, args.difficulty, locked["recipe"], locked["parent"]))
        print(json.dumps(suffix((entry, locked["recipe"], locked["fixed"], locked["selected"]))))
        return
    if args.out is None:
        parser.error("--out is required for search and ablation")
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.ablate or args.confirm_variant:
        verify_profile(args.source, args.out, args.workers, args.confirm_variant)
    else:
        run(args.source, args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
