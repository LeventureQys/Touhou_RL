"""Fine-tune edge vision on early recovery, using verified successful routes."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_pixel_distill as distill
from tools.rl import v900_pixel_edge_level2 as level2
from tools.rl.v900_edge_cardinal_teacher import CardinalTeacher
from tools.rl.v900_pixel_edge_curriculum import digest, draw, json_read
from touhou_rl.training_arena import Arena, Task
from touhou_rl.training_arena.scenarios import Event

FAMILIES = ("train", "holdout")
TRAIN_ROOTS = {level: list(range(103000 + 100 * level, 103056 + 100 * level))
               for level in (1, 2, 3)}
EVAL_ROOTS = list(range(103500, 103564))
EVAL = {f"l{level}_{family}_{'mixed' if prefix else 'normal'}": (EVAL_ROOTS, family, level, prefix)
        for level in (1, 2, 3) for family in FAMILIES for prefix in (False, "mixed")}
UPDATES = 1450
FIT_LR = .00020


def prefix_for(root):
    rng = np.random.default_rng(root + 778)
    steps = int(rng.integers(3, 8))
    actions = rng.choice((0, 1, 3, 5, 7), size=2, replace=False)
    cut = int(rng.integers(1, steps))
    return [int(actions[0])] * cut + [int(actions[1])] * (steps - cut)


def collect(root, family, difficulty, policy, forced):
    arena = Arena()
    observation = arena.reset(root, Task("edge", difficulty, family))
    prefix = prefix_for(root) if forced else []
    for action in prefix:
        if arena.done:
            break
        observation = arena.step(action).observation
    handoff = arena.frame
    early, rest = [], []
    while not arena.done:
        action = policy(arena)
        (early if arena.frame < handoff + 40 else rest).append((observation, action))
        observation = arena.step(action).observation
    evidence = {"root": root, "family": family, "level": difficulty, "prefix": prefix,
                "handoff": handoff, "success": arena.outcome == Event.SUCCESS, "frames": arena.frame,
                "outcome": arena.outcome.name.lower(), "labeled": len(early) + len(rest)}
    return early, rest, evidence


def dataset(teachers):
    pools, evidence = {}, {}
    for level, policies in teachers.items():
        for family in FAMILIES:
            for forced in (False, True):
                name = (level, family, forced)
                pools[name] = ([], [])
                evidence[str(name)] = []
                for root in TRAIN_ROOTS[level]:
                    attempts = []
                    for policy in policies:
                        early, rest, attempt = collect(root, family, level, policy, forced)
                        attempts.append(attempt)
                        if attempt["success"]:
                            pools[name][0].extend(early)
                            pools[name][1].extend(rest)
                            break
                    evidence[str(name)].append(attempts)
                print("Collected", name, sum(group[-1]["success"] for group in evidence[str(name)]),
                      "accepted episodes, early/rest", [len(p) for p in pools[name]], flush=True)
    return pools, evidence


def sample_pool(pools, emphasize_early):
    generator = np.random.default_rng(103779)
    result = []
    quotas = {1: 650, 2: 1200, 3: 1950}
    for (level, _, forced), (early, rest) in pools.items():
        quota = quotas[level]
        if not early or not rest:
            raise ValueError(f"missing successful samples at level {level}")
        if forced and level > 1 and emphasize_early:
            early_count = int(quota * .60)
            result.extend(draw(early, early_count, generator))
            result.extend(draw(rest, quota - early_count, generator))
        else:
            result.extend(draw(early + rest, quota, generator))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial", type=Path, required=True)
    parser.add_argument("--curriculum", type=Path, required=True)
    parser.add_argument("--from-stage", choices=("all_levels", "student_rollouts"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    source = json_read(args.curriculum / "results.json")
    if [cell["init"] for cell in source["visual"]] != [0, 1, 2]:
        raise ValueError("all curriculum initializations are required")
    weights = [cell[args.from_stage]["checkpoint"] for cell in source["visual"]]
    plan = {"schema": "v900.edge_pixel_refine/1", "identity": level2.plan_identity(device),
            "script_sha256": digest(Path(__file__)),
            "cardinal_sha256": digest(REPO / "tools/rl/v900_edge_cardinal_teacher.py"),
            "curriculum": str(args.curriculum), "stage": args.from_stage, "weights": weights,
            "training_roots": TRAIN_ROOTS, "eval": EVAL, "updates": UPDATES, "lr": FIT_LR,
            "training_families": FAMILIES, "bounded_early_frames": 40,
            "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.out / "plan.json", plan)
    corridor = level2.corridor_policy(91, 94)
    cardinal = CardinalTeacher(1.0)
    teachers = {1: (level2.load_teacher(args.initial),), 2: (corridor, cardinal), 3: (corridor, cardinal)}
    pools, collected = dataset(teachers)
    result = {**plan, "collected": collected, "visual": []}
    distill.atomic_json(args.out / "results.json", result)
    uniform = sample_pool(pools, False)
    targeted = sample_pool(pools, True)
    assert len(uniform) == len(targeted)
    for init, checkpoint in enumerate(weights):
        path = args.curriculum / checkpoint["file"]
        if digest(path) != checkpoint["sha256"]:
            raise ValueError("source weight identity changed")
        model = distill.load_pixels(path, device)
        frozen = distill.evaluate(EVAL, pixels_policy=distill.pixel_actions(model, device))
        cell = {"init": init, "frozen": {"assessment": frozen}}
        print("Frozen", init, level2.counts(frozen), flush=True)
        for name, pool in (("uniform", uniform), ("early_recovery", targeted)):
            model = distill.load_pixels(path, device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=FIT_LR)
            rng = torch.Generator(device=device).manual_seed(4110 + init)
            fit = distill.fit(model, optimizer, rng, pool, UPDATES, device)
            saved = distill.save_policy(args.out, f"{name}_{init}", model)
            model = distill.load_pixels(args.out / saved["file"], device)
            scores = distill.evaluate(EVAL, pixels_policy=distill.pixel_actions(model, device))
            cell[name] = {"fit": fit, "checkpoint": saved, "assessment": scores,
                          "vs_frozen": {panel: distill.paired(rows, frozen[panel])
                                        for panel, rows in scores.items()}}
            print(name, init, level2.counts(scores), flush=True)
        cell["early_recovery"]["vs_uniform"] = {
            panel: distill.paired(rows, cell["uniform"]["assessment"][panel])
            for panel, rows in cell["early_recovery"]["assessment"].items()}
        result["visual"].append(cell)
        result["seconds"] = time.perf_counter() - started
        distill.atomic_json(args.out / "results.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
