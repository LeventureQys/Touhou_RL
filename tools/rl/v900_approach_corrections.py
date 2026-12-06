"""Compare complete-episode demonstrations with closed-loop corrections."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_approach_recovery as recovery
from tools.rl import v900_approach_train as run
from tools.rl import v900_pixel_distill as distill
from tools.rl import v900_pixel_edge_ppo as ppo
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask
from touhou_rl.training_arena.reference import Observation
from touhou_rl.training_arena.scenarios import PLAYER_RADIUS, RADIUS, SCALE, TTL
from touhou_rl.training_arena.tensor import TensorArena

UPDATES = 650
ROWS_PER_SECTOR = 2300
ROUNDS = 3


def geometry(arena):
    """Geometry teacher using the batched simulator's current state."""
    h = torch.arange(1, 16, device=arena.device, dtype=torch.int32)
    player = arena.position[:, None, None] + arena._velocity[None, :, None] * h.clamp(max=6)[None, None, :, None]
    player = torch.maximum(torch.minimum(player, arena._high), arena._low)
    bullets = arena.projectiles
    forecast = bullets[:, None, :, :2] + h[None, :, None, None] * bullets[:, None, :, 2:4]
    delta = player[:, :, :, None] - forecast[:, None]
    clearance = delta.square().sum(dim=-1).float().sqrt() - bullets[:, None, None, :, RADIUS] - PLAYER_RADIUS
    clearance.masked_fill_(h[None, None, :, None] > bullets[:, None, None, :, TTL], 24 * SCALE)
    safety = (clearance.amin(dim=(-1, -2)) / SCALE).clamp(-10, 14)
    safety *= (bullets[..., TTL] > 0).any(dim=-1, keepdim=True)
    target = arena._goal[arena._lane, torch.minimum(arena.frame + 4, arena._duration)]
    distance = (player[:, :, -1] - target[:, None]).square().sum(dim=-1).float().sqrt() / SCALE
    return (safety * 4 - distance).argmax(dim=1)


@torch.no_grad()
def collect(actor, roots, device):
    arena = TensorArena(device=device)
    tasks = [ApproachTask(family=run.TRAIN_FAMILIES[i % 2]) for i in range(len(roots))]
    obs = arena.reset(roots, tasks)
    pools = [[], [], []]
    disagreements = decisions = 0
    tick = 0
    while not bool(arena.done.all()):
        active = ~arena.done
        label = geometry(arena)
        actions = label if actor is None else actor(*ppo.planes(obs)).argmax(dim=1)
        if tick % 4 == 0:
            changed = actions != label
            fields = [axis[active].cpu().numpy() for axis in (*ppo.planes(obs), label, arena.progress, changed)]
            for image, hud, past, action, sector, disagree in zip(*fields, strict=True):
                pools[sector].append((Observation(image, hud, past), int(action)))
                disagreements += int(disagree)
        decisions += int(active.sum())
        obs = arena.step(actions).observation
        tick += 1
    return pools, {"roots": roots, "active_decisions": decisions, "sample_counts": [len(x) for x in pools],
                   "successes": arena.outcome.tolist().count(int(ppo.Event.SUCCESS)),
                   "sample_label_disagreements": disagreements}


def sample(group, count, rng):
    return [group[i] for i in rng.choice(len(group), count, replace=count > len(group))]


def sample_dataset(demos, extra, seed):
    rng = np.random.default_rng(seed)
    pool = []
    for base, added in zip(demos, extra, strict=True):
        corrective_count = ROWS_PER_SECTOR // 2 if added else 0
        pool.extend(sample(base, ROWS_PER_SECTOR - corrective_count, rng))
        if corrective_count:
            pool.extend(sample(added, corrective_count, rng))
    return pool


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    source = json.loads((args.source / "results.json").read_text(encoding="utf-8"))
    cells = source["cells"]
    if [c["init"] for c in cells] != [0, 1, 2] or any(set(c) != {"init", "transfer", "scratch"} for c in cells):
        raise ValueError("both arms of the primary training comparison are required")
    chosen = max(("transfer", "scratch"), key=lambda key: recovery.arm_score(cells, key))
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    roots = list(range(108800, 108840))
    spec = tuple(("full", family) for family in APPROACH_FAMILIES)
    plan = {"schema": "v900.approach_corrections/1", "identity": run.plan_identity(device),
            "source": str(args.source), "source_sha256": ppo.sha(args.source / "results.json"),
            "parent": chosen, "eval_roots": roots,
            "rounds": ROUNDS, "updates_per_round": UPDATES,
            "samples_per_sector": ROWS_PER_SECTOR, "training_families": run.TRAIN_FAMILIES,
            "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.out / "plan.json", plan)
    demos, data = collect(None, list(range(109000, 109048)), device)
    if not all(demos):
        raise ValueError("demonstrations did not cover all three sections")
    print("Full demonstration batch", data, flush=True)
    report = {**plan, "teacher_demonstrations": data, "cells": []}
    for cell in cells:
        init = cell["init"]
        checkpoint = cell[chosen]["milestones"]["full"]["checkpoint"]
        start = args.source / checkpoint["file"]
        if ppo.sha(start) != checkpoint["sha256"]:
            raise ValueError("initial weights differ from their stored hash")
        baseline = distill.load_pixels(start, device)
        row = {"init": init, "frozen": run.panel(baseline, roots, spec, device)}
        print(init, "frozen", run.counts(row["frozen"]), flush=True)
        for name in ("demonstrations", "student_corrections"):
            actor = distill.load_pixels(start, device)
            optimizer = torch.optim.AdamW(actor.parameters(), lr=.00022)
            rng = torch.Generator(device=device).manual_seed(77_100 + init)
            records = []
            for iteration in range(ROUNDS):
                first = 109100 + 100 * iteration + 1_000 * init
                new, rollout = (collect(actor, list(range(first, first + 32)), device)
                                if name == "student_corrections" else ([[], [], []], None))
                samples = sample_dataset(demos, new, seed=41_000 + iteration)
                metrics = distill.fit(actor, optimizer, rng, samples, UPDATES, device)
                records.append({"fit": metrics, "rollout": rollout})
                print(init, name, iteration + 1, metrics, flush=True)
            saved = distill.save_policy(args.out, f"{name}_{init}", actor)
            actor = distill.load_pixels(args.out / saved["file"], device)
            final = run.panel(actor, roots, spec, device)
            row[name] = {"checkpoint": saved, "records": records, "final": final}
            print(init, name, run.counts(final), flush=True)
        report["cells"].append(row)
        report["seconds"] = time.perf_counter() - started
        distill.atomic_json(args.out / "results.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
