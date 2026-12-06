"""Compare natural starts with recorded seam entries at matched PPO budgets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_approach_train as run
from tools.rl import v900_pixel_distill as distill
from tools.rl import v900_pixel_edge_ppo as ppo
from touhou_rl.training_arena import Arena, geometry_action
from touhou_rl.training_arena.approach import ApproachTask, APPROACH_FAMILIES

ENTRY_ROOTS = tuple(range(107600, 107628))
ENTRY_OFFSET = 48
DYNAMIC_FIELDS = ("position", "shield", "projectiles", "act_hist", "frame", "progress",
                  "cooldown", "last_action", "events", "outcome", "play")


def collect_entries():
    bank = [[], []]
    for family in run.TRAIN_FAMILIES:
        task = ApproachTask(family=family)
        for root in ENTRY_ROOTS:
            arena = Arena()
            arena.reset(root, task)
            starts = [seam - ENTRY_OFFSET for seam in arena.episode.seams]
            while not arena.done and arena.frame <= starts[-1]:
                if arena.frame in starts:
                    stage = starts.index(arena.frame)
                    snapshot = arena.snapshot()["state"]
                    if int(snapshot["progress"]) != stage:
                        raise RuntimeError("a seam entry does not contain the natural prefix")
                    bank[stage].append((root, task, snapshot))
                arena.step(geometry_action(arena))
    if not all(bank):
        raise RuntimeError("both seam entry sets must be populated")
    return bank


class EntrySampler(run.Sampler):
    def __init__(self, lanes, seed_start, device, bank):
        self.bank = bank
        self.placements = [0, 0]
        super().__init__("full", lanes, seed_start, device)
        self.install(list(range(lanes)))

    def new_episodes(self, count):
        roots, tasks = super().new_episodes(count)
        self.pending = {}
        for slot, virtual in enumerate(roots):
            # Three fifths of placements begin at frame zero.
            if self.bank is None or virtual % 5 >= 2:
                continue
            stage = virtual % 5
            group = self.bank[stage]
            root, task, state = group[(virtual // 5) % len(group)]
            roots[slot], tasks[slot] = root, task
            self.pending[slot] = (stage, state)
        return roots, tasks

    def install(self, indices):
        for slot, (stage, state) in self.pending.items():
            lane = indices[slot]
            for name in DYNAMIC_FIELDS:
                tensor = getattr(self.arena, name)
                tensor[lane] = torch.as_tensor(state[name], dtype=tensor.dtype, device=tensor.device)
            self.placements[stage] += 1
        self.pending = {}

    def restart(self):
        indices = self.arena.done.nonzero(as_tuple=True)[0].tolist()
        if indices:
            super().restart()
            self.install(indices)


def arm_score(cells, name):
    assessment = [row for cell in cells for row in cell[name]["milestones"]["full"]["development"]["full_holdout"]]
    return sum(r["arrived"] for r in assessment), sum(r["seams"] for r in assessment), sum(r["frames"] for r in assessment)


def restore_start(source_root, record, cfg, device):
    checkpoint = record["milestones"]["full"]["checkpoint"]
    resume = record["milestones"]["full"]["resume_state"]
    if ppo.sha(source_root / checkpoint["file"]) != checkpoint["sha256"]:
        raise ValueError("source actor checksum differs")
    if ppo.sha(source_root / resume["file"]) != resume["sha256"]:
        raise ValueError("source learning state checksum differs")
    state = torch.load(source_root / resume["file"], map_location="cpu", weights_only=True)
    anchor = distill.load_pixels(source_root / checkpoint["file"], device)
    model = ppo.ActorCritic(distill.load_pixels(source_root / checkpoint["file"], device)).to(device)
    model.load_state_dict(state["model"])
    optimizer = torch.optim.AdamW([{"params": model.actor.parameters(), "lr": cfg.actor_lr},
                                   {"params": model.critic.parameters(), "lr": cfg.critic_lr}], weight_decay=0)
    optimizer.load_state_dict(state["optimizer"])
    rng = torch.Generator(device=device)
    rng.set_state(state["rng"])
    return model, anchor, optimizer, rng


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--eval-roots", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if args.rounds < 1 or not 4 <= args.eval_roots <= 100:
        parser.error("need a positive update count and 4–100 roots")
    source = json.loads((args.source / "results.json").read_text(encoding="utf-8"))
    cells = source["cells"]
    if [cell["init"] for cell in cells] != [0, 1, 2] or any(set(cell) != {"init", "transfer", "scratch"} for cell in cells):
        raise ValueError("the first experiment must contain all three paired initializations")
    scores = {name: arm_score(cells, name) for name in ("transfer", "scratch")}
    chosen = max(scores, key=scores.get)
    cfg, budget = ppo.Config(**source["cfg"]), source["policy_samples_per_round"]
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    eval_roots = list(range(108200, 108200 + args.eval_roots))
    specs = tuple(("full", family) for family in APPROACH_FAMILIES)
    bank = collect_entries()
    plan = {"schema": "v900.approach_recovery/1", "source": str(args.source),
            "source_sha256": ppo.sha(args.source / "results.json"), "arm": chosen,
            "development_selection_scores": scores, "rounds": args.rounds,
            "identity": run.plan_identity(device), "script_sha256": ppo.sha(Path(__file__)),
            "eval_roots": eval_roots, "episode_bank": ENTRY_ROOTS, "entry_offset": ENTRY_OFFSET,
            "bank_counts": [len(group) for group in bank], "target_samples_per_round": budget,
            "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.out / "plan.json", plan)
    report = {**plan, "cells": []}
    print("Chosen common parent", chosen, "development scores", scores, "seam entries", plan["bank_counts"], flush=True)
    for cell in cells:
        init = cell["init"]
        reference = cell[chosen]["milestones"]["full"]["checkpoint"]
        anchor = distill.load_pixels(args.source / reference["file"], device)
        row = {"init": init, "frozen": run.panel(anchor, eval_roots, specs, device)}
        print(init, "frozen", run.counts(row["frozen"]), flush=True)
        for arm, entries in (("natural", None), ("seam_entries", bank)):
            model, anchor, optimizer, rng = restore_start(args.source, cell[chosen], cfg, device)
            sampler = EntrySampler(cfg.lanes, 8_000_000 + 100_000 * init, device, entries)
            ledger = []
            for update in range(args.rounds):
                samples = run.sample_rollouts(sampler, model, anchor, cfg, rng, budget)
                metrics = ppo.ppo_step(model, optimizer, samples, cfg, rng)
                ledger.append({"update": update + 1, **samples[-1], **metrics,
                               "entry_counts": sampler.placements[:],
                               "entry_successes_in_mixed_rollout": "included_in_successes"})
                if update == 0 or (update + 1) % 4 == 0:
                    print(init, arm, update + 1, samples[-1], "entry counts", sampler.placements, flush=True)
            name = f"{arm}_{init}"
            resume = run.save_boundary(args.out, f"state_{name}", model, optimizer, rng, sampler, ledger)
            checkpoint = distill.save_policy(args.out, name, model.actor)
            actor = distill.load_pixels(args.out / checkpoint["file"], device)
            final = run.panel(actor, eval_roots, specs, device)
            row[arm] = {"ledger": ledger, "resume_state": resume, "checkpoint": checkpoint, "final": final}
            print(init, arm, run.counts(final), flush=True)
        report["cells"].append(row)
        report["seconds"] = time.perf_counter() - started
        distill.atomic_json(args.out / "results.json", report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
