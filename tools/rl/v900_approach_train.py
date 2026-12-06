"""Train and compare visual policies on the original first-encounter simulator."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_pixel_distill as distill
from tools.rl import v900_pixel_edge_ppo as ppo
from tools.rl.v900_pixel_edge_level2 import plan_identity
from touhou_rl.training_arena import Arena, Event, geometry_action
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, HORIZONS, ApproachTask
from touhou_rl.training_arena.tensor import TensorArena

TRAIN_FAMILIES = ("train", "holdout")
DATA_ROOTS = tuple(range(107100, 107116))
STAGE_REWARD = .10
FRAME_REWARD = .0003

# A restarted lane keeps the shape of its current curriculum horizon. Reuse the
# batch reset's definitions and copy only completed lanes into the active arena.
LANE_FIELDS = (
    "_goal", "_waves", "_window", "_duration", "_limit", "_quota", "_period", "_first_wave",
    "_aim_width", "_edge", "_output", "_approach", "_seams", "position", "shield", "projectiles",
    "act_hist", "frame", "progress", "cooldown", "last_action", "events", "outcome", "play",
)


class Sampler:
    def __init__(self, horizon, lanes, seed_start, device):
        self.horizon, self.lanes, self.next_root, self.device = horizon, lanes, seed_start, device
        self.seed_end = seed_start + 100_000
        self.roots, self.tasks = self.new_episodes(lanes)
        self.arena = TensorArena(device=device)
        self.arena.reset(self.roots, self.tasks)

    def new_episodes(self, count):
        if self.next_root + count > self.seed_end:
            raise RuntimeError("episode seed block exhausted")
        roots = list(range(self.next_root, self.next_root + count))
        self.next_root += count
        tasks = [ApproachTask(family=TRAIN_FAMILIES[root % len(TRAIN_FAMILIES)], horizon=self.horizon)
                 for root in roots]
        return roots, tasks

    def restart(self):
        indices = self.arena.done.nonzero(as_tuple=True)[0]
        if not len(indices):
            return
        seeds, tasks = self.new_episodes(len(indices))
        fresh = TensorArena(device=self.device)
        fresh.reset(seeds, tasks)
        for name in LANE_FIELDS:
            getattr(self.arena, name)[indices] = getattr(fresh, name)
        episodes = list(self.arena.episodes)
        for lane, seed, task, episode in zip(indices.tolist(), seeds, tasks, fresh.episodes, strict=True):
            self.roots[lane], self.tasks[lane], episodes[lane] = seed, task, episode
        self.arena.episodes = tuple(episodes)

    def export(self):
        return {"next_root": self.next_root, "seed_end": self.seed_end, "horizon": self.horizon, "roots": self.roots,
                "tasks": [asdict(task) for task in self.tasks], "state": self.arena.snapshot()["state"]}

    @classmethod
    def restore(cls, snapshot, device):
        sampler = cls.__new__(cls)
        sampler.horizon, sampler.device = snapshot["horizon"], device
        sampler.next_root = snapshot["next_root"]
        sampler.seed_end = snapshot["seed_end"]
        sampler.roots = list(snapshot["roots"])
        sampler.tasks = [ApproachTask(**task) for task in snapshot["tasks"]]
        sampler.lanes = len(sampler.roots)
        sampler.arena = TensorArena(device=device)
        sampler.arena.restore({"episodes": list(zip(sampler.roots, sampler.tasks, strict=True)),
                               "state": snapshot["state"], "pixels": True})
        return sampler


def collect_demos():
    samples, outcomes = [], []
    for horizon in ("short", "medium"):
        for family in TRAIN_FAMILIES:
            task = ApproachTask(horizon=horizon, family=family)
            for root in DATA_ROOTS:
                arena = Arena()
                obs = arena.reset(root, task)
                local = []
                while not arena.done:
                    action = geometry_action(arena)
                    if arena.frame % 4 == 2 * (root % 2):
                        local.append((obs, action))
                    obs = arena.step(action).observation
                samples.extend(local)
                outcomes.append({"root": root, "family": family, "horizon": horizon,
                                 "frames": arena.frame, "seams": arena.progress,
                                 "success": arena.outcome == Event.SUCCESS, "sampled_rows": len(local)})
    return samples, outcomes


def window_advantage(rewards, values, done, active, bootstrap, cfg):
    advantage = np.zeros_like(rewards)
    carry = np.zeros_like(bootstrap)
    following = bootstrap
    for index in range(len(rewards) - 1, -1, -1):
        continuation = ~done[index]
        delta = rewards[index] + cfg.gamma * following * continuation - values[index]
        carry = (delta + cfg.gamma * cfg.gae_lambda * continuation * carry) * active[index]
        advantage[index] = carry
        following = values[index]
    return advantage, advantage + values


@torch.no_grad()
def sample_rollouts(sampler, model, anchor, cfg, rng, budget):
    arena, device = sampler.arena, sampler.device
    pieces, scalars, finished = [], [], []
    decisions = frames = 0
    tick = 0
    while decisions < budget:
        if tick % 12 == 0:
            sampler.restart()
        obs = arena.observe()
        active = ~arena.done
        logits, values = model(*ppo.planes(obs))
        logp = (logits / cfg.temperature).log_softmax(dim=1)
        actions = torch.multinomial(logp.exp(), 1, generator=rng).squeeze(1)
        before_frame = arena.frame.clone()
        pieces.append(tuple(plane[active] for plane in ppo.planes(obs))
                      + (actions[active], logp.gather(1, actions[:, None]).squeeze(1)[active]))
        step = arena.step(actions)
        span = arena.frame - before_frame
        reward = step.reward + FRAME_REWARD * span + STAGE_REWARD * ((step.events & int(Event.SECTOR)) != 0)
        scalars.append((values, reward, arena.done, active))
        newly_done = active & arena.done
        finished.append(torch.stack((newly_done.sum(), (newly_done & (arena.outcome == int(Event.SUCCESS))).sum())))
        decisions += len(pieces[-1][-1])
        frames += int(span.sum())
        tick += 1
    values, rewards, done, active = (torch.stack(rows).cpu().numpy() for rows in zip(*scalars, strict=True))
    bootstrap = model(*ppo.planes(arena.observe()))[1] * ~arena.done
    advantages, returns = window_advantage(rewards, values, done, active, bootstrap.cpu().numpy(), cfg)
    advantage = torch.as_tensor(advantages[active], device=device)[:budget]
    returns = torch.as_tensor(returns[active], device=device)[:budget]
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
    *inputs, actions, old_logp = [torch.cat(rows)[:budget] for rows in zip(*pieces, strict=True)]
    anchor_logp = torch.cat([(anchor(*(axis[start:start + 256] for axis in inputs)) / cfg.temperature)
                             .log_softmax(dim=-1) for start in range(0, budget, 256)])
    completed, successes = torch.stack(finished).sum(dim=0).tolist()
    stats = {"active_decisions": decisions, "policy_samples": budget, "frames": frames,
             "completed": completed, "successes": successes, "next_root": sampler.next_root}
    return inputs, actions, old_logp, advantage, returns, anchor_logp, stats


@torch.no_grad()
def evaluate(actor, roots, tasks, device):
    arena = TensorArena(device=device)
    obs = arena.reset(roots, tasks)
    while not bool(arena.done.all()):
        actions = actor(*ppo.planes(obs)).argmax(dim=1)
        obs = arena.step(actions).observation
    return [{"root": root, "family": task.family, "horizon": task.horizon,
             "frames": frame, "seams": seams, "arrived": event == int(Event.SUCCESS),
             "outcome": ppo.OUTCOMES[event]}
            for root, task, frame, seams, event in zip(roots, tasks, arena.frame.tolist(),
                                                       arena.progress.tolist(), arena.outcome.tolist(), strict=True)]


def panel(actor, roots, specifications, device):
    tasks = [ApproachTask(family=family, horizon=horizon) for horizon, family in specifications]
    rows = evaluate(actor, roots * len(tasks), [task for task in tasks for _ in roots], device)
    return {f"{task.horizon}_{task.family}": rows[i * len(roots):(i + 1) * len(roots)]
            for i, task in enumerate(tasks)}


def counts(panels):
    return {key: sum(r["arrived"] for r in rows) for key, rows in panels.items()}


def save_boundary(out, name, model, optimizer, rng, sampler, ledger):
    path = out / f"{name}.pt"
    tmp = path.with_suffix(".partial")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "rng": rng.get_state(),
                "simulator": sampler.export(), "ledger": ledger}, tmp)
    tmp.replace(path)
    return {"file": path.name, "sha256": ppo.sha(path)}


def fit_arm(args, demos, init, arm, initial, cfg, device, dev_roots, final_roots):
    torch.manual_seed(61_315 + init)
    actor = distill.PixelPolicy().to(device) if initial is None else distill.load_pixels(initial, device)
    g = torch.Generator(device=device).manual_seed(2770 + init)
    opt = torch.optim.AdamW(actor.parameters(), lr=.00055)
    bc = distill.fit(actor, opt, g, demos, args.bc_updates, device)
    prefix = f"{arm}_{init}"
    checkpoint = distill.save_policy(args.out, f"{prefix}_bc", actor)
    dev_specs = (("short", "holdout"), ("full", "holdout"))
    after_bc = panel(actor, dev_roots, dev_specs, device)
    print(prefix, "BC", counts(after_bc), "top1", round(bc["top1_in_pool"], 3), flush=True)
    anchor = distill.load_pixels(args.out / checkpoint["file"], device)
    torch.manual_seed(31_500 + init)
    model = ppo.ActorCritic(actor).to(device)
    optimizer = torch.optim.AdamW([{"params": model.actor.parameters(), "lr": cfg.actor_lr},
                                   {"params": model.critic.parameters(), "lr": cfg.critic_lr}], weight_decay=0)
    rng = torch.Generator(device=device).manual_seed(45_000 + init)
    training, milestones = [], {}
    for stage, (horizon, rounds) in enumerate(zip(HORIZONS, args.stage_updates, strict=True)):
        block_root = 4_000_000 + 1_000_000 * init + 100_000 * stage
        sampler = Sampler(horizon, cfg.lanes, block_root, device)
        for iteration in range(rounds):
            samples = sample_rollouts(sampler, model, anchor, cfg, rng, args.decisions)
            stats = ppo.ppo_step(model, optimizer, samples, cfg, rng)
            training.append({"curriculum": horizon, "round": iteration + 1, **samples[-1], **stats})
            if iteration == 0 or (iteration + 1) % 4 == 0:
                print(prefix, horizon, iteration + 1, samples[-1],
                      "KL", round(stats["anchor_kl"], 4), flush=True)
        name = f"{prefix}_{horizon}"
        boundary = save_boundary(args.out, f"state_{name}", model, optimizer, rng, sampler, training)
        weight = distill.save_policy(args.out, name, actor)
        reloaded = distill.load_pixels(args.out / weight["file"], device)
        cells = panel(reloaded, dev_roots, dev_specs, device)
        milestones[horizon] = {"checkpoint": weight, "resume_state": boundary, "development": cells}
        distill.atomic_json(args.out / f"progress_{prefix}.json",
                            {"training": training, "milestones": milestones})
        print(prefix, horizon, counts(cells), flush=True)
    final_spec = tuple(("full", family) for family in APPROACH_FAMILIES)
    final_actor = distill.load_pixels(args.out / milestones["full"]["checkpoint"]["file"], device)
    final = panel(final_actor, final_roots, final_spec, device)
    print(prefix, "full evaluation", counts(final), flush=True)
    return {"bc": bc, "bc_checkpoint": checkpoint, "bc_development": after_bc,
            "milestones": milestones, "training": training, "final": final}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path, help="previous edge 48-update PPO run")
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--bc-updates", type=int, default=1300)
    parser.add_argument("--stage-updates", type=int, nargs=3, default=(6, 8, 14))
    parser.add_argument("--decisions", type=int, default=12_288)
    parser.add_argument("--lanes", type=int, default=64)
    parser.add_argument("--inits", type=int, nargs="+", default=(0, 1, 2))
    parser.add_argument("--eval-roots", type=int, default=40)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if min(args.stage_updates) < 1 or args.decisions < args.lanes or args.bc_updates < 1 or args.eval_roots < 4:
        parser.error("each curriculum stage, BC fit and evaluation must have a positive budget")
    if args.eval_roots > 100 or args.lanes < 2 or len(set(args.inits)) != len(args.inits):
        parser.error("invalid lane count, evaluation width or initialization list")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    cfg = ppo.Config(lanes=args.lanes, actor_lr=.00007, temperature=1.25, anchor=.17,
                     gamma=.998, gae_lambda=.96)
    dev_roots = list(range(107400, 107400 + min(20, args.eval_roots)))
    final_roots = list(range(107800, 107800 + args.eval_roots))
    source = json.loads((args.source / "results.json").read_text(encoding="utf-8"))
    checkpoints = {cell["init"]: cell["checkpoint"] for cell in source["visual"]}
    plan = {"schema": "v900.approach_training/1", "identity": plan_identity(device),
            "script_sha256": ppo.sha(Path(__file__)),
            "generator_sha256": ppo.sha(REPO / "touhou_rl/training_arena/approach.py"),
            "source": str(args.source), "source_checkpoints": checkpoints,
            "bc_updates": args.bc_updates, "stage_updates": args.stage_updates, "horizons": HORIZONS,
            "policy_samples_per_round": args.decisions, "train_families": TRAIN_FAMILIES,
            "demo_roots": DATA_ROOTS, "dev_roots": dev_roots, "final_roots": final_roots,
            "inits": args.inits, "cfg": asdict(cfg), "sector_reward": STAGE_REWARD,
            "frame_reward": FRAME_REWARD, "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.out / "plan.json", plan)
    demos, records = collect_demos()
    print("Demonstrations", len(demos), "successful episodes", sum(row["success"] for row in records), "/", len(records),
          flush=True)
    report = {**plan, "demonstrations": records, "demo_count": len(demos), "cells": []}
    distill.atomic_json(args.out / "results.json", report)
    for init in args.inits:
        cell = {"init": init}
        from_path = args.source / checkpoints[init]["file"]
        if ppo.sha(from_path) != checkpoints[init]["sha256"]:
            raise RuntimeError("frozen edge source has changed")
        for arm, initial in (("transfer", from_path), ("scratch", None)):
            cell[arm] = fit_arm(args, demos, init, arm, initial, cfg, device, dev_roots, final_roots)
            partial = {**report, "cells": report["cells"] + [cell], "seconds": time.perf_counter() - started}
            distill.atomic_json(args.out / "results.json", partial)
        report["cells"].append(cell)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
