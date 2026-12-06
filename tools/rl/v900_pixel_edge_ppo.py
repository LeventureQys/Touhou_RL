"""Online PPO continuation for pure-pixel edge policies in the original arena."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_pixel_distill as distill
from tools.rl.v900_pixel_edge_level2 import counts, plan_identity
from touhou_rl.training_arena import Event, Task
from touhou_rl.training_arena.tensor import TensorArena

OUTCOMES = {int(event): event.name.lower() for event in Event}


@dataclass(frozen=True)
class Config:
    lanes: int = 96
    epochs: int = 2
    minibatch: int = 256
    actor_lr: float = 0.000045
    critic_lr: float = 0.0006
    gamma: float = 0.995
    gae_lambda: float = 0.96
    clip: float = 0.16
    temperature: float = 1.45
    anchor: float = 0.25
    entropy: float = 0.003
    target_reward: float = 0.18


class ActorCritic(nn.Module):
    def __init__(self, actor):
        super().__init__()
        self.actor = actor
        self.critic = nn.Sequential(nn.Linear(128, 96), nn.Tanh(), nn.Linear(96, 1))

    def forward(self, play, hud, history):
        past = F.one_hot(history.long() + 1, num_classes=19).flatten(1).float()
        hud_features = (hud[:, 0, ::2] != 18).float().mean(dim=-1)
        encoded = self.actor.playfield((play.float() - 18) / 237)
        hidden = self.actor.head[1](self.actor.head[0](torch.cat((encoded, past, hud_features), dim=1)))
        return self.actor.head[2](hidden), self.critic(hidden.detach()).squeeze(-1)


def planes(obs):
    return obs.play, obs.hud, obs.act_hist


def gae(rewards, values, done, active, gamma, lam):
    """Full-episode GAE with zero bootstrap at every natural terminal."""
    advantages = np.zeros_like(rewards)
    carry = np.zeros(rewards.shape[1], dtype=rewards.dtype)
    after_value = np.zeros_like(carry)
    for t in range(len(rewards) - 1, -1, -1):
        continuation = ~done[t]
        delta = rewards[t] + gamma * after_value * continuation - values[t]
        carry = (delta + gamma * lam * carry * continuation) * active[t]
        advantages[t] = carry
        after_value = values[t]
    return advantages, advantages + values


def training_batch(roots, device):
    harder = len(roots) * 5 // 8
    medium = len(roots) * 7 // 8
    tasks = [Task("edge", 3 if i < harder else 2 if i < medium else 1,
                  "train" if i % 2 == 0 else "holdout") for i in range(len(roots))]
    prefixes = np.full((6, len(roots)), -1, dtype=np.int64)
    for i, root in enumerate(roots):
        if i % 3 != 0 or i >= medium:
            continue
        rng = np.random.default_rng(root)
        a, b = rng.choice((0, 1, 3, 5, 7), size=2, replace=False)
        prefixes[:3, i] = a
        prefixes[3:, i] = b
    return tasks, torch.from_numpy(prefixes).to(device)


@torch.no_grad()
def collect(model, anchor, roots, cfg, generator, device):
    tasks, prefixes = training_batch(roots, device)
    arena = TensorArena(device=device)
    obs = arena.reset(roots, tasks)
    history = []
    for step in range(120):
        active = ~arena.done
        if not active.any():
            break
        logits, values = model(*planes(obs))
        logp = (logits / cfg.temperature).log_softmax(dim=-1)
        actions = torch.multinomial(logp.exp(), 1, generator=generator).squeeze(1)
        forced = prefixes[step] >= 0 if step < len(prefixes) else torch.zeros_like(active)
        if step < len(prefixes):
            actions = torch.where(forced, prefixes[step], actions)
        change = arena.step(actions)
        reached = (change.events & int(Event.REACHED)) != 0
        reward = change.reward + cfg.target_reward * reached
        history.append((*planes(obs), actions, logp.gather(1, actions[:, None]).squeeze(1),
                        values, reward, arena.done, active, active & ~forced))
        obs = change.observation
    if not bool(arena.done.all()) or bool((arena.outcome == int(Event.TIMEOUT)).any()):
        raise RuntimeError("the full-episode runner must terminate every lane without truncation")
    play, hud, past, actions, old_logp, values, rewards, done, active, valid = (
        torch.stack(xs) for xs in zip(*history, strict=True))
    advantage, returns = gae(rewards.cpu().numpy(), values.cpu().numpy(), done.cpu().numpy(),
                             active.cpu().numpy(), cfg.gamma, cfg.gae_lambda)
    advantage = torch.from_numpy(advantage).to(device)[valid]
    returns = torch.from_numpy(returns).to(device)[valid]
    advantage = (advantage - advantage.mean()) / advantage.std(unbiased=False).clamp_min(1e-6)
    inputs = (play[valid], hud[valid], past[valid])
    anchor_logp = torch.cat([(anchor(*(x[i:i + 256] for x in inputs)) / cfg.temperature).log_softmax(dim=-1)
                             for i in range(0, len(returns), 256)])
    events = arena.outcome.tolist()
    stats = {"decisions": int(active.sum()), "policy_samples": len(returns), "episodes": len(roots),
             "successes": events.count(int(Event.SUCCESS)), "failed_target": events.count(int(Event.GOAL_MISSED)),
             "environment_frames": int(arena.frame.sum())}
    return inputs, actions[valid], old_logp[valid], advantage, returns, anchor_logp, stats


def ppo_step(model, optimizer, batch, cfg, generator):
    inputs, actions, old_logp, advantage, returns, anchor, _ = batch
    diagnostics = []
    for _ in range(cfg.epochs):
        ordering = torch.randperm(len(actions), generator=generator, device=actions.device)
        for ix in ordering.split(cfg.minibatch):
            logits, value = model(*(x[ix] for x in inputs))
            logp = (logits / cfg.temperature).log_softmax(dim=-1)
            picked = logp.gather(1, actions[ix, None]).squeeze(1)
            log_ratio = picked - old_logp[ix]
            ratio = log_ratio.exp()
            adv = advantage[ix]
            policy = -torch.minimum(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
            value_cost = F.smooth_l1_loss(value, returns[ix])
            entropy = -(logp.exp() * logp).sum(dim=1).mean()
            anchor_kl = F.kl_div(logp, anchor[ix], reduction="batchmean", log_target=True)
            loss = policy + .5 * value_cost - cfg.entropy * entropy + cfg.anchor * anchor_kl
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            grad = nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            with torch.no_grad():
                sample_kl = (ratio - 1 - log_ratio).mean()
                diagnostics.append(torch.stack((loss, sample_kl, anchor_kl, entropy, grad)))
        if float(torch.stack(diagnostics, dim=0)[:, 1].mean()) > .03:
            break
    metrics = torch.stack(diagnostics).mean(0).tolist()
    if not all(np.isfinite(metrics)):
        raise RuntimeError("non-finite PPO diagnostics")
    return dict(zip(("loss", "sample_kl", "anchor_kl", "entropy", "grad_norm"), metrics, strict=True))


def evaluation_panels(roots):
    return {"l1_second": (roots, "holdout", 1, False),
            "l1_perturbed": (roots, "holdout", 1, True),
            "l2_second": (roots, "holdout", 2, False),
            "l2_perturbed": (roots, "holdout", 2, True),
            "l3_first": (roots, "train", 3, False),
            "l3_second": (roots, "holdout", 3, False),
            "l3_perturbed_first": (roots, "train", 3, True),
            "l3_perturbed": (roots, "holdout", 3, True)}


@torch.no_grad()
def evaluate(actor, panels, device):
    assessment = {}
    for name, (roots, family, difficulty, mixed) in panels.items():
        arena = TensorArena(device=device)
        obs = arena.reset(roots, Task("edge", difficulty, family))
        if mixed:
            prefix = np.stack([np.random.default_rng(root).choice((1, 3, 5, 7), 2, replace=False)
                               for root in roots])
            forced = torch.as_tensor(prefix, dtype=torch.int64, device=device)
        for step in range(120):
            if bool(arena.done.all()):
                break
            action = forced[:, step // 4] if mixed and step < 8 else actor(*planes(obs)).argmax(1)
            obs = arena.step(action).observation
        end = arena.outcome.tolist()
        reached = arena.progress.tolist()
        if 0 in end:
            raise RuntimeError("evaluation did not complete")
        assessment[name] = [{"root": root, "family": family, "difficulty": difficulty,
                             "outcome": OUTCOMES[code], "success": code == int(Event.SUCCESS),
                             "frames": frame, "target_reached": bool(goal)}
                            for root, code, frame, goal in zip(roots, end, arena.frame.tolist(), reached, strict=True)]
    return assessment


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_state(output, init, model, optimizer, generator, anchor_id, cfg, step, ledger):
    path = output / f"state_{init}_{step:05d}.pt"
    temporary = path.with_suffix(".partial")
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                "rng": generator.get_state(), "anchor_sha256": anchor_id,
                "config": asdict(cfg), "steps": step, "ledger": ledger}, temporary)
    temporary.replace(path)
    return {"file": path.name, "sha256": sha(path), "steps": step}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--updates", type=int, default=12)
    parser.add_argument("--lanes", type=int, default=96)
    parser.add_argument("--inits", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--probe-root", type=int, default=105000)
    parser.add_argument("--probe-count", type=int, default=48)
    parser.add_argument("--resume-from", type=Path)
    parser.add_argument("--save-every", type=int, default=4)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    cfg = Config(lanes=args.lanes)
    if args.updates < 1 or args.lanes < 8 or args.probe_count < 4 or args.save_every < 1:
        parser.error("need at least one update, eight lanes and four probe roots")
    if (not 0 <= args.probe_root or args.probe_root + args.probe_count > 1_000_000
            or not args.inits or min(args.inits) < 0 or len(set(args.inits)) != len(args.inits)):
        parser.error("use disjoint probe roots below the training range and distinct initializations")
    args.out.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    source = json.loads((args.source / "results.json").read_text(encoding="utf-8"))
    checkpoints = {cell["init"]: cell["student_rollouts"]["checkpoint"] for cell in source["visual"]}
    panels = evaluation_panels(list(range(args.probe_root, args.probe_root + args.probe_count)))
    plan = {"schema": "v900.edge_pixel_ppo/1", "identity": plan_identity(device),
            "script_sha256": sha(Path(__file__)), "source": str(args.source),
            "resume_from": str(args.resume_from) if args.resume_from else None,
            "inits": args.inits, "target_updates": args.updates,
            "config": asdict(cfg), "eval": panels, "save_every": args.save_every,
            "rollout_seed_formula": "(init+1)*1000000+round*lanes+lane",
            "real_engine_episodes": 0, "arena_audio": "none"}
    distill.atomic_json(args.out / "plan.json", plan)
    report = {**plan, "visual": []}
    for init in args.inits:
        source_weight = checkpoints[init]
        weight_path = args.source / source_weight["file"]
        if sha(weight_path) != source_weight["sha256"]:
            raise ValueError("frozen visual checkpoint has changed")
        torch.manual_seed(8123 + init)
        anchor = distill.load_pixels(weight_path, device)
        model = ActorCritic(distill.load_pixels(weight_path, device)).to(device)
        optimizer = torch.optim.AdamW([{"params": model.actor.parameters(), "lr": cfg.actor_lr},
                                       {"params": model.critic.parameters(), "lr": cfg.critic_lr}], weight_decay=0.0)
        generator = torch.Generator(device=device).manual_seed(100233 + init)
        completed, ledger = 0, []
        frozen = evaluate(anchor, panels, device)
        if args.resume_from:
            progress = json.loads((args.resume_from / f"progress_{init}.json").read_text(encoding="utf-8"))
            previous = args.resume_from / progress["state"]["file"]
            if sha(previous) != progress["state"]["sha256"]:
                raise ValueError("resume state has changed")
            state = torch.load(previous, weights_only=True, map_location="cpu")
            if state["anchor_sha256"] != source_weight["sha256"] or state["config"] != asdict(cfg):
                raise ValueError("resume policy anchor or training configuration mismatch")
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            generator.set_state(state["rng"])
            completed, ledger = state["steps"], state["ledger"]
            if completed >= args.updates:
                raise ValueError("target updates must exceed the saved progress")
        print("Frozen", init, counts(frozen), "starting from update", completed, flush=True)
        training_started = time.perf_counter()
        state = None
        for step in range(completed, args.updates):
            first = (init + 1) * 1_000_000 + step * cfg.lanes
            if (step + 1) * cfg.lanes > 1_000_000:
                raise ValueError("episode seed range exhausted")
            roots = list(range(first, first + cfg.lanes))
            experience = collect(model, anchor, roots, cfg, generator, device)
            metrics = ppo_step(model, optimizer, experience, cfg, generator)
            ledger.append({"update": step + 1, "first_root": first, **experience[-1], **metrics})
            if step == 0 or (step + 1) % 4 == 0:
                print("Rollout", init, step + 1, experience[-1],
                      "anchor KL", round(metrics["anchor_kl"], 4), flush=True)
            if (step + 1) % args.save_every == 0 or step + 1 == args.updates:
                state = save_state(args.out, init, model, optimizer, generator, source_weight["sha256"], cfg,
                                   step + 1, ledger)
                distill.atomic_json(args.out / f"progress_{init}.json", {"ledger": ledger, "state": state})
        run_seconds = time.perf_counter() - training_started
        weights = distill.save_policy(args.out, f"ppo_{init}", model.actor)
        candidate = evaluate(distill.load_pixels(args.out / weights["file"], device), panels, device)
        paired = {name: distill.paired(rows, frozen[name]) for name, rows in candidate.items()}
        report["visual"].append({"init": init, "frozen": frozen, "ppo": candidate, "paired": paired,
                                 "source_checkpoint": source_weight, "checkpoint": weights, "state": state,
                                 "ledger": ledger, "training_seconds_this_run": run_seconds,
                                 "decisions_this_run": sum(r["decisions"] for r in ledger[completed:])})
        report["seconds"] = time.perf_counter() - started
        distill.atomic_json(args.out / "results.json", report)
        print("PPO", init, counts(candidate), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
