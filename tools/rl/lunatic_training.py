"""Adapt the frozen Normal actor using native Lunatic outcomes."""

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tools.rl.lunatic_campaign import DIFFICULTY, FROZEN_NORMAL, is_clear, read
from tools.rl.v904_logic_learning import load_policy, save_json
from tools.rl.v1005_phase_policy import export_phase
from touhou_rl.training_arena.logic import sha256


class RiskPolicy(nn.Module):
    """The current-state Phi prior with bounded movement and Bomb adjustments."""

    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int

    def __init__(self, base, gain=0., margin=0., bomb=-2., bomb_gain=0., aim=0., position_y=0.):
        super().__init__()
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.gain = float(gain)
        self.margin = float(margin)
        self.bomb = float(bomb)
        self.bomb_gain = float(bomb_gain)
        self.aim = float(aim)
        self.position_y = float(position_y)
        self.register_buffer("vertical", torch.tensor([0., -4., -2.828, 0., 2.828, 4., 2.828, 0., -2.828,
                                                      0., -2., -1.414, 0., 1.414, 2., 1.414, 0., -1.414]))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        logits, value = self.base(x)
        mobile = (x[..., 8] > .5) | (x[..., 11] > .5)
        risk = x[..., 339:393].unflatten(-1, (18, 3))
        clearance = risk[..., 0]
        adjustment = self.gain * clearance.clamp(max=self.margin / 16.) - self.aim * risk[..., 1]
        if self.position_y:
            # Encourage a higher position when the corresponding path is clear.
            height = x[..., 1:2] * 448
            target = (height + 12. * self.vertical).clamp(16., 432.)
            adjustment += self.position_y * ((height - 240).abs() - (target - 240).abs()) / 48. * (clearance > .25)
        candidate = logits.unflatten(-1, (18, 2, 2))
        candidate = candidate + (adjustment * mobile.unsqueeze(-1)).unsqueeze(-1).unsqueeze(-1)
        if self.bomb_gain:
            ready = (x[..., 3] > 0) & (x[..., 393] == 0)
            urgent = (x[..., 8] > .5) & (clearance.amax(-1) * 16 < self.bomb)
            deathbomb = x[..., 10] > .5
            boost = (ready & (urgent | deathbomb)) * self.bomb_gain
            candidate = torch.stack((candidate[..., 0], candidate[..., 1] + boost.unsqueeze(-1).unsqueeze(-1)), dim=-1)
        return candidate.flatten(-3), value


class LunaticResidual(nn.Module):
    """A small current-state actor and value head over a frozen policy."""

    input_features: int
    uses_custom_lasers: bool
    motion_delay_frames: int

    def __init__(self, base):
        super().__init__()
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.base = base
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.context = nn.Sequential(nn.Linear(522, 96), nn.LayerNorm(96), nn.Tanh())
        self.actor = nn.Linear(96, 72)
        self.value = nn.Linear(96, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        original, _ = self.base(x)
        work = x.clamp(-5., 5.)
        work = torch.cat((work[..., :7], torch.zeros_like(work[..., 7:8]), work[..., 8:]), dim=-1)
        context = self.context(work)
        delta = self.actor(context).tanh() * .75 * x[..., 8:9]
        return original + delta, self.value(context).squeeze(-1)


def export_checked(model, out):
    path = out / "policy.ts"
    export_phase(model, path)
    return sha256(path)


def prepare_run(args, details):
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "plan.json", {"command": [sys.executable, "-B", "-m", "tools.rl.lunatic_training", *sys.argv[1:]],
        "source_sha256": sha256(__file__), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **details})


def bootstrap(args):
    base_sha = sha256(args.base)
    if base_sha != read(FROZEN_NORMAL)["checkpoint_sha256"]:
        raise ValueError("This sweep starts from the frozen Phi checkpoint")
    recipes = {
        "bomb": dict(bomb=-2., bomb_gain=12.),
        "clearance": dict(gain=12., margin=3.),
        "clearance-bomb": dict(gain=12., margin=3., bomb=-2., bomb_gain=12.),
        "aggressive": dict(gain=24., margin=6., bomb=0., bomb_gain=12., aim=4., position_y=1.),
        "upper-field": dict(gain=16., margin=5., bomb=-1., bomb_gain=12., aim=4., position_y=3.),
        "safe-upper-field": dict(gain=32., margin=7., bomb=1., bomb_gain=12., aim=2., position_y=4.),
    }
    prepare_run(args, {"phi_sha256": base_sha, "candidates": recipes})
    checksums = {}
    for name, spec in recipes.items():
        out = args.out / name
        out.mkdir()
        checksums[name] = export_checked(RiskPolicy(load_policy(args.base), **spec), out)
    save_json(args.out / "results.json", {"exports": checksums})


def load_samples(root, base_sha):
    summary = read(root / "results.json")
    observations, actions, old_probs, returns, cases = [], [], [], [], []
    temperature = None
    for candidate in summary["episodes"]:
        folder = root / f"seed-{candidate['seed']}"
        receipt = folder / "episode.json"
        row = read(receipt)
        trace = folder / "trajectory.npz"
        if (row != candidate or row["difficulty"] != DIFFICULTY or row["checkpoint_sha256"] != base_sha
                or row["options"]["purpose"] != "training" or row["end"] == "frame_cap"
                or row.get("native_prefix") or row.get("item_advisor") or row.get("motion_advisor")
                or row["options"].get("macro")
                or sha256(trace) != row["trajectory_sha256"]
                or is_clear(row["final_native_status"], row["visited"]) != row["cleared"]):
            raise ValueError(f"Unexpected training provenance in {folder}")
        episode_temp = row["options"]["temperature"]
        if episode_temp <= 0 or (temperature is not None and temperature != episode_temp):
            raise ValueError("The sampled training episodes must have one positive temperature")
        temperature = episode_temp
        with np.load(trace, allow_pickle=False) as data:
            reward = 4. * (data["stage"] != data["native_stages_after"]).astype(np.float32)
            reward -= 2.5 * data["native_deaths_delta"] + .09 * data["native_bombs_spent"]
            reward += .04 * np.diff(np.r_[0, data["native_points_after"]])
            reward[-1] += 24. if row["cleared"] else -3.
            # Keep consequences in view for several seconds on the two-frame decision clock.
            future = np.empty_like(reward)
            discounted = 0.
            for index in range(len(reward)-1, -1, -1):
                discounted = float(reward[index]) + .998 * discounted
                future[index] = discounted
            sample = np.flatnonzero(data["stochastic"])[::2]
            observations.append(data["features"][sample])
            actions.append(data["action"][sample].astype(np.int64))
            old_probs.append(data["log_prob"][sample])
            returns.append(future[sample])
        cases.append({"seed": row["seed"], "episode_sha256": sha256(receipt),
                      "trajectory_sha256": row["trajectory_sha256"], "sampled_rows": len(sample)})
    if not cases or not all(case["sampled_rows"] for case in cases):
        raise ValueError("No eligible stochastic episodes")
    tensors = tuple(torch.from_numpy(np.concatenate(values)) for values in (observations, actions, old_probs, returns))
    return tensors, float(temperature), cases


def fit(args):
    phi_sha = sha256(args.base)
    (x, actions, old, future), temperature, cases = load_samples(args.sampled, phi_sha)
    prepare_run(args, {"base_sha256": phi_sha, "training_episodes": cases, "temperature": temperature,
                      "target": "discounted native stage changes, deaths, Bomb use, point items, and final outcome",
                      "steps": args.steps, "learning_rate": args.lr})
    torch.manual_seed(61000)
    model = LunaticResidual(load_policy(args.base))
    with torch.inference_mode():
        error = 0.
        for features, selected, previous in zip(x.split(512), actions.split(512), old.split(512), strict=True):
            got = (model(features)[0] / temperature).log_softmax(-1).gather(1, selected[:, None]).squeeze(1)
            error = max(error, float((got - previous).abs().max()))
    if error >= 2e-4:
        raise RuntimeError(f"Frozen initial actor log probabilities differ by {error}")
    critic = torch.optim.AdamW([*model.context.parameters(), *model.value.parameters()], lr=.001)
    for _ in range(max(64, args.steps // 2)):
        at = torch.randint(len(x), (512,))
        value = model(x[at])[1]
        loss = F.smooth_l1_loss(value, future[at])
        critic.zero_grad(set_to_none=True)
        loss.backward()
        critic.step()
    with torch.no_grad():
        estimate = torch.cat([model(chunk)[1] for chunk in x.split(512)])
    advantage = future - estimate
    advantage = ((advantage - advantage.mean()) / advantage.std().clamp_min(.001)).clamp(-5., 5.)
    actor = torch.optim.AdamW(model.actor.parameters(), lr=args.lr)
    for _ in range(args.steps):
        at = torch.randint(len(x), (512,))
        logits, _ = model(x[at])
        log_prob = (logits / temperature).log_softmax(-1).gather(1, actions[at, None]).squeeze(1)
        ratio = (log_prob - old[at]).exp()
        loss = -torch.minimum(ratio * advantage[at], ratio.clamp(.85, 1.15) * advantage[at]).mean()
        model.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.actor.parameters(), .5)
        actor.step()
    size = float(model.actor.weight.detach().abs().max())
    if not np.isfinite(size) or size == 0:
        raise RuntimeError("The actor did not take a finite gradient update")
    selected = export_checked(model, args.out)
    with torch.inference_mode():
        changed = sum(int((model(chunk)[0].argmax(-1) != model.base(chunk)[0].argmax(-1)).sum())
                      for chunk in x.split(512))
    save_json(args.out / "results.json", {"rows": len(x), "actor_steps": args.steps,
        "initial_log_probability_error": error, "max_actor_parameter_change": size, "argmax_changes": changed,
        "checkpoint_sha256": selected, "last_loss": float(loss.detach()), "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})
    print("Lunatic actor update", args.steps, "steps", len(x), "states", changed, "changed greedy decisions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    initializer = sub.add_parser("bootstrap")
    updater = sub.add_parser("fit")
    for command in (initializer, updater):
        command.add_argument("--base", type=Path, required=True)
        command.add_argument("--out", type=Path, required=True)
    updater.add_argument("--sampled", type=Path, required=True)
    updater.add_argument("--steps", type=int, default=256)
    updater.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.command == "fit" and (args.steps < 1 or not np.isfinite(args.lr) or args.lr <= 0):
        parser.error("Steps and learning rate must be positive")
    (bootstrap if args.command == "bootstrap" else fit)(args)


if __name__ == "__main__":
    main()
