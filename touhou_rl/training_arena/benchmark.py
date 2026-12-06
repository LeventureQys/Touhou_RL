"""Measure arena stepping and a complete pixel actor–critic update loop."""

from __future__ import annotations

import time

import torch
from torch import nn
from torch.nn import functional as F

from .scenarios import TASKS, Event, HISTORY, PLAY_HEIGHT, PLAY_WIDTH, STACK, Task
from .tensor import TensorArena, TensorObservation


class PixelActorCritic(nn.Module):
    """Compact benchmark policy. Inputs are the renderer and executed history."""

    def __init__(self):
        super().__init__()
        inputs = STACK * (PLAY_HEIGHT // 4) * (PLAY_WIDTH // 4) + 3 + HISTORY * 19
        self.encoder = nn.Sequential(nn.Linear(inputs, 64), nn.ReLU())
        self.policy = nn.Linear(64, 18)
        self.value = nn.Linear(64, 1)

    def forward(self, obs: TensorObservation):
        play = F.avg_pool2d(obs.play.float(), 4).flatten(1) / 255
        hud = obs.hud.float().reshape(-1, 3, 2, PLAY_WIDTH).mean(dim=(2, 3)) / 255
        history = F.one_hot(obs.act_hist.long() + 1, num_classes=19).flatten(1).float()
        hidden = self.encoder(torch.cat((play, hud, history), dim=1))
        return self.policy(hidden), self.value(hidden).squeeze(1)


def run_benchmark(*, batch: int, steps: int, rounds: int, device: str, phase: str, seed: int):
    """Use fresh seeds each round and count active decisions separately from dispatches."""
    if min(batch, steps, rounds) < 1 or phase not in ("step", "train"):
        raise ValueError("batch, steps and rounds must be positive, phase must be step or train")
    device = torch.device(device)
    torch.manual_seed(seed)
    arena = TensorArena(device=device, pixels=phase == "train")
    model = PixelActorCritic().to(device) if phase == "train" else None
    optimizer = torch.optim.Adam(model.parameters(), lr=3e-4) if model is not None else None
    tasks = [Task(TASKS[lane % len(TASKS)], 1 + lane % 3) for lane in range(batch)]
    fixed_actions = torch.randint(0, 18, (steps, batch), device=device)

    def synchronize():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def round_once(seeds):
        started = time.perf_counter()
        obs = arena.reset(seeds, tasks)
        synchronize()
        setup_s = time.perf_counter() - started
        decisions = torch.zeros((), dtype=torch.int64, device=device)
        last_loss = None
        dispatches = 0
        started = time.perf_counter()
        for actions in fixed_actions:
            active = ~arena.done
            if model is not None and not active.any():
                break
            dispatches += batch
            decisions += active.sum()
            if model is None:
                arena.step(actions)
                continue
            logits, value = model(obs)
            policy = torch.distributions.Categorical(logits=logits, validate_args=False)
            choice = policy.sample()
            transition = arena.step(choice)
            obs = transition.observation
            with torch.no_grad():
                _, next_value = model(obs)
                target = transition.reward + .99 * next_value * ~transition.terminated
            advantage = target - value
            terms = -policy.log_prob(choice) * advantage.detach() + .5 * advantage.square()
            terms -= .01 * policy.entropy()
            last_loss = (terms * active).sum() / active.sum().clamp_min(1)
            optimizer.zero_grad(set_to_none=True)
            last_loss.backward()
            optimizer.step()
        synchronize()
        loop_s = time.perf_counter() - started
        return {
            "reset_s": setup_s,
            "loop_s": loop_s,
            "active_decisions": decisions.item(),
            "dispatched_decisions": dispatches,
            "game_frames": arena.frame.sum().item(),
            "completed": arena.done.sum().item(),
            "successes": (arena.outcome == int(Event.SUCCESS)).sum().item(),
            "last_loss": None if last_loss is None else last_loss.item(),
        }

    # Load kernels and allocator state before taking the measured reset and loop times.
    arena.reset(range(seed, seed + batch), tasks)
    actions = fixed_actions[0]
    if model is not None:
        with torch.no_grad():
            model(arena.observe())
    arena.step(actions)
    synchronize()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    measurements = [
        round_once(range(seed + i * batch, seed + (i + 1) * batch))
        for i in range(rounds)
    ]
    total_s = sum(row["reset_s"] + row["loop_s"] for row in measurements)
    active = sum(row["active_decisions"] for row in measurements)
    loop_s = sum(row["loop_s"] for row in measurements)
    return {
        "device": str(device),
        "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
        "torch": torch.__version__,
        "phase": phase,
        "batch": batch,
        "steps_per_round": steps,
        "dispatched_decisions": sum(row["dispatched_decisions"] for row in measurements),
        "active_decisions": active,
        "reset_inclusive_active_decisions_per_s": active / total_s,
        "loop_active_decisions_per_s": active / loop_s,
        "peak_allocated_bytes": (torch.cuda.max_memory_allocated(device)
                                 if device.type == "cuda" else None),
        "measurements": measurements,
    }
