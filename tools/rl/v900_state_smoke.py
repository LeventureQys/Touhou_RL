"""Run the v9.0 state-only smoke test in the original training arena."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Event, Task, geometry_action  # noqa: E402
from touhou_rl.training_arena.scenarios import (  # noqa: E402
    HIGH, LOW, RADIUS, SCALE, TTL, VX, VY,
)

NEIGHBORS = 12
FEATURES = 2 + NEIGHBORS * 6
TRAIN_SEEDS = tuple(range(9000, 9016))
EVAL_SEEDS = tuple(range(9100, 9112))
SPAN = np.subtract(HIGH, LOW, dtype=np.float32)


def encode(arena: Arena) -> np.ndarray:
    """Read positions and velocities at the decision boundary."""
    bullets = arena.projectiles[arena.projectiles[:, TTL] > 0]
    delta = (bullets[:, :2] - arena.position) / SPAN
    order = np.argsort((delta * delta).sum(axis=1), kind="stable")[:NEIGHBORS]
    local = np.zeros((NEIGHBORS, 6), dtype=np.float32)
    local[:len(order), :2] = delta[order]
    local[:len(order), 2:4] = bullets[order, VX:VY + 1] / (4 * SCALE)
    local[:len(order), 4] = bullets[order, RADIUS] / SPAN[0]
    local[:len(order), 5] = 1
    position = (arena.position - LOW) / SPAN
    return np.concatenate((position, local.flatten())).astype(np.float32)


def run_episode(seed: int, family: str, policy, *, record: bool = False):
    arena = Arena(pixels=False)
    arena.reset(seed, Task("gate", difficulty=1, family=family))
    observations, actions = [], []
    counts = np.zeros(18, dtype=int)
    while not arena.done:
        action = policy(arena)
        if record:
            observations.append(encode(arena))
            actions.append(action)
        counts[action] += 1
        arena.step(action)
    return {
        "seed": seed,
        "frames": arena.frame,
        "outcome": arena.outcome.name.lower(),
        "action_counts": counts.tolist(),
    }, observations, actions


def fit(inputs: torch.Tensor, labels: torch.Tensor, *, seed: int, updates: int):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(FEATURES, 64), nn.ReLU(), nn.Linear(64, 64),
                          nn.ReLU(), nn.Linear(64, 18))
    optimizer = torch.optim.Adam(model.parameters(), lr=0.003)
    generator = torch.Generator().manual_seed(seed)

    @torch.no_grad()
    def metrics():
        logits = model(inputs)
        return {
            "loss": nn.functional.cross_entropy(logits, labels).item(),
            "top1": (logits.argmax(dim=-1) == labels).float().mean().item(),
        }

    before = metrics()
    for _ in range(updates):
        indices = torch.randint(len(labels), (min(128, len(labels)),), generator=generator)
        loss = nn.functional.cross_entropy(model(inputs[indices]), labels[indices])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return model.eval(), {"before": before, "after": metrics(), "rows": len(labels), "updates": updates}


def evaluate(model: nn.Module, seed: int):
    @torch.inference_mode()
    def learned(arena):
        return int(model(torch.from_numpy(encode(arena))).argmax().item())

    output = []
    for family in ("train", "holdout"):
        for name in ("random", "geometry", "mlp"):
            rows = []
            counts = np.zeros(18, dtype=int)
            for root in EVAL_SEEDS:
                rng = np.random.default_rng([seed, root])
                policy = {"random": lambda _: int(rng.integers(18)),
                          "geometry": geometry_action, "mlp": learned}[name]
                row, _, _ = run_episode(root, family, policy)
                counts += row.pop("action_counts")
                rows.append(row)
            output.append({
                "family": family, "policy": name, "episodes": len(rows),
                "successes": sum(r["outcome"] == Event.SUCCESS.name.lower() for r in rows),
                "mean_frames": float(np.mean([r["frames"] for r in rows])),
                "dominant_action": int(counts.argmax()),
                "dominant_share": float(counts.max() / counts.sum()), "rows": rows,
            })
    return output


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, choices=range(3), default=0,
                        help="model initialization and random-control seed")
    args = parser.parse_args(argv)
    torch.set_num_threads(1)
    observations, actions = [], []
    for seed in TRAIN_SEEDS:
        _, x, y = run_episode(seed, "train", geometry_action, record=True)
        observations.extend(x)
        actions.extend(y)
    inputs = torch.from_numpy(np.stack(observations))
    labels = torch.tensor(actions)
    probe = torch.randperm(len(labels), generator=torch.Generator().manual_seed(9000))[:64]
    _, wiring = fit(inputs[probe], labels[probe], seed=args.seed, updates=600)
    model, fit_metrics = fit(inputs, labels, seed=args.seed, updates=600)
    result = {
        "scope": "arena_state_only",
        "torch": torch.__version__,
        "task": "gate/1",
        "model_seed": args.seed,
        "train_seeds": TRAIN_SEEDS,
        "eval_seeds": EVAL_SEEDS,
        "tiny_fit": wiring,
        "tiny_fit_pass": wiring["after"]["top1"] >= 0.95,
        "full_fit": fit_metrics,
        "closed_loop": evaluate(model, args.seed),
    }
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
