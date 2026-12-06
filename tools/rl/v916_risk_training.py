"""Fit a neural risk scorer and Bomb classifier from native campaign demonstrations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import episode, summary
from tools.rl.v915_normal_risk import RISK_FEATURES
from touhou_rl.training_arena.logic import sha256


class RiskPolicy(nn.Module):
    input_features: int

    def __init__(self):
        super().__init__()
        self.input_features = RISK_FEATURES
        self.motion = nn.Linear(3, 1, bias=False)
        self.shoot = nn.Linear(2, 2)
        self.bomb = nn.Sequential(nn.Linear(8, 32), nn.Tanh(), nn.Linear(32, 2))
        self.value = nn.Linear(20, 1)

    def forward(self, features):
        candidates = features[..., 339:393].unflatten(-1, (18, 3))
        movement = self.motion(candidates).squeeze(-1)
        best = movement.argmax(-1, keepdim=True)
        safe = candidates[..., 0].gather(-1, best)
        # These are observations of predicted clearance, stock and previous cooldown.
        # The final Bomb decision is the learned classifier output.
        inputs = torch.cat((features[..., 3:4], features[..., 8:12], features[..., 393:394], safe,
                            candidates[..., 0].amin(-1, keepdim=True)), dim=-1)
        bomb = self.bomb(inputs)
        shoot = self.shoot(features[..., 16:18])
        joint = (movement.unsqueeze(-1).unsqueeze(-1) + shoot.unsqueeze(-2).unsqueeze(-1)
                 + bomb.unsqueeze(-2).unsqueeze(-2)).flatten(-3)
        return joint, self.value(features[..., :20]).squeeze(-1)


def train(args):
    args.out.mkdir(parents=True, exist_ok=False)
    for filename in ("v916_risk_training.py", "v915_normal_risk.py", "v912_normal_campaign.py"):
        shutil.copy2(Path(__file__).with_name(filename), args.out / filename)
    torch.set_num_threads(1)
    torch.manual_seed(916)
    parts, targets, utilities, sources = [], [], [], []
    for root in args.sources:
        for path in sorted(root.glob("campaign-*/episode.json")):
            record = json.loads(path.read_text())
            source = path.with_name("trajectory.npz")
            assert sha256(source) == record["trajectory_sha256"]
            with np.load(source, allow_pickle=False) as data:
                assert data["features"].shape[1] == RISK_FEATURES
                parts.append(data["features"].astype(np.float32))
                targets.append(data["teacher"].astype(np.int64))
                utilities.append(data["teacher_movement_value"].astype(np.float32))
            sources.append({"folder": str(path.parent), "seed": record["seed"], "trajectory_sha256": sha256(source)})
    x, y, q = torch.from_numpy(np.concatenate(parts)), torch.from_numpy(np.concatenate(targets)), torch.from_numpy(np.concatenate(utilities))
    model = RiskPolicy()
    action_features = x[:, 339:393].reshape(-1, 18, 3)
    # Exact supervised least squares is the optimizer for the shared linear
    # action-value head. Its targets are geometric teacher values, not returns.
    coefficients = torch.linalg.lstsq(action_features.reshape(-1, 3).double(), q.reshape(-1, 1).double()).solution.float()
    with torch.no_grad():
        model.motion.weight.copy_(coefficients.T)
    for parameter in model.motion.parameters():
        parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(list(model.bomb.parameters())+list(model.shoot.parameters()), lr=.001, weight_decay=.0001)
    positive = torch.where(y % 2 == 1)[0]
    ordinary = torch.where(y % 2 == 0)[0]
    if not len(positive):
        raise RuntimeError("no native Bomb examples")
    losses = []
    for _ in range(args.updates):
        selected = torch.cat((positive[torch.randint(len(positive), (128,))], ordinary[torch.randint(len(ordinary), (256,))]))
        logits, _ = model(x[selected])
        shaped = logits.reshape(-1, 18, 2, 2)
        bomb = torch.logsumexp(shaped, dim=(1, 2))
        shoot = torch.logsumexp(shaped, dim=(1, 3))
        loss = F.cross_entropy(bomb, y[selected] % 2) + F.cross_entropy(shoot, y[selected] % 4 // 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    with torch.inference_mode():
        outputs = torch.cat([model(batch)[0] for batch in x.split(512)])
        predicted = outputs.argmax(-1)
        metrics = {"rows": len(x), "native_bomb_positive": len(positive), "updates": args.updates,
                   "motion_coefficients": coefficients.flatten().tolist(),
                   "geometric_value_rmse": float(((model.motion(action_features).squeeze(-1)-q)**2).mean().sqrt()),
                   "movement_agreement": float((predicted//4 == y//4).float().mean()),
                   "shoot_agreement": float((predicted%4//2 == y%4//2).float().mean()),
                   "bomb_agreement": float((predicted%2 == y%2).float().mean()),
                   "positive_bomb_recall": float((predicted[positive]%2 == 1).float().mean()),
                   "mean_loss": float(np.mean(losses[-500:]))}
    output = args.out / "risk-policy.ts"
    scripted = torch.jit.script(model.eval())
    with torch.inference_mode():
        assert torch.allclose(scripted(x[:8])[0], model(x[:8])[0], atol=1e-5)
        assert torch.allclose(scripted(x[0])[0], model(x[0])[0], atol=1e-5)
    scripted.save(str(output))
    plan = {"sources": sources, "teacher_recipe": Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.).__dict__,
            "features": RISK_FEATURES, "binary_sha256": sha256(args.binary), "checkpoint_sha256": sha256(output),
            "algorithm": "supervised geometric value least squares; native Bomb/shoot classification",
            "validation": args.seeds, "decision_frames": args.decision_frames}
    save_json(args.out / "training.json", {"plan": plan, "metrics": metrics})
    print("risk training", metrics, flush=True)
    recipe = Recipe(**plan["teacher_recipe"])
    jobs = [(str(args.binary), str(args.game), str(args.out / f"campaign-{seed}"), seed, str(output),
             "student", recipe, 180000, 0, args.decision_frames, True) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(episode, jobs))
    save_json(args.out / "results.json", {"plan": plan, "selected": str(output), "selected_sha256": sha256(output),
              "episodes": rows, "summary": summary(rows), "metrics": metrics})
    print("risk campaign", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(27600, 27604)))
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--decision-frames", type=int, choices=(2, 4), default=2)
    parser.add_argument("--workers", type=int, default=4)
    train(parser.parse_args())
