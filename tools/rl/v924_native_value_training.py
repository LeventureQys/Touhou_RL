"""Train an action-conditioned native danger residual; no forks during inference."""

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

from tools.rl.v904_logic_learning import Recipe, VELOCITY, save_json
from tools.rl.v912_normal_campaign import episode, summary
from touhou_rl.training_arena.logic import sha256


class NativeValuePolicy(nn.Module):
    input_features: int

    def __init__(self, foundation):
        super().__init__()
        self.input_features = 394
        self.base = torch.jit.load(str(foundation), map_location="cpu").eval()
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.context = nn.Sequential(nn.Linear(339, 96), nn.Tanh())
        self.danger = nn.Sequential(nn.Linear(102, 64), nn.Tanh(), nn.Linear(64, 1))
        self.register_buffer("kinematics", torch.from_numpy(np.column_stack((VELOCITY/4, np.array([0.]*9+[1.]*9))).astype(np.float32)))

    def predictions(self, features):
        candidates = features[..., 339:393].unflatten(-1, (18, 3))
        context = self.context(features[..., :339]).unsqueeze(-2) + torch.zeros_like(candidates[..., :1])
        direction = self.kinematics + torch.zeros_like(candidates)
        return self.danger(torch.cat((context, candidates, direction), dim=-1)).squeeze(-1)

    def forward(self, features):
        original, value = self.base(features)
        danger = self.predictions(features).sigmoid()
        gate = features[..., 163:168].sum(-1, keepdim=True) * features[..., 8:9]
        penalty = 32*torch.relu(danger-.5)*gate
        logits = (original.unflatten(-1, (18, 4))-penalty.unsqueeze(-1)).flatten(-2)
        return logits, value


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    torch.set_num_threads(1)
    torch.manual_seed(924)
    report = json.loads((args.labels / "results.json").read_text())
    parts, labels, train_seeds, dataset_hashes = [], [], [], []
    for record in report["reports"]:
        train_seeds.append(record["seed"])
        source = Path(record["source"]) / "trajectory.npz"
        assert sha256(source) == record["source_trajectory_sha256"]
        dataset_hashes.append({"path": str(source), "sha256": sha256(source)})
        with np.load(source, allow_pickle=False) as data:
            for row in record["states"]:
                parts.append(data["features"][row["row"]].astype(np.float32))
                labels.append([int(outcome["danger"] >= .5) for outcome in row["outcomes"]])
    x, y = torch.from_numpy(np.stack(parts)), torch.tensor(labels).float()
    model = NativeValuePolicy(args.foundation)
    optimizer = torch.optim.AdamW(list(model.context.parameters())+list(model.danger.parameters()), lr=.001, weight_decay=.003)
    for _ in range(args.updates):
        index = torch.randint(len(x), (32,))
        logits = model.predictions(x[index])
        loss = F.binary_cross_entropy_with_logits(logits, y[index])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        predicted = model.predictions(x).sigmoid()
        metrics = {"states": len(x), "candidate_outcomes": int(y.numel()), "dangerous": int(y.sum()),
                   "training_accuracy": float(((predicted>.5)==y.bool()).float().mean()),
                   "training_brier": float(((predicted-y)**2).mean()), "updates": args.updates}
    output = args.out / "native-value.ts"
    scripted = torch.jit.script(model.eval())
    with torch.no_grad():
        assert torch.allclose(scripted(x[:8])[0], model(x[:8])[0], atol=1e-5)
        assert torch.allclose(scripted(x[0])[0], model(x[0])[0], atol=1e-5)
    scripted.save(str(output))
    recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)
    training = json.loads((args.foundation.parent / "training.json").read_text())["plan"]["sources"]
    plan = {"sources": [*training, *[{"seed": seed} for seed in train_seeds]],
            "native_labels": str(args.labels), "native_label_result_sha256": sha256(args.labels / "results.json"),
            "training_trajectories": dataset_hashes, "teacher_recipe": recipe.__dict__,
            "foundation": str(args.foundation), "foundation_sha256": sha256(args.foundation),
            "binary_sha256": sha256(args.binary), "validation": args.seeds, "decision_frames": 2,
            "inference": "neural danger residual over current-state geometric observations; no branches or teacher overrides"}
    save_json(args.out / "training.json", {"plan": plan, "metrics": metrics})
    print("native value training", metrics, flush=True)
    jobs = [(str(args.binary), str(args.game), str(args.out / f"campaign-{seed}"), seed, str(output),
             "student", recipe, 180000, 0, 2, True) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(episode, jobs))
    save_json(args.out / "results.json", {"plan": plan, "selected": str(output), "selected_sha256": sha256(output),
              "episodes": rows, "summary": summary(rows), "metrics": metrics})
    print("native value campaigns", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "foundation", "labels", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(28300, 28304)))
    parser.add_argument("--updates", type=int, default=4000)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
