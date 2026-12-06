"""Optimize proactive resource use through actual whole Normal campaigns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import episode, summary
from tools.rl.v913_normal_training import rank
from touhou_rl.training_arena.logic import sha256


class ResourcePolicy(nn.Module):
    input_features: int

    def __init__(self, foundation, value):
        super().__init__()
        self.input_features = 394
        self.base = torch.jit.load(str(foundation), map_location="cpu").eval()
        self.resource_value = nn.Parameter(torch.tensor(float(value)))
        self.register_buffer("bomb_switch", torch.tensor([0., 1.]))

    def forward(self, features):
        original, predicted_value = self.base(features)
        available = ((features[..., 3] > 0) & (features[..., 8] > .5) & (features[..., 393] == 0)).to(features.dtype)
        bias = available.unsqueeze(-1)*self.resource_value*self.bomb_switch
        logits = (original.unflatten(-1, (36, 2)) + bias.unsqueeze(-2)).flatten(-2)
        return logits, predicted_value


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    torch.set_num_threads(1)
    source = json.loads((args.foundation.parent / "training.json").read_text())
    recipe = Recipe(**source["plan"]["teacher_recipe"])
    values = [4., 8., 12., 16.]
    paths = []
    for number, value in enumerate(values):
        path = args.out / f"candidate-{number}.ts"
        torch.jit.script(ResourcePolicy(args.foundation, value).eval()).save(str(path))
        paths.append(path)
    plan = {"sources": source["plan"]["sources"], "teacher_recipe": recipe.__dict__,
            "foundation": str(args.foundation), "foundation_sha256": sha256(args.foundation),
            "binary_sha256": sha256(args.binary), "development": [28900,28901], "validation": list(range(29000,29004)),
            "resource_values": values, "decision_frames": 2,
            "availability_feature": "positive stock, native ALIVE state and expired recorded attempt cooldown",
            "algorithm": "population parameter optimization by native full clears, progress, deaths and return"}
    save_json(args.out / "plan.json", plan)
    jobs = [(str(args.binary), str(args.game), str(args.out / f"dev-{number}-{seed}"), seed, str(path),
             "student", recipe, 180000, 0, 2, True) for number,path in enumerate(paths) for seed in plan["development"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = list(pool.map(episode, jobs))
        panels = {str(number): outputs[number*2:(number+1)*2] for number in range(len(paths))}
        chosen = int(max(panels, key=lambda key: rank(panels[key])))
        selected = paths[chosen]
        save_json(args.out / "selection.json", {"selected": str(selected), "selected_sha256": sha256(selected),
                  "resource_value": values[chosen], "development": panels})
        print("resource selection", values[chosen], {key:summary(rows) for key,rows in panels.items()}, flush=True)
        jobs = [(str(args.binary), str(args.game), str(args.out / f"campaign-{seed}"), seed, str(selected),
                 "student", recipe, 180000, 0, 2, True) for seed in plan["validation"]]
        rows = list(pool.map(episode, jobs))
    save_json(args.out / "results.json", {"plan": plan, "selected": str(selected), "selected_sha256": sha256(selected),
              "development": panels, "episodes": rows, "summary": summary(rows)})
    print("resource final", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "foundation", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
