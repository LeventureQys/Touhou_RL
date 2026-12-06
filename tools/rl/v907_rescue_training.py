"""Train an independent neural bomb head from native state corrections and fork labels."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import (
    Recipe, StatePolicy, episode, policy_rank, save_json, summarize,
)
from tools.rl.v905_logic_continue import correction_lineage, load_training
from touhou_rl.training_arena.logic import sha256


class RescuePolicy(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.parent = StatePolicy()
        self.parent.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
        for parameter in self.parent.parameters():
            parameter.requires_grad_(False)
        self.bomb = nn.Sequential(nn.Linear(148, 32), nn.Tanh(), nn.Linear(32, 2))

    def forward(self, features):
        encoded = self.parent.encoder(features)
        original = self.parent.actor(encoded)
        movement_shoot = original.unflatten(-1, (36, 2)).amax(-1)
        bomb = self.bomb(torch.cat((features[..., :20], encoded), dim=-1))
        joint = (movement_shoot.unsqueeze(-1) + bomb.unsqueeze(-2)).flatten(-2)
        return joint, self.parent.value(encoded).squeeze(-1)


def panel(pool, args, prefix, seeds, recipe, checkpoint):
    jobs = [(str(args.binary), str(args.game), str(args.out/f"{prefix}-{seed}"), seed,
             "student", str(checkpoint), recipe, 24000) for seed in seeds]
    return list(pool.map(episode, jobs))


def export(model, output):
    scripted = torch.jit.script(model.eval())
    with torch.inference_mode():
        for shape in ((160,), (8, 160)):
            test = torch.randn(shape)
            expected, _ = model(test)
            actual, _ = scripted(test)
            if not torch.allclose(actual, expected, atol=1e-6, rtol=1e-5):
                raise RuntimeError("exported policy differs from the training module")
    scripted.save(str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "parent", "foundation", "probes", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out/"runner_source.py")
    torch.set_num_threads(1)
    torch.manual_seed(907)
    report = json.loads((args.parent/"results.json").read_text())
    recipe = Recipe(**report["plan"]["teacher_recipe"])
    weights = Path(report["selected"])
    foundation = json.loads((args.foundation/"results.json").read_text())
    folders, lineage = correction_lineage(args.parent)
    folders.extend(path for path in args.foundation.glob("ppo-*-*") if path.is_dir())
    folders.extend(args.foundation/f"demonstration-{seed}" for seed in foundation["plan"]["train_seeds"])
    confirmed_x, confirmed_y = [], []
    verified_probe_seeds = []
    for path in sorted(args.probes.glob("labels-*.json")):
        labels = json.loads(path.read_text())
        seed = labels["seed"]
        verified_probe_seeds.append(seed)
        folder = args.probes/f"collect-{seed}"
        folders.append(folder)
        with np.load(folder/"trajectory.npz", allow_pickle=False) as source:
            for row in labels["states"]:
                if row["immediate_saved"]:
                    confirmed_x.append(source["features"][row["row"]].copy())
                    confirmed_y.append(1)
    x, y = load_training(sorted(set(folders)))
    targets = y % 2
    rescue = torch.where((x[:, 10] > .5) & (targets == 1))[0]
    background = torch.where(x[:, 10] <= .5)[0]
    if not len(rescue) or not confirmed_x:
        raise RuntimeError("no verified rescue examples available")
    positive_x = torch.from_numpy(np.stack(confirmed_x)).float()
    positive_y = torch.tensor(confirmed_y)
    development = list(range(26100, 26108))
    holdout = list(range(26200, 26232))
    plan = {"parent": str(args.parent), "parent_sha256": sha256(weights),
            "binary_sha256": sha256(args.binary), "verified_probe_seeds": verified_probe_seeds,
            "training_folders": [str(folder) for folder in sorted(set(folders))],
            "source_rows": len(x), "native_confirmed_positive_states": len(positive_x),
            "development": development, "holdout": holdout,
            "architecture": "frozen parent movement/shoot scores plus a learned two-way Bomb head",
            "bomb_inputs": "20 common native features plus the frozen 128-dimensional state encoder",
            "actions": 72, "reset_gameplay_frame": 2}
    save_json(args.out/"plan.json", plan)
    model = RescuePolicy(weights)
    optimizer = torch.optim.AdamW(model.bomb.parameters(), lr=.0007, weight_decay=.001)
    started = time.perf_counter()
    choices = {}
    losses = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        initial_dev = panel(pool, args, "initial-dev", development, recipe, weights)
        for update in range(1, 3001):
            rescued = rescue[torch.randint(len(rescue), (64,))]
            ordinary = background[torch.randint(len(background), (128,))]
            verified = torch.randint(len(positive_x), (64,))
            selected = torch.cat((rescued, ordinary))
            batch = torch.cat((x[selected], positive_x[verified]))
            target = torch.cat((targets[selected], positive_y[verified]))
            with torch.no_grad():
                encoded = model.parent.encoder(batch)
            logits = model.bomb(torch.cat((batch[:, :20], encoded), dim=1))
            loss = F.cross_entropy(logits, target)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
            if update in (1000, 2000, 3000):
                checkpoint = args.out/f"rescue-{update}.ts"
                export(model, checkpoint)
                choices[str(checkpoint)] = panel(pool, args, f"dev-{update}", development, recipe, checkpoint)
                save_json(args.out/"progress.json", {"updates": update, "mean_loss": float(np.mean(losses[-1000:])),
                          "development": {key: summarize(rows) for key, rows in choices.items()}})
                print("rescue head", update, {key: summarize(rows) for key, rows in choices.items()}, flush=True)
        candidates = {str(weights): initial_dev, **choices}
        selected = max(candidates, key=lambda path: policy_rank(candidates[path]))
        save_json(args.out/"selection.json", {"selected": selected, "selected_sha256": sha256(selected),
                  "development": candidates})
        final = {"initial": panel(pool, args, "holdout-initial", holdout, recipe, weights),
                 "selected": panel(pool, args, "holdout-selected", holdout, recipe, Path(selected))}
    save_json(args.out/"results.json", {"plan": plan, "selected": selected,
              "selected_sha256": sha256(selected), "holdout": final,
              "summary": {key: summarize(rows) for key, rows in final.items()},
              "development": candidates, "seconds": time.perf_counter()-started})
    print("rescue final", {key: summarize(rows) for key, rows in final.items()}, flush=True)


if __name__ == "__main__":
    main()
