"""Explore learned movement corrections while retaining the verified Bomb network."""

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

from tools.rl.v904_logic_learning import Recipe, policy_rank, save_json, summarize
from tools.rl.v905_logic_continue import load_training, panel
from tools.rl.v907_rescue_training import export
from touhou_rl.training_arena.logic import sha256


class MovementPolicy(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.base = torch.jit.load(str(weights), map_location="cpu").eval()
        for parameter in self.base.parameters():
            parameter.requires_grad_(False)
        self.movement = nn.Sequential(nn.Linear(288, 64), nn.Tanh(), nn.Linear(64, 36))
        nn.init.zeros_(self.movement[-1].weight)
        nn.init.zeros_(self.movement[-1].bias)

    def forward(self, features):
        original, value = self.base(features)
        encoded = self.base.parent.encoder(features)
        delta = self.movement(torch.cat((features, encoded), dim=-1))
        joint = (original.unflatten(-1, (36, 2)) + delta.unsqueeze(-1)).flatten(-2)
        return joint, value


def fit(weights, folders, current_folders, output, round_number, updates):
    torch.manual_seed(91000 + round_number)
    x, y = load_training(folders)
    targets = y // 2
    current_rows = sum(json.loads((path / "episode.json").read_text())["decisions"] for path in current_folders)
    # Recent on-policy states are last; sampling also emphasizes nearby threats.
    threats = x[:, 20:140].reshape(-1, 20, 6)
    close = (threats[:, 0, :2].square().sum(1) < .25**2) & (threats[:, 0, 5] > .5) & (x[:, 8] > .5)
    sampling = torch.ones(len(x))
    sampling[close] = 4
    sampling[-current_rows:] *= 3
    model = MovementPolicy(weights)
    optimizer = torch.optim.AdamW(model.movement.parameters(), lr=.0005, weight_decay=.001)
    losses = []
    for _ in range(updates):
        index = torch.multinomial(sampling, 256, replacement=True)
        batch = x[index]
        with torch.no_grad():
            base_logits, _ = model.base(batch)
            encoded = model.base.parent.encoder(batch)
            base_moves = base_logits.reshape(-1, 36, 2).amax(-1)
        delta = model.movement(torch.cat((batch, encoded), dim=-1))
        logits = base_moves + delta
        imitation = F.cross_entropy(logits, targets[index])
        retention = F.kl_div(F.log_softmax(logits, dim=-1), F.softmax(base_moves, dim=-1), reduction="batchmean")
        loss = imitation + .2 * retention
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.movement.parameters(), 1.)
        optimizer.step()
        losses.append((float(imitation.detach()), float(retention.detach())))
    export(model, output)
    return {"rows": len(x), "current_rows": current_rows, "close_threat_rows": int(close.sum()),
            "updates": updates, "mean_imitation_loss": float(np.mean(losses, axis=0)[0]),
            "mean_retention_loss": float(np.mean(losses, axis=0)[1]), "checkpoint_sha256": sha256(output)}


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    torch.set_num_threads(1)
    parent = json.loads((args.parent / "results.json").read_text())
    corpus = json.loads((args.corpus / "results.json").read_text())
    initial = Path(parent["selected"])
    assert sha256(initial) == parent["selected_sha256"]
    recipe = Recipe(**parent["plan"]["teacher_recipe"])
    folders = [Path(path) for path in corpus["plan"]["training_folders"]]
    training = list(range(26600, 26600 + args.rounds * 8))
    development, holdout = list(range(26700, 26716)), list(range(26800, 26832))
    plan = {"parent": str(args.parent), "source": str(args.corpus), "initial": str(initial),
            "initial_sha256": sha256(initial), "training_roots": training,
            "training_folders": [str(path) for path in folders], "development": development,
            "holdout": holdout, "teacher_recipe": recipe.__dict__, "rounds": args.rounds,
            "updates": args.updates, "binary_sha256": sha256(args.binary),
            "architecture": "frozen verified Bomb controller plus a learned residual over 36 movement/shoot choices",
            "loss": "teacher movement/shoot CE + 0.2 KL to frozen movement/shoot scores",
            "sampling": "nearby threats x4; current on-policy states x3", "reset_gameplay_frame": 2}
    save_json(args.out / "plan.json", plan)
    best, rounds, choices, current = initial, [], {}, []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        choices[str(initial)] = panel(pool, args, "initial-development", development, recipe, initial)
        for number in range(args.rounds):
            seeds = training[number * 8:(number + 1) * 8]
            collected = panel(pool, args, f"collect-{number+1}", seeds, recipe, best)
            current.extend(Path(row["trajectory_folder"]) for row in collected)
            checkpoint = args.out / f"movement-{number+1}.ts"
            metrics = fit(initial, folders + current, current, checkpoint, number, args.updates)
            rows = panel(pool, args, f"candidate-{number+1}", development, recipe, checkpoint)
            choices[str(checkpoint)] = rows
            best = Path(max(choices, key=lambda path: policy_rank(choices[path])))
            rounds.append({"round": number+1, "collection": collected, "training": metrics,
                           "development": summarize(rows), "retained": str(best)})
            save_json(args.out / "progress.json", {"rounds": rounds})
            print("movement round", number+1, summarize(rows), "retained", best, flush=True)
        save_json(args.out / "selection.json", {"selected": str(best), "selected_sha256": sha256(best),
                                                "development": choices})
        final = {"initial": panel(pool, args, "holdout-initial", holdout, recipe, initial),
                 "selected": panel(pool, args, "holdout-selected", holdout, recipe, best)}
    save_json(args.out / "results.json", {"plan": plan, "rounds": rounds, "selected": str(best),
              "selected_sha256": sha256(best), "development": choices, "holdout": final,
              "summary": {key: summarize(rows) for key, rows in final.items()}})
    print("movement final", {key: summarize(rows) for key, rows in final.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "parent", "corpus", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=2)
    parser.add_argument("--updates", type=int, default=1400)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cap", type=int, default=24000)
    args = parser.parse_args()
    if not 1 <= args.rounds <= 4 or args.updates < 1 or not 1 <= args.workers <= 8:
        parser.error("use 1–4 rounds, positive updates and 1–8 workers")
    main(args)
