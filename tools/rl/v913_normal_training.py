"""Train and select one Normal campaign network using on-policy corrections."""

import argparse
from concurrent.futures import ProcessPoolExecutor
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

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v907_rescue_training import export
from tools.rl.v912_normal_campaign import FULL_FEATURES, episode, summary
from touhou_rl.training_arena.logic import sha256


class CampaignPolicy(nn.Module):
    input_features: int

    def __init__(self, foundation):
        super().__init__()
        self.input_features = FULL_FEATURES
        self.foundation = torch.jit.load(str(foundation), map_location="cpu").eval()
        for parameter in self.foundation.parameters():
            parameter.requires_grad_(False)
        self.encoder = nn.Sequential(nn.Linear(FULL_FEATURES, 256), nn.Tanh(), nn.Linear(256, 192), nn.Tanh())
        self.actor = nn.Linear(192, 72)
        self.value = nn.Linear(192, 1)
        nn.init.zeros_(self.actor.weight)
        nn.init.zeros_(self.actor.bias)

    def forward(self, features):
        base, _ = self.foundation(features[..., :160])
        encoded = self.encoder(features)
        # The validated first-stage neural branch is retained exactly.
        gate = 1-features[..., 160:161]
        logits = base + gate*self.actor(encoded)
        return logits, self.value(encoded).squeeze(-1)


def export_policy(model, output):
    scripted = torch.jit.script(model.eval())
    with torch.inference_mode():
        for shape in ((FULL_FEATURES,), (8, FULL_FEATURES)):
            test = torch.randn(shape)
            assert torch.allclose(model(test)[0], scripted(test)[0], atol=1e-6, rtol=1e-5)
    scripted.save(str(output))


def load_rows(folders):
    x, y = [], []
    for folder in folders:
        record = json.loads((folder / "episode.json").read_text())
        assert sha256(folder / "trajectory.npz") == record["trajectory_sha256"]
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            keep = data["stage"] != 0
            assert data["features"].shape[1] == FULL_FEATURES
            x.append(data["features"][keep].astype(np.float32))
            y.append(data["teacher"][keep].astype(np.int64))
    return torch.from_numpy(np.concatenate(x)), torch.from_numpy(np.concatenate(y))


def fit(foundation, folders, output, parent, updates, number):
    torch.manual_seed(91300+number)
    model = CampaignPolicy(foundation)
    if parent:
        loaded = torch.jit.load(str(parent), map_location="cpu")
        model.load_state_dict(loaded.state_dict())
    x, y = load_rows(folders)
    stages = x[:, 160:169].argmax(1)
    frequency = torch.bincount(stages, minlength=9).float().clamp_min(1)
    probability = 1/frequency[stages]
    probability[x[:, 10] > .5] *= 6
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad],
                                 lr=.0007 if parent is None else .0003, weight_decay=.001)
    losses = []
    for _ in range(updates):
        selected = torch.multinomial(probability, 384, replacement=True)
        logits, _ = model(x[selected])
        shaped = logits.reshape(-1, 18, 2, 2)
        bomb = torch.logsumexp(shaped, dim=(1, 2))
        shoot = torch.logsumexp(shaped, dim=(1, 3))
        loss = F.cross_entropy(logits, y[selected]) + .7*F.cross_entropy(
            bomb, y[selected] % 2, weight=torch.tensor([1., 8.])) + .2*F.cross_entropy(shoot, y[selected] % 4 // 2)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([parameter for parameter in model.parameters() if parameter.requires_grad], 1.)
        optimizer.step()
        losses.append(float(loss.detach()))
    export_policy(model, output)
    return {"rows": len(x), "stage_counts": torch.bincount(stages, minlength=9).tolist(),
            "updates": updates, "mean_loss": float(np.mean(losses[-500:])), "sha256": sha256(output)}


def panel(pool, args, prefix, seeds, recipe, checkpoint):
    jobs = [(str(args.binary), str(args.game), str(args.out / f"{prefix}-{seed}"), seed,
             str(checkpoint), "student", recipe, args.cap, 0) for seed in seeds]
    return list(pool.map(episode, jobs))


def rank(rows):
    return (sum(row["normal_cleared"] for row in rows),
            sum(len(row["visited_stages"]) for row in rows),
            -sum(row["deaths"] for row in rows), sum(row["return"] for row in rows))


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    shutil.copy2(Path(__file__).with_name("v912_normal_campaign.py"), args.out / "campaign_source.py")
    torch.set_num_threads(1)
    demonstrations = sorted(path.parent for path in args.demonstrations.glob("campaign-*/episode.json"))
    if len(demonstrations) < 4:
        raise ValueError("at least four completed campaign demonstrations required")
    recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.)
    development = list(range(27200, 27204))
    holdout = list(range(27300, 27308))
    training = list(range(27400, 27400+args.rounds*4))
    plan = {"goal": "continuous full Normal clear, no continues", "foundation": str(args.foundation),
            "foundation_sha256": sha256(args.foundation), "binary": str(args.binary),
            "binary_sha256": sha256(args.binary), "teacher_recipe": recipe.__dict__,
            "demonstrations": [str(path) for path in demonstrations], "development": development,
            "holdout": holdout, "training_roots": training, "rounds": args.rounds,
            "input_features": FULL_FEATURES, "bc_updates": args.bc_updates, "dagger_updates": args.updates,
            "observation": "native state, stage, clock, approaching bullets, laser geometry and collision bodies",
            "selection": "full clears, stages reached, fewer deaths, return"}
    save_json(args.out / "plan.json", plan)
    started = time.perf_counter()
    collected, rounds = [], []
    candidate = args.out / "imitation.ts"
    metrics = fit(args.foundation, demonstrations, candidate, None, args.bc_updates, 0)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        initial_dev = panel(pool, args, "initial-dev", development, recipe, args.foundation)
        best_rows = panel(pool, args, "imitation-dev", development, recipe, candidate)
        best = candidate if rank(best_rows) > rank(initial_dev) else args.foundation
        if best == args.foundation:
            best_rows = initial_dev
        rounds.append({"round": 0, "fit": metrics, "development": summary(best_rows), "selected": str(best)})
        save_json(args.out / "progress.json", {"rounds": rounds})
        print("Normal initial training", rounds[-1], flush=True)
        latest_trainable = candidate
        for number in range(1, args.rounds+1):
            seeds = training[(number-1)*4:number*4]
            rows = panel(pool, args, f"collect-{number}", seeds, recipe, best)
            collected.extend(args.out / f"collect-{number}-{seed}" for seed in seeds)
            candidate = args.out / f"dagger-{number}.ts"
            metrics = fit(args.foundation, demonstrations+collected, candidate, latest_trainable, args.updates, number)
            latest_trainable = candidate
            check = panel(pool, args, f"dev-{number}", development, recipe, candidate)
            if rank(check) > rank(best_rows):
                best, best_rows = candidate, check
            rounds.append({"round": number, "fit": metrics, "collection": summary(rows),
                           "candidate_development": summary(check), "selected": str(best), "best_development": summary(best_rows)})
            save_json(args.out / "progress.json", {"rounds": rounds})
            print("Normal correction", rounds[-1], flush=True)
        save_json(args.out / "selection.json", {"selected": str(best), "selected_sha256": sha256(best),
                                                "development": best_rows})
        final = panel(pool, args, "holdout", holdout, recipe, best)
    result = {"plan": plan, "rounds": rounds, "selected": str(best), "selected_sha256": sha256(best),
              "holdout": final, "summary": summary(final), "seconds": time.perf_counter()-started}
    save_json(args.out / "results.json", result)
    print("Normal final", result["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "foundation", "demonstrations", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--bc-updates", type=int, default=5000)
    parser.add_argument("--updates", type=int, default=2400)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cap", type=int, default=180000)
    main(parser.parse_args())
