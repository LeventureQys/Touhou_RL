"""Fit a route preference on independently replayed R28 endings."""

import argparse
from pathlib import Path
import shutil

import numpy as np
import torch
from torch import nn

from tools.rl.v1508_early_stage_paired_endings import forced_schedule
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256
from touhou_rl.v400.teacher.motion import MOVES


class RouteRanker(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("mean", x.mean(0))
        self.register_buffer("scale", x.std(0, unbiased=False).clamp_min(.05))
        self.network = nn.Sequential(nn.Linear(x.shape[1], 24), nn.SiLU(), nn.Linear(24, 1))
        self.margin = .15

    def forward(self, x):
        return self.network(((x - self.mean) / self.scale).clamp(-6., 6.)).squeeze(-1)


def encode(x, forced, base_action):
    phase = x[394:490].reshape(4, 24)[0]
    context = [*x[:6], phase[5], phase[6], phase[7], phase[8], len(forced) / 16, float(not forced)]
    sequence = forced or (base_action,)
    for action in (sequence[0], sequence[-1]):
        movement = action // 4
        context.extend((*MOVES[movement % 9], movement // 9,
                        *x[339 + 3 * movement:342 + 3 * movement],
                        *x[522 + 3 * movement:525 + 3 * movement]))
    context.append(sum(a == sequence[0] for a in forced) / 16)
    return np.asarray(context, dtype=np.float32)


def load_origins(folders, panel):
    cases = {}
    for folder in folders:
        plan, proof = read(folder / "plan.json"), read(folder / "verification.json")
        assert plan["training_only"] and proof["training_only"] and plan["registered_final_panels"] == panel
        assert proof["actual_native_full_replays"] == sum(len(row["arms"]) for row in proof["rows"])
        for row in proof["rows"]:
            key = row["seed"], row["source_index"]
            assert key not in cases
            examples = []
            for arm in row["arms"]:
                assert arm["native_full576_replayed"] and arm["full_final_state_status_equal"]
                arm_dir = Path(arm["source"])
                episode = arm_dir / "episode.json"
                assert sha256(episode) == arm["episode_sha256"]
                record = read(episode)
                archive = arm_dir / "trajectory.npz"
                assert sha256(archive) == record["trajectory_sha256"]
                with np.load(archive, allow_pickle=False) as q:
                    x = q["features"][0]
                    base = int(q["reference_action"][0])
                schedule = forced_schedule(record.get("forced_segments", record["forced_action"]))
                examples.append((arm["arm"], encode(x, schedule, base), int(arm["normal_cleared"])))
            assert examples[0][0] == "Phi" and examples[0][2] == row["Phi_clear"]
            cases[key] = examples
    return cases


def fit(x, y, weights, keys, steps):
    torch.manual_seed(2804)
    model = RouteRanker(x)
    optim = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.08)
    groups = {}
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    winners, losers, importance = [], [], []
    for ids in groups.values():
        positives = [i for i in ids if y[i] == 1]
        negatives = [i for i in ids if y[i] == 0]
        for a in positives:
            for b in negatives:
                winners.append(a)
                losers.append(b)
                importance.append(float(weights[a]) * len(ids) / (len(positives) * len(negatives)))
    pair_weight = torch.tensor(importance)
    for _ in range(steps):
        logits = model(x)
        loss = (nn.functional.binary_cross_entropy_with_logits(logits, y, reduction="none") * weights).mean()
        if winners:
            rank_loss = nn.functional.softplus(logits[losers] - logits[winners])
            loss += (rank_loss * pair_weight).sum() / pair_weight.sum()
        optim.zero_grad()
        loss.backward()
        optim.step()
    assert all(int(v["step"]) == steps for v in optim.state.values())
    return model.eval()


def main(args):
    torch.set_num_threads(1)
    panel = registry()
    cases = load_origins(args.paired, panel)
    roots = sorted({seed for seed, _ in cases})
    assert len(roots) >= 4
    keys, features, labels, weights = [], [], [], []
    for key, examples in cases.items():
        count = sum(other[0] == key[0] for other in cases)
        for _, x, y in examples:
            keys.append(key)
            features.append(x)
            labels.append(y)
            weights.append(1. / (count * len(examples)))
    x = torch.from_numpy(np.stack(features))
    y = torch.tensor(labels, dtype=torch.float32)
    w = torch.tensor(weights, dtype=torch.float32)
    w /= w.mean()
    seeds = np.array(keys)[:, 0]
    prediction = np.empty(len(keys), np.float32)
    for seed in roots:
        hold = seeds == seed
        model = fit(x[~hold], y[~hold], w[~hold], [key for key, keep in zip(keys, ~hold) if keep], args.steps)
        with torch.inference_mode():
            prediction[hold] = model(x[hold]).sigmoid().numpy()
    model = fit(x, y, w, keys, args.steps)
    args.out.mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    checkpoint = args.out / "route.ts"
    torch.jit.script(model).save(str(checkpoint))
    loaded = torch.jit.load(str(checkpoint)).eval()
    with torch.inference_mode():
        assert torch.equal(model(x), loaded(x))
    held = []
    cursor = 0
    for (seed, index), options in cases.items():
        prob = prediction[cursor:cursor + len(options)]
        selected = int(prob.argmax())
        if prob[selected] - prob[0] <= model.margin:
            selected = 0
        held.append({"seed": seed, "source_index": index, "arm": options[selected][0],
                     "clear": options[selected][2], "Phi_clear": options[0][2]})
        cursor += len(options)
    np.savez_compressed(args.out / "training_labels.npz", keys=keys, features=x.numpy(),
                        native_endings=y.numpy(), out_of_fold_scores=prediction)
    assert registry() == panel
    save_json(args.out / "verification.json", {"training_only": True, "training_roots": roots,
              "leave_one_whole_seed_out": True, "actual_gradient_updates": (len(roots) + 1) * args.steps,
              "actual_origins": len(cases), "actual_native_endings": len(keys), "checkpoint_sha256": sha256(checkpoint),
              "margin": model.margin, "held": held, "rescues": sum(r["clear"] > r["Phi_clear"] for r in held),
              "regressions": sum(r["clear"] < r["Phi_clear"] for r in held),
              "source_proofs": {str(p): sha256(p / "verification.json") for p in args.paired},
              "training_labels_sha256": sha256(args.out / "training_labels.npz"), "final_seed_allocation": False})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--paired", nargs="+", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=650)
    main(parser.parse_args())
