"""Optimize learned risk-policy parameters against actual full Normal outcomes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, save_json
from tools.rl.v912_normal_campaign import episode, summary
from tools.rl.v913_normal_training import rank
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    torch.set_num_threads(1)
    parent = json.loads((args.source / "training.json").read_text())
    foundation = args.source / "risk-policy.ts"
    recipe = Recipe(**parent["plan"]["teacher_recipe"])
    proposals = [(1., -2., None), (1., 0., None), (1., 2., None), (.6, 1., None), (1.4, 1., None)]
    if args.explore_focus:
        proposals = [(1., 0., .12), (1., 0., 1.), (1., 0., 2.), (.3, 0., 0.)]
    paths, identities = [], []
    for number, (aim_scale, bomb_bias, unfocused_bonus) in enumerate(proposals):
        model = torch.jit.load(str(foundation), map_location="cpu").eval()
        with torch.no_grad():
            parameters = dict(model.named_parameters())
            parameters["motion.weight"][0, 1] *= aim_scale
            parameters["bomb.2.bias"][1] += bomb_bias
            if unfocused_bonus is not None:
                parameters["motion.weight"][0, 2] = unfocused_bonus
        path = args.out / f"candidate-{number}.ts"
        torch.jit.save(model, str(path))
        paths.append(path)
        identities.append({"path": str(path), "sha256": sha256(path), "aim_scale": aim_scale,
                           "bomb_logit_bias": bomb_bias, "unfocused_bonus": unfocused_bonus})
    plan = {"parent": str(args.source), "sources": parent["plan"]["sources"],
            "foundation_sha256": sha256(foundation), "binary_sha256": sha256(args.binary),
            "teacher_recipe": recipe.__dict__, "development": [args.seed_start, args.seed_start+1],
            "validation": list(range(args.holdout_start, args.holdout_start+args.holdout_count)),
            "decision_frames": 2, "candidates": identities,
            "optimizer": "fixed proposal population; select by native full clears, progress, deaths and return"}
    save_json(args.out / "plan.json", plan)
    jobs = [(str(args.binary), str(args.game), str(args.out / f"dev-{number}-{seed}"), seed, str(path),
             "student", recipe, 180000, 0, 2, True) for number,path in enumerate(paths) for seed in plan["development"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = list(pool.map(episode, jobs))
        panels = {str(number): outputs[number*2:(number+1)*2] for number in range(len(paths))}
        chosen = int(max(panels, key=lambda key: rank(panels[key])))
        selected = paths[chosen]
        save_json(args.out / "selection.json", {"selected": str(selected), "selected_sha256": sha256(selected),
                  "development": panels, "chosen": identities[chosen]})
        print("Normal optimized selection", identities[chosen], {key:summary(rows) for key,rows in panels.items()}, flush=True)
        jobs = [(str(args.binary), str(args.game), str(args.out / f"campaign-{seed}"), seed, str(selected),
                 "student", recipe, 180000, 0, 2, True) for seed in plan["validation"]]
        rows = list(pool.map(episode, jobs))
    save_json(args.out / "results.json", {"plan": plan, "development": panels, "selected": str(selected),
              "selected_sha256": sha256(selected), "episodes": rows, "summary": summary(rows)})
    print("Normal optimized final", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "source", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--explore-focus", action="store_true")
    parser.add_argument("--seed-start", type=int, default=27800)
    parser.add_argument("--holdout-start", type=int, default=27900)
    parser.add_argument("--holdout-count", type=int, default=8)
    main(parser.parse_args())
