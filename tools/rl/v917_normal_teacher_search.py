"""Select full-campaign geometry settings using native Normal development runs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from pathlib import Path
import shutil
import sys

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
    recipes = [Recipe(horizon=16, margin=4., aim=.04, target_y=368., bomb_margin=-2.),
               Recipe(horizon=16, margin=4., aim=.08, target_y=352., bomb_margin=0.),
               Recipe(horizon=24, margin=4., aim=.04, target_y=368., bomb_margin=0.),
               Recipe(horizon=24, margin=4., aim=.08, target_y=352., bomb_margin=0.)]
    plan = {"binary_sha256": sha256(args.binary), "development": args.seeds,
            "recipes": [asdict(recipe) for recipe in recipes], "decision_frames": args.decision_frames,
            "goal": "continuous Normal main campaign clear"}
    save_json(args.out / "plan.json", plan)
    jobs = [(str(args.binary), str(args.game), str(args.out / f"recipe-{i}-{seed}"), seed, None,
             "teacher", recipe, 180000, 0, args.decision_frames, False) for i,recipe in enumerate(recipes) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = list(pool.map(episode, jobs))
    panels = {str(i): outputs[i*len(args.seeds):(i+1)*len(args.seeds)] for i in range(len(recipes))}
    chosen = max(panels, key=lambda key: rank(panels[key]))
    save_json(args.out / "results.json", {"plan": plan, "panels": panels, "selected": chosen,
              "teacher_recipe": asdict(recipes[int(chosen)]), "summary": {key: summary(rows) for key,rows in panels.items()}})
    print("Normal teacher search", chosen, {key: summary(rows) for key,rows in panels.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[27700, 27701])
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decision-frames", type=int, default=4)
    main(parser.parse_args())
