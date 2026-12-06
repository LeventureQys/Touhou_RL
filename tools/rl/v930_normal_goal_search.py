"""Optimize the risk policy's spatial goal using full native campaign returns."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys

from dataclasses import asdict, replace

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
    source = json.loads((args.foundation.parent / "training.json").read_text())
    original = Recipe(**source["plan"]["teacher_recipe"])
    recipes = [replace(original, target_y=416.), replace(original, target_y=432.)]
    plan = {"sources": source["plan"]["sources"], "foundation": str(args.foundation),
            "foundation_sha256": sha256(args.foundation), "binary_sha256": sha256(args.binary),
            "development": [29200,29201], "validation": list(range(29300,29304)), "decision_frames": 2,
            "recipes": [asdict(recipe) for recipe in recipes],
            "algorithm": "optimize spatial goal parameters of a trained geometric value policy using actual Normal results"}
    save_json(args.out / "plan.json", plan)
    jobs = [(str(args.binary), str(args.game), str(args.out / f"dev-{number}-{seed}"), seed, str(args.foundation),
             "student", recipe, 180000, 0, 2, True) for number,recipe in enumerate(recipes) for seed in plan["development"]]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        outputs = list(pool.map(episode, jobs))
        panels = {str(number): outputs[number*2:(number+1)*2] for number in range(len(recipes))}
        chosen = int(max(panels, key=lambda key: rank(panels[key])))
        recipe = recipes[chosen]
        save_json(args.out / "selection.json", {"selected": str(args.foundation), "selected_sha256": sha256(args.foundation),
                  "teacher_recipe": asdict(recipe), "development": panels})
        print("spatial goal choice", asdict(recipe), {key:summary(rows) for key,rows in panels.items()}, flush=True)
        jobs = [(str(args.binary), str(args.game), str(args.out / f"campaign-{seed}"), seed, str(args.foundation),
                 "student", recipe, 180000, 0, 2, True) for seed in plan["validation"]]
        rows = list(pool.map(episode, jobs))
    plan["teacher_recipe"] = asdict(recipe)
    save_json(args.out / "results.json", {"plan": plan, "selected": str(args.foundation), "selected_sha256": sha256(args.foundation),
              "development": panels, "episodes": rows, "summary": summary(rows)})
    print("spatial goal final", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "foundation", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
