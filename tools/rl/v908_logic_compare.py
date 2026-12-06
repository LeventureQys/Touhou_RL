"""Choose among frozen state policies on new development roots, then confirm."""

from concurrent.futures import ProcessPoolExecutor
import argparse
import json
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, policy_rank, save_json, summarize
from tools.rl.v905_logic_continue import panel
from touhou_rl.training_arena.logic import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "parent", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--weights", type=Path, nargs="+", required=True)
    parser.add_argument("--dev-start", type=int, default=26300)
    parser.add_argument("--dev-count", type=int, default=16)
    parser.add_argument("--holdout-start", type=int, default=26400)
    parser.add_argument("--holdout-count", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cap", type=int, default=24000)
    parser.add_argument("--confirm-only", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out/"runner_source.py")
    parent = json.loads((args.parent/"results.json").read_text())
    recipe = Recipe(**parent["plan"]["teacher_recipe"])
    development = [] if args.confirm_only else list(range(args.dev_start,args.dev_start+args.dev_count))
    holdout = list(range(args.holdout_start,args.holdout_start+args.holdout_count))
    if set(development).intersection(holdout):
        raise ValueError("development and holdout roots overlap")
    plan = {"parent": str(args.parent), "development": development, "holdout": holdout,
            "teacher_recipe": recipe.__dict__, "reset_gameplay_frame": 2,
            "weights": [{"path": str(path), "sha256": sha256(path)} for path in args.weights],
            "binary_sha256": sha256(args.binary)}
    save_json(args.out/"plan.json",plan)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        choices = {}
        for i, path in enumerate([] if args.confirm_only else args.weights):
            rows = panel(pool,args,f"development-{i}",development,recipe,path)
            choices[str(path)] = rows
            save_json(args.out/"progress.json", {"development": {key: summarize(rows) for key,rows in choices.items()}})
            print("comparison development",str(path),summarize(rows),flush=True)
        if args.confirm_only:
            selected = parent["selected"]
            if selected not in {str(path) for path in args.weights}:
                raise ValueError("frozen selected checkpoint is absent from the confirmation panel")
            if sha256(selected) != parent["selected_sha256"]:
                raise ValueError("frozen selected checkpoint identity changed")
        else:
            selected = max(choices,key=lambda path:policy_rank(choices[path]))
        save_json(args.out/"selection.json", {"selected": selected, "selected_sha256": sha256(selected),
                                             "development": choices})
        final = {"initial": panel(pool,args,"holdout-initial",holdout,recipe,args.weights[0]),
                 "selected": panel(pool,args,"holdout-selected",holdout,recipe,Path(selected))}
    save_json(args.out/"results.json", {"plan": plan, "selected": selected,
              "selected_sha256": sha256(selected), "development": choices, "holdout": final,
              "summary": {key: summarize(rows) for key,rows in final.items()}})
    print("comparison final",{key:summarize(rows) for key,rows in final.items()},flush=True)


if __name__ == "__main__":
    main()
