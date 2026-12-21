"""Coverage: how many real deaths have an eligible zero-Bomb decision shortly before?"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main(args):
    out = Path(args.out)
    plan = json.loads((out / "plan.json").read_bytes())
    rows = []
    total = 0
    covered = 0
    by_stage = {}
    for seed in plan["seeds"]:
        source = out / args.arm / f"campaign-{seed}"
        with np.load(source / "trajectory.npz", allow_pickle=False) as data:
            features = data["features"][:]
            stage = data["stage"][:]
            deaths = data["native_deaths_delta"][:]
            frame = data["frame"][:]
        bombs = np.rint(features[:, 3] * 8).astype(int)
        normal = features[:, 8] > .5
        state3 = features[:, 11] > .5
        eligible = (bombs == 0) & (((np.isin(stage, (4, 5))) & normal) | ((stage == 7) & (normal | state3)))
        for index in np.flatnonzero(deaths > 0):
            total += 1
            window = eligible[max(0, index - args.window):index]
            hit = bool(window.any())
            covered += int(hit)
            entry = by_stage.setdefault(str(int(stage[index])), [0, 0])
            entry[0] += 1
            entry[1] += int(hit)
            rows.append({"seed": seed, "stage": int(stage[index]), "frame": int(frame[index]) - 2,
                         "eligible_before": hit, "bombs_at_death": int(bombs[index]),
                         "bombs_min_window": int(bombs[max(0, index - args.window):index].min()),
                         "first_eligible_offset": int(np.flatnonzero(window)[0]) - len(window) if hit else None})
    print(f"deaths {total} with an eligible decision in the previous {args.window} decisions: {covered} "
          f"({100. * covered / max(1, total):.1f}%)")
    print("by stage (deaths, covered):", by_stage)
    Path(args.report).write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", default="Phi")
    parser.add_argument("--window", type=int, default=10)
    parser.add_argument("--report", required=True)
    main(parser.parse_args())
