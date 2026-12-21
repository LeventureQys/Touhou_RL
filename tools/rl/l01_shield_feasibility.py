"""Offline shield feasibility: firing rate and pre-death alternative availability."""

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
    firing = {threshold: [0, 0] for threshold in args.thresholds}
    death_window = {threshold: [0, 0] for threshold in args.thresholds}
    best_gap = []
    for seed in plan["seeds"]:
        source = out / args.arm / f"campaign-{seed}"
        with np.load(source / "trajectory.npz", allow_pickle=False) as data:
            features = data["features"][:]
            stage = data["stage"][:]
            deaths = data["native_deaths_delta"][:]
            action = data["action"][:]
        bombs = np.rint(features[:, 3] * 8).astype(int)
        normal = features[:, 8] > .5
        state3 = features[:, 11] > .5
        eligible = (bombs == 0) & ((np.isin(stage, (4, 5)) & normal) | ((stage == 7) & (normal | state3)))
        margins = features[:, 339:393:3]
        own = margins[np.arange(len(margins)), (action // 4).astype(int)]
        best = margins.max(axis=1)
        for threshold in args.thresholds:
            fire = eligible & (own < threshold) & (best > own + args.gain)
            firing[threshold][0] += int(fire.sum())
            firing[threshold][1] += int(eligible.sum())
            for index in np.flatnonzero(deaths > 0):
                window = fire[max(0, index - args.window):index]
                death_window[threshold][0] += int(window.any())
                death_window[threshold][1] += 1
        for index in np.flatnonzero(deaths > 0):
            window = slice(max(0, index - args.window), index)
            gap = (best[window] - own[window])[eligible[window]]
            if len(gap):
                best_gap.append(float(gap.max()))
    for threshold, (fires, eligible) in firing.items():
        print(f"threshold {threshold:>6}: first-fire decisions {fires} / eligible {eligible} "
              f"({100. * fires / max(1, eligible):.1f}%)  deaths with an available shield action in window: "
              f"{death_window[threshold][0]}/{death_window[threshold][1]}")
    print("pre-death max(best-own) gap: median", round(float(np.median(best_gap)), 3),
          "p90", round(float(np.quantile(best_gap, .9)), 3), "max", round(float(np.max(best_gap)), 3))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", default="Phi")
    parser.add_argument("--thresholds", type=float, nargs="+", default=[1.0, 0.5, 0.2, 0.0, -0.2])
    parser.add_argument("--gain", type=float, default=0.0)
    parser.add_argument("--window", type=int, default=10)
    main(parser.parse_args())
