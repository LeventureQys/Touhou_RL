"""Characterise the native 18x3 per-direction risk block and its relation to deaths."""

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
    seeds = plan["seeds"]
    block = []
    rows = []
    for seed in seeds:
        source = out / args.arm / f"campaign-{seed}"
        row = json.loads((source / "episode.json").read_bytes())
        with np.load(source / "trajectory.npz", allow_pickle=False) as data:
            features = data["features"][:]
            action = data["action"][:]
            stage = data["stage"][:]
            deaths = data["native_deaths_delta"][:]
            frame = data["frame"][:]
        triple = features[:, 339:393].reshape(len(features), 18, 3)
        chosen = (action // 4).astype(int)
        own = triple[np.arange(len(triple)), chosen]
        block.append(triple.reshape(-1, 3))
        death_index = np.flatnonzero(deaths > 0)
        for index in death_index:
            window = own[max(0, index - 20):index + 1]
            rows.append({"seed": seed, "stage": int(stage[index]), "frame": int(frame[index]) - 2,
                         "own_margin_mean20": float(window[:, 0].mean()),
                         "own_margin_min20": float(window[:, 0].min()),
                         "best_margin_at_death": float(triple[index, :, 0].max()),
                         "own_margin_at_death": float(own[index, 0]),
                         "argmax_direction": int(triple[index, :, 0].argmax()),
                         "chosen_direction": int(chosen[index])})
    block = np.concatenate(block)
    print("block shape", block.shape)
    for j in range(3):
        values = block[:, j]
        print(f"value[{j}] min {values.min():.4f} p05 {np.quantile(values, .05):.4f} "
              f"median {np.median(values):.4f} p95 {np.quantile(values, .95):.4f} max {values.max():.4f}")
    own_all = block[:, 0]
    print("own-direction margin distribution: median", round(float(np.median(own_all)), 4))
    print(f"\n{'seed':>6} {'stage':>5} {'frame':>8} {'own_mean20':>10} {'own_min20':>9} {'own@death':>9} "
          f"{'best@death':>10} {'chosen':>6} {'bestdir':>7}")
    for row in rows[:60]:
        print(f"{row['seed']:>6} {row['stage']:>5} {row['frame']:>8} {row['own_margin_mean20']:>10.4f} "
              f"{row['own_margin_min20']:>9.4f} {row['own_margin_at_death']:>9.4f} "
              f"{row['best_margin_at_death']:>10.4f} {row['chosen_direction']:>6} {row['argmax_direction']:>7}")
    Path(args.report).write_text(json.dumps(rows, indent=2) + "\n")
    print("deaths analysed", len(rows), "report", args.report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arm", default="Phi")
    parser.add_argument("--report", required=True)
    main(parser.parse_args())
