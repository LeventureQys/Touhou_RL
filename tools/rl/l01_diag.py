"""Per-root diagnostics for Normal campaign sweeps (failure mechanism map)."""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.l01_report import load_arm
from tools.rl.normal_l01_audit import RESOURCE_FIELDS, read, terminal
from touhou_rl.training_arena.logic import sha256


def stage_resources(features, frames, stage, index):
    stock = np.rint(features[index, 2:6] * (4, 8, 128, 4)).astype(int)
    return {"frame": int(frames[index]) - 2, "stage": int(stage[index]),
            **dict(zip(RESOURCE_FIELDS, stock.tolist()))}


def diagnose(out, arm, seed, checkpoint_hash, scope="any"):
    checked, _ = load_arm(out, arm, seed, checkpoint_hash, scope=scope)
    source = out / arm / f"campaign-{seed}"
    episode = read(source / "episode.json")
    with np.load(source / "trajectory.npz", allow_pickle=False) as data:
        features = data["features"][:]
        stage = data["stage"][:]
        frames = data["frame"][:]
        native_deaths = data["native_deaths_delta"][:]
        native_bombs = data["native_bombs_spent"][:]
        action = data["action"][:]
        option = data["option"][:]
        subroutine = np.rint(features[:, 402] * 512).astype(int)
        player_state = np.rint(features[:, 8] * 512).astype(int) if features.shape[1] > 8 else None
    deaths_by_stage = {}
    for index in np.flatnonzero(native_deaths > 0):
        deaths_by_stage.setdefault(str(int(stage[index])), []).append(int(frames[index]) - 2)
    bombs_by_stage = {}
    for index in np.flatnonzero(native_bombs > 0):
        bombs_by_stage[str(int(stage[index]))] = bombs_by_stage.get(str(int(stage[index])), 0) + int(native_bombs[index])
    last = len(stage) - 1
    six_b = np.flatnonzero(stage == 7)
    six_b_deaths = [int(frames[i]) - 2 for i in np.flatnonzero((native_deaths > 0) & (stage == 7))]
    detail = {
        "seed": seed, "arm": arm, "terminal": checked["terminal"], "end": episode["end"],
        "frames": episode["frames"], "decisions": episode["decisions"], "seconds": episode["seconds"],
        "deaths": episode["deaths"], "final": {key: episode["final_state"][key] for key in RESOURCE_FIELDS},
        "visited_stages": episode["visited_stages"],
        "deaths_by_stage": deaths_by_stage, "bombs_spent_by_stage": bombs_by_stage,
        "stage7_deaths": six_b_deaths,
        "final_stage": int(stage[last]), "final_subroutine": int(subroutine[last]),
        "final_player_state": int(player_state[last]) if player_state is not None else None,
        "last_stage7_subroutines": [int(value) for value in subroutine[six_b][-40:].tolist()],
        "opportunity_frame": checked.get("opportunity_frame"),
        "intervened": checked.get("committed"),
        "first_changed_input_frame": checked.get("first_changed_input_frame"),
        "entry_6b": checked.get("entry_6b"), "entry_61": checked.get("entry_61"),
        "final_resources": checked.get("final_resources"),
        "checked_6b_controls": checked.get("checked_6b_controls"),
        "active_options": checked.get("active_options"),
        "intervention_decisions": checked.get("intervention_decisions"),
        "episode_sha256": sha256(source / "episode.json"),
        "audit_sha256": checked.get("audit_sha256"),
    }
    return detail


def main(args):
    plan = read(Path(args.out) / "plan.json")
    hashes = plan["checkpoints_sha256"]
    rows = []
    for seed in plan["seeds"]:
        for arm in args.arms:
            rows.append(diagnose(Path(args.out), arm, seed, hashes[arm]))
    report = {"arms": args.arms, "rows": rows}
    Path(args.report).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(f"{'seed':>6} {'arm':<7} {'term':<8} {'fr':>7} {'deaths':>6} {'lives':>5} {'bomb':>4} "
          f"{'final_sub':>9} {'stage7_deaths':>14} {'opt':>5}")
    for row in rows:
        print(f"{row['seed']:>6} {row['arm']:<7} {row['terminal']:<8} {row['frames']:>7} {row['deaths']:>6.0f} "
              f"{row['final']['lives_remaining']:>5.0f} {row['final']['bombs_remaining']:>4.0f} "
              f"{row['final_subroutine']:>9} {len(row['stage7_deaths']):>14} {str(row['intervened']):>5}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    parser.add_argument("--arms", nargs="+", default=["Phi", "fixed"])
    parser.add_argument("--report", required=True)
    main(parser.parse_args())
