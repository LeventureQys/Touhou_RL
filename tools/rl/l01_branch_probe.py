"""Fork-based local safety oracle at real pre-death states of finished campaigns.

For each recorded death, replay the exact recorded input to an eligible zero-Bomb
decision shortly before it, park the engine, then fork one branch per movement
candidate (8 forced frames) and continue with the *recorded* remaining inputs for a
fixed horizon. This measures whether a locally available action existed that avoids
the recorded hit; it uses only engine forks (no game-state writes) and never changes
the parent trajectory.
"""

import argparse
import json
from pathlib import Path
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import action_mask
from tools.rl.v906_logic_rescue import AttachedBranches
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

GAME = "/root/v400-data/game"


def eligible_mask(features, stage):
    bombs = np.rint(features[:, 3] * 8).astype(int)
    normal = features[:, 8] > .5
    state3 = features[:, 11] > .5
    return (bombs == 0) & ((np.isin(stage, (4, 5)) & normal) | ((stage == 7) & (normal | state3)))


def run_seed(job):
    binary, source, seed, out, stages, window, horizon, decision_frames, sample = job
    source = Path(source)
    record = json.loads((source / "episode.json").read_bytes())
    assert record["seed"] == seed and record["natural_start"]
    with np.load(source / "trajectory.npz", allow_pickle=False) as data:
        features = data["features"][:]
        stage = data["stage"][:]
        action = data["action"][:]
        mask = data["mask"][:]
        deaths = data["native_deaths_delta"][:]
        frame = data["frame"][:]
    assert np.all(np.diff(np.r_[0, frame]) == decision_frames)
    eligible = eligible_mask(features, stage)
    deaths_index = np.flatnonzero(deaths > 0)
    targets = []
    if sample:
        eligible_index = np.flatnonzero(eligible & np.isin(stage, stages))
        eligible_index = eligible_index[eligible_index < len(mask) - 80]
        if not len(eligible_index):
            return {"seed": seed, "episode_sha256": sha256(source / "episode.json"),
                    "trajectory_sha256": record["trajectory_sha256"], "probes": []}
        stride = max(1, len(eligible_index) // sample)
        for index in eligible_index[::stride][:sample]:
            targets.append({"death_index": int(index), "death_stage": int(stage[index]),
                            "death_frame": int(frame[index]) - 2, "origin_index": int(index),
                            "origin_frame": int(frame[index]) - 2, "offset_decisions": 0})
        deaths_index = np.array([], dtype=int)
    for index in deaths_index:
        if int(stage[index]) not in stages:
            continue
        candidates = np.flatnonzero(eligible[max(0, index - window):index])
        if not len(candidates):
            continue
        chosen = int(max(0, index - window) + candidates[0])
        targets.append({"death_index": int(index), "death_stage": int(stage[index]),
                        "death_frame": int(frame[index]) - 2, "origin_index": chosen,
                        "origin_frame": int(frame[chosen]) - 2,
                        "offset_decisions": int(index - chosen)})
    records = []
    target = Path(out) / f"probe-{seed}"
    with CampaignLogicEnv(binary, GAME, target) as env:
        state = env.reset(seed)
        assert state == record["reset_state"]
        engine = AttachedBranches(env)
        pending = {item["origin_index"]: item for item in targets}
        for i in range(len(mask)):
            if i in pending:
                item = pending[i]
                prefix_hash = engine.hash()
                template = engine.park()
                total_frames = i * decision_frames
                shoot = int(action[i]) // 2 % 2
                outcomes = []
                for candidate in range(18):
                    forced = action_mask(candidate * 4 + shoot * 2)
                    handle = engine.spawn(template)
                    advanced = 0
                    try:
                        reply = engine.child_step(handle, int(forced), 8)
                        advanced += int(reply["advanced"])
                        exited = reply.get("exit") == "1"
                        if not exited:
                            for j in range(i + 4, len(mask)):
                                if advanced >= horizon:
                                    break
                                reply = engine.child_step(handle, int(mask[j]), decision_frames)
                                advanced += int(reply["advanced"])
                                if reply.get("exit") == "1":
                                    break
                        state_child = engine.child_state(handle)
                    finally:
                        engine.child_quit(handle)
                    outcomes.append({"candidate": candidate, "advanced": advanced,
                                     "deaths": state_child["deaths"],
                                     "lives": state_child.get("lives_remaining", state_child.get("lives")),
                                     "player_state": state_child.get("player_state"),
                                     "state_keys": sorted(state_child)})
                assert engine.hash() == prefix_hash
                baseline = next(row for row in outcomes if row["candidate"] == int(action[i]) // 4)
                saved = [row["candidate"] for row in outcomes
                         if row["deaths"] < baseline["deaths"]]
                records.append({**item, "recorded_candidate": int(action[i]) // 4,
                                "baseline_deaths": baseline["deaths"],
                                "baseline_player_state": baseline["player_state"],
                                "outcomes": outcomes, "saving_candidates": saved,
                                "any_saving_candidate": bool(saved)})
                print(f"seed {seed} death {item['death_index']} stage {item['death_stage']} "
                      f"baseline_deaths {baseline['deaths']} saviours {saved}", flush=True)
            reply = env.client.step(int(mask[i]), decision_frames)
            assert int(reply["advanced"]) == decision_frames, (i, reply)
    return {"seed": seed, "episode_sha256": sha256(source / "episode.json"),
            "trajectory_sha256": record["trajectory_sha256"], "probes": records}


def main(args):
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    run = Path(args.run)
    plan = json.loads((run / "plan.json").read_bytes())
    rows = []
    for seed in args.seeds:
        source = run / "Phi" / f"campaign-{seed}"
        rows.append(run_seed((str(args.binary.resolve()), str(source), seed, str(out),
                              tuple(args.stages), args.window, args.horizon, 2, args.sample)))
        print("done seed", seed, flush=True)
    probes = [probe for row in rows for probe in row["probes"]]
    by_stage = {}
    for probe in probes:
        entry = by_stage.setdefault(str(probe["death_stage"]), [0, 0])
        entry[0] += 1
        entry[1] += int(probe["any_saving_candidate"])
    summary = {"seeds": list(args.seeds), "probes": len(probes), "sample": args.sample,
               "probes_with_saving_candidate": sum(probe["any_saving_candidate"] for probe in probes),
               "by_stage": by_stage,
               "candidate_save_counts": {str(c): sum(c in probe["saving_candidates"] for probe in probes)
                                         for c in range(18)},
               "horizon_frames": args.horizon, "window_decisions": args.window,
               "binary_sha256": sha256(args.binary), "rows": rows,
               "scope": "local fork oracle at recorded pre-death inputs; no state writes; diagnostic only"}
    (out / "results.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print("probes", summary["probes"], "with saviour", summary["probes_with_saving_candidate"],
          "by stage", by_stage, flush=True)
    print("candidate save counts", summary["candidate_save_counts"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--run", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--binary", type=Path, default=ROOT / ".tmp_v1004_phase_release_20261130/th08-sim")
    parser.add_argument("--stages", type=int, nargs="+", default=[4, 5, 7])
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument("--horizon", type=int, default=160)
    parser.add_argument("--sample", type=int, default=0,
                        help="sample N evenly spread eligible states instead of death-adjacent ones")
    main(parser.parse_args())
