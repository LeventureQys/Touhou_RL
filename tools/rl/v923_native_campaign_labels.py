"""Gather native counterfactual movement outcomes before full-campaign hits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v912_normal_campaign import native_status
from touhou_rl.spec import BTN_SHOOT, BTN_BOMB
from touhou_rl.training_arena.logic import LogicEnv, sha256
from touhou_rl.v400.labels.state import state_from_reply


def branch(engine, template, inputs):
    handle = engine.spawn(template)
    advanced = 0
    try:
        for mask, group in groupby(inputs):
            count = sum(1 for _ in group)
            reply = engine.child_step(handle, int(mask), count)
            advanced += int(reply["advanced"])
            if reply.get("exit") == "1":
                break
        return {"advanced": advanced, "state": state_from_reply(engine.child(handle, "STATE"))}
    finally:
        engine.child_quit(handle)


def probe(job):
    binary, game, folder, output, limit = job
    folder, output = Path(folder), Path(output)
    record = json.loads((folder / "episode.json").read_text())
    assert sha256(folder / "trajectory.npz") == record["trajectory_sha256"]
    with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
        features, actions, masks, frames, stages = [data[key].copy() for key in ("features", "action", "mask", "frame", "stage")]
    before = np.r_[0, frames[:-1]]
    timeline = np.repeat(masks, frames-before).astype(np.int64)
    starts = np.flatnonzero((features[:, 10] > .5) & np.r_[True, features[:-1, 10] <= .5])
    selected = []
    for hit in starts:
        for offset in (16, 8, 4):
            i = int(hit-offset)
            if i < 0 or stages[i] < 3 or features[i, 8] <= .5 or i in selected:
                continue
            end = min(i+33, len(stages)-1)
            if stages[i] == stages[end] and before[i]+64 < record["frames"]:
                selected.append(i)
    selected = sorted(selected[-limit:])
    labels, pending, checked = [], {}, 0
    with LogicEnv(binary, game, output) as env:
        state = env.reset(record["seed"])
        assert env.reset_reply["hash"] == record["reset_hash"]
        engine = AttachedBranches(env)
        for i, (frame, mask) in enumerate(zip(frames, masks, strict=True)):
            if i in selected:
                status = native_status(env)
                if status["setup"] == 0 and status["supervisor"] == 2:
                    origin = int(before[i])
                    original = timeline[origin:origin+64].tolist()
                    initial = env.state()
                    parent_hash = engine.hash()
                    template = engine.park()
                    control = branch(engine, template, original)
                    pending[origin+64] = control["state"]
                    outcomes = []
                    for candidate in range(18):
                        inputs = list(original)
                        movement = action_mask(candidate*4) & ~(BTN_SHOOT | BTN_BOMB)
                        inputs[:8] = [movement | (int(value) & (BTN_SHOOT | BTN_BOMB)) for value in inputs[:8]]
                        result = branch(engine, template, inputs)
                        final = result["state"]
                        danger = max(0, final["deaths"]-initial["deaths"]) + .5 * (final["player_state"] == 2)
                        outcomes.append({"candidate": candidate, "danger": danger, **result})
                    assert engine.hash() == parent_hash and env.state() == initial
                    labels.append({"row": i, "frame": origin, "stage": int(stages[i]),
                                   "current_action": int(actions[i]), "initial_state": initial,
                                   "exact_suffix_control": control, "outcomes": outcomes})
                    save_json(output / "partial_labels.json", {"seed": record["seed"], "states": labels})
            count = int(frame-before[i])
            reply = env.client.step(int(mask), count)
            assert int(reply["advanced"]) == count
            state = env.state()
            if int(frame) in pending:
                assert state == pending.pop(int(frame)), (record["seed"], int(frame), "native control replay")
                checked += 1
        assert state == record["final_state"]
        assert not pending
    metrics = {"states": len(labels), "branches": len(labels)*19,
               "mixed_consequences": sum(min(item["danger"] for item in row["outcomes"]) < max(item["danger"] for item in row["outcomes"]) for row in labels),
               "control_suffixes_equal": checked}
    result = {"source": str(folder), "source_trajectory_sha256": record["trajectory_sha256"],
              "seed": record["seed"], "horizon": 64, "first_action_hold": 8,
              "control": "original recorded 64-frame suffix", "states": labels, "metrics": metrics,
              "final_parent_equal": True, "audio": env.audio}
    save_json(output / "labels.json", result)
    print("native campaign labels", record["seed"], metrics, flush=True)
    return result


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    plan = {"sources": [str(path) for path in args.sources], "binary_sha256": sha256(args.binary),
            "limit_per_campaign": args.limit, "target": "native consequences before observed late-stage hits"}
    save_json(args.out / "plan.json", plan)
    jobs = [(str(args.binary), str(args.game), str(path), str(args.out / f"source-{i}"), args.limit) for i,path in enumerate(args.sources)]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(probe, jobs))
    save_json(args.out / "results.json", {"plan": plan, "reports": rows})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    parser.add_argument("--limit", type=int, default=24)
    parser.add_argument("--workers", type=int, default=4)
    main(parser.parse_args())
