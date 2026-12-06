"""Probe rescue actions in real forks of newly collected learner trajectories."""

from concurrent.futures import ProcessPoolExecutor
from itertools import groupby
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, episode, save_json, summarize
from touhou_rl.training_arena.logic import LogicEnv, sha256
from touhou_rl.v400.teacher.engine import TeacherEngine
from touhou_rl.spec import BTN_BOMB


class AttachedBranches(TeacherEngine):
    def __init__(self, env):
        self.env = env

    def ask(self, command, timeout=None):
        self.env.disconnect()
        return self.env.client.request(command, timeout)


def try_branch(engine, template, masks):
    handle = engine.spawn(template)
    advanced = 0
    try:
        for mask, items in groupby(masks):
            count = sum(1 for _ in items)
            reply = engine.child_step(handle, int(mask), count)
            advanced += int(reply["advanced"])
            if reply.get("exit") == "1":
                break
        state = engine.child_state(handle)
        return {"advanced": advanced, "deaths": state["deaths"], "lives": state["lives"],
                "bombs": state["bombs"], "frame": state["frame"]}
    finally:
        engine.child_quit(handle)


def probe(job):
    binary, game, root, seed = job
    root = Path(root)
    source = root / f"collect-{seed}"
    record = json.loads((source / "episode.json").read_text())
    if sha256(source / "trajectory.npz") != record["trajectory_sha256"]:
        raise ValueError("trajectory identity mismatch")
    with np.load(source / "trajectory.npz", allow_pickle=False) as data:
        x, actions, labels = (data[key].copy() for key in ("features", "action", "teacher"))
        frames, masks = data["frame"].copy(), data["mask"].copy()
    before = np.r_[0, frames[:-1]]
    timeline = np.repeat(masks, frames - before).astype(np.int64)
    selected = {}
    group = -1
    count = 0
    previous_dying = False
    for i, row in enumerate(x):
        dying = bool(row[10] > .5 and row[3] > 0)
        if dying and not previous_dying:
            group += 1
            count = 0
        if dying and count < 3:
            selected[i] = group
            count += 1
        previous_dying = dying
    verdicts = []
    with LogicEnv(binary, game, root / f"probe-{seed}") as env:
        env.reset(seed)
        if env.reset_reply["hash"] != record["reset_hash"]:
            raise ValueError("RESET identity mismatch")
        engine = AttachedBranches(env)
        for i, (frame, mask) in enumerate(zip(frames, masks, strict=True)):
            if i in selected:
                origin = int(before[i])
                state = env.state()
                if state["player_state"] != 2 or state["bombs_remaining"] <= 0:
                    raise ValueError("recorded hit state differs from replay")
                prefix_hash = engine.hash()
                template = engine.park()
                dry = (timeline[origin:origin+80] & ~BTN_BOMB).tolist()
                dry.extend([dry[-1]] * (80-len(dry)))
                immediate = list(dry)
                delayed = list(dry)
                immediate[:4] = [mask | BTN_BOMB for mask in immediate[:4]]
                delayed[4:8] = [mask | BTN_BOMB for mask in delayed[4:8]]
                outcomes = {name: try_branch(engine, template, inputs)
                            for name, inputs in (("dry", dry), ("immediate", immediate), ("delayed", delayed))}
                if engine.hash() != prefix_hash or env.state()["frame"] != origin:
                    raise ValueError("branch query changed the parent")
                verdicts.append({"row": i, "frame": origin, "hit_group": selected[i],
                                 "neural_bomb": int(actions[i] % 2), "teacher_bomb": int(labels[i] % 2),
                                 "outcomes": outcomes,
                                 "immediate_saved": outcomes["immediate"]["deaths"] < outcomes["dry"]["deaths"],
                                 "delayed_saved": outcomes["delayed"]["deaths"] < outcomes["dry"]["deaths"]})
            count = int(frame-before[i])
            if count:
                reply = env.client.step(int(mask), count)
                if int(reply["advanced"]) != count:
                    raise ValueError("replay advance differs")
        if env.state() != record["final_state"]:
            raise ValueError("final state differs from learner trajectory")
    save_json(root / f"labels-{seed}.json", {"seed": seed, "trajectory_sha256": record["trajectory_sha256"],
              "hit_groups": len({row["hit_group"] for row in verdicts}), "states": verdicts})
    print("rescue probe", seed, len(verdicts), sum(row["immediate_saved"] for row in verdicts), flush=True)
    return verdicts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "parent", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--start", type=int, default=26000)
    parser.add_argument("--count", type=int, default=16)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    parent = json.loads((args.parent / "results.json").read_text())
    checkpoint = Path(parent["selected"])
    if not checkpoint.is_file():
        checkpoint = args.parent / parent["selected"]
    recipe = Recipe(**parent["plan"]["teacher_recipe"])
    seeds = list(range(args.start, args.start+args.count))
    plan = {"parent": str(args.parent), "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint), "seeds": seeds,
            "binary_sha256": sha256(args.binary), "horizon": 80,
            "branches": ["no bomb", "bomb now", "release four frames then bomb"],
            "sampling": "first three controllable decisions per observed hit group"}
    save_json(args.out / "plan.json", plan)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(episode, [(str(args.binary), str(args.game), str(args.out/f"collect-{seed}"),
                                       seed, "student", str(checkpoint), recipe, 24000) for seed in seeds]))
        verdicts = list(pool.map(probe, [(str(args.binary), str(args.game), str(args.out), seed) for seed in seeds]))
    flat = [row for group in verdicts for row in group]
    save_json(args.out / "results.json", {"plan": plan, "episodes": rows, "summary": summarize(rows),
              "probed_states": len(flat), "immediate_saves": sum(row["immediate_saved"] for row in flat),
              "delayed_saves": sum(row["delayed_saved"] for row in flat),
              "missed_immediate_saves": sum(row["immediate_saved"] and not row["neural_bomb"] for row in flat),
              "teacher_missed_immediate_saves": sum(row["immediate_saved"] and not row["teacher_bomb"] for row in flat)})


if __name__ == "__main__":
    main()
