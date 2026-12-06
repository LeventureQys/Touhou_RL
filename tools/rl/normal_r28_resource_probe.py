"""Run exact-prefix paired Power and boss-damage windows on native logic."""

import argparse
from hashlib import sha256 as digest
import math
import os
from pathlib import Path
import struct
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import torch

from tools.rl.v1508_early_stage_paired_endings import prior_actions, restore
from tools.rl.v1509_early_stage_paired_audit import reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, GAME, RECIPE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v904_logic_learning import action_mask, save_json
from touhou_rl.spec import ENEMY_FLAG_ACCEPTS_DAMAGE, ENEMY_FLAG_BOSS, ENEMY_FLAG_DAMAGEABLE
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import require_muted, sha256
from touhou_rl.v400.teacher.motion import MOVES


def power_items(client):
    items = []
    offset = 0
    while True:
        fields = dict(field.split("=", 1) for field in client.request(f"ITEMS {offset} 16").split()[1:])
        for row in filter(None, fields["items"].split(",")):
            slot, kind, _, x, y, _, _ = row.split(":")
            if int(kind) in (0, 2, 4):
                items.append((int(slot), int(kind), struct.unpack(">f", bytes.fromhex(x))[0],
                              struct.unpack(">f", bytes.fromhex(y))[0]))
        offset += 16
        if offset >= int(fields["count"]):
            return items


def query(env, factor):
    before = env.state()
    env.disconnect()
    if factor == "power":
        tracked = power_items(env.client)
    else:
        boss = next((e for e in env.client.enemies() if e.flags1 & ENEMY_FLAG_BOSS), None)
        tracked = (None if boss is None else
                   {"slot": boss.slot, "x": boss.position[0], "hp": boss.life,
                    "damageable": (boss.flags1 & (ENEMY_FLAG_ACCEPTS_DAMAGE | ENEMY_FLAG_DAMAGEABLE))
                    == (ENEMY_FLAG_ACCEPTS_DAMAGE | ENEMY_FLAG_DAMAGEABLE)})
    assert env.state() == before
    return tracked


def choose(x, state, base, factor, target):
    if not (x[8] or x[11]):
        return base
    px, py = state["player_x"], state["player_y"]
    if factor == "power":
        if not target or state["player_power"] == 128:
            return base
        __, _, tx, ty = min(target, key=lambda t: math.hypot(t[2] - px, t[3] - py))
        dx, dy = tx - px, ty - py
    else:
        if not target or not target["damageable"]:
            return base
        dx, dy = target["x"] - px, 0
    move = max(range(9), key=lambda i: (dx * MOVES[i][0] + dy * MOVES[i][1]) /
               max(1., math.hypot(*MOVES[i])))
    cand = base // 36 * 9 + move
    if abs(dx) + abs(dy) < 5 or (x[8] and x[339 + 3 * cand] <= 0):
        return base
    return cand * 4 + base % 4


def branch(folder, row, episode, d, variant, replay):
    factor = row["factor"]
    i = row["decision_index"]
    step_count = 120
    checks = []
    masks = []
    snapshots = []
    with CampaignLogicEnv(BINARY, GAME, folder) as env:
        state, x, cooldown, status = restore(env, episode, d, i)
        assert status["practice"] == status["retries"] == 0 and env.frames == row["native_frame"]
        audio = require_muted(env.data)
        for j in range(step_count + 1):
            if j % 4 == 0:
                tracked = query(env, factor)
                snapshots.append({"frame": env.frames, "phase": int(round(float(x[402]) * 512)),
                                  "tracking": tracked, "deaths": state["deaths"],
                                  "power": state["player_power"], "bombs": state["bombs_remaining"]})
            if j == step_count:
                break
            with torch.inference_mode():
                base = int(prior_actions(reference(), x[None])[0])
            action = choose(x, state, base, factor, tracked) if variant == "target" else base
            if variant == "Phi":
                assert action == d["action"][i + j] and np.array_equal(x, d["features"][i + j])
            if replay is not None:
                assert action == replay["actions"][j] and digest(x.tobytes()).hexdigest() == replay["observation"][j]
            checks.append(digest(x.tobytes()).hexdigest())
            masks.append(action)
            state, x, cooldown, _, status = env.fast_step(action, action_mask(action), cooldown, RECIPE, 2)
            if status["retry_menu"] or status["cleared"]:
                raise RuntimeError("native ending inside resource comparison window")
        require_muted(env.data)
    result = {"variant": variant, "actions": masks, "observation": checks, "snapshots": snapshots, "audio": audio}
    if replay is not None:
        assert snapshots == replay["snapshots"]
    return result


def main(args):
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    identity()
    index = read(args.origins)
    assert index["training_only"] and sha256(args.cohort / "verification.json") == index["cohort_verification_sha256"]
    assert sha256(args.origins) == "72e3ca902e5523d506d9282c1b27f26f8be0a74e96f42872b633b9cc52c2cc70"
    args.out.mkdir()
    reference()
    wanted = {("power", 40200), ("power", 40207), ("boss-damage", 40200), ("boss-damage", 40213)}
    rows = [r for r in index["origins"] if (r["factor"], r["seed"]) in wanted]

    def run(row):
        src = index["sources"][str(row["seed"])]
        source = Path(src["directory"])
        assert sha256(source / "episode.json") == src["episode_sha256"]
        assert sha256(source / "trajectory.npz") == src["trajectory_sha256"]
        episode, d = read(source / "episode.json"), source_arrays(str(source))
        folder = args.out / f'{row["factor"]}-{row["seed"]}'
        result = {}
        for name in ("Phi", "target"):
            record = branch(folder / name, row, episode, d, name, None)
            branch(folder / f"audit-{name}", row, episode, d, name, record)
            result[name] = record
        save_json(folder / "verification.json", {"origin": row, "arms": result, "actual_independent_replays": 2})
        return str(folder / "verification.json")

    with ThreadPoolExecutor(4) as pool:
        reports = list(pool.map(run, rows))
    save_json(args.out / "verification.json", {"training_only": True, "native_window_frames": 240,
              "actual_pair_windows": len(rows), "actual_independent_replays": 2 * len(rows), "reports": reports})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("cohort", "origins", "out"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    main(parser.parse_args())
