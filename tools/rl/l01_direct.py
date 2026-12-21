"""Direct continuous policies over the frozen 576 observation, with independent replay.

Round-1 evidence ruled out one-shot option interventions, so candidates must now be
allowed to act at *every* two-frame decision. This module provides

* deterministic rules (`phi`, `never_bomb`, `bomb_gate`, `margin`) that read only the
  current legal observation and the frozen Phi action, and
* a run + full independent replay auditor that recomputes every action from the
  observation and re-executes it natively.

Nothing here writes game state, grants resources, reads seeds for actions or queries
native futures at inference.
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import STAGE_NAMES, cleared
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

GAME = "/root/v400-data/game"
FRAME_CAP = 180000
KEYS = ("features", "action", "mask", "frame", "stage", "reward",
        "native_deaths_delta", "native_bombs_spent", "native_stage_change")


class Phi:
    """Frozen Phi: 72-way argmax on the masked 522 inputs."""

    label = "phi"

    def act(self, vector, prior, memory, state):
        return int(prior.argmax()), memory


class NeverBomb(Phi):
    label = "never_bomb"

    def act(self, vector, prior, memory, state):
        return int(prior.argmax()) & ~1, memory


class BombGate(Phi):
    """Keep Phi's action, but only allow the bomb bit when the predicted margin is low."""

    def __init__(self, threshold):
        self.threshold = float(threshold)
        self.label = f"bomb_gate_{threshold:+.2f}"

    def act(self, vector, prior, memory, state):
        action = int(prior.argmax())
        candidate = action // 4
        margin = float(vector[339 + 3 * candidate])
        bombs = int(round(float(vector[3]) * 8))
        if bombs <= 0 or margin >= self.threshold:
            action &= ~1
        else:
            action |= 1
        return action, memory


class AddBomb(Phi):
    """Keep Phi's action and additionally bomb when the predicted margin is very low."""

    def __init__(self, threshold):
        self.threshold = float(threshold)
        self.label = f"add_bomb_{threshold:+.2f}"

    def act(self, vector, prior, memory, state):
        action = int(prior.argmax())
        candidate = action // 4
        margin = float(vector[339 + 3 * candidate])
        bombs = int(round(float(vector[3]) * 8))
        if bombs > 0 and margin < self.threshold:
            action |= 1
        return action, memory


class Margin(Phi):
    """Continuous directional override on the native 18x3 forecast block."""

    def __init__(self, threshold, gain, hold):
        self.threshold = float(threshold)
        self.gain = float(gain)
        self.hold = int(hold)
        self.label = f"margin_{threshold:+.2f}_{gain:+.2f}_{hold}"

    def act(self, vector, prior, memory, state):
        action = int(prior.argmax())
        candidate = action // 4
        margins = vector[339:393:3]
        own = float(margins[candidate])
        best = int(margins.argmax())
        held = memory.get("held", -1)
        remaining = memory.get("remaining", 0)
        if remaining > 0 and held >= 0:
            chosen = held
            remaining -= 1
        elif own < self.threshold and margins[best] > own + self.gain:
            chosen = best
            remaining = self.hold - 1
        else:
            chosen = candidate
            remaining = 0
        memory = {"held": chosen if remaining > 0 else -1, "remaining": remaining}
        return chosen * 4 + (action % 4), memory


class Reserve(Phi):
    """Conserve bombs for the subroutines where the real deaths happen.

    `always` stages never bomb. `sub_limits` maps a stage to a subroutine index: while
    the stage's ECL subroutine is below that index the bomb bit is suppressed, so the
    bombs are still available where the measured deaths concentrate.
    """

    def __init__(self, always=(), sub_limits=None):
        self.always = tuple(int(value) for value in always)
        self.sub_limits = dict(sub_limits or {})
        self.label = ("reserve_" + "_".join(str(value) for value in self.always)
                      + "_" + "_".join(f"{key}<{value}" for key, value in sorted(self.sub_limits.items())))

    def act(self, vector, prior, memory, state):
        action = int(prior.argmax())
        stage = int(state["stage"])
        if stage in self.always:
            return action & ~1, memory
        limit = self.sub_limits.get(stage)
        if limit is not None:
            subroutine = int(round(float(vector[402]) * 512))
            if subroutine < limit:
                return action & ~1, memory
        return action, memory


class Station(Phi):
    """Strategic station: hold one fixed direction/focus for a whole ECL subroutine.

    Phi keeps its shooting and bomb bits; only the 18-way direction/focus choice is
    replaced while the named (stage, subroutine) is active. This is the multi-second
    positioning lever that round 1 showed one-shot 8-frame nudges cannot replace.
    """

    def __init__(self, stage, subroutine, candidate):
        self.stage = int(stage)
        self.subroutine = int(subroutine)
        self.candidate = int(candidate)
        self.label = f"station_{stage}_{subroutine}_{candidate}"

    def act(self, vector, prior, memory, state):
        action = int(prior.argmax())
        if int(state["stage"]) == self.stage:
            current = int(round(float(vector[402]) * 512))
            if current == self.subroutine:
                return self.candidate * 4 + (action % 4), memory
        return action, memory


class Approach(Phi):
    """Strategic station: walk to a target point and hold it for a whole ECL subroutine.

    The player position is read from the frozen observation (x[0]*384, x[1]*448, the
    same decode the acceptance audit uses), the movement is one of the 18 frozen
    candidates, and Phi keeps its shooting and bomb bits. Only the direction/focus
    choice is replaced while the named (stage, subroutine) is active.
    """

    def __init__(self, stage, subroutine, target_x, target_y, tolerance):
        self.stage = int(stage)
        self.subroutine = int(subroutine)
        self.target_x = float(target_x)
        self.target_y = float(target_y)
        self.tolerance = float(tolerance)
        self.label = f"approach_{stage}_{subroutine}_{int(target_x)}_{int(target_y)}_{int(tolerance)}"

    @torch.jit.export
    def point(self, vector):
        return 0

    def act(self, vector, prior, memory, state):
        action = int(prior.argmax())
        if int(state["stage"]) != self.stage:
            return action, memory
        if int(round(float(vector[402]) * 512)) != self.subroutine:
            return action, memory
        player_x = float(vector[0]) * 384.0
        player_y = float(vector[1]) * 448.0
        delta_x = self.target_x - player_x
        delta_y = self.target_y - player_y
        horizontal = 0
        vertical = 0
        if abs(delta_x) > self.tolerance:
            horizontal = 1 if delta_x > 0 else -1
        if abs(delta_y) > self.tolerance:
            vertical = 1 if delta_y > 0 else -1
        if horizontal == 0 and vertical == 0:
            return 9 * 4 + (action % 4), memory
        if vertical < 0:
            move = 1 if horizontal == 0 else (8 if horizontal < 0 else 2)
        elif vertical > 0:
            move = 5 if horizontal == 0 else (6 if horizontal < 0 else 4)
        else:
            move = 3 if horizontal > 0 else 7
        return (9 + move) * 4 + (action % 4), memory


class Hold(Phi):
    """Temporal abstraction: re-plan with Phi every `k` decisions, repeat in between.

    k=1 reproduces Phi exactly (regression control). Larger k smooths the
    two-frame bang-bang control law without touching the frozen weights.
    """

    def __init__(self, k):
        self.k = int(k)
        self.label = f"hold_{k}"

    def act(self, vector, prior, memory, state):
        remaining = int(memory.get("remaining", 0))
        if remaining > 0:
            memory["remaining"] = remaining - 1
            return int(memory["action"]), memory
        action = int(prior.argmax())
        return action, {"action": action, "remaining": self.k - 1}


def make_rule(kind, threshold, gain, hold, always=(), sub_limits=None,
              station_stage=4, station_subroutine=62, station_candidate=0,
              target_x=192.0, target_y=400.0, tolerance=6.0, hold_k=1):
    if kind == "phi":
        return Phi()
    if kind == "never_bomb":
        return NeverBomb()
    if kind == "bomb_gate":
        return BombGate(threshold)
    if kind == "add_bomb":
        return AddBomb(threshold)
    if kind == "margin":
        return Margin(threshold, gain, hold)
    if kind == "reserve":
        return Reserve(always, sub_limits)
    if kind == "station":
        return Station(station_stage, station_subroutine, station_candidate)
    if kind == "hold":
        return Hold(hold_k)
    if kind == "approach":
        return Approach(station_stage, station_subroutine, target_x, target_y, tolerance)
    raise ValueError(f"unknown rule {kind}")


def rule_settings(args):
    sub_limits = {}
    for item in args.reserve_sub or []:
        stage, limit = item.split(":")
        sub_limits[int(stage)] = int(limit)
    return {"rule": args.rule, "threshold": args.threshold, "gain": args.gain, "hold": args.hold,
            "reserve_always": list(args.reserve_always or []), "reserve_sub": sub_limits,
            "station_stage": args.station_stage, "station_subroutine": args.station_subroutine,
            "station_candidate": args.station_candidate,
            "target_x": args.target_x, "target_y": args.target_y, "tolerance": args.tolerance,
            "hold_k": args.hold_k}


def campaign(binary, game, folder, seed, rule, cap=FRAME_CAP):
    """Play one natural-start Normal campaign under `rule`; return arrays and record."""
    torch.set_num_threads(1)
    reference = torch.jit.load(str(REFERENCE), map_location="cpu").eval()
    env = CampaignLogicEnv(binary, game, folder)
    rows = {key: [] for key in KEYS}
    try:
        reset = env.reset(seed)
        state, vector, _ = env.observe(2, 0, RECIPE)
        status = env.status()
        assert status["cleared"] == status["practice"] == status["retries"] == 0 and state["stage"] == 0
        cooldown = 0
        visited = [0]
        events = [{"frame": 0, "state": dict(state), "native": dict(status), "event": "start"}]
        memory = {}
        count = 0
        end = "engine_exit"
        while True:
            if count % 32 == 0 and (status["supervisor"] == 9 or status["retry_menu"]):
                end = "game_over" if status["retry_menu"] else "ending_without_verified_clear"
                break
            if env.frames >= cap:
                end = "frame_cap"
                break
            with torch.inference_mode():
                prior = reference(torch.from_numpy(vector[:522]))[0].numpy()
            action, memory = rule.act(vector, prior, memory, state)
            before = state
            observation = vector
            with torch.inference_mode():
                state, vector, cooldown, info, status = env.fast_step(
                    action, action_mask(action), cooldown, RECIPE, 2)
            rows["features"].append(observation)
            rows["action"].append(action)
            rows["mask"].append(action_mask(action))
            rows["frame"].append(env.frames)
            rows["stage"].append(int(before["stage"]))
            rows["reward"].append(0.0)
            rows["native_deaths_delta"].append(max(0.0, state["deaths"] - before["deaths"]))
            rows["native_bombs_spent"].append(max(0.0, before["bombs_remaining"] - state["bombs_remaining"]))
            rows["native_stage_change"].append(int(state["stage"] != before["stage"]))
            count += 1
            if status["stage"] != visited[-1]:
                visited.append(status["stage"])
                events.append({"frame": env.frames, "event": "stage_enter", "state": dict(state),
                               "native": dict(status)})
            if info["terminated"]:
                end = "game_over" if status["retry_menu"] else "engine_exit"
                break
        success = cleared(status, visited)
        if success:
            end = "normal_clear"
        arrays = {key: np.asarray(value) for key, value in rows.items()}
        arrays["reward"] = np.zeros(len(arrays["action"]), np.float32)
        arrays["reward"][-1] = float(success)
        arrays["stochastic"] = np.zeros(len(arrays["action"]), np.int64)
    finally:
        audio = env.audio
        env.close()
    folder = Path(folder)
    np.savez_compressed(folder / "trajectory.npz", **arrays)
    record = {"seed": seed, "mode": "student", "end": end, "normal_cleared": success,
              "visited_stages": visited, "visited_stage_names": [STAGE_NAMES[i] for i in visited],
              "frames": env.frames, "decisions": int(len(arrays["action"])),
              "deaths": state["deaths"], "lives": state["lives_remaining"], "bombs": state["bombs_remaining"],
              "reset_state": reset, "reset_hash": env.reset_reply["hash"], "final_state": state,
              "final_native_status": status, "events": events, "audio": audio,
              "checkpoint_sha256": sha256(REFERENCE), "reference_sha256": sha256(REFERENCE),
              "binary_sha256": sha256(binary), "trajectory_sha256": sha256(folder / "trajectory.npz"),
              "recipe": asdict(RECIPE), "observation_encoder": env.encoder_label, "observation_features": 576,
              "physical_actions": 72, "policy_options": 37, "commitment_frames": 8, "decision_frames": 2,
              "natural_start": True, "warm_prefix": None, "start_stage": 0, "continues": False,
              "reward_version": "terminal_fullNormal_1_else0", "return": float(success),
              "sampling_temperature": 1.0, "sampling_algorithm": "deterministic rule on the current observation",
              "stochastic_decisions": 0, "stage5_state3_ages": [], "rule": rule.label}
    save_json(folder / "episode.json", record)
    return record


def audit(binary, game, source, out, rule):
    """Independently replay every recorded input and recompute every action."""
    source = Path(source)
    record = json.loads((source / "episode.json").read_bytes())
    assert sha256(source / "trajectory.npz") == record["trajectory_sha256"]
    assert record["natural_start"] and record["warm_prefix"] is None and not record["continues"]
    assert record["decision_frames"] == 2 and record["physical_actions"] == 72
    with np.load(source / "trajectory.npz", allow_pickle=False) as data:
        stored = {key: data[key].copy() for key in data.files}
    torch.set_num_threads(1)
    reference = torch.jit.load(str(REFERENCE), map_location="cpu").eval()
    env = CampaignLogicEnv(binary, game, out / "engine")
    try:
        assert env.reset(record["seed"]) == record["reset_state"]
        assert env.reset_reply["hash"] == record["reset_hash"]
        state, vector, _ = env.observe(2, 0, RECIPE)
        cooldown = 0
        memory = {}
        for index in range(len(stored["action"])):
            assert np.array_equal(vector, stored["features"][index]), (index, "independent 576 replay")
            with torch.inference_mode():
                prior = reference(torch.from_numpy(vector[:522]))[0].numpy()
            action, memory = rule.act(vector, prior, memory, state)
            assert action == int(stored["action"][index]), (index, "action recomputation")
            assert action_mask(action) == int(stored["mask"][index]), (index, "mask recomputation")
            state, vector, cooldown, info, status = env.fast_step(
                action, action_mask(action), cooldown, RECIPE, 2)
            assert env.frames == int(stored["frame"][index]), (index, "frame")
        assert state == record["final_state"] and status == record["final_native_status"]
        require_muted = env.audio
    finally:
        env.close()
    result = {"source": str(source), "source_record_sha256": sha256(source / "episode.json"),
              "rule": rule.label, "decisions": len(stored["action"]),
              "normal_cleared": record["normal_cleared"], "all_actual72_inputs_equal": True,
              "all_replayed576_equal": True, "native_final_equal": True,
              "replay_audio": require_muted, "checkpoint_sha256": sha256(REFERENCE),
              "goal_complete": False}
    save_json(out / "verification.json", result)
    return result


def run_one(task):
    binary, game, folder, seed, settings, cap, do_audit = task
    os.environ["SDL_AUDIODRIVER"] = "dummy"
    rule = make_rule(settings["rule"], settings["threshold"], settings["gain"], settings["hold"],
                     settings.get("reserve_always", ()), settings.get("reserve_sub"),
                     settings.get("station_stage", 4), settings.get("station_subroutine", 62),
                     settings.get("station_candidate", 0), settings.get("target_x", 192.0),
                     settings.get("target_y", 400.0), settings.get("tolerance", 6.0),
                     settings.get("hold_k", 1))
    record = campaign(binary, game, folder, seed, rule, cap)
    proof = None
    if do_audit:
        proof = audit(binary, game, folder, Path(folder).parent.parent / "audit" / Path(folder).name,
                      make_rule(settings["rule"], settings["threshold"], settings["gain"], settings["hold"],
                                settings.get("reserve_always", ()), settings.get("reserve_sub"),
                                settings.get("station_stage", 4),
                                settings.get("station_subroutine", 62),
                                settings.get("station_candidate", 0), settings.get("target_x", 192.0),
                     settings.get("target_y", 400.0), settings.get("tolerance", 6.0),
                     settings.get("hold_k", 1)))
    return {"seed": seed, "end": record["end"], "normal_cleared": record["normal_cleared"],
            "frames": record["frames"], "decisions": record["decisions"], "deaths": record["deaths"],
            "lives": record["lives"], "bombs": record["bombs"],
            "audited": bool(proof), "proof_sha256": None if proof is None else sha256(
                Path(folder).parent.parent / "audit" / Path(folder).name / "verification.json")}


def main(args):
    assert os.environ.get("SDL_AUDIODRIVER") == "dummy" and __debug__
    binary = Path(args.binary).resolve()
    assert sha256(binary) == "e941a00379c4cb784afdd3337a8505208221bf49a454c3f1b65e82f2c3c8e3c9"
    assert sha256(REFERENCE) == "e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67"
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    (out / "audit").mkdir()
    settings = rule_settings(args)
    plan = {"ticket": "NS12-DIRECT", "settings": settings, "seeds": list(args.seeds),
            "binary_sha256": sha256(binary), "phi_sha256": sha256(REFERENCE),
            "cap": args.cap, "workers": args.workers, "audit": args.audit,
            "source_sha256": sha256(Path(__file__)), "audio_driver": "dummy",
            "purpose": args.purpose, "goal_complete": False}
    save_json(out / "plan.json", plan)
    started = time.monotonic()
    tasks = [(str(binary), GAME, str(out / "run" / f"campaign-{seed}"), seed, settings, args.cap, args.audit)
             for seed in args.seeds]
    rows = []
    ctx = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as pool:
        for row in pool.map(run_one, tasks):
            rows.append(row)
            save_json(out / "progress.json", {"done": len(rows), "planned": len(tasks),
                                              "seconds": time.monotonic() - started,
                                              "clears": sum(r["normal_cleared"] for r in rows)})
            print("campaign", row["seed"], row["normal_cleared"], row["frames"], row["deaths"], flush=True)
    result = {"settings": settings, "seeds": list(args.seeds),
              "clears": sum(r["normal_cleared"] for r in rows), "roots": len(rows),
              "rows": rows, "seconds": time.monotonic() - started,
              "audited": all(r["audited"] for r in rows) if args.audit else False,
              "goal_complete": False}
    save_json(out / "results.json", result)
    print("direct sweep", settings, result["clears"], "/", result["roots"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--rule", default="phi",
                        choices=("phi", "never_bomb", "bomb_gate", "add_bomb", "margin", "reserve",
                                 "station", "approach", "hold"))
    parser.add_argument("--target-x", type=float, default=192.0)
    parser.add_argument("--target-y", type=float, default=400.0)
    parser.add_argument("--tolerance", type=float, default=6.0)
    parser.add_argument("--hold-k", type=int, default=1)
    parser.add_argument("--station-stage", type=int, default=4)
    parser.add_argument("--station-subroutine", type=int, default=62)
    parser.add_argument("--station-candidate", type=int, default=0)
    parser.add_argument("--reserve-always", type=int, nargs="*")
    parser.add_argument("--reserve-sub", nargs="*", metavar="STAGE:SUB")
    parser.add_argument("--threshold", type=float, default=-0.2)
    parser.add_argument("--gain", type=float, default=0.0)
    parser.add_argument("--hold", type=int, default=2)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--cap", type=int, default=FRAME_CAP)
    parser.add_argument("--binary", type=Path, default=ROOT / ".tmp_v1004_phase_release_20261130/th08-sim")
    parser.add_argument("--purpose", default="continuous direct-policy sweep; not final acceptance")
    main(parser.parse_args())
