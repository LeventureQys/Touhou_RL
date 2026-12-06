"""Continuous, natural-resource Normal campaigns on the headless native engine."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import Recipe, action_mask, features, load_policy, save_json, teacher_action
from touhou_rl.training_arena.logic import LogicEnv, sha256
from touhou_rl.v400.gym.protocol import _parse

STAGE_NAMES = {0: "1", 1: "2", 2: "3", 3: "4A", 4: "4B", 5: "5", 6: "6A", 7: "6B", 8: "Extra"}
FULL_FEATURES = 339


def campaign_features(state, world, previous):
    base, physical = features(state, world, previous)
    player, positions, velocity, radius = physical
    stages = np.eye(9, dtype=np.float32)[int(state["stage"])]
    clocks = np.array((min(state["gameplay_frame"], 24000)/24000, state["clock_time"]/12), dtype=np.float32)
    threats = np.zeros((12, 6), dtype=np.float32)
    if len(positions):
        delta = positions-player
        future = delta[None]+np.array((0, 8, 16, 24), dtype=np.float32)[:, None, None]*velocity
        order = np.argsort((future**2).sum(-1).min(0), kind="stable")[:12]
        threats[:len(order)] = np.column_stack((delta[order]/192, velocity[order]/6, radius[order]/12, np.ones(len(order))))
    beams = np.zeros((8, 9), dtype=np.float32)
    lasers = sorted(world.lasers, key=lambda item: (item.position[0]-player[0])**2+(item.position[1]-player[1])**2)[:8]
    for i, beam in enumerate(lasers):
        beams[i] = ((beam.position[0]-player[0])/384, (beam.position[1]-player[1])/448,
                    np.sin(beam.angle), np.cos(beam.angle), beam.start_offset/448, beam.end_offset/448,
                    beam.current_width/32, float(beam.carries_hitbox), 1)
    bodies = np.zeros((4, 6), dtype=np.float32)
    enemies = sorted((enemy for enemy in world.enemies if enemy.has_collision),
                     key=lambda item: sum((a-b)**2 for a,b in zip((item.world_position or item.position)[:2], player)))[:4]
    for i, enemy in enumerate(enemies):
        xy = (enemy.world_position or enemy.position)[:2]
        bodies[i] = ((xy[0]-player[0])/384, (xy[1]-player[1])/448,
                     (enemy.hitbox_width or 0)/384, (enemy.hitbox_height or 0)/448, 1, 1)
    return np.concatenate((base, stages, clocks, threats.ravel(), beams.ravel(), bodies.ravel())), physical


def native_status(env):
    env.disconnect()
    reply = _parse(env.client.request("SIMSTATUS"))
    if reply.get("simstatus") != "1":
        raise RuntimeError(f"native campaign status unavailable: {reply}")
    return {key: int(value) for key, value in reply.items() if not key.startswith("_")}


def cleared(status, visited):
    return (status["cleared"] == 1 and status["stage"] in (6, 7) and
            status["supervisor"] == 9 and status["practice"] == 0 and status["retries"] == 0 and
            {0, 1, 2, 5}.issubset(visited) and bool({3, 4}.intersection(visited)))


def episode(job):
    binary, game, folder, seed, checkpoint, mode, recipe, cap, start_stage, *options = job
    decision_frames = options[0] if options else 4
    use_risk = options[1] if len(options) > 1 else False
    temperature = float(options[2]) if len(options) > 2 else 1.
    sample_from_stage = options[3] if len(options) > 3 else None
    prefix_folder = Path(options[4]) if len(options) > 4 and options[4] else None
    sampling_rng_seed = int(options[5]) if len(options)>5 else 91200+seed
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("sampling temperature must be finite and positive")
    torch.set_num_threads(1)
    torch.manual_seed(sampling_rng_seed)
    model = load_policy(checkpoint) if checkpoint else None
    use_custom_lasers = bool(getattr(model,"uses_custom_lasers",False))
    motion_delay = int(getattr(model,"motion_delay_frames",0))
    if use_custom_lasers:
        from touhou_rl.training_arena.custom_lasers import action_observations as custom_observations
    from tools.rl.v915_normal_risk import action_observations as ordinary_observations
    def risk_observations(state,world,physical,recipe,cooldown):
        if motion_delay and int(state["stage"])>=3:
            if motion_delay!=1:raise ValueError("unsupported action delay")
            from touhou_rl.training_arena.phase_risk import action_observations as phase_observations
            return phase_observations(env,state,world,physical,recipe,cooldown,previous,use_custom_lasers)
        return custom_observations(env,state,world,physical,recipe,cooldown) if use_custom_lasers else ordinary_observations(state,world,physical,recipe,cooldown)
    directory = Path(folder)
    started = time.perf_counter()
    samples, events, visited, utilities = [], [], [start_stage], []
    previous, cooldown, total_deaths, total_reward = 2, 0, 0., 0.
    with LogicEnv(binary, game, directory) as env:
        state = env.reset(seed, stage=start_stage)
        reset_state, reset_hash = dict(state), env.reset_reply["hash"]
        status = native_status(env)
        planner = None
        if mode == "planner":
            from tools.rl.v929_normal_mpc import NativePlanner
            planner = NativePlanner(env)
        assert status["cleared"] == 0 and status["practice"] == 0 and status["retries"] == 0
        end, progress = "frame_cap", 0
        events.append({"frame": 0, "state": dict(state), "native": dict(status), "event": "start"})
        prefix_record = None
        if prefix_folder is not None:
            prefix_record = json.loads((prefix_folder/"metadata.json").read_text())
            assert prefix_record["seed"] == seed and prefix_record["reset_hash"] == reset_hash
            assert sha256(prefix_folder/"prefix.npy") == prefix_record["prefix_sha256"]
            assert sha256(prefix_folder/"expected_observation.npy") == prefix_record["observation_sha256"]
            state, prefix_info = env.sequence(np.load(prefix_folder/"prefix.npy",allow_pickle=False))
            assert env.frames == prefix_record["frames"] and not prefix_info["terminated"]
            previous, cooldown = prefix_record["previous"], prefix_record["cooldown"]
            vector, physical = campaign_features(state,env.hazards(),previous)
            extra,_ = ordinary_observations(state,env.hazards(),physical,recipe,cooldown)
            assert np.allclose(np.r_[vector,extra],np.load(prefix_folder/"expected_observation.npy"),atol=1e-6,rtol=0)
            events = [event for event in prefix_record["events"]]
            visited = [int(event["state"]["stage"]) for event in events]
            assert visited[0] == 0 and {0,1,2}.issubset(visited) and int(state["stage"]) in (3,4)
            total_deaths = state["deaths"]
            status = native_status(env)
            events.append({"frame":env.frames,"event":"verified_native_prefix","state":dict(state),"native":dict(status)})
        prefix_decisions = prefix_record["source_decisions"] if prefix_record else 0
        while env.frames < cap:
            if not (len(samples)+prefix_decisions) % 32 or int(state["stage"]) != visited[-1]:
                status = native_status(env)
                if status["stage"] != visited[-1]:
                    visited.append(status["stage"])
                    progress += 1
                    events.append({"frame": env.frames, "event": "stage_enter", "state": dict(state), "native": dict(status)})
                    save_json(directory / "progress.json", {"seed": seed, "visited": visited, "events": events})
                    print("campaign stage", seed, mode, STAGE_NAMES.get(status["stage"]), "lives", state["lives_remaining"], flush=True)
                if status["supervisor"] == 9:
                    end = "normal_clear" if cleared(status, visited) else "ending_without_verified_clear"
                    break
                if status["retry_menu"]:
                    end = "game_over"
                    break
            world = env.hazards()
            if world.frame != state["frame"]:
                raise RuntimeError("state and hazards have different frame identity")
            vector, physical = campaign_features(state, world, previous)
            if use_risk or int(getattr(model, "input_features", 160)) > FULL_FEATURES:
                extra, utility = risk_observations(state, world, physical, recipe, cooldown)
                vector = np.concatenate((vector, extra))
                utilities.append(utility)
                candidate = int(utility.argmax())
                dangerous = extra[candidate*3] < (recipe.bomb_margin-recipe.margin)/16
                bomb_label = int(cooldown == 0 and state["bombs_remaining"] > 0 and
                                 (state["player_state"] == 2 or (state["player_state"] == 0 and dangerous)))
                shoot_label = int((state["frame"]//4+1)%24 != 0)
                label = candidate*4+shoot_label*2+bomb_label
            else:
                label = teacher_action(state, world, physical, recipe, cooldown)
            logprob = value = 0.
            stochastic = bool(mode == "sample" and (sample_from_stage is None or
                              (int(state["stage"]) >= sample_from_stage and state["player_state"] == 0)))
            if model is None:
                action = label
            else:
                with torch.inference_mode():
                    width = int(getattr(model, "input_features", 160))
                    logits, predicted = model(torch.from_numpy(vector[:width]))
                    distribution = Categorical(logits=logits/temperature if stochastic else logits)
                    action = int(distribution.sample()) if stochastic else int(logits.argmax())
                    logprob, value = float(distribution.log_prob(torch.tensor(action))), float(predicted)
                    if mode == "sample" and not stochastic:
                        logprob = 0.
            if planner is not None:
                action = planner.act(state, vector, action)
                label = action
                logprob = float(distribution.log_prob(torch.tensor(action)))
            before = state
            mask = action_mask(action)
            state, info = env.step(mask, min(decision_frames, cap-env.frames))
            cooldown = max(0, cooldown-info["advanced"])
            if action % 2 and before["bombs_remaining"] > 0:
                cooldown = 32
            died = max(0, state["deaths"] - before["deaths"])
            spent = max(0, before["bombs_remaining"] - state["bombs_remaining"])
            stage_changed = int(state["stage"]) != int(before["stage"])
            reward = .00001 * info["advanced"] - 3*died - .03*spent + 10*stage_changed
            total_deaths += died
            total_reward += reward
            samples.append((vector, action, label, logprob, value, reward, mask, env.frames, int(before["stage"]), stochastic, died, spent, stage_changed))
            previous = action
            if info["terminated"]:
                status = native_status(env)
                end = "normal_clear" if cleared(status, visited) else "game_over" if status["retry_menu"] else "engine_exit"
                break
        status = native_status(env)
        if status["supervisor"] == 9 and cleared(status, visited):
            end = "normal_clear"
        bootstrap = 0.
        if end == "frame_cap" and model is not None:
            terminal_world = env.hazards()
            terminal_vector, terminal_physical = campaign_features(state,terminal_world,previous)
            if use_risk or int(getattr(model,"input_features",160)) > FULL_FEATURES:
                terminal_extra,_ = risk_observations(state,terminal_world,terminal_physical,recipe,cooldown)
                terminal_vector = np.r_[terminal_vector,terminal_extra]
            with torch.inference_mode():
                bootstrap = float(model(torch.from_numpy(terminal_vector[:int(getattr(model,"input_features",160))]))[1])
            np.save(directory/"bootstrap_observation.npy",terminal_vector)
        terminal_bonus = 100. if end == "normal_clear" else -8. if end != "frame_cap" else 0.
        total_reward += terminal_bonus
        if samples:
            terminal_row = list(samples[-1])
            terminal_row[5] += terminal_bonus
            samples[-1] = tuple(terminal_row)
        result = {"seed": seed, "mode": mode, "end": end, "normal_cleared": end == "normal_clear",
                  "cleared": end == "normal_clear", "visited_stages": visited,
                  "visited_stage_names": [STAGE_NAMES[stage] for stage in visited], "frames": env.frames,
                  "decisions": len(samples), "deaths": total_deaths, "lives": state["lives_remaining"],
                  "bombs": state["bombs_remaining"], "return": total_reward, "final_state": state,
                  "final_native_status": status, "events": events, "reset_state": reset_state,
                  "reset_hash": reset_hash, "reset_attempts": env.reset_attempts, "audio": env.audio,
                  "checkpoint_sha256": sha256(checkpoint) if checkpoint else None,
                  "recipe": asdict(recipe), "start_stage": start_stage,
                  "observation_features": len(vector), "decision_frames": decision_frames,
                  "custom_lasers_observation":use_custom_lasers,
                  "motion_delay_compensation":motion_delay,
                  "sampling_temperature": temperature, "sample_from_stage": sample_from_stage,
                  "sampling_rng_seed":sampling_rng_seed,
                  "stochastic_decisions": sum(int(row[9]) for row in samples),
                  "bootstrap": bootstrap,
                  "warm_prefix": {"folder":str(prefix_folder),"metadata_sha256":sha256(prefix_folder/"metadata.json"),
                                  "frames":prefix_record["frames"]} if prefix_record else None,
                  "reward_version": "native_progress_death_resource_plus_terminal_v2",
                  "action_source": "native rollout planner with neural prior" if planner else "neural policy" if model else "geometric teacher",
                  "log_prob_semantics": "neural prior probability; not planner behavior probability" if planner else "neural policy probability",
                  "termination_rule": "native final cleared flag AND Ending state AND full natural stage path; otherwise native game-over/exit or explicit cap"}
        if planner is not None:
            planner.close()
    arrays = {key: np.array([row[i] for row in samples]) for i, key in enumerate(
              ("features", "action", "teacher", "log_prob", "value", "reward", "mask", "frame", "stage", "stochastic",
               "native_deaths_delta", "native_bombs_spent", "native_stage_change"))}
    if utilities:
        arrays["teacher_movement_value"] = np.stack(utilities)
    np.savez_compressed(directory / "trajectory.npz", **arrays)
    result.update(trajectory_sha256=sha256(directory / "trajectory.npz"), seconds=time.perf_counter()-started)
    save_json(directory / "episode.json", result)
    print("campaign end", seed, mode, end, result["visited_stage_names"], env.frames, "deaths", total_deaths, flush=True)
    return result


def summary(rows):
    return {"campaigns": len(rows), "normal_clears": sum(row["normal_cleared"] for row in rows),
            "furthest_stages": [row["visited_stage_names"][-1] for row in rows],
            "deaths": sum(row["deaths"] for row in rows), "frames": sum(row["frames"] for row in rows)}


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    recipe = Recipe(horizon=16, margin=4., aim=.04, target_y=args.target_y, bomb_margin=-2.)
    plan = {"binary": str(args.binary), "binary_sha256": sha256(args.binary), "seeds": args.seeds,
            "checkpoint": str(args.checkpoint) if args.checkpoint else None,
            "checkpoint_sha256": sha256(args.checkpoint) if args.checkpoint else None,
            "cap": args.cap, "teacher_recipe": asdict(recipe), "start_stage": args.stage,
            "decision_frames": args.decision_frames, "with_risk": args.with_risk,
            "sampling_temperature": args.temperature, "sample_from_stage": args.sample_from_stage,
            "difficulty": "Normal", "resources": "native, no continues, no stage resets", "team": 0,
            "goal": "complete continuous Normal main campaign", "mode": args.mode}
    save_json(args.out / "plan.json", plan)
    jobs = [(str(args.binary), str(args.game), str(args.out / f"campaign-{seed}"), seed,
             str(args.checkpoint) if args.checkpoint else None, args.mode, recipe, args.cap, args.stage,
             args.decision_frames, args.with_risk, args.temperature,
             *([args.sample_from_stage] if args.sample_from_stage is not None else []) ) for seed in args.seeds]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(episode, jobs))
    save_json(args.out / "results.json", {"plan": plan, "episodes": rows, "summary": summary(rows)})
    print("campaign panel", summary(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("binary", "game", "out"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--seeds", type=int, nargs="+", default=[27000, 27001])
    parser.add_argument("--mode", choices=("student", "sample", "teacher", "planner"), default="student")
    parser.add_argument("--stage", type=int, default=0)
    parser.add_argument("--cap", type=int, default=180000)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--decision-frames", type=int, choices=(2, 4), default=4)
    parser.add_argument("--with-risk", action="store_true")
    parser.add_argument("--target-y", type=float, default=368.)
    parser.add_argument("--temperature", type=float, default=1.)
    parser.add_argument("--sample-from-stage", type=int, choices=range(9))
    main(parser.parse_args())
