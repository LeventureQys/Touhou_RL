"""Collect natural-start Lunatic campaigns and replay the recorded controls."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import asdict
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from tools.rl.lunatic_motion import RECIPES as MOTION_RECIPES, MotionAdvisor
from tools.rl.lunatic_resources import RECIPES, ResourceAdvisor
from tools.rl.v904_logic_learning import Recipe, action_mask, load_policy, save_json
from tools.rl.v912_normal_campaign import STAGE_NAMES, native_status
from touhou_rl.training_arena.logic import LogicEnv, require_muted, sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


DIFFICULTY = 3
ROUTE = (0, 1, 2, 4, 5, 7)
DECISION_FRAMES = 2
MASKS = np.array([action_mask(action) for action in range(72)], dtype=np.uint16)
FROZEN_NORMAL = Path("configs/normal/phase_masked_development.json")
EXPECTED_START = {"stage": 0, "difficulty": DIFFICULTY, "character": 0, "shot_type": 0,
                  "lives_remaining": 2., "bombs_remaining": 3., "player_power": 0., "deaths": 0.}


def read(path):
    return json.loads(path.read_bytes())


def verified_assets(binary, game, reference=None):
    pin = read(FROZEN_NORMAL)
    files = {binary: pin["binary_sha256"], **{game / key: value for key, value in pin["game_assets"].items()}}
    if reference is not None:
        files[reference] = pin["draw_reference_sha256"]
    for path, expected in files.items():
        actual = sha256(path)
        if actual != expected:
            raise ValueError(f"{path} has SHA-256 {actual}; expected {expected}")
    return {str(path.resolve()): digest for path, digest in files.items()}


def verify_state(state, status, *, start=False):
    expected = EXPECTED_START if start else {"difficulty": DIFFICULTY, "character": 0, "shot_type": 0}
    if any(state[key] != value for key, value in expected.items()):
        raise RuntimeError(f"Unexpected Lunatic {'start' if start else 'state'}: {state}")
    if status["practice"] != 0 or status["retries"] != 0 or status["stage"] != state["stage"]:
        raise RuntimeError(f"Unexpected native status: {status}")
    if start and (status["cleared"] or status["retry_menu"]):
        raise RuntimeError(f"Campaign started at a terminal state: {status}")


def is_clear(status, stages):
    return (tuple(stages) == ROUTE and status["stage"] == ROUTE[-1] and status["cleared"] == 1
            and status["supervisor"] == 9 and status["practice"] == status["retries"] == 0)


def record_event(slot, event):
    slot["events"].append({"frame": slot["env"].frames, "event": event,
                           "state": slot["state"], "native": slot["status"]})


def open_slot(env, seed, recipe, options):
    reset = env.reset(seed, difficulty=DIFFICULTY)
    state, obs, _ = env.observe(2, 0, recipe)
    status = env.status()
    verify_state(reset, status, start=True)
    verify_state(state, status, start=True)
    count = (options["cap"] + DECISION_FRAMES - 1) // DECISION_FRAMES
    arrays = {
        "features": np.empty((count, env.observation_size), dtype=np.float32),
        "action": np.empty(count, dtype=np.uint8), "mask": np.empty(count, dtype=np.uint16),
        "frame": np.empty(count, dtype=np.int32), "hash": np.empty(count, dtype=np.uint64),
        "stage": np.empty(count, dtype=np.uint8), "native_stages_after": np.empty(count, dtype=np.uint8),
        "native_lives_after": np.empty(count, dtype=np.float32),
        "native_points_after": np.empty(count, dtype=np.int32),
        "native_deaths_delta": np.empty(count, dtype=np.float32),
        "native_bombs_spent": np.empty(count, dtype=np.float32),
        "native_player_state_after": np.empty(count, dtype=np.uint8),
        "native_stage_frame_after": np.empty(count, dtype=np.int32),
        "stochastic": np.empty(count, dtype=np.bool_), "log_prob": np.empty(count, dtype=np.float32),
    }
    rng_seed = 91200 + seed + options["rng_offset"]
    slot = {"env": env, "seed": seed, "state": state, "status": status, "features": obs,
            "reset": reset, "cooldown": 0, "events": [], "count": 0, "arrays": arrays,
            "rng": torch.Generator().manual_seed(rng_seed), "rng_seed": rng_seed}
    record_event(slot, "start")
    if options.get("prefix_root"):
        restore_prefix(slot, Path(options["prefix_root"]) / f"seed-{seed}", recipe,
                       options.get("prefix_stage"), options.get("prefix_frame"))
    return slot


def restore_prefix(slot, source, recipe, stage, frame):
    env = slot["env"]
    receipt = source / "episode.json"
    trace = source / "trajectory.npz"
    parent = read(receipt)
    if (parent["seed"] != slot["seed"] or parent["reset_state"] != slot["reset"]
            or parent["reset_hash"] != env.reset_reply["hash"] or parent["recipe"] != asdict(recipe)
            or sha256(trace) != parent["trajectory_sha256"]):
        raise ValueError(f"Wrong native prefix for seed {slot['seed']} in {source}")
    with np.load(trace, allow_pickle=False) as data:
        indices = np.flatnonzero(data["frame"] == frame) + 1 if frame is not None else np.flatnonzero(data["stage"] == stage)
        if not len(indices) or not 0 < indices[0] < len(slot["arrays"]["frame"]):
            raise ValueError(f"No usable prefix ending at stage {stage} or frame {frame} in {source}")
        count = int(indices[0])
        if count >= len(data["frame"]):
            raise ValueError(f"Prefix ends after the last actionable observation in {source}")
        frames = data["frame"][:count]
        masks = data["mask"][:count]
        actions = np.repeat(masks, np.diff(np.r_[0, frames]))
        expected = next((ev for ev in parent["events"] if ev["frame"] == len(actions)), None)
        pos = count if expected is not None or count < 3 else count-2
        seq_frames = int(frames[pos-1])
        _, info = env.sequence(actions[:seq_frames])
        if info["terminated"] or env.frames != seq_frames:
            raise RuntimeError(f"Prefix did not reach the expected frame in {source}")
        previous = int(data["action"][pos - 1])
        cooldown = round(float(data["features"][pos, 393]) * 32)
        state, features, _ = env.observe(previous, cooldown, recipe)
        status = env.status()
        for at in range(pos, count):
            action = int(data["action"][at])
            state, features, cooldown, info, status = env.fast_step(action, int(MASKS[action]), cooldown, recipe,
                                                                     int(frames[at])-env.frames)
            if info["terminated"]:
                raise RuntimeError(f"Prefix terminated before its anchor in {source}")
        verify_state(state, status)
        differences = [key for key, value in state.items() if expected and value != expected["state"][key]]
        resources = {"stage": int(data["stage"][count]), "player_state": int(data["native_player_state_after"][count-1]),
                     "lives_remaining": float(data["native_lives_after"][count-1]),
                     "point_items_collected": int(data["native_points_after"][count-1]),
                     "gameplay_frame": int(data["native_stage_frame_after"][count-1])}
        if (set(differences).difference({"stage_generation"}) or (expected and status != expected["native"])
                or any(state[key] != value for key, value in resources.items())
                or not np.array_equal(features, data["features"][count])):
            raise RuntimeError(f"Native prefix differs at frame {env.frames} in {source}: {differences}")
        for key, array in slot["arrays"].items():
            array[:count] = data[key][:count]
    slot.update(state=state, status=status, features=features, cooldown=cooldown, count=count,
                events=[event for event in parent["events"] if event["frame"] <= env.frames],
                prefix={"source": str(source), "source_sha256": sha256(receipt), "frames": env.frames,
                        "decisions": count, "trajectory_sha256": parent["trajectory_sha256"],
                        "stages": [ev["state"]["stage"] for ev in parent["events"] if ev["frame"] <= env.frames],
                        "matching_features": len(features), "observer_field_differences": differences})


def finish_slot(slot, end, checkpoint_sha, recipe, options):
    env = slot["env"]
    env.close()
    require_muted(env.data)
    stages = [ev["state"]["stage"] for ev in slot["events"]]
    trace = env.run_dir / "trajectory.npz"
    np.savez_compressed(trace, **{key: values[:slot["count"]] for key, values in slot["arrays"].items()})
    row = {"seed": slot["seed"], "difficulty": DIFFICULTY, "team": 0, "end": end,
           "cleared": is_clear(slot["status"], stages), "visited": stages,
           "stage_names": [STAGE_NAMES[s] for s in stages], "decisions": slot["count"], "frames": env.frames,
           "events": slot["events"], "reset_state": slot["reset"], "reset_hash": env.reset_reply["hash"],
           "final_state": slot["state"], "final_native_status": slot["status"], "audio": env.audio,
           "checkpoint_sha256": checkpoint_sha, "trajectory_sha256": sha256(trace),
           "recipe": asdict(recipe), "decision_frames": DECISION_FRAMES, "options": options,
           "rng_seed": slot["rng_seed"], "native_prefix": slot.get("prefix")}
    if slot.get("advisors"):
        row["item_advisor"] = {"snapshots": sum(a.observations for a in slot["advisors"].values()),
                               "changed_decisions": sum(a.changes for a in slot["advisors"].values())}
    if slot.get("motion") is not None:
        row["motion_advisor"] = {"queries": slot["motion"].queries, "changed_decisions": slot["motion"].changes}
    save_json(env.run_dir / "episode.json", row)
    print(slot["seed"], end, "→".join(row["stage_names"]), env.frames,
          "deaths", slot["state"]["deaths"], "points", slot["state"]["point_items_collected"], flush=True)
    return row


def collect_batch(binary, game, out, seeds, model, checkpoint_sha, recipe, options):
    cap = options["cap"]
    temperature = options["temperature"]
    results = []
    with ExitStack() as stack:
        envs = [stack.enter_context(PhaseLogicEnv(binary, game, out / f"seed-{seed}")) for seed in seeds]
        with ThreadPoolExecutor(max_workers=len(seeds)) as workers:
            pending = [workers.submit(open_slot, env, seed, recipe, options)
                       for env, seed in zip(envs, seeds, strict=True)]
            active = [job.result() for job in pending]
        item_route = options.get("item_route") or {}
        all_recipes = {name for name in (options.get("items"), *item_route.values()) if name}
        if all_recipes:
            for slot in active:
                slot["advisors"] = {name: ResourceAdvisor(RECIPES[name]) for name in all_recipes}
        motion_recipe = options.get("motion")
        if motion_recipe:
            for slot in active:
                slot["motion"] = MotionAdvisor(MOTION_RECIPES[motion_recipe], options["motion_from_stage"],
                                                options["motion_phases"])
        while active:
            features = torch.from_numpy(np.stack([slot["features"] for slot in active]))
            with torch.inference_mode():
                logits, _ = model(features)
                top = logits.topk(2).values
                for i in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                    logits[i] = model(features[i])[0]
                if all_recipes:
                    for i, slot in enumerate(active):
                        name = item_route.get(str(slot["state"]["stage"]), options.get("items"))
                        if name:
                            advisor = slot["advisors"][name]
                            logits[i] = advisor.adjust(slot["env"], slot["state"], slot["features"], logits[i])
                if motion_recipe:
                    for i, slot in enumerate(active):
                        logits[i] = slot["motion"].adjust(slot["state"], slot["features"], logits[i])
                actions = logits.argmax(-1).tolist()
                log_probs = [0.] * len(active)
                stochastic = [temperature > 0 and slot["state"]["player_state"] == 0
                              and slot["state"]["stage"] >= options["sample_from_stage"] for slot in active]
                if any(stochastic):
                    distribution = (logits / temperature).log_softmax(-1)
                    for i, slot in enumerate(active):
                        if stochastic[i]:
                            actions[i] = int(torch.multinomial(distribution[i].exp(), 1, generator=slot["rng"]))
                            log_probs[i] = float(distribution[i, actions[i]])
                if options.get("macro"):
                    first, length, movement = options["macro"]
                    for i, slot in enumerate(active):
                        if first <= slot["env"].frames < first + length:
                            actions[i] = movement * 4 + actions[i] % 4
            pending = [slot["env"].submit_fast_step(action, int(MASKS[action]), slot["cooldown"], recipe,
                                                    min(DECISION_FRAMES, cap - slot["env"].frames))
                       for slot, action in zip(active, actions, strict=True)]
            remaining = []
            for slot, action, ticket, sampled, log_prob in zip(active, actions, pending, stochastic, log_probs, strict=True):
                env, before = slot["env"], slot["state"]
                state, following, cooldown, info, status = env.receive_fast_step(ticket)
                data = (slot["features"], action, MASKS[action], env.frames, int(info["reply"]["hash"], 16),
                        before["stage"], state["stage"], state["lives_remaining"], state["point_items_collected"],
                        max(0., state["deaths"] - before["deaths"]),
                        max(0., before["bombs_remaining"] - state["bombs_remaining"]),
                        state["player_state"], state["gameplay_frame"], sampled, log_prob)
                for key, value in zip(slot["arrays"], data, strict=True):
                    slot["arrays"][key][slot["count"]] = value
                slot.update(state=state, status=status, count=slot["count"] + 1,
                            features=following, cooldown=cooldown)
                if state["stage"] != before["stage"]:
                    verify_state(state, status)
                    record_event(slot, "stage_enter")
                    save_json(env.run_dir / "progress.json", {
                        "frame": env.frames, "entries": slot["events"], "seed": slot["seed"],
                    })
                end = None
                if status["supervisor"] == 9:
                    end = "lunatic_clear" if is_clear(status, [ev["state"]["stage"] for ev in slot["events"]]) else "other_ending"
                elif status["retry_menu"]:
                    end = "game_over"
                elif info["terminated"]:
                    raise RuntimeError(f"Engine exited without a native ending: {state}, {status}")
                elif env.frames >= cap:
                    end = "frame_cap"
                if end:
                    verify_state(state, status)
                    results.append(finish_slot(slot, end, checkpoint_sha, recipe, options))
                else:
                    remaining.append(slot)
            active = remaining
    return sorted(results, key=lambda row: row["seed"])


def collect(args):
    if len(set(args.seeds)) != len(args.seeds) or not all(0 <= seed <= 65535 for seed in args.seeds):
        raise ValueError("Seeds must be distinct 16-bit integers")
    if args.cap < 1 or args.batch < 1 or not np.isfinite(args.temperature) or args.temperature < 0:
        raise ValueError("Invalid collection limit or temperature")
    if args.purpose == "evaluation" and (args.temperature or args.prefix_root or args.macro):
        raise ValueError("Evaluation must start naturally and use deterministic online decisions")
    if bool(args.prefix_root) != (args.prefix_stage is not None or args.prefix_frame is not None):
        raise ValueError("A training prefix requires both a recorded root and an anchor stage or frame")
    if args.macro:
        first, length, movement = args.macro
        if first < 0 or not 0 < length <= 96 or not 0 <= movement < 18 or args.temperature:
            raise ValueError("Macro probes need a nonnegative onset, at most 96 frames, one legal move, and no sampling")
    assets = verified_assets(args.binary, args.game)
    checkpoint_sha = sha256(args.checkpoint)
    model = load_policy(args.checkpoint)
    if (model.input_features, model.uses_custom_lasers, model.motion_delay_frames) != (522, True, 1):
        raise ValueError("Checkpoint must use the verified 522-feature PhaseLogicEnv interface")
    recipe = Recipe(**read(FROZEN_NORMAL)["recipe"])
    options = {key: getattr(args, key) for key in ("cap", "temperature", "sample_from_stage", "rng_offset",
               "purpose", "items", "motion", "motion_from_stage", "motion_phases", "macro")}
    if args.item_route:
        route = read(args.item_route)
        if not isinstance(route, dict) or any(key not in map(str, ROUTE) or val not in (*RECIPES, None)
                                               for key, val in route.items()):
            raise ValueError("Item route must map native stage indices to collection recipes or null")
        options.update(item_route=route, item_route_sha256=sha256(args.item_route))
    if args.prefix_root:
        options.update(prefix_root=str(args.prefix_root), prefix_stage=args.prefix_stage, prefix_frame=args.prefix_frame)
    start_run(args, assets, {"checkpoint_sha256": checkpoint_sha, "recipe": asdict(recipe), "options": options})
    rows = []
    for at in range(0, len(args.seeds), args.batch):
        rows.extend(collect_batch(args.binary, args.game, args.out, args.seeds[at:at+args.batch],
                                  model, checkpoint_sha, recipe, options))
        save_json(args.out / "results.json", {"episodes": rows, "clears": sum(row["cleared"] for row in rows),
                                             "decisions": sum(row["decisions"] for row in rows),
                                             "finished_at": time.strftime("%Y-%m-%dT%H:%M:%S%z")})


def replay_trace(binary, game, out, row, masks, expected_stages):
    start = 0
    hashes = []
    stages = []
    with LogicEnv(binary, game, out) as env:
        reset = env.reset(row["seed"], difficulty=DIFFICULTY)
        if reset != row["reset_state"] or env.reset_reply["hash"] != row["reset_hash"]:
            raise RuntimeError(f"Replay start differs in {out}")
        for frame, stage in expected_stages:
            state, info = env.sequence(masks[start:frame])
            status = native_status(env)
            verify_state(state, status)
            if env.frames != frame or state["stage"] != stage:
                raise RuntimeError(f"Replay transition differs in {out} at {frame}")
            hashes.append(info["hashes"])
            stages.append(stage)
            start = frame
    hashes = np.concatenate(hashes)
    verify_state(state, status)
    if status != row["final_native_status"] or is_clear(status, [0, *stages[:-1]]) != row["cleared"]:
        raise RuntimeError(f"Replay terminal differs in {out}: {status}")
    if any(value != row["final_state"][key] for key, value in state.items() if key != "stage_generation"):
        raise RuntimeError(f"Replay final tracked state differs in {out}")
    np.save(out / "hashes.npy", hashes)
    return {"status": status, "audio": env.audio, "frames": len(hashes), "transitions": stages[:-1],
            "trace_sha256": sha256(out / "hashes.npy")}, hashes


def replay_decisions(binary, game, out, row, masks, frames, hashes):
    """Match the online observer's cadence to preserve its stage RNG counter origin."""
    with LogicEnv(binary, game, out) as env:
        reset = env.reset(row["seed"], difficulty=DIFFICULTY)
        if reset != row["reset_state"] or env.reset_reply["hash"] != row["reset_hash"]:
            raise RuntimeError(f"Replay start differs in {out}")
        cap = row["options"]["cap"]
        for i, (mask, frame, expected) in enumerate(zip(masks, frames, hashes, strict=True)):
            state, info = env.step(int(mask), min(DECISION_FRAMES, cap-env.frames))
            if env.frames != frame or int(info["reply"]["hash"], 16) != int(expected):
                raise RuntimeError(f"Same-cadence replay differs at decision {i}, frame {frame} in {out}")
        status = native_status(env)
        verify_state(state, status)
        if status != row["final_native_status"] or state != row["final_state"]:
            raise RuntimeError(f"Same-cadence terminal differs in {out}")
    return {"frames": env.frames, "decisions": len(frames), "audio": env.audio, "status": status}


def replay(args):
    row = read(args.episode / "episode.json")
    trace = args.episode / "trajectory.npz"
    if row["difficulty"] != DIFFICULTY or sha256(trace) != row["trajectory_sha256"]:
        raise ValueError("Lunatic episode identity differs")
    assets = verified_assets(args.binary, args.game, args.reference)
    start_run(args, assets, {"seed": row["seed"], "trajectory_sha256": row["trajectory_sha256"],
                             "source_episode_sha256": sha256(args.episode / "episode.json")})
    with np.load(trace, allow_pickle=False) as data:
        frames = data["frame"]
        if not np.array_equal(MASKS[data["action"]], data["mask"]):
            raise ValueError("Recorded decisions differ from their input masks")
        masks = data["mask"]
        hashes = data["hash"]
        repeated = np.repeat(masks, np.diff(np.r_[0, frames]))
    stages = [(ev["frame"], ev["state"]["stage"]) for ev in row["events"][1:]]
    stages.append((row["frames"], row["final_state"]["stage"]))
    runs = {"headless": args.binary}
    if args.reference:
        runs["draw"] = args.reference
    results, traces = {}, {}
    with ThreadPoolExecutor(max_workers=len(runs)+1) as threads:
        cadence = None if row.get("native_prefix") else threads.submit(
            replay_decisions, args.binary, args.game, args.out / "online-cadence", row, masks, frames, hashes)
        jobs = {label: threads.submit(replay_trace, binary, args.game, args.out / label, row, repeated, stages)
                for label, binary in runs.items()}
        for label, job in jobs.items():
            results[label], traces[label] = job.result()
        online = cadence.result() if cadence else None
    if "draw" in traces and not np.array_equal(traces["headless"], traces["draw"]):
        raise RuntimeError("Headless and rendering-reference frame hashes differ")
    save_json(args.out / "verification.json", {"seed": row["seed"], "cleared": row["cleared"],
        "recorded_decision_hashes_matched": online["decisions"] if online else None,
        "online_cadence": online, "replays": results,
        "frame_hashes_matched_between_builds": len(repeated) if args.reference else None})


def start_run(args, assets, extra):
    args.out.mkdir(parents=True, exist_ok=False)
    sources = set(read(FROZEN_NORMAL)["source_sha256"]) | {
        str(Path(__file__).resolve()), "tools/rl/lunatic_resources.py", "tools/rl/lunatic_motion.py"}
    save_json(args.out / "plan.json", {"host": platform.node(), "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "git_head": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "cwd": str(Path.cwd()), "command": [sys.executable, "-B", "-m", "tools.rl.lunatic_campaign", *sys.argv[1:]],
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
        "assets": assets, "source_sha256": {path: sha256(path) for path in sorted(sources)},
        "normal_config_sha256": sha256(FROZEN_NORMAL), "difficulty": DIFFICULTY, "route": ROUTE,
        "audio_driver": os.environ["SDL_AUDIODRIVER"], **extra})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    collect_parser = sub.add_parser("collect")
    replay_parser = sub.add_parser("replay")
    for command in (collect_parser, replay_parser):
        for name in ("binary", "game", "out"):
            command.add_argument("--" + name, type=Path, required=True)
    collect_parser.add_argument("--checkpoint", type=Path, required=True)
    collect_parser.add_argument("--seeds", type=int, nargs="+", required=True)
    collect_parser.add_argument("--purpose", choices=("training", "evaluation"), required=True)
    collect_parser.add_argument("--cap", type=int, default=220000)
    collect_parser.add_argument("--batch", type=int, default=8)
    collect_parser.add_argument("--temperature", type=float, default=0.)
    collect_parser.add_argument("--sample-from-stage", type=int, choices=tuple(STAGE_NAMES), default=0)
    collect_parser.add_argument("--rng-offset", type=int, default=0)
    collect_parser.add_argument("--items", choices=tuple(RECIPES))
    collect_parser.add_argument("--item-route", type=Path)
    collect_parser.add_argument("--prefix-root", type=Path)
    prefix = collect_parser.add_mutually_exclusive_group()
    prefix.add_argument("--prefix-stage", type=int, choices=ROUTE[1:])
    prefix.add_argument("--prefix-frame", type=int)
    collect_parser.add_argument("--motion", choices=tuple(MOTION_RECIPES))
    collect_parser.add_argument("--motion-from-stage", type=int, choices=ROUTE, default=7)
    collect_parser.add_argument("--motion-phases", type=int, nargs="*", default=[])
    collect_parser.add_argument("--macro", type=int, nargs=3, metavar=("FRAME", "LENGTH", "MOVEMENT"))
    replay_parser.add_argument("--episode", type=Path, required=True)
    replay_parser.add_argument("--reference", type=Path)
    args = parser.parse_args()
    if os.environ.get("SDL_AUDIODRIVER") != "dummy":
        raise RuntimeError("Set SDL_AUDIODRIVER=dummy before starting a campaign")
    torch.set_num_threads(1)
    (collect if args.command == "collect" else replay)(args)


if __name__ == "__main__":
    main()
