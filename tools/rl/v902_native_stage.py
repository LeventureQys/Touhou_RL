"""Audit, train and evaluate the installed first-stage engine environment."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v900_th08_pixel_transfer import sha, atomic_json
from tools.rl.v901_rescue_student import RescueStudent
from touhou_rl.training_arena.native_stage import NativeStageEnv, small_visual

PROFILES = ((.10, .45), (.05, .30), (.16, .55), (.05, .70), (.20, .45))
MACRO_DECISIONS = 64


class StageActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.Sequential(nn.Linear(256, 64), nn.Tanh())
        self.policy = nn.Linear(64, len(PROFILES))
        self.value = nn.Linear(64, 1)
        nn.init.zeros_(self.policy.weight)
        nn.init.zeros_(self.policy.bias)
        with torch.no_grad():
            self.policy.bias[0] = 1.5

    def forward(self, screen):
        features = self.hidden(screen)
        return self.policy(features), self.value(features).squeeze(-1)


def load_parent(path):
    model = RescueStudent().eval()
    meta = json.loads((path.parent / "training.json").read_text())
    expected = next(row["sha256"] for row in meta["models"] if row["arm"] == path.stem.rsplit("_", 1)[0])
    if sha(path) != expected:
        raise ValueError("parent checkpoint identity mismatch")
    model.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return model


def run_episode(job):
    engine, game, parent, folder, seed, weights, sample, cap = job
    torch.set_num_threads(1)
    torch.manual_seed(seed + 90200)
    actor = StageActor().eval()
    if weights is not None:
        actor.load_state_dict(torch.load(weights, weights_only=True, map_location="cpu"))
    model = load_parent(Path(parent))
    path = Path(folder)
    started = time.perf_counter()
    trajectories, terms = [], {}
    with NativeStageEnv(engine, game, path, max_frames=cap) as env:
        obs, _ = env.reset(seed)
        terminated = truncated = False
        reward_sum = 0.
        while not (terminated or truncated):
            visual = torch.from_numpy(small_visual(obs))
            with torch.inference_mode():
                logits, value = actor(visual)
                distribution = Categorical(logits=logits)
                action = int(distribution.sample()) if sample else int(logits.argmax())
                log_prob = float(distribution.log_prob(torch.tensor(action)))
            move_cost, bomb_risk = PROFILES[action]
            model.movement_cost.fill_(move_cost)
            model.bomb_risk.fill_(bomb_risk)
            reward = 0.
            for _ in range(MACRO_DECISIONS):
                with torch.inference_mode():
                    cand, bomb = model.act(*(torch.from_numpy(obs[key][None]).float()
                                             for key in ("play", "hud", "act_hist")))
                obs, received, terminated, truncated, info = env.step(cand * 2 + bomb)
                reward += received
                for key, amount in info["native_reward"].items():
                    terms[key] = terms.get(key, 0.) + amount
                if terminated or truncated:
                    break
            trajectories.append({"visual": visual.tolist(), "action": action, "log_prob": log_prob,
                                 "value": float(value), "reward": reward})
            reward_sum += reward
        bootstrap = float(actor(torch.from_numpy(small_visual(obs)))[1].detach()) if truncated else 0.
        record = {**env.info(), "audio": env.audio, "seed": seed, "return": reward_sum,
                  "reward": terms, "bootstrap": bootstrap, "macros": len(trajectories),
                  "parent_sha256": sha(Path(parent)), "actor_sha256": sha(Path(weights)) if weights else None}
    record["audio"] = env.audio
    record["seconds"] = time.perf_counter() - started
    record["frame_log_sha256"] = sha(path / "frames.jsonl")
    atomic_json(path / "episode.json", record)
    atomic_json(path / "rollout.json", trajectories)
    print(seed, "sample" if sample else "greedy", record["end"], record["frames"],
          record["deaths"], round(record["seconds"], 1), flush=True)
    return record, trajectories


def audit_environment(args):
    from tools.rl.v400_student_eval import DecisionLog
    from tools.rl.v901_stage_eval import run_episode as reference
    from tools.rl.v900_th08_pixel_transfer import prepare_game, audit
    from tools.rl import v400_make_cfg
    from touhou_rl.v400.gym.protocol import HarnessClient

    episode, _ = run_episode((str(args.engine), str(args.game), str(args.parent),
                              str(args.out / "native"), 20000, None, False, 256))
    data = args.out / "reference-game"
    prepare_game(data, args.game)
    (data / "th08.cfg").write_bytes(v400_make_cfg.build())
    audio = [audit(data)]
    with DecisionLog(args.out / "reference.jsonl") as log:
        result = reference(engine=str(args.engine), data_dir=str(data), checkpoint_path=str(args.parent),
                           model=load_parent(args.parent), seed=20000, stage=0, difficulty="normal",
                           max_frames=256, shm_name="stage1_reference_902", decision_log=log,
                           stop_on_death=False, shoot_pulse_decisions=48)
    audio.append(audit(data))
    raw = [json.loads(line) for line in (args.out / "native/frames.jsonl").read_text().splitlines()]
    ref = [json.loads(line) for line in (args.out / "reference.jsonl").read_text().splitlines()]
    actual_masks = [r["mask"] for r in raw[1:]]
    expected_masks = [mask for row in ref[1:] for mask in row["step_frames"]]
    assert raw[0]["reset"]["hash"] == ref[0]["reset"]["hash"]
    assert actual_masks == expected_masks, "policy/observation histories differ from reference"
    checks = 0
    for row in ref[1:]:
        end = row["frame"] + row["frames_per_decision"]
        reply = raw[end]["reply"]
        assert int(reply["frame"]) == end
        checks += 1
    assert result["end"] == episode["end"] == "frame_cap"
    assert int(result["frames"]) == episode["frames"] == 256
    assert result.get("error") is None, result
    data_shadow = args.out / "shadow-game"
    prepare_game(data_shadow, args.game)
    (data_shadow / "th08.cfg").write_bytes(v400_make_cfg.build())
    audio.append(audit(data_shadow))
    hashes = 0
    with HarnessClient(args.engine, data_shadow, role="shadow") as shadow:
        shadow.hello()
        audio.append(audit(data_shadow))
        reset = shadow.reset(**raw[0]["args"])
        assert reset["hash"] == raw[0]["reset"]["hash"]
        for row in raw[1:]:
            reply = shadow.step(row["mask"], 1)
            assert reply["hash"] == row["reply"]["hash"], row["elapsed"]
            hashes += 1
    audio.append(audit(data_shadow))
    atomic_json(args.out / "audit.json", {"reference": result, "audio": audio,
                "reset_hash_equal": True, "all_256_frame_inputs_equal": True, "decision_boundaries": checks,
                "independent_shadow_frame_hash_matches": hashes,
                "engine_sha256": sha(args.engine), "parent_sha256": sha(args.parent)})
    print("audit passed", checks, flush=True)


def update(actor, optimizer, batches):
    data, returns = [], []
    for record, trajectory in batches:
        future = record["bootstrap"]
        for row in reversed(trajectory):
            future = row["reward"] + .995 * future
            returns.append(future)
            data.append(row)
    visual = torch.tensor([row["visual"] for row in data], dtype=torch.float32)
    actions = torch.tensor([row["action"] for row in data])
    old_log_prob = torch.tensor([row["log_prob"] for row in data])
    old_value = torch.tensor([row["value"] for row in data])
    targets = torch.tensor(returns)
    advantage = targets - old_value
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-5)
    metrics = {}
    for _ in range(6):
        logits, values = actor(visual)
        distribution = Categorical(logits=logits)
        ratio = (distribution.log_prob(actions) - old_log_prob).exp()
        loss_policy = -torch.minimum(ratio * advantage, ratio.clamp(.8, 1.2) * advantage).mean()
        loss_value = (values - targets).square().mean()
        entropy = distribution.entropy().mean()
        loss = loss_policy + .15 * loss_value - .015 * entropy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(actor.parameters(), .5)
        optimizer.step()
        metrics = {"policy_loss": float(loss_policy.detach()), "value_loss": float(loss_value.detach()),
                   "entropy": float(entropy.detach()), "samples": len(data)}
    return metrics


def train(args):
    torch.manual_seed(902)
    actor = StageActor()
    optimizer = torch.optim.AdamW(actor.parameters(), lr=.001)
    state = args.out / "actor_0.pt"
    torch.save(actor.state_dict(), state)
    plan = {"engine": str(args.engine), "engine_sha256": sha(args.engine), "parent": str(args.parent),
            "parent_sha256": sha(args.parent), "profiles": PROFILES, "macro_decisions": MACRO_DECISIONS,
            "iterations": args.iterations, "episodes_per_iteration": args.episodes, "max_frames": args.max_frames,
            "training_seeds": list(range(20100, 20100 + args.iterations * args.episodes)),
            "dev_seeds": [20200, 20201], "holdout_seeds": [20300, 20301, 20302, 20303],
            "observation": "four rendered consecutive obs-v3 frames; high-level actor sees four 8x8 block means",
            "reward": {"clear": 20., "death": -2., "game_over": -4., "per_frame": .00002},
            "scope": "first stage Normal team=0, natural resources, no continue"}
    if plan["training_seeds"][-1] >= 20200:
        raise ValueError("training roots would overlap development roots")
    atomic_json(args.out / "plan.json", plan)
    rounds = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for iteration in range(args.iterations):
            seeds = plan["training_seeds"][iteration * args.episodes:(iteration + 1) * args.episodes]
            jobs = [(str(args.engine), str(args.game), str(args.parent),
                     str(args.out / f"train-{iteration}-{seed}"), seed, str(state), True, args.max_frames)
                    for seed in seeds]
            batches = list(pool.map(run_episode, jobs))
            metrics = update(actor, optimizer, batches)
            state = args.out / f"actor_{iteration+1}.pt"
            torch.save(actor.state_dict(), state)
            rounds.append({"iteration": iteration + 1, "weights": state.name, "sha256": sha(state),
                           "clears": sum(row[0]["cleared"] for row in batches),
                           "mean_return": float(np.mean([row[0]["return"] for row in batches])), **metrics})
            atomic_json(args.out / "progress.json", {"rounds": rounds})
            print("update", rounds[-1], flush=True)
        # Checkpoint selection uses development seeds only.
        checkpoints = [args.out / "actor_0.pt", args.out / f"actor_{args.iterations}.pt"]
        dev = {}
        for checkpoint in checkpoints:
            dev[checkpoint.name] = [r[0] for r in pool.map(run_episode, [
                (str(args.engine), str(args.game), str(args.parent), str(args.out / f"dev-{checkpoint.stem}-{seed}"),
                 seed, str(checkpoint), False, args.max_frames) for seed in plan["dev_seeds"]])]
        selected = max(dev, key=lambda name: (sum(r["cleared"] for r in dev[name]),
                                               sum(r["return"] for r in dev[name])))
        atomic_json(args.out / "selection.json", {"selected": selected, "development": dev})
        final = {}
        for label, checkpoint in (("baseline", checkpoints[0]), ("selected", args.out / selected)):
            final[label] = [r[0] for r in pool.map(run_episode, [
                (str(args.engine), str(args.game), str(args.parent), str(args.out / f"holdout-{label}-{seed}"),
                 seed, str(checkpoint), False, args.max_frames) for seed in plan["holdout_seeds"]])]
    atomic_json(args.out / "results.json", {"plan": plan, "rounds": rounds, "selected": selected,
                "development": dev, "holdout": final, "selected_sha256": sha(args.out / selected)})
    print("holdout", {key: sum(r["cleared"] for r in rows) for key, rows in final.items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "train"))
    parser.add_argument("--engine", type=Path, required=True)
    parser.add_argument("--game", type=Path, required=True)
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iterations", type=int, default=4)
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-frames", type=int, default=24000)
    args = parser.parse_args()
    if not 1 <= args.workers <= 4 or not 1 <= args.iterations <= 12 or not 2 <= args.episodes <= 8:
        parser.error("use 1–4 workers, 1–12 iterations and 2–8 episodes")
    if args.max_frames < 128:
        parser.error("frame cap must be at least 128")
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    (audit_environment if args.mode == "audit" else train)(args)


if __name__ == "__main__":
    main()
