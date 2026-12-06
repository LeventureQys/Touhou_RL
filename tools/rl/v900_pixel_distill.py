"""Research-side simulator experiment: distill the b8 edge state policy to pixels."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl import v900_edge_window as b8
from touhou_rl.training_arena import Arena, Task, geometry_action
from touhou_rl.training_arena.scenarios import Event, PLAY_WIDTH


class PixelPolicy(nn.Module):
    """Read raw observations and preserve spatial information through the head."""

    def __init__(self):
        super().__init__()
        self.playfield = nn.Sequential(
            nn.Conv2d(4, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 24, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.Flatten(),
        )
        self.head = nn.Sequential(nn.Linear(32 * 9 * 8 + 8 * 19 + 3, 128),
                                  nn.ReLU(), nn.Linear(128, 18))

    def forward(self, play, hud, history):
        pixels = (play.float() - 18) / 237
        past = F.one_hot(history.long() + 1, num_classes=19).flatten(1).float()
        # The arena HUD has three pairs of identical rows for time, quota, shield.
        hud_features = (hud[:, 0, ::2] != 18).float().mean(dim=-1)
        return self.head(torch.cat((self.playfield(pixels), past, hud_features), dim=1))


def observations_to_tensors(observations, device):
    return tuple(torch.as_tensor(np.stack([getattr(obs, key) for obs in observations]),
                                 device=device)
                 for key in ("play", "hud", "act_hist"))


def atomic_json(path, payload):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def fit(model, optimizer, generator, samples, updates, device):
    observations, labels = zip(*samples)
    inputs = observations_to_tensors(observations, device)
    labels = torch.tensor(labels, device=device)
    model.train()
    started = time.perf_counter()
    for _ in range(updates):
        batch = torch.randint(len(labels), (96,), device=device, generator=generator)
        loss = F.cross_entropy(model(*(x[batch] for x in inputs)), labels[batch])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        model.eval()
        scores = torch.cat([model(*(x[start:start + 256] for x in inputs))
                            for start in range(0, len(labels), 256)])
        return {
            "rows": len(labels), "updates": updates, "seconds": time.perf_counter() - started,
            "top1_in_pool": float((scores.argmax(dim=1) == labels).float().mean()),
            "loss_in_pool": float(F.cross_entropy(scores, labels)),
        }


def pixel_actions(model, device):
    def choose(observations, _sides=None, _decision=None):
        with torch.inference_mode():
            return model(*observations_to_tensors(observations, device)).argmax(dim=1).tolist()
    return choose


def rollout(roots, family, difficulty, *, state_policy=None, pixels_policy=None,
            label_policy=None, forced_prefix=False, hide_playfield=False, label_start=0):
    # The student receives snapshots of the public observation only.
    pixels = pixels_policy is not None or label_policy is not None
    arenas = [Arena(pixels=pixels) for _ in roots]
    observations = [arena.reset(root, Task("edge", difficulty, family))
                    for root, arena in zip(roots, arenas)]
    sides = ([int(np.where(obs.play[-1] == 255)[1].mean() > PLAY_WIDTH // 2)
              for obs in observations] if pixels else [0] * len(roots))
    prefix_choices = []
    if forced_prefix:
        for root in roots:
            random = np.random.default_rng(root)
            if forced_prefix == "mixed":
                prefix_choices.append(random.choice((1, 3, 5, 7), 2, replace=False).tolist())
            else:
                prefix_choices.append(int(random.choice((0, 1, 5, 7, 3))))
    action_log = [[] for _ in roots]
    goal_frame = [None for _ in roots]
    samples = []
    decision = 0
    while live := [i for i, arena in enumerate(arenas) if not arena.done]:
        inputs = [observations[i] for i in live]
        if forced_prefix and decision < 8:
            actions = [prefix_choices[i][decision // 4] if forced_prefix == "mixed"
                       else prefix_choices[i] for i in live]
        elif pixels_policy is not None:
            if hide_playfield:
                inputs = [type(obs)(np.full_like(obs.play, 18), obs.hud, obs.act_hist)
                          for obs in inputs]
            actions = pixels_policy(inputs, [sides[i] for i in live], decision)
        else:
            actions = [state_policy(arenas[i]) for i in live]
        for i, action in zip(live, actions, strict=True):
            arena = arenas[i]
            if label_policy is not None and decision >= label_start:
                if len(action_log[i]) != decision or arena.frame != 2 * decision:
                    raise RuntimeError("pre-action observation and label are out of step")
                if decision and observations[i].act_hist[-1] != action_log[i][-1]:
                    raise RuntimeError("action history is out of step")
                samples.append((observations[i], int(label_policy(arena))))
            action_log[i].append(int(action))
            transition = arena.step(int(action))
            observations[i] = transition.observation
            if transition.events & Event.REACHED:
                goal_frame[i] = int(arena.frame)
        decision += 1
    rows = [{"root": root, "family": family, "difficulty": difficulty,
             "success": arena.outcome == Event.SUCCESS, "outcome": arena.outcome.name.lower(),
             "frames": arena.frame, "decisions": len(actions),
             "target_reached": bool(arena.progress), "first_reached_decision_end": reached,
             "forced_action": prefix_choices[i] if forced_prefix else None}
            for i, (root, arena, actions, reached) in
            enumerate(zip(roots, arenas, action_log, goal_frame, strict=True))]
    return rows, samples, list(zip(sides, action_log, strict=True))


def evaluate(panels, **control):
    return {name: rollout(roots, family, difficulty, forced_prefix=prefix, **control)[0]
            for name, (roots, family, difficulty, prefix) in panels.items()}


def paired(rows, baseline):
    if [row["root"] for row in rows] != [row["root"] for row in baseline]:
        raise RuntimeError("paired evaluation roots differ")
    delta = [int(a["success"]) - int(b["success"]) for a, b in zip(rows, baseline, strict=True)]
    return {"win": delta.count(1), "loss": delta.count(-1),
            "paired_95": b8.CURRICULUM.bootstrap_interval(delta)}


def reconstitute_teacher(output):
    b8.DAGGER.TASK_NAME = "edge"
    parity = {"available": b8.SMOKE is not None,
              "states_checked": 0, "array_equal": True, "max_abs_diff": None}
    budget = b8.DAGGER.Budget(20_000)
    base = b8.run_states("train", b8.TRAIN_ROOTS, geometry_action, geometry_action,
                         budget, "teacher demonstrations", parity)
    chain = b8.dagger_chain("edge", "geometry_full", "state_teacher", 0,
                            base, budget, parity, b8.ROUNDS, False)
    model = chain["model"]
    legacy, status = b8.panel("edge", "state_teacher", 0, model, budget, b8.EVAL_ROOTS)
    digest_chain = [fit["weights_sha256"] for fit in chain["fits"]]
    path = REPO / ".tmp_v900_V900-04_b8/edge_dagger.json"
    historical_digests = (json.loads(path.read_text(encoding="utf-8"))
                          ["cells"]["0"]["fit"]["weights_sha256_chain"]) if path.exists() else []
    torch.save(model.state_dict(), output / "teacher.pt")
    return model, {"seed": 0, "legacy_status": status,
                   "legacy_successes": {k: b8.DAGGER.success_of(legacy, k) for k in b8.FAMILIES},
                   "digest_chain": digest_chain, "historical_digest_chain": historical_digests,
                   "digest_chain_matches_b8": digest_chain == historical_digests,
                   "encoder_parity": parity, "decision_budget_used": budget.used,
                   "pool": chain["pools"], "fit_updates": b8.UPDATES}


def open_loop_from_demos(trajectories):
    # The first visible player position selects a schedule learned from the demonstrations.
    # Thereafter only decision number is used.
    schedule = {}
    for side in (0, 1):
        paths = [path for start_side, path in trajectories if start_side == side]
        if not paths:
            raise RuntimeError("training demonstrations lack one starting side")
        schedule[side] = [int(np.bincount([path[d] for path in paths if len(path) > d],
                                        minlength=18).argmax())
                          for d in range(max(map(len, paths)))]

    def choose(_observations, sides, decision):
        return [schedule[side][decision] if decision < len(schedule[side]) else 0 for side in sides]
    return choose


def save_policy(output, name, model):
    path = output / f"{name}.pt"
    torch.save(model.state_dict(), path)
    with path.open("rb") as stream:
        return {"file": path.name, "sha256": hashlib.file_digest(stream, "sha256").hexdigest()}


def load_pixels(path, device):
    model = PixelPolicy().to(device).eval()
    model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
    return model


def recovery_experiment(output, source, device):
    """Continue the frozen students with matched clean or recovery demonstrations."""
    original = json.loads((source / "results.json").read_text(encoding="utf-8"))
    if original["smoke"] or len(original["visual"]) != 3:
        raise ValueError("recovery requires all three frozen initial students")
    teacher = nn.Sequential(nn.Linear(74, 256), nn.ReLU(), nn.Linear(256, 256),
                            nn.ReLU(), nn.Linear(256, 18)).eval()
    teacher.load_state_dict(torch.load(source / "teacher.pt", map_location="cpu", weights_only=True))
    if b8.DAGGER.model_digest(teacher) != original["teacher"]["digest_chain"][-1]:
        raise RuntimeError("state teacher differs from the first experiment")
    state_policy = b8.DAGGER.mlp_policy(teacher)
    train_roots = list(range(100500, 100564))
    eval_roots = list(range(100600, 100632))
    panels = {"same_rule": (eval_roots, "train", 1, False),
              "other_rule": (eval_roots, "holdout", 1, False),
              "forced_prefix": (eval_roots, "holdout", 1, True),
              "mixed_prefix": (eval_roots, "holdout", 1, "mixed"),
              "level_2": (eval_roots, "holdout", 2, False)}
    plan = {"schema": "v900.pixel_distill.recovery/1",
            "source_experiment": str(source), "source_identity": original["identity"],
            "train_roots": train_roots, "rehearsal_roots": original["demo_roots"],
            "panels": panels, "main_panel": "forced_prefix", "updates_per_arm": 1200,
            "learning_rate": 0.0005, "first_label_decision": 8,
            "real_engine_episodes": 0, "arena_audio": "none"}
    atomic_json(output / "plan.json", plan)
    started = time.perf_counter()
    rehearsal_rows, rehearsal, trajectories = rollout(
        original["demo_roots"], "train", 1, state_policy=state_policy, label_policy=state_policy)
    collection, pools = {}, {}
    for name, forced in (("clean", False), ("recovery", True)):
        collection[name], pools[name], _ = rollout(
            train_roots, "train", 1, state_policy=state_policy, label_policy=state_policy,
            forced_prefix=forced, label_start=8)
    matched_count = min(map(len, pools.values()))
    random = np.random.default_rng(62)
    for name, pool in pools.items():
        pools[name] = rehearsal + [pool[int(i)] for i in random.permutation(len(pool))[:matched_count]]
    references = {"state_teacher": evaluate(panels, state_policy=state_policy),
                  "open_loop_by_initial_side": evaluate(panels, pixels_policy=open_loop_from_demos(trajectories))}
    result = {**plan, "rehearsal": rehearsal_rows, "new_sample_episodes": collection,
              "new_samples_matched": matched_count, "rehearsal_samples": len(rehearsal),
              "references": references, "visual": []}
    print("Recovery collection", matched_count, "matched samples per arm +", len(rehearsal),
          "rehearsal samples", flush=True)
    for cell in original["visual"]:
        init = cell["init"]
        start = cell["dagger"]["checkpoint"]
        path = source / start["file"]
        with path.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != start["sha256"]:
                raise RuntimeError(f"starting weights changed for init {init}")
        frozen = evaluate(panels, pixels_policy=pixel_actions(load_pixels(path, device), device))
        arms = {"frozen": {"assessment": frozen}}
        for name, pool in pools.items():
            model = load_pixels(path, device)
            optimizer = torch.optim.AdamW(model.parameters(), lr=plan["learning_rate"])
            generator = torch.Generator(device=device).manual_seed(init + 100)
            metrics = fit(model, optimizer, generator, pool, plan["updates_per_arm"], device)
            checkpoint = save_policy(output, f"{name}_{init}", model)
            reloaded = load_pixels(output / checkpoint["file"], device)
            cells = evaluate(panels, pixels_policy=pixel_actions(reloaded, device))
            arms[name] = {"fit": metrics, "checkpoint": checkpoint, "assessment": cells,
                          "vs_frozen": {key: paired(rows, frozen[key]) for key, rows in cells.items()}}
        arms["recovery"]["vs_clean"] = {
            k: paired(arms["recovery"]["assessment"][k], arms["clean"]["assessment"][k]) for k in panels}
        result["visual"].append({"init": init, **arms})
        result["seconds"] = time.perf_counter() - started
        atomic_json(output / "results.json", result)
        for name, arm in arms.items():
            print(f"{name} init {init}",
                  {k: sum(r["success"] for r in rows) for k, rows in arm["assessment"].items()}, flush=True)
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="a new output directory")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--recovery-from", type=Path, help="continue from a completed first experiment")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    device = torch.device(args.device)
    if args.recovery_from is not None:
        if args.smoke:
            parser.error("--smoke and --recovery-from cannot be combined")
        return recovery_experiment(args.output, args.recovery_from, device)
    demo_roots = list(range(100000, 100006 if args.smoke else 100048))
    on_policy_roots = [list(range(start, start + (3 if args.smoke else 16)))
                       for start in (100100, 100200, 100300)]
    fresh_roots = list(range(100400, 100404 if args.smoke else 100432))
    inits = [0] if args.smoke else [0, 1, 2]
    initial_updates, round_updates = (3, 2) if args.smoke else (800, 600)
    panels = {"same_rule": (fresh_roots, "train", 1, False),
              "other_rule": (fresh_roots, "holdout", 1, False),
              "forced_prefix": (fresh_roots, "holdout", 1, True),
              "level_2": (fresh_roots, "holdout", 2, False)}
    assert len(set(demo_roots + sum(on_policy_roots, []) + fresh_roots)) == (
        len(demo_roots) + sum(map(len, on_policy_roots)) + len(fresh_roots))
    identity = {"host": platform.node(), "torch": torch.__version__, "device": str(device),
                "hardware": torch.cuda.get_device_name(device) if device.type == "cuda" else platform.processor(),
                "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip()}
    plan = {"schema": "v900.pixel_distill/1", "identity": identity, "smoke": args.smoke,
            "demo_roots": demo_roots, "dagger_roots_train_family": on_policy_roots,
            "panels": panels, "initializations": inits, "initial_updates": initial_updates,
            "updates_per_round": round_updates, "main_panel": "other_rule",
            "real_engine_episodes": 0, "arena_audio": "none"}
    atomic_json(args.output / "plan.json", plan)
    if args.smoke:
        state_teacher = geometry_action
        teacher_report = {"smoke_uses_geometry": True}
    else:
        teacher, teacher_report = reconstitute_teacher(args.output)
        state_teacher = b8.DAGGER.mlp_policy(teacher)
    print("Teacher ready", teacher_report.get("legacy_successes"),
          "b8 digests match", teacher_report.get("digest_chain_matches_b8"), flush=True)

    demonstration_rows, demos, trajectories = rollout(
        demo_roots, "train", 1, state_policy=state_teacher, label_policy=state_teacher)
    references = {"state_teacher": evaluate(panels, state_policy=state_teacher),
                  "geometry": evaluate(panels, state_policy=geometry_action),
                  "open_loop_by_initial_side": evaluate(panels, pixels_policy=open_loop_from_demos(trajectories)),
                  "idle": evaluate(panels, state_policy=lambda _: 0)}
    result = {**plan, "teacher": teacher_report, "demonstrations": demonstration_rows,
              "demonstration_action_histogram": np.bincount([label for _, label in demos],
                                                           minlength=18).tolist(),
              "references": references, "visual": []}
    atomic_json(args.output / "results.json", result)
    print("Reference successes", {arm: {k: sum(r["success"] for r in rows) for k, rows in cells.items()}
                                  for arm, cells in references.items()}, flush=True)
    for init in inits:
        torch.manual_seed(init)
        initial = PixelPolicy().to(device).state_dict()
        arms = {}
        for name in ("bc", "dagger"):
            model = PixelPolicy().to(device)
            model.load_state_dict(initial)
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
            generator = torch.Generator(device=device).manual_seed(init)
            pool = list(demos)
            fits = [fit(model, optimizer, generator, pool, initial_updates, device)]
            online = []
            for roots in on_policy_roots:
                if name == "dagger":
                    rows, samples, _ = rollout(roots, "train", 1, pixels_policy=pixel_actions(model, device),
                                               label_policy=state_teacher)
                    pool.extend(samples)
                    online.extend(rows)
                fits.append(fit(model, optimizer, generator, pool, round_updates, device))
            checkpoint = save_policy(args.output, f"{name}_{init}", model)
            # Evaluate the model as loaded from the persisted deployment artifact.
            frozen = load_pixels(args.output / checkpoint["file"], device)
            evaluator = pixel_actions(frozen, device)
            cells = evaluate(panels, pixels_policy=evaluator)
            masked = evaluate(panels, pixels_policy=evaluator, hide_playfield=True)
            arms[name] = {"fits": fits, "checkpoint": checkpoint, "assessment": cells,
                          "playfield_masked": masked, "aggregation_episodes": online,
                          "vs_open_loop": {k: paired(cells[k], references["open_loop_by_initial_side"][k])
                                           for k in panels}}
            print(f"{name} init {init}", {k: sum(r["success"] for r in rows) for k, rows in cells.items()},
                  "masked", {k: sum(r["success"] for r in rows) for k, rows in masked.items()}, flush=True)
        arms["dagger"]["vs_bc"] = {k: paired(arms["dagger"]["assessment"][k],
                                              arms["bc"]["assessment"][k]) for k in panels}
        result["visual"].append({"init": init, **arms})
        result["seconds"] = time.perf_counter() - started
        atomic_json(args.output / "results.json", result)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
