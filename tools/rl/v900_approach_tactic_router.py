"""Learn one final-sector tactic switch from matched full-episode outcomes."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl.v900_approach_counterfactual import action_features, predict
from tools.rl.v900_approach_lure_control import LurePolicy
from tools.rl.v900_approach_policy_search import TRAIN_FAMILIES, atomic_json, counts, paired
from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask

ALTERNATIVES = ("reference", "patrol", "wide_patrol", "low_guide", "low_center")
ENTRY_OFFSET = 96
FIT_ROOTS = list(range(114000, 114096))
DEV_ROOTS = list(range(114200, 114224))
CHECK_ROOTS = list(range(114300, 114364))
GATES = (.03, .08, .15)


def screen(job):
    root, family, recipe, tactic = job
    env = Arena()
    obs = env.reset(root, ApproachTask(family=family))
    policy = LurePolicy(recipe, tactic, np.array((64., 94.)))
    cut = env.episode.seams[-1] + ENTRY_OFFSET
    while not env.done and env.frame < cut:
        obs = env.step(policy(obs)).observation
    features = None
    if not env.done:
        temp = deepcopy(policy)
        action = temp(obs)
        current = action_features(obs, temp.tail.guide, action)[0]
        targets, poses = [], []
        for frame in obs.play:
            target = np.argwhere(frame == 92)
            targets.append((np.median(target, axis=0)[::-1] * 2 + 1 if len(target) >= 2 else temp.tail.guide) / 128)
            poses.append((np.argwhere(frame == 255).mean(axis=0)[::-1] * 2 + 1) / 128)
        features = np.concatenate((current, np.ravel(targets), np.ravel(poses))).astype(np.float32)
    return root, family, env.snapshot(), policy, features


def continuation(env, start, parent, recipe, name):
    obs = env.restore(start)
    policy = deepcopy(parent) if name is None else LurePolicy(recipe, name, parent.tail.guide)
    while not env.done:
        obs = env.step(policy(obs)).observation
    return {"arrived": env.outcome == Event.SUCCESS, "outcome": env.outcome.name.lower(),
            "frames": env.frame, "seams": env.progress}


def collect(job):
    recipe, tactic, entry = job
    root, family, state, policy, features = entry
    env = Arena()
    options = tuple(name for name in ALTERNATIVES if name != tactic)
    arms = {"baseline": continuation(env, state, policy, recipe, None)}
    for name in options:
        arms[name] = continuation(env, state, policy, recipe, name)
    return {"root": root, "family": family, "frame": state["state"]["frame"],
            "features": features, "arms": arms}


def fit(data, options, out):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    eligible = [row for row in data if row["features"] is not None]
    x = torch.from_numpy(np.stack([row["features"] for row in eligible]))
    base = np.array([row["arms"]["baseline"]["arrived"] for row in eligible])[:, None]
    next_scores = np.array([[row["arms"][name]["arrived"] for name in options] for row in eligible])
    paired_labels = np.concatenate((~base & next_scores, base & ~next_scores), axis=1).astype(np.float32)
    y = torch.from_numpy(paired_labels)
    train = torch.tensor([row["root"] not in FIT_ROOTS[-16:] for row in eligible])
    models, fit_summary = [], []
    for seed in range(3):
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(x.shape[1], 48), nn.ReLU(), nn.Linear(48, 32),
                              nn.ReLU(), nn.Linear(32, y.shape[1]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.006)
        rng = torch.Generator().manual_seed(8921 + seed)
        xx, yy = x[train], y[train]
        for _ in range(360):
            indices = torch.randint(len(xx), (64,), generator=rng)
            loss = nn.functional.binary_cross_entropy_with_logits(model(xx[indices]), yy[indices])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            errors = nn.functional.binary_cross_entropy_with_logits(model(x[~train]), y[~train])
        weights = tuple(value.detach().numpy().copy() for value in model.state_dict().values())
        np.savez(out / f"model_{seed}.npz", *weights)
        models.append(weights)
        fit_summary.append({"seed": seed, "held_log_loss": float(errors)})
    return models, fit_summary, {"train": int(train.sum()), "holdback": int((~train).sum()),
                                  "wins": (~base & next_scores).sum(axis=0).tolist(),
                                  "losses": (base & ~next_scores).sum(axis=0).tolist()}


def evaluate_job(job):
    recipe, entry, fixed, models, gate, options = job
    root, family, state, policy, features = entry
    choice = fixed
    if models is not None and features is not None:
        scores = predict(models, features[None])[0]
        delta = scores[:len(options)] - scores[len(options):]
        best = int(delta.argmax())
        choice = options[best] if delta[best] >= gate else None
    if features is None:
        choice = None
    result = continuation(Arena(), state, policy, recipe, choice)
    return {"root": root, "family": family, "choice": choice, "entry_alive": features is not None, **result}


def entries(pool, roots, families, recipe, parent):
    return list(pool.map(screen, ((root, family, recipe, parent) for family in families for root in roots),
                         chunksize=2))


def evaluate(pool, families, starts, recipe, variants, options):
    rows = list(pool.map(evaluate_job, ((recipe, entry, fixed, models, gate, options)
                                       for fixed, models, gate in variants for entry in starts), chunksize=2))
    return [{f: [r for r in rows[i * len(starts):(i + 1) * len(starts)] if r["family"] == f]
             for f in families} for i in range(len(variants))]


def run(source, out, workers):
    parent = json.loads((source / "results.json").read_text(encoding="utf-8"))
    recipe, tactic = parent["parent"], parent["candidate"]
    options = tuple(name for name in ALTERNATIVES if name != tactic)
    started = time.perf_counter()
    plan = {"schema": "v900.approach_tactic_router/1", "source": str(source), "recipe": recipe,
            "parent": tactic, "alternatives": options, "horizon": "complete episode",
            "fit_roots": FIT_ROOTS[:-16], "holdback_roots": FIT_ROOTS[-16:],
            "development_roots": DEV_ROOTS, "confirmation_roots": CHECK_ROOTS,
            "train_families": TRAIN_FAMILIES, "confirmation_families": APPROACH_FAMILIES,
            "offset_frames_into_final_sector": ENTRY_OFFSET, "gates": GATES,
            "real_engine_episodes": 0}
    atomic_json(out / "plan.json", plan)
    report = dict(plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        starts = entries(pool, FIT_ROOTS, TRAIN_FAMILIES, recipe, tactic)
        data = list(pool.map(collect, ((recipe, tactic, entry) for entry in starts), chunksize=1))
        models, metrics, stats = fit(data, options, out)
        for row in data:
            row["features"] = None if row["features"] is None else row["features"].tolist()
        fixed = max(options, key=lambda name: sum(r["arms"][name]["arrived"] for r in data
                                                   if r["root"] not in FIT_ROOTS[-16:]))
        report.update({"collection": data, "training": metrics, "label_stats": stats, "fixed_option": fixed})
        atomic_json(out / "progress.json", report)
        print("full-horizon labels", stats, "best fixed change", fixed, flush=True)
        dev = entries(pool, DEV_ROOTS, TRAIN_FAMILIES, recipe, tactic)
        keys = ("baseline", "fixed", *map(str, GATES))
        variants = [(None, None, None), (fixed, None, None), *((None, models, cut) for cut in GATES)]
        report["development"] = dict(zip(keys, evaluate(pool, TRAIN_FAMILIES, dev, recipe,
                                                         variants, options), strict=True))
        summary = {key: counts(value) for key, value in report["development"].items()}
        gains = {gate: [summary[str(gate)][f] - summary["baseline"][f] for f in TRAIN_FAMILIES] for gate in GATES}
        best = max(gains, key=lambda gate: (min(gains[gate]), sum(gains[gate]), gate))
        report["selected_gate"] = best
        atomic_json(out / "progress.json", report)
        print("development", summary, "gate", best, flush=True)
        check = entries(pool, CHECK_ROOTS, APPROACH_FAMILIES, recipe, tactic)
        controls = ((None, None, None), (fixed, None, None), (None, models, best))
        final = evaluate(pool, APPROACH_FAMILIES, check, recipe, controls, options)
    report["confirmation"] = dict(zip(("baseline", "fixed", "learned"), final, strict=True))
    report["confirmation_paired"] = {f: paired(final[0][f], final[2][f]) for f in APPROACH_FAMILIES}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print("confirmation", {key: counts(value) for key, value in report["confirmation"].items()}, flush=True)


def confirm_frozen(source, out, workers, roots):
    locked = json.loads((source / "results.json").read_text(encoding="utf-8"))
    occupied = set(sum((locked[key] for key in ("fit_roots", "holdback_roots",
                                                "development_roots", "confirmation_roots")), []))
    if occupied.intersection(roots):
        raise ValueError("confirmation roots intersect the recorded experiment")
    weights = []
    for seed in range(3):
        with np.load(source / f"model_{seed}.npz", allow_pickle=False) as stored:
            weights.append(tuple(stored[f"arr_{i}"] for i in range(6)))
    recipe, parent, options = locked["recipe"], locked["parent"], locked["alternatives"]
    controls = ((None, None, None), (locked["fixed_option"], None, None),
                (None, weights, locked["selected_gate"]))
    plan = {"schema": "v900.approach_tactic_router_check/1", "source": str(source),
            "recipe": recipe, "parent": parent, "fixed_option": locked["fixed_option"],
            "selected_gate": locked["selected_gate"], "confirmation_roots": roots,
            "families": APPROACH_FAMILIES, "real_engine_episodes": 0}
    atomic_json(out / "plan.json", plan)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        snapshots = entries(pool, roots, APPROACH_FAMILIES, recipe, parent)
        frozen = evaluate(pool, APPROACH_FAMILIES, snapshots, recipe, controls, options)
    report = {**plan, "confirmation": dict(zip(("baseline", "fixed", "learned"), frozen, strict=True))}
    report["paired"] = {
        key: {family: paired(frozen[i][family], frozen[j][family]) for family in APPROACH_FAMILIES}
        for key, i, j in (("fixed_vs_parent", 0, 1), ("learned_vs_parent", 0, 2), ("learned_vs_fixed", 1, 2))
    }
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print("independent", {key: counts(value) for key, value in report["confirmation"].items()}, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--workers", type=int, default=7)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--confirm-only", action="store_true")
    mode.add_argument("--replay-fixed-from", type=Path, help="replay the frozen fixed tactic from a results.json")
    parser.add_argument("--seed", type=int, default=114800)
    parser.add_argument("--family", choices=APPROACH_FAMILIES, default="crosswind")
    parser.add_argument("--seed-start", type=int, default=114800)
    parser.add_argument("--count", type=int, default=64)
    args = parser.parse_args()
    if args.replay_fixed_from is not None:
        if args.source is not None or args.out is not None or args.seed < 0:
            parser.error("fixed replay requires a nonnegative seed and runs without --source or --out")
        report = json.loads(args.replay_fixed_from.read_text(encoding="utf-8"))
        recipe = report["recipe"]
        entry = screen((args.seed, args.family, recipe, report["parent"]))
        result = evaluate_job((recipe, entry, report["fixed_option"], None, None, ()))
        print(json.dumps(result))
        return
    if args.source is None or args.out is None:
        parser.error("--source and --out are required for training and confirmation")
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    if args.confirm_only and (args.seed_start < 0 or not 4 <= args.count <= 128):
        parser.error("confirmation needs a nonnegative first seed and 4–128 roots")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.confirm_only:
        confirm_frozen(args.source, args.out, args.workers,
                       list(range(args.seed_start, args.seed_start + args.count)))
    else:
        run(args.source, args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
