"""Fit when to replace the fixed pixel policy using full-episode returns."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from itertools import product
import json
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl.v900_approach_counterfactual import action_features
from tools.rl.v900_approach_lure_control import LurePolicy
from tools.rl.v900_approach_policy_search import TRAIN_FAMILIES, atomic_json, paired, visible_sector
from tools.rl.v900_approach_tactic_router import ENTRY_OFFSET, continuation
from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask

OFFSETS = (0, 48, 96, 160, 256, 416)
OPTIONS = ("patrol", "wide_patrol_high", "tight_patrol", "wide_patrol", "low_center", "low_guide")
FIT_ROOTS = range(115000, 115080)
DEV_ROOTS = range(115200, 115232)
CHECK_ROOTS = range(115400, 115464)
GATES = (.04, .09, .15, .24)
FOLDS = 3


class FixedSwitch:
    def __init__(self, recipe, parent, fixed):
        self.policy = LurePolicy(recipe, parent, np.array((64., 94.)))
        self.recipe = recipe
        self.fixed = fixed
        self.offset = 0

    def update(self, obs):
        if visible_sector(obs) != 2:
            return
        if self.offset == ENTRY_OFFSET:
            self.policy = LurePolicy(self.recipe, self.fixed, self.policy.tail.guide)
        self.offset += 2


def feature_vector(obs, policy):
    copy = deepcopy(policy)
    action = copy(obs)
    current = action_features(obs, copy.tail.guide, action)[0]
    goal_track = []
    for image in obs.play:
        points = np.argwhere(image == 92)
        goal_track.extend((np.median(points, axis=0)[::-1] * 2 + 1 if len(points) >= 2 else copy.tail.guide) / 128)
    return np.concatenate((current, goal_track)).astype(np.float32)


def full_result(arena):
    return {"arrived": arena.outcome == Event.SUCCESS, "outcome": arena.outcome.name.lower(),
            "frames": arena.frame, "seams": arena.progress}


def collect(job):
    spec, root, family, difficulty = job
    recipe, parent, fixed = spec
    arena = Arena()
    obs = arena.reset(root, ApproachTask(difficulty=difficulty, family=family))
    control = FixedSwitch(recipe, parent, fixed)
    branch_arena = Arena()
    checkpoints = {}
    entered = False
    simulated = 0
    while not arena.done:
        control.update(obs)
        if control.offset and control.offset - 2 in OFFSETS:
            offset = control.offset - 2
            if offset not in checkpoints:
                entered = True
                start = arena.snapshot()
                arms = [continuation(branch_arena, start, control.policy, recipe, option) for option in OPTIONS]
                simulated += sum(arm["frames"] - arena.frame for arm in arms)
                checkpoints[offset] = {"features": feature_vector(obs, control.policy).tolist(),
                                       "arrived": [arm["arrived"] for arm in arms],
                                       "end_frames": [arm["frames"] for arm in arms]}
        obs = arena.step(control.policy(obs)).observation
    return {"root": root, "family": family, "difficulty": difficulty, "baseline": full_result(arena),
            "entered": entered, "checkpoints": checkpoints, "branch_frames": simulated}


def fit_head(x, y, kind, seed):
    mean, scale = x.mean(axis=0), x.std(axis=0).clip(.08)
    z = (x - mean) / scale
    if kind == "ridge":
        weights = np.linalg.solve(z.T @ z + 45 * np.eye(z.shape[1]), z.T @ (y - y.mean(axis=0)))
        layers = (weights.T, y.mean(axis=0))
    else:
        import torch
        from torch import nn

        torch.set_num_threads(1)
        torch.manual_seed(seed)
        xx, yy = torch.from_numpy(z), torch.from_numpy(y)
        model = nn.Sequential(nn.Linear(x.shape[1], 32), nn.Tanh(), nn.Linear(32, y.shape[1]))
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003, weight_decay=.02)
        random = torch.Generator().manual_seed(seed + 439)
        for _ in range(180):
            batch = torch.randint(len(xx), (min(64, len(xx)),), generator=random)
            loss = nn.functional.mse_loss(model(xx[batch]), yy[batch])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        layers = tuple(value.detach().numpy().copy() for value in model.state_dict().values())
    return [value.tolist() for value in (mean, scale, *layers)]


def estimate(x, head):
    mean, scale, *layers = (np.array(value, dtype=np.float32) for value in head)
    z = (x - mean) / scale
    for i in range(0, len(layers), 2):
        z = z @ layers[i].T + layers[i + 1]
        if i + 2 < len(layers):
            z = np.tanh(z)
    return z


def fit_temporal(data, kind):
    downstream = np.array([row["baseline"]["arrived"] for row in data], dtype=np.float32)
    heads, stats = {}, {}
    for offset in reversed(OFFSETS):
        available = np.array([i for i, row in enumerate(data) if offset in row["checkpoints"]])
        x = np.array([data[i]["checkpoints"][offset]["features"] for i in available], dtype=np.float32)
        commits = np.array([data[i]["checkpoints"][offset]["arrived"] for i in available], dtype=np.float32)
        wait = downstream[available].copy()
        y = commits - wait[:, None]
        folds = np.array([data[i]["root"] % FOLDS for i in available])
        forecasts = np.empty_like(commits)
        for fold in range(FOLDS):
            train = folds != fold
            head = fit_head(x[train], y[train], kind, 16403 + offset * FOLDS + fold)
            forecasts[~train] = estimate(x[~train], head)
        best = forecasts.argmax(axis=1)
        follow = forecasts[np.arange(len(best)), best] >= .09
        downstream[available[follow]] = commits[np.arange(len(best))[follow], best[follow]]
        heads[offset] = fit_head(x, y, kind, 16781 + offset)
        stats[offset] = {"states": len(x), "oof_changes": int(follow.sum()), "oof_after": int(downstream.sum()),
                         "gain_labels": (y == 1).sum(axis=0).tolist(), "loss_labels": (y == -1).sum(axis=0).tolist()}
    return heads, stats


def choose(checkpoints, heads, gate):
    for offset in OFFSETS:
        cell = checkpoints.get(offset)
        if cell is not None:
            scores = estimate(np.asarray(cell["features"], dtype=np.float32), heads[offset])
            best = int(scores.argmax())
            if scores[best] >= gate:
                return offset, best
    return None


def observed_eval(row, change):
    if change is None or change[0] not in row["checkpoints"]:
        return row["baseline"]["arrived"]
    return row["checkpoints"][change[0]]["arrived"][change[1]]


def group(rows):
    return {f"{family}:{difficulty}": [row for row in rows
                                        if row["family"] == family and row["difficulty"] == difficulty]
            for family, difficulty in sorted({(row["family"], row["difficulty"]) for row in rows})}


def compare_dev(data, heads):
    groups = group(data)
    baseline = {family: sum(observed_eval(row, None) for row in rows) for family, rows in groups.items()}
    candidates = {}
    configs = {"baseline": ("fixed", None)}
    configs.update({f"schedule:{offset}:{name}": ("fixed", (offset, i))
                    for offset in OFFSETS for i, name in enumerate(OPTIONS)})
    configs.update({f"{kind}:{gate}": (kind, gate) for kind, gate in product(heads, GATES)})
    for key, (kind, arg) in configs.items():
        per_cell = {}
        for family, rows in groups.items():
            changes = ([arg] * len(rows) if kind == "fixed" else
                       [choose(row["checkpoints"], heads[kind], arg) for row in rows])
            results = [observed_eval(row, change) for row, change in zip(rows, changes, strict=True)]
            per_cell[family] = {"arrivals": sum(results), "changes": sum(change is not None
                                and change[0] in row["checkpoints"]
                                for row, change in zip(rows, changes, strict=True))}
        candidates[key] = per_cell

    def score(key):
        gains = [part["arrivals"] - baseline[cell] for cell, part in candidates[key].items()]
        return min(gains), sum(gains), -sum(part["changes"] for part in candidates[key].values())

    static = max((key for key, (kind, _) in configs.items() if kind == "fixed"), key=score)
    learned = max((key for key, (kind, _) in configs.items() if kind != "fixed"), key=score)
    return {"static": configs[static], "learned": configs[learned]}, {"all": candidates, "static": static,
                                                                   "learned": learned}


def rollout(job):
    spec, root, family, difficulty, kind, arg, heads = job
    recipe, parent, fixed = spec
    arena = Arena()
    obs = arena.reset(root, ApproachTask(difficulty=difficulty, family=family))
    control = FixedSwitch(recipe, parent, fixed)
    change = None
    while not arena.done:
        if change is None:
            control.update(obs)
            offset = control.offset - 2
            if offset in OFFSETS:
                if kind == "fixed":
                    selected = arg if arg is not None and offset == arg[0] else None
                else:
                    features = feature_vector(obs, control.policy)
                    selected = choose({offset: {"features": features}}, heads[kind], arg)
                if selected is not None:
                    change = (offset, OPTIONS[selected[1]])
                    control.policy = LurePolicy(recipe, change[1], control.policy.tail.guide)
        obs = arena.step(control.policy(obs)).observation
    return {"root": root, "family": family, "difficulty": difficulty, "change": change, **full_result(arena)}


def evaluate(pool, roots, families, levels, spec, policies, heads):
    reports = {}
    jobs = tuple(product(roots, families, levels))
    for name, (kind, arg) in policies.items():
        reports[name] = group(list(pool.map(rollout, ((spec, *job, kind, arg, heads)
                                                    for job in jobs), chunksize=2)))
    return reports


def assess(pool, report, roots, levels, spec, heads):
    controls = {"baseline": ("fixed", None), **report["selected"]}
    static_matches_baseline = controls["static"][1] is None
    if static_matches_baseline:
        del controls["static"]
    outcomes = evaluate(pool, roots, APPROACH_FAMILIES, levels, spec, controls, heads)
    if static_matches_baseline:
        outcomes["static"] = outcomes["baseline"]
    report["confirmation"] = outcomes
    report["paired"] = {key: {cell: paired(outcomes[base][cell], outcomes[candidate][cell]) for cell in outcomes[base]}
                        for key, base, candidate in (("static_vs_baseline", "baseline", "static"),
                                                     ("learned_vs_baseline", "baseline", "learned"),
                                                     ("learned_vs_static", "static", "learned"))}
    print("confirmation", {key: {cell: sum(r["arrived"] for r in rows) for cell, rows in value.items()}
                           for key, value in outcomes.items()}, flush=True)


def run(source, out, workers):
    locked = json.loads(source.read_text(encoding="utf-8"))
    spec = locked["recipe"], locked["parent"], locked["fixed_option"]
    started = time.perf_counter()
    report = {"schema": "v900.approach_temporal/1", "source": str(source), "baseline": spec,
              "offsets": OFFSETS, "tactics": OPTIONS, "gates": GATES,
              "fit_roots": list(FIT_ROOTS), "development_roots": list(DEV_ROOTS),
              "confirmation_roots": list(CHECK_ROOTS), "train_families": TRAIN_FAMILIES,
              "fit_levels": (1, 2), "confirmation_levels": (1,), "real_engine_episodes": 0}
    atomic_json(out / "plan.json", report)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        gathered = {}
        for name, roots in (("fit", FIT_ROOTS), ("development", DEV_ROOTS)):
            jobs = ((spec, *job) for job in product(roots, TRAIN_FAMILIES, (1, 2)))
            data = list(pool.map(collect, jobs, chunksize=2))
            gathered[name] = data
            atomic_json(out / (name + ".json"), data)
            print(name, len(data), sum(len(r["checkpoints"]) for r in data), "decision states", flush=True)
        heads = {}
        report["fit"] = {}
        for kind in ("ridge", "mlp"):
            heads[kind], report["fit"][kind] = fit_temporal(gathered["fit"], kind)
        report["selected"], report["development"] = compare_dev(gathered["development"], heads)
        atomic_json(out / "heads.json", heads)
        atomic_json(out / "selection.json", report)
        print("development", report["selected"], flush=True)
        assess(pool, report, CHECK_ROOTS, (1,), spec, heads)
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)


def confirm(source, out, workers, roots, levels):
    locked = json.loads((source / "results.json").read_text(encoding="utf-8"))
    used = set(locked["fit_roots"] + locked["development_roots"] + locked["confirmation_roots"])
    if used.intersection(roots):
        raise ValueError("confirmation roots intersect the source experiment")
    heads = json.loads((source / "heads.json").read_text(encoding="utf-8"))
    heads = {kind: {int(offset): value for offset, value in stages.items()} for kind, stages in heads.items()}
    report = {"schema": "v900.approach_temporal_check/1", "source": str(source), "baseline": locked["baseline"],
              "selected": locked["selected"], "confirmation_roots": roots, "confirmation_levels": levels,
              "real_engine_episodes": 0}
    atomic_json(out / "plan.json", report)
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        assess(pool, report, roots, levels, locked["baseline"], heads)
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--confirm-only", action="store_true")
    parser.add_argument("--seed-start", type=int, default=115700)
    parser.add_argument("--count", type=int, default=64)
    parser.add_argument("--with-level-two", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.workers <= 12 or args.seed_start < 0 or not 4 <= args.count <= 128:
        parser.error("use 1–12 workers, a nonnegative start and 4–128 roots")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.confirm_only:
        confirm(args.source, args.out, args.workers, list(range(args.seed_start, args.seed_start + args.count)),
                (1, 2) if args.with_level_two else (1,))
    else:
        run(args.source, args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
