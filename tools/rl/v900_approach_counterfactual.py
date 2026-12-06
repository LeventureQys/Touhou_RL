"""Learn short visual action corrections from paired simulator rollouts."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import sys
import time

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.rl.v900_approach_pixel_reference import PixelReference, centers, tracked_velocities
from tools.rl.v900_approach_policy_search import BASELINE, TRAIN_FAMILIES, atomic_json, counts, paired, visible_sector
from touhou_rl.training_arena import Arena, Event
from touhou_rl.training_arena.approach import APPROACH_FAMILIES, ApproachTask
from touhou_rl.training_arena.scenarios import HIGH, LOW, SCALE, VELOCITIES

FOLLOWUPS = np.array((24, 64, 112))
WORLD_VELOCITY = VELOCITIES / SCALE
WORLD_LOW = np.asarray(LOW) / SCALE
WORLD_HIGH = np.asarray(HIGH) / SCALE
COMMIT_DECISIONS = 3
CADENCE_DECISIONS = 6
ARMS = len(VELOCITIES) + 1
TRAIN_ROOTS = list(range(111500, 111548))
DEV_ROOTS = list(range(111700, 111724))
CONFIRM_ROOTS = list(range(111800, 111848))
GATES = ((.15, .74), (.25, .72), (.35, .60))
WEIGHTS = np.array((.2, .3, .5))
ROLLOUT_HORIZON = int(FOLLOWUPS[-1])
THREAT_COUNT = 6
FIT_UPDATES = 900


def action_features(obs, guide, reference_action):
    """Only rendered positions, tracks, HUD, and recent actions reach the model."""
    image = obs.play[-1]
    player = np.argwhere(image == 255).mean(axis=0)[::-1] * 2 + 1
    sector = visible_sector(obs)
    present = centers(image)
    relative = present - player
    speed = tracked_velocities(obs.play, present, player, sector) if len(present) else np.empty((0, 2))
    near = np.argsort((relative ** 2).sum(axis=1), kind="stable")[:THREAT_COUNT]
    tracks = np.zeros((THREAT_COUNT, 5))
    tracks[:len(near), :2] = relative[near] / 32
    tracks[:len(near), 2:4] = speed[near] / 3
    tracks[:len(near), 4] = 1
    hud = (obs.hud[0, ::2] != 18).mean(axis=-1)
    global_values = np.concatenate((player / 128, (guide - player) / 32, hud, np.eye(3)[sector],
                                    tracks.ravel(), [min(len(present), 40) / 40]))

    action_ids = np.r_[reference_action, np.arange(len(VELOCITIES))]
    movements = WORLD_VELOCITY[action_ids]
    times = np.arange(1, 33)
    paths = np.clip(player + movements[:, None] * times[:, None].clip(max=2 * COMMIT_DECISIONS),
                    WORLD_LOW, WORLD_HIGH)
    if len(present):
        forecast = present[None] + times[:, None, None] * speed
        distances = np.linalg.norm(paths[:, :, None] - forecast, axis=-1).min(axis=2)
        minima = np.stack([distances[:, :h].min(axis=1) for h in (2, 6, 12, 20, 32)], axis=1)
    else:
        minima = np.full((len(action_ids), 5), 24.)
    local = np.column_stack((movements / 2.25, minima.clip(0, 24) / 12,
                             (paths[:, -1] - guide) / 32, action_ids >= 9,
                             action_ids == int(obs.act_hist[-1]), np.arange(ARMS) == 0))
    return np.concatenate((np.broadcast_to(global_values, (ARMS, len(global_values))), local), axis=1).astype(np.float32)


def branch(arena, snapshot, guide, first_action):
    view = arena.restore(snapshot)
    visual = PixelReference(*BASELINE)
    visual.guide = guide.copy()
    origin = arena.frame
    target = origin + ROLLOUT_HORIZON
    step = 0
    while not arena.done and arena.frame < target:
        nominal = visual(view)
        action = first_action if first_action >= 0 and step < COMMIT_DECISIONS else nominal
        view = arena.step(action).observation
        step += 1
    survived = arena.frame - origin
    later = (arena.outcome == Event.SUCCESS) | (
        (survived > FOLLOWUPS) | ((survived == FOLLOWUPS) & (arena.outcome != Event.HIT)))
    return later.astype(np.uint8), arena.frame, arena.outcome.name.lower(), step


def collect_root(job):
    root, family = job
    arena = Arena()
    obs = arena.reset(root, ApproachTask(family=family))
    observer = PixelReference(*BASELINE)
    photos = []
    while not arena.done:
        action = observer(obs)
        if arena.frame % (2 * CADENCE_DECISIONS) == 0:
            photos.append((arena.snapshot(), observer.guide.copy(), obs, action))
        obs = arena.step(action).observation
    endpoint, outcome = arena.frame, arena.outcome.name.lower()
    random = np.random.default_rng(root)
    chosen = {random.integers(len(photos))}
    if arena.outcome == Event.HIT:
        frame_list = np.array([row[0]["state"]["frame"] for row in photos])
        for distance in (12, 24, 48, 72):
            ix = int(np.searchsorted(frame_list, endpoint - distance, side="right") - 1)
            if ix >= 0:
                chosen.add(ix)
    elif len(photos) > 1:
        chosen.add(random.integers(len(photos)))
    state_features, survival, endpoints, frames = [], [], [], []
    actual_decisions = (endpoint + 1) // 2
    for ix in sorted(chosen):
        snap, guide, view, action = photos[ix]
        frame = snap["state"]["frame"]
        values = [branch(arena, snap, guide, alternative) for alternative in range(-1, len(VELOCITIES))]
        if values[0][1] != min(endpoint, frame + ROLLOUT_HORIZON):
            raise RuntimeError("unperturbed counterfactual did not reproduce the source continuation")
        if endpoint <= frame + ROLLOUT_HORIZON and values[0][2] != outcome:
            raise RuntimeError("unperturbed counterfactual changed terminal reason")
        state_features.append(action_features(view, guide, action))
        survival.append([x[0] for x in values])
        endpoints.append([x[1] for x in values])
        frames.append(frame)
        actual_decisions += sum(v[3] for v in values)
    return {"root": root, "family": family, "source_frames": endpoint, "source_outcome": outcome,
            "decisions": actual_decisions, "positions": frames, "features": np.stack(state_features),
            "survival": np.stack(survival), "endpoints": np.array(endpoints)}


def fit_models(features, labels, held_features, held_labels, seeds, out):
    import torch
    from torch import nn

    torch.set_num_threads(1)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    x = torch.as_tensor(features, device=device).flatten(0, 1)
    y = torch.as_tensor(labels, device=device, dtype=torch.float32).flatten(0, 1)
    test = torch.as_tensor(held_features, device=device).flatten(0, 1)
    target = torch.as_tensor(held_labels, device=device, dtype=torch.float32).flatten(0, 1)
    shape = (x.shape[-1], 96, 64, len(FOLLOWUPS))
    weights, metrics = [], []
    for seed in seeds:
        torch.manual_seed(seed)
        model = nn.Sequential(nn.Linear(shape[0], shape[1]), nn.ReLU(),
                              nn.Linear(shape[1], shape[2]), nn.ReLU(), nn.Linear(shape[2], shape[3])).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.001)
        rng = torch.Generator(device=device).manual_seed(seed + 8030)
        for _ in range(FIT_UPDATES):
            ix = torch.randint(len(y), (256,), device=device, generator=rng)
            loss = nn.functional.binary_cross_entropy_with_logits(model(x[ix]), y[ix])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
        with torch.inference_mode():
            logit = model(test)
            metric = {"seed": seed, "held_bce": float(nn.functional.binary_cross_entropy_with_logits(logit, target)),
                      "held_brier": ((logit.sigmoid() - target) ** 2).mean(0).tolist()}
        tensors = tuple(np.ascontiguousarray(t.detach().cpu().numpy()) for t in model.state_dict().values())
        np.savez(out / f"model_{seed}.npz", *tensors)
        weights.append(tensors)
        metrics.append(metric)
    return weights, metrics


def predict(models, frame_features):
    values = []
    for w0, b0, w1, b1, w2, b2 in models:
        h0 = np.maximum(0, frame_features @ w0.T + b0)
        h1 = np.maximum(0, h0 @ w1.T + b1)
        logit = h1 @ w2.T + b2
        values.append(1 / (1 + np.exp(-logit.clip(-30, 30))))
    return np.mean(values, axis=0)


class Corrector:
    """A bounded alternative for three decisions, followed by the reference."""

    def __init__(self, models=None, gate=None, *, sector=None, max_overrides=None,
                 cooldown=0, immediate_risk=None):
        self.observer = PixelReference(*BASELINE)
        self.models, self.gate = models, gate
        self.sector, self.max_overrides = sector, max_overrides
        self.cooldown, self.immediate_risk = cooldown, immediate_risk
        self.next_override = 0
        self.decision = 0
        self.remaining = 0
        self.action = 0
        self.overrides = 0

    def __call__(self, obs):
        baseline = self.observer(obs)
        query = (self.decision % CADENCE_DECISIONS == 0 and self.decision >= self.next_override
                 and (self.max_overrides is None or self.overrides < self.max_overrides)
                 and (self.sector is None or self.sector == visible_sector(obs)))
        self.decision += 1
        if self.remaining:
            self.remaining -= 1
            return self.action
        if query and self.models is not None:
            advantage, minimum_risk = self.gate
            features = action_features(obs, self.observer.guide, baseline)
            probability = predict(self.models, features)
            values = probability @ WEIGHTS
            best = int(values[1:].argmax()) + 1
            if (probability[0, -1] < minimum_risk
                    and (self.immediate_risk is None or probability[0, 0] < self.immediate_risk)
                    and values[best] >= values[0] + advantage
                    and probability[best, 0] >= probability[0, 0] - .04):
                self.action = best - 1
                self.remaining = COMMIT_DECISIONS - 1
                self.overrides += 1
                self.next_override = self.decision - 1 + self.cooldown
                return self.action
        return baseline


def evaluate_root(job):
    root, family, models, gate = job
    arena = Arena()
    obs = arena.reset(root, ApproachTask(family=family))
    policy = Corrector(models, gate)
    while not arena.done:
        obs = arena.step(policy(obs)).observation
    return {"root": root, "family": family, "arrived": arena.outcome == Event.SUCCESS,
            "frames": arena.frame, "seams": arena.progress, "overrides": policy.overrides,
            "outcome": arena.outcome.name.lower()}


def evaluate(pool, roots, families, models, gate):
    rows = list(pool.map(evaluate_root, ((seed, family, models, gate) for family in families for seed in roots),
                         chunksize=2))
    return {family: [row for row in rows if row["family"] == family] for family in families}


def run(out, workers):
    started = time.perf_counter()
    plan = {"schema": "v900.approach_counterfactual/1", "training_roots": TRAIN_ROOTS[:-8],
            "label_holdback_roots": TRAIN_ROOTS[-8:], "development_roots": DEV_ROOTS,
            "confirmation_roots": CONFIRM_ROOTS, "training_families": TRAIN_FAMILIES,
            "followups": FOLLOWUPS.tolist(), "commit_decisions": COMMIT_DECISIONS,
            "cadence_decisions": CADENCE_DECISIONS, "gates": GATES, "fit_updates": FIT_UPDATES,
            "baseline": BASELINE, "real_engine_episodes": 0}
    atomic_json(out / "plan.json", plan)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        collection = list(pool.map(collect_root, ((root, family) for family in TRAIN_FAMILIES for root in TRAIN_ROOTS),
                                   chunksize=1))
        features = np.concatenate([row.pop("features") for row in collection])
        survival = np.concatenate([row.pop("survival") for row in collection])
        endpoints = np.concatenate([row.pop("endpoints") for row in collection])
        root_rows = np.repeat([row["root"] for row in collection], [len(row["positions"]) for row in collection])
        fit = ~np.isin(root_rows, TRAIN_ROOTS[-8:])
        positive = (survival[:, 1:, -1] > survival[:, 0:1, -1]).any(1)
        negative = (survival[:, 1:, -1] < survival[:, 0:1, -1]).any(1)
        np.savez_compressed(out / "branches.npz", features=features, survival=survival, roots=root_rows,
                            endpoints=endpoints, fit_mask=fit)
        stats = {"states": len(features), "label_holdback_states": int((~fit).sum()),
                 "any_candidate_improves_112f": int(positive.sum()),
                 "any_candidate_worsens_112f": int(negative.sum()),
                 "active_simulation_decisions": sum(row["decisions"] for row in collection)}
        report = {**plan, "collection": collection, "label_stats": stats}
        atomic_json(out / "progress.json", report)
        print("counterfactuals", stats, flush=True)
        models, metrics = fit_models(features[fit], survival[fit], features[~fit], survival[~fit],
                                      (0, 1, 2), out)
        report["training"] = metrics
        report["development"] = {}
        base = evaluate(pool, DEV_ROOTS, TRAIN_FAMILIES, None, None)
        report["development"]["baseline"] = base
        for gate in GATES:
            name = str(gate)
            rows = evaluate(pool, DEV_ROOTS, TRAIN_FAMILIES, models, gate)
            report["development"][name] = rows
            print("dev", gate, counts(rows), flush=True)
        reference = counts(base)
        # Keep a fixed development selection. The confirmation set is opened once.
        best = max(GATES, key=lambda gate: (min(counts(report["development"][str(gate)])[f] - reference[f]
                                                for f in TRAIN_FAMILIES),
                                            sum(counts(report["development"][str(gate)]).values()), gate[0]))
        report["selected_gate"] = best
        atomic_json(out / "progress.json", report)
        baseline = evaluate(pool, CONFIRM_ROOTS, APPROACH_FAMILIES, None, None)
        candidate = evaluate(pool, CONFIRM_ROOTS, APPROACH_FAMILIES, models, best)
    report["confirmation"] = {"baseline": baseline, "candidate": candidate}
    report["paired"] = {f: paired(baseline[f], candidate[f]) for f in APPROACH_FAMILIES}
    report["seconds"] = time.perf_counter() - started
    atomic_json(out / "results.json", report)
    print("confirmation", counts(baseline), counts(candidate), report["paired"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    if not 1 <= args.workers <= 12:
        parser.error("workers must be between 1 and 12")
    args.out.mkdir(parents=True, exist_ok=False)
    run(args.out, args.workers)


if __name__ == "__main__":
    raise SystemExit(main())
