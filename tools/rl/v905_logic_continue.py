"""Continue state-policy data aggregation with retained lineage and frozen evaluation."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import (
    Recipe, StatePolicy, episode, policy_rank, save_json, summarize,
)
from touhou_rl.training_arena.logic import sha256
from touhou_rl.v400.gym.protocol import HarnessError


def correction_lineage(parent):
    pending = [parent]
    seen = set()
    folders = set()
    while pending:
        root = pending.pop()
        if root in seen:
            continue
        seen.add(root)
        report = json.loads((root / "results.json").read_text())
        folders.update(path for path in root.glob("collect-*-*") if (path / "episode.json").is_file())
        for key in ("resume_from", "parent"):
            source = report["plan"].get(key)
            if source:
                pending.append(Path(source))
    return sorted(folders), sorted(seen)


def retry_episode(job):
    job = list(job)
    base = Path(job[2])
    for attempt in range(3):
        folder = base if attempt == 0 else base.with_name(base.name + f"-retry-{attempt}")
        job[2] = str(folder)
        try:
            row = episode(tuple(job))
            row["trajectory_folder"] = str(folder)
            return row
        except HarnessError as error:
            save_json(folder / "failed_attempt.json", {"error": str(error), "attempt": attempt})
            if attempt == 2:
                raise


def load_training(folders):
    features, labels = [], []
    for folder in folders:
        record = json.loads((folder / "episode.json").read_text())
        path = folder / "trajectory.npz"
        if sha256(path) != record["trajectory_sha256"]:
            raise ValueError(f"training trajectory identity mismatch: {path}")
        with np.load(path, allow_pickle=False) as source:
            features.append(source["features"].astype(np.float32))
            labels.append(source["teacher"].astype(np.int64))
    return torch.from_numpy(np.concatenate(features)), torch.from_numpy(np.concatenate(labels))


def fit(parent, folders, output, iteration, updates):
    torch.set_num_threads(1)
    torch.manual_seed(90500 + iteration)
    x, y = load_training(folders)
    model = StatePolicy()
    model.load_state_dict(torch.load(parent, weights_only=True, map_location="cpu"))
    optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.001)
    # The observed DYING indicator is part of the native state feature contract.
    dying = x[:, 10] > .5
    weights = torch.ones(len(x))
    weights[dying] = 4
    class_count = torch.bincount(y, minlength=72).float()
    joint_weight = (len(y) / class_count.clamp_min(1)).pow(.2).clamp_max(3)
    bomb_count = torch.bincount(y % 2, minlength=2).float()
    bomb_weight = (len(y) / bomb_count.clamp_min(1)).sqrt().clamp_max(6)
    totals = []
    for _ in range(updates):
        selected = torch.multinomial(weights, 256, replacement=True)
        logits, _ = model(x[selected])
        joint = F.cross_entropy(logits, y[selected], weight=joint_weight)
        shaped = logits.reshape(-1, 18, 2, 2)
        bomb_logits = torch.logsumexp(shaped, dim=(1, 2))
        shoot_logits = torch.logsumexp(shaped, dim=(1, 3))
        bomb = F.cross_entropy(bomb_logits, y[selected] % 2, weight=bomb_weight)
        shoot = F.cross_entropy(shoot_logits, (y[selected] % 4) // 2)
        loss = joint + .5 * bomb + .2 * shoot
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.)
        optimizer.step()
        totals.append((float(joint.detach()), float(bomb.detach()), float(shoot.detach())))
    torch.save(model.state_dict(), output)
    mean = np.mean(totals, axis=0)
    return {"unique_rows": len(x), "dying_rows": int(dying.sum()),
            "joint_loss": float(mean[0]), "bomb_loss": float(mean[1]), "shoot_loss": float(mean[2]),
            "updates": updates}


def panel(pool, args, name, seeds, recipe, checkpoint):
    rows = []
    jobs = []
    digest = sha256(checkpoint) if checkpoint else None
    for seed in seeds:
        folder = args.out / f"{name}-{seed}"
        attempts = [folder, *sorted(args.out.glob(folder.name + "-attempt-*")),
                    *sorted(args.out.glob(folder.name + "-retry-*"))]
        completed = next((path for path in attempts if (path / "episode.json").is_file()), None)
        if completed is not None:
            row = json.loads((completed / "episode.json").read_text())
            if (row["checkpoint_sha256"] != digest or
                    sha256(completed / "trajectory.npz") != row["trajectory_sha256"]):
                raise ValueError(f"completed cell identity mismatch: {completed}")
            row["trajectory_folder"] = str(completed)
            rows.append(row)
        else:
            if folder.exists():
                attempt = 1
                while folder.with_name(folder.name + f"-attempt-{attempt}").exists():
                    attempt += 1
                folder = folder.with_name(folder.name + f"-attempt-{attempt}")
            jobs.append((str(args.binary), str(args.game), str(folder), seed,
                         "student" if checkpoint else "teacher", str(checkpoint) if checkpoint else None,
                         recipe, args.cap))
    rows.extend(pool.map(retry_episode, jobs))
    return sorted(rows, key=lambda row: row["seed"])


def run(args):
    torch.set_num_threads(1)
    parent = json.loads((args.parent / "results.json").read_text())
    foundation = json.loads((args.foundation / "results.json").read_text())
    initial = Path(parent["selected"])
    if not initial.is_file():
        initial = args.parent / parent["selected"]
    if sha256(initial) != parent["selected_sha256"]:
        raise ValueError("parent weight identity mismatch")
    recipe = Recipe(**parent["plan"]["teacher_recipe"])
    retained, sources = correction_lineage(args.parent)
    retained.extend(sorted(path for path in args.foundation.glob("ppo-*-*") if path.is_dir()))
    demonstrations = [args.foundation / f"demonstration-{seed}"
                      for seed in foundation["plan"]["train_seeds"]]
    training = list(range(args.train_start, args.train_start + args.rounds * args.batch))
    development = list(range(args.dev_start, args.dev_start + 8))
    holdout = list(range(args.holdout_start, args.holdout_start + args.holdout_count))
    if len(set(training + development + holdout)) != len(training + development + holdout):
        raise ValueError("training, development and holdout roots overlap")
    plan = {"parent": str(args.parent), "foundation": str(args.foundation),
            "initial": str(initial), "initial_sha256": sha256(initial),
            "binary_sha256": sha256(args.binary), "teacher_recipe": recipe.__dict__,
            "retained_correction_sources": [str(path) for path in retained],
            "lineage_roots": [str(path) for path in sources],
            "training_roots": training, "development_roots": development, "holdout_roots": holdout,
            "rounds": args.rounds, "batch": args.batch, "updates": args.updates,
            "loss": "joint action CE + 0.5 bomb marginal CE + 0.2 shoot marginal CE",
            "sampling": "DYING states weighted 4, other states weighted 1",
            "termination": "native game-over flag or native exit",
            "policy_inputs": "native state and hazard features, 72 neural action outputs"}
    if args.finalize_only:
        saved_plan = json.loads((args.out / "plan.json").read_text())
        if saved_plan != plan:
            raise ValueError("resume arguments differ from the recorded plan")
    else:
        save_json(args.out / "plan.json", plan)
    started = time.perf_counter()
    selected = initial
    rounds = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        if args.finalize_only:
            saved = json.loads((args.out / "selection.json").read_text())
            selected = Path(saved["selected"])
            if sha256(selected) != saved["selected_sha256"]:
                raise ValueError("selected checkpoint changed before evaluation recovery")
            initial_dev = saved["initial_development"]
            best_dev = saved["selected_development"]
            rounds = json.loads((args.out / "progress.json").read_text())["rounds"]
        else:
            initial_dev = panel(pool, args, "initial-dev", development, recipe, initial)
            best_dev = initial_dev
        for iteration in range(0 if args.finalize_only else args.rounds):
            seeds = training[iteration * args.batch:(iteration + 1) * args.batch]
            rows = panel(pool, args, f"collect-{iteration}", seeds, recipe, selected)
            retained.extend(Path(row["trajectory_folder"]) for row in rows)
            checkpoint = args.out / f"candidate-{iteration+1}.pt"
            metrics = fit(selected, demonstrations + retained, checkpoint, iteration, args.updates)
            candidate_dev = panel(pool, args, f"dev-{iteration}", development, recipe, checkpoint)
            promoted = policy_rank(candidate_dev) > policy_rank(best_dev)
            if promoted:
                selected, best_dev = checkpoint, candidate_dev
            rounds.append({"round": iteration + 1, "collection": summarize(rows), "fit": metrics,
                           "candidate_development": summarize(candidate_dev), "promoted": promoted,
                           "selected": str(selected), "selected_development": summarize(best_dev)})
            save_json(args.out / "progress.json", {"status": "running", "rounds": rounds,
                      "selected": str(selected), "selected_sha256": sha256(selected)})
            print("continuation", rounds[-1], flush=True)
        save_json(args.out / "selection.json", {"selected": str(selected),
                  "selected_sha256": sha256(selected), "initial_development": initial_dev,
                  "selected_development": best_dev})
        final = {"initial": panel(pool, args, "holdout-initial", holdout, recipe, initial),
                 "selected": panel(pool, args, "holdout-selected", holdout, recipe, selected)}
        teacher = panel(pool, args, "teacher-reference", holdout[:8], recipe, None)
    report = {"plan": plan, "rounds": rounds, "selected": str(selected),
              "selected_sha256": sha256(selected), "holdout": final,
              "teacher_reference": teacher, "summary": {key: summarize(rows) for key, rows in final.items()},
              "seconds": time.perf_counter() - started}
    save_json(args.out / "results.json", report)
    save_json(args.out / "progress.json", {"status": "completed", "selected": str(selected),
              "selected_sha256": sha256(selected), "rounds": rounds})
    print("continuation final", report["summary"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "parent", "foundation", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--updates", type=int, default=1800)
    parser.add_argument("--cap", type=int, default=24000)
    parser.add_argument("--train-start", type=int, default=25700)
    parser.add_argument("--dev-start", type=int, default=25800)
    parser.add_argument("--holdout-start", type=int, default=25900)
    parser.add_argument("--holdout-count", type=int, default=32)
    parser.add_argument("--finalize-only", action="store_true")
    args = parser.parse_args()
    if not 1 <= args.rounds <= 12 or not 1 <= args.batch <= 8 or not 1 <= args.workers <= 8:
        parser.error("use 1–12 rounds, 1–8 trajectories per round and 1–8 workers")
    args.out.mkdir(parents=True, exist_ok=args.finalize_only)
    snapshot = "recovery_source.py" if args.finalize_only else "runner_source.py"
    snapshot_path = args.out / snapshot
    index = 1
    while snapshot_path.exists():
        snapshot_path = args.out / f"{Path(snapshot).stem}-{index}.py"
        index += 1
    shutil.copy2(__file__, snapshot_path)
    run(args)
