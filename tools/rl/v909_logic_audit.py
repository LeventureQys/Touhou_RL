"""Audit frozen neural comparisons and replay selected cases on the reference engine."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import action_mask, features, load_policy, save_json, summarize
from touhou_rl.training_arena.logic import LogicEnv, sha256


def ancestry(root):
    pending, seen, roots = [root], set(), set()
    identities = []
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        report = json.loads((path / "results.json").read_text())
        plan = report["plan"]
        identities.append({"path": str(path), "result_sha256": sha256(path / "results.json")})
        for key, value in plan.items():
            if isinstance(value, list) and ("seeds" in key or key.endswith("roots") or
                                            key in ("development", "holdout")):
                roots.update(item for item in value if isinstance(item, int))
        for name in ("training_folders", "retained_correction_sources"):
            for folder in plan.get(name, []):
                episode = json.loads((Path(folder) / "episode.json").read_text())
                roots.add(episode["seed"])
        for name in ("parent", "foundation", "source", "resume_from"):
            if plan.get(name):
                pending.append(Path(plan[name]))
    return roots, identities


def main(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    torch.set_num_threads(1)
    reports = [json.loads((source / "results.json").read_text()) for source in args.sources]
    weights = reports[0]["plan"]["weights"]
    selected = Path(reports[0]["selected"])
    models = {entry["sha256"]: load_policy(entry["path"]) for entry in weights}
    for entry in weights:
        assert sha256(entry["path"]) == entry["sha256"]
    used, ancestry_records = ancestry(args.training)
    # Development selection may inspect candidate weights but never these holdouts.
    used.update(reports[0]["plan"]["development"])
    seen, pairs, checked = set(), [], []
    decisions = {entry["sha256"]: 0 for entry in weights}
    all_selected = []
    for source, report in zip(args.sources, reports, strict=True):
        assert report["selected"] == str(selected)
        assert report["selected_sha256"] == sha256(selected)
        assert report["plan"]["weights"][0] == weights[0]
        for entry in report["plan"]["weights"]:
            assert entry in weights
            assert sha256(entry["path"]) == entry["sha256"]
        seeds = set(report["plan"]["holdout"])
        assert not seeds.intersection(used | seen), "holdout overlaps training, development or another panel"
        seen.update(seeds)
        arms = report["holdout"]
        initial = {row["seed"]: row for row in arms["initial"]}
        final = {row["seed"]: row for row in arms["selected"]}
        assert set(initial) == set(final) == seeds
        for seed in sorted(seeds):
            pairs.append(initial[seed]["deaths"] - final[seed]["deaths"])
            assert initial[seed]["reset_hash"] == final[seed]["reset_hash"]
            assert initial[seed]["reset_state"] == final[seed]["reset_state"]
        for arm, rows in arms.items():
            assert summarize(rows) == report["summary"][arm]
            for row in rows:
                folder = Path(row.get("trajectory_folder", source / f"holdout-{arm}-{row['seed']}"))
                assert sha256(folder / "trajectory.npz") == row["trajectory_sha256"]
                assert row["termination_rule"] == "native game-over flag or native exit"
                assert all(audio["muted"] for audio in row["audio"])
                assert row["reset_state"]["gameplay_frame"] == 2
                assert row["reset_attempts"][-1]["accepted"]
                with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
                    assert len(data["action"]) == row["decisions"]
                    assert int(data["frame"][-1]) == row["frames"]
                    assert np.array_equal(data["mask"], [action_mask(a) for a in data["action"]])
                    with torch.inference_mode():
                        model = models[row["checkpoint_sha256"]]
                        actions = [int(model(torch.from_numpy(x).float())[0].argmax())
                                   for x in data["features"]]
                    assert np.array_equal(actions, data["action"]), (arm, row["seed"])
                    decisions[row["checkpoint_sha256"]] += len(actions)
                if arm == "selected":
                    all_selected.append((row, folder))
        checked.append({"path": str(source), "result_sha256": sha256(source / "results.json"),
                        "summary": report["summary"]})
        print("audited", source, report["summary"], flush=True)
    # Select a case with improvement, any regression, then a distinct stable case.
    choices = []
    for predicate in (lambda x: x > 0, lambda x: x < 0, lambda x: x == 0):
        for delta, item in zip(pairs, all_selected, strict=True):
            if predicate(delta) and item not in choices:
                choices.append(item)
                break
    for item in all_selected:
        if len(choices) >= 3:
            break
        if item not in choices:
            choices.append(item)
    replays = []
    for expected, folder in choices:
        seed = expected["seed"]
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            masks, frames, vectors, actions = [data[k].copy() for k in ("mask", "frame", "features", "action")]
        with LogicEnv(args.reference, args.game, args.out / f"reference-{seed}") as env:
            state = env.reset(seed)
            assert state == expected["reset_state"]
            assert env.reset_reply["hash"] == expected["reset_hash"]
            previous, samples = 2, 0
            for i, (mask, frame) in enumerate(zip(masks, frames, strict=True)):
                if i % 32 == 0:
                    vector, _ = features(state, env.hazards(), previous)
                    assert np.allclose(vector, vectors[i], atol=1e-6, rtol=0), (seed, i)
                    samples += 1
                count = int(frame) - (int(frames[i-1]) if i else 0)
                reply = env.client.step(int(mask), count)
                assert int(reply["advanced"]) == count
                state = env.state()
                previous = int(actions[i])
            assert state == expected["final_state"], seed
        replays.append({"seed": seed, "frames": expected["frames"], "decisions": len(actions),
                        "full_feature_checks": samples, "final_state_equal": True,
                        "audio": env.audio})
        print("reference replay", replays[-1]["seed"], "matched", flush=True)
    delta = np.asarray(pairs)
    rng = np.random.default_rng(909)
    boot = rng.choice(delta, (20000, len(delta)), replace=True).mean(1)
    result = {"comparisons": checked, "training_ancestry": ancestry_records,
              "holdout_root_disjoint": True, "holdout_roots": sorted(seen),
              "selected": str(selected), "selected_sha256": sha256(selected),
              "neural_decisions_verified": decisions, "reference_sha256": sha256(args.reference),
              "reference_replays": replays,
              "paired_death_difference": {"positive_is_improvement": True, "episodes": len(delta),
                  "improved": int((delta > 0).sum()), "worsened": int((delta < 0).sum()),
                  "unchanged": int((delta == 0).sum()), "mean": float(delta.mean()),
                  "bootstrap_95_percentile": np.quantile(boot, [.025, .975]).tolist(),
                  "bootstrap_draws": 20000, "bootstrap_seed": 909}}
    save_json(args.out / "verification.json", result)
    print("verified decisions", decisions, result["paired_death_difference"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sources", type=Path, nargs="+", required=True)
    for key in ("training", "reference", "game", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    main(parser.parse_args())
