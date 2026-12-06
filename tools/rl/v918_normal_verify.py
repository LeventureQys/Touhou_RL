"""Independently audit full Normal neural runs and replay on the frozen reference."""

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

from tools.rl.v904_logic_learning import Recipe, action_mask, load_policy, save_json
from tools.rl.v912_normal_campaign import campaign_features, cleared
from tools.rl.v915_normal_risk import action_observations
from touhou_rl.training_arena.logic import LogicEnv, sha256


def audit(args):
    args.out.mkdir(parents=True, exist_ok=False)
    shutil.copy2(__file__, args.out / "runner_source.py")
    torch.set_num_threads(1)
    report = json.loads((args.source / "results.json").read_text())
    plan = report["plan"]
    selected = Path(report.get("selected") or plan["checkpoint"])
    assert sha256(selected) == report.get("selected_sha256", plan.get("checkpoint_sha256"))
    model = load_policy(selected)
    source_plan = plan
    if "sources" not in source_plan:
        if args.training_source is None:
            raise ValueError("provide --training-source when auditing a plain campaign panel")
        source_plan = json.loads((args.training_source / "training.json").read_text())["plan"]
    training = {item["seed"] for item in source_plan["sources"]}
    training.update(plan.get("development", []))
    training.update(plan.get("training_roots", []))
    pending = []
    if plan.get("foundation"):
        pending.append(Path(plan["foundation"]).parent)
    if selected.parent.resolve() != args.source.resolve():
        pending.append(selected.parent)
    ancestry = []
    seen = set()
    while pending:
        root = pending.pop()
        if root in seen:
            continue
        seen.add(root)
        metadata = next((root/name for name in ("training.json","plan.json","results.json") if (root/name).is_file()), None)
        if metadata is None:
            continue
        info = json.loads(metadata.read_text())
        ancestor = info.get("plan", info)
        ancestry.append({"path": str(metadata), "sha256": sha256(metadata)})
        for key in ("development", "validation", "training_roots", "seeds"):
            training.update(value for value in ancestor.get(key, []) if isinstance(value, int))
        training.update(item["seed"] for item in ancestor.get("sources", []) if "seed" in item)
        if ancestor.get("foundation"):
            pending.append(Path(ancestor["foundation"]).parent)
    rows = report["episodes"]
    assert not training.intersection(row["seed"] for row in rows)
    recipe = Recipe(**plan["teacher_recipe"])
    decisions = 0
    single_rechecks = 0
    for row in rows:
        folder = args.source / f"campaign-{row['seed']}"
        assert sha256(folder / "trajectory.npz") == row["trajectory_sha256"]
        assert row["checkpoint_sha256"] == sha256(selected)
        assert row["normal_cleared"] == cleared(row["final_native_status"], row["visited_stages"])
        assert all(item["muted"] for item in row["audio"])
        assert row["reset_state"]["lives_remaining"] == 2 and row["reset_state"]["bombs_remaining"] == 3
        assert row["final_native_status"]["retries"] == 0
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            assert len(data["action"]) == row["decisions"]
            assert int(data["frame"][-1]) == row["frames"]
            assert np.array_equal(data["mask"], [action_mask(value) for value in data["action"]])
            with torch.inference_mode():
                expected = np.concatenate([model(torch.from_numpy(part).float())[0].argmax(-1).numpy()
                                           for part in np.array_split(data["features"], max(1, len(data["features"])//512))])
            differing = np.flatnonzero(expected != data["action"])
            with torch.inference_mode():
                for index in differing:
                    expected[index] = int(model(torch.from_numpy(data["features"][index]).float())[0].argmax())
            single_rechecks += len(differing)
            assert np.array_equal(expected, data["action"])
            decisions += len(expected)
    replays = []
    successes = [row for row in rows if row["normal_cleared"]]
    chosen = successes[:args.replays] or rows[:1]
    for row in chosen:
        folder = args.source / f"campaign-{row['seed']}"
        with np.load(folder / "trajectory.npz", allow_pickle=False) as data:
            frames, masks, actions, observations = [data[key].copy() for key in ("frame", "mask", "action", "features")]
        with LogicEnv(args.reference, args.game, args.out / f"reference-{row['seed']}") as env:
            state = env.reset(row["seed"])
            assert state == row["reset_state"] and env.reset_reply["hash"] == row["reset_hash"]
            previous, cooldown, samples = 2, 0, 0
            visited = [0]
            for i, (frame, mask, action) in enumerate(zip(frames, masks, actions, strict=True)):
                if i % 128 == 0:
                    world = env.hazards()
                    vector, physical = campaign_features(state, world, previous)
                    extra, _ = action_observations(state, world, physical, recipe, cooldown)
                    actual = np.concatenate((vector, extra))
                    if not np.allclose(actual, observations[i], atol=1e-6, rtol=0):
                        differences = np.flatnonzero(np.abs(actual-observations[i]) > 1e-6)
                        save_json(args.out / "feature_mismatch.json", {"seed": row["seed"], "decision": i,
                                  "frame": state["frame"], "state": state, "indices": differences.tolist(),
                                  "actual": actual[differences].tolist(), "expected": observations[i][differences].tolist(),
                                  "reference": str(args.reference), "reference_sha256": sha256(args.reference)})
                        raise AssertionError((row["seed"], i, differences[:12].tolist()))
                    samples += 1
                before = state
                count = int(frame)-(int(frames[i-1]) if i else 0)
                reply = env.client.step(int(mask), count)
                assert int(reply["advanced"]) == count
                state = env.state()
                if int(state["stage"]) != visited[-1]:
                    visited.append(int(state["stage"]))
                cooldown = max(0, cooldown-count)
                if action % 2 and before["bombs_remaining"] > 0:
                    cooldown = 32
                previous = int(action)
            assert state == row["final_state"]
            assert visited == row["visited_stages"]
            supervisor = env.client.debug()
            if row["normal_cleared"]:
                assert supervisor["curState"] == "9" and int(state["stage"]) in (6, 7)
            replays.append({"seed": row["seed"], "frames": row["frames"], "neural_actions": len(actions),
                            "full_feature_checks": samples, "states_and_path_equal": True,
                            "reference_supervisor": supervisor, "normal_cleared": row["normal_cleared"],
                            "audio": env.audio})
        print("Normal reference replay", row["seed"], row["normal_cleared"], "matched", flush=True)
    save_json(args.out / "verification.json", {"source": str(args.source), "source_sha256": sha256(args.source / "results.json"),
              "checkpoint": str(selected), "checkpoint_sha256": sha256(selected), "episodes": len(rows),
              "neural_actions_verified": decisions, "training_validation_roots_disjoint": True,
              "training_selection_ancestry": ancestry, "single_state_numeric_rechecks": single_rechecks,
              "reference_sha256": sha256(args.reference), "reference_replays": replays})
    print("Normal verified", decisions, "neural decisions", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "game", "out"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--training-source", type=Path)
    audit(parser.parse_args())
