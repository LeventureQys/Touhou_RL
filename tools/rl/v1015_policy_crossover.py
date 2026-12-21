"""Measure 4B and post-4B effects of two frozen Normal policies on shared roots."""

import argparse
from itertools import product
import json
import os
from pathlib import Path
import socket
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.rl.l01_seeds import check
from tools.rl.v904_logic_learning import Recipe, load_policy, save_json
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v985_fast_campaign import batch_campaigns
from tools.rl.v990_fast_rollout_audit import audit
from touhou_rl.training_arena.logic import require_muted, sha256
from touhou_rl.training_arena.phase_logic import PhaseLogicEnv


class StageCrossover(nn.Module):
    """Choose a frozen controller from the current native stage observation."""

    def __init__(self, phi, candidate, candidate_in_4b):
        super().__init__()
        self.phi = phi
        self.candidate = candidate
        self.candidate_in_4b = candidate_in_4b
        self.input_features = 522
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1

    def forward(self, x):
        phi_logits, phi_value = self.phi(x)
        candidate_logits, candidate_value = self.candidate(x)
        if self.candidate_in_4b:
            use_candidate = x[..., 164] > 0.5
        else:
            use_candidate = (x[..., 165] > 0.5) | (x[..., 167] > 0.5)
        return (
            torch.where(use_candidate.unsqueeze(-1), candidate_logits, phi_logits),
            torch.where(use_candidate, candidate_value, phi_value),
        )


def load_episode(folder, seed, checkpoint):
    row = json.loads((folder / "episode.json").read_bytes())
    status = row["final_native_status"]
    start = row["reset_state"]
    assert row["seed"] == seed and row["checkpoint_sha256"] == sha256(checkpoint)
    assert row["mode"] == "student" and row["stochastic_decisions"] == 0
    assert row["start_stage"] == 0 and row["warm_prefix"] is None and row["decision_frames"] == 2
    assert start["difficulty"] == 1 and start["character"] == start["shot_type"] == 0
    assert (start["lives_remaining"], start["bombs_remaining"], start["player_power"]) == (2, 3, 0)
    assert status["practice"] == status["retries"] == 0
    assert row["end"] in ("normal_clear", "game_over", "ending_without_verified_clear")
    assert row["normal_cleared"] == cleared(status, row["visited_stages"])
    require_muted(folder / "game")
    trace = folder / "trajectory.npz"
    assert sha256(trace) == row["trajectory_sha256"]
    with np.load(trace, allow_pickle=False) as data:
        arrays = {key: data[key] for key in ("features", "stage", "frame", "mask", "action")}
    for stage in (4, 5, 7):
        assert np.array_equal(arrays["features"][:, 160 + stage] > 0.5, arrays["stage"] == stage)
    return row, arrays


def check_prefix(left, right, stop_stage):
    """Test the common history, including the observation at handoff."""
    first_row, first = left
    other_row, other = right
    assert first_row["reset_hash"] == other_row["reset_hash"]
    before = int(np.count_nonzero(first["stage"] < stop_stage))
    assert before == np.count_nonzero(other["stage"] < stop_stage)
    for key in ("stage", "frame", "mask", "action"):
        assert np.array_equal(first[key][:before], other[key][:before]), (stop_stage, key)
    assert np.array_equal(first["features"][:before + 1], other["features"][:before + 1])
    events = [e for e in first_row["events"] if e["state"]["stage"] <= stop_stage]
    assert events == [e for e in other_row["events"] if e["state"]["stage"] <= stop_stage]
    return before


def parent_actions(model, inputs):
    with torch.inference_mode():
        logits, _ = model(inputs)
        top = logits.topk(2).values
        for i in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
            logits[i], _ = model(inputs[i])
        return logits.argmax(-1).numpy()


def verify_router(arrays, phi, candidate, candidate_in_4b):
    stage = arrays["stage"]
    use_candidate = (stage == 4) if candidate_in_4b else np.isin(stage, (5, 7))
    for start in range(0, len(stage), 512):
        chunk = slice(start, start + 512)
        inputs = torch.from_numpy(arrays["features"][chunk])
        expected = np.where(use_candidate[chunk], parent_actions(candidate, inputs), parent_actions(phi, inputs))
        assert np.array_equal(expected, arrays["action"][chunk]), start
    return int(use_candidate.sum())


def summarize(rows):
    wins = {name: sum(row["clear"][name] for row in rows) for name in ("PP", "CP", "PC", "CC")}
    contrasts = {}
    for label, left, right in (
        ("4B_with_Phi_late", "PP", "CP"), ("4B_with_candidate_late", "PC", "CC"),
        ("late_with_Phi_4B", "PP", "PC"), ("late_with_candidate_4B", "CP", "CC"),
        ("candidate_vs_Phi", "PP", "CC"),
    ):
        rescued = [r["seed"] for r in rows if not r["clear"][left] and r["clear"][right]]
        lost = [r["seed"] for r in rows if r["clear"][left] and not r["clear"][right]]
        contrasts[label] = {"rescued": rescued, "lost": lost, "net": len(rescued) - len(lost)}
    patterns = {}
    for a, b, c, d in product((False, True), repeat=4):
        matching = [r["seed"] for r in rows if list(r["clear"].values()) == [a, b, c, d]]
        if matching:
            patterns["".join(str(int(x)) for x in (a, b, c, d))] = matching
    return {"roots": len(rows), "arm_order": ["PP", "CP", "PC", "CC"],
            "wins": wins, "contrasts": contrasts, "outcome_patterns": patterns, "rows": rows}


def run(args):
    assert __debug__ and os.environ.get("SDL_AUDIODRIVER") == "dummy"
    assert 0 < len(args.seeds) == len(set(args.seeds)) and 1 <= args.batch <= 8
    check(args.seeds, "training")
    pin = json.loads(Path("configs/normal/phase_masked_development.json").read_bytes())
    assert sha256(args.binary) == pin["binary_sha256"] and sha256(args.phi) == pin["checkpoint_sha256"]
    assert all(sha256(args.game / name) == digest for name, digest in pin["game_assets"].items())
    registry = Path(".tmp_v955_acceptance_registry_20261130")
    assert sha256(registry / "panel-000.json") == "c44f2511bb92f410a541f6b1e873cf5f511e5989370d3c074a9313abef3d5d91"
    control_sha = sha256(args.candidate)
    for directory, expected in ((args.pp, pin["checkpoint_sha256"]), (args.cc, control_sha)):
        plan = json.loads((directory / "plan.json").read_bytes())
        assert plan["binary_sha256"] == pin["binary_sha256"] and plan["checkpoint_sha256"] == expected
        assert plan["purpose"] == "training" and plan["mode"] == "student" and plan["cap"] == 180000
        assert set(args.seeds) <= set(plan["seeds"])
    args.out.mkdir()
    torch.set_num_threads(1)
    phi = load_policy(args.phi)
    candidate = load_policy(args.candidate)
    recipe = Recipe(**pin["recipe"])
    paths = {"PP": args.phi, "CC": args.candidate}
    dirs = {"PP": args.pp, "CC": args.cc}
    for name, first in (("CP", True), ("PC", False)):
        paths[name] = args.out / f"{name}.ts"
        dirs[name] = args.out / name
        torch.jit.script(StageCrossover(phi, candidate, first).eval()).save(str(paths[name]))
    sources = {"crossover": sha256(Path(__file__))}
    sources.update({p: sha256(Path(p)) for p in pin["source_sha256"]})
    save_json(args.out / "plan.json", {
        "host": socket.gethostname(), "argv": sys.argv,
        "hypothesis": "Separate 4B effects carried to the late game from late controller effects",
        "purpose": "exposed training-root diagnosis", "seeds": args.seeds, "batch": args.batch,
        "checkpoint_sha256": {arm: sha256(p) for arm, p in paths.items()}, "sources": sources,
        "binary_sha256": pin["binary_sha256"], "game_sha256": pin["game_assets"], "recipe": pin["recipe"],
        "controls": {arm: str(dirs[arm]) for arm in ("PP", "CC")},
    })
    for name in ("CP", "PC"):
        for offset in range(0, len(args.seeds), args.batch):
            batch = args.seeds[offset:offset + args.batch]
            print("running", name, batch, flush=True)
            batch_campaigns(args.binary, args.game, dirs[name], batch, paths[name], recipe,
                            cap=180000, env_class=PhaseLogicEnv)
    rows = []
    for seed in args.seeds:
        loaded, proofs = {}, {}
        for arm in ("PP", "CP", "PC", "CC"):
            folder = dirs[arm] / f"campaign-{seed}"
            loaded[arm] = load_episode(folder, seed, paths[arm])
            proofs[arm] = audit(folder, paths[arm], 0)
            assert proofs[arm]["deterministic_actions_checked"] == loaded[arm][0]["decisions"]
            if arm in ("CP", "PC"):
                proofs[arm]["routing_decisions_using_candidate"] = verify_router(
                    loaded[arm][1], phi, candidate, arm == "CP"
                )
        before_4b = check_prefix(loaded["PP"], loaded["CC"], 4)
        same_before_5 = {
            "Phi_4B": check_prefix(loaded["PP"], loaded["PC"], 5),
            "candidate_4B": check_prefix(loaded["CC"], loaded["CP"], 5),
        }
        rows.append({
            "seed": seed, "clear": {arm: row["normal_cleared"] for arm, (row, _) in loaded.items()},
            "terminal": {arm: row["end"] for arm, (row, _) in loaded.items()},
            "entries": {arm: {e["state"]["stage"]: {k: e["state"][k] for k in
                          ("lives_remaining", "bombs_remaining", "player_power", "deaths")}
                          for e in row["events"] if e["state"]["stage"] in (4, 5, 7)}
                        for arm, (row, _) in loaded.items()},
            "equal_prefix_decisions_before_4b": before_4b,
            "equal_prefix_decisions_before_5": same_before_5, "action_reward_audits": proofs,
        })
        save_json(args.out / "progress.json", summarize(rows))
    save_json(args.out / "verification.json", summarize(rows))
    print(summarize(rows)["wins"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("binary", "game", "phi", "candidate", "pp", "cc", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--batch", type=int, default=4)
    run(parser.parse_args())
