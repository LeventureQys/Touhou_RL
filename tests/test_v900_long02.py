"""Tests for the V9.0 LONG-02 batch A runner (offline in-repo arena only).

The point of these tests is the pre-registered observability claim: the three goal dimensions may
only read the **current** frame, and mutating ``goal[frame+1:]``, ``open_window[frame+1:]`` or the
whole ``waves`` table must leave the encoded vector bit for bit unchanged.  The learner must also be
the frozen b6 optimiser so ``base74w`` can replay b8's ``window_dagger`` weight chain.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


long02 = _load("v900_long02_under_test", REPO / "tools/rl/v900_long02.py")
dagger, curriculum, b6 = long02.DAGGER, long02.CURRICULUM, long02.B6
CONFIG = json.loads((REPO / "configs/v900/long02/a.json").read_text(encoding="utf-8"))
torch.set_num_threads(1)

COUNT = {"decisions": 0}
_ORIGINAL_SPEND = dagger.Budget.spend


def _counting_spend(self):
    COUNT["decisions"] += 1
    return _ORIGINAL_SPEND(self)


dagger.Budget.spend = _counting_spend


# ---------------------------------------------------------------------------
# configuration and lineage
# ---------------------------------------------------------------------------
def test_config_is_the_pre_registered_window_batch():
    assert CONFIG["ticket"] == "LONG-02" and CONFIG["task"] == "window"
    assert CONFIG["difficulty"] == 1 and CONFIG["quota"] == 39 and CONFIG["goal_dims"] == 3
    assert CONFIG["learner"]["teacher"] == "geometry_full"
    assert CONFIG["learner"]["train_family"] == "train"
    assert CONFIG["learner"]["dagger_rounds"] == 3
    assert CONFIG["learner"]["rollout_roots_per_round"] == 6
    assert CONFIG["arms"]["base74w"]["features"] == 74
    assert CONFIG["arms"]["goal_zero"]["features"] == 77
    assert CONFIG["arms"]["goal_rel"]["features"] == 77
    assert long02.config_freeze(CONFIG)["matches"] is True
    assert all(long02.config_freeze(CONFIG)["checks"].values())


def test_development_roots_are_reserved_and_never_reuse_long01():
    groups = long02.expand_roots(CONFIG)
    assert groups["dev_a2"] == tuple(range(9300, 9332)) and len(groups["dev_a2"]) == 32
    assert groups["dev_b2"] == tuple(range(9332, 9364)) and len(groups["dev_b2"]) == 32
    assert not (set(groups["dev_a2"]) & set(groups["dev_b2"]))
    assert not (set(groups["dev_a2"]) | set(groups["dev_b2"])) & set(range(9200, 9264))  # LONG-01 keeps 9200-9263
    prior = set(groups["train"]) | set(groups["diag"]) | set(groups["holdout_pool"])
    assert not (set(groups["dev_a2"]) & prior) and not (set(groups["dev_b2"]) & prior)
    inventory = long02.roots_inventory(CONFIG, "test")
    assert inventory["mutual_exclusion_all_passed"] is True


def test_lineage_violation_is_refused():
    broken = json.loads(json.dumps(CONFIG))
    broken["roots"]["dev_b2"] = [9200, 9231]  # LONG-01's roots
    with pytest.raises(ValueError):
        long02.roots_inventory(broken, "test")


# ---------------------------------------------------------------------------
# the three goal dims: values, widths, and the future-leak audit
# ---------------------------------------------------------------------------
def fresh_arena(root: int = 9000, family: str = "train"):
    arena = dagger.Arena(pixels=False)
    arena.reset(int(root), dagger.Task("window", 1, family))
    return arena


def test_goal_offset_reads_the_current_frame_only():
    arena = fresh_arena()
    frame = int(arena.frame)
    expected = np.asarray([(float(arena.episode.goal[frame][0]) - float(arena.position[0])) / long02.SPAN[0],
                           (float(arena.episode.goal[frame][1]) - float(arena.position[1])) / long02.SPAN[1],
                           1.0 if bool(arena.episode.open_window[frame]) else 0.0], dtype=np.float32)
    assert np.array_equal(long02.goal_offset(arena), expected)
    assert long02.goal_offset(arena).shape == (3,)
    assert long02.SPAN[0] == 1920 and long02.SPAN[1] == 1680


def test_widths_and_parameter_counts_are_the_expected_ones():
    assert long02.WIDTH == {"base74w": 74, "goal_zero": 77, "goal_rel": 77}
    narrow = long02.build_matrices if False else None
    assert sum(p.numel() for p in long02.nn.Sequential(
        long02.nn.Linear(74, 256), long02.nn.ReLU(), long02.nn.Linear(256, 256), long02.nn.ReLU(),
        long02.nn.Linear(256, long02.ACTIONS)).parameters()) == 89618
    assert sum(p.numel() for p in long02.nn.Sequential(
        long02.nn.Linear(77, 256), long02.nn.ReLU(), long02.nn.Linear(256, 256), long02.nn.ReLU(),
        long02.nn.Linear(256, long02.ACTIONS)).parameters()) == 90386
    arena = fresh_arena()
    assert long02.arm_input(arena, "current").shape == (74,)
    assert long02.arm_input(arena, "zero_padding").shape == (77,)
    assert long02.arm_input(arena, "goal_offset").shape == (77,)


def test_zero_padding_control_is_exactly_three_zeros():
    arena = fresh_arena()
    vector = long02.arm_input(arena, "zero_padding")
    assert np.array_equal(vector[74:], np.zeros(3, dtype=np.float32))
    assert np.array_equal(vector[:74], dagger.encode_current(arena))


def test_mutating_the_future_does_not_move_the_encoded_vector():
    arena = fresh_arena()
    for _ in range(8):
        if arena.done:
            break
        arena.step(int(long02.TEACHER(arena)))
    assert not arena.done
    clean = long02.arm_input(arena, "goal_offset")
    poisoned_arena = long02._poisoned_arena(arena, "train", 9000)
    poisoned = long02.arm_input(poisoned_arena, "goal_offset")
    assert np.array_equal(clean, poisoned)
    # the mutation really did change the future of the copied episode
    frame = int(arena.frame)
    assert poisoned_arena.episode.goal[frame + 1][0] != arena.episode.goal[frame + 1][0]
    assert not np.array_equal(np.asarray(poisoned_arena.episode.waves), np.asarray(arena.episode.waves))


# ---------------------------------------------------------------------------
# learner, teacher and decomposition
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1])
def test_fit_policy_reproduces_the_frozen_b6_optimiser(seed: int):
    generator = np.random.default_rng(31 + seed)
    inputs = torch.from_numpy(generator.standard_normal((260, 74)).astype(np.float32))
    labels = torch.tensor(generator.integers(0, long02.ACTIONS, 260, dtype=np.int64))
    reference, reference_record = b6.fit(inputs, labels, hidden=(256, 256), seed=seed, updates=100)
    model, record, resume = long02.fit_policy(inputs, labels, hidden=(256, 256), seed=seed, updates=100)
    assert record["weights_sha256"] == reference_record["weights_sha256"]
    assert dagger.model_digest(model) == dagger.model_digest(reference)
    assert record["parameters"] == reference_record["parameters"] == 89618
    assert resume["weights_sha256"] == record["weights_sha256"]


def test_the_teacher_is_the_privileged_goal_controller():
    assert long02.TEACHER is dagger.geometry_full
    arena = fresh_arena()
    assert 0 <= int(long02.TEACHER(arena)) < long02.ACTIONS


def test_training_collection_refuses_the_holdout_family():
    budget = dagger.Budget(50)
    model = long02.build_model(74) if hasattr(long02, "build_model") else None
    with pytest.raises(ValueError):
        long02.model_episode(9100, "holdout", model or _tiny_model(74), "current", budget)
    assert budget.used == 0


def _tiny_model(width: int):
    return torch.nn.Sequential(torch.nn.Linear(width, 4), torch.nn.ReLU(), torch.nn.Linear(4, long02.ACTIONS)).eval()


def test_decomposition_classes_and_first_scoring_frame():
    trace = [{"frame": 0, "progress": 0, "shield": 1, "window_open": True, "goal_dx_px": 0},
             {"frame": 2, "progress": 0, "shield": 1, "window_open": True, "goal_dx_px": 0},
             {"frame": 4, "progress": 1, "shield": 1, "window_open": True, "goal_dx_px": 0}]
    base = {"outcome": "hit", "success": False, "frames": 6, "decisions": 3, "progress": 1, "quota": 39,
            "shield_left": 0, "trace": trace}
    assert long02.classify(base)["class"] == "died_before_quota_partial"
    assert long02.classify(base)["first_scoring_frame"] == 4
    assert long02.classify({**base, "progress": 0})["class"] == "died_before_quota_zero"
    assert long02.classify({**base, "progress": 39})["class"] == "died_after_quota"
    assert long02.classify({**base, "outcome": "goal_missed", "frames": 216})["class"] == "survived_under_quota"
    assert long02.classify({**base, "outcome": "success", "success": True})["class"] == "success"


def test_cells_aggregate_the_frozen_way_and_keep_the_decomposition():
    rows = {"train": [
        {"seed": 9100, "family": "train", "outcome": "success", "success": True, "frames": 216, "decisions": 108,
         "dominant_action": 0, "dominant_share": 1.0, "action_histogram": [108] + [0] * 17, "progress": 40,
         "quota": 39, "shield_left": 1, "trace": [{"frame": 0, "progress": 0, "shield": 1, "window_open": True,
                                                   "goal_dx_px": 0}]},
        {"seed": 9101, "family": "train", "outcome": "hit", "success": False, "frames": 40, "decisions": 20,
         "dominant_action": 3, "dominant_share": 1.0, "action_histogram": [0, 0, 0, 20] + [0] * 14, "progress": 0,
         "quota": 39, "shield_left": 0, "trace": [{"frame": 0, "progress": 0, "shield": 1, "window_open": True,
                                                   "goal_dx_px": 0}]}]}
    cells = long02.cells_from(rows)
    assert cells["train"]["successes"] == 1 and cells["train"]["denominator"] == 2
    classes = cells["train"]["decomposition"]["classes"]
    assert classes["success"] == 1 and classes["died_before_quota_zero"] == 1
    assert sum(classes.values()) == 2


# ---------------------------------------------------------------------------
# verifier and scope
# ---------------------------------------------------------------------------
def test_verifier_refuses_a_quick_or_short_run(tmp_path: Path):
    import hashlib
    config_path = REPO / "configs/v900/long02/a.json"
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run_dir = tmp_path / "run"
    (run_dir / "cells").mkdir(parents=True)
    long02.write_json(run_dir / "long02_a.json", {"schema": "v900.long02/1", "batch": "a",
                                                  "config": {"sha256": config_sha},
                                                  "run": {"quick": False, "inits": [0], "arms": ["base74w"],
                                                          "families": ["train", "holdout"],
                                                          "eval_roots": [9100, 9101]},
                                                  "observability": {"passed": True, "checks": []},
                                                  "budget": {"cumulative_decisions": 100, "ledger_decisions_total": 100}})
    long02.write_json(run_dir / "roots.json", {})
    long02.write_json(run_dir / "observability.json", {"passed": True})
    long02.write_json(run_dir / "ledger.json", {"entries": [], "decisions_total": 100})
    args = type("Args", (), {"config": str(config_path), "run_dir": str(run_dir), "quiet": True})()
    code = long02.verify_command(args)
    report = json.loads((run_dir / "verify.json").read_text(encoding="utf-8"))
    assert code == 1
    assert "configured_eval_roots_used" in report["evidence_completeness"]["failures"]


def test_the_tool_never_touches_the_real_engine():
    source = (REPO / "tools/rl/v900_long02.py").read_text(encoding="utf-8")
    for forbidden in ("subprocess", "th08-modern", "/root/v400-data", "SDL_AUDIODRIVER", "socket"):
        assert forbidden not in source
    assert long02.REAL_ENGINE_EPISODES == 0


def test_suite_decision_cost_is_bounded_and_reported():
    print(f"\n[LONG-02 tests] arena decisions={COUNT['decisions']}")
    assert COUNT["decisions"] < 1200, COUNT
