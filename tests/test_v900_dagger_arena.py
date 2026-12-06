"""Contract tests for the V900-02 batch-b1 DAgger arena tool.

Every test is offline and stays inside the in-repo original training arena: no real
TH08 engine is started and no game asset is read.
"""

from __future__ import annotations

import importlib.util
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "tools" / "rl" / "v900_state_smoke.py"

import tools.rl.v900_dagger_arena as tool  # noqa: E402
from touhou_rl.training_arena import Arena, Task  # noqa: E402


def make_arena(seed: int = 9100, family: str = "train") -> Arena:
    arena = Arena(pixels=False)
    arena.reset(seed, Task("gate", 1, family))
    return arena


def advance(arena: Arena, steps: int) -> None:
    for _ in range(steps):
        arena.step(0)


def load_smoke():
    specification = importlib.util.spec_from_file_location("v900_state_smoke_test", SMOKE)
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


# ---------------------------------------------------------------------------
# encoder and feature contracts
# ---------------------------------------------------------------------------
def test_encoder_matches_smoke_exactly():
    """The frozen 74-dim contract: element-wise equality on real visited states."""
    smoke = load_smoke()
    assert smoke.NEIGHBORS == tool.NEIGHBORS == 12
    assert smoke.FEATURES == tool.FEATURES == 74
    assert np.array_equal(smoke.SPAN, tool.SPAN)
    checked = 0
    max_abs_diff = 0.0
    for seed in (9000, 9001):
        arena = make_arena(seed)
        while not arena.done:
            reference = smoke.encode(arena)
            ours = tool.encode_current(arena)
            assert reference.shape == ours.shape
            assert np.array_equal(reference, ours), (seed, arena.frame)
            max_abs_diff = max(max_abs_diff,
                               float(np.max(np.abs(reference.astype(np.float64)
                                                   - ours.astype(np.float64)))))
            checked += 1
            arena.step(tool.geometry_full(arena))
    assert checked == 216
    assert max_abs_diff == 0.0


def test_geometry_scores_are_goal_free_and_decoded_from_the_74_dim_input():
    arena = make_arena()
    advance(arena, 40)
    state = tool.encode_current(arena)
    scores = tool.action_scores_from_state(state)
    assert scores.shape == (18,)
    assert scores.dtype == np.float32
    # goal is not part of the information set: moving it must not move the scores
    goal = arena.episode.goal.copy()
    goal[:] = goal + np.array([600, 0], dtype=np.int32)
    arena.episode = replace(arena.episode, goal=goal)
    assert np.array_equal(tool.action_scores_from_state(tool.encode_current(arena)), scores)
    # the same state vector always decodes to the same scores
    assert np.array_equal(tool.action_scores_from_state(state.copy()), scores)


def test_geometry_scores_reproduce_the_no_goal_teacher_on_small_states():
    """With at most 12 live projectiles and no TTL masking the score is exact."""
    arena = make_arena()
    advance(arena, 30)
    bullets = arena.projectiles
    bullets[:] = 0
    arena.projectiles[3] = [arena.position[0] + 200, arena.position[1] - 40, -30, 20, 3, 60]
    arena.projectiles[11] = [arena.position[0] - 260, arena.position[1] + 30, 25, -18, 3, 60]
    state = tool.encode_current(arena)
    decoded = tool.action_scores_from_state(state)
    reference = tool.safety_scores(arena.position, arena.projectiles) * 4
    assert np.allclose(decoded.astype(np.float64), reference, atol=1e-3)
    assert int(np.argmax(decoded)) == tool.geometry_no_goal(tool.NoGoalView(arena))


def test_plus_scores_and_time_only_feature_layouts():
    arena = make_arena()
    advance(arena, 25)
    base = tool.features_base(arena)
    plus = tool.features_plus_scores(arena)
    assert base.shape == (74,)
    assert plus.shape == (92,)
    assert np.array_equal(plus[:74], base)
    assert np.array_equal(plus[74:], tool.action_scores_from_state(base))

    times = tool.time_only_features(arena)
    assert times.shape == (tool.TIME_ONLY_FEATURES,)
    t = arena.frame / tool.DURATION
    start = (np.asarray(arena.episode.start, dtype=np.float64) - tool.LOW) / tool.SPAN
    assert times[0] == pytest.approx(t)
    assert times[1] == pytest.approx(t * t)
    assert times[2] == pytest.approx(t * t * t)
    assert times[3] == pytest.approx(start[0], abs=1e-6)
    assert times[4] == pytest.approx(start[1], abs=1e-6)

    # the open-loop arm must not read the projectile table or the player position
    arena.projectiles[:] = 0
    arena.position = np.array([10, 10], dtype=np.int32)
    assert np.array_equal(tool.time_only_features(arena), times)
    # ... while the 74-dim arm does react to them
    assert not np.array_equal(tool.features_base(arena), base)


def test_no_goal_view_blocks_privileged_attributes():
    arena = make_arena()
    view = tool.NoGoalView(arena)
    assert not hasattr(view, "__dict__")
    for name in ("episode", "goal", "waves", "frame", "duration"):
        assert not hasattr(view, name)
    probe = tool.no_goal_view_probe(arena)
    assert all(str(value).startswith("AttributeError") for value in probe.values())
    action = tool.geometry_no_goal(view)
    assert action == int(np.argmax(tool.safety_scores(arena.position,
                                                      arena.projectiles) * 4))
    goal = arena.episode.goal.copy()
    goal[:] = 0
    arena.episode = replace(arena.episode, goal=goal)
    assert tool.geometry_no_goal(tool.NoGoalView(arena)) == action


# ---------------------------------------------------------------------------
# metric contracts
# ---------------------------------------------------------------------------
def test_top1_view_reports_both_class_views():
    labels = torch.tensor([0, 0, 9, 5, 0, 5], dtype=torch.long)
    logits = torch.zeros(len(labels), tool.ACTIONS)
    logits[:, 9] = 5.0                      # always predict 9 == action 0 behaviourally
    view = tool.top1_view(logits, labels)
    assert view["top1_18"] == pytest.approx(1 / 6)
    assert view["top1_17"] == pytest.approx(4 / 6)
    assert view["majority_share_18"] == pytest.approx(3 / 6)
    assert view["majority_share_17"] == pytest.approx(4 / 6)   # 0 and 9 merge
    assert view["net_gain_pp_18"] == pytest.approx((1 / 6 - 3 / 6) * 100)
    assert view["net_gain_pp_17"] == pytest.approx(0.0, abs=1e-4)
    assert view["predicted_zero_nine_share"] == pytest.approx(1.0)


def test_label_view_merges_actions_zero_and_nine():
    view = tool.label_view(np.array([0, 0, 9, 9, 5], dtype=np.int64))
    assert view["rows"] == 5
    assert view["majority_action_18"] == 0
    assert view["majority_share_18"] == pytest.approx(2 / 5)
    assert view["histogram_17"][0] == 4
    assert view["histogram_17"][9] == 0
    assert view["majority_share_17"] == pytest.approx(4 / 5)
    assert view["zero_nine_share"] == pytest.approx(4 / 5)


def _cells(successes, frames=None):
    rows = []
    for index, value in enumerate(successes):
        rows.append({"seed": 9100 + index, "success": bool(value),
                     "frames": (frames or [100] * len(successes))[index],
                     "decisions": 10, "action_histogram": [1] * tool.ACTIONS})
    return {family: tool._cell(list(rows)) for family in tool.FAMILIES}


def test_paired_difference_direction_is_root_level():
    reference = _cells([0, 0, 0, 0])
    better = _cells([1, 0, 0, 0])
    paired = tool.paired_difference(better, reference)
    assert paired["train"]["wins"] == 1
    assert paired["train"]["losses"] == 0
    assert paired["train"]["ties"] == 3
    assert paired["train"]["sum_success_diff"] == 1
    assert paired["train"]["direction"] == "stable_positive"
    assert paired["train"]["per_root"][0]["success_diff"] == 1
    worse = tool.paired_difference(_cells([0, 0, 0, 0]), better)
    assert worse["train"]["direction"] == "stable_negative"
    same = tool.paired_difference(_cells([0, 0, 0, 0]), _cells([0, 0, 0, 0]))
    assert same["train"]["direction"] == "no_change"
    mixed = tool.paired_difference(_cells([1, 0, 0, 0]), _cells([0, 1, 0, 0]))
    assert mixed["train"]["direction"] == "mixed"
    across = tool.direction_across_inits({0: paired, 1: paired, 2: paired})
    assert across["train"]["direction_stable_positive"] is True
    assert across["train"]["roots_with_consistent_positive_sign"] == 1


def _fixed_cells(successes, frames=100):
    rows = [{"seed": 9100 + index, "success": bool(value), "frames": frames,
             "decisions": 10, "action_histogram": [1] * tool.ACTIONS}
            for index, value in enumerate(successes)]
    return {family: tool._cell(list(rows)) for family in tool.FAMILIES}


def test_first_death_stats_buckets():
    cells = _fixed_cells([1, 0, 0, 0], frames=100)
    cells["train"]["rows"][1]["frames"] = 5
    cells["train"]["rows"][2]["frames"] = 40
    cells["train"]["rows"][3]["frames"] = 200
    cells["train"] = tool._cell(cells["train"]["rows"])
    stats = tool.first_death_stats(cells)
    train = stats["train"]
    assert train["deaths"] == 3
    assert train["frames"] == [5, 40, 200]
    assert train["first_death_frame_min"] == 5
    assert train["first_death_frame_median"] == 40
    assert train["first_death_frame_max"] == 200
    assert train["deaths_before_frame_10"] == 1
    assert train["deaths_before_frame_30"] == 1
    assert train["histogram"] == {"0-20": 1, "21-60": 1, "61-120": 0, "121-215": 1}
    perfect = tool.first_death_stats(_fixed_cells([1, 1, 1, 1]))
    assert perfect["train"]["deaths"] == 0
    assert perfect["train"]["first_death_frame_median"] is None


def test_promotion_gate_counts_inits_and_direction():
    baseline = {"train": tool._cell([{"seed": 9100 + index, "success": index < 4,
                                      "frames": 100, "decisions": 10,
                                      "action_histogram": [1] * tool.ACTIONS}
                                     for index in range(12)]),
                "holdout": tool._cell([{"seed": 9100 + index, "success": index < 2,
                                        "frames": 100, "decisions": 10,
                                        "action_histogram": [1] * tool.ACTIONS}
                                       for index in range(12)])}
    arms = {}
    for init, successes in ((0, 12), (1, 8), (2, 3)):
        rows = [{"seed": 9100 + index, "success": index < successes, "frames": 100,
                 "decisions": 10, "action_histogram": [1] * tool.ACTIONS}
                for index in range(12)]
        cells = {"train": tool._cell(list(rows)), "holdout": tool._cell(list(rows))}
        arms[f"dagger_full_teacher@{init}"] = {
            "cells": cells,
            "paired_vs_geometry_no_goal": tool.paired_difference(
                cells, {"train": baseline["train"], "holdout": baseline["holdout"]}),
        }
    gate = tool.promotion_gate(arms, baseline, (0, 1, 2))
    assert gate["baseline"]["train"]["successes"] == 4
    assert gate["baseline"]["holdout"]["successes"] == 2
    train = gate["arms"]["dagger_full_teacher"]["train"]
    assert [train["per_init"][str(init)]["strictly_better"] for init in (0, 1, 2)] == [
        True, True, False]
    assert train["inits_strictly_better"] == 2
    assert train["x_of_3"] == "2/3"
    assert train["gate_passed"] is True
    assert train["roots_with_consistent_negative_sign"] == 0
    holdout = gate["arms"]["dagger_full_teacher"]["holdout"]
    assert holdout["inits_strictly_better"] == 3
    assert holdout["gate_passed"] is True
    # no arm beats the baseline -> gate must fail
    weak = {f"dagger_no_goal_teacher@{init}": {"cells": _fixed_cells([0] * 12),
                                              "paired_vs_geometry_no_goal": {}}
            for init in (0, 1, 2)}
    failed = tool.promotion_gate(weak, baseline, (0, 1, 2))
    assert failed["arms"]["dagger_no_goal_teacher"]["train"]["gate_passed"] is False
    assert failed["arms"]["dagger_no_goal_teacher"]["train"]["x_of_3"] == "0/3"
    assert failed["arms"]["dagger_no_goal_teacher"]["train"]["per_init"]["0"][
        "strictly_better"] is False


# ---------------------------------------------------------------------------
# fitting and aggregation contracts
# ---------------------------------------------------------------------------
def test_fit_is_deterministic_per_seed():
    generator = np.random.default_rng(7)
    inputs = torch.from_numpy(generator.normal(size=(64, 74)).astype(np.float32))
    labels = torch.from_numpy(generator.integers(0, tool.ACTIONS, size=64))
    first, first_metrics = tool.fit(inputs, labels, features=74, seed=0, updates=20)
    second, second_metrics = tool.fit(inputs, labels, features=74, seed=0, updates=20)
    assert first_metrics["weights_sha256"] == second_metrics["weights_sha256"]
    assert first_metrics["after"]["top1"] == second_metrics["after"]["top1"]
    third, third_metrics = tool.fit(inputs, labels, features=74, seed=1, updates=20)
    assert third_metrics["weights_sha256"] != first_metrics["weights_sha256"]
    assert first_metrics["parameters"] == 10130
    assert first_metrics["updates"] == 20
    assert first_metrics["recipe"]["lr"] == tool.FIT_LR


def test_dagger_round_labels_come_from_the_teacher():
    budget = tool.Budget(2000)
    arena_states = []
    model, _ = tool.fit(torch.zeros((4, 74)), torch.zeros(4, dtype=torch.long), features=74,
                        seed=0, updates=5)
    collected = tool.dagger_round("geometry_no_goal", model, budget, roots=(9000,))
    assert collected["new_decisions"] > 0
    assert collected["states"].shape == (collected["new_decisions"], 74)
    assert collected["labels"].shape == (collected["new_decisions"],)
    assert 0.0 <= collected["student_teacher_agreement"] <= 1.0
    # replay the same episode and check the teacher labels byte for byte
    replay = make_arena(9000)
    expected = []
    while not replay.done:
        expected.append(tool.geometry_no_goal(tool.NoGoalView(replay)))
        replay.step(int(model(torch.from_numpy(tool.encode_current(replay))).argmax().item()))
    assert np.array_equal(collected["labels"], np.asarray(expected, dtype=np.int64))
    del arena_states


# ---------------------------------------------------------------------------
# tool-level contracts
# ---------------------------------------------------------------------------
def test_frozen_config_matches_the_tool():
    record = tool.freeze_identity()
    assert record["present"] is True
    assert record["matches"] is True, record.get("comparisons")


def test_budget_guard_stops_cleanly(tmp_path):
    out = tmp_path / "guarded.json"
    assert tool.main(["--quick", "--out", str(out), "--max-decisions", "1300",
                      "--quiet"]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    assert result["budget"]["guard_exhausted"] is True
    assert result["budget"]["decisions_used"] <= 1300
    assert result["budget"]["limit_decisions"] == 1300
    assert result["data"]["collection_complete"] is True


def test_quick_end_to_end_schema(tmp_path):
    out = tmp_path / "quick.json"
    started = time.perf_counter()
    assert tool.main(["--quick", "--out", str(out), "--quiet"]) == 0
    assert time.perf_counter() - started < 120
    result = json.loads(out.read_text(encoding="utf-8"))
    for key in ("schema", "batch", "host", "frozen", "encoder", "data", "anchors", "arms",
                "promotion_gate", "paired_across_inits", "learning_cost", "budget",
                "phases", "conclusion"):
        assert key in result
    assert result["schema"] == tool.SCHEMA
    expected_arms = {"bc_baseline@0", "dagger_full_teacher@0", "dagger_no_goal_teacher@0",
                     "mlp_plus_geometry_scores@0", "open_loop_time_only@0",
                     "random", "best_constant", "geometry_no_goal", "geometry_full",
                     "constant_0"}
    assert set(result["arms"]) == expected_arms
    assert result["budget"]["decisions_used"] <= result["budget"]["limit_decisions"]
    assert result["budget"]["guard_exhausted"] is False
    assert result["budget"]["engine_episodes"] == 0
    assert result["budget"]["real_engine_started"] is False
    assert result["encoder"]["parity_with_smoke"]["available"] is False   # quick mode
    assert result["frozen"]["config_freeze"]["matches"] is True

    for name, arm in result["arms"].items():
        if name.startswith(("bc_baseline", "dagger_", "mlp_plus", "open_loop")):
            assert arm["rounds"][0]["round"] == 0
        for family, cell in (arm.get("cells") or {}).items():
            assert family in tool.FAMILIES
            assert sum(cell["action_histogram"]) == cell["decisions"]
            assert cell["episodes"] == len(cell["rows"]) == cell["denominator"]
            assert cell["successes"] <= cell["denominator"]
            assert 0.0 <= cell["dominant_share"] <= 1.0

    rounds = result["arms"]["dagger_full_teacher@0"]["rounds"]
    assert [item["round"] for item in rounds] == [0, 1]
    assert rounds[1]["cumulative_dataset_rows"] > rounds[0]["cumulative_dataset_rows"]
    assert rounds[1]["new_decisions"] > 0
    for field in ("top1", "top1_17", "majority_share_18", "net_gain_pp_18",
                  "net_gain_pp_17", "loss"):
        assert field in rounds[1]["fit"]["after"]
    assert rounds[1]["fit"]["before"]["top1"] is not None

    assert result["conclusion"]["verdict"] in {
        "distribution_shift", "representation", "distribution_shift_and_representation",
        "objective_insufficient"}
    assert result["conclusion"]["one_sentence"]
    assert result["anchors"]["bc_baseline"]["expected"]["top1"] == pytest.approx(
        tool.A_ARM_TOP1_REFERENCE)
    assert isinstance(result["anchors"]["all_matched"], bool)
    assert result["arms"]["best_constant"]["information"]["action"] == 5
    assert all("paired_vs_best_constant" in arm for arm in result["arms"].values()
               if arm.get("cells"))
    for arm_name in ("bc_baseline", "dagger_full_teacher", "dagger_no_goal_teacher",
                     "mlp_plus_geometry_scores", "open_loop_time_only"):
        assert arm_name in result["paired_across_inits"]
    assert result["learning_cost"]["updates_total"] >= 0
    assert result["budget"]["by_phase"]
    # the phase table must account for every decision (b1 left the DAgger phases out)
    assert result["budget"]["phases_sum_equals_by_phase_sum"] is True
    assert result["budget"]["phases_sum"] == result["budget"]["decisions_used"]
    phase_names = {row["phase"] for row in result["phases"]}
    assert set(result["budget"]["by_phase"]) <= phase_names
    assert any(name.startswith("rollout:dagger_full_teacher@0:r1") for name in phase_names)
    assert any(name.startswith("panel:dagger_full_teacher@0:r1") for name in phase_names)

    dagger = result["arms"]["dagger_full_teacher@0"]
    for field in ("new_decisions", "cumulative_dataset_rows"):
        assert dagger["rounds"][1][field] is not None
    assert dagger["rounds"][1]["fit"]["after"]["top1"] is not None
    assert dagger["rounds"][1]["fit"]["after"]["majority_share_18"] is not None
    assert dagger["own_dataset_majority_floor"] is not None
    assert dagger["first_death"] is not None
    agreement = dagger["rounds"][1]["closed_loop"]["agreement_with_geometry_no_goal"]
    assert 0.0 <= agreement["train"]["rate"] <= 1.0
    assert "paired_vs_geometry_no_goal" in dagger

    gate = result["promotion_gate"]
    assert gate["baseline"]["train"]["arm"] == "geometry_no_goal"
    assert gate["baseline_self_check_paired_diff_is_zero"] is True
    assert gate["criterion"]["inits_required"] == 2
    for arm_name in ("dagger_full_teacher", "dagger_no_goal_teacher"):
        for family in tool.FAMILIES:
            block = gate["arms"][arm_name][family]
            assert block["x_of_3"] == "0/1" or block["x_of_3"].endswith("/1")
            assert isinstance(block["gate_passed"], bool)
            assert "strictly_better" in block["per_init"]["0"]
