"""Contract tests for the V900-01 information ablation (tools/rl/v900_info_ablation.py)."""

from __future__ import annotations

import importlib.util
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SMOKE = REPO / "tools" / "rl" / "v900_state_smoke.py"

import tools.rl.v900_info_ablation as tool  # noqa: E402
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


def test_encoder_matches_smoke_exactly():
    """A arm reproduction requires array_equal against the smoke encoder."""
    smoke = load_smoke()
    assert smoke.NEIGHBORS == tool.NEIGHBORS == 12
    assert smoke.FEATURES == tool.FEATURES == 74
    assert np.array_equal(smoke.SPAN, tool.SPAN)
    checked = 0
    for seed in (9000, 9001):
        arena = make_arena(seed)
        while not arena.done:
            reference = smoke.encode(arena)
            ours = tool.encode_current(arena)
            assert reference.shape == ours.shape
            assert np.array_equal(reference, ours), (seed, arena.frame)
            checked += 1
            arena.step(tool.geometry_action(arena))
    assert checked == 216


def test_encoder_layout_and_goal_features():
    arena = make_arena()
    advance(arena, 20)
    state = tool.encode_current(arena)
    assert state.shape == (74,)
    assert state.dtype == np.float32
    blocks = state[2:].reshape(12, 6)
    valid = blocks[:, 5]
    assert set(np.unique(valid)).issubset({0.0, 1.0})
    # the valid prefix is contiguous: sorted by distance, so no gaps
    assert np.all(valid[: int(valid.sum())] == 1)
    assert np.all(valid[int(valid.sum()):] == 0)
    position = (arena.position - tool.LOW) / tool.SPAN
    assert np.allclose(state[:2], position)
    with_goal = tool.encode_state(arena, with_goal=True)
    assert with_goal.shape == (76,)
    assert np.array_equal(with_goal[:74], state)
    expected_goal = ((arena.episode.goal[arena.frame] - tool.LOW) / tool.SPAN).astype(np.float32)
    assert np.array_equal(with_goal[74:], expected_goal)


def test_same_info_geometry_never_reads_future_goal():
    arena = make_arena()
    advance(arena, 25)
    base = tool.geometry_same_info(arena)
    goal = arena.episode.goal.copy()
    future_frame = min(arena.frame + 4, arena.episode.duration)
    goal[future_frame] = goal[future_frame] + np.array([400, 0], dtype=np.int32)
    arena.episode = replace(arena.episode, goal=goal)
    assert tool.geometry_same_info(arena) == base
    # geometry_full does read the privileged frame: its per-action values must change
    reference = tool.geometry_values(arena, same_info=False)
    arena.episode = replace(arena.episode, goal=arena.episode.goal + np.array([400, 0], np.int32))
    assert not np.array_equal(reference, tool.geometry_values(arena, same_info=False))


def test_same_info_geometry_uses_current_goal():
    arena = make_arena()
    arena.projectiles[:] = 0
    arena.position = np.array([64 * tool.SCALE, 105 * tool.SCALE], dtype=np.int32)
    baseline = tool.geometry_same_info(arena)
    goal = arena.episode.goal.copy()
    goal[arena.frame] = goal[arena.frame] + np.array([-600, 0], dtype=np.int32)
    arena.episode = replace(arena.episode, goal=goal)
    moved = tool.geometry_same_info(arena)
    assert moved != baseline


def test_no_goal_view_blocks_privileged_attributes():
    arena = make_arena()
    view = tool.NoGoalView(arena)
    assert not hasattr(view, "__dict__")
    for name in ("episode", "goal", "waves", "frame", "duration"):
        assert not hasattr(view, name)
    probe = tool.no_goal_view_probe(arena)
    assert all(str(value).startswith("AttributeError") for value in probe.values())
    # the action is a pure function of position and projectiles
    action = tool.geometry_no_goal(view)
    expected = int(np.argmax(tool.safety_scores(arena.position, arena.projectiles) * 4))
    assert action == expected
    goal = arena.episode.goal.copy()
    goal[:] = 0
    arena.episode = replace(arena.episode, goal=goal)
    assert tool.geometry_no_goal(tool.NoGoalView(arena)) == action


def test_danger_ranking_flags_far_but_heading_threat():
    arena = make_arena()
    arena.projectiles[:] = 0
    arena.position = np.array([1000, 1690], dtype=np.int32)
    near = np.array([[200 + 60 * index, 1640, 0, 0, 3, 80] for index in range(12)],
                    dtype=np.int32)
    far = np.array([[1000, 400, 0, 90, 3, 80]], dtype=np.int32)
    arena.projectiles[:12] = near
    arena.projectiles[20] = far
    record = tool.danger_stats(arena, horizons=(15,))
    assert record["active"] == 13
    assert record["15"]["outside_k"] is True
    assert record["15"]["rank_current"] == 13
    assert record["15"]["min_clearance"] < 0
    assert record["15"]["gap"] > 0
    assert record["15"]["jaccard"] < 1.0


def test_negative_corruptions_are_exact():
    states = np.arange(4 * 74, dtype=np.float32).reshape(4, 74)
    labels = np.array([0, 3, 0, 5], dtype=np.int64)
    shuffled, info = tool.corrupt_labels(labels)
    assert sorted(shuffled.tolist()) == sorted(labels.tolist())
    assert info["changed_fraction"] > 0
    masked, mask_info = tool.mask_neighbor_blocks(states)
    assert np.array_equal(masked[:, :2], states[:, :2])
    assert np.all(masked[:, 2:] == 0)
    assert mask_info["non_position_columns_all_zero"] is True
    positions, position_info = tool.position_only(states)
    assert np.array_equal(positions, masked)
    assert position_info["sha256"] == mask_info["sha256"]
    shifted_states, shifted_labels, shift_info = tool.shift_pairs(states, labels)
    assert shifted_states.shape == (3, 74)
    assert np.array_equal(shifted_states, states[:-1])
    assert np.array_equal(shifted_labels, labels[1:])
    assert shift_info["rows"] == 3
    assert np.array_equal(tool.encode_state(make_arena(), with_goal=False),
                          tool.encode_current(make_arena()))


def test_quick_end_to_end_schema(tmp_path):
    out = tmp_path / "quick.json"
    assert tool.main(["--quick", "--out", str(out), "--quiet"]) == 0
    result = json.loads(out.read_text(encoding="utf-8"))
    for key in ("schema", "host", "design", "encoder", "data", "fixed_action_reference",
                "arms", "negatives", "diagnostics", "budget", "conclusion",
                "first_interpretable_failure", "headline"):
        assert key in result
    assert set(result["arms"]) == {
        "mlp_current", "mlp_current_goal", "geometry_same_info", "geometry_no_goal",
        "geometry_full", "random", "best_constant"}
    assert result["budget"]["decisions_used"] <= result["budget"]["limit_decisions"]
    assert result["budget"]["guard_exhausted"] is False
    assert result["encoder"]["parity_with_smoke"]["available"] is False  # quick mode skips it
    for name, arm in result["arms"].items():
        assert arm["summary"]["train"]["episodes"] == 2
        assert arm["summary"]["train"]["successes"] >= 0
        assert sum(arm["summary"]["train"]["action_histogram"]) == \
            arm["summary"]["train"]["decisions"]
    assert result["arms"]["geometry_no_goal"]["cells"][0]["episodes"] == 2
    assert result["negatives"]["neighbor_mask_position_only"]["same_weights_sha256"] is True
    assert result["negatives"]["verdict_summary"]
    for case in result["negatives"]["cases"]:
        assert case["detection"]["top1_broken"] >= 0.0
        assert "pass" in result["negatives"]["verdicts"][case["id"]]
    assert result["conclusion"]["verdict"] in {
        "not_information_shortage", "information_shortage_unless_goal",
        "information_insufficient", "mixed", "incomplete"}
    assert result["headline"]["danger"]["outside_nearest_k_fraction"]
    assert result["fixed_action_reference"]["train_label_majority_baseline"]["top1_if_always_predict_majority"] == \
        pytest.approx(result["fixed_action_reference"]["train_label_majority_baseline"]["majority_share"])
    failure = result["first_interpretable_failure"]
    if failure is not None:
        assert failure["mlp_action"] in range(18)
        assert failure["consequence"]["events"]
