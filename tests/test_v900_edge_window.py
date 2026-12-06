"""Tests for the V900-04 b8 edge/window runner (offline in-repo arena only)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ew = _load("v900_edge_window_under_test", REPO / "tools/rl/v900_edge_window.py")
dagger, curriculum, smoke, b6 = ew.DAGGER, ew.CURRICULUM, ew.SMOKE, ew.B6
CONFIG = json.loads((REPO / "configs/v900/v900_04b8_edge_window.json").read_text(encoding="utf-8"))


def _arena(task: str, seed: int = 9000, family: str = "train"):
    arena = dagger.Arena(pixels=False)
    arena.reset(seed, dagger.Task(task, 1, family))
    return arena


def test_frozen_config_matches_the_tool():
    assert ew.CONFIG_FREEZE["matches"] is True and all(ew.CONFIG_FREEZE["checks"])
    assert ew.CONFIG_FREEZE["config_path"] == "configs/v900/v900_04b8_edge_window.json"
    assert ew.TASKS == ("edge", "window") and ew.DIFFICULTY == 1 and ew.FAMILIES == ("train", "holdout")
    assert ew.ARM_ORDER == ("dagger", "bc_only", "dagger_alt")
    assert ew.CONTROLS == ("geometry_no_goal", "geometry_full", "best_constant", "constant_0", "random")
    assert ew.INITS == (0, 1, 2) == tuple(CONFIG["learner"]["inits"])
    assert ew.OPTIONAL_INITS == {"dagger_alt": ()} and ew.TOTAL_DECISIONS == 120000 == CONFIG["budget"]["limit_decisions"]
    assert ew.CPU_MINUTES == 90 and CONFIG["budget"]["real_engine_episodes"] == 0


def test_recipe_is_the_frozen_best_one():
    """One task at a time, [256,256], 2,400 updates per fit, 3 DAgger rounds, 3 inits: nothing is a tuning knob."""
    assert (ew.FEATURES, ew.HIDDEN, ew.UPDATES) == (74, (256, 256), 2400)
    assert (ew.ROUNDS, ew.ROLLOUT_ROOTS) == (3, 6) and ew.INITS == (0, 1, 2)
    assert (ew.FIT_LR, ew.FIT_BATCH) == (0.003, 128) == (dagger.FIT_LR, dagger.FIT_BATCH)
    assert ew.B6 is b6 and b6.DAGGER is dagger and ew.CURRICULUM is b6.CURRICULUM  # import reuse, never a copy
    best = CONFIG["measured_facts_from_prior_batches"]["best_recipe"]
    assert best["hidden"] == [256, 256] and best["updates_per_fit"] == 2400 and best["dagger_rounds"] == 3
    assert CONFIG["measured_facts_from_prior_batches"]["multi_task_mixing_is_negative"]


def test_single_task_pool_never_touches_the_panel():
    assert ew.TRAIN_ROOTS == tuple(range(9000, 9016)) and ew.EVAL_ROOTS == tuple(range(9100, 9112))
    assert not set(ew.TRAIN_ROOTS) & set(ew.EVAL_ROOTS)
    assert CONFIG["roots"]["forbidden_for_training"] == [9100, 9111]
    assert CONFIG["teacher_selection"]["measured_before_training"] is True
    assert ew.floors() == 2 * 12 * ew.CAP


def test_preregistration_marks_the_holdout_out_of_domain():
    prereg = ew.PREREG
    assert prereg["primary_family"] == "train" and prereg["frozen_before_evaluation"] is True
    assert "out of distribution" in prereg["holdout_status"] and "never" in prereg["holdout_status"]
    assert prereg["P1_dagger_beats_bc_only"]["threshold"] == 1.0
    assert "bc_only" in prereg["learner_side_criterion"] and "best_constant(5)" in prereg["baseline_criterion"]
    assert "unpassable" in prereg["ceiling_criterion"]
    assert ew.EVAL_LABEL.startswith("out of domain")
    assert CONFIG["measured_facts_from_prior_batches"]["gates_from_b5"]["edge"]["coverage_multiple"] == 24.42
    assert CONFIG["measured_facts_from_prior_batches"]["gates_from_b5"]["window"]["coverage_multiple"] == 15.39


def test_encoder_is_the_smoke_encoder_element_by_element():
    assert smoke is not None, ew.SMOKE_ERROR
    for task in ew.TASKS:
        arena = _arena(task)
        for _ in range(20):
            state, reference = dagger.encode_current(arena), smoke.encode(arena)
            assert state.shape == reference.shape == (ew.FEATURES,) and np.array_equal(state, reference)
            arena.step(int(dagger.geometry_no_goal(dagger.NoGoalView(arena))))


def test_both_teachers_are_distinct_deterministic_policies():
    for task in ew.TASKS:
        arena = _arena(task)
        for _ in range(15):
            full, gap = int(dagger.geometry_full(arena)), int(ew.teacher_policy("geometry_no_goal")(arena))
            assert full == int(dagger.geometry_full(arena)) and gap == int(ew.teacher_policy("geometry_no_goal")(arena))
            assert 0 <= full < dagger.ACTIONS and 0 <= gap < dagger.ACTIONS
            arena.step(gap)
    view = dagger.NoGoalView(_arena("window"))
    for attribute in ("episode", "goal", "frames", "waves", "duration"):
        assert not hasattr(view, attribute)
    assert int(dagger.geometry_no_goal(view)) == int(np.argmax(dagger.safety_scores(view.position, view.projectiles) * 4))


def _row(x, y, vx, vy, radius=32, ttl=75):
    return [int(x), int(y), int(vx), int(vy), int(radius), int(ttl), 0]


def test_danger_rank_counts_the_bullets_that_are_nearer_than_the_dangerous_one():
    """The b5 truncation probe: is the most dangerous bullet inside the encoder's 12 nearest?"""
    player = np.asarray([64 * 16, 100 * 16], dtype=np.int32)
    near = _row(player[0], player[1] - 30, 0, -30)          # closer now, but only grazes
    far = _row(player[0], player[1] + 200, 0, -30)          # farther now, but sweeps through the player
    assert ew.danger_rank(np.asarray([near, far], dtype=np.int32), player) == 1
    assert ew.danger_rank(np.asarray([far, near], dtype=np.int32), player) == 1  # table order cannot matter
    assert ew.danger_rank(np.asarray([near], dtype=np.int32), player) == 0
    assert ew.danger_rank(np.zeros((5, 7), dtype=np.int32), player) == 0
    summary = ew.rank_summary([0, 3, 12, 17])
    assert summary["states"] == 4 and summary["max_dangerous_rank"] == 17
    assert summary["share_dangerous_outside_k"] == 0.5 and ew.rank_summary([]) == {"states": 0}


def test_class_views_merge_action_nine_into_zero():
    cell = {"action_histogram": [3, 0, 0, 0, 0, 0, 0, 0, 0, 5] + [0] * 8, "dominant_action": 0,
            "dominant_share": 0.5, "successes": 1, "denominator": 1, "mean_frames": 10.0, "median_frames": 10.0,
            "decisions": 8}
    view = ew.views_of(cell)
    assert view["action_17"] == 0 and view["zero_nine_share_18"] == 1.0 and view["action_18"] == 0
    record = ew.records_of({"train": cell})
    assert record["successes"] == {"train": 1} and record["decisions"] == 8 and set(record["dominant"]) == {"train"}


def test_verdict_judges_the_train_family_and_leaves_the_holdout_out_of_the_rule():
    """The control cells are keyed by family, exactly as DAGGER.safe_panel returns them."""
    controls = {name: {"train": {"successes": successes}, "holdout": {"successes": 0}}
                for name, successes in (("best_constant", 0), ("constant_0", 0), ("random", 1),
                                        ("geometry_full", 10), ("geometry_no_goal", 12))}

    def cell(train, holdout, flag):
        return {"successes": {"train": train, "holdout": holdout}, "gates": {"bc_only": {"train": {"lower_gt_zero": flag}}}}

    store = {"dagger": {0: cell(9, 0, True), 1: cell(8, 1, True), 2: cell(7, 0, False)},
             "bc_only": {0: cell(5, 0, None), 1: cell(6, 0, None), 2: cell(5, 1, None)}}
    report = ew.verdict("edge", store, controls, (0, 1, 2))
    assert report["dagger_train_mean"] == pytest.approx(8.0) and report["bc_only_train_mean"] == pytest.approx(16 / 3, abs=1e-3)
    assert report["reading"] == "P1_dagger_beats_bc_only" and report["P1_dagger_beats_bc_only"] is True
    assert report["strict_gate_passes"]["bc_only"] == 2 and report["P3_dagger_beats_fixed_baselines"] is True
    assert report["baselines_train"] == {"best_constant": 0, "constant_0": 0, "random": 1, "geometry_full": 10, "geometry_no_goal": 12}
    assert report["best_baseline_train"] == 1 and report["ceiling_unpassable_by_construction"] is True
    assert report["holdout_status"] == ew.EVAL_LABEL and report["primary_family"] == "train"
    for key in ("dagger_train_mean", "bc_only_train_mean", "lift_over_bc_only", "per_init_train", "per_init_holdout",
                "strict_gate_passes", "best_baseline_train", "gate_reference_used", "one_sentence"):
        assert key in report, key
    flat = {"dagger": {0: cell(5, 0, False)}, "bc_only": {0: cell(5, 0, None)}}
    assert ew.verdict("window", flat, controls, (0,))["reading"] == "P2_no_dagger_advantage"


def test_quick_pipeline_lands_arms_books_one_ledger_and_keeps_an_aborted_run(tmp_path):
    ledger, first = tmp_path / "ledger.json", tmp_path / "a.json"
    assert ew.main(["--quick", "--quiet", "--out", str(first), "--ledger", str(ledger), "--stage", "test"]) == 0
    data = json.loads(first.read_text(encoding="utf-8"))
    hard, budget = data["hard_conditions"], data["budget"]
    assert hard["config_freeze_matches"] is True and hard["encoder_elementwise_equal"] is True
    assert hard["encoder_max_abs_diff"] == 0.0 and hard["encoder_states_checked"] > 0
    assert hard["zero_intervention_equivalence"] is True and hard["phases_decisions_sum_equals_used"] is True
    assert hard["budget_reports_phase_sum_ok"] is True and hard["cumulative_decisions_within_limit"] is True
    assert hard["both_teachers_measured_for_every_task"] is True and hard["five_reference_arms_measured_for_every_task"] is True
    assert hard["preflight_measured_for_every_task"] is True and hard["holdout_labelled_out_of_domain"] is True
    assert hard["panel_roots_never_trained"] is True and hard["real_engine_episodes"] == 0 and hard["torch_threads"] == 1
    assert hard["panel_is_the_frozen_full_panel"] is False  # the pilot truncates the panel; the delivery run does not
    assert set(data["preflight"]) == {"edge", "window"} and set(data["table"]) == {"edge", "window"}
    for task in ("edge", "window"):
        measured = data["preflight"][task]["measured"]
        assert set(measured) == set(ew.TEACHER_NAMES) and all(isinstance(v["train"], int) for v in measured.values())
        assert data["preflight"][task]["chosen"] in ew.TEACHER_NAMES and data["preflight"][task]["reason"]
        assert set(data["references"][task]) == set(ew.CONTROLS)
        assert set(data["bullet_density"][task]) == set(ew.CONTROLS)
        assert data["coverage"][task]["coverage_multiple"] > 0
        cell = data["learners"][task]["dagger"]["0"]
        assert cell["features"] == 74 and cell["hidden"] == [256, 256] and cell["teacher"] == data["preflight"][task]["chosen"]
        assert cell["updates_total"] == cell["fit_rounds"] * 20 == 40 and cell["parameters"] == 89618
        assert set(cell["successes"]) == {"train", "holdout"} and set(cell["dominant"]) == {"train", "holdout"}
        assert set(cell["mean_frames"]) == set(cell["median_frames"]) == {"train", "holdout"}
        assert cell["dominant"]["train"]["action_17"] is not None and cell["fit"]["top1_17"] >= 0.0
        assert isinstance(cell["fit_wall_clock_seconds"], float) and cell["pool_rows"][0] > 0
        assert set(cell["gates"]) >= {"bc_only", "best_constant", "constant_0", "geometry_no_goal"}
        assert "train" in cell["gates"]["bc_only"] and "lower_gt_zero" in cell["gates"]["bc_only"]["train"]
        base = data["learners"][task]["bc_only"]["0"]
        assert base["fit_rounds"] == 1 and base["updates_total"] == 20 and base["teacher"] == cell["teacher"]
        assert data["truncation"][task]["states"] > 0 and data["truncation"][task]["reading"]
        assert set(data["truncation"][task]["information_limited_teacher"]) >= {"policy", "status", "successes"}
        glob = data["majority_floor"]["measured_train_17_class"][task]
        assert glob["majority_action_17"] is not None and 0.0 <= glob["majority_share_17"] <= 1.0
        assert data["verdict"][task]["holdout_status"] == ew.EVAL_LABEL
    assert sum(budget["by_phase"].values()) == budget["decisions_used"] > 0
    assert (tmp_path / "preflight.json").exists()
    for name in ("edge_dagger", "edge_bc_only", "window_dagger", "window_bc_only"):
        assert (tmp_path / f"{name}.json").exists(), name
    assert not (tmp_path / "edge_dagger_alt.json").exists()  # declared but not scheduled in this batch
    entries = json.loads(ledger.read_text(encoding="utf-8"))["entries"]
    assert [entry["stage"] for entry in entries] == ["test"] and entries[0]["aborted"] is None
    assert entries[0]["decisions"] == budget["decisions_used"]
    second = tmp_path / "a2.json"
    assert ew.main(["--quick", "--quiet", "--out", str(second), "--ledger", str(ledger), "--stage", "test2"]) == 0
    reloaded = json.loads(second.read_text(encoding="utf-8"))
    assert reloaded["budget"]["carried_decisions"] == budget["decisions_used"]
    aborted_out = tmp_path / "aborted.json"
    assert ew.main(["--quiet", "--out", str(aborted_out), "--ledger", str(ledger), "--max-decisions", "7", "--stage", "aborted"]) == 1
    booked = json.loads(ledger.read_text(encoding="utf-8"))["entries"]
    assert [entry["stage"] for entry in booked] == ["test", "test2", "aborted"]
    assert booked[-1]["aborted"] and booked[-1]["decisions"] >= 0  # a broken run is still booked, never re-spent
    payload = json.loads(aborted_out.read_text(encoding="utf-8"))
    assert payload["aborted"] and set(payload["budget"]) >= {"decisions_used", "cumulative_decisions"}


def test_runner_touches_no_engine_network_or_foreign_paths():
    source = (REPO / "tools/rl/v900_edge_window.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib", "socket", "checkpoint", "th08.exe", "os.system"):
        assert token not in source, token
    assert "9100" in source and "9000" in source and "geometry_no_goal" in source
    assert len((REPO / "tools/rl/v900_edge_window.py").read_text(encoding="utf-8").splitlines()) <= 500
    assert torch.get_num_threads() >= 1  # the runner pins one thread inside main(), not globally in this process
