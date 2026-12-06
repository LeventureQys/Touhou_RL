"""Tests for the V900-04 b2 replay-style mixed training runner (offline original arena only)."""

from __future__ import annotations

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


rehearsal = _load("v900_rehearsal_under_test", REPO / "tools" / "rl" / "v900_rehearsal.py")
dagger = rehearsal.load_curriculum().load_dagger()
FREEZE = json.loads((REPO / "configs" / "v900" / "v900_04_rehearsal.json")
                    .read_text(encoding="utf-8"))


def test_frozen_design_matches_script_and_arena():
    frozen = FREEZE["frozen"]
    assert tuple(frozen["tasks"]) == rehearsal.TASKS == ("gate", "lure")
    assert tuple(frozen["train_roots"]) == rehearsal.TRAIN_ROOTS == dagger.TRAIN_ROOTS
    assert tuple(frozen["eval_roots"]) == rehearsal.EVAL_ROOTS == dagger.EVAL_ROOTS
    assert tuple(frozen["families"]) == rehearsal.FAMILIES
    assert tuple(frozen["sequential_rollout_root_counts"]) == rehearsal.SEQUENTIAL_ROLLOUTS
    assert frozen["mixed_rollout_roots_per_task"] == rehearsal.MIXED_ROLLOUT_ROOTS
    assert frozen["dagger_rounds"] == rehearsal.DAGGER_ROUNDS == dagger.DAGGER_ROUNDS
    assert frozen["updates_per_fit"] == rehearsal.UPDATES == dagger.FIT_UPDATES
    assert frozen["diagnostic_update_factor"] == rehearsal.DIAGNOSTIC_FACTOR == 4
    assert frozen["encoder"]["features"] == dagger.FEATURES == rehearsal.FEATURES == 74
    assert frozen["encoder"]["task_switch_features"] == rehearsal.TASK_FEATURES == 75
    assert frozen["encoder"]["max_abs_diff_required"] == 0.0
    assert frozen["learner"]["hidden"] == list(dagger.HIDDEN) == [64, 64]
    assert frozen["learner"]["lr"] == dagger.FIT_LR
    assert frozen["learner"]["batch"] == dagger.FIT_BATCH
    assert frozen["strict_gate"]["bootstrap_resamples"] == 20000
    assert frozen["budget"]["max_decisions"] == rehearsal.TOTAL_DECISIONS == 120000
    assert tuple(FREEZE["unit_estimates"]) == tuple(rehearsal.UNIT_ESTIMATE)
    assert sorted(frozen["arms"]) == sorted(rehearsal.ARM_NAMES)
    assert frozen["class_views"] == [18, 17] and frozen["conclusion_class_view"] == 17


def test_readonly_reference_targets_are_the_b1_numbers():
    reference = FREEZE["readonly_reference"]
    assert reference["gate_stage_a"] == rehearsal.GATE_TARGETS
    assert reference["lure_final"] == rehearsal.LURE_TARGETS
    assert {k: reference["gate_degraded_roots"][k] for k in ("0", "1", "2")} == \
        rehearsal.DEGRADED_TARGETS
    assert reference["gate_degraded_roots"]["total"] == 32
    assert reference["controls"]["lure"]["geometry_no_goal"] == {"train": 12, "holdout": 12}


def test_unit_priority_puts_the_control_and_the_primary_arm_first():
    plan = {"inits": (0, 1, 2), "quick": False}
    units = rehearsal.units_for(plan)
    assert units[0] == ("references", None)
    assert [unit for unit in units if unit[0] == "sequential"] == \
        [("sequential", 0), ("sequential", 1), ("sequential", 2)]
    names = [unit[0] for unit in units]
    assert names.index("sequential") < names.index("rehearsal") < \
        names.index("lure_no_goal_teacher") < names.index("task_switch_label")
    assert names.index("rehearsal_updates_diagnostic") > names.index("task_switch_label")
    assert sum(rehearsal.UNIT_ESTIMATE[name] for name, _ in units) > rehearsal.TOTAL_DECISIONS
    quick = rehearsal.units_for({"inits": (0,), "quick": True})
    assert [unit[0] for unit in quick] == ["references", "bc_only", "sequential", "rehearsal",
                                           "lure_no_goal_teacher", "task_switch_label"]


def test_mixed_root_rotation_covers_distinct_roots_per_round():
    rounds = [rehearsal.rotating_roots(index, 6) for index in (1, 2, 3)]
    assert rounds[0] == list(range(9000, 9006))
    assert rounds[1] == list(range(9006, 9012))
    assert rounds[2] == [9012, 9013, 9014, 9015, 9000, 9001]
    assert all(len(row) == 6 for row in rounds)
    assert len(dagger.TRAIN_ROOTS) == 16


def test_task_bit_extension_is_the_only_feature_change():
    states = np.zeros((3, rehearsal.FEATURES), dtype=np.float32)
    assert rehearsal.attach(states, rehearsal.FEATURES, None).shape == (3, 74)
    gate = rehearsal.attach(states, rehearsal.TASK_FEATURES, 0)
    lure = rehearsal.attach(states, rehearsal.TASK_FEATURES, 1)
    assert gate.shape == lure.shape == (3, 75)
    assert np.all(gate[:, -1] == 0.0) and np.all(lure[:, -1] == 1.0)
    assert np.array_equal(gate[:, :-1], states)


def test_teacher_labels_are_goal_free_for_lure_and_goal_aware_for_gate():
    arena = dagger.Arena(pixels=False)
    for task in ("gate", "lure"):
        arena.reset(9000, dagger.Task(task, 1, "train"))
        for _ in range(6):
            free = rehearsal.teacher_label(dagger, arena, rehearsal.LURE_TEACHER)
            aware = rehearsal.teacher_label(dagger, arena, rehearsal.GATE_TEACHER)
            assert free == dagger.geometry_no_goal(dagger.NoGoalView(arena))
            assert aware == dagger.geometry_full(arena)
            assert 0 <= free < dagger.ACTIONS and 0 <= aware < dagger.ACTIONS
            arena.step(free)


def test_encoder_parity_and_class_view_helpers():
    smoke, error = rehearsal.load_curriculum().load_smoke()
    assert smoke is not None, error
    parity = {"states_checked": 0, "array_equal": True, "max_abs_diff": 0.0}
    arena = dagger.Arena(pixels=False)
    arena.reset(9100, dagger.Task("lure", 1, "holdout"))
    for _ in range(8):
        state = dagger.encode_current(arena)
        rehearsal.check_parity(smoke, arena, state, parity)
        arena.step(int(dagger.geometry_no_goal(dagger.NoGoalView(arena))))
    assert parity["states_checked"] == 8 and parity["array_equal"] is True
    assert parity["max_abs_diff"] == 0.0
    cell = dagger._cell([{"seed": 1, "success": True, "frames": 216, "decisions": 108,
                          "action_histogram": [3, 0, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0,
                                               0, 0, 0]}])
    view = rehearsal.view17(cell)
    assert view["histogram_17"][0] == 5 and view["histogram_17"][9] == 0
    assert view["dominant_action_17"] == 0 and math.isclose(view["zero_nine_share_18"], 1.0)


def test_compare_reports_paired_bootstrap_and_sign_test():
    curriculum = rehearsal.load_curriculum()
    cells = {"train": dagger._cell([
        {"seed": 9100 + i, "success": i < 6, "frames": 100, "decisions": 50,
         "action_histogram": [1] * 18} for i in range(12)])}
    reference = {"train": dagger._cell([
        {"seed": 9100 + i, "success": i < 2, "frames": 90, "decisions": 45,
         "action_histogram": [1] * 18} for i in range(12)])}
    record = rehearsal.compare(dagger, curriculum, cells, reference, task="gate", init=0,
                               label="geometry_no_goal")
    train = record["train"]
    assert (train["wins"], train["losses"], train["ties"]) == (4, 0, 8)
    assert train["degraded_roots"] == 0 and train["improved_roots"] == 4
    assert train["bootstrap"]["resamples"] == 20000
    assert "p_two_sided" in train["sign_test"]
    assert record["passes_both_families"] is False       # holdout cell is missing
    assert record["holdout"]["status"] == "missing_cell"
    assert record["degraded_roots_total"] == 0 and record["improved_roots_total"] == 4
    reduced = rehearsal.paired_of(record)
    assert reduced["per_family"]["train"]["improved_roots"] == 4
    assert reduced["improved_roots_total"] == 4


def test_quick_pipeline_lands_every_stage(tmp_path):
    out = tmp_path / "rehearsal.json"
    rc = rehearsal.main(["--quick", "--out", str(out), "--max-decisions", "30000", "--quiet"])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == rehearsal.SCHEMA and data["batch"] == rehearsal.BATCH
    hard = data["hard_conditions"]
    assert hard["encoder_max_abs_diff"] == 0.0
    assert hard["encoder_elementwise_equal"] is True
    assert hard["zero_intervention_equivalence"] == {"gate": True, "lure": True}
    assert hard["phases_decisions_sum_equals_used"] is True
    assert hard["budget_reports_phase_sum_ok"] is True
    assert hard["real_engine_episodes"] == 0 and hard["all_passed"] is True
    used = data["budget"]["decisions_used"]
    assert 0 < used <= 30000
    assert sum(data["budget"]["by_phase"].values()) == used
    assert data["budget"]["torch_threads"] == 1
    assert set(data["references"]["controls"]) == {"gate", "lure"}
    assert set(data["references"]["controls"]["gate"]) == {"geometry_full", "geometry_no_goal",
                                                           "best_constant", "constant_0", "random"}
    assert data["references"]["base"]["gate_geo"]["rows"] > 0
    assert data["references"]["base"]["lure_geo"]["teacher"] == "geometry_full"
    assert data["references"]["base"]["lure_nogoal"]["teacher"] == "no_goal"
    for name in ("sequential", "rehearsal", "lure_no_goal_teacher", "task_switch_label"):
        assert (out.parent / f"stage_{name}.json").exists(), name
        store = json.loads((out.parent / f"stage_{name}.json").read_text(encoding="utf-8"))
        assert store["per_init"]["0"]["arm"] == name
        assert store["per_init"]["0"]["features"] == (75 if name == "task_switch_label" else 74)
    sequential = data["arms"]["sequential"]["0"]
    assert set(sequential["successes"]) == {"gate_stage_a", "lure_final", "gate_after_lure"}
    assert isinstance(sequential["gate_degraded_vs_stage_a"], int)
    assert sequential["gate_stage_a_vs_geometry_no_goal"]["per_family"]["train"]["denominator"] == 4
    assert data["conclusions"]["sequential_reproduction"]["reproduced"] is False
    assert data["conclusions"]["criterion_note"].startswith("strict gate")
    rehearsal_row = data["arms"]["rehearsal"]["0"]
    assert set(rehearsal_row["successes"]) == {"gate", "lure"}
    assert set(rehearsal_row["gate"]["vs_geometry_no_goal"]) >= {"per_family", "p_two_sided"}
    verdict = data["verdicts"]["rehearsal"]["0"]["gate"]
    assert isinstance(verdict["geometry_no_goal_pass"], bool)
    assert isinstance(verdict["degraded_vs_sequential"], int)
    assert data["bc_no_goal"] == {}


def test_runner_starts_no_engine_or_network():
    source = (REPO / "tools" / "rl" / "v900_rehearsal.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib",
                  "socket", "checkpoint", "th08.exe", "git "):
        assert token not in source, token
