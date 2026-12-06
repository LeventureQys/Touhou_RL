"""Unit and plumbing tests for ``tools/rl/v900_teacher_stable.py`` (V900-04/b3)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "tools" / "rl" / "v900_teacher_stable.py"
PREREG = REPO / ".tmp_v900_V900-04_b3" / "preregistration.json"


def _load():
    spec = importlib.util.spec_from_file_location("v900_teacher_stable_under_test", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


STABLE = _load()
DAGGER = STABLE.DAGGER


def test_frozen_design_matches_the_preregistered_file():
    frozen = json.loads(PREREG.read_text(encoding="utf-8"))
    assert frozen["batch"] == STABLE.BATCH
    assert frozen["arm_order"] == list(STABLE.ORDER)
    assert set(frozen["frozen_inputs"]["teacher_variants"]) == set(STABLE.VARIANTS)
    assert STABLE.VARIANTS["hysteresis_eps_2.0"]["eps_px"] == 2.0
    assert STABLE.VARIANTS["hysteresis_eps_0.5"]["eps_px"] == 0.5
    assert (STABLE.VARIANTS["smoothed_n6_a0.5"]["horizon"],
            STABLE.VARIANTS["smoothed_n6_a0.5"]["alpha"]) == (6, 0.5)
    recipe = frozen["frozen_inputs"]["student_recipe"]
    assert recipe["hidden"] == list(STABLE.HIDDEN)
    assert recipe["updates_per_fit"] == STABLE.UPDATES
    assert recipe["dagger_rounds"] == STABLE.ROUNDS
    assert recipe["rollout_roots_per_round"] == STABLE.ROLLOUT_ROOTS
    assert set(frozen["predictions"]) == {"P1_switch_rate_down", "P2_entropy_down",
                                          "P3_teacher_kept", "P4_student_recovers"}
    assert frozen["conclusion_class_view"] == 17


def test_every_variant_returns_a_legal_action_and_diagnostics():
    arena = DAGGER.Arena(pixels=False)
    arena.reset(9100, DAGGER.Task(STABLE.TASK, STABLE.DIFFICULTY, "train"))
    for name in STABLE.ORDER:
        teacher = STABLE.make_teacher(name)
        teacher.reset()
        action = teacher.act(arena)
        assert 0 <= action < STABLE.ACTIONS
        assert len(teacher.log) == 1
        entry = teacher.log[0]
        assert entry["tied_best"] >= 1 and entry["gap"] >= 0.0 and entry["override"] in (0, 1)


def test_hysteresis_sticks_inside_eps_and_moves_outside():
    scores = np.array([1.0] + [0.0] * (STABLE.ACTIONS - 1), dtype=np.float32)
    teacher = STABLE.Teacher("hysteresis", 2.0)
    teacher.raw_scores = lambda _arena: scores.copy()
    assert teacher.act(None) == 0
    scores = np.array([0.6, 1.0] + [0.0] * (STABLE.ACTIONS - 2), dtype=np.float32)
    assert teacher.act(None) == 0                         # 0.6 >= 1.0 - 0.5 (2 px / 4)
    assert teacher.log[-1]["override"] == 1
    scores = np.array([0.0, 1.0] + [0.0] * (STABLE.ACTIONS - 2), dtype=np.float32)
    assert teacher.act(None) == 1                         # 0.0 < 1.0 - 0.5
    strict = STABLE.Teacher("hysteresis", 0.0)
    strict.raw_scores = lambda _arena: scores.copy()
    assert strict.act(None) == 1 and strict.act(None) == 1


def test_tie_break_low_index_is_exactly_numpy_argmax():
    rng = np.random.default_rng(9004)
    teacher = STABLE.Teacher("tie_low")
    for _ in range(50):
        scores = rng.integers(0, 4, size=STABLE.ACTIONS).astype(np.float32)
        assert teacher.select(scores, float(scores.max()))[0] == int(np.argmax(scores))
    tied = np.zeros(STABLE.ACTIONS, dtype=np.float32)
    assert teacher.select(tied, 0.0)[0] == 0


def test_smoothed_scores_leave_the_arena_untouched():
    arena = DAGGER.Arena(pixels=False)
    arena.reset(9101, DAGGER.Task(STABLE.TASK, STABLE.DIFFICULTY, "train"))
    for _ in range(20):
        arena.step(DAGGER.geometry_no_goal(DAGGER.NoGoalView(arena)))
    snap = {name: (getattr(arena, name).copy() if isinstance(getattr(arena, name), np.ndarray)
                   else getattr(arena, name)) for name in STABLE.FIELDS}
    scores = STABLE.SmoothedTeacher(6, 0.5).raw_scores(arena)
    assert scores.shape == (STABLE.ACTIONS,)
    assert np.isfinite(scores).all()
    for name, value in snap.items():
        current = getattr(arena, name)
        assert np.array_equal(current, value) if isinstance(value, np.ndarray) else current == value


def test_metrics_read_the_18_and_17_class_views():
    uniform = STABLE.hist_view([1] * STABLE.ACTIONS)
    assert uniform["normalized_entropy_18"] == pytest.approx(1.0)
    assert STABLE.hist_view([0] * 9 + [7] + [0] * 8)["top1_action_17"] == 0
    assert STABLE.hist_view([0] * 9 + [7] + [0] * 8)["zero_nine_share"] == 1.0
    zero_nine = STABLE.hist_view([3, 0, 0, 0, 0, 0, 0, 0, 0, 5] + [0] * 8)
    assert zero_nine["histogram_17"][0] == 8 and zero_nine["histogram_17"][STABLE.MERGED] == 0
    rows = [{"success": True, "frames": 216, "action_histogram": [1] * STABLE.ACTIONS},
            {"success": False, "frames": 108, "action_histogram": [1] * STABLE.ACTIONS}]
    summary = STABLE.summarise(rows, [[0, 1, 0], [2, 2]], [])
    assert summary["successes"] == 1 and summary["mean_frames"] == 162.0
    assert summary["switches"] == 2 and summary["adjacent_pairs"] == 3
    assert summary["switch_rate"] == pytest.approx(2 / 3)


def test_quick_pipeline_lands_every_arm(tmp_path):
    out = tmp_path / "teacher_stable.json"
    rc = STABLE.main(["--quick", "--out", str(out), "--max-decisions", "20000",
                      "--carried-decisions", "500", "--quiet"])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == STABLE.SCHEMA and data["batch"] == STABLE.BATCH
    hard = data["hard_conditions"]
    assert hard["encoder_elementwise_equal"] is True and hard["encoder_max_abs_diff"] == {
        "baseline_argmax": 0.0, "smoothed_n6_a0.5": 0.0}
    assert hard["zero_intervention_equivalence"] is True
    assert hard["every_teacher_panel_measured_here"] is True
    assert hard["phases_decisions_sum_equals_used"] is True and hard["budget_reports_phase_sum_ok"]
    assert hard["budget_total_within_limit"] is True and hard["all_passed"] is True
    budget = data["budget"]
    assert 0 < budget["decisions_used"] <= 20000 - 500
    assert budget["total_spent"] == budget["decisions_used"] + 500
    assert sum(budget["by_phase"].values()) == budget["decisions_used"]
    assert budget["torch_threads"] == 1 and budget["real_engine_episodes"] == 0
    assert set(data["teacher_variants"]) == {"baseline_argmax", "smoothed_n6_a0.5"}
    for name, record in data["teacher_variants"].items():
        assert record["status"] == "complete" and record["teacher_valid"] is True
        summary = record["overall"]
        assert summary["decisions"] > 0 and 0.0 <= summary["switch_rate"] <= 1.0
        assert 0.0 <= summary["normalized_entropy_18"] <= 1.0
        assert summary["tie"]["decisions"] == summary["decisions"]
        assert (tmp_path / f"teacher_{name}.json").exists()
    assert (tmp_path / "controls.json").exists()
    assert set(data["controls"]) == {"geometry_no_goal", "geometry_full", "best_constant",
                                     "constant_0", "random"}
    assert data["controls"]["geometry_no_goal"]["cells"] == \
        data["teacher_variants"]["baseline_argmax"]["cells"]
    for recipe, tag in (("historical", "historical_64x64_600"),
                        ("frozen_recipe", "frozen_256x256_2400")):
        assert data["bc_only"][recipe]["0"]["successes"] is not None
        assert (tmp_path / f"bc_only_{tag}@0.json").exists()
    for name in ("baseline_argmax", "smoothed_n6_a0.5"):
        record = data["students"][name]["0"]
        assert set(record["cells"]) == {"train", "holdout"}
        assert (tmp_path / f"student_{name}@0.json").exists()
        assert "vs_teacher" in data["gates"][name]["per_init"]["0"]
    assert data["predictions"]["verdict"] in {"mechanism_supported", "mechanism_falsified",
                                              "inconclusive"}
    assert data["preregistration"]["present"] is True and len(data["preregistration"]["sha256"]) == 64
    assert data["status"] == "complete"


def test_runner_starts_no_engine_or_network():
    source = SCRIPT.read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib", "socket",
                  "checkpoint", "th08.exe", "git "):
        assert token not in source, token
