"""Tests for the V900-04 b1 cross-task curriculum runner (offline original arena only)."""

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


curriculum = _load("v900_curriculum_under_test", REPO / "tools" / "rl" / "v900_curriculum.py")
dagger = _load("v900_dagger_arena_under_test", REPO / "tools" / "rl" / "v900_dagger_arena.py")
FREEZE = json.loads((REPO / "configs" / "v900" / "v900_04_curriculum.json")
                    .read_text(encoding="utf-8"))


def test_frozen_schedule_matches_config_and_arena():
    frozen = FREEZE["frozen"]
    assert tuple(frozen["tasks"]) == curriculum.TASKS == ("gate", "lure")
    assert tuple(frozen["train_roots"]) == curriculum.TRAIN_ROOTS == dagger.TRAIN_ROOTS
    assert tuple(frozen["eval_roots"]) == curriculum.EVAL_ROOTS == dagger.EVAL_ROOTS
    assert tuple(frozen["dagger_panel_scopes"]) == curriculum.PANEL_SCOPES
    assert tuple(frozen["dagger_rollout_root_counts"]) == curriculum.ROLLOUT_COUNTS
    assert frozen["dagger_rounds"] == curriculum.DAGGER_ROUNDS == dagger.DAGGER_ROUNDS
    assert frozen["updates_per_fit"] == curriculum.FIT_UPDATES == dagger.FIT_UPDATES
    assert frozen["encoder"]["features"] == dagger.FEATURES == 74
    assert frozen["encoder"]["max_abs_diff_required"] == 0.0
    assert frozen["learner"]["hidden"] == list(dagger.HIDDEN) == [64, 64]
    assert frozen["learner"]["lr"] == dagger.FIT_LR
    assert frozen["learner"]["batch"] == dagger.FIT_BATCH
    assert frozen["strict_gate"]["bootstrap_resamples"] == curriculum.BOOTSTRAP_RESAMPLES


def test_rollout_rotation_matches_frozen_b2_schedule():
    assert curriculum.rollout_roots(1) == list(range(9000, 9016))
    assert curriculum.rollout_roots(2) == list(range(9000, 9016))
    assert curriculum.rollout_roots(3) == list(range(9000, 9008))
    plan = {"inits": (0,), "rounds": 3, "updates": 600, "train_roots": curriculum.TRAIN_ROOTS,
            "eval_roots": curriculum.EVAL_ROOTS, "scopes": curriculum.PANEL_SCOPES,
            "rollout_counts": curriculum.ROLLOUT_COUNTS}
    scopes = [curriculum.round_plan(index, plan)["scope"] for index in (1, 2, 3)]
    assert scopes == ["train", "train", "full"]
    assert curriculum.round_plan(3, plan)["families"] == ["train", "holdout"]
    assert curriculum.round_plan(1, plan)["families"] == ["train"]


def test_bootstrap_interval_and_exact_sign_test():
    strong = curriculum.bootstrap_interval([1] * 10 + [0] * 2, resamples=20000, seed=9004)
    assert strong["resamples"] == 20000
    assert strong["lower"] > 0.0 and strong["lower_gt_zero"] is True
    assert strong["observed_sum"] == 10
    flat = curriculum.bootstrap_interval([0] * 12, resamples=2000, seed=9004)
    assert flat["lower"] == 0.0 and flat["lower_gt_zero"] is False
    empty = curriculum.bootstrap_interval([])
    assert empty["lower_gt_zero"] is False and empty["lower"] is None
    record = curriculum.exact_sign_test([1] * 10 + [0] * 2)
    assert (record["wins"], record["losses"], record["ties"], record["n"]) == (10, 0, 2, 10)
    assert math.isclose(record["p_two_sided"], 2 / 1024, rel_tol=0, abs_tol=1e-12)
    assert math.isclose(record["p_one_sided"], 1 / 1024, rel_tol=0, abs_tol=1e-12)
    assert curriculum.exact_sign_test([0] * 12)["defined"] is False
    mixed = curriculum.exact_sign_test([1, 1, -1, 0])
    assert (mixed["wins"], mixed["losses"], mixed["ties"]) == (2, 1, 1)
    assert 0.0 <= mixed["p_two_sided"] <= 1.0


def test_encoder_is_elementwise_equal_to_the_smoke_reference():
    smoke, error = curriculum.load_smoke()
    assert smoke is not None, error
    previous = dagger.TASK_NAME
    try:
        for task in ("gate", "lure"):
            dagger.TASK_NAME = task
            arena = dagger.Arena(pixels=False)
            arena.reset(9000, dagger.Task(task, 1, "train"))
            for _ in range(12):
                state = dagger.encode_current(arena)
                reference = smoke.encode(arena)
                assert reference.shape == state.shape == (74,)
                assert np.array_equal(reference, state)
                arena.step(int(dagger.geometry_full(arena)))
    finally:
        dagger.TASK_NAME = previous


def test_zero_intervention_equivalence_passes():
    budget = dagger.Budget(6000)
    policies = (("geometry_no_goal",
                 lambda arena: dagger.geometry_no_goal(dagger.NoGoalView(arena))),)
    probe = curriculum.equivalence_probe(dagger, "gate", budget, (9000,), policies)
    assert probe["passed"] is True
    assert {check["kind"] for check in probe["checks"]} == {"duplicate_rollout",
                                                            "snapshot_restore"}
    assert budget.used == sum(budget.by_phase.values())


def test_frozen_reference_matches_configured_targets():
    reference = FREEZE["frozen_reference"]
    path = REPO / reference["path"]
    assert path.exists(), f"frozen V900-02/b2 evidence missing: {path}"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    assert frozen["batch"] == reference["batch"]
    for init, expected in reference["dagger_full_teacher"].items():
        cells = frozen["arms"][f"dagger_full_teacher@{init}"]["cells"]
        measured = {family: cells[family]["successes"] for family in ("train", "holdout")}
        assert measured == expected, (init, measured, expected)


def test_quick_pipeline_lands_three_stages(tmp_path):
    out = tmp_path / "curriculum.json"
    rc = curriculum.main(["--quick", "--out", str(out), "--max-decisions", "20000",
                          "--quiet"])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == curriculum.SCHEMA and data["batch"] == curriculum.BATCH
    hard = data["hard_conditions"]
    assert hard["phases_decisions_sum_equals_used"] is True
    assert hard["budget_reports_phase_sum_ok"] is True
    assert hard["zero_intervention_equivalence"] == {"gate": True, "lure": True}
    used = data["budget"]["decisions_used"]
    assert 0 < used <= 20000
    assert sum(data["budget"]["by_phase"].values()) == used
    for stage, task in (("A", "gate"), ("B", "lure")):
        assert data["stages"][stage] == {"task": task, "path": f"stage_{task}.json",
                                         "status": "complete"}
        summary = data["stage_summaries"][stage]
        assert summary["task"] == {"name": task, "difficulty": 1}
        assert set(summary["controls"]) == {"geometry_full", "geometry_no_goal",
                                            "best_constant", "constant_0", "random"}
        assert summary["students"]["0"] is not None
        assert summary["bc_only"]["0"] is not None
        assert isinstance(summary["gate"]["inits_passing_both_families"], list)
        assert summary["majority_floor"]["rows"] > 0
    assert data["stage_summaries"]["C"]["status"] == "complete"
    assert data["stage_summaries"]["C"]["degraded_roots_total"] >= 0
    for name in ("stage_gate.json", "stage_lure.json", "stage_backtest.json"):
        assert (out.parent / name).exists()
    gate = json.loads((out.parent / "stage_gate.json").read_text(encoding="utf-8"))
    student = gate["students"]["0"]
    assert student["rounds"][0]["status"] == "complete"
    assert student["equivalence"]["passed"] is True
    assert student["strict_gate"]["train"]["bootstrap"]["resamples"] == 20000
    assert "p_two_sided" in student["strict_gate"]["train"]["sign_test"]
    assert gate["recipe"]["features"] == 74 and gate["recipe"]["hidden"] == [64, 64]
    assert gate["controls"]["geometry_no_goal"]["cells"]["train"]["denominator"] == 4
    lure = json.loads((out.parent / "stage_lure.json").read_text(encoding="utf-8"))
    assert lure["task"] == {"name": "lure", "difficulty": 1}
    assert lure["controls"]["geometry_no_goal"]["successes"]["train"] is not None
    assert lure["students"]["0"]["cells"], "lure student must have a closed-loop cell"
    backtest = json.loads((out.parent / "stage_backtest.json").read_text(encoding="utf-8"))
    assert backtest["inits"] == [0]
    assert backtest["students"]["0"]["cells"]["train"]["denominator"] == 4


def test_runner_starts_no_engine_or_network():
    source = (REPO / "tools" / "rl" / "v900_curriculum.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib",
                  "socket", "checkpoint", "th08.exe"):
        assert token not in source, token
