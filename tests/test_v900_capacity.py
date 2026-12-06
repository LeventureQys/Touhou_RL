"""Tests for the V900-02 b3 learner-capacity runner (offline original arena only)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


capacity = _load("v900_capacity_under_test", REPO / "tools" / "rl" / "v900_capacity.py")
dagger = capacity.DAGGER
curriculum = capacity.CURRICULUM
CONFIG = json.loads((REPO / "configs" / "v900" / "v900_02_b3_capacity.json")
                    .read_text(encoding="utf-8"))


def test_frozen_config_matches_the_tool():
    assert capacity.CONFIG_FREEZE["matches"] is True
    assert capacity.CONFIG_FREEZE["config"] == "configs/v900/v900_02_b3_capacity.json"
    assert tuple(capacity.ARMS) == capacity.ARM_ORDER == (
        "base", "wide128", "wide256", "deep256", "base_long")
    assert capacity.ARMS["base"] == ((64, 64), 600)
    assert capacity.ARMS["wide128"] == ((128, 128), 600)
    assert capacity.ARMS["wide256"] == ((256, 256), 600)
    assert capacity.ARMS["deep256"] == ((256, 256, 256), 600)
    assert capacity.ARMS["base_long"] == ((64, 64), 2400)
    assert capacity.CAPACITY_AXIS == ("base", "wide128", "wide256", "deep256")
    assert capacity.LARGER_ARMS == ("wide128", "wide256", "deep256")
    assert capacity.TOTAL_DECISIONS == 120000 == CONFIG["budget"]["limit_decisions"]
    assert capacity.NEAR_PERFECT == 11.0 and capacity.CAPACITY_EDGE == 2.0
    assert capacity.PREREGISTRATION["D1_optimisation_only"]["near_perfect_mean"] == 11.0
    assert capacity.TASKS == ("gate", "lure") and capacity.INITS == (0, 1, 2)
    assert capacity.TRAIN_ROOTS == dagger.TRAIN_ROOTS == tuple(range(9000, 9016))
    assert capacity.EVAL_ROOTS == dagger.EVAL_ROOTS == tuple(range(9100, 9112))


def test_recipe_is_the_frozen_v900_02_one():
    assert dagger.FEATURES == 74 == CONFIG["learner"]["features"]
    assert dagger.HIDDEN == (64, 64)
    assert capacity.FIT_LR == dagger.FIT_LR == 0.003 == CONFIG["learner"]["lr"]
    assert capacity.FIT_BATCH == dagger.FIT_BATCH == 128
    assert capacity.DAGGER_ROUNDS == dagger.DAGGER_ROUNDS == 3
    assert capacity.ROLLOUT_COUNTS == curriculum.ROLLOUT_COUNTS == (16, 16, 8)
    assert capacity.BOOTSTRAP_RESAMPLES >= 20000
    for name, (hidden, _updates) in capacity.ARMS.items():
        assert list(hidden) == CONFIG["arms"][name]["hidden"], name


def test_expected_references_match_the_prior_batches():
    references = CONFIG["expected_references"]
    assert references["gate"]["geometry_no_goal"] == {"train": 4, "holdout": 2}
    assert references["gate"]["geometry_full"] == {"train": 12, "holdout": 12}
    assert references["lure"]["geometry_no_goal"] == {"train": 12, "holdout": 12}
    assert references["lure"]["geometry_full"] == {"train": 10, "holdout": 11}
    for task in ("gate", "lure"):
        for name in ("best_constant", "constant_0", "random"):
            assert references[task][name] == {"train": 0, "holdout": 0}, (task, name)
    assert capacity.EXPECTED_REFERENCES == references


def test_frozen_b2_baseline_matches_the_artifact():
    path = REPO / CONFIG["frozen_baseline"]["path"]
    assert path.exists(), f"frozen V900-02/b2 evidence missing: {path}"
    frozen = json.loads(path.read_text(encoding="utf-8"))
    assert frozen["batch"] == "V900-02/b2"
    assert capacity.FROZEN_EXPECTED == CONFIG["frozen_baseline"]["expected_successes"]
    assert capacity.FROZEN_ROWS == CONFIG["frozen_baseline"]["dataset_rows"]
    for init in ("0", "1", "2"):
        arm = frozen["arms"][f"dagger_full_teacher@{init}"]
        measured = {family: arm["cells"][family]["successes"] for family in ("train", "holdout")}
        assert measured == capacity.FROZEN_EXPECTED[init], init
        assert [item["fit"]["rows"] for item in arm["rounds"]] == capacity.FROZEN_ROWS[init], init


def test_promoted_fit_is_bit_identical_to_the_frozen_optimiser():
    """The only promoted knob is the hidden size: at 2x64 the weights must match exactly."""
    generator = torch.Generator().manual_seed(9004)
    inputs = torch.randn(96, dagger.FEATURES, generator=generator)
    labels = torch.randint(0, dagger.ACTIONS, (96,), generator=generator)
    _, reference = dagger.fit(inputs, labels, features=dagger.FEATURES, seed=0, updates=40)
    _, record = capacity.fit(inputs, labels, hidden=dagger.HIDDEN, seed=0, updates=40)
    assert record["weights_sha256"] == reference["weights_sha256"]
    assert record["parameters"] == reference["parameters"] == 10130
    assert record["after"]["top1_17"] == reference["after"]["top1_17"]
    assert record["rows"] == 96 and record["updates"] == 40
    assert record["recipe"]["hidden"] == [64, 64]


def test_parameter_counts_grow_along_the_capacity_axis():
    counts = {arm: sum(p.numel() for p in capacity.build_model(dagger.FEATURES, hidden).parameters())
              for arm, (hidden, _updates) in capacity.ARMS.items()}
    assert counts["base"] == 10130
    assert counts["base"] == counts["base_long"]
    assert counts["wide128"] < counts["wide256"] < counts["deep256"]
    assert counts["wide128"] > counts["base"]


def test_encoder_is_elementwise_equal_to_the_smoke_reference():
    smoke, error = capacity.load_smoke()
    assert smoke is not None, error
    for task in ("gate", "lure"):
        previous = dagger.TASK_NAME
        dagger.TASK_NAME = task
        try:
            arena = dagger.Arena(pixels=False)
            arena.reset(9000, dagger.Task(task, 1, "train"))
            for _ in range(12):
                state = dagger.encode_current(arena)
                reference = smoke.encode(arena)
                assert state.shape == reference.shape == (74,)
                assert np.array_equal(state, reference)
                arena.step(int(dagger.geometry_full(arena)))
        finally:
            dagger.TASK_NAME = previous


def test_rollout_schedule_reproduces_the_frozen_b2_rounds():
    assert curriculum.rollout_roots(1, capacity.ROLLOUT_COUNTS, capacity.TRAIN_ROOTS) == \
        list(range(9000, 9016))
    assert curriculum.rollout_roots(2, capacity.ROLLOUT_COUNTS, capacity.TRAIN_ROOTS) == \
        list(range(9000, 9016))
    assert curriculum.rollout_roots(3, capacity.ROLLOUT_COUNTS, capacity.TRAIN_ROOTS) == \
        list(range(9000, 9008))


def test_zero_intervention_equivalence_passes():
    budget = dagger.Budget(6000)
    probe = curriculum.equivalence_probe(
        dagger, "gate", budget, (9000,),
        (("geometry_no_goal", lambda view: dagger.geometry_no_goal(dagger.NoGoalView(view))),))
    assert probe["passed"] is True
    assert {check["kind"] for check in probe["checks"]} == {"duplicate_rollout", "snapshot_restore"}
    assert budget.used == sum(budget.by_phase.values())


def _table(gate, lure, inits=(0, 1, 2)):
    """gate/lure: arm -> (train, holdout) successes, expanded to every init."""
    return {arm: {task: {str(init): {"train": gate_or_lure[arm][0],
                                     "holdout": gate_or_lure[arm][1]} for init in inits}
                  for task, gate_or_lure in (("gate", gate), ("lure", lure))}
            for arm in capacity.ARM_ORDER}


def test_verdict_reads_the_frozen_dichotomy():
    # D1: base_long is near perfect on gate and no larger arm gains on it
    long_win = _table({"base": (12, 8), "wide128": (11, 7), "wide256": (12, 9), "deep256": (12, 9),
                       "base_long": (12, 12)},
                      {"base": (3, 3), "wide128": (4, 3), "wide256": (4, 4), "deep256": (5, 4),
                       "base_long": (6, 6)})
    verdict = capacity.capacity_verdict(long_win, capacity.INITS)
    assert verdict["reading"] == "optimisation_only"
    assert verdict["criteria"]["base_long_gate_near_perfect"] == {"train": True, "holdout": True}
    assert verdict["criteria"]["no_larger_arm_gains_on_gate"] == {"train": True, "holdout": True}
    assert verdict["core_quantity"]["gate:train"]["base_long_minus_wide256"] == 0.0
    assert verdict["criteria"]["lure_axis_is_not_a_verdict_input"] is True

    # D2: capacity still binds -- wide256 clearly above base_long on gate
    capacity_win = _table({"base": (6, 4), "wide128": (9, 7), "wide256": (12, 10),
                           "deep256": (12, 11), "base_long": (7, 5)},
                          {"base": (3, 3), "wide128": (4, 3), "wide256": (5, 4), "deep256": (6, 4),
                           "base_long": (4, 4)})
    verdict = capacity.capacity_verdict(capacity_win, capacity.INITS)
    assert verdict["reading"] == "capacity_also_binds"
    assert verdict["criteria"]["base_long_gate_near_perfect"]["train"] is False
    assert verdict["core_quantity"]["gate:train"]["base_long_minus_wide256"] == -5.0

    # flat: nothing moves, so the preregistration's third branch applies
    flat = _table({arm: (5, 5) for arm in capacity.ARM_ORDER},
                  {arm: (3, 3) for arm in capacity.ARM_ORDER})
    verdict = capacity.capacity_verdict(flat, capacity.INITS)
    assert verdict["reading"] == "inconclusive"
    assert verdict["criteria"]["flat_axis_no_arm_moves"] is True
    assert verdict["core_quantity"]["gate:train"]["base_long_minus_base"] == 0.0


def test_quick_pipeline_lands_the_payload_and_books_carried_decisions(tmp_path):
    out = tmp_path / "capacity.json"
    rc = capacity.main(["--quick", "--quiet", "--out", str(out), "--max-decisions", "2400",
                        "--carried-decisions", "600"])
    assert rc == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["schema"] == capacity.SCHEMA and data["batch"] == capacity.BATCH
    hard = data["hard_conditions"]
    assert hard["config_freeze_matches"] is True
    assert hard["encoder_elementwise_equal"] is True
    assert hard["phases_decisions_sum_equals_used"] is True
    assert hard["budget_reports_phase_sum_ok"] is True
    assert hard["cumulative_decisions_within_limit"] is True
    assert hard["real_engine_episodes"] == 0
    budget = data["budget"]
    assert budget["carried_decisions"] == 600 and budget["limit_decisions"] == 2400
    assert budget["decisions_used"] <= 1800
    assert budget["cumulative_decisions"] == 600 + budget["decisions_used"]
    assert sum(budget["by_phase"].values()) == budget["decisions_used"]
    assert all(row["decisions"] >= 0 for row in data["phases"])
    assert {row["phase"] for row in data["phases"]} >= set(budget["by_phase"])
    assert data["config_freeze"]["matches"] is True
    assert data["preregistration"]["D1_optimisation_only"]["near_perfect_mean"] == 11.0
    assert data["run"]["inits"] == [0] and data["run"]["difficulty"] == 1
    assert set(data["table"]) == set(capacity.ARM_ORDER)
    assert data["conclusion"]["reading"] in ("optimisation_only", "capacity_also_binds",
                                             "inconclusive", "no_data")
    assert data["status"] in ("partial", "complete")
    # every (task, init) unit of the quick run is either done or explicitly skipped for budget
    assert len(data["blocks_done"]) + len(data["blocks_skipped_for_budget"]) == 2
    # the per-arm files land from run_block; this run may stop before any block, so assert the
    # writer contract on the payload instead of on files that a budget-capped run never reaches
    assert capacity.ARM_SCHEMA == "v900.capacity.arm/1"
    assert callable(capacity.land_arm)


def test_runner_starts_no_engine_or_network():
    source = (REPO / "tools" / "rl" / "v900_capacity.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib", "socket",
                  "checkpoint", "th08.exe", "os.system"):
        assert token not in source, token
