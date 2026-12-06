"""Tests for the V900-02 b4 mixed-pool x width-256 runner (offline original arena only)."""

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


mixed = _load("v900_mixed_width_under_test", REPO / "tools/rl/v900_mixed_width.py")
dagger, curriculum, smoke = mixed.DAGGER, mixed.CURRICULUM, mixed.SMOKE
REPO_CONFIG = REPO / "configs" / "v900" / "v900_02b4_mixed_width.json"
CONFIG = json.loads(REPO_CONFIG.read_text(encoding="utf-8"))


def test_frozen_config_matches_the_tool():
    assert mixed.CONFIG_FREEZE["matches"] is True
    assert mixed.CONFIG_FREEZE["config_path"] == "configs/v900/v900_02b4_mixed_width.json"
    assert mixed.ARM_ORDER == ("mixed_base_2400", "single_wide256_2400",
                               "mixed_wide256_600", "mixed_wide256_2400")
    assert mixed.PRIORITY_ARMS == ("mixed_base_2400", "mixed_wide256_2400")
    assert mixed.ARM_SPEC == {
        "mixed_base_2400": ("mixed", (64, 64), 2400),
        "single_wide256_2400": ("single_gate", (256, 256), 2400),
        "mixed_wide256_600": ("mixed", (256, 256), 600),
        "mixed_wide256_2400": ("mixed", (256, 256), 2400)}
    assert mixed.POOL_DRIVER == {"mixed": "mixed_base_2400",
                                 "single_gate": "single_wide256_2400"}
    assert CONFIG["pool_sharing"]["mixed"]["shared_by"] == [
        "mixed_base_2400", "mixed_wide256_600", "mixed_wide256_2400"]
    assert mixed.MIXED_GATE_ROOTS == mixed.MIXED_LURE_ROOTS == 6
    assert mixed.TASKS == ("gate", "lure") and mixed.INITS == (0, 1, 2)
    assert mixed.TOTAL_DECISIONS == 120000 == CONFIG["budget"]["limit_decisions"]
    assert mixed.CPU_MINUTES == 90 and mixed.PREREGISTRATION["margin_beyond_stronger"] == 0.5
    assert mixed.TRAIN_ROOTS == dagger.TRAIN_ROOTS == tuple(range(9000, 9016))
    assert mixed.EVAL_ROOTS == dagger.EVAL_ROOTS == tuple(range(9100, 9112))


def test_recipe_is_the_frozen_v900_02_one():
    assert mixed.FEATURES == dagger.FEATURES == 74 == CONFIG["learner"]["features"]
    assert mixed.FIT_LR == dagger.FIT_LR == 0.003 == CONFIG["learner"]["lr"]
    assert mixed.FIT_BATCH == dagger.FIT_BATCH == 128
    assert mixed.DAGGER_ROUNDS == 3 and mixed.ROLLOUT_COUNTS == (16, 16, 8)
    assert curriculum.BOOTSTRAP_RESAMPLES >= 20000
    assert CONFIG["teachers"]["gate"].startswith("touhou_rl.training_arena.geometry_action")
    assert "geometry_no_goal" in CONFIG["teachers"]["lure"]


def test_expected_references_match_the_prior_batches():
    references = CONFIG["expected_references"]
    assert mixed.EXPECTED_REFERENCES == references
    assert references["gate"]["geometry_no_goal"] == {"train": 4, "holdout": 2}
    assert references["gate"]["geometry_full"] == {"train": 12, "holdout": 12}
    assert references["lure"]["geometry_no_goal"] == {"train": 12, "holdout": 12}
    assert references["lure"]["geometry_full"] == {"train": 10, "holdout": 11}


def test_frozen_b2_diagnostic_matches_the_artifact():
    frozen = json.loads(mixed.FROZEN_B2.read_text(encoding="utf-8"))
    assert frozen["arm"] == CONFIG["frozen_b2_diagnostic"]["arm"]
    for init, rows in mixed.FROZEN_B2_SPEC["expected_rows"].items():
        history = frozen["per_init"][init]["stage"]["history"]
        assert [int(item["rows"]) for item in history] == rows, init
        for item, prefix in zip(history, mixed.FROZEN_B2_SPEC["expected_digests"][init]):
            assert item["fit"]["weights_sha256"].startswith(prefix), init
        assert frozen["per_init"][init]["features"] == 74
        assert frozen["per_init"][init]["updates_per_fit"] == 2400


def test_promoted_fit_is_bit_identical_to_the_frozen_optimiser():
    generator = torch.Generator().manual_seed(9002)
    inputs = torch.randn(96, dagger.FEATURES, generator=generator)
    labels = torch.randint(0, dagger.ACTIONS, (96,), generator=generator)
    reference, _ = smoke.fit(inputs, labels, seed=0, updates=40)
    model, record = mixed.fit(inputs, labels, hidden=(64, 64), seed=0, updates=40)
    assert record["parameters"] == 10130
    assert record["rows"] == 96 and record["updates"] == 40
    for (name, left), right in zip(reference.state_dict().items(), model.state_dict().values()):
        assert name and torch.equal(left, right), name
    wide, wide_record = mixed.fit(inputs, labels, hidden=(256, 256), seed=0, updates=1)
    assert wide_record["parameters"] == 89618 and wide is not None


def test_encoder_is_elementwise_equal_to_the_smoke_reference():
    assert smoke is not None, mixed.SMOKE_ERROR
    for task in ("gate", "lure"):
        previous, dagger.TASK_NAME = dagger.TASK_NAME, task
        try:
            arena = dagger.Arena(pixels=False)
            arena.reset(9000, dagger.Task(task, 1, "train"))
            for _ in range(12):
                state, reference = dagger.encode_current(arena), smoke.encode(arena)
                assert state.shape == reference.shape == (74,)
                assert np.array_equal(state, reference)
                arena.step(int(dagger.geometry_full(arena)))
        finally:
            dagger.TASK_NAME = previous


def test_view17_merges_action_nine_into_zero():
    cell = {"action_histogram": [3, 0, 0, 0, 0, 0, 0, 0, 0, 5] + [0] * 8}
    view = mixed.view17(cell)
    assert view["dominant_action_17"] == 0
    assert view["zero_nine_share_18"] == 1.0
    assert view["dominant_share_17"] == 1.0


def test_mixture_ratio_and_decoupling_rows():
    rows = mixed.decoupling(
        {"mixed_base_2400": {"gate": {"0": {"fit": {"top1_17": .5, "top1_18": .5},
                                             "successes": {"train": 1, "holdout": 2}}},
                             "lure": {"0": {}}}}, ("mixed_base_2400",), (0,))["rows"]
    assert rows[0]["gate_holdout"] == 2 and rows[0]["top1_17"] == 0.5


def _table(gate_holdout: dict, gate_train: dict, inits=(0, 1, 2)):
    table = {"mixed_base_2400": {}, "single_wide256_2400": {}, "mixed_wide256_600": {},
             "mixed_wide256_2400": {}}
    for arm in table:
        table[arm] = {"gate": {str(i): {"train": gate_train.get(arm, 0), "holdout": gate_holdout.get(arm, 0)}
                               for i in inits},
                      "lure": {str(i): {"train": 12, "holdout": 10} for i in inits}}
    return table


def test_stacking_verdict_reads_the_frozen_rule():
    beyond = _table({"mixed_base_2400": 10, "single_wide256_2400": 10, "mixed_wide256_600": 9,
                     "mixed_wide256_2400": 12}, {arm: 12 for arm in mixed.ARM_ORDER})
    verdict = mixed.stacking_verdict(beyond, mixed.INITS)
    assert verdict["reading"] == "stacking_beyond_stronger" and verdict["target_hit"] is True
    equal = _table({"mixed_base_2400": 11, "single_wide256_2400": 10, "mixed_wide256_600": 8,
                    "mixed_wide256_2400": 11}, {arm: 11 for arm in mixed.ARM_ORDER})
    verdict = mixed.stacking_verdict(equal, mixed.INITS)
    assert verdict["reading"] == "stacking_at_least_equal" and verdict["holdout_perfect_count"] == 0
    collinear = _table({"mixed_base_2400": 12, "single_wide256_2400": 11, "mixed_wide256_600": 10,
                        "mixed_wide256_2400": 10}, {arm: 9 for arm in mixed.ARM_ORDER})
    verdict = mixed.stacking_verdict(collinear, mixed.INITS)
    assert verdict["reading"] == "no_stacking_collinear" and verdict["train_saturated"] is False
    missing = _table({"mixed_base_2400": 12, "mixed_wide256_600": 9, "mixed_wide256_2400": 12},
                     {arm: 12 for arm in mixed.ARM_ORDER})
    del missing["single_wide256_2400"]["gate"]["0"]
    assert mixed.stacking_verdict(missing, mixed.INITS)["reading"] == "incomplete"


def test_quick_pipeline_lands_arms_and_books_the_single_ledger(tmp_path):
    ledger, first, second = tmp_path / "ledger.json", tmp_path / "a.json", tmp_path / "a2.json"
    rc = mixed.main(["--quick", "--quiet", "--out", str(first), "--ledger", str(ledger),
                     "--max-decisions", "120000", "--carried-decisions", "600", "--stage", "test"])
    assert rc == 0
    data = json.loads(first.read_text(encoding="utf-8"))
    hard, budget = data["hard_conditions"], data["budget"]
    assert hard["config_freeze_matches"] is True
    assert hard["encoder_elementwise_equal"] is True and hard["encoder_max_abs_diff"] == 0.0
    assert hard["phases_decisions_sum_equals_used"] is True
    assert hard["budget_reports_phase_sum_ok"] is True
    assert hard["cumulative_decisions_within_limit"] is True
    assert hard["zero_intervention_equivalence"] == {"gate": True, "lure": True}
    assert hard["real_engine_episodes"] == 0
    assert budget["carried_decisions"] == 600 and budget["decisions_used"] > 0
    assert budget["cumulative_decisions"] == 600 + budget["decisions_used"]
    assert sum(budget["by_phase"].values()) == budget["decisions_used"]
    assert data["run"]["inits"] == [0] and set(data["table"]) == set(mixed.PRIORITY_ARMS)
    assert data["budget"]["carried_entries"] == [] and budget["entry"]["stage"] == "test"
    assert (tmp_path / "mixed_base_2400.json").exists()
    assert (tmp_path / "mixed_wide256_2400.json").exists()
    for arm in mixed.PRIORITY_ARMS:
        for task in mixed.TASKS:
            cell = data["arms"][arm]["cells"][task]["0"]
            assert cell["status"] == "ok" and cell["successes"] is not None
            # quick mode caps each fit at 20 updates; the declared budget is still recorded
            assert cell["updates_total"] == 2 * min(20, cell["updates_per_fit"])
            assert cell["parameters"] == (10130 if cell["hidden"] == [64, 64] else 89618)
            assert cell["driver"] is (arm == "mixed_base_2400")
            assert cell["strict_gate"]["passes_both_families"] in (True, False)
            assert set(cell["mean_frames"]) == {"train", "holdout"}
    mixture = data["pool_mixture"]["0"]["mixed"]
    assert mixture[0]["gate_rows"] == mixture[0]["lure_rows"] == 216
    assert mixture[0]["gate_share"] == 0.5 and mixture[1]["rows"] > mixture[0]["rows"]
    # the second run reads the first one's entry out of the same ledger and books it, never re-spends
    rc = mixed.main(["--quick", "--quiet", "--out", str(second), "--ledger", str(ledger),
                     "--max-decisions", "120000", "--stage", "test2"])
    assert rc == 0
    second_data = json.loads(second.read_text(encoding="utf-8"))
    assert second_data["budget"]["carried_decisions"] == data["budget"]["decisions_used"]
    assert second_data["budget"]["cumulative_decisions"] >= data["budget"]["decisions_used"] * 2
    entries = json.loads(ledger.read_text(encoding="utf-8"))["entries"]
    assert [entry["stage"] for entry in entries] == ["test", "test2"]
    assert sum(entry["decisions"] for entry in entries) == second_data["budget"]["ledger_decisions_total"]


def test_runner_starts_no_engine_or_network():
    source = (REPO / "tools" / "rl" / "v900_mixed_width.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib", "socket",
                  "checkpoint", "th08.exe", "os.system"):
        assert token not in source, token
