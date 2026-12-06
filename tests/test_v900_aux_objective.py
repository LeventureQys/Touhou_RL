"""Tests for the V900-03/b3 auxiliary-objective batch (``tools/rl/v900_aux_objective.py``).

Everything runs in the original in-repo training arena: no real TH08 engine, no game asset
and no network.  The b2 artifact is only *read* (preferences are reused, never recomputed),
and the tests skip when it is absent.  The A-arm reproduction is asserted against b2's stored
weights digest and closed-loop cells, so a drift in either the fit or the evaluator fails here
as well as in the acceptance run.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "rl" / "v900_aux_objective.py"
CONFIG = REPO / "configs" / "v900" / "v900_03b3_aux.json"
SMOKE = REPO / "tools" / "rl" / "v900_state_smoke.py"
B2 = REPO / ".tmp_v900_V900-03_b2" / "consequence_arena.json"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    torch.set_num_threads(1)
    return load_module(TOOL, "v900_aux_objective_under_test")


@pytest.fixture(scope="module")
def smoke():
    return load_module(SMOKE, "v900_state_smoke_b3_under_test")


@pytest.fixture(scope="module")
def b2(tool):
    if not B2.exists():
        pytest.skip(f"b2 artifact missing: {B2}")
    return tool.load_b2(B2)


@pytest.fixture(scope="module")
def bc_dataset(tool, smoke):
    budget = tool.Budget(limit=6000)
    return tool.collect_teacher(budget, smoke=smoke, parity=tool.new_parity())


@pytest.fixture(scope="module")
def point_panel(tool, smoke, b2):
    budget = tool.Budget(limit=6000)
    return tool.replay_point_states(budget, b2["points"], smoke=smoke,
                                    parity=tool.new_parity())


@pytest.fixture(scope="module")
def tensors(tool, b2, bc_dataset, point_panel):
    preferences = tool.build_preferences(b2["tables"])
    return {
        "states": torch.from_numpy(bc_dataset["states"]).float(),
        "target": torch.from_numpy(bc_dataset["labels"]).long(),
        "points": torch.from_numpy(point_panel["states"]).float(),
        "pairs": {name: tool.pair_tensors(pairs)
                  for name, pairs in preferences["pairs"].items()},
        "metrics": preferences["metrics"],
        "preferences": preferences,
    }


@pytest.fixture(scope="module")
def a_arm_models(tool, tensors):
    return {init: tool.fit_bc(tensors["states"], tensors["target"], init=init)
            for init in tool.INITS}


# ---------------------------------------------------------------------------
# frozen configuration
# ---------------------------------------------------------------------------
def test_config_matches_frozen_constants(tool):
    record = tool.load_config(CONFIG)
    assert record["loaded"] is True
    assert record["matches_constants"] is True, record["problems"]
    assert len(record["sha256"]) == 64
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["schema"] == "v900.aux_objective.config/1"
    assert config["batch"] == tool.BATCH == "V900-03/b3"
    assert config["aux"]["lambdas"] == list(tool.LAMBDAS) == [0.1, 1.0, 10.0]
    assert config["aux"]["view"] == "17"
    assert config["learner"]["updates"] == 600
    assert config["learner"]["parameters"] == 10130
    assert config["warmstart"]["finetune_updates"] == 300
    assert config["budget"]["decisions_limit"] == 40000
    assert config["budget"]["bootstrap_resamples"] >= 20000
    assert config["gate"]["minimum_inits"] == 2


def test_config_diff_detects_mutation(tool):
    expected = tool.expected_config()
    assert tool.diff_config(expected, expected) == []
    mutated = json.loads(json.dumps(expected))
    mutated["aux"]["lambdas"] = [0.1, 1.0]
    mutated["learner"]["updates"] = 300
    problems = tool.diff_config(expected, mutated)
    assert any("aux.lambdas" in problem for problem in problems)
    assert any("learner.updates" in problem for problem in problems)


# ---------------------------------------------------------------------------
# encoder and continuation
# ---------------------------------------------------------------------------
def test_encoder_matches_smoke_element_by_element(tool, smoke):
    assert tool.FEATURES == smoke.FEATURES == 74
    assert tool.NEIGHBORS == smoke.NEIGHBORS
    assert np.array_equal(tool.SPAN, smoke.SPAN)
    parity = tool.new_parity()
    arena = tool.Arena(pixels=False)
    arena.reset(9000, tool.Task("gate", 1, "train"))
    compared = 0
    while not arena.done and compared < 12:
        mine = tool.encode(arena)
        theirs = np.asarray(smoke.encode(arena), dtype=np.float32)
        assert mine.shape == (74,)
        assert np.array_equal(mine, theirs)
        assert float(np.max(np.abs(mine - theirs))) == 0.0
        tool.check_parity(parity, smoke, arena, "test")
        arena.step(tool.continuation_action(arena))
        compared += 1
    assert compared >= 5
    assert parity["states_checked"] == compared
    assert parity["max_abs_diff"] == 0.0
    assert parity["array_equal"] is True


def test_continuation_policy_is_goal_free(tool):
    arena = tool.Arena(pixels=False)
    arena.reset(9000, tool.Task("gate", 1, "train"))
    view = tool.NoGoalView(arena)
    assert tool.NoGoalView.__slots__ == ("position", "projectiles")
    for forbidden in ("episode", "goal", "waves", "frame", "duration"):
        with pytest.raises(AttributeError):
            getattr(view, forbidden)
    safety = tool.safety_scores(arena.position, arena.projectiles)
    assert safety.shape == (18,)
    assert np.all(safety <= 14.0) and np.all(safety >= -10.0)


def test_safety_scores_reward_clearance(tool):
    player = np.asarray([64 * tool.SCALE, 100 * tool.SCALE], dtype=np.int32)
    bullets = np.zeros((80, 6), dtype=np.int32)
    bullets[0] = [player[0], player[1] - 12 * tool.SCALE, 0, tool.SCALE,
                  2 * tool.SCALE, 75]
    safety = tool.safety_scores(player, bullets)
    assert safety[5] > safety[0]
    assert safety[0] < 0.0


# ---------------------------------------------------------------------------
# Bradley-Terry objective
# ---------------------------------------------------------------------------
def test_bradley_terry_loss_matches_the_logistic_formula(tool):
    logits = torch.zeros(1, 18)
    logits[0, 1] = 2.0
    logits[0, 0] = 1.0
    tensors = tool.pair_tensors([(0, 1, 0)])
    sample = torch.arange(1)
    loss = tool.bradley_terry(logits, tensors, sample)
    expected = -float(np.log(1.0 / (1.0 + np.exp(-1.0))))
    assert float(loss) == pytest.approx(expected, rel=0, abs=1e-6)
    metrics = tool.preference_metrics(logits, tensors)
    assert metrics["pairs"] == 1
    assert metrics["accuracy"] == 1.0
    assert metrics["mean_margin"] == pytest.approx(1.0)
    flipped = logits.clone()
    flipped[0, 1], flipped[0, 0] = -1.0, 1.0
    assert tool.preference_metrics(flipped, tensors)["accuracy"] == 0.0


def test_pair_tensors_cover_every_rebuilt_pair(tool, tensors):
    assert len(tensors["pairs"]["strict_17"]["index"]) == 1253
    assert len(tensors["pairs"]["strict_18"]["index"]) == 1406
    assert len(tensors["pairs"]["continuous_17"]["index"]) == 3338
    assert len(tensors["pairs"]["continuous_18"]["index"]) == 3689
    for name, pair_set in tensors["pairs"].items():
        assert int(pair_set["index"].max()) < tool.POINTS_EXPECTED
        assert bool((pair_set["winner"] != pair_set["loser"]).all())


# ---------------------------------------------------------------------------
# budget and statistics
# ---------------------------------------------------------------------------
def test_budget_attributes_every_decision_to_a_phase(tool):
    budget = tool.Budget(limit=20)
    with budget.phases("alpha"):
        budget.start_episode()
        for _ in range(3):
            budget.spend()
        budget.end_episode()
    with budget.phases("beta"):
        budget.start_episode()
        for _ in range(2):
            budget.spend()
        budget.end_episode()
    rows, consistent = budget.report_phases()
    assert budget.used == 5
    assert consistent is True
    assert sum(row["decisions"] for row in rows) == budget.used
    assert {row["phase"] for row in rows} == {"alpha", "beta"}
    with pytest.raises(tool.BudgetExceeded):
        with budget.phases("gamma"):
            for _ in range(30):
                budget.spend()
    assert budget.exhausted is True


def test_bootstrap_and_sign_test(tool):
    flat = tool.bootstrap_ci([0, 0, 0, 0], resamples=2000)
    assert flat["ci95_low"] == flat["ci95_high"] == 0.0
    assert flat["resamples"] == 2000
    positive = tool.bootstrap_ci([1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0], resamples=20000)
    assert positive["ci95_low"] > 0
    assert tool.exact_sign_test(0, 4)["p_two_sided"] == pytest.approx(0.125)
    assert tool.exact_sign_test(4, 0)["p_two_sided"] == pytest.approx(0.125)
    assert tool.exact_sign_test(0, 0)["p_two_sided"] == 1.0
    assert tool.exact_sign_test(8, 0)["p_two_sided"] == pytest.approx(2 / 256)


def make_cell(successes, *, seed0=9100):
    rows = [{"seed": seed0 + index, "success": bool(value), "frames": 40,
             "decisions": 20, "action_histogram": [20] + [0] * 17}
            for index, value in enumerate(successes)]
    histogram = np.zeros(18, dtype=np.int64)
    for row in rows:
        histogram += np.asarray(row["action_histogram"])
    return {"episodes": len(rows), "successes": int(sum(successes)),
            "mean_frames": 40.0, "median_frames": 40.0,
            "decisions": int(histogram.sum()), "dominant_action": 0,
            "dominant_share": 1.0, "action_histogram": histogram.tolist(), "rows": rows}


def test_settle_arm_requires_two_thirds_of_inits(tool):
    reference = {"train": make_cell([0] * 12), "holdout": make_cell([0] * 12)}
    strong = {"0": {"train": make_cell([1] * 6 + [0] * 6),
                    "holdout": make_cell([1] * 6 + [0] * 6)},
              "1": {"train": make_cell([1] * 6 + [0] * 6),
                    "holdout": make_cell([1] * 6 + [0] * 6)},
              "2": {"train": make_cell([0] * 12), "holdout": make_cell([0] * 12)}}
    settled = tool.settle_arm(strong, reference, [0, 1, 2], resamples=2000)
    assert settled["inits_passing_both_families"] == ["0", "1"]
    assert settled["readme_gate"]["passed"] is True
    for family in ("train", "holdout"):
        entry = settled["per_init"]["0"][family]
        assert entry["bootstrap"]["lower_bound_gt_zero"] is True
        assert entry["wins"] == 6 and entry["losses"] == 0
        assert entry["direction"] == "stable_positive"
    weak = {"0": strong["0"], "1": strong["1"], "2": strong["2"]}
    weak["1"] = {"train": make_cell([0] * 12), "holdout": make_cell([0] * 12)}
    settled_weak = tool.settle_arm(weak, reference, [0, 1, 2], resamples=2000)
    assert settled_weak["readme_gate"]["passed"] is False
    negative = tool.settle_arm(
        {"x": {"train": make_cell([0] * 12), "holdout": make_cell([0] * 12)}},
        {"train": make_cell([1] * 4 + [0] * 8),
         "holdout": make_cell([1] * 2 + [0] * 10)}, ["x"], resamples=2000)
    assert negative["per_init"]["x"]["train"]["direction"] == "stable_negative"
    assert negative["per_init"]["x"]["train"]["bootstrap"]["upper_bound_lt_zero"] is True


def test_check_a_arm_flags_mismatches(tool):
    def fit_record(top1):
        return {str(init): {"final": {"bc": {"top1_18": value}}}
                for init, value in zip(tool.INITS, top1)}

    def cells(train, holdout):
        return {str(init): {"train": {"successes": train[index]},
                            "holdout": {"successes": holdout[index]}}
                for index, init in enumerate(tool.INITS)}

    good = tool.check_a_arm(fit_record(tool.EXPECTED_A_ARM["fit_top1"]),
                            cells(tool.EXPECTED_A_ARM["success"]["train"],
                                  tool.EXPECTED_A_ARM["success"]["holdout"]))
    assert good["all_matched"] is True
    assert good["failures"] == []
    drift = [0.5] + list(tool.EXPECTED_A_ARM["fit_top1"][1:])
    bad = tool.check_a_arm(fit_record(drift),
                           cells(tool.EXPECTED_A_ARM["success"]["train"],
                                 tool.EXPECTED_A_ARM["success"]["holdout"]))
    assert bad["all_matched"] is False
    assert "init0" in bad["failures"][0]
    closed = tool.check_a_arm(fit_record(tool.EXPECTED_A_ARM["fit_top1"]),
                              cells([1, 1, 1], [0, 0, 0]))
    assert closed["all_matched"] is False
    assert len(closed["failures"]) == 2


# ---------------------------------------------------------------------------
# preference reuse (b2 artifact, read-only)
# ---------------------------------------------------------------------------
def test_build_preferences_reproduces_b2_labels(tool, b2):
    preferences = tool.build_preferences(b2["tables"])
    for view in ("18", "17"):
        for field, expected in tool.EXPECTED_LABELS[view].items():
            observed = preferences["totals"][view][field]
            if isinstance(expected, float):
                assert observed == pytest.approx(expected, abs=1e-12), (view, field)
            else:
                assert int(observed) == int(expected), (view, field)
    for index, table in enumerate(b2["tables"]):
        for view in ("18", "17"):
            expected = b2["per_point"][index]["aggregate" if view == "18"
                                          else "aggregate_17"]
            observed = preferences["metrics"][view][index]
            for field in ("best_set", "best_set_size", "distinguishable_in_best_set",
                          "distinct_continuous_values", "distinct_consequence_keys",
                          "survivors", "branch_decisions"):
                assert observed[field] == expected[field], (index, view, field)
    gradient = tool.tie_gradient(preferences["metrics"])
    for view in ("18", "17"):
        for field, expected in tool.EXPECTED_TIE[f"view_{view}"].items():
            assert gradient[f"view_{view}"][field] == pytest.approx(expected, abs=1e-12)
    assert gradient["view_17"]["after_distinguishable"] == pytest.approx(4.185185185185185)


def test_point_states_replay_matches_b2_state_sha256(tool, b2, point_panel):
    assert len(point_panel["checks"]) == tool.POINTS_EXPECTED
    assert point_panel["all_states_match"] is True
    assert point_panel["all_actions_match"] is True
    assert point_panel["all_positions_match"] is True
    for check in point_panel["checks"]:
        assert check["state_sha256"] == check["expected_state_sha256"]
        assert check["continuation_action"] == check["expected_continuation_action"]
        assert check["position"] == check["expected_position"]
    frames = {}
    for record in b2["points"]:
        frames.setdefault(int(record["root"]), []).append(int(record["frame"]))
    assert sum(max(values) // 2 for values in frames.values()) == 628


def test_point_replay_spends_exactly_the_replayed_decisions(tool, b2):
    budget = tool.Budget(limit=2000)
    tool.replay_point_states(budget, b2["points"])
    frames = {}
    for record in b2["points"]:
        frames.setdefault(int(record["root"]), []).append(int(record["frame"]))
    assert budget.used == sum(max(values) // 2 for values in frames.values())
    rows, consistent = budget.report_phases()
    assert consistent is True
    assert rows[0]["phase"] == "points:replay"


# ---------------------------------------------------------------------------
# A-arm reproduction through the B3 tool
# ---------------------------------------------------------------------------
def test_bc_fit_reproduces_a_arm_weights(tool, b2, a_arm_models):
    for init in tool.INITS:
        _model, record = a_arm_models[init]
        assert record["parameters"] == tool.PARAMETERS == 10130
        assert record["weights_sha256"] == b2["a_arm_weights_sha256"][str(init)]
        assert record["updates"] == 600


def test_bc_fit_reproduces_the_frozen_a_arm_top1(tool, tensors, a_arm_models):
    for init in tool.INITS:
        model, _ = a_arm_models[init]
        report = tool.bc_metrics(model, tensors["states"], tensors["target"])
        assert report["top1_18"] == tool.EXPECTED_A_ARM["fit_top1"][init]
        assert report["top1"] == report["top1_18"]
        assert report["majority_share_18"] == pytest.approx(0.6765046296296297, abs=1e-12)
        assert report["above_majority_floor"] is True


def test_bc_closed_loop_reproduces_a_arm_cells(tool, b2, smoke, a_arm_models):
    budget = tool.Budget(limit=6000)
    model, _ = a_arm_models[1]
    cells = tool.evaluate_model(budget, "reproduction:init1", model,
                                merge_zero_nine=False, smoke=smoke,
                                parity=tool.new_parity())
    reference = b2["a_arm_cells"]["1"]
    for family in ("train", "holdout"):
        assert cells[family]["successes"] == reference[family]["successes"]
        assert cells[family]["mean_frames"] == reference[family]["mean_frames"]
        assert cells[family]["action_histogram"] == reference[family]["action_histogram"]
        for left, right in zip(cells[family]["rows"], reference[family]["rows"]):
            assert left["seed"] == right["seed"]
            assert left["frames"] == right["frames"]
            assert left["decisions"] == right["decisions"]
            assert left["action_histogram"] == right["action_histogram"]
    assert cells["train"]["successes"] == tool.EXPECTED_A_ARM["success"]["train"][1] == 1
    assert cells["holdout"]["successes"] == tool.EXPECTED_A_ARM["success"]["holdout"][1] == 0
    rows, consistent = budget.report_phases()
    assert consistent is True
    assert sum(row["decisions"] for row in rows) == budget.used


# ---------------------------------------------------------------------------
# objective composition identities
# ---------------------------------------------------------------------------
def test_aux_lambda_zero_is_identical_to_bc_only(tool, tensors):
    _, plain = tool.fit_bc(tensors["states"], tensors["target"], init=0, updates=25)
    _, zero = tool.fit_aux(tensors["states"], tensors["target"], tensors["points"],
                           tensors["pairs"]["strict_17"], init=0, lam=0.0, updates=25)
    assert zero["weights_sha256"] == plain["weights_sha256"]
    assert zero["lambda"] == 0.0
    _, small = tool.fit_aux(tensors["states"], tensors["target"], tensors["points"],
                            tensors["pairs"]["strict_17"], init=0, lam=1.0, updates=25)
    assert small["weights_sha256"] != plain["weights_sha256"]
    assert small["train_trace"]["preference_first"] > 0.0


def test_warmstart_bc_phase_is_identical_to_bc_only(tool, tensors):
    _, plain = tool.fit_bc(tensors["states"], tensors["target"], init=1, updates=25)
    _, warm = tool.fit_warmstart(tensors["states"], tensors["target"], tensors["points"],
                                 tensors["pairs"]["strict_17"], init=1,
                                 bc_updates=25, finetune_updates=10)
    assert warm["bc_phase"]["weights_sha256"] == plain["weights_sha256"]
    assert warm["finetune"]["updates"] == 10
    assert warm["weight_change_sha256"] != warm["bc_phase"]["weights_sha256"]
    assert warm["updates"] == 35


def test_aux_fit_absorbs_the_preference_order(tool, tensors, a_arm_models):
    model, record = tool.fit_aux(tensors["states"], tensors["target"], tensors["points"],
                                 tensors["pairs"]["strict_17"], init=0, lam=1.0,
                                 updates=150)
    report = tool.model_report(model, tensors["states"], tensors["target"],
                               tensors["points"], tensors["pairs"], tensors["metrics"])
    baseline = tool.model_report(a_arm_models[0][0], tensors["states"], tensors["target"],
                                 tensors["points"], tensors["pairs"], tensors["metrics"])
    assert report["preference"]["strict_17"]["accuracy"] > 0.6
    assert (report["preference"]["strict_17"]["accuracy"]
            > baseline["preference"]["strict_17"]["accuracy"] + 0.1)
    assert report["preference"]["strict_17"]["loss"] < baseline["preference"][
        "strict_17"]["loss"]
    assert report["bc"]["top1_18"] > 0.6
    assert record["updates"] == 150
    assert record["train_trace"]["ce_last"] < record["train_trace"]["ce_first"]


def test_model_report_is_json_serialisable(tool, tensors, a_arm_models):
    report = tool.model_report(a_arm_models[0][0], tensors["states"], tensors["target"],
                               tensors["points"], tensors["pairs"], tensors["metrics"])
    text = json.dumps(report, allow_nan=False)
    restored = json.loads(text)
    assert restored["bc"]["rows"] == 1728
    for view in ("18", "17"):
        tie = restored["tie"][view]
        assert tie["mean_tie_group_size"] >= tie["target_distinguishable"] >= 1.0
        assert 0.0 <= tie["model_intra_pair_accuracy"] <= 1.0
        assert tie["model_intra_pairs"] > 0
        assert 0.0 <= tie["model_top1_in_best_set"] <= 1.0
    assert set(restored["preference"]) == {"strict_18", "strict_17",
                                          "continuous_18", "continuous_17"}


def test_closed_loop_episode_accounts_decisions(tool, smoke):
    budget = tool.Budget(limit=2000)
    cells = tool.evaluate_arm(
        budget, "probe", lambda root, family: (lambda arena:
                                              tool.continuation_action(arena)),
        roots=(9100,), smoke=smoke, parity=tool.new_parity())
    for family in ("train", "holdout"):
        cell = cells[family]
        assert cell["episodes"] == 1
        assert cell["decisions"] == sum(cell["action_histogram"])
        assert cell["decisions"] == cell["rows"][0]["decisions"]
        assert cell["rows"][0]["outcome"] in ("hit", "success")
        assert 0.0 < cell["dominant_share"] <= 1.0
        assert sum(cell["action_histogram_17"][1:]) <= sum(cell["action_histogram"])
    rows, consistent = budget.report_phases()
    assert consistent is True
    assert sum(row["decisions"] for row in rows) == budget.used
