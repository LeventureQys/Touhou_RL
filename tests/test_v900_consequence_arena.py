"""Tests for the V900-03/b2 consequence arena (``tools/rl/v900_consequence_arena.py``).

Everything runs in the original in-repo training arena: no real TH08 engine, no game asset
and no network.  The end-to-end case uses ``--quick`` (a reduced panel) so the suite stays
fast; the production panel is exercised by the acceptance command.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "rl" / "v900_consequence_arena.py"
CONFIG = REPO / "configs" / "v900" / "v900_03b2_points.json"
SMOKE = REPO / "tools" / "rl" / "v900_state_smoke.py"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return load_module(TOOL, "v900_consequence_arena_b2_under_test")


@pytest.fixture(scope="module")
def arena_api(tool):
    return tool.Arena, tool.Task, tool.Event


def test_encoder_matches_smoke_element_by_element(tool, arena_api):
    Arena, Task, _Event = arena_api
    smoke = load_module(SMOKE, "v900_state_smoke_b2_under_test")
    assert tool.FEATURES == smoke.FEATURES == 74
    assert np.array_equal(tool.SPAN, smoke.SPAN)
    arena = Arena(pixels=False)
    arena.reset(9000, Task("gate", 1, "train"))
    compared = 0
    while not arena.done and compared < 12:
        mine = tool.encode(arena)
        theirs = np.asarray(smoke.encode(arena), dtype=np.float32)
        assert mine.shape == (74,)
        assert np.array_equal(mine, theirs)
        assert float(np.max(np.abs(mine - theirs))) == 0.0
        arena.step(tool.continuation_action(arena))
        compared += 1
    assert compared >= 5


def test_safety_scores_are_the_goal_free_reference_term(tool, arena_api):
    Arena, Task, _Event = arena_api
    arena = Arena(pixels=False)
    arena.reset(9000, Task("gate", 1, "train"))
    while arena.frame < 40:
        arena.step(tool.continuation_action(arena))
    safety = tool.safety_scores(arena.position, arena.projectiles)
    assert safety.shape == (18,)
    assert np.all(safety <= 14.0) and np.all(safety >= -10.0)
    bullets = np.zeros_like(arena.projectiles)
    bullets[0] = [arena.position[0], arena.position[1] - 12 * tool.SCALE,
                  0, 1 * tool.SCALE, 2 * tool.SCALE, 75]
    crafted = tool.safety_scores(arena.position, bullets)
    assert crafted[5] > crafted[0]
    assert crafted[0] < 0.0


def test_static_gap8_semantics_and_ttl_mask(tool):
    player = np.asarray([64 * tool.SCALE, 100 * tool.SCALE], dtype=np.int32)
    bullets = np.zeros((80, 6), dtype=np.int32)
    bullets[0] = [64 * tool.SCALE, 90 * tool.SCALE, 0, 1 * tool.SCALE, 2 * tool.SCALE, 75]
    assert tool.static_gap8(player, bullets) == pytest.approx(-2.0)
    bullets[0, tool.TTL] = 2
    assert tool.static_gap8(player, bullets) == pytest.approx(4.0)
    assert math.isinf(tool.static_gap8(player, np.zeros((80, 6), dtype=np.int32)))


def test_continuation_is_goal_free(tool, arena_api):
    Arena, Task, _Event = arena_api
    arena = Arena(pixels=False)
    arena.reset(9000, Task("gate", 1, "train"))
    view = tool.NoGoalView(arena)
    assert tool.NoGoalView.__slots__ == ("position", "projectiles")
    for forbidden in ("episode", "goal", "waves", "frame", "duration"):
        with pytest.raises(AttributeError):
            getattr(view, forbidden)


def test_run_branch_is_censored_and_carries_the_clearance_margin(tool, arena_api):
    Arena, Task, Event = arena_api
    arena = Arena(pixels=False)
    arena.reset(9000, Task("gate", 1, "train"))
    while arena.frame < 20:
        arena.step(tool.continuation_action(arena))
    snapshot = arena.snapshot()
    action = tool.continuation_action(arena)
    budget = tool.Budget(limit=5000)
    zero = tool.run_branch(budget, snapshot, None)
    repeat = tool.run_branch(budget, snapshot, action)
    assert zero["first_action"] == action
    assert zero["trace"] == repeat["trace"]
    for key in ("survived_frames", "first_hit_frame", "outcome", "events", "decisions",
                "consequence_frame", "censored"):
        assert zero[key] == repeat[key]
    # a censored branch reports the natural end, a hit branch reports its own hit frame
    if zero["censored"]:
        assert zero["first_hit_frame"] is None
        assert zero["consequence_frame"] == tool.DURATION == 216
        assert zero["success"] is True
    else:
        assert zero["consequence_frame"] == zero["first_hit_frame"] < tool.DURATION
    assert math.isfinite(zero["clearance_margin"])
    # the margin never includes the fatal pre-step value, so it is >= the pre-step gap
    assert tool.branch_rank(zero)[0] == zero["consequence_frame"]
    # actions 0 and 9 are physically identical
    left = tool.run_branch(budget, snapshot, 0)
    right = tool.run_branch(budget, snapshot, 9)
    assert left["trace"] == right["trace"]
    assert tool.branch_key(left) == tool.branch_key(right)
    phases, consistent = budget.report_phases()
    assert consistent
    assert sum(entry["decisions"] for entry in phases) == budget.used
    assert Event.HIT != Event.SUCCESS


def make_branch(frame, margin, *, hit):
    return {"first_hit_frame": frame if hit else None,
            "survived_frames": frame if hit else tool_duration(),
            "success": not hit,
            "censored": not hit,
            "consequence_frame": frame,
            "clearance_margin": margin,
            "decisions": 1}


def tool_duration():
    return 216


def test_censored_pair_accounting_excludes_censored_pairs(tool):
    # actions 0 and 1 die at 100, action 2 dies at 120, actions 3..17 survive
    branches = {}
    for action in range(tool.ACTIONS):
        if action == 0:
            branches[action] = make_branch(100, -1.0, hit=True)
        elif action == 1:
            branches[action] = make_branch(100, -2.0, hit=True)
        elif action == 2:
            branches[action] = make_branch(120, -0.5, hit=True)
        else:
            branches[action] = make_branch(216, 5.0, hit=False)
    pairs = tool.consequence_pairs(branches, tuple(range(tool.ACTIONS)))
    # resolved pairs are the three hit branches only: (0,1) tied, (0,2) and (1,2) strict
    assert len(pairs["resolved_tied"]) == 1
    assert len(pairs["resolved_strict"]) == 2
    # every other pair contains a censored branch and is reported separately
    assert len(pairs["censored_pairs"]) == 153 - 3
    assert len(pairs["both_censored"]) == 15 * 14 // 2
    # the survival reading counts hit-versus-censored as resolved, both-censored as a tie
    assert len(pairs["survival_strict"]) == 3 * 15
    # the continuous rank separates the tied 100-frame pair by clearance margin
    assert (0, 1) in pairs["resolved_tied"]
    assert (0, 1) in pairs["continuous_strict"]       # margin -1.0 beats -2.0 at frame 100
    assert len(pairs["continuous_strict"]) == 3 * 15 + 2 + 1


def test_build_preferences_reports_both_denominators(tool):
    branches = {}
    for action in range(tool.ACTIONS):
        if action < 2:
            branches[action] = make_branch(100, -1.0, hit=True)
        elif action < 4:
            branches[action] = make_branch(120, -0.5, hit=True)
        else:
            branches[action] = make_branch(216, 5.0, hit=False)
    record = {"index": 0, "root": 9000, "frame": 40, "branches": [
        {key: value for key, value in branches[action].items()} for action in range(18)],
        "aggregate": {"survivors": 14, "distinct_hit_frames": 2}}
    counts = tool.build_preferences([record])
    view18 = counts["totals"]["18"]
    view17 = counts["totals"]["17"]
    assert view18["pairs"] == 153 and view17["pairs"] == 136
    assert view18["resolved"] == 6                      # C(4, 2) resolved hit pairs
    assert view18["censored"] == 153 - 6
    assert view18["strict"] + view18["tied"] == view18["resolved"]
    assert view18["censored_fraction"] == pytest.approx((153 - 6) / 153)
    assert view18["clear_fraction"] == pytest.approx(view18["strict"] / 6)
    assert view17["resolved"] == 6                     # the 0/9 merge removes no resolved pair
    assert counts["information_sufficient"] in (True, False)
    assert counts["information_threshold"] == 0.5


def test_accept_filter_is_consequence_typed(tool):
    assert tool.MIN_SURVIVORS == 2 and tool.MAX_SURVIVORS == 16
    tie = [100] * 3
    assert tool.classify_candidate([100, 101] + [None] * 16, 16) == tool.REASON_ACCEPT
    assert tool.classify_candidate([100, 101] + [None] * 16, 2) == tool.REASON_ACCEPT
    assert tool.classify_candidate([100] * 18, 0) == tool.REASON_ALL_DIE
    assert tool.classify_candidate([100] + [None] * 17, 1) == tool.REASON_ALL_DIE
    assert tool.classify_candidate([None] * 18, 18) == tool.REASON_ALL_SURVIVE
    assert tool.classify_candidate([None] * 17 + [100], 17) == tool.REASON_ALL_SURVIVE
    assert tool.classify_candidate(tie + [100] * 15, 0) == tool.REASON_ALL_DIE
    assert tool.classify_candidate([110] * 14 + [None] * 4, 4) == tool.REASON_SINGLE_FRAME
    assert tool.classify_candidate([110] * 13 + [120] + [None] * 4,
                                   4) == tool.REASON_ACCEPT


def test_tie_group_gradient_is_measurable(tool):
    # six actions share the best consequence; only the clearance margin separates them
    branches = {}
    for action in range(tool.ACTIONS):
        if action < 6:
            branches[action] = make_branch(216, 1.0 + 0.5 * action, hit=False)
        else:
            branches[action] = make_branch(180, -2.0, hit=True)
    metrics = tool.point_metrics(branches, tuple(range(tool.ACTIONS)))
    assert metrics["best_set_size"] == 6                # the discrete key ties all six
    assert metrics["distinguishable_in_best_set"] == 6  # the margin separates all six
    assert metrics["distinct_continuous_values"] == 7
    # and a genuinely identical group stays indistinguishable
    flat = {action: make_branch(216, 2.0, hit=False) for action in range(tool.ACTIONS)}
    flat_metrics = tool.point_metrics(flat, tuple(range(tool.ACTIONS)))
    assert flat_metrics["best_set_size"] == 18
    assert flat_metrics["distinguishable_in_best_set"] == 1


def test_bootstrap_interval_and_exact_sign_test(tool):
    wins = [1] * 8 + [0] * 4
    interval = tool.bootstrap_ci(wins, resamples=20000)
    assert interval["mean"] == pytest.approx(8 / 12)
    assert interval["ci95_low"] > 0.0
    assert interval["n"] == 12
    zeros = tool.bootstrap_ci([0] * 12, resamples=2000)
    assert zeros["ci95_low"] == 0.0 and zeros["ci95_high"] == 0.0
    assert tool.exact_sign_test(8, 0)["p_two_sided"] == pytest.approx(2 / 2 ** 8)
    assert tool.exact_sign_test(0, 0)["p_two_sided"] == 1.0
    assert tool.exact_sign_test(6, 6)["p_two_sided"] == 1.0


def test_paired_family_counts_wins_losses_ties(tool):
    def cell(successes):
        rows = [{"seed": 9100 + i, "success": bool(value), "frames": 216, "decisions": 108}
                for i, value in enumerate(successes)]
        return {"rows": rows}

    paired = tool.paired_family(cell([1, 1, 0, 0]), cell([1, 0, 0, 0]))
    assert paired["roots"] == 4
    assert (paired["wins"], paired["losses"], paired["ties"]) == (1, 0, 3)
    assert paired["sum_success_diff"] == 1
    assert paired["direction"] == "stable_positive"


def test_frozen_selection_rule_matches_the_code_constants(tool):
    config = json.loads(CONFIG.read_text(encoding="utf-8"))
    assert config["schema"] == "v900.consequence_points/2"
    assert config["batch"] == tool.BATCH == "V900-03/b2"
    assert tuple(config["roots"]["pool"]) == tool.POINT_ROOTS
    assert not set(config["roots"]["pool"]) & set(config["roots"]["eval_panel"])
    assert config["accept_filter"]["min_survivors"] == tool.MIN_SURVIVORS
    assert config["accept_filter"]["max_survivors"] == tool.MAX_SURVIVORS
    assert config["accept_filter"]["min_distinct_hit_frames"] == tool.MIN_DISTINCT_HIT_FRAMES
    assert config["selection"]["target_points"] == tool.TARGET_POINTS == 24
    assert config["selection"]["separation_frames"] == tool.POINT_SEPARATION
    assert config["prefilter"]["margin_px"] == tool.PREFILTER_MARGIN_PX
    assert config["candidate_filter"]["candidate_stride"] == tool.CANDIDATE_STRIDE
    payload, digest, record = tool.load_points_config(reproduce=True)
    assert record["matches_constants"], record["checks"]
    assert len(digest) == 64
    assert payload["information_gate"]["threshold"] == tool.INFORMATION_STOP_THRESHOLD


def test_candidate_priority_prefers_the_calibrated_death_band(tool):
    def candidate(distance, frame=64):
        return {"death_distance": distance, "frame": frame}

    band = tool.candidate_priority(candidate(30))
    far = tool.candidate_priority(candidate(120))
    near = tool.candidate_priority(candidate(12))
    assert band < far and band < near
    assert tool.candidate_priority(candidate(24)) < tool.candidate_priority(candidate(47))
    assert tool.DEATH_BAND == (16, 48)


def test_trajectory_priors_are_state_only(tool, arena_api):
    _Arena, _Task, _Event = arena_api
    budget = tool.Budget(limit=100000)
    trajectory = tool.continuation_trajectory(budget, 9000)
    assert trajectory["root"] == 9000
    assert trajectory["decisions"] == len(trajectory["rows"]) > 0
    assert len(trajectory["suffix_margin"]) == len(trajectory["rows"])
    # the suffix minimum is monotone non-increasing in the frame index
    margins = trajectory["suffix_margin"]
    assert all(margins[index] <= margins[index + 1] + 1e-9
               for index in range(len(margins) - 1))
    assert trajectory["death_frame"] >= trajectory["rows"][-1]["frame"]
    assert budget.used == len(trajectory["rows"])


def test_budget_guard_trips(tool):
    budget = tool.Budget(limit=2, episode_cap=10)
    budget.start_episode()
    budget.spend()
    budget.spend()
    with pytest.raises(tool.BudgetExceeded):
        budget.spend()
    assert budget.exhausted
    budget.end_episode()
    budget2 = tool.Budget(limit=100, episode_cap=2)
    budget2.start_episode()
    with pytest.raises(tool.BudgetExceeded):
        for _ in range(5):
            budget2.spend()
    assert budget2.exhausted is True


def test_conclusion_verdicts_change_with_gate(tool):
    def gate(train_pass, holdout_pass):
        per_init = {}
        for init in ("0", "1", "2"):
            per_init[init] = {}
            for family, passing in (("train", train_pass), ("holdout", holdout_pass)):
                per_init[init][family] = {
                    "mean_success_diff": 1.0 if init in passing else -1.0,
                    "bootstrap": {"lower_bound_gt_zero": init in passing,
                                  "ci95_low": 0.083 if init in passing else -0.583,
                                  "ci95_high": 0.5 if init in passing else -0.083},
                }
        both = sorted(set(train_pass) & set(holdout_pass))
        return {"per_init": per_init,
                "inits_passing_both_families": both,
                "inits_passing_train": sorted(train_pass),
                "inits_passing_holdout": sorted(holdout_pass)}

    def cells(successes):
        return {init: {family: {"successes": successes, "dominant_action": 6}
                       for family in ("train", "holdout")}
                for init in ("0", "1", "2")}

    counts = {"information_sufficient": True,
              "totals": {"18": {"pairs": 4131, "resolved": 2002, "strict": 1406,
                                "censored": 2129, "censored_fraction": 0.515,
                                "clear_fraction": 0.702},
                         "17": {"pairs": 3672, "resolved": 1734, "strict": 1253,
                                "censored": 1938, "censored_fraction": 0.528,
                                "clear_fraction": 0.723}},
              "clear_fraction18": 0.702, "clear_fraction17": 0.723,
              "survival_clear_fraction18": 0.832, "per_point": []}
    references = {"geometry_no_goal": {"measured": {"train": 4, "holdout": 2}},
                  "a_arm": {"measured": {"success": {"train": {"0": 0, "1": 1, "2": 0},
                                                     "holdout": {"0": 0, "1": 0, "2": 0}}}}}
    truncation = {"truncation_fraction": 0.1}
    fit = {"per_init": {"0": {"after": {"pairwise_accuracy": 1.0},
                              "fit_metrics_17": {"top1_set": 0.9,
                                                 "mean_best_set_size": 5.7,
                                                 "mean_distinguishable_in_best_set": 4.2}}}}
    screening = {"stop_reason": "target_reached"}
    frames = {"consequence": {"train": 52.0, "holdout": 61.0},
              "geometry_no_goal": {"train": 122.4, "holdout": 118.8}}
    sufficient = tool.build_conclusion(
        {"17": gate({"0", "1"}, {"0", "1"})}, cells(8), references, counts, "17", 12, True,
        truncation, fit, screening, 27, frames)
    assert sufficient["verdict"] == "consequence_labels_sufficient"
    assert "2/3" in sufficient["one_sentence"]
    partial = tool.build_conclusion(
        {"17": gate({"0", "1"}, {"0"})}, cells(8), references, counts, "17", 12, True,
        truncation, fit, screening, 27, frames)
    assert partial["verdict"] == "consequence_labels_partial_holdout"
    myopic = tool.build_conclusion(
        {"17": gate(set(), set())}, cells(0), references, counts, "17", 12, True,
        truncation, fit, screening, 27, frames)
    assert myopic["verdict"] == "consequence_labels_myopic"
    assert myopic["observed_verdict"] == "consequence_labels_myopic"
    assert "不可组合" in myopic["one_sentence"]
    info = dict(counts, information_sufficient=False)
    info["totals"] = {view: dict(values, clear_fraction=0.46)
                      for view, values in counts["totals"].items()}
    weak_info = tool.build_conclusion(
        {"17": gate(set(), set())}, cells(0), references, info, "17", 12, True,
        {"truncation_fraction": 0.7}, fit, screening, 27, frames)
    assert weak_info["verdict"] == "insufficient_information"
    assert weak_info["observed_verdict"] == "insufficient_information"


def test_quick_cli_writes_complete_machine_readable_json(tmp_path):
    out = tmp_path / "quick.json"
    completed = subprocess.run(
        [sys.executable, "-B", str(TOOL), "--out", str(out), "--quick", "--quiet"],
        cwd=REPO, env={**os.environ, "PYTHONPATH": str(REPO)},
        capture_output=True, text=True, timeout=900, check=False)
    assert completed.returncode == 0, completed.stderr[-4000:]
    payload = json.loads(out.read_text(encoding="utf-8"))
    for key in ("schema", "batch", "host", "design", "frozen_rule", "continuation",
                "encoder_parity", "screening", "points", "branches", "equivalence",
                "labels", "tie_gradient", "fit", "closed_loop", "references", "gate",
                "budget", "conclusion", "completed"):
        assert key in payload, key
    assert payload["schema"] == "v900.consequence_arena/2"
    assert payload["batch"] == "V900-03/b2"
    assert payload["scope"] == "quick"
    assert payload["completed"] is True
    assert payload["stopped_at"] is None
    assert payload["encoder_parity"]["max_abs_diff"] == 0.0
    assert payload["equivalence"]["checks_total"] == len(payload["points"])
    assert payload["equivalence"]["checks_passed"] == payload["equivalence"]["checks_total"]
    assert payload["equivalence"]["all_passed"] is True
    assert payload["equivalence"]["action0_action9_all_identical"] is True
    assert payload["budget"]["phases_sum_matches_decisions"] is True
    assert payload["budget"]["engine_episodes"] == 0
    assert payload["budget"]["decisions_used"] <= 60000
    assert payload["budget"]["updates_total"] > 0
    assert payload["budget"]["guard_exhausted"] is False
    assert payload["screening"]["points"] == len(payload["points"])
    assert payload["screening"]["stop_reason"] in ("target_reached", "screening_cap",
                                                   "pool_exhausted")
    reasons = payload["screening"]["rejections"]
    for reason in ("continuation_comfortable", "immediate_death", "probe_actions_survive",
                   "all_die_saturated", "all_survive_saturated", "single_hit_frame",
                   "separation", "root_point_cap", "root_attempts"):
        assert reason in reasons, reason
    assert payload["branches"]["branches_total"] == len(payload["points"]) * 19
    labels = payload["labels"]
    assert labels["view_18"]["pairs"] == len(payload["points"]) * 153
    assert labels["view_17"]["pairs"] == len(payload["points"]) * 136
    assert labels["view_18"]["resolved"] + labels["view_18"]["censored"] == \
        labels["view_18"]["pairs"]
    assert labels["view_18"]["strict"] + labels["view_18"]["tied"] == \
        labels["view_18"]["resolved"]
    assert 0.0 <= labels["view_18"]["clear_fraction"] <= 1.0
    assert 0.0 <= labels["view_18"]["censored_fraction"] <= 1.0
    assert 0.0 <= labels["view_18"]["survival_clear_fraction"] <= 1.0
    for record in payload["branches"]["per_point"]:
        aggregate = record["aggregate"]
        assert 2 <= aggregate["survivors"] <= 16
        assert aggregate["distinct_hit_frames"] >= 2
        assert aggregate["distinguishable_in_best_set"] <= aggregate["best_set_size"]
    assert len(payload["branches"]["tables"]) == len(payload["points"])
    for table in payload["branches"]["tables"]:
        assert len(table["branches"]) == 18
        for branch in table["branches"]:
            assert branch["censored"] == (branch["first_hit_frame"] is None)
            assert branch["consequence_frame"] == (branch["first_hit_frame"] or 216)
            assert math.isfinite(branch["clearance_margin"])
    gradient = payload["tie_gradient"]
    assert gradient["view_17"]["before_distinguishable"] == 1.0
    assert gradient["view_17"]["after_distinguishable"] >= 1.0
    assert gradient["view_17"]["mean_tie_group_size"] >= 1.0
    for init in payload["gate"]["views"]["17"]["per_init"]:
        for family in ("train", "holdout"):
            entry = payload["gate"]["views"]["17"]["per_init"][init][family]
            assert entry["bootstrap"]["resamples"] >= 2000
            assert 0.0 <= entry["sign_test"]["p_two_sided"] <= 1.0
            assert len(entry["per_root"]) == len(payload["design"]["eval_roots"])
    assert payload["conclusion"]["one_sentence"]
    assert len(payload["conclusion"]["one_sentence"]) > 20
    text = out.read_text(encoding="utf-8")
    assert "NaN" not in text and "Infinity" not in text
