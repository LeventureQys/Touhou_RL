"""Tests for the V900-03/b4 point-count scaling arena (``tools/rl/v900_scaling_arena.py``).

Everything runs offline in the original in-repo training arena: no real TH08 engine, no game
asset, no network.  The end-to-end case uses ``--quick`` (4 points, reduced panel) so the suite
stays fast; the production tiers 27/54/108 are exercised by the acceptance command.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "rl" / "v900_scaling_arena.py"
B2_TOOL = REPO / "tools" / "rl" / "v900_consequence_arena.py"
B2_RESULT = REPO / ".tmp_v900_V900-03_b2" / "consequence_arena.json"


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tool():
    return load_module(TOOL, "v900_scaling_arena_under_test")


@pytest.fixture(scope="module")
def b2():
    return load_module(B2_TOOL, "v900_consequence_arena_b2_for_scaling")


def test_reuses_the_frozen_b2_protocol_instead_of_reimplementing_it(tool, b2):
    assert tool.B2_TOOL == B2_TOOL and tool.B2_RESULT == B2_RESULT
    for name in ("Budget", "encode", "continuation_trajectory", "enumerate_branches",
                 "evaluate_candidate", "evaluate_point", "build_preferences", "fit_pairs",
                 "fit_view_metrics", "evaluate_model", "settle_arm"):
        assert callable(getattr(b2, name)), name
    assert tool.SCHEMA == "v900.scaling_arena/1"
    assert tool.TIERS == (27, 54, 108)
    assert tool.EVAL_ROOTS == tuple(range(9100, 9112))
    assert tool.POINT_ROOTS == tuple(range(9000, 9032))
    assert tool.DECISION_LIMIT == 220000
    assert tool.RESAMPLES >= 20000, "the preregistration asks for >= 20,000 resamples"
    assert (tool.POINTS_PER_ROOT, tool.ATTEMPTS_PER_ROOT) == (12, 24)


def test_preregistration_is_frozen_and_still_names_both_hypotheses(tool):
    frozen = tool.PREREGISTRATION
    assert frozen["frozen_before_evaluation"] is True
    assert set(frozen["hypotheses"]) == {"H_horizon", "H_coverage"}
    assert frozen["predictions"]["success_monotone_increasing_iff_H_coverage"] is True
    assert frozen["predictions"]["nearest_neighbour_distance_decreasing_in_both_cases"] is True
    assert frozen["predictions"]["discriminator"] == \
        "success curve over N; the distance alone cannot separate"


def test_nn_stats_is_a_true_nearest_neighbour_metric(tool):
    reference = np.zeros((3, 74), dtype=np.float32)
    reference[1, 0] = 3.0
    reference[2, 0] = 10.0
    query = np.zeros((4, 74), dtype=np.float32)
    query[0, 0] = 2.0                                   # nearest is row 1 -> distance 1
    query[1, 0] = 9.0                                   # nearest is row 2 -> distance 1
    query[2, 0] = 6.5                                   # nearest is row 2 -> distance 3.5
    query[3, 0] = 0.5                                   # nearest is row 0 -> distance 0.5
    stats = tool.nn_stats(query, reference)
    assert stats["reference_points"] == 3 and stats["query_states"] == 4
    assert stats["max"] == pytest.approx(3.5)
    assert stats["median"] == pytest.approx(np.median([1.0, 1.0, 3.5, 0.5]))
    assert stats["p90"] == pytest.approx(np.percentile([1.0, 1.0, 3.5, 0.5], 90))
    two_dim = np.zeros((5, 74), dtype=np.float32)
    two_dim[:, 0] = 3.0                                 # 74-dim L2 is not divided by sqrt(74)
    two_dim[:3, 0] = 6.0
    assert tool.nn_stats(two_dim, reference)["median"] == pytest.approx(3.0)


def test_screen_growth_does_nothing_when_the_target_is_already_met(tool, b2):
    points = [{"root": 9000, "frame": 32}, {"root": 9000, "frame": 96}]
    budget = b2.Budget(limit=1000)
    result = tool.screen_growth(b2, budget, {}, list(points), 2, root_order=(9000,), cap=1000)
    assert result["stop_reason"] == "target_reached"
    assert result["decisions"] == 0 and result["added"] == 0
    assert budget.used == 0
    assert result["caps"] == {"points_per_root": 12, "attempts_per_root": 24,
                              "separation_frames": 16}


def test_point_from_candidate_carries_what_evaluate_point_needs(tool):
    snapshot = {"state": {"position": [1, 2], "projectiles": np.zeros((1, 6), np.int32)}}
    state = np.arange(74, dtype=np.float32)
    candidate = {"root": 9000, "frame": 80, "active": 22, "gap8": 18.75,
                 "gap8_finite": True, "suffix_margin": -4.82, "death_distance": 30,
                 "action": 0, "position": [1430, 1902], "snapshot": snapshot, "state": state}
    point = tool.point_from_candidate(candidate, {0: {"label": "zero"}})
    for key in ("root", "frame", "active", "gap8", "gap8_finite", "suffix_margin",
                "death_distance", "position", "action", "snapshot", "state", "branches"):
        assert key in point, key
    assert point["branches"] == {0: {"label": "zero"}}
    assert point["state"] is state


def test_quick_run_writes_incremental_tier_files(tool, tmp_path, capsys):
    out = tmp_path / "scaling_arena.json"
    assert tool.main(["--quick", "--out", str(out)]) == 0
    capsys.readouterr()
    assert out.exists()
    tier_path = tmp_path / "scaling_N4.json"
    assert tier_path.exists(), "each tier must land in its own scaling_N{N}.json"
    payload = json.loads(out.read_text(encoding="utf-8"))
    tier = json.loads(tier_path.read_text(encoding="utf-8"))
    assert payload["schema"] == tool.SCHEMA
    assert payload["production_protocol"] is False
    assert payload["budget"]["phases_sum_matches_decisions"] is True
    assert payload["budget"]["real_engine_episodes"] == 0
    assert payload["budget"]["decisions_used"] <= payload["budget"]["limit_decisions"]
    assert payload["equivalence"]["zero_intervention"]["all_passed"] is True
    assert payload["equivalence"]["zero_intervention"]["points"] == tier["actual"]
    assert tier["status"] == "evaluated" and tier["requested"] == 4
    # 3 inits x train/holdout x 2 views, exactly as the work order asks
    for view in ("17", "18"):
        for family in ("train", "holdout"):
            assert sorted(tier["successes"][view][family]) == ["0", "1", "2"]
    assert tier["labels"]["17"]["pairs_total"] > 0
    assert "strict_preference_fraction" in tier["labels"]["17"]
    assert "mean_best_set_size" in tier["labels"]["17"]
    assert tier["gate"]["bootstrap_resamples"] == 500
    assert isinstance(tier["gate"]["passed"], bool)
    assert tier["distance"]["median"] > 0 and tier["distance"]["query_states"] > 0
    assert payload["preregistration"] == tool.PREREGISTRATION
    assert payload["verdict"]["prediction_against_preregistration"] in (
        "H_coverage", "H_horizon", "neither_prediction_cleanly")


def test_quick_run_is_deterministic_and_reproducible(tool, tmp_path, capsys):
    first, second = tmp_path / "a.json", tmp_path / "b.json"
    assert tool.main(["--quick", "--out", str(first)]) == 0
    assert tool.main(["--quick", "--out", str(second)]) == 0
    capsys.readouterr()
    left = json.loads(first.read_text(encoding="utf-8"))
    right = json.loads(second.read_text(encoding="utf-8"))
    assert left["tiers"]["4"]["successes"] == right["tiers"]["4"]["successes"]
    assert left["tiers"]["4"]["distance"] == right["tiers"]["4"]["distance"]
    for view in ("17", "18"):
        for init in ("0", "1", "2"):
            assert left["tiers"]["4"]["fit"][view]["per_init"][init]["weights_sha256"] == \
                right["tiers"]["4"]["fit"][view]["per_init"][init]["weights_sha256"]


def test_encoder_parity_is_the_frozen_contract(tool, b2):
    smoke = load_module(REPO / "tools" / "rl" / "v900_state_smoke.py", "smoke_for_scaling")
    assert b2.FEATURES == smoke.FEATURES == 74
    arena = tool.Arena(pixels=False)
    arena.reset(9000, tool.Task(tool.TASK, tool.DIFFICULTY, "train"))
    checked = 0
    while not arena.done and checked < 8:
        mine = b2.encode(arena)
        theirs = np.asarray(smoke.encode(arena), dtype=np.float32)
        assert mine.shape == (74,)
        assert float(np.max(np.abs(mine - theirs))) == 0.0
        assert np.array_equal(mine, theirs)
        arena.step(int(tool.geometry_action(arena)))
        checked += 1
    assert checked >= 5


def test_scaling_verdict_logic_matches_the_preregistration(tool):
    source = TOOL.read_text(encoding="utf-8")
    assert '"H_coverage"' in source and '"H_horizon"' in source
    assert '"neither_prediction_cleanly"' in source
    assert "if monotone and strict_rise and distance_falls" in source
    assert "if flat and distance_falls" in source
