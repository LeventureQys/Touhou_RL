"""Tests for the V900-04 b6 family-matched runner (offline in-repo arena only)."""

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


family = _load("v900_family_matched_under_test", REPO / "tools/rl/v900_family_matched.py")
dagger, curriculum, smoke = family.DAGGER, family.CURRICULUM, family.SMOKE
CONFIG = json.loads((REPO / "configs/v900/v900_04b6_family_matched.json").read_text(encoding="utf-8"))


def test_frozen_config_matches_the_tool():
    assert family.CONFIG_FREEZE["matches"] is True
    assert family.CONFIG_FREEZE["config_path"] == "configs/v900/v900_04b6_family_matched.json"
    assert family.ARM_ORDER == ("train_only", "family_matched", "holdout_only", "family_matched_wide")
    assert family.PRIORITY_ARMS == ("train_only", "family_matched")
    assert family.ARM_SPEC == {"train_only": ("train", (256, 256), 2400), "family_matched": ("matched", (256, 256), 2400),
                              "holdout_only": ("holdout", (256, 256), 2400), "family_matched_wide": ("matched", (512, 512), 2400)}
    assert family.POOL_DRIVER == {"train": "train_only", "matched": "family_matched", "holdout": "holdout_only"}
    assert family.POOL_FAMILIES == {"train": ("train",), "matched": ("train", "holdout"), "holdout": ("holdout",)}
    assert family.POOL_DRIVER["matched"] == "family_matched" == CONFIG["pool_sharing"]["matched"]["driver"]
    assert family.TASK == "lure" and family.DIFFICULTY == 1 and family.FAMILIES == ("train", "holdout")
    assert family.INITS == (0, 1, 2)
    assert family.TOTAL_DECISIONS == 120000 == CONFIG["budget"]["limit_decisions"]
    assert family.CPU_MINUTES == 90 and CONFIG["budget"]["real_engine_episodes"] == 0


def test_recipe_is_the_frozen_b3_one():
    assert family.FEATURES == dagger.FEATURES == 74 == CONFIG["learner"]["features"]
    assert family.FIT_LR == dagger.FIT_LR == 0.003 and family.FIT_BATCH == 128
    assert family.DAGGER_ROUNDS == 3 == CONFIG["learner"]["dagger_rounds"]
    assert family.ROLLOUT_ROOTS == 6 and CONFIG["learner"]["rollout_roots_per_round"] == 6
    assert CONFIG["learner"]["updates_per_fit"] == 2400 and CONFIG["learner"]["optimizer"] == "Adam"
    assert CONFIG["teacher"]["lure"].endswith("(NoGoalView) -- 18 per-action clearance scores, argmax, no goal term")
    assert "geometry_action" in CONFIG["teacher"]["excluded"]


def test_training_roots_are_disjoint_from_each_other_and_from_the_panel():
    assert family.TRAIN_ROOTS == tuple(range(9000, 9016))
    assert family.HOLDOUT_ROOTS == tuple(range(9032, 9100)) and len(family.HOLDOUT_ROOTS) == 68
    assert family.EVAL_ROOTS == tuple(range(9100, 9112)) == dagger.EVAL_ROOTS
    assert not set(family.TRAIN_ROOTS) & set(family.HOLDOUT_ROOTS)
    assert not set(family.EVAL_ROOTS) & (set(family.TRAIN_ROOTS) | set(family.HOLDOUT_ROOTS))
    assert 9100 not in family.HOLDOUT_ROOTS and 9111 not in family.TRAIN_ROOTS
    assert min(family.HOLDOUT_ROOTS) > max(family.TRAIN_ROOTS)


def test_expected_references_are_the_lure_ones_from_the_prior_batches():
    assert family.REFERENCES == CONFIG["expected_references"]
    lure = family.REFERENCES["lure"]
    assert lure["geometry_no_goal"] == {"train": 12, "holdout": 12}
    assert lure["geometry_full"] == {"train": 10, "holdout": 11}
    assert lure["best_constant"] == lure["constant_0"] == lure["random"] == {"train": 0, "holdout": 0}
    assert family.PREREG["P1_out_of_distribution"]["threshold"] == 8.0
    assert family.PREREG["P2_other_obstacle"]["threshold"] == 3.0
    assert "unpassable by construction" in family.PREREG["dual_strict_gate"]["vs_geometry_no_goal"]


def test_optional_init_plan_is_declared_and_within_the_budget():
    assert family.OPTIONAL_INITS == {"holdout_only": (0, 1), "bc_only": (0, 1)}
    assert set(family.OPTIONAL_INITS["holdout_only"]) <= set(family.INITS)
    assert family.BC_SPEC["dagger_rounds"] == 0 and family.BC_HIDDEN == (256, 256)


def test_frozen_b3_reproduction_table_matches_the_artifacts():
    for init, expected in family.FROZEN["per_init"].items():
        artifact = json.loads((REPO / family.FROZEN["path"].format(init=init)).read_text(encoding="utf-8"))
        rounds = artifact["rounds"]
        assert [int(row["rows"]) for row in rounds] == expected["rows"], init
        assert [row["fit"]["weights_sha256"] for row in rounds] == expected["digests"], init
        assert {family_: int(cell["successes"]) for family_, cell in artifact["cells"].items()} == expected["successes"], init
        assert artifact["variant"] == family.FROZEN["arm"] == "baseline_argmax"


def test_promoted_fit_is_bit_identical_to_the_smoke_optimiser():
    generator = torch.Generator().manual_seed(9002)
    inputs = torch.randn(96, dagger.FEATURES, generator=generator)
    labels = torch.randint(0, dagger.ACTIONS, (96,), generator=generator)
    reference, _ = smoke.fit(inputs, labels, seed=0, updates=40)
    model, record = family.fit(inputs, labels, hidden=(64, 64), seed=0, updates=40)
    assert record["parameters"] == 10130 and record["rows"] == 96 and record["updates"] == 40
    for (name, left), right in zip(reference.state_dict().items(), model.state_dict().values()):
        assert name and torch.equal(left, right), name
    wide, wide_record = family.fit(inputs, labels, hidden=(512, 512), seed=0, updates=1)
    assert wide_record["parameters"] == 310290 and wide is not None


def test_encoder_is_elementwise_equal_to_the_smoke_reference():
    assert smoke is not None, family.SMOKE_ERROR
    arena = dagger.Arena(pixels=False)
    arena.reset(9000, dagger.Task("lure", 1, "train"))
    for _ in range(12):
        state, reference = dagger.encode_current(arena), smoke.encode(arena)
        assert state.shape == reference.shape == (74,)
        assert np.array_equal(state, reference)
        arena.step(int(family.teacher_action(arena)))


def test_teacher_is_the_goal_free_clearance_argmax():
    arena = dagger.Arena(pixels=False)
    arena.reset(9000, dagger.Task("lure", 1, "train"))
    expected = int(np.argmax(dagger.safety_scores(arena.position, arena.projectiles) * 4))
    assert family.teacher_action(arena) == expected
    view = dagger.NoGoalView(arena)
    for attribute in ("goal", "frame", "duration"):
        assert not hasattr(view, attribute)


def test_view17_merges_action_nine_into_zero_and_floors_are_monotone():
    cell = {"action_histogram": [3, 0, 0, 0, 0, 0, 0, 0, 0, 5] + [0] * 8}
    view = family.view17(cell)
    assert view["dominant_action_17"] == 0 and view["zero_nine_share_18"] == 1.0
    assert family.floors(family.EVAL_ROOTS) == 2 * 12 * family.CAP
    assert family.floors(family.EVAL_ROOTS, "matched", 3) == 3 * 6 * 2 * family.CAP


def test_nn_median_matches_the_brute_force_definition():
    generator = np.random.default_rng(9002)
    reference = generator.normal(size=(40, 74)).astype(np.float32)
    query = generator.normal(size=(7, 74)).astype(np.float32)
    brute = [float(np.sqrt(((row[None, :] - reference) ** 2).sum(axis=1).min())) for row in query]
    assert abs(family.nn_median(query, reference) - float(np.median(brute))) < 1e-5
    assert family.nn_median(reference, reference) == 0.0
    assert family.coverage({"train": np.zeros((0, 74), np.float32), "holdout": np.zeros((0, 74), np.float32)},
                           {}) == {"status": "no_query_states"}


def test_quick_pipeline_lands_arms_and_books_one_ledger(tmp_path):
    ledger, first = tmp_path / "ledger.json", tmp_path / "a.json"
    rc = family.main(["--quick", "--quiet", "--out", str(first), "--ledger", str(ledger),
                      "--max-decisions", "120000", "--carried-decisions", "600", "--stage", "test"])
    assert rc == 0
    data = json.loads(first.read_text(encoding="utf-8"))
    hard, budget = data["hard_conditions"], data["budget"]
    assert hard["config_freeze_matches"] is True
    assert hard["encoder_elementwise_equal"] is True and hard["encoder_max_abs_diff"] == 0.0
    assert hard["encoder_states_checked"] > 0
    assert hard["zero_intervention_equivalence"] is True
    assert hard["phases_decisions_sum_equals_used"] is True and hard["budget_reports_phase_sum_ok"] is True
    assert hard["cumulative_decisions_within_limit"] is True
    assert hard["training_roots_disjoint_from_panel"] is True and hard["panel_roots_never_trained"] is True
    assert hard["train_and_holdout_roots_disjoint"] is True and hard["real_engine_episodes"] == 0
    assert budget["carried_decisions"] == 600 and budget["decisions_used"] > 0
    assert budget["cumulative_decisions"] == 600 + budget["decisions_used"]
    assert sum(budget["by_phase"].values()) == budget["decisions_used"]
    assert data["run"]["inits"] == [0] and set(data["table"]) == set(family.PRIORITY_ARMS)
    assert (tmp_path / "train_only.json").exists() and (tmp_path / "family_matched.json").exists()
    for arm in family.PRIORITY_ARMS:
        cell = data["arms"][arm]["cells"]["0"]
        assert cell["status"] == "ok" and set(cell["successes"]) == {"train", "holdout"}
        assert cell["parameters"] == 89618 and cell["fit_rounds"] == 2
        assert cell["updates_total"] == 2 * 20 and cell["updates_per_fit"] == 2400
        assert cell["driver"] is True  # both priority arms drive their own pool's DAgger chain
        assert cell["fit"]["weights_sha256_chain"] and cell["model_digest"]
        assert set(cell["mean_frames"]) == {"train", "holdout"} and set(cell["median_frames"]) == {"train", "holdout"}
        assert cell["strict_gate"]["passes_both_families"] in (True, False)
        assert cell["strict_gate_vs_same_family_bc_only"].get("status") != "no_reference"
        assert set(cell["strict_gate_vs_same_family_bc_only"]) >= {"train", "holdout", "passes_both_families"}
    matched = data["arms"]["family_matched"]["cells"]["0"]
    assert matched["strict_gate_vs_train_only"].get("status") != "no_reference"
    assert set(matched["strict_gate_vs_train_only"]) >= {"train", "holdout", "passes_both_families"}
    assert data["arms"]["train_only"]["cells"]["0"]["strict_gate_vs_train_only"]["status"] == "self_reference"
    assert matched["pool_rows"][0] > data["arms"]["train_only"]["cells"]["0"]["pool_rows"][0]
    assert matched["pool_families"] == ["train", "holdout"]
    assert set(data["bc_only"]) == {"matched", "train"} and data["bc_only"]["matched"]["0"]["cells"]
    assert data["coverage"]["transfer_multiplier_before"] and data["coverage"]["holdout_to_family_matched_pool"]
    assert set(data["bullet_density"]) == {"train", "holdout"}
    assert data["b3_reproduction"]["comparable"] is False and data["b3_reproduction"]["reproduced"] is False
    assert family.MERGE == 9 and data["class_views"]["conclusion_uses"] == 17
    entries = json.loads(ledger.read_text(encoding="utf-8"))["entries"]
    assert [entry["stage"] for entry in entries] == ["test"]
    assert entries[0]["decisions"] == budget["decisions_used"]
    second = tmp_path / "a2.json"
    assert family.main(["--quick", "--quiet", "--out", str(second), "--ledger", str(ledger),
                        "--max-decisions", "120000", "--stage", "test2"]) == 0
    reloaded = json.loads(second.read_text(encoding="utf-8"))
    assert reloaded["budget"]["carried_decisions"] == budget["decisions_used"]
    assert [entry["stage"] for entry in json.loads(ledger.read_text(encoding="utf-8"))["entries"]] == ["test", "test2"]


def test_runner_touches_no_engine_network_or_foreign_paths():
    source = (REPO / "tools/rl/v900_family_matched.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib", "socket", "checkpoint", "th08.exe", "os.system"):
        assert token not in source, token
    assert "9100" in source and "9032" in source and "geometry_no_goal" in source
