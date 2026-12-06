"""Tests for the V900-04 b7 family-conditioned runner (offline in-repo arena only)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


family = _load("v900_family_cond_under_test", REPO / "tools/rl/v900_family_cond.py")
dagger, curriculum, smoke, b6 = family.DAGGER, family.CURRICULUM, family.SMOKE, family.B6
CONFIG = json.loads((REPO / "configs/v900/v900_04b7_family_cond.json").read_text(encoding="utf-8"))


def test_frozen_config_matches_the_tool():
    assert family.CONFIG_FREEZE["matches"] is True and all(family.CONFIG_FREEZE["checks"])
    assert family.CONFIG_FREEZE["config_path"] == "configs/v900/v900_04b7_family_cond.json"
    assert family.ARM_ORDER == ("matched_repro", "cond", "cond_wide", "single_best")
    assert family.PRIORITY_ARMS == ("matched_repro", "cond")
    assert family.ARM_SPEC == {"matched_repro": ("matched", 74, (256, 256), 2400), "cond": ("cond", 75, (256, 256), 2400),
                               "cond_wide": ("cond", 75, (512, 512), 2400), "single_best": ("train", 74, (256, 256), 2400)}
    assert family.POOL_DRIVER == {"matched": "matched_repro", "cond": "cond", "train": "single_best"}
    assert family.POOL_FAMILIES == {"matched": ("train", "holdout"), "cond": ("train", "holdout"), "train": ("train",)}
    assert family.POOL_FEATURES == {"matched": 74, "cond": 75, "train": 74}
    assert family.BC_POOL == {"matched": "matched", "cond": "matched", "train": "train"}
    assert family.TASK == "lure" and family.DIFFICULTY == 1 and family.FAMILIES == ("train", "holdout")
    assert family.INITS == (0, 1, 2)
    assert family.TOTAL_DECISIONS == 120000 == CONFIG["budget"]["limit_decisions"]
    assert family.CPU_MINUTES == 90 and CONFIG["budget"]["real_engine_episodes"] == 0


def test_the_bit_is_the_only_difference_between_the_control_and_the_conditional_arm():
    assert family.FAMILY_BIT == {"train": 0.0, "holdout": 1.0}
    spec = family.CONDITIONING
    assert int(spec["bit_index"]) == family.FEATURES_BASE == 74 and int(spec["features"]) == family.FEATURES_COND == 75
    assert {k: float(v) for k, v in spec["definition"].items()} == family.FAMILY_BIT
    assert "generated under the train family" in spec["training_rule"] and "generation rule of that episode" in spec["evaluation_rule"]
    assert "never be inferred" in spec["forbidden"] and "TH08 has no such bit" in spec["th08_note"]
    assert family.ARM_SPEC["cond"][1:] == (75, (256, 256), 2400) and family.ARM_SPEC["matched_repro"][1:] == (74, (256, 256), 2400)
    assert family.ARM_SPEC["cond"][0] == family.ARM_SPEC["cond_wide"][0] == "cond"  # shared snapshots


def test_recipe_is_the_frozen_b6_one():
    assert family.FEATURES_BASE == dagger.FEATURES == 74 and CONFIG["learner"]["features"] == 75
    assert family.FIT_LR == dagger.FIT_LR == 0.003 and family.FIT_BATCH == 128 == dagger.FIT_BATCH
    assert family.DAGGER_ROUNDS == 3 == CONFIG["learner"]["dagger_rounds"] and family.ROLLOUT_ROOTS == 6
    assert CONFIG["learner"]["updates_per_fit"] == 2400 and CONFIG["learner"]["optimizer"] == "Adam"
    assert family.BC_HIDDEN == (256, 256) and family.BC_UPDATES == 2400 and family.BC_SPEC["dagger_rounds"] == 0
    assert CONFIG["teacher"]["lure"].endswith("(NoGoalView) -- 18 per-action clearance scores, argmax, no goal term")
    assert "unpassable by construction" in CONFIG["teacher"]["ceiling"]
    assert family.CLASS_VIEWS["conclusion_uses"] == 17 and family.CLASS_VIEWS["merged_action"] == 9


def test_training_roots_are_disjoint_from_each_other_and_from_the_panel():
    assert family.TRAIN_ROOTS == tuple(range(9000, 9016))
    assert family.HOLDOUT_ROOTS == tuple(range(9032, 9100)) and len(family.HOLDOUT_ROOTS) == 68
    assert family.EVAL_ROOTS == tuple(range(9100, 9112)) == dagger.EVAL_ROOTS == tuple(range(CONFIG["panel"]["eval_roots"][0],
                                                                                           CONFIG["panel"]["eval_roots"][1] + 1))
    assert not set(family.TRAIN_ROOTS) & set(family.HOLDOUT_ROOTS)
    assert not set(family.EVAL_ROOTS) & (set(family.TRAIN_ROOTS) | set(family.HOLDOUT_ROOTS))
    assert CONFIG["roots"]["forbidden_for_training"] == [9100, 9111]


def test_preregistration_is_frozen_before_evaluation():
    prereg = family.PREREG
    assert prereg["frozen_before_evaluation"] is True and prereg["not_reinterpreted_after_the_fact"] is True
    assert prereg["P1_conditioning_resolves"]["thresholds"] == {"train": 8.0, "holdout": 4.0}
    assert prereg["P2_conditioning_ineffective"]["threshold"] == 1.0
    assert "one model per family is required" in prereg["P2_conditioning_ineffective"]["reading"]
    assert prereg["targets"]["train_single_family"] == 9.333 and prereg["targets"]["holdout_single_family"] == 5.0
    assert "unpassable" in prereg["dual_strict_gate"]["vs_geometry_no_goal"]
    assert "learner-side" in prereg["dual_strict_gate"]["vs_same_family_bc_only"]
    assert "conditioning criterion" in prereg["dual_strict_gate"]["vs_matched_repro"]


def test_expected_references_are_the_lure_ones_from_the_prior_batches():
    assert family.REFERENCES == CONFIG["expected_references"] == b6.REFERENCES
    lure = family.REFERENCES["lure"]
    assert lure["geometry_no_goal"] == {"train": 12, "holdout": 12} and lure["geometry_full"] == {"train": 10, "holdout": 11}
    assert lure["best_constant"] == lure["constant_0"] == lure["random"] == {"train": 0, "holdout": 0}


def test_frozen_reproduction_tables_match_the_b6_artifact():
    for arm in ("matched_repro", "single_best"):
        spec = family.FROZEN[arm]
        artifact = json.loads((REPO / spec["path"]).read_text(encoding="utf-8"))
        for init, expected in spec["per_init"].items():
            cell = artifact["arms"][spec["arm"]]["cells"][init]
            assert [int(row) for row in cell["pool_rows"]] == expected["rows"], (arm, init)
            assert cell["fit"]["weights_sha256_chain"] == expected["digests"], (arm, init)
            assert {f: int(cell["successes"][f]) for f in ("train", "holdout")} == expected["successes"], (arm, init)
            assert int(cell["parameters"]) == (89618 if arm != "cond_wide" else 310290)


def test_control_targets_are_the_b6_levels():
    matched = family.FROZEN["matched_repro"]["per_init"]
    train = [matched[i]["successes"]["train"] for i in ("0", "1", "2")]
    holdout = [matched[i]["successes"]["holdout"] for i in ("0", "1", "2")]
    assert train == [7, 10, 6] and abs(np.mean(train) - 7.667) < 1e-3
    assert holdout == [5, 3, 3] and abs(np.mean(holdout) - 3.667) < 1e-3
    single = family.FROZEN["single_best"]["per_init"]
    assert [single[i]["successes"]["train"] for i in ("0", "1", "2")] == [10, 8, 10]
    assert [single[i]["successes"]["holdout"] for i in ("0", "1", "2")] == [0, 1, 0]
    assert b6.FROZEN["per_init"]["0"]["rows"] == family.FROZEN["single_best"]["per_init"]["0"]["rows"]


def test_matrix_appends_the_bit_per_family_block():
    generator = np.random.default_rng(9004)
    data = {"train": {"states": generator.normal(size=(3, 74)).astype(np.float32), "labels": np.arange(3)},
            "holdout": {"states": generator.normal(size=(2, 74)).astype(np.float32), "labels": np.arange(2) + 3}}
    states, labels = family.matrix("cond", data)
    assert states.shape == (5, 75) and labels.tolist() == [0, 1, 2, 3, 4]
    assert np.array_equal(states[:3, 74], np.zeros(3, np.float32)) and np.array_equal(states[3:, 74], np.ones(2, np.float32))
    assert np.array_equal(states[:3, :74], data["train"]["states"]) and np.array_equal(states[3:, :74], data["holdout"]["states"])
    assert family.matrix("matched", data)[0].shape == (5, 74) and family.matrix("train", {"train": data["train"]})[0].shape == (3, 74)


class _Recorder(nn.Module):
    """Records its input and returns a fixed logit bias, to observe what the policy feeds in."""

    def __init__(self):
        super().__init__()
        self.inputs = []

    def forward(self, x):
        self.inputs.append(np.asarray(x.detach().numpy(), dtype=np.float32).copy())
        out = torch.zeros((x.shape[0], dagger.ACTIONS))
        out[:, 0] = 1.0
        return out


def test_conditional_policy_feeds_75_dims_and_the_requested_bit():
    arena = dagger.Arena(pixels=False)
    arena.reset(9000, dagger.Task("lure", 1, "train"))
    model = _Recorder()
    for bit in (0.0, 1.0):
        action = family.policy(model, family.FEATURES_COND, bit)(arena)
        fed = np.asarray(model.inputs[-1], dtype=np.float32).reshape(-1)
        assert action == 0 and fed.shape == (75,)
        assert fed[74] == bit and np.array_equal(fed[:74], dagger.encode_current(arena))
    plain = _Recorder()
    family.policy(plain, family.FEATURES_BASE, 0.0)(arena)
    assert np.asarray(plain.inputs[-1]).reshape(-1).shape == (74,)
    assert np.array_equal(np.asarray(plain.inputs[-1]).reshape(-1), dagger.encode_current(arena))


def test_bit_report_detects_the_family_the_bit_is_consistent_with():
    trace = {"bits": [0.0, 0.0, 1.0], "families": ["train", "train", "holdout"]}
    cells = {"train": {"decisions": 2}, "holdout": {"decisions": 1}}
    right = family.bit_report(trace, cells, family.FAMILY_BIT)
    assert right["agreement_rate"] == 1.0 and right["distribution"] == {"0.0": 2, "1.0": 1}
    assert right["one_constant_value_per_family"] is True and right["counts_match_panel"] is True
    swapped = family.bit_report(trace, cells, {f: 1.0 - b for f, b in family.FAMILY_BIT.items()})
    assert swapped["agreement_rate"] == 0.0 and swapped["per_family"]["train"]["bits_expected"] == 1.0
    assert family.bit_report(None, cells, family.FAMILY_BIT) == {"status": "no_conditional_panel"}


def test_bit_sensitivity_measures_whether_column_75_changes_the_decision():
    base = {"train": {"states": np.zeros((4, 74), np.float32), "labels": np.zeros(4, np.int64)},
            "holdout": {"states": np.ones((4, 74), np.float32), "labels": np.ones(4, np.int64)}}
    ignored = nn.Sequential(nn.Linear(75, dagger.ACTIONS, bias=False), nn.Identity())
    with torch.no_grad():
        for parameter in ignored.parameters():
            parameter.zero_()
    flat = family.bit_sensitivity(ignored, base)
    assert flat["column"] == 74 and set(flat["by_family"]) == {"train", "holdout"}
    for family_name, row in flat["by_family"].items():
        assert row["prediction_flip_share"] == 0.0 and row["teacher_top1_correct_bit"] == row["teacher_top1_wrong_bit"]
    keyed = nn.Linear(75, dagger.ACTIONS, bias=False)
    with torch.no_grad():
        keyed.weight.zero_()
        keyed.weight[0, 74] = -1.0
        keyed.weight[1, 74] = 1.0
    tilted = family.bit_sensitivity(keyed, base)
    assert tilted["by_family"]["train"]["prediction_flip_share"] == 1.0
    assert tilted["by_family"]["train"]["teacher_top1_correct_bit"] == 1.0
    assert tilted["by_family"]["holdout"]["teacher_top1_correct_bit"] == 1.0


def test_encoder_and_teacher_are_the_frozen_ones():
    assert smoke is not None, family.SMOKE_ERROR
    arena = dagger.Arena(pixels=False)
    arena.reset(9000, dagger.Task("lure", 1, "train"))
    for _ in range(12):
        state, reference = dagger.encode_current(arena), smoke.encode(arena)
        assert state.shape == reference.shape == (74,) and np.array_equal(state, reference)
        assert family.policy(_Recorder(), family.FEATURES_COND, 0.0)(arena) == 0
        arena.step(int(family.B6.teacher_action(arena)))
    fresh = dagger.Arena(pixels=False)
    fresh.reset(9000, dagger.Task("lure", 1, "train"))
    assert family.B6.teacher_action(fresh) == int(np.argmax(dagger.safety_scores(fresh.position, fresh.projectiles) * 4))
    view = dagger.NoGoalView(fresh)
    for attribute in ("goal", "frame", "duration", "episode"):
        assert not hasattr(view, attribute)


def test_the_optimiser_is_the_frozen_b6_function_on_75_inputs():
    """The fit is literally the frozen b6 function, so only the input width may differ."""
    assert family.B6 is b6 and family.DAGGER is b6.DAGGER
    generator = torch.Generator().manual_seed(9007)
    inputs = torch.randn(96, 75, generator=generator)
    labels = torch.randint(0, dagger.ACTIONS, (96,), generator=generator)
    reference, _ = smoke.fit(inputs[:, :74], labels, seed=0, updates=40)
    model, record = family.B6.fit(inputs, labels, hidden=(64, 64), seed=0, updates=40)
    assert record["rows"] == 96 and record["updates"] == 40 and record["parameters"] == 64 * 75 + 64 + 64 * 64 + 64 + 64 * 18 + 18
    assert model is not None and record["weights_sha256"]
    narrow, narrow_record = family.B6.fit(inputs[:, :74], labels, hidden=(64, 64), seed=0, updates=40)
    assert narrow_record["parameters"] == 10130 and torch.equal(narrow.state_dict()["0.weight"], reference.state_dict()["0.weight"])


def test_floors_and_view17():
    assert family.floors(family.EVAL_ROOTS) == 2 * 12 * family.CAP
    assert family.floors(family.EVAL_ROOTS, "cond", 3) == 3 * 6 * 2 * family.CAP
    assert family.floors(family.EVAL_ROOTS, "train", 3) == 3 * 6 * 1 * family.CAP
    cell = {"action_histogram": [3, 0, 0, 0, 0, 0, 0, 0, 0, 5] + [0] * 8}
    view = b6.view17(cell)
    assert view["dominant_action_17"] == 0 and view["zero_nine_share_18"] == 1.0


def test_quick_pipeline_lands_arms_books_one_ledger_and_keeps_an_aborted_run(tmp_path):
    ledger, first = tmp_path / "ledger.json", tmp_path / "a.json"
    assert family.main(["--quick", "--quiet", "--out", str(first), "--ledger", str(ledger), "--max-decisions", "120000",
                        "--carried-decisions", "600", "--stage", "test"]) == 0
    data = json.loads(first.read_text(encoding="utf-8"))
    hard, budget = data["hard_conditions"], data["budget"]
    assert hard["config_freeze_matches"] is True and hard["family_bit_definition_frozen"] is True
    assert hard["encoder_elementwise_equal"] is True and hard["encoder_max_abs_diff"] == 0.0 and hard["encoder_states_checked"] > 0
    assert hard["first_74_dims_identical_to_smoke_encode"] is True and hard["family_bit_eval_consistency_is_one"] is True
    assert hard["zero_intervention_equivalence"] is True
    assert hard["phases_decisions_sum_equals_used"] is True and hard["budget_reports_phase_sum_ok"] is True
    assert hard["cumulative_decisions_within_limit"] is True and hard["panel_roots_never_trained"] is True
    assert hard["panel_is_the_frozen_full_panel"] is False  # the pilot truncates the panel; the delivery run does not
    assert budget["carried_decisions"] == 600 and budget["decisions_used"] > 0
    assert budget["cumulative_decisions"] == 600 + budget["decisions_used"]
    assert sum(budget["by_phase"].values()) == budget["decisions_used"]
    assert data["run"]["inits"] == [0] and set(data["table"]) == set(family.PRIORITY_ARMS)
    assert (tmp_path / "matched_repro.json").exists() and (tmp_path / "cond.json").exists() and (tmp_path / "bc_only_matched.json").exists()
    cond = data["arms"]["cond"]["cells"]["0"]
    assert cond["features"] == 75 and cond["parameters"] == 89874 and cond["status"] == "ok"
    assert cond["updates_total"] == cond["fit_rounds"] * 20 and cond["fit_rounds"] == 2
    assert set(cond["successes"]) == {"train", "holdout"} and cond["bit_report"]["agreement_rate"] == 1.0
    assert set(cond["bit_report"]["distribution"]) == {"0.0", "1.0"} and cond["bit_report"]["counts_match_panel"] is True
    assert cond["bit_sensitivity"]["column"] == 74 and set(cond["bit_sensitivity"]["by_family"]) == {"train", "holdout"}
    assert cond["pool_bit_rows"] == {"bit_0": cond["pool_mixture"][-1]["train_rows"], "bit_1": cond["pool_mixture"][-1]["holdout_rows"]}
    matched = data["arms"]["matched_repro"]["cells"]["0"]
    assert matched["features"] == 74 and matched["parameters"] == 89618 and matched["bit_report"]["status"] == "unconditional_arm"
    assert matched["bit_sensitivity"] is None and matched["driver"] is True and cond["driver"] is True
    assert set(matched["dominant"]) == {"train", "holdout"} and matched["dominant"]["train"]["action_17"] is not None
    assert set(matched["mean_frames"]) == {"train", "holdout"} and set(matched["median_frames"]) == {"train", "holdout"}
    assert matched["strict_gate"]["passes_both_families"] in (True, False)
    assert matched["strict_gate_vs_matched_repro"]["status"] == "self_reference"
    assert set(cond["strict_gate_vs_matched_repro"]) >= {"train", "holdout", "passes_both_families"}
    assert set(cond["strict_gate_vs_same_family_bc_only"]) >= {"train", "holdout", "passes_both_families"}
    assert set(data["bc_only"]) == {"matched"} and data["bc_only"]["matched"]["0"]["cells"]
    assert data["conditioning"]["bit_index"] == 74 and data["conditioning"]["features"] == 75
    assert data["conditioning"]["training_bit_rows"]["cond"]["0"] == cond["pool_bit_rows"]
    assert data["bullet_density"]["train"]["mean_active_bullets"] > 0 and data["bullet_density"]["holdout"]["mean_active_bullets"] > 0
    assert data["majority_floor"]["frozen_18_class_reference"] == 0.6765
    assert set(data["majority_floor"]["measured_17_class"]) == {"train", "holdout"}
    assert data["b6_reproduction"]["comparable"] is False and data["b6_reproduction"]["reproduced"] is False
    entries = json.loads(ledger.read_text(encoding="utf-8"))["entries"]
    assert [entry["stage"] for entry in entries] == ["test"] and entries[0]["aborted"] is None
    assert entries[0]["decisions"] == budget["decisions_used"]
    second = tmp_path / "a2.json"
    assert family.main(["--quick", "--quiet", "--out", str(second), "--ledger", str(ledger), "--max-decisions", "120000",
                        "--stage", "test2"]) == 0
    reloaded = json.loads(second.read_text(encoding="utf-8"))
    assert reloaded["budget"]["carried_decisions"] == budget["decisions_used"]
    assert [entry["stage"] for entry in json.loads(ledger.read_text(encoding="utf-8"))["entries"]] == ["test", "test2"]
    aborted_out = tmp_path / "aborted.json"
    assert family.main(["--quiet", "--out", str(aborted_out), "--ledger", str(ledger), "--max-decisions", "7", "--stage", "aborted"]) == 1
    booked = json.loads(ledger.read_text(encoding="utf-8"))["entries"]
    assert [entry["stage"] for entry in booked] == ["test", "test2", "aborted"]
    assert booked[-1]["aborted"] and booked[-1]["decisions"] >= 0  # a broken run is still booked, never re-spent
    payload = json.loads(aborted_out.read_text(encoding="utf-8"))
    assert payload["aborted"] and set(payload["budget"]) >= {"decisions_used", "cumulative_decisions"}


def test_runner_touches_no_engine_network_or_foreign_paths():
    source = (REPO / "tools/rl/v900_family_cond.py").read_text(encoding="utf-8").lower()
    for token in ("rlharness", "third_party", "subprocess", "requests", "urllib", "socket", "checkpoint", "th08.exe", "os.system"):
        assert token not in source, token
    assert "9100" in source and "9032" in source and "geometry_no_goal" in source and "9000" in source
    assert len(source.splitlines()) <= 500
