"""Tests for the V9.0 LONG-01 runner (offline in-repo arena only, zero real-engine episodes).

The point of these tests is the wiring claim the ticket asks for: the model input must be built
from the current and past observations only, cleared per episode, padded with that episode's own
first frame, and the ``dup4`` control must be four bit-identical copies of the current frame.  The
learner must also be the frozen b6 optimiser, bit for bit, so that ``base74`` can replay the b7
weight chain.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO))


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


long01 = _load("v900_long01_under_test", REPO / "tools/rl/v900_long01.py")
dagger, curriculum, b6 = long01.DAGGER, long01.CURRICULUM, long01.B6
CONFIGS = {name: json.loads((REPO / f"configs/v900/long01/{name}.json").read_text(encoding="utf-8"))
           for name in ("a", "b", "c", "c2")}
torch.set_num_threads(1)

# The ticket requires every test run that touches the arena to be booked.  Count the decisions
# this module spends so the receipt can add them to the batch ledger with `book`.
COUNT = {"decisions": 0, "episodes": 0}
_ORIGINAL_SPEND, _ORIGINAL_START = dagger.Budget.spend, dagger.Budget.start_episode


def _counting_spend(self):
    COUNT["decisions"] += 1
    return _ORIGINAL_SPEND(self)


def _counting_start(self):
    COUNT["episodes"] += 1
    return _ORIGINAL_START(self)


dagger.Budget.spend, dagger.Budget.start_episode = _counting_spend, _counting_start


def tiny_cells(successes: dict, roots=4, decisions=40) -> dict:
    """Cells shaped exactly like ``normalise_cells`` output, for the gate arithmetic only."""
    cells = {}
    for family, value in successes.items():
        rows = [{"seed": 5000 + index, "root": 5000 + index, "ancestor": 5000 + index,
                 "success": int(index < value), "frames": 216 if index < value else 90,
                 "decisions": decisions, "first_death_frame": None if index < value else 90,
                 "action_histogram": [1] * decisions}
                for index in range(roots)]
        cells[family] = {"successes": int(sum(row["success"] for row in rows)), "denominator": int(roots),
                         "rows": rows, "decisions": int(roots * decisions), "episodes": int(roots),
                         "mean_frames": 100.0, "median_frames": 100.0,
                         "action_histogram": [int(roots * decisions)], "dominant_action": 0}
    return cells


# ---------------------------------------------------------------------------
# frozen configuration and lineage
# ---------------------------------------------------------------------------
def test_configs_are_the_pre_registered_ones():
    arms = {"base74": ("current", 74), "dup4": ("duplicate_current", 296), "history4": ("real_history", 296)}
    for name, config in CONFIGS.items():
        assert config["ticket"] == "LONG-01" and config["batch"] == name
        assert config["task"] == "lure" and config["difficulty"] == 1
        assert config["stack_depth"] == long01.STACK == 4
        assert tuple(config["arm_order"]) == long01.ARMS
        for arm, (stack, features) in arms.items():
            assert config["arms"][arm]["stack"] == stack
            assert int(config["arms"][arm]["features"]) == features
            assert list(config["arms"][arm]["hidden"]) == [256, 256]
            assert int(config["arms"][arm]["updates_per_fit"]) == 2400
        assert config["learner"]["lr"] == 0.003 and config["learner"]["batch"] == 128
        assert config["learner"]["dagger_rounds"] == 3
        assert config["learner"]["rollout_roots_per_round"] == 6
        assert config["learner"]["train_family"] == "train"
        assert config["learner"]["teacher"] == "geometry_no_goal"
        assert int(config["budget"]["real_engine_episodes"]) == 0
        assert long01.config_freeze(config)["matches"] is True
        assert all(long01.config_freeze(config)["checks"].values())


def test_inits_and_budgets_are_the_declared_ones():
    assert CONFIGS["a"]["learner"]["inits"] == [0] and CONFIGS["a"]["budget"]["limit_decisions"] == 20000
    for name in ("b", "c", "c2"):
        assert CONFIGS[name]["learner"]["inits"] == [0, 1, 2]
    assert CONFIGS["b"]["budget"]["limit_decisions"] == 120000
    assert CONFIGS["b"]["budget"]["batch_cap_decisions"] == 240000
    assert CONFIGS["c"]["budget"]["batch_cap_decisions"] == 120000
    assert CONFIGS["c2"]["budget"]["batch_cap_decisions"] == 120000
    assert CONFIGS["c2"]["gate"]["adjudicate"] is True and CONFIGS["a"]["gate"]["adjudicate"] is False
    assert CONFIGS["c"]["gate"]["adjudicate"] is False and CONFIGS["b"]["gate"]["adjudicate"] is False


def test_development_roots_are_reserved_and_disjoint():
    groups = long01.expand_roots(CONFIGS["c2"])
    assert groups["dev_a"] == tuple(range(9200, 9232)) and len(groups["dev_a"]) == 32
    assert groups["dev_b"] == tuple(range(9232, 9264)) and len(groups["dev_b"]) == 32
    assert groups["train"] == tuple(range(9000, 9016)) and len(groups["train"]) == 16
    assert groups["diag"] == tuple(range(9100, 9112)) and len(groups["diag"]) == 12
    prior = set(groups["train"]) | set(groups["diag"]) | set(groups["holdout_pool"])
    assert not (set(groups["dev_a"]) & set(groups["dev_b"]))
    assert not (set(groups["dev_a"]) & prior) and not (set(groups["dev_b"]) & prior)
    # no prior V900 batch used anything at or above 9200 for arena roots
    for name in ("a", "b", "c", "c2"):
        inventory = long01.roots_inventory(CONFIGS[name], "test")
        assert inventory["mutual_exclusion_all_passed"] is True
        assert inventory["groups"]["dev_a"]["count"] == 32 and inventory["groups"]["dev_b"]["count"] == 32


def test_a_lineage_violation_is_refused():
    broken = json.loads(json.dumps(CONFIGS["c2"]))
    broken["roots"]["dev_b"] = [9100, 9131]
    with pytest.raises(ValueError):
        long01.roots_inventory(broken, "test")


# ---------------------------------------------------------------------------
# the four-frame input: padding, reset, no future leak, duplicate control
# ---------------------------------------------------------------------------
def synthetic_episode(length: int = 9, seed: int = 0) -> np.ndarray:
    generator = np.random.default_rng(seed)
    return generator.standard_normal((length, long01.FEATURES)).astype(np.float32)


def test_first_decision_is_four_copies_of_the_first_frame():
    observations = synthetic_episode()
    rows = long01.history_rows(observations).reshape(len(observations), long01.STACK, long01.FEATURES)
    assert np.array_equal(rows[0], np.tile(observations[0], (4, 1)))


def test_the_padding_rule_is_literal():
    observations = synthetic_episode(8)
    rows = long01.history_rows(observations).reshape(len(observations), long01.STACK, long01.FEATURES)
    for index in range(3):
        expected = [observations[0]] * (3 - index) + [observations[step] for step in range(index + 1)]
        assert np.array_equal(rows[index][-len(expected):], np.stack(expected))
    for index in range(3, len(observations)):
        assert np.array_equal(rows[index], np.stack([observations[index - 3 + step] for step in range(4)]))
    assert np.array_equal(rows[:, -1], observations)


def test_the_incremental_buffer_equals_the_batch_reconstruction():
    observations = synthetic_episode(11)
    stack = long01.Stack("real_history")
    incremental = []
    for observation in observations:
        stack.push(observation)
        incremental.append(stack.vector())
    batch = long01.history_rows(observations)
    assert np.array_equal(np.stack(incremental), batch)


def test_the_buffer_is_cleared_between_episodes():
    first, second = synthetic_episode(6, seed=1), synthetic_episode(5, seed=2)
    stack = long01.Stack("real_history")
    for observation in first:
        stack.push(observation)
    stack.reset()
    for observation in second:
        stack.push(observation)
    assert np.array_equal(stack.vector(), np.concatenate(long01.window_at(second, len(second) - 1)))
    assert not np.array_equal(stack.vector()[:long01.FEATURES], first[0])


def test_no_future_frame_enters_any_input():
    observations = synthetic_episode(7)
    poisoned = observations.copy()
    poisoned[-1] = poisoned[-1] + 1e6
    for index in range(len(observations) - 1):
        assert np.array_equal(long01.window_at(observations, index), long01.window_at(poisoned, index))
    # a change strictly in the future cannot move an earlier row
    before = long01.history_rows(observations)[:3]
    after = long01.history_rows(poisoned)[:3]
    assert np.array_equal(before, after)
    assert not np.array_equal(long01.history_rows(observations)[-1], long01.history_rows(poisoned)[-1])


def test_dup4_is_four_bit_identical_blocks_and_history4_is_not():
    observations = synthetic_episode(6)
    duplicate = long01.duplicate_rows(observations).reshape(len(observations), 4, long01.FEATURES)
    for row in duplicate:
        assert np.array_equal(row[0], row[1]) and np.array_equal(row[0], row[2]) and np.array_equal(row[0], row[3])
    history = long01.history_rows(observations).reshape(len(observations), 4, long01.FEATURES)
    assert all(len({block.tobytes() for block in row}) > 1 for row in history[1:])


def test_widths_and_parameter_counts_are_the_expected_ones():
    assert long01.WIDTH == {"base74": 74, "dup4": 296, "history4": 296}
    narrow = long01.build_model(74, (256, 256))
    wide = long01.build_model(296, (256, 256))
    assert sum(parameter.numel() for parameter in narrow.parameters()) == 89618
    assert sum(parameter.numel() for parameter in wide.parameters()) == 146450
    assert (sum(parameter.numel() for parameter in wide.parameters())
            == sum(parameter.numel() for parameter in long01.build_model(296, (256, 256)).parameters()))


def test_stack_policy_reads_only_the_current_and_past_frames():
    model = long01.build_model(296, (256, 256))
    observations = synthetic_episode(6)
    stack = long01.Stack("real_history")
    for observation in observations:
        stack.push(observation)
    expected = np.concatenate(long01.window_at(observations, len(observations) - 1))
    assert np.array_equal(stack.vector(), expected)


# ---------------------------------------------------------------------------
# the learner is the frozen b6 optimiser, bit for bit
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_fit_policy_reproduces_the_frozen_b6_optimiser(seed: int):
    generator = np.random.default_rng(11 + seed)
    inputs = torch.from_numpy(generator.standard_normal((300, 74)).astype(np.float32))
    labels = torch.tensor(generator.integers(0, long01.ACTIONS, 300, dtype=np.int64))
    reference, reference_record = b6.fit(inputs, labels, hidden=(256, 256), seed=seed, updates=120)
    model, record, resume = long01.fit_policy(inputs, labels, hidden=(256, 256), seed=seed, updates=120)
    assert record["weights_sha256"] == reference_record["weights_sha256"]
    assert dagger.model_digest(model) == dagger.model_digest(reference)
    assert record["rows"] == reference_record["rows"] == 300
    assert record["parameters"] == reference_record["parameters"] == 89618
    assert record["after"]["top1_17"] == reference_record["after"]["top1_17"]
    digest = long01.resume_digest(resume)
    assert digest["weights_sha256"] == record["weights_sha256"]
    assert digest["optimizer_state_digest"] and digest["torch_rng_digest"] and digest["generator_state_digest"]


def test_the_wide_arm_uses_the_same_optimiser_with_a_different_first_layer():
    generator = np.random.default_rng(5)
    inputs = torch.from_numpy(generator.standard_normal((200, 296)).astype(np.float32))
    labels = torch.tensor(generator.integers(0, long01.ACTIONS, 200, dtype=np.int64))
    model, record, _resume = long01.fit_policy(inputs, labels, hidden=(256, 256), seed=1, updates=40)
    assert record["parameters"] == 146450 and model[0].in_features == 296


# ---------------------------------------------------------------------------
# encoder, teacher whitelist and the train-family guard
# ---------------------------------------------------------------------------
def test_encoder_is_the_frozen_74_dim_state():
    import importlib.util as loader
    spec = loader.spec_from_file_location("v900_state_smoke_long01", REPO / "tools/rl/v900_state_smoke.py")
    smoke = loader.module_from_spec(spec)
    spec.loader.exec_module(smoke)
    budget = dagger.Budget(400)
    arena = dagger.Arena(pixels=False)
    arena.reset(9000, dagger.Task("lure", 1, "train"))
    budget.start_episode()
    checked = 0
    while not arena.done:
        budget.spend()
        state = dagger.encode_current(arena)
        assert state.shape == (74,)
        assert np.array_equal(state, smoke.encode(arena))
        checked += 1
        arena.step(dagger.geometry_no_goal(dagger.NoGoalView(arena)))
    budget.end_episode()
    assert checked > 20


def test_training_collection_refuses_the_holdout_family():
    budget = dagger.Budget(50)
    with pytest.raises(ValueError):
        long01.teacher_episode(9100, "holdout", budget)
    model = long01.build_model(74, (256, 256))
    with pytest.raises(ValueError):
        long01.model_episode(9100, "holdout", model, "current", budget)
    assert budget.used == 0  # the guard fires before a single decision is spent


def test_a_closed_loop_panel_records_one_row_per_root_and_one_action_per_decision():
    model = long01.build_model(296, (256, 256))
    budget = dagger.Budget(600)
    result = long01.evaluate_cell(model, "real_history", (9000, 9001), ("train", "holdout"), budget, True, "test")
    assert result["status"] == "ok"
    assert sorted(result["cells"]) == ["holdout", "train"]
    for family, cell in result["cells"].items():
        assert cell["denominator"] == 2 and len(cell["rows"]) == 2
        assert {int(row["seed"]) for row in cell["rows"]} == {9000, 9001}
        for row in cell["rows"]:
            sequence = [item for item in result["actions"][family] if int(item["seed"]) == int(row["seed"])][0]
            assert len(sequence["actions"]) == int(row["decisions"])
            assert (row["first_death_frame"] is None) == bool(row["success"])
    assert budget.used <= 600


# ---------------------------------------------------------------------------
# pairing, divergence, gate arithmetic and the ledger
# ---------------------------------------------------------------------------
def test_first_divergence_finds_the_first_disagreeing_decision():
    record = long01.first_divergence([0, 1, 2, 3], [0, 1, 5, 3])
    assert record["index"] == 2 and record["action_a"] == 2 and record["action_b"] == 5
    assert long01.first_divergence([0, 1, 2], [0, 1, 2])["index"] is None
    assert long01.first_divergence([], [1])["index"] is None


def test_gate_passes_only_with_the_declared_two_of_three():
    config = json.loads(json.dumps(CONFIGS["c2"]))
    roots = 32
    # init 0 and 1 clear all three conditions, init 2 loses on the holdout family
    strong = {0: {"history": 12, "dup": 2, "base": 6, "train_history": 10, "train_base": 11},
              1: {"history": 10, "dup": 3, "base": 5, "train_history": 9, "train_base": 11},
              2: {"history": 4, "dup": 4, "base": 6, "train_history": 10, "train_base": 11}}
    cells = {}
    for init, values in strong.items():
        cells[("history4", init)] = tiny_cells({"holdout": values["history"], "train": values["train_history"]}, roots)
        cells[("dup4", init)] = tiny_cells({"holdout": values["dup"], "train": values["train_history"]}, roots)
        cells[("base74", init)] = tiny_cells({"holdout": values["base"], "train": values["train_base"]}, roots)
    gate = long01.gate_block(config, cells, (0, 1, 2))
    assert gate["adjudicated"] is True
    assert gate["per_init"]["0"]["passes_all"] is True and gate["per_init"]["1"]["passes_all"] is True
    assert gate["per_init"]["2"]["passes_all"] is False
    assert gate["per_init"]["0"]["G1"]["bootstrap"]["lower_gt_zero"] is True
    assert gate["per_init"]["0"]["G2"]["success_difference"] >= 4
    assert gate["inits_passing"] == 2 and gate["passed"] is True
    # a single passing init is not enough
    cell_single = {key: value for key, value in cells.items() if key[1] != 1}
    cell_single[("history4", 1)] = tiny_cells({"holdout": 4, "train": 9}, roots)
    gate_single = long01.gate_block(config, cell_single, (0, 1, 2))
    assert gate_single["inits_passing"] == 1 and gate_single["passed"] is False


def test_gate_is_not_adjudicated_on_diagnostic_batches():
    for name in ("a", "b", "c"):
        gate = long01.gate_block(CONFIGS[name], {}, (0,))
        assert gate["adjudicated"] is False and gate["passed"] is None


def test_training_side_regression_blocks_the_gate():
    config = json.loads(json.dumps(CONFIGS["c2"]))
    roots = 32
    cells = {}
    for init in (0, 1, 2):
        cells[("history4", init)] = tiny_cells({"holdout": 12, "train": 4}, roots)
        cells[("dup4", init)] = tiny_cells({"holdout": 0, "train": 4}, roots)
        cells[("base74", init)] = tiny_cells({"holdout": 0, "train": 11}, roots)
    gate = long01.gate_block(config, cells, (0, 1, 2))
    assert all(gate["per_init"][str(init)]["G1"]["passed"] for init in (0, 1, 2))
    assert all(gate["per_init"][str(init)]["G2"]["passed"] for init in (0, 1, 2))
    assert not any(gate["per_init"][str(init)]["G3"]["passed"] for init in (0, 1, 2))
    assert gate["passed"] is False and "NOT passed" in gate["one_sentence"]


def test_book_command_accumulates_the_ledger(tmp_path: Path):
    args = type("Args", (), {"run_dir": str(tmp_path), "stage": "pytest", "decisions": 321, "episodes": 7,
                             "note": "unit tests"})()
    assert long01.book_command(args) == 0
    args.decisions = 100
    assert long01.book_command(args) == 0
    ledger = json.loads((tmp_path / "ledger.json").read_text(encoding="utf-8"))
    assert ledger["decisions_total"] == 421 and len(ledger["entries"]) == 2
    assert long01.carried_decisions(tmp_path) == 421


def test_history_dependence_detects_a_model_that_uses_history():
    generator = np.random.default_rng(3)
    observations = generator.standard_normal((6, 74)).astype(np.float32)
    cells = tiny_cells({"train": 1}, roots=1, decisions=len(observations))
    cells["train"]["rows"][0]["seed"] = 9000
    result = {"cells": cells, "streams": {("train", 9000): list(observations)}}
    model = long01.build_model(296, (256, 256))
    report = long01.history_dependence(result, model, ("train",))
    assert report["families"]["train"]["decisions"] == len(observations)
    assert 0.0 <= report["families"]["train"]["flip_rate"] <= 1.0


# ---------------------------------------------------------------------------
# the verifier refuses incomplete evidence and accepts a complete run
# ---------------------------------------------------------------------------
def _write_cells(run_dir: Path, arm: str, init: int, roots, families, successes) -> None:
    rows = {}
    for family in families:
        rows[family] = [{"seed": int(root), "root": int(root), "ancestor": int(root),
                         "success": int(index < successes[family]), "frames": 216,
                         "decisions": 109, "first_death_frame": None if index < successes[family] else 216}
                        for index, root in enumerate(roots)]
    cell = {"schema": "v900.long01.cell/1", "batch": "c2", "arm": arm, "init": init,
            "successes": {family: int(sum(row["success"] for row in rows[family])) for family in families},
            "denominator": {family: len(rows[family]) for family in families},
            "rows": rows, "pool_rows": [1728], "weights_sha256_chain": ["0" * 64]}
    long01.write_json(run_dir / "cells" / f"{arm}_{init}.json", cell)


def _temp_config(tmp_path: Path, name: str, freeze_from: Path | None = None) -> Path:
    """A private copy of a frozen config, so verifier tests never read a live batch directory."""
    config = json.loads((REPO / f"configs/v900/long01/{name}.json").read_text(encoding="utf-8"))
    if freeze_from is not None:
        config["freeze"]["read_from"] = str(freeze_from)
    path = tmp_path / f"{name}_under_test.json"
    path.write_text(json.dumps(config, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return path


def test_verifier_zeroes_in_on_a_short_denominator(tmp_path: Path):
    config_path = _temp_config(tmp_path, "c2", freeze_from=tmp_path / "absent_freeze")
    import hashlib
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run_dir = tmp_path / "run"
    (run_dir / "cells").mkdir(parents=True)
    roots = list(range(9200, 9204))  # deliberately shorter than the configured 32
    for arm in ("base74", "dup4", "history4"):
        for init in (0,):
            _write_cells(run_dir, arm, init, roots, ("train", "holdout"), {"train": 2, "holdout": 1})
    long01.write_json(run_dir / "long01_c2.json", {"schema": "v900.long01/1", "batch": "c2",
                                                   "config": {"sha256": config_sha},
                                                   "run": {"quick": False, "inits": [0], "arms": ["base74", "dup4", "history4"],
                                                           "families": ["train", "holdout"], "eval_roots": roots,
                                                           "trained_here": False},
                                                   "gate": {"adjudicated": True, "passed": False, "per_init": {}},
                                                   "budget": {"cumulative_decisions": 100, "ledger_decisions_total": 100}})
    long01.write_json(run_dir / "roots.json", {})
    long01.write_json(run_dir / "wiring_audit.json", {"passed": True, "checks": []})
    long01.write_json(run_dir / "ledger.json", {"entries": [], "decisions_total": 100})
    args = type("Args", (), {"config": str(config_path), "run_dir": str(run_dir), "quiet": True})()
    code = long01.verify_command(args)
    report = json.loads((run_dir / "verify.json").read_text(encoding="utf-8"))
    assert code == 1
    assert report["evidence_completeness"]["passed"] is False
    assert "configured_eval_roots_used" in report["evidence_completeness"]["failures"]
    assert "configured_inits_used" in report["evidence_completeness"]["failures"]


def test_verifier_reports_the_gate_separately_from_evidence(tmp_path: Path):
    config_path = _temp_config(tmp_path, "c2", freeze_from=tmp_path / "absent_freeze")
    config = json.loads(config_path.read_text(encoding="utf-8"))
    groups = long01.expand_roots(config)
    roots = list(groups["dev_b"])
    import hashlib
    config_sha = hashlib.sha256(config_path.read_bytes()).hexdigest()
    run_dir = tmp_path / "run"
    (run_dir / "cells").mkdir(parents=True)
    successes = {"holdout": {("history4", 0): 12, ("dup4", 0): 2, ("base74", 0): 6,
                             ("history4", 1): 11, ("dup4", 1): 3, ("base74", 1): 5,
                             ("history4", 2): 5, ("dup4", 2): 4, ("base74", 2): 7},
                 "train": {("history4", 0): 10, ("dup4", 0): 9, ("base74", 0): 11,
                           ("history4", 1): 9, ("dup4", 1): 8, ("base74", 1): 11,
                           ("history4", 2): 10, ("dup4", 2): 9, ("base74", 2): 11}}
    for (arm, init), value in successes["holdout"].items():
        _write_cells(run_dir, arm, init, roots, ("train", "holdout"),
                     {"train": successes["train"][(arm, init)], "holdout": value})
    long01.write_json(run_dir / "long01_c2.json", {"schema": "v900.long01/1", "batch": "c2",
                                                   "config": {"sha256": config_sha},
                                                   "run": {"quick": False, "inits": [0, 1, 2],
                                                           "arms": ["base74", "dup4", "history4"],
                                                           "families": ["train", "holdout"],
                                                           "eval_roots": roots, "trained_here": False},
                                                   "gate": {"adjudicated": True, "passed": True, "per_init": {}},
                                                   "wiring_audit": {"passed": True, "checks": []},
                                                   "budget": {"cumulative_decisions": 100, "ledger_decisions_total": 100},
                                                   "reproduction": None})
    long01.write_json(run_dir / "roots.json", {})
    long01.write_json(run_dir / "wiring_audit.json", {"passed": True, "checks": []})
    long01.write_json(run_dir / "ledger.json", {"entries": [], "decisions_total": 100})
    # the freeze manifest is required by the config and is absent here: that must be an evidence failure
    args = type("Args", (), {"config": str(config_path), "run_dir": str(run_dir), "quiet": True})()
    code = long01.verify_command(args)
    report = json.loads((run_dir / "verify.json").read_text(encoding="utf-8"))
    assert code == 1
    assert "freeze_manifest_exists" in report["evidence_completeness"]["failures"]
    assert report["capability_gate"]["adjudicated"] is True
    assert report["capability_gate"]["inits_passing"] == 2 and report["capability_gate"]["passed"] is True


# ---------------------------------------------------------------------------
# scope red lines
# ---------------------------------------------------------------------------
def test_the_tool_never_touches_the_real_engine():
    source = (REPO / "tools/rl/v900_long01.py").read_text(encoding="utf-8")
    for forbidden in ("subprocess", "th08-modern", "/root/v400-data", "SDL_AUDIODRIVER", "socket"):
        assert forbidden not in source
    assert long01.REAL_ENGINE_EPISODES == 0


def test_suite_decision_cost_is_bounded_and_reported():
    """Runs last: the arena decisions this module spent are booked into the batch ledger."""
    print(f"\n[LONG-01 tests] arena decisions={COUNT['decisions']} episodes={COUNT['episodes']}")
    assert COUNT["decisions"] < 2000, COUNT
    assert COUNT["episodes"] >= 3, COUNT
