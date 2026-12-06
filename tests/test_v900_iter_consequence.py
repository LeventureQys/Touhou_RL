"""Unit tests for ``tools/rl/v900_iter_consequence.py`` (b5 round 1, no engine, no panel).

Guards the four things round 1 depends on and which are cheap to check without running the
full 40,000-decision batch:

1. the frozen accept filter (``survivors`` window and >= 2 distinct terminal frames),
2. the state-only probe actions (never a consequence read),
3. the zero-intervention equivalence (override = pi_0's own action must reproduce the
   un-intervened trace bit for bit),
4. the from-scratch Bradley-Terry fit and the numpy-aware JSON writer.

Run::

    python -m pytest -p no:cacheprovider --basetemp .tmp_v900_V900-03_b5/pytest -q \\
        tests/test_v900_iter_consequence.py
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from touhou_rl.training_arena import Arena, Task  # noqa: E402

MODULE_PATH = REPO / "tools" / "rl" / "v900_iter_consequence.py"


def load():
    spec = importlib.util.spec_from_file_location("v900_iter_consequence_under_test", MODULE_PATH)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


ITER = load()


def synthetic(terminal: dict[int, int], survivors: set[int]) -> dict[int, dict]:
    return {action: {"consequence_frame": terminal[action], "censored": action in survivors,
                     "survived_frames": terminal[action], "success": False,
                     "first_hit_frame": None if action in survivors else terminal[action],
                     "clearance_margin": 1.0, "decisions": 1}
            for action in range(ITER.AUX.ACTIONS)}


def test_accept_filter_uses_survivor_window_and_distinct_terminals():
    # 3 survivors inside [2, 16] and two distinct terminal frames -> accept
    terminal = {action: 100 + action for action in range(18)}
    accepted = ITER.classify(synthetic(terminal, {1, 2, 3}))
    assert accepted["reason"] == "accept", accepted
    assert accepted["survivors"] == 3 and accepted["distinct_terminal_frames"] >= 2
    # one survivor (below the window) -> all_die
    assert ITER.classify(synthetic(terminal, {4}))["reason"] == "all_die"
    # every action survives -> all_survive
    every = {action: ITER.AUX.DURATION for action in range(18)}
    assert ITER.classify(synthetic(every, set(range(18))))["reason"] == "all_survive"
    # inside the window but only one terminal frame -> single_terminal_frame
    flat = {action: 120 for action in range(18)}
    assert ITER.classify(synthetic(flat, {1, 2, 3}))["reason"] == "single_terminal_frame"


def test_probe_actions_are_state_only_and_legal():
    arena = Arena(pixels=False)
    arena.reset(9000, Task(ITER.TASK_NAME, ITER.DIFFICULTY, "train"))
    state = arena.snapshot()["state"]
    first, second = ITER.probe_actions(state), ITER.probe_actions(state)
    # 1 or 2 distinct actions: the worst projected move may be standing still, in which case
    # the set collapses to {0} and the all-survive shortcut must not fire.
    assert first == second and 1 <= len(first) <= 2 and 0 in first
    assert all(0 <= action < ITER.AUX.ACTIONS for action in first)
    assert ITER.AUX.MERGED_ACTION not in first


def test_zero_intervention_equivalence_on_a_frozen_snapshot():
    """Override = pi_0's own action must reproduce the un-intervened trace exactly."""
    budget = ITER.AUX.Budget(limit=4000)
    arena = Arena(pixels=False)
    arena.reset(9000, Task(ITER.TASK_NAME, ITER.DIFFICULTY, "train"))
    snapshot = arena.snapshot()
    policy = lambda current: 6                                        # noqa: E731 - frozen stand-in
    zero = ITER.run_branch(budget, snapshot, None, policy)
    own = ITER.run_branch(budget, snapshot, int(zero["first_action"]), policy)
    assert int(zero["first_action"]) == 6
    assert zero["trace_sha256"] == own["trace_sha256"]
    assert zero["decisions"] == own["decisions"]
    assert zero["survived_frames"] == own["survived_frames"]


def test_preference_fit_is_separable_and_reports_metrics():
    rng = np.random.default_rng(0)
    states = rng.normal(size=(3, ITER.AUX.FEATURES)).astype(np.float32)
    pairs = [(0, 2, 1), (0, 1, 0), (0, 2, 0), (1, 2, 0)]
    fitted = ITER.fit_preference(states, pairs, init=0, view="17")
    assert fitted["model"](ITER.torch.from_numpy(states)).shape == (3, ITER.AUX.ACTIONS)
    assert fitted["fit"]["pairs"] == len(pairs)
    assert fitted["fit"]["train_pair_metrics"]["accuracy"] >= 0.5
    assert len(fitted["fit"]["weights_sha256"]) == 64


def test_write_json_serialises_numpy_values(tmp_path):
    target = tmp_path / "nested" / "record.json"
    ITER.write_json(target, {"int": np.int64(3), "float": np.float32(0.5),
                             "array": np.arange(3, dtype=np.int32)})
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload == {"int": 3, "float": 0.5, "array": [0, 1, 2]}
