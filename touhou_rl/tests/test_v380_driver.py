"""Driver tests with fake actor/environment.

The fake environment lets the tests prove the ordering guarantees that the old
live PPO loop did not have: the stored observation is the one the action was
sampled from, a truncation bootstraps from the real successor state, and a
protocol abort leaves no trainable record behind.
"""

from __future__ import annotations

import pytest

from touhou_rl.v380 import (
    EnvStepResult,
    ProtocolAbort,
    RolloutRecorder,
    Termination,
    bootstrap_map,
    run_episode,
    run_episodes,
    summarise,
)


class FakeActor:
    """Deterministic actor: action alternates, value is the observation id."""

    def __init__(self) -> None:
        self.act_calls: list[tuple[int, int]] = []
        self.value_calls = 0

    def initial_hidden(self):
        return ("hidden", 0)

    def act(self, observation, hidden, context=None):
        self.act_calls.append((observation, hidden[1]))
        action = observation % 18
        return action, -0.5, float(observation), ("hidden", hidden[1] + 1)

    def value(self, observation, hidden, context=None):
        self.value_calls += 1
        return float(observation) + 0.25


class FakeEnv:
    """Steps 2 logical frames; the last decision can terminate however asked."""

    def __init__(self, *, decisions: int, termination: Termination = Termination.NONE,
                 abort_at: int | None = None, start: int = 0) -> None:
        self.decisions = decisions
        self.termination = termination
        self.abort_at = abort_at
        self.frame = start
        self.count = 0
        self.reset_count = 0

    def reset(self):
        self.reset_count += 1
        self.count = 0
        return self.frame, self.frame

    def step(self, action, frames):
        assert frames == 2
        self.count += 1
        next_frame = self.frame + frames
        termination = Termination.NONE
        if self.abort_at is not None and self.count == self.abort_at:
            termination = Termination.ABORT
        elif self.count >= self.decisions:
            termination = self.termination
        result = EnvStepResult(
            next_observation=self.frame + 2,
            next_frame=next_frame,
            frames=frames,
            reward=1.0,
            termination=termination,
            info={"reason": "foreground lost"} if termination is Termination.ABORT else {},
        )
        self.frame = next_frame
        return result


def test_driver_stores_the_observation_the_action_came_from():
    actor = FakeActor()
    env = FakeEnv(decisions=3, termination=Termination.TERMINAL)
    recorder = RolloutRecorder()
    summary = run_episode(actor, env, recorder, decisions=4)

    steps = recorder.steps()
    assert [step.observation for step in steps] == [0, 2, 4]
    # Provenance: every action was sampled from the observation it is stored with.
    assert [call[0] for call in actor.act_calls] == [0, 2, 4]
    assert summary.decisions == 3
    assert summary.frames == 6
    assert summary.termination is Termination.TERMINAL


def test_cut_episode_bootstraps_from_the_critics_final_state():
    actor, env = FakeActor(), FakeEnv(decisions=99)
    recorder = RolloutRecorder()
    summary = run_episode(actor, env, recorder, decisions=2)
    assert summary.bootstrap == pytest.approx(4.25)
    rows = recorder.flat_dataset(
        gamma_frame=0.99, lam=0.95, bootstrap=bootstrap_map([summary])
    )
    assert len(rows) == 2


def test_truncation_takes_the_value_of_the_successor_state():
    actor, env = FakeActor(), FakeEnv(decisions=2, termination=Termination.TRUNCATED)
    recorder = RolloutRecorder()
    summary = run_episode(actor, env, recorder, decisions=4)
    steps = recorder.steps()
    assert summary.termination is Termination.TRUNCATED
    assert summary.bootstrap is None  # the step itself carries it
    assert steps[-1].result is not None
    assert steps[-1].result.next_value == pytest.approx(4.25)  # V(s_T), s_T = 4


def test_abort_leaves_no_record_and_stops_the_run():
    actor, env = FakeActor(), FakeEnv(decisions=10, abort_at=2)
    recorder = RolloutRecorder()
    with pytest.raises(ProtocolAbort):
        run_episode(actor, env, recorder, decisions=5)
    assert len(recorder.steps()) == 1  # the aborted decision was never committed


def test_episodes_get_separate_numbers_and_fresh_hidden_state():
    actor, env = FakeActor(), FakeEnv(decisions=2, termination=Termination.TERMINAL)
    recorder = RolloutRecorder()
    summaries = run_episodes(actor, env, recorder, episodes=2, decisions=4)
    assert [item.episode for item in summaries] == [0, 1]
    assert all(item.termination is Termination.TERMINAL for item in summaries)
    episodes = recorder.episodes()
    assert set(episodes) == {0, 1}
    # Hidden state is re-initialised for each episode, not carried across.
    assert [call[1] for call in actor.act_calls] == [0, 1, 0, 1]


def test_summary_counts_frames_and_terminations():
    actor, env = FakeActor(), FakeEnv(decisions=2, termination=Termination.TERMINAL)
    recorder = RolloutRecorder()
    summaries = run_episodes(actor, env, recorder, episodes=2, decisions=4)
    payload = summarise(summaries)
    assert payload["episodes"] == 2
    assert payload["decisions"] == 4
    assert payload["frames"] == 8
    assert payload["terminations"] == {"terminal": 2}


def test_driver_can_continue_from_an_existing_state():
    """Warm-up support: ``start`` must not re-reset the environment."""
    actor, env = FakeActor(), FakeEnv(decisions=99)
    recorder = RolloutRecorder()
    env.reset()  # the caller already reset and warmed up
    env.frame = 8  # ... and the warm-up advanced the game to frame 8
    summary = run_episode(actor, env, recorder, decisions=2, start=(8, 8))
    assert env.reset_count == 1  # no second reset
    assert recorder.steps()[0].frame == 8
    assert summary.start_frame == 8


def test_driver_rejects_a_bad_decision_budget():
    from touhou_rl.v380 import ContractError

    with pytest.raises(ContractError):
        run_episode(FakeActor(), FakeEnv(decisions=1), RolloutRecorder(), decisions=0)
