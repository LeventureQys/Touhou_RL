"""Deployment-path adapter: the same task, without the fence.

The fence path proves each frame belongs to a logic frame; the deployment path
cannot.  These tests pin the two things that must stay true so the confirmation
run means something: the task still decides termination and reward, and an
adapter-level abort is never turned into a game outcome.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from touhou_rl.v380.contracts import EnvStepResult, Termination
from touhou_rl.v380.deploy import DeployStepEnv
from touhou_rl.v380.task import EventSpec, EventTask


def state(lives=3, player_state=0, supervisor_state=2):
    return SimpleNamespace(
        lives=lives,
        player_state=player_state,
        supervisor_state=supervisor_state,
        is_demo=False,
        stage_frames=100,
    )


class FakeAdapter:
    def __init__(self, *, termination=Termination.NONE, frames=2):
        self.env = SimpleNamespace(last_state=state(), closed=False)
        self.termination = termination
        self.frames = frames
        self.calls = 0

    def reset(self):
        return "observation", 0

    def step(self, action, frames):
        self.calls += 1
        return EnvStepResult(
            next_observation="observation",
            next_frame=self.calls * self.frames,
            frames=self.frames,
            reward=99.0,  # the adapter's own reward must be replaced by the task's
            termination=self.termination,
            info={"adapter": True},
        )


def task(continuous=False):
    return EventTask(
        EventSpec(
            scenario_id="deploy-test",
            decisions=10,
            period_frames=2,
            death_terminates=not continuous,
        )
    )


def test_reset_starts_the_task_and_returns_the_observation():
    adapter = FakeAdapter()
    env = DeployStepEnv(adapter, task())
    observation, frame = env.reset()
    assert observation == "observation"
    assert frame == 0


def test_step_replaces_the_adapter_reward_with_the_task_reward():
    env = DeployStepEnv(FakeAdapter(), task())
    env.reset()
    result = env.step(0, 2)
    assert result.reward == pytest.approx(0.002)  # survival reward, not 99.0
    assert result.info["adapter"] is True
    assert result.info["died"] is False


def test_a_death_is_terminal_in_the_first_death_contract():
    adapter = FakeAdapter()
    env = DeployStepEnv(adapter, task(continuous=False))
    env.reset()
    adapter.env.last_state = state(lives=2)
    result = env.step(0, 2)
    assert result.termination is Termination.TERMINAL


def test_continuous_mode_keeps_playing_after_a_death():
    adapter = FakeAdapter()
    env = DeployStepEnv(adapter, task(continuous=True))
    env.reset()
    adapter.env.last_state = state(lives=2)
    result = env.step(0, 2)
    assert result.termination is Termination.NONE


def test_an_adapter_abort_survives_the_task():
    adapter = FakeAdapter(termination=Termination.ABORT)
    env = DeployStepEnv(adapter, task())
    env.reset()
    result = env.step(0, 2)
    assert result.termination is Termination.ABORT


def test_an_adapter_terminal_is_kept_when_the_task_says_none():
    adapter = FakeAdapter(termination=Termination.TERMINAL)
    env = DeployStepEnv(adapter, task(continuous=True))
    env.reset()
    result = env.step(0, 2)
    assert result.termination is Termination.TERMINAL


def test_close_reaches_the_underlying_environment():
    adapter = FakeAdapter()

    def close():
        adapter.env.closed = True

    adapter.env.close = close
    DeployStepEnv(adapter, task()).close()
    assert adapter.env.closed is True
