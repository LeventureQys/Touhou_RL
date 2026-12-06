"""The event contract: what a death, an abort and a reward are.

These tests exist because the environment used to return ``reward = 0.0`` for
every decision.  A task whose reward is always zero cannot be optimised, and no
amount of model capacity fixes that.  The rules below are the whole contract of
the first real event, so they are pinned here rather than inferred from a run.
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from touhou_rl.v380.task import (
    EventSpec,
    EventTask,
    RewardSpec,
    TaskError,
    survival_return,
)


def state(
    *,
    lives: int = 3,
    player_state: int = 0,
    supervisor_state: int = 2,
    is_demo: bool = False,
    stage_frames: int = 100,
):
    return SimpleNamespace(
        lives=lives,
        player_state=player_state,
        supervisor_state=supervisor_state,
        is_demo=is_demo,
        stage_frames=stage_frames,
    )


def make_task(reward: RewardSpec | None = None, decisions: int = 10) -> EventTask:
    spec = EventSpec(
        scenario_id="practice-stage1-normal",
        stage=1,
        difficulty="normal",
        decisions=decisions,
        period_frames=2,
        reward=reward or RewardSpec(),
    )
    return EventTask(spec)


def test_survival_pays_per_logical_frame():
    task = make_task()
    task.start(state(lives=3, stage_frames=100))
    termination, reward, info = task.classify(state(lives=3, stage_frames=102), frames=2)
    assert termination.value == "none"
    assert reward == pytest.approx(0.001 * 2)
    assert info["died"] is False
    assert info["lives"] == 3


def test_losing_a_life_is_terminal_and_charged_once():
    task = make_task()
    task.start(state(lives=3))
    termination, reward, info = task.classify(state(lives=2), frames=2)
    assert termination.value == "terminal"
    assert info["died"] is True
    assert reward == pytest.approx(0.001 * 2 - 1.0)


def test_entering_the_death_animation_is_terminal_even_before_the_counter_moves():
    task = make_task()
    task.start(state(lives=3, player_state=0))
    termination, _reward, info = task.classify(state(lives=3, player_state=2), frames=2)
    assert termination.value == "terminal"
    assert info["died"] is True


def test_the_same_death_is_not_counted_twice():
    task = make_task()
    task.start(state(lives=3, player_state=2))
    termination, reward, info = task.classify(state(lives=3, player_state=2), frames=2)
    assert termination.value == "none"
    assert info["died"] is False
    assert reward == pytest.approx(0.002)


def test_progress_reward_uses_stage_frames():
    task = make_task(RewardSpec(survive_per_frame=0.0, progress_per_frame=0.01))
    task.start(state(stage_frames=100))
    _termination, reward, _info = task.classify(state(stage_frames=110), frames=2)
    assert reward == pytest.approx(0.1)


def test_progress_never_pays_for_going_backwards():
    task = make_task(RewardSpec(survive_per_frame=0.0, progress_per_frame=0.01))
    task.start(state(stage_frames=110))
    _termination, reward, _info = task.classify(state(stage_frames=100), frames=2)
    assert reward == pytest.approx(0.0)


def test_a_reward_is_clipped():
    task = make_task(
        RewardSpec(survive_per_frame=0.0, death_penalty=100.0, clip=2.0)
    )
    task.start(state(lives=3))
    _termination, reward, _info = task.classify(state(lives=2), frames=2)
    assert reward == pytest.approx(-2.0)


def test_a_positive_reward_is_clipped_too():
    task = make_task(RewardSpec(survive_per_frame=100.0, clip=2.0))
    task.start(state(lives=3))
    _termination, reward, _info = task.classify(state(lives=3), frames=2)
    assert reward == pytest.approx(2.0)


@pytest.mark.parametrize(
    "bad_state, reason",
    [
        (state(supervisor_state=1), "left gameplay"),
        (state(is_demo=True), "attract demo"),
        (SimpleNamespace(lives=3, player_state=0), "supervisor_state"),
        (SimpleNamespace(supervisor_state=2, player_state=0), "lives"),
        (None, "no state"),
    ],
)
def test_unvouched_states_abort_instead_of_scoring(bad_state, reason):
    task = make_task()
    task.start(state())
    termination, reward, info = task.classify(bad_state, frames=2)
    assert termination.value == "abort"
    assert reward == 0.0
    assert reason in info["reason"]


def test_classify_requires_start():
    task = make_task()
    with pytest.raises(TaskError):
        task.classify(state(), frames=2)


def test_start_resets_the_previous_state():
    task = make_task()
    task.start(state(lives=3, stage_frames=100))
    task.classify(state(lives=2), frames=2)
    task.start(state(lives=3, stage_frames=500))
    termination, reward, info = task.classify(state(lives=3, stage_frames=502), frames=2)
    assert termination.value == "none"
    assert info["died"] is False
    assert reward == pytest.approx(0.002)


def test_spec_validation():
    with pytest.raises(TaskError):
        EventSpec(scenario_id="").validate()
    with pytest.raises(TaskError):
        EventSpec(scenario_id="x", decisions=0).validate()
    with pytest.raises(TaskError):
        EventSpec(scenario_id="x", period_frames=0).validate()
    with pytest.raises(TaskError):
        EventSpec(scenario_id="x", difficulty="nightmare").validate()
    with pytest.raises(TaskError):
        EventSpec(scenario_id="x", stage=-1).validate()


def test_spec_describe_and_survival_return():
    spec = EventSpec(scenario_id="e", decisions=300, period_frames=2)
    described = spec.describe()
    assert described["logicalFrames"] == 600
    assert described["reward"]["deathPenalty"] == 1.0
    assert survival_return(spec) == pytest.approx(0.001 * 600)


def test_task_counts_its_decisions():
    task = make_task()
    task.start(state())
    for _ in range(3):
        task.classify(state(), frames=2)
    assert task.decisions == 3


# ---------------------------------------------------------------------------
# continuous play: a death costs, it does not end the run
# ---------------------------------------------------------------------------
def make_continuous(reward: RewardSpec | None = None) -> EventTask:
    spec = EventSpec(
        scenario_id="practice-stage1-normal-continuous",
        stage=1,
        difficulty="normal",
        decisions=2000,
        period_frames=2,
        reward=reward or RewardSpec(),
        death_terminates=False,
    )
    return EventTask(spec)


def test_continuous_death_is_charged_but_not_terminal():
    task = make_continuous()
    task.start(state(lives=3))
    termination, reward, info = task.classify(state(lives=2), frames=2)
    assert termination.value == "none"
    assert info["died"] is True
    assert info["deaths"] == 1
    assert reward == pytest.approx(0.001 * 2 - 1.0)


def test_continuous_dying_animation_does_not_double_charge():
    task = make_continuous()
    task.start(state(lives=3, player_state=0))
    first = task.classify(state(lives=3, player_state=2), frames=2)
    second = task.classify(state(lives=3, player_state=2), frames=2)
    assert first[2]["died"] is False  # the counter has not moved yet
    assert second[2]["died"] is False
    assert first[1] == pytest.approx(0.002)


def test_continuous_run_ends_when_the_lives_are_gone():
    task = make_continuous()
    task.start(state(lives=1))
    termination, reward, info = task.classify(state(lives=0), frames=2)
    # The last life is spent by this death: the run is over.  Terminating any
    # later lets the game restart and reset the logic frame counter mid-episode.
    assert termination.value == "terminal"
    assert info["deaths"] == 1
    assert reward < 0.0  # survival reward minus the death penalty


def test_continuous_still_aborts_on_an_unreadable_state():
    task = make_continuous()
    task.start(state())
    termination, _reward, info = task.classify(state(supervisor_state=7), frames=2)
    assert termination.value == "abort"


def test_continuous_run_ends_when_the_game_leaves_play_as_the_last_life_goes():
    task = make_continuous()
    task.start(state(lives=1))
    termination, reward, info = task.classify(
        state(lives=1, supervisor_state=6), frames=2
    )
    assert termination.value == "terminal"
    assert "run ended" in info["reason"]
    assert reward == pytest.approx(0.002)


def test_leaving_play_with_lives_left_is_still_a_protocol_abort():
    task = make_continuous()
    task.start(state(lives=5))
    termination, _reward, info = task.classify(state(lives=5, supervisor_state=6), frames=2)
    assert termination.value == "abort"


def test_spec_describe_reports_the_death_rule():
    assert EventSpec(scenario_id="e").describe()["deathTerminates"] is True
    assert (
        EventSpec(scenario_id="e", death_terminates=False).describe()["deathTerminates"]
        is False
    )
