"""Contracts and rollout tests for v3.8.0.

These run without the game, without torch and without numpy: they pin the
bookkeeping that the 2026-11 review found violated (post-step observations used
as ``s_t``, one-frame latency assumed, truncation treated as death, unexecuted
steps trained on).
"""

from __future__ import annotations

import pytest

from touhou_rl.v380 import (
    ActuationModel,
    ContractError,
    EnvStepResult,
    PolicyStep,
    RolloutRecorder,
    Termination,
    build_windows,
    discount_for,
    gae,
    group_by_episode,
    hidden_reset_mask,
    iter_batches,
    normalise,
    plan_sequences,
)
from touhou_rl.v380.contracts import MASK_LATENCY_FRAMES, MOVE_LATENCY_FRAMES


def step(frame, action=0, value=0.0, log_prob=0.0):
    return {"obs": frame}, action


def result(next_frame, frames, reward=0.0, termination=Termination.NONE, next_value=None):
    return EnvStepResult(
        next_observation=("obs", next_frame),
        next_frame=next_frame,
        frames=frames,
        reward=reward,
        termination=termination,
        next_value=next_value,
    )


# ---------------------------------------------------------------------------
# actuation latency
# ---------------------------------------------------------------------------
def test_measured_latency_constants_are_two_frames():
    assert MASK_LATENCY_FRAMES == 1
    assert MOVE_LATENCY_FRAMES == 2


def test_mask_and_displacement_are_one_frame_apart():
    model = ActuationModel()
    model.request(10, 4)
    assert model.mask_at(11) == 4
    assert model.mask_at(12) == 4
    assert model.applied_at(12) == 4
    with pytest.raises(ContractError):
        model.applied_at(11)  # the old action still displaces at F+1


def test_reversal_keeps_the_old_direction_for_one_frame():
    model = ActuationModel()
    model.request(0, 4)  # right, in force well before the change
    model.request(10, 6)  # left, requested at frame 10
    assert model.mask_at(10) == 4  # mask still old during the request frame
    assert model.mask_at(11) == 6  # mask switches one frame later
    assert model.applied_at(11) == 4  # displacement is still the old direction
    assert model.applied_at(12) == 6  # displacement switches two frames later


def test_unrecorded_frame_is_an_error_not_a_hold():
    model = ActuationModel()
    model.request(5, 0)
    # A later frame is legitimately "still held"; a frame before any request is
    # unknown and must never be read as a hold.
    assert model.mask_at(40) == 0
    with pytest.raises(ContractError):
        model.mask_at(3)


def test_conflicting_request_for_same_frame_is_refused():
    model = ActuationModel()
    model.request(3, 1)
    model.request(3, 1)  # idempotent re-record is fine
    with pytest.raises(ContractError):
        model.request(3, 2)


def test_effective_frame_and_hold_runs():
    model = ActuationModel()
    requests = [model.request(0, 0), model.request(10, 4), model.request(20, 0)]
    assert model.effective_frame(requests[1]) == 12
    runs = model.hold_frames(requests)
    assert runs[:2] == [10, 10]
    assert runs[-1] == -1  # open-ended: the future is not "zero frames"


# ---------------------------------------------------------------------------
# discount and advantages
# ---------------------------------------------------------------------------
def test_discount_uses_real_frame_span():
    assert discount_for(0.9995, 2) == pytest.approx(0.9995**2)
    assert discount_for(0.9995, 4) == pytest.approx(0.9995**4)
    with pytest.raises(ContractError):
        discount_for(0.99, 0)


def test_hold_is_held_not_re_requested_every_frame():
    model = ActuationModel()
    model.request(0, 3)
    assert model.mask_at(2) == 3
    assert model.applied_at(40) == 3  # still held at a much later frame
    assert model.hold_frames([model.request(0, 3)]) == [-1]


def test_gae_reduces_to_textbook_on_one_frame_steps():
    rewards = [0.0, 0.0, 1.0]
    values = [0.5, 0.5, 0.5]
    frames = [1, 1, 1]
    terms = [Termination.NONE, Termination.NONE, Termination.TERMINAL]
    advantages, returns = gae(rewards, values, frames, terms, gamma_frame=0.9, lam=1.0)
    gamma = 0.9
    delta_2 = 1.0 - 0.5
    delta_1 = 0.0 + gamma * 0.5 - 0.5
    delta_0 = 0.0 + gamma * 0.5 - 0.5
    assert advantages[2] == pytest.approx(delta_2)
    assert advantages[1] == pytest.approx(delta_1 + gamma * delta_2)
    assert advantages[0] == pytest.approx(delta_0 + gamma * advantages[1])
    assert returns[0] == pytest.approx(advantages[0] + values[0])


def test_gae_terminal_does_not_bootstrap():
    advantages, _ = gae(
        [1.0],
        [0.3],
        [2],
        [Termination.TERMINAL],
        gamma_frame=0.9,
        lam=0.95,
        last_value=999.0,  # must be ignored for a real terminal
    )
    assert advantages[0] == pytest.approx(1.0 - 0.3)


def test_gae_truncation_bootstraps_from_next_state():
    advantages, _ = gae(
        [0.0],
        [0.3],
        [2],
        [Termination.TRUNCATED],
        gamma_frame=0.9,
        lam=1.0,
        last_value=0.5,
    )
    assert advantages[0] == pytest.approx(0.9**2 * 0.5 - 0.3)


def test_gae_rejects_protocol_abort():
    with pytest.raises(ContractError):
        gae(
            [0.0],
            [0.0],
            [2],
            [Termination.ABORT],
            gamma_frame=0.99,
            lam=0.95,
        )


def test_gae_requires_aligned_arrays():
    with pytest.raises(ContractError):
        gae([0.0, 0.0], [0.0], [2, 2], [Termination.NONE, Termination.NONE],
            gamma_frame=0.99, lam=0.95)


def test_gae_lam_zero_is_the_one_step_delta():
    advantages, _ = gae(
        [1.0, 2.0],
        [0.1, 0.2],
        [2, 2],
        [Termination.NONE, Termination.TERMINAL],
        gamma_frame=0.99,
        lam=0.0,
    )
    assert advantages[0] == pytest.approx(1.0 + 0.99**2 * 0.2 - 0.1)
    assert advantages[1] == pytest.approx(2.0 - 0.2)


def test_normalise_constant_advantages_gives_zeros():
    assert normalise([3.0, 3.0, 3.0]) == [0.0, 0.0, 0.0]
    scaled = normalise([0.0, 2.0])
    assert sum(scaled) == pytest.approx(0.0)
    assert abs(scaled[0]) == pytest.approx(abs(scaled[1]))


# ---------------------------------------------------------------------------
# step contracts
# ---------------------------------------------------------------------------
def test_frame_bookkeeping_is_checked_on_attach():
    item = PolicyStep(observation=("obs", 10), action=3, log_prob=0.0,
                      value=0.0, frame=10, episode=0)
    with pytest.raises(ContractError):
        item.attach(result(next_frame=13, frames=2))
    item.attach(result(next_frame=12, frames=2))
    assert item.frames == 2


def test_unexecuted_step_refuses_to_report_a_duration():
    item = PolicyStep(observation=None, action=0, log_prob=0.0, value=0.0,
                      frame=0, episode=0)
    with pytest.raises(ContractError):
        _ = item.frames


def test_step_result_requires_positive_frames():
    with pytest.raises(ContractError):
        result(next_frame=2, frames=0)


def test_frames_must_be_an_int_like_positive_count():
    with pytest.raises(ContractError):
        EnvStepResult(next_observation=None, next_frame=2, frames=-2, reward=0.0)


# ---------------------------------------------------------------------------
# recorder
# ---------------------------------------------------------------------------
def make_run(frames_per_step=2, count=4, episode=0, terminations=None):
    """Record ``count`` decisions of ``frames_per_step`` logical frames each."""
    recorder = RolloutRecorder()
    frame = 0
    for index in range(count):
        termination = Termination.NONE
        if terminations is not None:
            termination = terminations[index]
        obs = ("obs", frame)
        item = recorder.begin(
            observation=obs, frame=frame, action=index % 18, log_prob=-0.1, value=0.5
        )
        outcome = result(
            next_frame=frame + frames_per_step,
            frames=frames_per_step,
            reward=0.0,
            termination=termination,
            next_value=0.2 if termination is Termination.TRUNCATED else None,
        )
        recorder.commit(item, outcome)
        frame += frames_per_step
    return recorder


def test_recorder_stores_s_t_not_the_post_step_observation():
    recorder = make_run(count=3)
    rows = recorder.flat_dataset(gamma_frame=0.999, lam=0.95, bootstrap={0: 0.0})
    for index, row in enumerate(rows):
        assert row["observation"] == ("obs", index * 2)
        assert row["next_observation"] == ("obs", index * 2 + 2)


def test_recorder_rejects_non_contiguous_decisions():
    recorder = RolloutRecorder()
    first = recorder.begin(observation=None, frame=0, action=0, log_prob=0.0, value=0.0)
    recorder.commit(first, result(next_frame=2, frames=2))
    stray = recorder.begin(observation=None, frame=9, action=0, log_prob=0.0, value=0.0)
    with pytest.raises(ContractError):
        recorder.commit(stray, result(next_frame=11, frames=2))


def test_recorder_drops_protocol_aborts():
    recorder = RolloutRecorder()
    item = recorder.begin(observation=None, frame=0, action=0, log_prob=0.0, value=0.0)
    with pytest.raises(ContractError):
        recorder.commit(item, result(next_frame=2, frames=2, termination=Termination.ABORT))
    assert recorder.steps() == []


def test_terminal_advances_the_episode_and_orphans_the_old_step():
    recorder = RolloutRecorder()
    first = recorder.begin(observation=("obs", 0), frame=0, action=0, log_prob=0.0, value=0.0)
    recorder.commit(first, result(next_frame=2, frames=2))
    # A step created before the terminal belongs to the finished episode, even
    # though it has not been committed yet.
    pending = recorder.begin(observation=("obs", 2), frame=2, action=1, log_prob=0.0, value=0.0)
    closing = recorder.begin(observation=("obs", 2), frame=2, action=0, log_prob=0.0, value=0.0)
    recorder.commit(closing, result(next_frame=4, frames=2, termination=Termination.TERMINAL))
    assert recorder.episode == 1
    with pytest.raises(ContractError):
        recorder.commit(pending, result(next_frame=4, frames=2))
    fresh = recorder.begin(observation=("obs", 0), frame=0, action=0, log_prob=0.0, value=0.0)
    recorder.commit(fresh, result(next_frame=2, frames=2))
    assert len(recorder.steps()) == 3


def test_cut_episode_requires_explicit_bootstrap():
    recorder = make_run(count=3)
    with pytest.raises(ContractError):
        recorder.advantages(gamma_frame=0.999, lam=0.95)
    per_episode = recorder.advantages(
        gamma_frame=0.999, lam=0.95, bootstrap={0: 0.7}
    )
    assert len(per_episode[0][0]) == 3


def test_truncated_episode_without_next_value_is_refused():
    recorder = RolloutRecorder()
    item = recorder.begin(observation=None, frame=0, action=0, log_prob=0.0, value=0.1)
    recorder.commit(item, result(next_frame=2, frames=2, termination=Termination.TRUNCATED))
    with pytest.raises(ContractError):
        recorder.advantages(gamma_frame=0.99, lam=0.95)


def test_truncated_episode_uses_the_stored_next_value():
    recorder = RolloutRecorder()
    item = recorder.begin(observation=None, frame=0, action=0, log_prob=0.0, value=0.1)
    recorder.commit(
        item,
        result(next_frame=2, frames=2, termination=Termination.TRUNCATED, next_value=0.2),
    )
    per_episode = recorder.advantages(gamma_frame=0.99, lam=0.95)
    assert per_episode[0][0][0] == pytest.approx(0.99**2 * 0.2 - 0.1)


def test_episode_grouping_rejects_a_gap():
    steps = [
        _executed(frame=0, next_frame=2),
        _executed(frame=5, next_frame=7),
    ]
    with pytest.raises(ContractError):
        group_by_episode(steps)


def _executed(frame, next_frame, episode=0):
    item = PolicyStep(observation=("obs", frame), action=0, log_prob=0.0,
                      value=0.0, frame=frame, episode=episode)
    item.attach(result(next_frame=next_frame, frames=next_frame - frame))
    return item


# ---------------------------------------------------------------------------
# sequences
# ---------------------------------------------------------------------------
def test_plan_sequences_never_crosses_an_episode():
    episodes = {0: list(range(10)), 1: list(range(3))}
    spans = plan_sequences(episodes, length=6, burn_in=2)
    for span in spans:
        assert span.start + span.length <= len(episodes[span.episode])
        assert span.burn_in < span.length
    assert {span.episode for span in spans} == {0, 1}


def test_short_episode_yields_no_window_when_it_cannot_cover_burn_in():
    spans = plan_sequences({0: [0, 1]}, length=8, burn_in=2)
    assert spans == []


def test_window_shorter_than_length_is_kept_whole():
    spans = plan_sequences({0: list(range(5))}, length=8, burn_in=2)
    assert len(spans) == 1
    assert (spans[0].start, spans[0].length, spans[0].burn_in) == (0, 5, 2)


def test_tail_window_is_kept_only_if_it_teaches_something():
    spans = plan_sequences({0: list(range(14))}, length=6, burn_in=2)
    # 14 rows: 0-5, 6-11, and a 2-row tail that equals the burn-in -> dropped.
    assert [(s.start, s.length) for s in spans] == [(0, 6), (6, 6)]
    longer = plan_sequences({0: list(range(15))}, length=6, burn_in=2)
    assert [(s.start, s.length) for s in longer] == [(0, 6), (6, 6), (12, 3)]


def test_burn_in_must_be_smaller_than_length():
    with pytest.raises(ContractError):
        plan_sequences({0: list(range(10))}, length=4, burn_in=4)


def test_reset_mask_marks_only_the_first_row_of_each_window():
    episodes = {0: list(range(10))}
    spans = plan_sequences(episodes, length=5, burn_in=2)
    masks = hidden_reset_mask(spans, episodes)
    assert len(masks) == len(spans)
    for mask in masks:
        assert mask[0] is True
        assert not any(mask[1:])


def test_build_windows_and_batches_keep_row_order():
    recorder = make_run(count=12)
    episodes = recorder.episodes()
    windows = build_windows(episodes, length=5, burn_in=2)
    assert windows
    for window in windows:
        assert window.steps[0].frame == window.span.start * 2
        assert window.reset_mask[0] is True
    batches = iter_batches(windows, batch_size=2)
    assert sum(len(batch) for batch in batches) == len(windows)


def test_iter_batches_rejects_zero_batch():
    with pytest.raises(ContractError):
        iter_batches([], batch_size=0)
