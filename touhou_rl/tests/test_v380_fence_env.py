"""Fence stepping environment tests (no game): fake sampler and session.

The fake reproduces the fence's contract -- one sample per presented frame, the
sampler's ``next()`` acknowledges and thereby advances the game -- so the tests
can pin the two things that matter: the step's frame span comes from the game's
own counter, and a failed check or a short advance is a protocol abort rather
than a recorded decision.
"""

from __future__ import annotations

import pytest

from touhou_rl.v380.contracts import Termination
from touhou_rl.v380.fence_env import FenceStepEnv, keys_for_mask, mask_ok
from touhou_rl.v380.provenance import REQUIRED_CHECKS


class FakeTelemetry:
    def __init__(self, frame, mask, x=100.0):
        self.logic_frame = frame
        self.input_mask = mask
        self.player_x = x
        self.player_state = 0
        self.stage_frames = frame


class FakeState:
    lives = 3
    supervisor_state = 2
    is_demo = False


class FakeSample:
    def __init__(self, frame, mask, *, checks=None, pixels=b"px"):
        self.ticket = frame + 1
        self.telemetry = FakeTelemetry(frame, mask)
        self.state = FakeState()
        self.checks = checks if checks is not None else {n: True for n in REQUIRED_CHECKS}
        self.pixels = pixels


class FakeSampler:
    """Each ``next()`` returns the next presented frame (and acks it)."""

    def __init__(self, *, start_frame=100, fails_at=None, frame_step=1):
        self.frame = start_frame
        self.fails_at = fails_at
        self.frame_step = frame_step
        self.calls = 0
        self.acks = 0

    def next(self, timeout=5.0):
        self.calls += 1
        self.frame += self.frame_step
        checks = None
        if self.fails_at is not None and self.calls == self.fails_at:
            checks = {n: True for n in REQUIRED_CHECKS}
            checks["hold_stable"] = False
        return FakeSample(self.frame, 0, checks=checks)


class FakeKeyboard:
    def __init__(self):
        self.history: list[set[str]] = []
        self.released = 0

    def set_keys(self, keys):
        self.history.append(set(keys))

    def release_all(self):
        self.released += 1


class FakeSession:
    def __init__(self):
        self.keyboard = FakeKeyboard()


def make_env(**kwargs) -> tuple[FenceStepEnv, FakeSampler, FakeSession]:
    sampler = FakeSampler(**kwargs)
    session = FakeSession()
    return FenceStepEnv(session=session, fence=None, sampler=sampler), sampler, session


def test_reset_returns_the_current_frame_and_proven_pixels():
    env, sampler, _ = make_env(start_frame=100)
    observation, frame = env.reset()
    assert frame == 101
    assert observation.pixels_same_frame is True
    assert observation.frame == 101


def test_step_reports_the_games_own_frame_span():
    env, _sampler, _ = make_env(start_frame=100)
    env.reset()  # frame 101
    result = env.step(0, 2)
    assert result.frames == 2
    assert result.next_frame == 103
    assert result.info["advancedFrames"] == 2
    assert result.termination is Termination.NONE


def test_step_sets_the_keys_for_the_requested_candidate():
    env, _sampler, session = make_env(start_frame=100)
    env.reset()
    env.step(3, 1)  # east + shoot
    assert session.keyboard.history[-1] == {"right", "z"}


def test_short_advance_is_a_protocol_abort():
    """A game that advanced fewer frames than asked is not a decision."""
    env, sampler, _ = make_env(start_frame=100, frame_step=1)
    env.reset()
    sampler.frame_step = 1
    # Ask for 2 but make the sampler stall on the second frame.
    original = sampler.next

    def stall(timeout=5.0):
        sampler.frame_step = 0
        return original(timeout)

    sampler.next = stall
    result = env.step(0, 2)
    assert result.termination is Termination.ABORT


def test_failed_check_is_a_protocol_abort():
    from touhou_rl.v380.pixels import PixelError

    env, _sampler, _ = make_env(start_frame=100, fails_at=2)
    env.reset()
    with pytest.raises(PixelError, match="failed checks"):
        env.step(0, 2)


def test_missing_pixels_is_refused():
    from touhou_rl.v380.pixels import PixelError

    env, sampler, _ = make_env(start_frame=100)
    sampler.next = lambda timeout=5.0: FakeSample(101, 0, pixels=None)
    with pytest.raises(PixelError, match="no pixels"):
        env.reset()


def test_masks_and_spans_are_recorded_per_step():
    env, _sampler, _ = make_env(start_frame=100)
    env.reset()
    env.step(3, 2)
    env.step(3, 2)
    assert len(env.masks_seen) == 2
    assert env.frames_advanced == [2, 2]
    assert env.total_steps == 2


def test_mask_ok_requires_every_requested_bit():
    assert mask_ok(0x81, 0x81)
    assert mask_ok(0x81 | 0x100, 0x81)  # extra latched bit tolerated
    assert not mask_ok(0x01, 0x81)  # missing the right key


def test_keys_for_mask_covers_direction_focus_shoot():
    assert keys_for_mask(0x81) == {"right", "z"}
    assert keys_for_mask(0x40 | 0x04) == {"left", "shift"}
    assert keys_for_mask(0x00) == set()
