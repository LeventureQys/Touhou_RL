"""Live-adapter tests with a fake ``Th08Env``.

No game process: the fake reproduces the real env's return signature and the
fields the adapter is allowed to trust (``frames_advanced``, ``frames`` in
``info["state"]``, ``termination_reason``).  These tests pin the two rules most
likely to drift: the frame span comes from the game, and an unexplained end is a
protocol abort rather than a death.
"""

from __future__ import annotations

import pytest

from touhou_rl.v380 import ContractError, EnvStepResult, Termination
from touhou_rl.v380.live import LiveAdapter, LiveObservation, classify_termination


class FakeTh08Env:
    """Same signature as ``Th08Env``: (obs, reward, terminated, truncated, info)."""

    def __init__(self, *, frames_advanced=2, reasons=None, pixels=None) -> None:
        self.frame = 0
        self.reasons = list(reasons or [])
        self.frames_advanced = frames_advanced
        self.pixels = pixels
        self.calls = 0
        self.rendered = 0

    def _obs(self):
        return {"self_feat": [0.0] * 8, "bullets": [], "danger": [[0]]}

    def reset(self):
        self.frame = 0
        return self._obs(), {"state": {"frame": self.frame, "stage": 1}}

    def step(self, action):
        self.calls += 1
        reason = self.reasons.pop(0) if self.reasons else ""
        terminated = reason in {"game over", "left game", "attract demo", "frame stalled"}
        truncated = reason == "max_steps"
        self.frame += self.frames_advanced if not terminated else 0
        info = {
            "state": {"frame": self.frame, "stage": 1, "lives": 3},
            "frames_advanced": self.frames_advanced if not terminated else 0,
        }
        if reason:
            info["termination_reason"] = reason
        return self._obs(), 1.0, terminated, truncated, info

    def render(self):
        self.rendered += 1
        return self.pixels


def test_reset_reports_the_game_frame():
    adapter = LiveAdapter(FakeTh08Env())
    observation, frame = adapter.reset()
    assert frame == 0
    assert isinstance(observation, LiveObservation)
    assert observation.legacy["self_feat"]


def test_frame_span_comes_from_the_game_not_the_request():
    env = FakeTh08Env(frames_advanced=2)
    adapter = LiveAdapter(env)
    adapter.reset()
    result = adapter.step(action=3, frames=4)  # request 4, game advanced 2
    assert isinstance(result, EnvStepResult)
    assert result.frames == 2
    assert result.info["requested_frames"] == 4
    assert result.info["advanced_frames"] == 2


def test_classify_maps_game_over_to_terminal():
    assert classify_termination("game over", terminated=True, truncated=False) is Termination.TERMINAL
    assert classify_termination("frame stalled", terminated=True, truncated=False) is Termination.TERMINAL
    assert classify_termination("max_steps", terminated=False, truncated=True) is Termination.TRUNCATED
    assert classify_termination("", terminated=False, truncated=False) is Termination.NONE


def test_classify_treats_leaving_the_game_as_abort():
    for reason in ("left game", "attract demo", "foreground lost", "capture failed"):
        assert (
            classify_termination(reason, terminated=True, truncated=False)
            is Termination.ABORT
        )


def test_unexplained_termination_is_not_a_death():
    assert (
        classify_termination("something new", terminated=True, truncated=False)
        is Termination.ABORT
    )


def test_zero_advance_without_a_reason_is_an_abort():
    env = FakeTh08Env(frames_advanced=0)
    adapter = LiveAdapter(env)
    adapter.reset()
    result = adapter.step(action=0, frames=2)
    assert result.termination is Termination.ABORT
    assert result.info["termination_reason"] == "no frame advanced"


def test_abort_propagates_through_the_driver():
    from touhou_rl.v380 import ProtocolAbort, RolloutRecorder, run_episode

    class ConstantActor:
        def initial_hidden(self):
            return None

        def act(self, observation, hidden, context=None):
            return 0, 0.0, 0.0, None

        def value(self, observation, hidden, context=None):
            return 0.0

    env = FakeTh08Env(reasons=["left game"])
    recorder = RolloutRecorder()
    with pytest.raises(ProtocolAbort):
        run_episode(ConstantActor(), LiveAdapter(env), recorder, decisions=3)
    assert recorder.steps() == []


def test_pixels_are_never_silently_marked_same_frame():
    env = FakeTh08Env(pixels="frame-bytes")
    adapter = LiveAdapter(env, capture_pixels=True, extract_pixels=True)
    observation, _ = adapter.reset()
    assert observation.pixels == "frame-bytes"
    assert observation.pixels_same_frame is False
    assert "frame fence" in observation.note
    with pytest.raises(ContractError):
        # A LiveObservation claiming pixels without a note is refused outright.
        LiveObservation(frame=0, legacy={}, pixels="x", pixels_same_frame=False).check()


def test_pixels_require_explicit_crop_permission():
    adapter = LiveAdapter(FakeTh08Env(pixels="x"), capture_pixels=True)
    adapter.env.reset()
    with pytest.raises(ContractError):
        adapter._with_pixels(LiveObservation(frame=0, legacy={}))


def test_history_records_every_decision_with_its_frame_span():
    env = FakeTh08Env()
    adapter = LiveAdapter(env)
    adapter.reset()
    adapter.step(1, 2)
    adapter.step(2, 2)
    assert [row["frame"] for row in adapter.history] == [2, 4]
    assert all(row["advanced_frames"] == 2 for row in adapter.history)
    assert all(row["envAction"][1] == 1 for row in adapter.history)  # shoot held on


# ---------------------------------------------------------------------------
# candidate -> env action
# ---------------------------------------------------------------------------
def test_candidate_maps_to_move_and_focus():
    from touhou_rl.v380.live import env_action

    assert env_action(0) == (0, 1, 0, 0)  # idle, unfocused
    assert env_action(3) == (3, 1, 0, 0)  # east
    assert env_action(7) == (7, 1, 0, 0)  # west
    assert env_action(9) == (0, 1, 1, 0)  # idle, focused
    assert env_action(12) == (3, 1, 1, 0)  # east, focused
    assert env_action(17) == (8, 1, 1, 0)  # north-west, focused


def test_candidate_out_of_range_is_refused():
    from touhou_rl.v380.live import env_action

    for bad in (-1, 18, 99):
        with pytest.raises(ContractError):
            env_action(bad)


def test_candidate_from_mask_round_trips_every_candidate():
    from touhou_rl import spec
    from touhou_rl.v380.live import candidate_from_mask, env_action

    for candidate in range(18):
        move, shoot, focus, bomb = env_action(candidate)
        mask = spec.action_to_buttons((move, shoot, focus, bomb))
        recovered, reason = candidate_from_mask(mask)
        assert reason == ""
        assert recovered == candidate


def test_candidate_from_mask_reports_why_it_cannot_map():
    from touhou_rl.v380.live import candidate_from_mask

    # Bomb pressed: the candidate set never bombs.
    assert candidate_from_mask(0x01 | 0x02)[0] is None
    # No shoot: the candidate set always shoots.
    assert candidate_from_mask(0x40)[0] is None
    # Left and right at once.
    assert candidate_from_mask(0x01 | 0x40 | 0x80)[0] is None
    # Up and down at once.
    assert candidate_from_mask(0x01 | 0x10 | 0x20)[0] is None


def test_adapter_feeds_the_mapped_action_to_the_env():
    class RecordingEnv(FakeTh08Env):
        def __init__(self):
            super().__init__()
            self.actions = []

        def step(self, action):
            self.actions.append(action)
            return super().step(action)

    env = RecordingEnv()
    adapter = LiveAdapter(env)
    adapter.reset()
    adapter.step(13, 2)  # focus*9+move -> move 4, focus 1
    assert env.actions == [(4, 1, 1, 0)]


def test_player_state_is_taken_from_the_frame_reader():
    class StatefulEnv(FakeTh08Env):
        class _State:
            player_state = 0

        def __init__(self):
            super().__init__()
            self.last_state = self._State()

    adapter = LiveAdapter(StatefulEnv())
    adapter.reset()
    result = adapter.step(0, 2)
    assert result.info["player_state"] == 0


def test_missing_player_state_is_not_invented():
    adapter = LiveAdapter(FakeTh08Env())  # no last_state attribute at all
    adapter.reset()
    result = adapter.step(0, 2)
    assert "player_state" not in result.info
