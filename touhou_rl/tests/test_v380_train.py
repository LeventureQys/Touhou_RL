"""Training-loop tests: context, the strict-window index, and the round trip.

Three things are pinned here because each of them failed silently before:

* the stored action history reaches the tensor the model is trained on;
* each minibatch takes *its own* slice of the strict mask (the first version
  handed every batch the first batch's slice);
* a checkpoint on disk can be reloaded and reproduce the same decisions.

The environment is a synthetic cue.  Passing these tests says the pipeline is
wired, not that the game is learnable.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from touhou_rl.v380 import EnvStepResult, Termination
from touhou_rl.v380.context import CONTEXT_DIM, ActionContext
from touhou_rl.v380.critic import PRIVILEGED_DIM
from touhou_rl.v380.contracts import PolicyStep, SequenceSpan
from touhou_rl.v380.learner import PPOConfig, PPOUpdater, pack_windows
from touhou_rl.v380.perception import EncoderConfig
from touhou_rl.v380.policy import ActorConfig, RecurrentActor
from touhou_rl.v380.rollout import EpisodeWindow, RolloutRecorder, build_windows
from touhou_rl.v380.trainer import collect, run_training, train_iteration

SHAPE = (3, 16, 16)
CLASSES = 3


class CueEnv:
    """One colour channel marks the correct action; reward is +1 or -1."""

    def __init__(self, *, horizon: int = 12, seed: int = 0) -> None:
        self.horizon = int(horizon)
        self.generator = torch.Generator().manual_seed(int(seed))
        self.target = 0
        self.count = 0
        self.frame = 0

    def _image(self) -> torch.Tensor:
        image = torch.zeros(*SHAPE)
        image[self.target] = 1.0
        return image

    def reset(self):
        self.target = int(torch.randint(0, CLASSES, (1,), generator=self.generator))
        self.count = 0
        self.frame = 0
        return self._image(), self.frame

    def step(self, action, frames):
        correct = int(action) % CLASSES == self.target
        reward = 1.0 if correct else -1.0
        self.count += 1
        self.frame += int(frames)
        termination = Termination.NONE
        next_value = None
        if self.count >= self.horizon:
            termination = Termination.TRUNCATED
            next_value = 0.0
        return EnvStepResult(
            next_observation=self._image(),
            next_frame=self.frame,
            frames=int(frames),
            reward=reward,
            termination=termination,
            next_value=next_value,
        )


def actor(context_dim: int = CONTEXT_DIM) -> RecurrentActor:
    torch.manual_seed(7)
    return RecurrentActor(
        ActorConfig(
            action_dim=18,
            encoder=EncoderConfig(width=8, depth=2, pooled_dim=16),
            context_dim=context_dim,
            hidden_dim=32,
        )
    )


def updater_for(model: RecurrentActor, **kwargs) -> PPOUpdater:
    options = {"epochs": 1, "windows_per_batch": 2, "learning_rate": 3e-4}
    options.update(kwargs)
    return PPOUpdater(model, PPOConfig(**options), device="cpu")


# ---------------------------------------------------------------------------
# context
# ---------------------------------------------------------------------------
def test_action_context_is_empty_at_episode_start():
    context = ActionContext()
    vector = context.vector(period_frames=2)
    assert len(vector) == CONTEXT_DIM == 19
    assert all(value == 0.0 for value in vector)


def test_action_context_encodes_the_previous_action_and_span():
    context = ActionContext()
    context.update(5, 2)
    vector = context.vector(period_frames=2)
    assert vector[5] == 1.0
    assert vector[18] == pytest.approx(1.0)
    context.update(0, 4)
    vector = context.vector(period_frames=2)
    assert vector[0] == 1.0
    assert vector[18] == pytest.approx(2.0)


def test_action_context_rejects_impossible_values():
    context = ActionContext()
    with pytest.raises(ValueError):
        context.update(18, 2)
    with pytest.raises(ValueError):
        context.update(0, -1)


def test_context_reaches_the_packed_batch():
    model = actor()
    env = CueEnv(horizon=6)
    recorder, _summaries = collect(model, env, episodes=1, decisions=6)
    steps = recorder.steps()

    # Episode start has no history; every later row names the action it followed.
    assert all(value == 0.0 for value in steps[0].context)
    for previous, current in zip(steps, steps[1:]):
        assert current.context[previous.action] == 1.0

    advantages = {0: [0.0] * len(steps)}
    returns = {0: [0.0] * len(steps)}
    windows = build_windows(recorder.episodes(), length=3, burn_in=1)
    batch = pack_windows(
        windows,
        advantages,
        returns,
        image_of=lambda step: step.observation,
        context_dim=CONTEXT_DIM,
    )
    assert batch.context is not None
    assert batch.context.shape == (len(windows), 3, CONTEXT_DIM)
    assert batch.context[0, 0].sum() == 0.0
    assert batch.context[0, 1, steps[0].action] == 1.0


def test_a_missing_context_is_refused_not_zero_filled():
    step = PolicyStep(
        observation=torch.zeros(*SHAPE), action=0, log_prob=0.0, value=0.0, frame=0, episode=0
    )
    step.attach(
        EnvStepResult(
            next_observation=torch.zeros(*SHAPE), next_frame=2, frames=2, reward=0.0
        )
    )
    window = EpisodeWindow(span=SequenceSpan(0, 0, 1, 0), steps=[step])
    with pytest.raises(Exception):
        pack_windows(
            [window],
            {0: [0.0]},
            {0: [0.0]},
            image_of=lambda item: item.observation,
            context_dim=CONTEXT_DIM,
        )


def test_a_context_of_the_wrong_width_is_refused():
    step = PolicyStep(
        observation=torch.zeros(*SHAPE),
        action=0,
        log_prob=0.0,
        value=0.0,
        frame=0,
        episode=0,
        context=(1.0, 2.0, 3.0),
    )
    step.attach(
        EnvStepResult(
            next_observation=torch.zeros(*SHAPE), next_frame=2, frames=2, reward=0.0
        )
    )
    window = EpisodeWindow(span=SequenceSpan(0, 0, 1, 0), steps=[step])
    with pytest.raises(Exception):
        pack_windows(
            [window],
            {0: [0.0]},
            {0: [0.0]},
            image_of=lambda item: item.observation,
            context_dim=CONTEXT_DIM,
        )


# ---------------------------------------------------------------------------
# strict-window bookkeeping
# ---------------------------------------------------------------------------
def _collect_long_episode(model, *, decisions: int = 12):
    env = CueEnv(horizon=decisions)
    recorder, summaries = collect(model, env, episodes=1, decisions=decisions)
    return recorder, summaries


def test_each_batch_takes_its_own_strict_slice(monkeypatch):
    """A deliberately wrong stored log-prob on mid-episode windows must survive.

    The rows are only ever used as a *reference*; a window that starts in the
    middle of an episode replays from zero, so it must not be gated against the
    collection-time value.  The bug this pins is concrete: with
    ``strict[:len(group)]`` the second batch re-used the first batch's mask, so
    the mid-episode window was gated and the update refused.
    """
    from touhou_rl.v380 import trainer as trainer_module

    real_collect = trainer_module.collect

    def corrupted_collect(*args, **kwargs):
        recorder, summaries = real_collect(*args, **kwargs)
        for episode_steps in recorder.episodes().values():
            for step in episode_steps[4:]:  # rows of the mid-episode windows
                step.log_prob = -50.0
        return recorder, summaries

    monkeypatch.setattr(trainer_module, "collect", corrupted_collect)

    model = actor()
    env = CueEnv(horizon=12)
    report = train_iteration(
        model,
        env,
        updater_for(model),
        episodes=1,
        decisions=12,
        seq_len=4,
        burn_in=1,
        gamma_frame=0.9995,
        lam=0.95,
        image_of=lambda step: step.observation,
    )
    assert report.windows == 3
    assert report.strict_windows == 1
    assert report.replayed_windows == 2
    assert report.supervised_rows > 0
    # The strict window still agreed with collection, so the gate stayed at zero.
    assert report.replay_gap < 1e-4


def test_a_wrong_stored_log_prob_on_a_strict_window_is_still_refused(monkeypatch):
    from touhou_rl.v380 import trainer as trainer_module

    real_collect = trainer_module.collect

    def corrupted_collect(*args, **kwargs):
        recorder, summaries = real_collect(*args, **kwargs)
        for episode_steps in recorder.episodes().values():
            # Row 0 is burn-in and never supervised; row 1 is the first
            # supervised row of the strict window, so corrupting it must be seen.
            episode_steps[1].log_prob = -50.0
        return recorder, summaries

    monkeypatch.setattr(trainer_module, "collect", corrupted_collect)

    model = actor()
    with pytest.raises(Exception):
        train_iteration(
            model,
            CueEnv(horizon=12),
            updater_for(model),
            episodes=1,
            decisions=12,
            seq_len=4,
            burn_in=1,
            gamma_frame=0.9995,
            lam=0.95,
            image_of=lambda step: step.observation,
        )


def test_rebase_conditions_the_ratio_on_the_training_replay():
    model = actor()
    recorder, summaries = _collect_long_episode(model)
    windows = build_windows(recorder.episodes(), length=4, burn_in=1)
    steps = recorder.steps()
    advantages = {0: [0.0] * len(steps)}
    returns = {0: [0.0] * len(steps)}
    batch = pack_windows(
        windows,
        advantages,
        returns,
        image_of=lambda step: step.observation,
        context_dim=CONTEXT_DIM,
    )
    updater = updater_for(model)
    strict = torch.zeros(len(windows), 4, dtype=torch.bool)
    strict[0, :] = True  # only the window that starts at the episode boundary
    rebased, gap = updater.rebase_old_log_probs(batch, strict)
    assert gap < 1e-4
    reference = updater._reference_log_probs(rebased)  # noqa: SLF001 - the same routine
    assert torch.allclose(
        rebased.old_log_prob[rebased.valid], reference[rebased.valid], atol=1e-5
    )


# ---------------------------------------------------------------------------
# observation conversion
# ---------------------------------------------------------------------------
class _LiveEnv:
    """Minimal environment that reports ``LiveObservation`` like the fence does."""

    def __init__(self, *, proven: bool = True, horizon: int = 3) -> None:
        import numpy as np

        from touhou_rl.v380.live import LiveObservation
        from touhou_rl.v380.pixels import PLAYFIELD_HEIGHT, PLAYFIELD_WIDTH

        self.LiveObservation = LiveObservation
        self.shape = (PLAYFIELD_HEIGHT, PLAYFIELD_WIDTH, 3)
        self.pixels = np.zeros(self.shape, dtype=np.uint8)
        self.pixels[:, :, 1] = 17  # not a uniform frame
        self.proven = proven
        self.horizon = horizon
        self.count = 0
        self.frame = 0

    def _observation(self):
        from touhou_rl.v380.critic import privileged_features

        return self.LiveObservation(
            frame=self.frame,
            legacy={},
            pixels=self.pixels,
            pixels_same_frame=self.proven,
            note="" if self.proven else "test: unproven frame",
            # This fake has no game state, which is exactly the "unreadable"
            # case: the row is present but marked invalid.
            privileged=privileged_features(None),
        )

    def reset(self):
        self.count = 0
        self.frame = 0
        return self._observation(), self.frame

    def step(self, action, frames):
        self.count += 1
        self.frame += int(frames)
        termination = Termination.TRUNCATED if self.count >= self.horizon else Termination.NONE
        return EnvStepResult(
            next_observation=self._observation(),
            next_frame=self.frame,
            frames=int(frames),
            reward=0.5,
            termination=termination,
            next_value=0.0 if termination is Termination.TRUNCATED else None,
        )


def test_tensor_env_converts_observations_and_keeps_the_result():
    from touhou_rl.v380.pixels import TensorObservationEnv

    inner = _LiveEnv(horizon=2)
    env = TensorObservationEnv(inner)
    observation, frame = env.reset()
    assert frame == 0
    # The actor only ever sees ``.tensor``; the privileged row rides beside it.
    assert tuple(observation.tensor.shape) == (3, inner.shape[0], inner.shape[1])

    result = env.step(1, 2)
    assert result.reward == 0.5
    assert result.termination is Termination.NONE
    assert tuple(result.next_observation.tensor.shape) == (
        3,
        inner.shape[0],
        inner.shape[1],
    )

    final = env.step(1, 2)
    assert final.termination is Termination.TRUNCATED
    assert final.next_value == 0.0


def test_tensor_env_carries_privileged_state_beside_the_pixels():
    from touhou_rl.v380.pixels import TensorObservationEnv

    env = TensorObservationEnv(_LiveEnv(horizon=1))
    observation, _frame = env.reset()
    assert observation.privileged is not None
    assert len(observation.privileged) == PRIVILEGED_DIM
    assert observation.privileged[-1] == 0.0  # test env reports no game state


def test_tensor_env_refuses_unproven_pixels():
    from touhou_rl.v380.pixels import PixelError, TensorObservationEnv

    env = TensorObservationEnv(_LiveEnv(proven=False))
    with pytest.raises(PixelError):
        env.reset()


def test_tensor_env_close_forwards():
    from touhou_rl.v380.pixels import TensorObservationEnv

    class Closable(_LiveEnv):
        closed = False

        def close(self):
            self.closed = True

    inner = Closable()
    TensorObservationEnv(inner).close()
    assert inner.closed is True


# ---------------------------------------------------------------------------
# end to end
# ---------------------------------------------------------------------------
def test_train_save_reload_and_reevaluate(tmp_path: Path):
    model = actor()
    env = CueEnv(horizon=6)
    updater = updater_for(model, windows_per_batch=1)
    out = tmp_path / "run"
    summary = run_training(
        model,
        env,
        updater,
        iterations=1,
        out_dir=out,
        save_every=1,
        metadata={"mode": "test"},
        episodes=1,
        decisions=6,
        seq_len=3,
        burn_in=1,
        gamma_frame=0.9995,
        lam=0.95,
        frames_per_decision=2,
        image_of=lambda step: step.observation,
    )

    assert summary["iterations"] == 1
    row = summary["rows"][0]
    assert row["windows"] == 2
    assert row["strictWindows"] == 1
    assert row["replayedWindows"] == 1
    assert row["updates"] >= 1
    assert row["replayGap"] < 1e-4
    assert (out / "iterations.jsonl").is_file()
    assert len((out / "iterations.jsonl").read_text(encoding="utf-8").splitlines()) == 1

    checkpoint_path = out / "actor-iter-0001.pt"
    assert checkpoint_path.is_file()

    from touhou_rl.v380 import checkpoint as checkpoint_module

    reloaded, metadata = checkpoint_module.load_actor(checkpoint_path)
    assert metadata["mode"] == "test"
    assert metadata["stateSha256"] == summary["checkpoints"][0]["stateSha256"]

    # The reloaded weights reproduce the saved ones exactly.
    original = {name: tensor.detach() for name, tensor in model.state_dict().items()}
    for name, tensor in reloaded.state_dict().items():
        assert torch.equal(tensor, original[name]), name

    # And they can drive a full episode without any training state attached.
    from touhou_rl.v380.driver import run_episode

    recorder = RolloutRecorder()
    run_episode(
        reloaded,
        CueEnv(horizon=6, seed=99),
        recorder,
        decisions=6,
        frames_per_decision=2,
    )
    assert len(recorder.steps()) == 6
    assert all(step.result is not None for step in recorder.steps())


def test_run_training_refuses_to_reuse_a_finished_directory(tmp_path: Path):
    out = tmp_path / "again"
    out.mkdir()
    (out / "iterations.jsonl").write_text("", encoding="utf-8")
    model = actor()
    with pytest.raises(Exception):
        run_training(
            model,
            CueEnv(horizon=4),
            updater_for(model),
            iterations=1,
            out_dir=out,
            episodes=1,
            decisions=4,
            seq_len=2,
            burn_in=1,
            gamma_frame=0.9995,
            lam=0.95,
            image_of=lambda step: step.observation,
        )
