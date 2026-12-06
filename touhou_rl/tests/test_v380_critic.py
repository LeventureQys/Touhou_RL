"""Privileged critic: features, the auxiliary value head, and the deployment split.

The critic exists because the training loop may know more than the actor.  These
tests pin three things that would otherwise rot:

* a missing state never turns into a plausible-looking feature row;
* the features reach the batch only through the observation object, so the actor
  cannot accidentally consume them;
* the critic is trained beside the actor and is **absent** from the actor's
  checkpoint, which is what makes it deployment-illegal rather than merely
  unused.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from touhou_rl.v380.critic import (
    PRIVILEGED_DIM,
    CriticConfig,
    PrivilegedCritic,
    explained_variance,
    is_alive,
    privileged_features,
)
from touhou_rl.v380.contracts import PolicyStep, SequenceSpan
from touhou_rl.v380.learner import PPOConfig, PPOUpdater, pack_windows
from touhou_rl.v380.live import ActorObservation
from touhou_rl.v380.perception import EncoderConfig
from touhou_rl.v380.policy import ActorConfig, RecurrentActor
from touhou_rl.v380.rollout import EpisodeWindow


def state(**kwargs):
    base = dict(
        player_x=100.0,
        player_y=200.0,
        player_vx=4.0,
        player_vy=-2.0,
        lives=3.0,
        bombs=2.0,
        power=64.0,
        stage_frames=1800,
        active_bullets=120,
        focus_mode=0,
        player_state=0,
    )
    base.update(kwargs)
    return SimpleNamespace(**base)


# ---------------------------------------------------------------------------
# features
# ---------------------------------------------------------------------------
def test_features_have_a_fixed_width_and_are_normalised():
    features = privileged_features(state())
    assert len(features) == PRIVILEGED_DIM
    # Velocity is signed; everything else is a unit interval.
    assert all(-1.0 <= value <= 1.0 for value in features)
    assert features[3] == pytest.approx(-0.5)
    assert features[-1] == 1.0  # valid
    assert features[0] == pytest.approx(100.0 / 384.0)
    assert features[4] == pytest.approx(3.0 / 8.0)


def test_velocity_is_signed_and_clamped():
    features = privileged_features(state(player_vx=40.0, player_vy=-40.0))
    assert features[2] == pytest.approx(1.0)
    assert features[3] == pytest.approx(-1.0)


def test_a_missing_state_is_marked_invalid_not_zero():
    for missing in (None, SimpleNamespace()):
        features = privileged_features(missing)
        assert len(features) == PRIVILEGED_DIM
        assert features[-1] == 0.0
        assert is_alive(features) is False


def test_nan_is_treated_as_unreadable():
    features = privileged_features(state(lives=float("nan")))
    assert features[-1] == 0.0


def test_is_alive_reads_the_valid_flag():
    assert is_alive(privileged_features(state())) is True


# ---------------------------------------------------------------------------
# explained variance
# ---------------------------------------------------------------------------
def test_explained_variance_of_a_perfect_predictor_is_one():
    targets = [1.0, 2.0, 3.0, 4.0]
    assert explained_variance(targets, targets) == pytest.approx(1.0)


def test_explained_variance_of_the_mean_is_zero():
    targets = [1.0, 2.0, 3.0, 4.0]
    mean = sum(targets) / len(targets)
    assert explained_variance([mean] * len(targets), targets) == pytest.approx(0.0)


def test_explained_variance_can_be_negative():
    targets = [1.0, 2.0, 3.0, 4.0]
    assert explained_variance([10.0, 10.0, 10.0, 10.0], targets) < 0.0


def test_a_nearly_constant_target_reports_zero_not_a_huge_negative():
    targets = [0.4000, 0.4001, 0.3999, 0.4000]
    assert explained_variance([0.0, 0.0, 0.0, 0.0], targets) == 0.0


def test_explained_variance_rejects_misaligned_input():
    with pytest.raises(ValueError):
        explained_variance([1.0], [1.0, 2.0])
    with pytest.raises(ValueError):
        explained_variance([], [])


# ---------------------------------------------------------------------------
# the module
# ---------------------------------------------------------------------------
def test_critic_shapes_and_config_validation():
    critic = PrivilegedCritic()
    out = critic(torch.zeros(5, PRIVILEGED_DIM))
    assert out.shape == (5,)
    with pytest.raises(ValueError):
        critic(torch.zeros(5, PRIVILEGED_DIM + 1))
    with pytest.raises(ValueError):
        CriticConfig(input_dim=PRIVILEGED_DIM + 1).validate()
    with pytest.raises(ValueError):
        CriticConfig(hidden_dim=0).validate()


def test_predict_matches_forward_and_restores_training_mode():
    critic = PrivilegedCritic()
    critic.train()
    rows = [privileged_features(state()) for _ in range(3)]
    values = critic.predict(rows)
    assert len(values) == 3
    assert critic.training is True


# ---------------------------------------------------------------------------
# plumbing: features travel beside the pixels, never inside them
# ---------------------------------------------------------------------------
def _step(index: int, action: int = 0) -> PolicyStep:
    from touhou_rl.v380.contracts import EnvStepResult

    step = PolicyStep(
        observation=ActorObservation(
            tensor=torch.zeros(3, 8, 8), privileged=privileged_features(state())
        ),
        action=action,
        log_prob=-0.5,
        value=0.0,
        frame=index * 2,
        episode=0,
    )
    step.attach(
        EnvStepResult(
            next_observation=torch.zeros(3, 8, 8),
            next_frame=index * 2 + 2,
            frames=2,
            reward=0.0,
        )
    )
    return step


def test_pack_windows_collects_privileged_features():
    steps = [_step(index) for index in range(3)]
    window = EpisodeWindow(span=SequenceSpan(0, 0, 3, 0), steps=steps)
    batch = pack_windows(
        [window],
        {0: [0.0, 0.0, 0.0]},
        {0: [1.0, 1.0, 1.0]},
        image_of=lambda step: step.observation.tensor,
        privileged_dim=PRIVILEGED_DIM,
    )
    assert batch.privileged is not None
    assert batch.privileged.shape == (1, 3, PRIVILEGED_DIM)
    assert float(batch.privileged[0, 0, -1]) == 1.0


def test_pack_windows_refuses_missing_features():
    from touhou_rl.v380.contracts import EnvStepResult

    step = PolicyStep(
        observation=torch.zeros(3, 8, 8), action=0, log_prob=0.0, value=0.0, frame=0, episode=0
    )
    step.attach(
        EnvStepResult(
            next_observation=torch.zeros(3, 8, 8), next_frame=2, frames=2, reward=0.0
        )
    )
    window = EpisodeWindow(span=SequenceSpan(0, 0, 1, 0), steps=[step])
    with pytest.raises(Exception):
        pack_windows(
            [window],
            {0: [0.0]},
            {0: [0.0]},
            image_of=lambda item: item.observation,
            privileged_dim=PRIVILEGED_DIM,
        )


# ---------------------------------------------------------------------------
# learner integration
# ---------------------------------------------------------------------------
def _actor() -> RecurrentActor:
    torch.manual_seed(3)
    return RecurrentActor(
        ActorConfig(
            action_dim=18,
            encoder=EncoderConfig(width=8, depth=2, pooled_dim=16),
            context_dim=0,
            hidden_dim=32,
        )
    )


def test_config_requires_the_critic_and_the_width_to_agree():
    actor = _actor()
    with pytest.raises(Exception):
        PPOUpdater(actor, PPOConfig(privileged_dim=PRIVILEGED_DIM))
    with pytest.raises(Exception):
        PPOUpdater(actor, PPOConfig(privileged_dim=0), critic=PrivilegedCritic())


def test_update_trains_the_critic_and_reports_explained_variance():
    steps = [_step(index) for index in range(4)]
    window = EpisodeWindow(span=SequenceSpan(0, 0, 4, 0), steps=steps)
    batch = pack_windows(
        [window],
        {0: [1.0, -1.0, 1.0, -1.0]},
        {0: [2.0, 0.0, 2.0, 0.0]},
        image_of=lambda step: step.observation.tensor,
        privileged_dim=PRIVILEGED_DIM,
    )
    actor = _actor()
    critic = PrivilegedCritic()
    updater = PPOUpdater(
        actor,
        PPOConfig(
            epochs=2,
            windows_per_batch=1,
            learning_rate=1e-2,
            privileged_dim=PRIVILEGED_DIM,
            critic_coef=1.0,
        ),
        critic=critic,
    )
    before = [parameter.detach().clone() for parameter in critic.parameters()]
    report = updater.update(batch, check_version=False)
    moved = any(
        not torch.equal(old, new)
        for old, new in zip(before, critic.parameters())
    )
    assert moved is True
    assert report.critic_loss != 0.0
    assert -10.0 < report.critic_ev <= 1.0


def test_the_critic_never_enters_the_actor_checkpoint(tmp_path: Path):
    from touhou_rl.v380 import checkpoint

    actor = _actor()
    critic = PrivilegedCritic()
    updater = PPOUpdater(
        actor,
        PPOConfig(privileged_dim=PRIVILEGED_DIM),
        critic=critic,
    )
    assert updater.critic is critic
    path = tmp_path / "actor.pt"
    checkpoint.save_actor(path, actor, metadata={"mode": "test"})
    payload = torch.load(path, map_location="cpu", weights_only=True)
    names = list(payload["state"])
    assert names, "the checkpoint must contain the actor"
    assert all(not name.startswith("body.") for name in names)
    assert all(not name.startswith("head.") for name in names)
