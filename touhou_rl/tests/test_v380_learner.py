"""Learner tests: advantage direction, version gate, burn-in, clipping, end-to-end.

The end-to-end test is deliberately tiny and synthetic: it proves the plumbing
(driver -> recorder -> windows -> update) can move a policy toward a higher
return.  It is **not** evidence that the game is learnable.
"""

from __future__ import annotations

import pytest
import torch

from touhou_rl.v380 import ContractError, EnvStepResult, PolicyStep, Termination
from touhou_rl.v380.learner import PPOConfig, PPOUpdater, pack_windows
from touhou_rl.v380.perception import EncoderConfig
from touhou_rl.v380.policy import ActorConfig, RecurrentActor
from touhou_rl.v380.rollout import EpisodeWindow
from touhou_rl.v380.contracts import SequenceSpan

torch.manual_seed(3)
SHAPE = (3, 32, 32)


def build_model() -> RecurrentActor:
    torch.manual_seed(3)
    return RecurrentActor(
        ActorConfig(
            action_dim=18,
            encoder=EncoderConfig(width=8, depth=2, pooled_dim=16),
            context_dim=0,
            hidden_dim=32,
        )
    )


def make_steps(episode: int, count: int, actions, images):
    steps = []
    frame = 0
    for index in range(count):
        step = PolicyStep(
            observation=images[index],
            action=int(actions[index]),
            log_prob=0.0,
            value=0.0,
            frame=frame,
            episode=episode,
        )
        step.attach(EnvStepResult(None, next_frame=frame + 2, frames=2, reward=0.0,
                                  termination=Termination.NONE))
        steps.append(step)
        frame += 2
    return steps


def make_window(
    episode: int,
    *,
    actions,
    images,
    burn_in: int = 1,
    advantages=None,
    returns=None,
):
    steps = make_steps(episode, len(actions), actions, images)
    span = SequenceSpan(episode=episode, start=0, length=len(steps), burn_in=burn_in)
    window = EpisodeWindow(span=span, steps=steps)
    adv = advantages if advantages is not None else [0.0] * len(steps)
    ret = returns if returns is not None else [0.0] * len(steps)
    return window, {episode: adv}, {episode: ret}


def refresh_old_logp(model: RecurrentActor, batch) -> None:
    """Simulate re-collecting the rollout with the current policy."""
    model.eval()
    with torch.no_grad():
        logits, _v, _h = model.sequence(batch.images, reset_mask=batch.reset_mask)
    batch.old_log_prob = (
        logits.log_softmax(-1).gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1).clone()
    )
    model.train()


def test_pack_marks_burn_in_and_padding_unupervised():
    images_a = torch.rand(4, *SHAPE)
    images_b = torch.rand(2, *SHAPE)
    window_a, adv_a, ret_a = make_window(0, actions=[1] * 4, images=images_a, burn_in=1,
                                         advantages=[0.5] * 4, returns=[1.0] * 4)
    window_b, adv_b, ret_b = make_window(1, actions=[2] * 2, images=images_b, burn_in=1,
                                         advantages=[0.5] * 2, returns=[1.0] * 2)
    batch = pack_windows(
        [window_a, window_b],
        {**adv_a, **adv_b},
        {**ret_a, **ret_b},
        image_of=lambda step: step.observation,
    )
    assert batch.images.shape == (2, 4, *SHAPE)
    assert batch.supervised_rows == 3 + 1  # (4-1) + (2-1)
    assert batch.valid[0].tolist() == [False, True, True, True]
    assert batch.valid[1].tolist() == [False, True, False, False]


def test_positive_advantage_moves_the_policy_toward_that_action():
    model = build_model()
    image = torch.rand(*SHAPE)
    window, adv, ret = make_window(0, actions=[5, 5], images=[image, image], burn_in=0,
                                   advantages=[1.0, 1.0], returns=[0.0, 0.0])
    batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
    refresh_old_logp(model, batch)

    with torch.no_grad():
        before = model.forward_step(batch.images[:, 1], model.initial_hidden(1, (8, 8)))[0][0, 5]

    updater = PPOUpdater(model, PPOConfig(learning_rate=3e-3, epochs=4, clip=0.2))
    updater.update(batch)

    with torch.no_grad():
        after = model.forward_step(batch.images[:, 1], model.initial_hidden(1, (8, 8)))[0][0, 5]
    assert float(after) > float(before), "a positive advantage must raise that logit"


def test_negative_advantage_moves_away():
    model = build_model()
    image = torch.rand(*SHAPE)
    window, adv, ret = make_window(0, actions=[7, 7], images=[image, image], burn_in=0,
                                   advantages=[-1.0, -1.0], returns=[0.0, 0.0])
    batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
    refresh_old_logp(model, batch)

    with torch.no_grad():
        before = model.forward_step(batch.images[:, 1], model.initial_hidden(1, (8, 8)))[0][0, 7]
    PPOUpdater(model, PPOConfig(learning_rate=3e-3, epochs=4)).update(batch)
    with torch.no_grad():
        after = model.forward_step(batch.images[:, 1], model.initial_hidden(1, (8, 8)))[0][0, 7]
    assert float(after) < float(before)


def test_burn_in_rows_do_not_enter_the_loss():
    """Changing an action on a burn-in row must not change the objective."""

    def loss_for(burn_in_action: int) -> float:
        model = build_model()
        images = [torch.rand(*SHAPE) for _ in range(3)]
        window, adv, ret = make_window(
            0,
            actions=[burn_in_action, 4, 4],
            images=images,
            burn_in=1,
            advantages=[0.0, 1.0, 1.0],
            returns=[0.0, 0.0, 0.0],
        )
        batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
        refresh_old_logp(model, batch)
        updater = PPOUpdater(model, PPOConfig(learning_rate=0.0, epochs=1))
        return updater.update(batch).policy_loss

    assert loss_for(0) == pytest.approx(loss_for(9), abs=1e-6)


def test_stale_observations_are_refused():
    """The concrete ppo.py bug: store s_{t+1} while keeping a_t's log-prob.

    Note on sensitivity: while the policy is near-uniform, ``logπ`` is almost
    independent of the observation, so the gate only becomes informative once the
    policy is input-dependent.  The test therefore trains briefly first, which is
    also the regime where the old bug would have started to matter.
    """
    model = build_model()
    images = [torch.rand(*SHAPE) for _ in range(3)]
    window, adv, ret = make_window(0, actions=[1, 1, 1], images=images, burn_in=0,
                                   advantages=[1.0] * 3, returns=[0.0] * 3)
    batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
    refresh_old_logp(model, batch)
    PPOUpdater(model, PPOConfig(learning_rate=3e-3, epochs=4)).update(batch)

    # Re-collect with the *current* policy, then shift the observations by one
    # decision -- exactly what storing s_{t+1} alongside a_t does.
    refresh_old_logp(model, batch)
    shifted = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
    shifted.images = batch.images.roll(1, dims=1)
    shifted.old_log_prob = batch.old_log_prob.clone()
    updater = PPOUpdater(model)
    assert updater.version_gap(shifted) > updater.config.policy_version_tolerance
    with pytest.raises(ContractError, match="policy version gap"):
        updater.update(shifted)


def test_all_burn_in_is_refused():
    model = build_model()
    images = [torch.rand(*SHAPE) for _ in range(2)]
    window, adv, ret = make_window(0, actions=[0, 0], images=images, burn_in=2,
                                   advantages=[0.0, 0.0], returns=[0.0, 0.0])
    with pytest.raises(ContractError):
        batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
        PPOUpdater(model).update(batch)


def test_clipped_surrogate_uses_the_pessimistic_bound():
    """PPO's ``min`` is one-sided; the test pins which side is capped.

    * ``A > 0``: gain is capped at ``1 + clip`` but a small ratio is *not* rescued
      (``-min(ratio, 1+clip)``).
    * ``A < 0``: the penalty is capped at ``1 - clip`` (``-min(ratio, 1-clip)``
      with a negative advantage, i.e. the larger product wins).

    Getting this backwards is a common way to "improve" a policy by accident.
    """
    from touhou_rl.v380.learner import clipped_surrogate

    advantages = torch.tensor([1.0, 1.0, -1.0, -1.0])
    clip = 0.2
    ratio = torch.tensor([3.0, 0.1, 3.0, 0.1])
    loss = clipped_surrogate(ratio, advantages, clip)

    assert float(loss[0]) == pytest.approx(-1.2)  # A>0, big ratio -> capped gain
    assert float(loss[1]) == pytest.approx(-0.1)  # A>0, small ratio -> not rescued
    assert float(loss[2]) == pytest.approx(3.0)  # A<0, big ratio -> not rescued
    assert float(loss[3]) == pytest.approx(0.8)  # A<0, small ratio -> capped penalty

    inside = clipped_surrogate(torch.tensor([1.1, 0.9]), torch.tensor([1.0, 1.0]), clip)
    assert float(inside[0]) == pytest.approx(-1.1)
    assert float(inside[1]) == pytest.approx(-0.9)


def test_clip_fraction_is_reported_when_ratios_are_large():
    model = build_model()
    images = [torch.rand(*SHAPE) for _ in range(2)]
    window, adv, ret = make_window(0, actions=[3, 3], images=images, burn_in=0,
                                   advantages=[1.0, 1.0], returns=[0.0, 0.0])
    batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
    refresh_old_logp(model, batch)
    updater = PPOUpdater(
        model, PPOConfig(epochs=1, learning_rate=1e-3, clip=0.01,
                         policy_version_tolerance=100.0)
    )
    report = updater.update(batch)
    assert 0.0 <= report.clip_fraction <= 1.0


def test_update_changes_parameters_and_is_reproducible():
    def run_once() -> float:
        model = build_model()
        image = torch.rand(*SHAPE)
        window, adv, ret = make_window(0, actions=[1, 2], images=[image, image], burn_in=0,
                                       advantages=[1.0, -1.0], returns=[0.0, 0.0])
        batch = pack_windows([window], adv, ret, image_of=lambda step: step.observation)
        refresh_old_logp(model, batch)
        report = PPOUpdater(model, PPOConfig(learning_rate=1e-3, epochs=2)).update(batch)
        return report.parameter_delta

    first, second = run_once(), run_once()
    assert first > 0.0
    assert first == pytest.approx(second, rel=1e-9)


def test_learner_can_fit_a_tiny_bandit():
    """End-to-end plumbing check: three images, one correct action each."""
    torch.manual_seed(21)
    model = build_model()
    updater = PPOUpdater(model, PPOConfig(learning_rate=3e-3, epochs=4, entropy_coef=0.0))

    images = [torch.full(SHAPE, fill_value=float(i) / 3.0) + 0.05 * torch.rand(*SHAPE)
              for i in range(3)]
    correct = [0, 1, 2]
    windows, adv_maps, ret_maps = [], {}, {}
    for index in range(3):
        window, adv, ret = make_window(
            index,
            actions=[correct[index], correct[index]],
            images=[images[index], images[index]],
            burn_in=0,
            advantages=[1.0, 1.0],
            returns=[1.0, 1.0],
        )
        windows.append(window)
        adv_maps.update(adv)
        ret_maps.update(ret)

    def accuracy() -> float:
        hits = 0
        with torch.no_grad():
            for index in range(3):
                batch = pack_windows(
                    [windows[index]],
                    adv_maps,
                    ret_maps,
                    image_of=lambda step: step.observation,
                )
                logits, _v, _h = model.sequence(batch.images)
                if int(logits[0, 0].argmax()) == correct[index]:
                    hits += 1
        return hits / 3.0

    before = accuracy()
    for _ in range(40):
        for window in windows:
            batch = pack_windows(
                [window], adv_maps, ret_maps, image_of=lambda step: step.observation
            )
            refresh_old_logp(model, batch)
            updater.update(batch)
    after = accuracy()
    assert after > before
    assert after >= 2 / 3, f"bandit fit stalled: before={before} after={after}"
