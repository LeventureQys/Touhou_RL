"""Model tests for v3.8.0 (CPU only, tiny tensors).

The important invariant here is that :meth:`RecurrentActor.sequence` agrees with
the stepwise :meth:`RecurrentActor.act` path.  If those two drift, training and
inference are computing different functions -- the class of bug this version is
trying to eliminate before any training happens.
"""

from __future__ import annotations

import pytest
import torch

from touhou_rl.v380.perception import ConvGRU, EncoderConfig, SpatialEncoder
from touhou_rl.v380.policy import ActorConfig, ActorHidden, RecurrentActor

torch.manual_seed(7)


def small_config(**overrides) -> ActorConfig:
    encoder = EncoderConfig(in_channels=3, width=8, depth=3, pooled_dim=32)
    defaults = dict(action_dim=18, encoder=encoder, context_dim=4, hidden_dim=64)
    defaults.update(overrides)
    return ActorConfig(**defaults)


@pytest.fixture(scope="module")
def actor() -> RecurrentActor:
    torch.manual_seed(7)
    return RecurrentActor(small_config())


def test_encoder_shapes_at_quarter_resolution():
    encoder = SpatialEncoder(EncoderConfig(in_channels=3, width=8, depth=3, pooled_dim=32))
    images = torch.rand(2, 3, 96, 112)
    feature_map, pooled = encoder(images)
    assert feature_map.shape == (2, encoder.map_channels, 24, 28)  # /4 of 96x112
    assert pooled.shape == (2, 32)


def test_encoder_accepts_batch_one():
    encoder = SpatialEncoder(EncoderConfig(in_channels=3, width=8, depth=3, pooled_dim=32))
    feature_map, pooled = encoder(torch.rand(1, 3, 64, 64))
    assert feature_map.shape[0] == 1 and pooled.shape[0] == 1


def test_act_does_not_retain_a_graph_across_steps():
    """Collection must not build an autograd graph per decision.

    The returned hidden state is stored for every decision of an episode, so a
    retained graph keeps the whole rollout's activations alive.  Measured on the
    real machine: three 600-decision episodes exhausted a 12 GB card with 26 GiB
    reported as allocated.
    """
    model = RecurrentActor(small_config(context_dim=0))
    hidden = model.initial_hidden()
    observation = torch.zeros(3, 32, 32)
    for _ in range(4):
        _action, _log_prob, _value, hidden = model.act(observation, hidden, context=None)
        assert hidden.conv is not None and hidden.gru is not None
        assert hidden.conv.grad_fn is None
        assert hidden.conv.requires_grad is False
        assert hidden.gru.grad_fn is None
        assert hidden.gru.requires_grad is False


def test_encoder_rejects_bad_rank_and_config():
    with pytest.raises(ValueError):
        SpatialEncoder(EncoderConfig(width=8)).forward(torch.rand(3, 64, 64))
    with pytest.raises(ValueError):
        EncoderConfig(depth=9).validate()


def test_conv_gru_reset_zeros_marked_rows():
    gru = ConvGRU(4)
    hidden = torch.ones(3, 4, 2, 2)
    mask = torch.tensor([True, False, True])
    out = gru.reset_rows(hidden, mask)
    assert out[0].abs().sum() == 0 and out[2].abs().sum() == 0
    assert out[1].sum() == hidden[1].sum()


def test_actor_step_shapes_and_protocol(actor):
    images = torch.rand(1, 3, 96, 112)
    hidden = actor.initial_hidden(1, (24, 28))
    logits, value, next_hidden = actor.forward_step(images, hidden)
    assert logits.shape == (1, 18)
    assert value.shape == (1,)
    assert next_hidden.conv.shape == hidden.conv.shape
    action, log_prob, value_scalar, hidden_after = actor.act(images, hidden)
    assert isinstance(action, int) and 0 <= action < 18
    assert isinstance(log_prob, float) and log_prob <= 0.0
    assert isinstance(value_scalar, float)
    assert hidden_after.gru.shape == (1, 64)


def test_actor_value_matches_forward_step(actor):
    images = torch.rand(1, 3, 96, 112)
    hidden = actor.initial_hidden(1, (24, 28))
    _logits, value, _ = actor.forward_step(images, hidden)
    assert actor.value(images, hidden) == pytest.approx(float(value[0].detach()), abs=1e-6)


def test_sequence_agrees_with_the_stepwise_path(actor):
    torch.manual_seed(11)
    steps = 5
    images = torch.rand(2, steps, 3, 96, 112)
    hidden = actor.initial_hidden(2, (24, 28))

    sequence_logits, sequence_values, _ = actor.sequence(images, hidden=hidden)

    state = hidden
    step_logits, step_values = [], []
    for step in range(steps):
        logits, value, state = actor.forward_step(images[:, step], state)
        step_logits.append(logits)
        step_values.append(value)
    assert torch.allclose(sequence_logits, torch.stack(step_logits, 1), atol=1e-5)
    assert torch.allclose(sequence_values, torch.stack(step_values, 1), atol=1e-5)


def test_reset_mask_restarts_the_state(actor):
    torch.manual_seed(13)
    steps = 3
    images = torch.rand(1, steps, 3, 96, 112)
    mask = torch.tensor([[True, True, False]])
    reset_logits, _values, _ = actor.sequence(images, reset_mask=mask)

    fresh = actor.initial_hidden(1, (24, 28))
    first_logits, _v, _h = actor.forward_step(images[:, 1], fresh)
    # Row 1 is marked as a window start, so it must equal a fresh run on that row.
    assert torch.allclose(reset_logits[:, 1], first_logits, atol=1e-5)
    # Row 0 is not equal to that fresh run: the mask really changed the history.
    assert not torch.allclose(reset_logits[:, 0], first_logits, atol=1e-5)


def test_context_changes_the_output(actor):
    images = torch.rand(1, 3, 96, 112)
    hidden = actor.initial_hidden(1, (24, 28))
    with_zero = actor.forward_step(images, hidden, torch.zeros(1, 4))[0]
    with_one = actor.forward_step(images, hidden, torch.ones(1, 4))[0]
    assert not torch.allclose(with_zero, with_one)


def test_hidden_detach_keeps_shapes(actor):
    hidden = actor.initial_hidden(2, (24, 28))
    detached = hidden.detach()
    assert isinstance(detached, ActorHidden)
    assert detached.conv.shape == hidden.conv.shape


def test_batch_size_mismatch_is_refused(actor):
    hidden = actor.initial_hidden(2, (24, 28))
    with pytest.raises(ValueError):
        actor.forward_step(torch.rand(1, 3, 96, 112), hidden)


def test_parameter_count_is_in_a_sane_range(actor):
    total = sum(parameter.numel() for parameter in actor.parameters())
    assert 10_000 < total < 1_000_000


def test_checkpointed_sequence_agrees_with_the_plain_one(actor):
    torch.manual_seed(17)
    images = torch.rand(2, 4, 3, 96, 112)
    hidden = actor.initial_hidden(2, (24, 28))
    plain, _v, _h = actor.sequence(images, hidden=hidden)
    checkpointed, _v2, _h2 = actor.sequence(images, hidden=hidden, checkpoint=True)
    assert torch.allclose(plain, checkpointed, atol=1e-5)


def test_checkpointing_still_produces_gradients(actor):
    """Checkpointing must not silently produce a model that never learns.

    The images are leaves without ``requires_grad`` -- exactly the training case
    -- so this fails loudly if the reentrant variant is used by mistake.
    """
    actor.zero_grad(set_to_none=True)
    images = torch.rand(1, 3, 3, 96, 112)  # no requires_grad, as in training
    logits, values, _ = actor.sequence(images, checkpoint=True)
    (logits.mean() + values.mean()).backward()
    grads = [
        parameter.grad is not None
        for parameter in actor.encoder.stem.parameters()
    ] + [parameter.grad is not None for parameter in actor.spatial_memory.parameters()]
    assert any(grads), "checkpointed sequence produced no gradients at all"
    actor.zero_grad(set_to_none=True)
