"""Recurrent pixel actor for v3.8.0.

Structure (a starting point, not a proven optimum):

* :class:`SpatialEncoder` keeps a /4 feature map; a :class:`ConvGRU` carries the
  spatial memory so a bullet's motion is representable;
* a pooled vector plus an optional context vector feeds a global GRU
  (``hidden=512``) for slow state (phase, resources, own trend);
* heads: 18-way move×focus logits and a scalar value.

The class implements the :class:`touhou_rl.v380.driver.Actor` protocol
(``initial_hidden``/``act``/``value``) so the driver can run it on the live
environment, and it exposes :meth:`sequence` for training, which is tested to
agree with the stepwise path -- a mismatch there is exactly how "training and
inference differ" bugs get in.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint as checkpoint_module

from .perception import ConvGRU, EncoderConfig, SpatialEncoder


@dataclass(frozen=True)
class ActorConfig:
    action_dim: int = 18
    encoder: EncoderConfig = EncoderConfig()
    context_dim: int = 32
    hidden_dim: int = 512

    def validate(self) -> None:
        if self.action_dim < 2:
            raise ValueError("action_dim must be >= 2")
        if self.hidden_dim < 32:
            raise ValueError("hidden_dim must be >= 32")
        if self.context_dim < 0:
            raise ValueError("context_dim must be >= 0")
        self.encoder.validate()


@dataclass
class ActorHidden:
    """Both recurrent states, kept together so a caller cannot mix them up.

    ``None`` means "not materialised yet": the size follows the first feature map
    the actor actually sees, so the environment does not have to know the /4
    geometry and cannot disagree with the model about it.
    """

    conv: torch.Tensor | None = None
    gru: torch.Tensor | None = None

    @property
    def ready(self) -> bool:
        return self.conv is not None and self.gru is not None

    def detach(self) -> "ActorHidden":
        return ActorHidden(
            None if self.conv is None else self.conv.detach(),
            None if self.gru is None else self.gru.detach(),
        )


class RecurrentActor(nn.Module):
    def __init__(self, config: ActorConfig | None = None) -> None:
        super().__init__()
        self.config = config or ActorConfig()
        self.config.validate()
        self.encoder = SpatialEncoder(self.config.encoder)
        self.spatial_memory = ConvGRU(self.encoder.map_channels)
        self.reduce = nn.Sequential(
            nn.Linear(
                self.config.encoder.pooled_dim
                + self.encoder.map_channels
                + self.config.context_dim,
                self.config.hidden_dim,
            ),
            nn.LayerNorm(self.config.hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.global_memory = nn.GRUCell(self.config.hidden_dim, self.config.hidden_dim)
        self.policy_head = nn.Linear(self.config.hidden_dim, self.config.action_dim)
        self.value_head = nn.Linear(self.config.hidden_dim, 1)

    # -- hidden state ----------------------------------------------------
    def initial_hidden(
        self,
        batch: int = 1,
        size: tuple[int, int] | None = None,
        *,
        device=None,
        dtype=None,
    ) -> ActorHidden:
        """Zero state; ``size=None`` materialises lazily from the first input."""
        if size is None:
            return ActorHidden(None, None)
        reference = next(self.parameters())
        conv = self.spatial_memory.initial(
            batch,
            size,
            device=device if device is not None else reference.device,
            dtype=dtype if dtype is not None else reference.dtype,
        )
        gru = torch.zeros(
            batch,
            self.config.hidden_dim,
            device=conv.device,
            dtype=conv.dtype,
        )
        return ActorHidden(conv, gru)

    def _materialise(
        self, feature_map: torch.Tensor, hidden: ActorHidden
    ) -> ActorHidden:
        batch = feature_map.shape[0]
        conv = hidden.conv
        if conv is None:
            conv = self.spatial_memory.initial(
                batch,
                (feature_map.shape[-2], feature_map.shape[-1]),
                device=feature_map.device,
                dtype=feature_map.dtype,
            )
        elif conv.shape[0] != batch:
            raise ValueError("batch size differs between input and hidden state")
        elif (conv.shape[-2], conv.shape[-1]) != (
            feature_map.shape[-2],
            feature_map.shape[-1],
        ):
            raise ValueError(
                "hidden state and feature map disagree about the /4 geometry: "
                f"{tuple(conv.shape)} vs {tuple(feature_map.shape)}"
            )
        gru = hidden.gru
        if gru is None:
            gru = torch.zeros(
                batch, self.config.hidden_dim, device=feature_map.device, dtype=feature_map.dtype
            )
        return ActorHidden(conv, gru)

    # -- one step --------------------------------------------------------
    def _step_tensors(
        self,
        images: torch.Tensor,
        conv_state: torch.Tensor | None,
        gru_state: torch.Tensor | None,
        context: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Tensor-in/tensor-out core, so gradient checkpointing can wrap it."""
        feature_map, pooled = self.encoder(images)
        hidden = self._materialise(feature_map, ActorHidden(conv_state, gru_state))
        assert hidden.conv is not None and hidden.gru is not None
        conv_next = self.spatial_memory(feature_map, hidden.conv)
        spatial_summary = F.adaptive_avg_pool2d(conv_next, 1).flatten(1)
        features = torch.cat([pooled, spatial_summary], dim=1)
        if self.config.context_dim:
            if context is None:
                context = features.new_zeros(features.shape[0], self.config.context_dim)
            if context.shape != (features.shape[0], self.config.context_dim):
                raise ValueError(
                    f"context must be [B,{self.config.context_dim}], got {tuple(context.shape)}"
                )
            features = torch.cat([features, context], dim=1)
        features = self.reduce(features)
        gru_next = self.global_memory(features, hidden.gru)
        logits = self.policy_head(gru_next)
        value = self.value_head(gru_next).squeeze(-1)
        return logits, value, conv_next, gru_next

    def forward_step(
        self,
        images: torch.Tensor,
        hidden: ActorHidden,
        context: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, ActorHidden]:
        if images.ndim != 4:
            raise ValueError(f"expected [B,C,H,W], got {tuple(images.shape)}")
        logits, value, conv_next, gru_next = self._step_tensors(
            images, hidden.conv, hidden.gru, context
        )
        return logits, value, ActorHidden(conv_next, gru_next)

    # -- Actor protocol --------------------------------------------------
    def _device(self):
        return next(self.parameters()).device

    def _batched(self, observation: torch.Tensor) -> torch.Tensor:
        """Accept a single ``[C,H,W]`` observation as well as a batch.

        The live environment hands the driver one frame at a time, so the actor
        must not force every caller to remember the batch dimension.  The frame
        is also moved to the model's device here: the environment produces CPU
        tensors, and a CUDA actor would otherwise fail on the first step.
        """
        if observation.ndim == 3:
            observation = observation.unsqueeze(0)
        return observation.to(device=self._device(), dtype=torch.float32)

    def _context_tensor(self, context, observation: torch.Tensor):
        """Accept a stored tuple (the driver's format) or a ready tensor."""
        if context is None:
            return None
        if not torch.is_tensor(context):
            context = torch.as_tensor(
                list(context), dtype=observation.dtype, device=observation.device
            )
        if context.ndim == 1:
            context = context.unsqueeze(0)
        return context

    def act(self, observation: torch.Tensor, hidden: ActorHidden, context=None):
        observation = self._batched(observation)
        context = self._context_tensor(context, observation)
        # Sampling never needs gradients, and the returned hidden state is stored
        # for every decision of an episode.  Without ``no_grad`` each step's
        # activation graph stays reachable through the next hidden state, so a
        # whole episode's graphs accumulate: measured 26 GiB allocated on a 12 GB
        # card after three 600-decision episodes.  The detach is belt and braces.
        with torch.no_grad():
            logits, value, next_hidden = self.forward_step(observation, hidden, context)
            distribution = torch.distributions.Categorical(logits=logits)
            action = distribution.sample()
            log_prob = distribution.log_prob(action)
        return (
            int(action[0].item()),
            float(log_prob[0].item()),
            float(value[0].item()),
            next_hidden.detach(),
        )

    def value(self, observation: torch.Tensor, hidden: ActorHidden, context=None) -> float:
        observation = self._batched(observation)
        context = self._context_tensor(context, observation)
        with torch.no_grad():
            _logits, value, _next = self.forward_step(observation, hidden, context)
        return float(value[0].item())

    # -- training path ---------------------------------------------------
    def sequence(
        self,
        images: torch.Tensor,
        *,
        reset_mask: torch.Tensor | None = None,
        context: torch.Tensor | None = None,
        hidden: ActorHidden | None = None,
        checkpoint: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, ActorHidden]:
        """``images`` ``[B,T,C,H,W]``; returns logits/values over ``T``.

        ``reset_mask`` ``[B,T]`` is *true* on the first row of a window: the
        hidden state is zeroed there, which is what the recorder's windows mean.

        ``checkpoint=True`` recomputes each step's activations during the
        backward pass instead of storing them.  The v1 smoke test measured
        16.9 GB peak for B=4,T=16 without it, which does not fit this GPU.
        """
        if images.ndim != 5:
            raise ValueError(f"expected [B,T,C,H,W], got {tuple(images.shape)}")
        batch, steps = images.shape[0], images.shape[1]
        if hidden is None:
            hidden = self.initial_hidden(batch)  # sized by the first step
        use_checkpoint = checkpoint and torch.is_grad_enabled()
        logits_out, values_out = [], []
        state = hidden
        for step in range(steps):
            if reset_mask is not None:
                if reset_mask.shape != (batch, steps):
                    raise ValueError(
                        f"reset_mask must be [{batch},{steps}], got {tuple(reset_mask.shape)}"
                    )
                state = ActorHidden(
                    None
                    if state.conv is None
                    else self.spatial_memory.reset_rows(state.conv, reset_mask[:, step]),
                    None
                    if state.gru is None
                    else state.gru * (1.0 - reset_mask[:, step].to(state.gru.dtype)).unsqueeze(-1),
                )
            step_context = None if context is None else context[:, step]
            if use_checkpoint:
                logits, value, conv_next, gru_next = checkpoint_module(
                    self._step_tensors,
                    images[:, step],
                    state.conv,
                    state.gru,
                    step_context,
                    use_reentrant=False,
                )
            else:
                logits, value, conv_next, gru_next = self._step_tensors(
                    images[:, step], state.conv, state.gru, step_context
                )
            state = ActorHidden(conv_next, gru_next)
            logits_out.append(logits)
            values_out.append(value)
        return torch.stack(logits_out, 1), torch.stack(values_out, 1), state
