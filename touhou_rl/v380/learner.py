"""Recurrent PPO update for v3.8.0.

This is the learner that consumes :class:`touhou_rl.v380.rollout.EpisodeWindow`.
Four rules are enforced here rather than documented and hoped for:

* **ratio sanity** -- before the update, the model recomputes ``log π(a_t|s_t)``
  on the stored observations.  If that disagrees with the stored ``old_log_prob``
  the rollout and the model are not the same policy (the 2026-11 ``ppo.py`` bug),
  and the update refuses to run.
* **burn-in rows are not supervised** -- they exist only to warm the recurrent
  state, exactly as the window planner intends.
* **clipped surrogate** -- the objective is the clipped one, and the clip
  fraction is reported, not inferred.
* **padding never leaks** -- padded rows and burn-in rows contribute nothing to
  the loss, entropy or the reported statistics.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Iterable, Sequence

import torch
import torch.nn.functional as F

from .contracts import ContractError
from .policy import ActorHidden, RecurrentActor
from .rollout import EpisodeWindow


@dataclass(frozen=True)
class PPOConfig:
    clip: float = 0.2
    epochs: int = 4
    windows_per_batch: int = 2
    learning_rate: float = 3e-4
    entropy_coef: float = 0.01
    value_coef: float = 0.5
    max_grad_norm: float = 0.5
    #: Width of the privileged feature vector; 0 disables the critic.
    privileged_dim: int = 0
    #: Weight of the critic's value loss in the combined objective.
    critic_coef: float = 0.5
    #: Maximum allowed |new logπ − stored logπ| before the update is refused.
    policy_version_tolerance: float = 1e-2

    def validate(self) -> None:
        if not (0.0 < self.clip < 1.0):
            raise ValueError("clip must be in (0, 1)")
        if self.epochs < 1 or self.windows_per_batch < 1:
            raise ValueError("epochs and windows_per_batch must be >= 1")
        if self.learning_rate < 0:
            raise ValueError("learning_rate must be >= 0 (0 measures without moving)")
        if self.policy_version_tolerance <= 0:
            raise ValueError("policy_version_tolerance must be > 0")
        if self.privileged_dim < 0:
            raise ValueError("privileged_dim must be >= 0")
        if self.critic_coef < 0:
            raise ValueError("critic_coef must be >= 0")


@dataclass
class PackedBatch:
    """Padded tensors for one update pass."""

    images: torch.Tensor  # [B,T,C,H,W]
    actions: torch.Tensor  # [B,T] long
    old_log_prob: torch.Tensor  # [B,T]
    advantages: torch.Tensor  # [B,T]
    returns: torch.Tensor  # [B,T]
    valid: torch.Tensor  # [B,T] bool
    reset_mask: torch.Tensor  # [B,T] bool
    #: ``[B,T,context_dim]`` when the actor consumes action history, else None.
    context: torch.Tensor | None = None
    #: ``[B,T,privileged_dim]``: the critic's training-only view, else None.
    privileged: torch.Tensor | None = None

    @property
    def supervised_rows(self) -> int:
        return int(self.valid.sum())

    def to(self, device) -> "PackedBatch":
        return PackedBatch(
            images=self.images.to(device),
            actions=self.actions.to(device),
            old_log_prob=self.old_log_prob.to(device),
            advantages=self.advantages.to(device),
            returns=self.returns.to(device),
            valid=self.valid.to(device),
            reset_mask=self.reset_mask.to(device),
            context=None if self.context is None else self.context.to(device),
            privileged=None if self.privileged is None else self.privileged.to(device),
        )


def pack_windows(
    windows: Sequence[EpisodeWindow],
    advantages: dict[int, Sequence[float]],
    returns: dict[int, Sequence[float]],
    *,
    image_of,
    context_dim: int | None = None,
    privileged_dim: int | None = None,
) -> PackedBatch:
    """Stack windows into padded tensors.

    ``image_of(step)`` returns the actor input for a step (a ``[C,H,W]`` tensor).
    Rows before ``span.burn_in`` and rows past the window are marked invalid.

    ``context_dim`` must match the actor's ``context_dim``: the stored per-step
    history is stacked into ``[B,T,C]`` so training conditions on exactly the
    bytes that sampling did.  Passing ``None`` for an actor that needs history, or
    a dimension for one that does not, is refused rather than zero-filled.
    """
    if not windows:
        raise ContractError("no windows to pack")
    lengths = [len(window.steps) for window in windows]
    steps = max(lengths)
    first_image = image_of(windows[0].steps[0]) if windows[0].steps else None
    if first_image is None:
        raise ContractError("window has no steps")
    shape = first_image.shape
    batch = len(windows)

    images = torch.zeros(batch, steps, *shape, dtype=first_image.dtype)
    actions = torch.zeros(batch, steps, dtype=torch.long)
    old_log_prob = torch.zeros(batch, steps, dtype=torch.float32)
    adv = torch.zeros(batch, steps, dtype=torch.float32)
    ret = torch.zeros(batch, steps, dtype=torch.float32)
    valid = torch.zeros(batch, steps, dtype=torch.bool)
    reset = torch.zeros(batch, steps, dtype=torch.bool)
    context = None
    if context_dim is not None:
        context = torch.zeros(batch, steps, int(context_dim), dtype=torch.float32)
    privileged = None
    if privileged_dim is not None:
        privileged = torch.zeros(batch, steps, int(privileged_dim), dtype=torch.float32)

    for index, window in enumerate(windows):
        episode_adv = advantages[window.span.episode]
        episode_ret = returns[window.span.episode]
        for row in range(len(window.steps)):
            step = window.steps[row]
            absolute = window.span.start + row
            images[index, row] = image_of(step)
            actions[index, row] = int(step.action)
            old_log_prob[index, row] = float(step.log_prob)
            adv[index, row] = float(episode_adv[absolute])
            ret[index, row] = float(episode_ret[absolute])
            valid[index, row] = row >= window.span.burn_in
            reset[index, row] = bool(window.reset_mask[row])
            if context is not None:
                if step.context is None:
                    raise ContractError(
                        f"step at episode {step.episode} frame {step.frame} has no "
                        "action context, but the actor expects one"
                    )
                values = tuple(float(value) for value in step.context)
                if len(values) != context.shape[-1]:
                    raise ContractError(
                        f"context has {len(values)} values, actor expects "
                        f"{context.shape[-1]}"
                    )
                context[index, row] = torch.tensor(values)
            if privileged is not None:
                features = getattr(step.observation, "privileged", None)
                if features is None:
                    raise ContractError(
                        f"step at episode {step.episode} frame {step.frame} has no "
                        "privileged features, but the critic expects them"
                    )
                values = tuple(float(value) for value in features)
                if len(values) != privileged.shape[-1]:
                    raise ContractError(
                        f"privileged features have {len(values)} values, critic "
                        f"expects {privileged.shape[-1]}"
                    )
                privileged[index, row] = torch.tensor(values)
    return PackedBatch(
        images, actions, old_log_prob, adv, ret, valid, reset, context, privileged
    )


def clipped_surrogate(
    ratio: torch.Tensor, advantages: torch.Tensor, clip: float
) -> torch.Tensor:
    """``-min(ratio*A, clip(ratio, 1±c)*A)``, element-wise.

    Split out so the clipping behaviour can be asserted directly instead of being
    inferred from a training curve.
    """
    unclipped = ratio * advantages
    clipped = ratio.clamp(1.0 - clip, 1.0 + clip) * advantages
    return -torch.min(unclipped, clipped)


@dataclass
class UpdateReport:
    epochs: int
    rows: int
    policy_loss: float
    value_loss: float
    entropy: float
    approx_kl: float
    clip_fraction: float
    grad_norm: float
    parameter_delta: float
    version_gap: float
    critic_loss: float = 0.0
    critic_ev: float = 0.0

    def as_dict(self) -> dict:
        return {
            "epochs": self.epochs,
            "rows": self.rows,
            "policyLoss": round(self.policy_loss, 6),
            "valueLoss": round(self.value_loss, 6),
            "entropy": round(self.entropy, 6),
            "approxKl": round(self.approx_kl, 6),
            "clipFraction": round(self.clip_fraction, 4),
            "gradNorm": round(self.grad_norm, 4),
            "parameterDelta": round(self.parameter_delta, 6),
            "versionGap": round(self.version_gap, 6),
            "criticLoss": round(self.critic_loss, 6),
            "criticExplainedVariance": round(self.critic_ev, 4),
        }


class PPOUpdater:
    def __init__(
        self,
        model: RecurrentActor,
        config: PPOConfig | None = None,
        *,
        device="cpu",
        critic=None,
    ) -> None:
        self.model = model
        self.config = config or PPOConfig()
        self.config.validate()
        self.device = torch.device(device)
        self.model.to(self.device)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.config.learning_rate)
        if critic is None and self.config.privileged_dim > 0:
            raise ContractError(
                "privileged_dim > 0 but no critic was supplied: the features would "
                "be packed and never used"
            )
        if critic is not None and self.config.privileged_dim <= 0:
            raise ContractError(
                "a critic was supplied but privileged_dim is 0: the batch carries no "
                "features to train it on"
            )
        self.critic = None if critic is None else critic.to(self.device)
        self.critic_optimizer = (
            None if critic is None else torch.optim.Adam(self.critic.parameters(), lr=self.config.learning_rate)
        )

    # -- policy-version gate --------------------------------------------
    def version_gap(
        self, batch: PackedBatch, strict_mask: torch.Tensor | None = None
    ) -> float:
        """Largest |new logπ − stored logπ| over supervised rows.

        A freshly collected rollout gives a tiny number.  A shifted observation,
        a changed model or a stale checkpoint gives a large one -- which is the
        point of the gate.

        ``strict_mask`` restricts the check to rows whose recurrent state is
        exactly reproducible from the window start (see
        :mod:`touhou_rl.v380.trainer`).  Windows cut out of the middle of an
        episode have a replayed hidden state that legitimately differs from the
        collection-time one, so they are excluded rather than silently tolerated.

        Caveat that matters in practice: while the policy is still nearly
        uniform, ``logπ`` barely depends on the observation, so this gate cannot
        detect misalignment yet.  It becomes informative as soon as the policy is
        input-dependent, which is exactly when a silent misalignment would start
        to poison learning.
        """
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            logits, _values, _hidden = self.model.sequence(
                batch.images, reset_mask=batch.reset_mask, context=batch.context
            )
        self.model.train(was_training)
        log_prob = logits.log_softmax(-1)
        current = log_prob.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        rows = batch.valid if strict_mask is None else batch.valid & strict_mask
        gap = (current - batch.old_log_prob).abs()[rows]
        return float(gap.max()) if gap.numel() else 0.0

    # -- update ----------------------------------------------------------
    def version_gap_checked(
        self, batch: PackedBatch, strict_mask: torch.Tensor | None = None
    ) -> float:
        """Raise unless the batch provably belongs to this model's policy."""
        batch = batch.to(self.device)
        gap = self.version_gap(
            batch, None if strict_mask is None else strict_mask.to(self.device)
        )
        if gap > self.config.policy_version_tolerance:
            raise ContractError(
                f"policy version gap {gap:.4f} exceeds tolerance "
                f"{self.config.policy_version_tolerance}: the stored observations and "
                "log-probabilities do not belong to this model's policy"
            )
        return gap

    def rebase_old_log_probs(
        self, batch: PackedBatch, strict_mask: torch.Tensor | None = None
    ) -> tuple[PackedBatch, float]:
        """Replace the stored reference with one computed under training conditions.

        A window cut out of the middle of an episode replays the recurrence from a
        zero hidden state, so its ``log π`` legitimately differs from the value
        stored while collecting with the full history.  Comparing those two
        numbers inside the PPO ratio would condition the denominator on a state
        the numerator never sees; skipping the rows instead throws away most of a
        long episode.

        The fix used here: recompute the reference with the *same* windows,
        reset mask and context the update will use, and use that as
        ``old_log_prob``.  Rows whose hidden state is exactly reproducible (a
        window that starts at the episode boundary) must still agree with what
        collection stored -- if they do not, the rollout does not belong to this
        model and :class:`ContractError` is raised, exactly as before.

        Returns the rebased batch and the observed ``strict`` disagreement.
        """
        batch = batch.to(self.device)
        if strict_mask is not None:
            strict_mask = strict_mask.to(self.device)
        reference = self._reference_log_probs(batch)
        rows = batch.valid if strict_mask is None else batch.valid & strict_mask
        gap = (reference - batch.old_log_prob).abs()[rows]
        gap_value = float(gap.max()) if gap.numel() else 0.0
        if gap_value > self.config.policy_version_tolerance:
            raise ContractError(
                f"policy version gap {gap_value:.4f} exceeds tolerance "
                f"{self.config.policy_version_tolerance} on reproducible windows: "
                "the stored observations and log-probabilities do not belong to "
                "this model's policy"
            )
        return replace(batch, old_log_prob=reference), gap_value

    def _reference_log_probs(self, batch: PackedBatch) -> torch.Tensor:
        was_training = self.model.training
        self.model.eval()
        with torch.no_grad():
            logits, _values, _hidden = self.model.sequence(
                batch.images, reset_mask=batch.reset_mask, context=batch.context
            )
            log_prob = logits.log_softmax(-1)
            current = log_prob.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        self.model.train(was_training)
        return current

    def update(
        self,
        batch: PackedBatch,
        strict_mask: torch.Tensor | None = None,
        *,
        check_version: bool = True,
    ) -> UpdateReport:
        """One PPO update over ``batch``.

        ``check_version`` compares the stored log-probabilities with the current
        model.  It is valid only while the model still is the one that collected
        the data, so a caller running several minibatches must verify every batch
        *before* the first optimizer step (see
        :func:`touhou_rl.v380.trainer.train_iteration`) and then pass
        ``check_version=False`` for the rest.
        """
        batch = batch.to(self.device)
        if strict_mask is not None:
            strict_mask = strict_mask.to(self.device)
        if batch.supervised_rows == 0:
            raise ContractError("no supervised rows: every row was burn-in or padding")
        gap = self.version_gap(batch, strict_mask) if check_version else 0.0
        if gap > self.config.policy_version_tolerance:
            raise ContractError(
                f"policy version gap {gap:.4f} exceeds tolerance "
                f"{self.config.policy_version_tolerance}: the stored observations and "
                "log-probabilities do not belong to this model's policy"
            )
        before = self._snapshot()
        last = None
        for _epoch in range(self.config.epochs):
            last = self._epoch(batch)
        delta = self._parameter_delta(before)
        assert last is not None
        critic_ev = 0.0
        critic_loss = 0.0
        if self.critic is not None and batch.privileged is not None:
            from .critic import explained_variance

            self.critic.eval()
            with torch.no_grad():
                width = batch.privileged.shape[-1]
                flat = batch.privileged.reshape(-1, width)
                predictions = self.critic(flat).reshape(batch.privileged.shape[:2])
                predictions = predictions[batch.valid]
                targets = batch.returns[batch.valid]
            self.critic.train()
            critic_ev = explained_variance(
                predictions.detach().cpu().tolist(), targets.detach().cpu().tolist()
            )
            critic_loss = float(last["criticLoss"])
        return UpdateReport(
            epochs=self.config.epochs,
            rows=batch.supervised_rows,
            policy_loss=last["policyLoss"],
            value_loss=last["valueLoss"],
            entropy=last["entropy"],
            approx_kl=last["approxKl"],
            clip_fraction=last["clipFraction"],
            grad_norm=last["gradNorm"],
            parameter_delta=delta,
            version_gap=gap,
            critic_loss=critic_loss,
            critic_ev=critic_ev,
        )

    def _epoch(self, batch: PackedBatch) -> dict[str, float]:
        logits, values, _hidden = self.model.sequence(
            batch.images, reset_mask=batch.reset_mask, context=batch.context, checkpoint=True
        )
        log_prob = logits.log_softmax(-1)
        new_log_prob = log_prob.gather(-1, batch.actions.unsqueeze(-1)).squeeze(-1)
        ratio = (new_log_prob - batch.old_log_prob).exp()

        valid = batch.valid
        policy_loss = clipped_surrogate(ratio, batch.advantages, self.config.clip)[valid].mean()

        value_loss = F.mse_loss(values[valid], batch.returns[valid])

        entropy = torch.distributions.Categorical(logits=logits).entropy()
        entropy = entropy[valid].mean()

        loss = (
            policy_loss
            + self.config.value_coef * value_loss
            - self.config.entropy_coef * entropy
        )
        critic_loss = torch.zeros(())
        if self.critic is not None:
            if batch.privileged is None:
                raise ContractError("critic enabled but the batch has no privileged features")
            # The critic is feed-forward over one state at a time; the batch is
            # [B,T,D], so it is flattened and folded back.
            width = batch.privileged.shape[-1]
            flat = batch.privileged.reshape(-1, width)
            critic_values = self.critic(flat).reshape(batch.privileged.shape[:2])
            critic_loss = F.mse_loss(critic_values[valid], batch.returns[valid])
            loss = loss + self.config.critic_coef * critic_loss
        self.optimizer.zero_grad(set_to_none=True)
        if self.critic_optimizer is not None:
            self.critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.model.parameters(), self.config.max_grad_norm
        )
        self.optimizer.step()
        if self.critic_optimizer is not None and self.critic is not None:
            torch.nn.utils.clip_grad_norm_(
                self.critic.parameters(), self.config.max_grad_norm
            )
            self.critic_optimizer.step()

        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - (new_log_prob - batch.old_log_prob))[valid].mean()
            clipped_rows = ((ratio - 1.0).abs() > self.config.clip)[valid]
            clip_fraction = (
                clipped_rows.float().mean() if clipped_rows.numel() else torch.zeros(())
            )
        return {
            "policyLoss": float(policy_loss.detach()),
            "valueLoss": float(value_loss.detach()),
            "entropy": float(entropy.detach()),
            "approxKl": float(approx_kl),
            "clipFraction": float(clip_fraction),
            "gradNorm": float(grad_norm),
            "criticLoss": float(critic_loss.detach()),
        }

    # -- helpers ---------------------------------------------------------
    def critic_predictions(self, batch: PackedBatch) -> list[float]:
        """Critic values for the supervised rows of ``batch`` (no gradients)."""
        if self.critic is None:
            raise ContractError("no critic: the batch has no privileged value to predict")
        if batch.privileged is None:
            raise ContractError("batch carries no privileged features")
        batch = batch.to(self.device)
        width = batch.privileged.shape[-1]
        self.critic.eval()
        with torch.no_grad():
            flat = batch.privileged.reshape(-1, width)
            values = self.critic(flat).reshape(batch.privileged.shape[:2])
            selected = values[batch.valid]
        self.critic.train()
        return selected.detach().cpu().tolist()

    def critic_targets(self, batch: PackedBatch) -> list[float]:
        return batch.returns[batch.valid].detach().cpu().tolist()

    def _snapshot(self) -> dict[str, torch.Tensor]:
        return {
            name: parameter.detach().clone()
            for name, parameter in self.model.named_parameters()
        }

    def _parameter_delta(self, before: dict[str, torch.Tensor]) -> float:
        total = 0.0
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                total += float((parameter.detach() - before[name]).pow(2).sum())
        return total**0.5


def iter_batches(
    windows: Sequence[EpisodeWindow], batch_size: int
) -> Iterable[Sequence[EpisodeWindow]]:
    if batch_size < 1:
        raise ContractError("batch_size must be >= 1")
    ordered = list(windows)
    for start in range(0, len(ordered), batch_size):
        yield ordered[start : start + batch_size]


def initial_hidden(model: RecurrentActor, batch: int, size: tuple[int, int]) -> ActorHidden:
    return model.initial_hidden(batch, size)
