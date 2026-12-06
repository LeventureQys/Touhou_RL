"""Collection -> window -> update loop for v3.8.0.

This is the only function that should drive training, so that the ordering rules
of :mod:`touhou_rl.v380.driver` and the packing rules of
:mod:`touhou_rl.v380.learner` cannot drift apart between callers.

One recurrent-specific detail is handled explicitly rather than glossed over:
a window cut out of the middle of an episode replays the hidden state from the
window start, so its recomputed ``log π`` differs from what was stored during
collection.  Rather than skipping those rows, the loop rebases the PPO ratio
onto the conditioning the update actually uses, and keeps the old, strict check
for windows that start at an episode boundary, where the two must agree exactly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from .contracts import ContractError
from .driver import Actor, Environment, bootstrap_map, run_episodes
from .learner import PPOConfig, PPOUpdater, UpdateReport, iter_batches, pack_windows
from .rollout import EpisodeWindow, RolloutRecorder, build_windows


@dataclass
class IterationReport:
    episodes: int
    decisions: int
    frames: int
    windows: int
    strict_windows: int
    replayed_windows: int
    supervised_rows: int
    updates: int
    policy_loss: float
    value_loss: float
    entropy: float
    clip_fraction: float
    parameter_delta: float
    #: Largest |recomputed − stored| log π on windows that start at an episode
    #: boundary.  It must be ~0; anything else means the rollout is not this
    #: model's (and :meth:`PPOUpdater.rebase_old_log_probs` would have raised).
    replay_gap: float = 0.0
    #: Privileged critic (0 when disabled).
    critic_loss: float = 0.0
    critic_ev: float = 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "episodes": self.episodes,
            "decisions": self.decisions,
            "frames": self.frames,
            "windows": self.windows,
            "strictWindows": self.strict_windows,
            "replayedWindows": self.replayed_windows,
            "supervisedRows": self.supervised_rows,
            "updates": self.updates,
            "policyLoss": round(self.policy_loss, 6),
            "valueLoss": round(self.value_loss, 6),
            "entropy": round(self.entropy, 6),
            "clipFraction": round(self.clip_fraction, 4),
            "parameterDelta": round(self.parameter_delta, 6),
            "replayGap": round(self.replay_gap, 8),
            "criticLoss": round(self.critic_loss, 6),
            "criticExplainedVariance": round(self.critic_ev, 4),
        }


def collect(
    actor: Actor,
    env: Environment,
    *,
    episodes: int,
    decisions: int,
    frames_per_decision: int = 2,
) -> tuple[RolloutRecorder, list]:
    recorder = RolloutRecorder()
    summaries = run_episodes(
        actor,
        env,
        recorder,
        episodes=episodes,
        decisions=decisions,
        frames_per_decision=frames_per_decision,
    )
    return recorder, summaries


def strict_mask_for(
    windows: Sequence[EpisodeWindow], steps: int, burn_in: int
) -> torch.Tensor:
    """Rows whose hidden state is exactly reproducible from the window start.

    True for a window that begins at the episode start: replaying the recurrence
    from row 0 reproduces the collection-time state for every row.
    """
    mask = torch.zeros(len(windows), steps, dtype=torch.bool)
    for index, window in enumerate(windows):
        if window.span.start == 0:
            mask[index, : len(window.steps)] = True
    return mask


def train_iteration(
    actor: Actor,
    env: Environment,
    updater: PPOUpdater,
    *,
    episodes: int,
    decisions: int,
    seq_len: int,
    burn_in: int,
    gamma_frame: float,
    lam: float,
    frames_per_decision: int = 2,
    image_of: Callable[[Any], torch.Tensor] | None = None,
) -> IterationReport:
    """One collect-then-update pass.  Does not evaluate and does not log to disk."""
    image_of = image_of or (lambda step: getattr(step.observation, "tensor", step.observation))
    recorder, summaries = collect(
        actor,
        env,
        episodes=episodes,
        decisions=decisions,
        frames_per_decision=frames_per_decision,
    )
    if not recorder.steps():
        raise ContractError("no decisions were recorded; check the environment")

    per_episode = recorder.advantages(
        gamma_frame=gamma_frame, lam=lam, bootstrap=bootstrap_map(summaries)
    )
    advantages = {episode: pair[0] for episode, pair in per_episode.items()}
    returns = {episode: pair[1] for episode, pair in per_episode.items()}
    windows = build_windows(recorder.episodes(), length=seq_len, burn_in=burn_in)
    if not windows:
        raise ContractError(
            f"no windows: episodes shorter than burn_in={burn_in} or seq_len={seq_len}"
        )
    steps = max(len(window.steps) for window in windows)
    strict = strict_mask_for(windows, steps, burn_in)

    total_rows = 0
    updates = 0
    policy_losses: list[float] = []
    value_losses: list[float] = []
    entropies: list[float] = []
    clip_fractions: list[float] = []
    deltas: list[float] = []
    critic_losses: list[float] = []

    prepared: list[tuple] = []
    context_dim = int(getattr(getattr(actor, "config", None), "context_dim", 0) or 0)
    privileged_dim = int(getattr(updater.config, "privileged_dim", 0) or 0)
    offset = 0
    for group in iter_batches(windows, updater.config.windows_per_batch):
        batch = pack_windows(
            list(group),
            advantages,
            returns,
            image_of=image_of,
            context_dim=context_dim or None,
            privileged_dim=privileged_dim or None,
        )
        # ``strict`` is laid out over *all* windows, in the same order
        # ``iter_batches`` walks them; each batch must take its own slice, not
        # the first one again.
        width = int(batch.images.shape[1])
        group_strict = strict[offset : offset + len(group), :width]
        offset += len(group)
        # Rebase the ratio denominator onto the conditioning the update actually
        # uses (zero-init windows), and verify that rows whose hidden state is
        # exactly reproducible still match what collection stored.
        batch, replay_gap = updater.rebase_old_log_probs(batch, group_strict)
        prepared.append((batch, group_strict, replay_gap))

    for batch, strict_for_group, _gap in prepared:
        report = updater.update(batch, strict_mask=strict_for_group, check_version=False)
        updates += 1
        total_rows += report.rows
        policy_losses.append(report.policy_loss)
        value_losses.append(report.value_loss)
        entropies.append(report.entropy)
        clip_fractions.append(report.clip_fraction)
        deltas.append(report.parameter_delta)
        critic_losses.append(report.critic_loss)

    def mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    # Explained variance is an *iteration-level* number: within one minibatch the
    # returns of a single episode are almost identical, so a per-batch ratio is
    # dominated by noise (measured: -719 and -2757 on two live batches whose
    # variance was ~3e-5).  Pooling every supervised row of the iteration gives a
    # quantity that can be read.
    critic_ev = 0.0
    if updater.critic is not None and prepared:
        from .critic import explained_variance

        predictions: list[float] = []
        targets: list[float] = []
        for batch, _strict, _gap in prepared:
            predictions.extend(updater.critic_predictions(batch))
            targets.extend(updater.critic_targets(batch))
        critic_ev = explained_variance(predictions, targets)

    return IterationReport(
        episodes=episodes,
        decisions=sum(item.decisions for item in summaries),
        frames=sum(item.frames for item in summaries),
        windows=len(windows),
        strict_windows=sum(1 for window in windows if window.span.start == 0),
        replayed_windows=sum(1 for window in windows if window.span.start != 0),
        supervised_rows=total_rows,
        updates=updates,
        policy_loss=mean(policy_losses),
        value_loss=mean(value_losses),
        entropy=mean(entropies),
        clip_fraction=mean(clip_fractions),
        parameter_delta=sum(deltas),
        replay_gap=max((gap for _batch, _strict, gap in prepared), default=0.0),
        critic_loss=mean(critic_losses),
        critic_ev=critic_ev,
    )


def run_training(
    actor: Actor,
    env: Environment,
    updater: PPOUpdater,
    *,
    iterations: int,
    out_dir,
    save_every: int = 1,
    metadata: Mapping[str, Any] | None = None,
    allow_existing: bool = False,
    **iteration_kwargs: Any,
) -> dict[str, Any]:
    """Run ``iterations`` passes, checkpointing and logging as it goes.

    The output directory must not exist unless ``allow_existing`` is set, and even
    then an ``iterations.jsonl`` already in it is refused: a rerun is a new
    directory, never an overwrite of evidence.  Allowing an existing directory
    exists for one purpose -- a caller that has already written a plan or an
    identity file into it before training.  ``iterations.jsonl`` is flushed per
    line so an interrupted run still leaves the iterations it actually finished.
    """
    import gc
    import json
    from pathlib import Path

    from . import checkpoint as checkpoint_module

    if iterations < 1:
        raise ContractError("iterations must be >= 1")
    if save_every < 0:
        raise ContractError("save_every must be >= 0 (0 disables checkpoints)")
    target = Path(out_dir)
    if target.exists() and not allow_existing:
        raise ContractError(f"{target} exists; choose a new output directory")
    log_path = target / "iterations.jsonl"
    if log_path.exists():
        raise ContractError(f"{log_path} exists; this run already produced evidence")
    target.mkdir(parents=True, exist_ok=True)

    log_path = target / "iterations.jsonl"
    rows: list[dict[str, Any]] = []
    saved: list[dict[str, Any]] = []
    with log_path.open("x", encoding="utf-8") as log:
        for index in range(iterations):
            report = train_iteration(actor, env, updater, **iteration_kwargs)
            row = {"iteration": index, **report.as_dict()}
            rows.append(row)
            log.write(json.dumps(row, ensure_ascii=False) + "\n")
            log.flush()
            if save_every and (index + 1) % save_every == 0:
                path = target / f"actor-iter-{index + 1:04d}.pt"
                record = checkpoint_module.save_actor(
                    path,
                    actor,
                    metadata={"iteration": index + 1, **(metadata or {})},
                )
                saved.append({"iteration": index + 1, **record})
            # A rollout holds every observation and recurrent state it collected.
            # Dropping the reference is not enough on its own: reference cycles
            # keep the CUDA tensors alive until the collector runs, and the next
            # iteration then allocates on top of them.  Measured: without this the
            # second iteration of a 600-decision live run exhausted a 12 GB card.
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    summary = {
        "iterations": iterations,
        "rows": rows,
        "checkpoints": saved,
        "finalParameterDelta": rows[-1].get("parameterDelta") if rows else 0.0,
    }
    (target / "summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary
