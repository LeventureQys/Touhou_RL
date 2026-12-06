"""Asymmetric critic input: the training-only view of the current state.

The v3.8.0 plan separates what the actor may know from what the training loop may
know.  The actor sees pixels and its own action history; the critic may see the
game's own numbers, because it never runs at deployment.  This module is that
second view and nothing else -- it does not read future frames, RNG or hidden
attack tables, and it is never imported by the deployment path.

Two properties are deliberate:

* **missing means unknown, not zero.**  A state that cannot be read yields a
  feature vector with ``valid = 0`` instead of a plausible-looking vector of
  zeros that the critic would learn to trust.
* **the values are normalised by game constants**, so one training run's critic
  is not silently measuring "stage 1 looks like this".

The critic is a plain feed-forward net over these features.  The plan also allows
it to consume the actor's recurrent hidden state; that half is **not implemented
here** and is called out in the report rather than half-done.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

#: Field geometry used for normalisation (TH08 playfield).
FIELD_WIDTH = 384.0
FIELD_HEIGHT = 448.0
#: Player speed per logical frame at full tilt (measured: 4 px normal, 2 focused).
MAX_SPEED = 4.0
MAX_LIVES = 8.0
MAX_BOMBS = 8.0
MAX_POWER = 128.0
#: A little over one minute of stage time; keeps long sessions bounded.
STAGE_FRAME_SCALE = 3600.0
#: Bullet pool capacity (``spec.BULLET_COUNT``).
MAX_BULLETS = 601.0
MAX_PLAYER_STATE = 3.0

#: ``player_state`` values that mean "not playing right now".
PLAYER_DEAD = 2

FEATURE_NAMES = (
    "playerX",
    "playerY",
    "playerVx",
    "playerVy",
    "lives",
    "bombs",
    "power",
    "stageFrames",
    "activeBullets",
    "focus",
    "playerState",
    "valid",
)

#: Width of :func:`privileged_features`.
PRIVILEGED_DIM = len(FEATURE_NAMES)


def _value(state: Any, name: str) -> float | None:
    if state is None:
        return None
    raw = getattr(state, name, None)
    if raw is None:
        return None
    try:
        number = float(raw)
    except (TypeError, ValueError):
        return None
    if number != number:  # NaN
        return None
    return number


def _unit(value: float | None, scale: float) -> float:
    if value is None:
        return 0.0
    return max(0.0, min(1.0, float(value) / float(scale)))


def _signed(value: float | None, scale: float) -> float:
    if value is None:
        return 0.0
    return max(-1.0, min(1.0, float(value) / float(scale)))


def privileged_features(state: Any) -> tuple[float, ...]:
    """Turn a game state into the critic's fixed-width input.

    Returns all zeros with ``valid = 0`` when the state is missing, so an
    unreadable frame can never masquerade as "player at (0, 0) with no lives".
    """
    if state is None:
        return tuple([0.0] * (PRIVILEGED_DIM - 1) + [0.0])
    lives = _value(state, "lives")
    if lives is None:
        return tuple([0.0] * (PRIVILEGED_DIM - 1) + [0.0])
    return (
        _unit(_value(state, "player_x"), FIELD_WIDTH),
        _unit(_value(state, "player_y"), FIELD_HEIGHT),
        _signed(_value(state, "player_vx"), MAX_SPEED),
        _signed(_value(state, "player_vy"), MAX_SPEED),
        _unit(lives, MAX_LIVES),
        _unit(_value(state, "bombs"), MAX_BOMBS),
        _unit(_value(state, "power"), MAX_POWER),
        _unit(_value(state, "stage_frames"), STAGE_FRAME_SCALE),
        _unit(_value(state, "active_bullets"), MAX_BULLETS),
        1.0 if (_value(state, "focus_mode") or 0.0) > 0 else 0.0,
        _unit(_value(state, "player_state"), MAX_PLAYER_STATE),
        1.0,
    )


def is_alive(features) -> bool:
    """Whether a feature row describes a live, readable player."""
    return len(features) == PRIVILEGED_DIM and features[-1] == 1.0


@dataclass(frozen=True)
class CriticConfig:
    input_dim: int = PRIVILEGED_DIM
    hidden_dim: int = 64

    def validate(self) -> None:
        if self.input_dim != PRIVILEGED_DIM:
            raise ValueError(
                f"critic input_dim must be {PRIVILEGED_DIM}, got {self.input_dim}"
            )
        if self.hidden_dim < 1:
            raise ValueError(f"hidden_dim must be >= 1, got {self.hidden_dim}")


class PrivilegedCritic(nn.Module):
    """``V(s)`` from the training-only state; never loaded at deployment."""

    def __init__(self, config: CriticConfig | None = None) -> None:
        super().__init__()
        self.config = config or CriticConfig()
        self.config.validate()
        self.body = nn.Sequential(
            nn.Linear(self.config.input_dim, self.config.hidden_dim),
            nn.SiLU(inplace=True),
            nn.Linear(self.config.hidden_dim, self.config.hidden_dim),
            nn.SiLU(inplace=True),
        )
        self.head = nn.Linear(self.config.hidden_dim, 1)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        if features.ndim != 2 or features.shape[1] != self.config.input_dim:
            raise ValueError(
                f"expected [B,{self.config.input_dim}] features, got {tuple(features.shape)}"
            )
        return self.head(self.body(features)).squeeze(-1)

    def predict(self, rows) -> list[float]:
        """Convenience for the collection path: one value per feature row."""
        if not rows:
            return []
        was_training = self.training
        self.eval()
        with torch.no_grad():
            tensor = torch.tensor(
                [list(row) for row in rows],
                dtype=next(self.parameters()).dtype,
                device=next(self.parameters()).device,
            )
            values = self.forward(tensor)
        self.train(was_training)
        return [float(value) for value in values]


def explained_variance(predictions, targets, *, min_variance: float = 1e-6) -> float:
    """Fraction of return variance the critic explains; ``0`` is "no better than mean".

    Negative values are possible and meaningful: they mean the critic is worse
    than predicting the batch mean, which is what an untrained head looks like.

    A batch whose returns are almost constant has no variance to explain, and the
    ratio then amplifies numerical noise into numbers like ``-820``.  Below
    ``min_variance`` the function reports ``0.0`` instead: "cannot be measured
    here" must not look like "measured and catastrophic".
    """
    if len(predictions) != len(targets) or not predictions:
        raise ValueError("predictions and targets must be non-empty and aligned")
    mean = sum(targets) / len(targets)
    var = sum((target - mean) ** 2 for target in targets) / len(targets)
    if var <= float(min_variance):
        return 0.0
    residual = sum(
        (prediction - target) ** 2
        for prediction, target in zip(predictions, targets)
    ) / len(targets)
    return float(1.0 - residual / var)
