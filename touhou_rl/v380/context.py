"""The action history an actor may legally see at deployment time.

Two facts make this a real input rather than a convenience:

* holding a direction for many decisions is the normal way to play, so one frame
  cannot say what the player is in the middle of;
* the game applies an action with a measured latency (mask at ``F+1``,
  displacement at ``F+2``), so "what I asked for last time, and for how long" is
  part of the state the policy is actually in.

Both are available when the game runs normally: the process knows what it sent
and how long it held it.  Nothing here reads memory, so this stays legal on the
deployment path.

The layout is frozen at :data:`CONTEXT_DIM` = 19:

===========  ==========================================================
``0..17``    one-hot of the previously executed candidate, all zeros at
             the first decision of an episode (no previous action exists)
``18``       the previous decision's real frame span divided by the period
             (0.0 at the first decision)
===========  ==========================================================

All-zero therefore means "episode start", which is the only state that has no
history; it is not confused with "held candidate 0".
"""

from __future__ import annotations

from dataclasses import dataclass

#: Candidates the v3.8.0 actor can emit (``focus * 9 + move``).
CANDIDATES = 18

#: One-hot candidates plus the previous decision's frame span.
CONTEXT_DIM = CANDIDATES + 1

#: Frame span reported for a decision that was not executed (episode start).
NO_PREVIOUS = 0.0


@dataclass
class ActionContext:
    """Mutable cursor over the actions this process already sent.

    Kept deliberately tiny and torch-free: the driver uses it, the recorder
    stores :meth:`vector` per decision, and the learner turns the stored tuples
    into a tensor.  That way the value used to sample an action and the value
    used to train on that action are the same numbers.
    """

    last_action: int | None = None
    last_frames: int = 0

    def vector(self, *, period_frames: int = 2) -> tuple[float, ...]:
        """The context belonging to the *next* decision."""
        values = [0.0] * CONTEXT_DIM
        if self.last_action is not None:
            values[int(self.last_action)] = 1.0
            scale = max(1, int(period_frames))
            values[-1] = float(self.last_frames) / float(scale)
        return tuple(values)

    def update(self, action: int, frames: int) -> None:
        """Record an executed decision."""
        if not 0 <= int(action) < CANDIDATES:
            raise ValueError(f"action must be in [0, {CANDIDATES}), got {action!r}")
        if int(frames) < 0:
            raise ValueError(f"frames must be >= 0, got {frames!r}")
        self.last_action = int(action)
        self.last_frames = int(frames)

    def reset(self) -> None:
        self.last_action = None
        self.last_frames = 0


def context_tensor_rows(vectors, *, dim: int = CONTEXT_DIM):
    """Validate stored vectors before they become a training tensor.

    Refusing here is better than a silent shape mismatch inside the model: a
    context that does not match ``CONTEXT_DIM`` means the recorder and the actor
    disagree about what the policy was conditioned on.
    """
    rows = []
    for index, vector in enumerate(vectors):
        values = tuple(float(value) for value in vector)
        if len(values) != dim:
            raise ValueError(
                f"context row {index} has {len(values)} values, expected {dim}"
            )
        rows.append(values)
    return rows
