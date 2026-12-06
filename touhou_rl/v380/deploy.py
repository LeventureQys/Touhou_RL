"""Deployment path: the same task and policy, without the frame fence.

The fence path pauses the game one frame at a time and *proves* the pixels belong
to the reported frame.  A deployed policy can do neither.  This wrapper runs the
same :class:`~touhou_rl.v380.task.EventTask` over a normal-speed adapter, and the
observations it produces carry ``pixels_same_frame=False`` so nothing downstream
can mistake them for supervision.

It exists because the plan requires a separate confirmation step: gains measured
under the fence must be re-measured at normal speed, and "it worked with the fence"
is not evidence for "it works when a person plays".
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

from .contracts import Termination


class DeployStepEnv:
    """Adapt a normal-speed ``LiveAdapter`` to the driver's environment protocol."""

    def __init__(self, adapter: Any, task: Any) -> None:
        self.adapter = adapter
        self.task = task

    # -- internals -------------------------------------------------------
    def _state(self):
        return getattr(self.adapter.env, "last_state", None)

    # -- protocol --------------------------------------------------------
    def reset(self):
        observation, frame = self.adapter.reset()
        self.task.start(self._state())
        return observation, frame

    def step(self, action: int, frames: int):
        result = self.adapter.step(action, frames)
        termination, reward, info = self.task.classify(
            self._state(), frames=max(1, int(result.frames))
        )
        if result.termination is Termination.ABORT:
            # The adapter saw something the task cannot: a stall, a lost window.
            # That is not a game outcome and must not become one.
            termination = Termination.ABORT
        elif result.termination is Termination.TERMINAL and termination is Termination.NONE:
            termination = Termination.TERMINAL
        return replace(
            result,
            reward=float(reward),
            termination=termination,
            info={**dict(result.info), **info},
        )

    def close(self) -> None:
        close = getattr(self.adapter.env, "close", None)
        if callable(close):
            close()
