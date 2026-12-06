"""Fence-backed stepping environment for v3.8.0 (W2 start).

With ``hold_every=1`` the fence holds after **every** presented frame, and a
sample acknowledges the ticket that is holding.  That makes the game pausable one
logical frame at a time: acknowledging advances exactly one frame, and the next
sample belongs to it.  This module turns that into the ``Environment`` protocol
the driver and recorder already speak, so a real transition
``(pixels_t, action, pixels_{t+1}, delta)`` can be recorded — the thing every
earlier probe could not do.

Rules kept from the rest of the package:

* only samples that pass all 13 checks are accepted; a failed check ends the step
  as a protocol abort rather than being recorded;
* the frame span is the game's own ``logic_frame`` difference, never the request;
* keys are set once per decision and the mask that the *game* reports is compared
  against what we asked for, so "we sent it" and "it was consumed" stay distinct.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .contracts import DEFAULT_PERIOD_FRAMES, EnvStepResult, Termination
from .fence import FenceSampleView, _as_view
from .live import LiveObservation, env_action
from .pixels import PixelError
from .provenance import REQUIRED_CHECKS

KEY_NAMES = (
    (0x10, "up"),
    (0x20, "down"),
    (0x40, "left"),
    (0x80, "right"),
    (0x01, "z"),
    (0x04, "shift"),
    (0x02, "x"),
)


def keys_for_mask(mask: int) -> set[str]:
    """Keyboard names for a TH08 button mask (``spec.BTN_*``)."""
    return {name for bit, name in KEY_NAMES if mask & bit}


@dataclass
class FenceStepEnv:
    """Pausable single-frame stepping over the frame fence."""

    session: Any
    fence: Any
    sampler: Any
    period_frames: int = DEFAULT_PERIOD_FRAMES
    #: Called with every accepted observation (reset and each step's successor).
    #: Used by the collector to persist pixels without teaching the driver about files.
    on_sample: Any = None
    #: The event contract: names what a death, a success and an abort are, and
    #: what a decision is worth.  Without it the environment returns reward 0 for
    #: everything, which is a plumbing test and not a task.
    task: Any = None
    #: ``() -> (session, sampler)``: restart the event for a fresh episode.  A
    #: real death ends the run, so the next ``reset`` has to re-enter the stage
    #: unless the caller deliberately continues the same life.
    restart: Any = None
    last_frame: int = 0
    last_ticket: int = 0
    total_steps: int = 0
    masks_seen: list[int] | None = None
    frames_advanced: list[int] | None = None

    def __post_init__(self) -> None:
        if self.period_frames <= 0:
            raise ValueError("period_frames must be > 0")
        if self.masks_seen is None:
            self.masks_seen = []
        if self.frames_advanced is None:
            self.frames_advanced = []

    # -- internals -------------------------------------------------------
    def _next(self, *, timeout: float = 5.0):
        sample = self.sampler.next(timeout=timeout)
        if sample is None:
            raise PixelError(
                "no fence sample: the game stopped holding (budget, focus or exit)"
            )
        view: FenceSampleView = _as_view(sample)
        missing = [name for name in REQUIRED_CHECKS if name not in view.checks]
        if missing:
            raise PixelError("incomplete checks: " + ",".join(missing))
        failed = [name for name in REQUIRED_CHECKS if view.checks.get(name) is not True]
        if failed:
            raise PixelError(f"failed checks: {','.join(failed)}")
        if view.pixels is None:
            raise PixelError("sampler returned no pixels (with_pixels=False?)")
        return sample, view

    @staticmethod
    def _observation(view: FenceSampleView, state: Any = None) -> LiveObservation:
        from .critic import privileged_features

        return LiveObservation(
            frame=view.logic_frame,
            legacy={"inputMask": int(0)},
            pixels=view.pixels,
            pixels_same_frame=True,
            note=f"fence ticket {view.ticket}, 13/13 checks",
            privileged=privileged_features(state),
        )

    def _termination(self, sample: Any, view: FenceSampleView) -> Termination:
        state = getattr(sample, "state", None)
        if state is None:
            return Termination.ABORT
        if bool(getattr(state, "is_demo", False)):
            return Termination.ABORT
        if int(getattr(state, "lives", 0)) < 0:
            return Termination.TERMINAL
        if int(getattr(state, "supervisor_state", 0)) not in (2,):
            return Termination.ABORT
        return Termination.NONE

    def _emit(self, observation: LiveObservation) -> None:
        if self.on_sample is not None:
            self.on_sample(observation)

    # -- protocol --------------------------------------------------------
    def reset(self) -> tuple[LiveObservation, int]:
        if self.restart is not None:
            # A terminal episode is over; the same player, stage and difficulty
            # have to be entered again before the next decision means anything.
            self.session, self.sampler = self.restart()
        sample, view = self._next()
        self.last_frame = int(view.logic_frame)
        self.last_ticket = int(view.ticket)
        self.total_steps = 0
        if self.task is not None:
            self.task.start(getattr(sample, "state", None))
        observation = self._observation(view, getattr(sample, "state", None))
        self._emit(observation)
        return observation, view.logic_frame

    def step(self, action: int, frames: int = 0) -> EnvStepResult:
        count = int(frames) if frames else self.period_frames
        if count <= 0:
            raise ValueError("frames must be > 0")
        requested = env_action(action)
        mask = _mask_for(requested)
        self.session.keyboard.set_keys(keys_for_mask(mask))

        start_frame = self.last_frame
        last_sample = None
        last_view = None
        for _ in range(count):
            last_sample, last_view = self._next()
        assert last_view is not None and last_sample is not None

        advanced = int(last_view.logic_frame) - start_frame
        self.last_frame = int(last_view.logic_frame)
        self.last_ticket = int(last_view.ticket)
        self.total_steps += 1
        self.masks_seen.append(int(getattr(last_sample.telemetry, "input_mask", -1)))
        self.frames_advanced.append(advanced)

        task_info: dict = {}
        if self.task is None:
            termination = self._termination(last_sample, last_view)
            reward = 0.0
        else:
            termination, reward, task_info = self.task.classify(
                getattr(last_sample, "state", None), frames=advanced
            )
        if advanced <= 0 and termination is Termination.NONE:
            # The game did not advance at all: that is a real desync, not a
            # decision the learner made.
            termination = Termination.ABORT
        # A frame span *larger* than requested is not an error: the sampler
        # retries a sample that fails a check, and each retry acknowledges a
        # ticket, so the game legitimately moves on.  What the learner consumes
        # is the game's own reported span, which is recorded here; the overshoot
        # is counted so a systematic loss of control stays visible.
        payload = {
            "requestedMask": mask,
            "advancedFrames": advanced,
            "requestedFrames": count,
            "overshootFrames": advanced - count,
            "termination_reason": termination.value,
            "ticket": int(last_view.ticket),
            "holdBudgetSkips": int(getattr(last_sample.telemetry, "hold_budget_skips", -1)),
            "holdLastUs": int(getattr(last_sample.telemetry, "hold_last_us", -1)),
            **task_info,
        }
        observation = self._observation(last_view, getattr(last_sample, "state", None))
        self._emit(observation)
        return EnvStepResult(
            next_observation=observation,
            next_frame=int(last_view.logic_frame),
            frames=max(1, advanced),
            reward=float(reward),
            termination=termination,
            info=payload,
        )

    def close(self) -> None:
        try:
            self.session.keyboard.release_all()
        except Exception:  # noqa: BLE001 - best effort on shutdown
            pass


def _mask_for(action: tuple[int, int, int, int]) -> int:
    from .. import spec

    return int(spec.action_to_buttons(action))


def mask_ok(reported: int, requested: int) -> bool:
    """The reported mask must contain every bit we asked for.

    Extra bits are tolerated only because the game may latch a menu/skip bit;
    a missing requested bit means our input was not consumed.
    """
    return (int(reported) & int(requested)) == int(requested)
