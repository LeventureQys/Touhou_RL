"""Adapter from the live TH08 environment to the v3.8.0 ``Environment`` protocol.

What this module deliberately does *not* claim:

* that the observation handed to the actor is the same frame as the state read
  (that needs the frame fence; :attr:`LiveObservation.pixels_same_frame` says so);
* that ``reset`` restores an arbitrary state (it re-enters the stage through the
  menu, and the game RNG is not seeded);
* that ``frames`` equals ``config.frameskip`` -- it is taken from the game's own
  ``gameplayFrameCounter`` delta for that step.

The adapter's job is narrow: turn whatever the live env reports into the
contract's :class:`EnvStepResult` and classify the ending honestly.  Anything it
cannot vouch for stays a flag instead of becoming an assumption.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

from .contracts import ContractError, EnvStepResult, Termination

#: Direction bits -> move index (``spec.MOVES``: 0 idle, 1 N, 2 NE, 3 E, 4 SE,
#: 5 S, 6 SW, 7 W, 8 NW).
_MOVE_OF_BITS = {
    (): 0,
    (0x10,): 1,
    (0x10, 0x80): 2,
    (0x80,): 3,
    (0x20, 0x80): 4,
    (0x20,): 5,
    (0x20, 0x40): 6,
    (0x40,): 7,
    (0x10, 0x40): 8,
}


def candidate_from_mask(mask: int) -> tuple[int | None, str]:
    """Inverse of :func:`env_action` for a recorded button mask.

    Returns ``(candidate, "")`` when the mask is exactly one of the 18 candidates
    (shoot held, no bomb), otherwise ``(None, reason)``.  Replay data needs this
    because the *label* has to name the action the human actually pressed:
    opposite directions at once, a bomb press or a missing shoot button are all
    outside the candidate set, and silently mapping them to "nearest" would
    invent a label.
    """
    mask = int(mask)
    if mask & 0x02:
        return None, "bomb pressed: outside the 18-way candidate set"
    if not mask & 0x01:
        return None, "shoot not held: candidate set always shoots"
    focus = bool(mask & 0x04)
    directions = tuple(sorted(bit for bit in (0x10, 0x20, 0x40, 0x80) if mask & bit))
    if (0x10 in directions and 0x20 in directions) or (
        0x40 in directions and 0x80 in directions
    ):
        return None, f"opposite directions held at once: {directions}"
    move = _MOVE_OF_BITS.get(directions)
    if move is None:
        return None, f"direction combination {directions} is not a candidate"
    return int(focus) * MOVES_PER_FOCUS + move, ""


#: Substrings the live env puts in ``info["termination_reason"]``.
GAME_OVER_REASONS = ("game over", "frame stalled")
PROTOCOL_REASONS = ("left game", "attract demo", "foreground", "capture", "process")

#: The actor emits ``0..17`` = ``focus * 9 + move`` (see ``spec.MOVES``).
CANDIDATES = 18
MOVES_PER_FOCUS = 9


def env_action(candidate: int, *, shoot: int = 1, bomb: int = 0) -> tuple[int, int, int, int]:
    """Map an 18-way dodge candidate to the live env's four-part action.

    ``focus`` is the high digit and ``move`` the low one; this matches
    ``touhou_rl/ppo18.py`` (candidate ``focus*9+move``) and ``spec.MOVES`` (0 =
    idle, 1 = N, …, 7 = W).  During the evasion protocol shooting is held on and
    bombing off; a later resource curriculum changes those two explicitly.
    """
    if not 0 <= int(candidate) < CANDIDATES:
        raise ContractError(f"candidate must be in [0, {CANDIDATES}), got {candidate!r}")
    move = int(candidate) % MOVES_PER_FOCUS
    focus = int(candidate) // MOVES_PER_FOCUS
    return (move, int(shoot), int(focus), int(bomb))


@dataclass(frozen=True)
class LiveObservation:
    """Actor-facing observation plus its provenance.

    ``legacy`` is the old ``self_feat``/``bullets``/``danger`` dict: it is a
    memory-derived encoding, usable for plumbing and diagnostics, **not** the
    final deployment observation.  ``pixels`` is the raw frame when the caller
    asked for it; ``pixels_same_frame`` records whether it is *proven* to belong
    to ``frame`` (only the fence path can set that to ``True``).

    ``privileged`` is the critic's training-only view (see
    :mod:`touhou_rl.v380.critic`).  It travels with the observation so the
    recorder can store it next to the pixels, but it is never passed to the
    actor and never reaches a deployment bundle.
    """

    frame: int
    legacy: Mapping[str, Any]
    pixels: Any = None
    pixels_same_frame: bool = False
    note: str = ""
    privileged: tuple[float, ...] | None = None

    def check(self) -> None:
        if int(self.frame) < 0:
            raise ContractError(f"invalid frame {self.frame!r}")
        if self.pixels is not None and not self.pixels_same_frame:
            # Allowed, but must never be silently treated as exact supervision.
            if not self.note:
                raise ContractError(
                    "unproven pixels need an explicit note explaining why they are "
                    "not treated as exact"
                )


@dataclass(frozen=True)
class ActorObservation:
    """What the actor consumes, plus the training-only state beside it.

    The tensor is the only thing that reaches the network; ``privileged`` is
    carried alongside so the recorder can keep it without the actor ever seeing
    it.  Keeping them in one object is what stops a later refactor from
    accidentally feeding privileged state into the policy.
    """

    tensor: Any
    privileged: tuple[float, ...] | None = None

    @property
    def privileged_dim(self) -> int:
        return 0 if self.privileged is None else len(self.privileged)


def classify_termination(reason: str, *, terminated: bool, truncated: bool) -> Termination:
    """Map the live env's ending flags to the contract's three-way split."""
    text = (reason or "").lower()
    if terminated:
        if any(marker in text for marker in PROTOCOL_REASONS):
            return Termination.ABORT
        if any(marker in text for marker in GAME_OVER_REASONS):
            return Termination.TERMINAL
        # An unexplained live termination is not a game outcome we can model.
        return Termination.ABORT
    if truncated:
        return Termination.TRUNCATED
    return Termination.NONE


@dataclass
class LiveAdapter:
    """Wrap anything shaped like ``Th08Env`` (duck-typed for the fake tests)."""

    env: Any
    capture_pixels: bool = False
    extract_pixels: bool = False
    history: list[dict] = field(default_factory=list)

    # -- protocol --------------------------------------------------------
    def reset(self) -> tuple[LiveObservation, int]:
        observation, info = self.env.reset()
        frame = self._frame_of(info)
        observation = LiveObservation(
            frame=frame,
            legacy=observation,
            note="legacy encoding at reset; pixels not requested",
        )
        if self.capture_pixels:
            observation = self._with_pixels(observation)
        return observation, frame

    def step(self, action: int, frames: int) -> EnvStepResult:
        mapped = env_action(action)
        observation, reward, terminated, truncated, info = self.env.step(mapped)
        reason = str(info.get("termination_reason", ""))
        termination = classify_termination(
            reason, terminated=bool(terminated), truncated=bool(truncated)
        )
        advanced = int(info.get("frames_advanced", 0))
        if termination is Termination.NONE and advanced <= 0:
            # The env says nothing ended but no frame moved: that is a stall, not
            # a zero-length decision the learner may keep.
            termination = Termination.ABORT
            reason = reason or "no frame advanced"
        frame = self._frame_of(info)
        live = LiveObservation(
            frame=frame,
            legacy=observation,
            note="legacy encoding; pixels not requested",
        )
        if self.capture_pixels:
            live = self._with_pixels(live)
        payload = dict(info)
        payload["termination_reason"] = reason
        payload["requested_frames"] = int(frames)
        payload["advanced_frames"] = advanced
        # ``Th08Env``'s info dict does not carry the player state, but the frame
        # reader does; without this the probe cannot tell "alive" from "missing".
        last_state = getattr(self.env, "last_state", None)
        player_state = getattr(last_state, "player_state", None)
        if player_state is not None:
            payload["player_state"] = int(player_state)
        self.history.append(
            {
                "action": int(action),
                "envAction": list(mapped),
                "requested_frames": int(frames),
                "advanced_frames": advanced,
                "frame": frame,
                "termination": termination.value,
                "reason": reason,
            }
        )
        return EnvStepResult(
            next_observation=live,
            next_frame=frame,
            # The learner's time axis is the game's, not the request's.
            frames=max(1, advanced) if termination is not Termination.ABORT else 1,
            reward=float(reward),
            termination=termination,
            info=payload,
        )

    # -- helpers ---------------------------------------------------------
    @staticmethod
    def _frame_of(info: Mapping[str, Any]) -> int:
        state = info.get("state") if isinstance(info, Mapping) else None
        if isinstance(state, Mapping) and "frame" in state:
            return int(state["frame"])
        if isinstance(info, Mapping) and "frame" in info:
            return int(info["frame"])
        raise ContractError("live env info carries no gameplay frame")

    def _with_pixels(self, observation: LiveObservation) -> LiveObservation:
        if not self.extract_pixels:
            raise ContractError(
                "capture_pixels needs extract_pixels: the plain window grab is not a "
                "playfield frame and must be cropped explicitly"
            )
        grab = getattr(self.env, "render", None)
        if grab is None:
            raise ContractError("env has no render(); cannot capture pixels")
        raw = grab()
        return LiveObservation(
            frame=observation.frame,
            legacy=observation.legacy,
            pixels=raw,
            # Without the frame fence this cannot be proven; the fence path will
            # overwrite it with True together with a ticket.
            pixels_same_frame=False,
            note="window grab taken outside the frame fence: same-frame not proven",
        )
