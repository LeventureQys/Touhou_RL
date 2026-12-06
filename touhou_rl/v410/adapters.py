"""v4.1.0 WP01.0 observation / action adapters.

Pure numpy adapters between the emulator-side frames and the v4.1.0 policy
input contract:

* ``play``      ``(4, 112, 96)`` uint8, 4 stacked frames, oldest-first;
* ``play_norm`` ``(4, 112, 96)`` float32, exactly ``uint8 / 255.0``;
* ``hud``       ``(56, 160)`` uint8;
* ``act_hist``  ``(8, 18)`` uint8 one-hot, oldest-first, excludes the current
  action, zero-padded at the front when fewer than 8 actions are known.

Everything here is fail-closed: a wrong dtype, shape or action index raises
:class:`~touhou_rl.v410.protocol.ProtocolError` instead of coercing silently.
No adapter mutates its inputs.  ``assert_cpu_gpu_parity`` is intentionally not
implemented yet (WP01.1) and raises :class:`NotImplementedError`.
"""

from __future__ import annotations

import numbers
from typing import Any, Iterable, Sequence

import numpy as np

from touhou_rl.v410.protocol import (
    ACTION_HISTORY,
    FRAME_STACK,
    HUD_SHAPE,
    N_MOVE_FOCUS,
    PLAY_DTYPE,
    PLAY_SHAPE,
    ProtocolError,
)

__all__ = [
    "normalize_plane",
    "stack_frames",
    "build_action_history",
    "encode_observation",
    "assert_cpu_gpu_parity",
]

_PLAY_STACK_SHAPE = (FRAME_STACK,) + tuple(PLAY_SHAPE)
_HUD_SHAPE = tuple(HUD_SHAPE)
_ACT_HIST_SHAPE = (ACTION_HISTORY, N_MOVE_FOCUS)


# --------------------------------------------------------------------------
# Internal validators
# --------------------------------------------------------------------------


def _as_uint8_array(value: Any, name: str, shape: tuple[int, ...]) -> np.ndarray:
    """Return ``value`` when it is a uint8 ndarray of exactly ``shape``."""

    if not isinstance(value, np.ndarray):
        raise ProtocolError(
            f"{name}: expected a numpy.ndarray of dtype {PLAY_DTYPE} with shape "
            f"{shape}, got {type(value).__name__}={value!r}"
        )
    if value.dtype != np.uint8:
        raise ProtocolError(
            f"{name}: expected dtype {PLAY_DTYPE}, got {value.dtype} "
            f"(shape={value.shape})"
        )
    if tuple(value.shape) != tuple(shape):
        raise ProtocolError(
            f"{name}: expected shape {tuple(shape)}, got {tuple(value.shape)}"
        )
    return value


def _as_action_list(actions: Iterable[int], name: str) -> list[int]:
    if isinstance(actions, (str, bytes, bytearray)):
        raise ProtocolError(
            f"{name}: expected a sequence of move/focus indices, got "
            f"{type(actions).__name__}={actions!r}"
        )
    try:
        items = list(actions)
    except TypeError as exc:
        raise ProtocolError(
            f"{name}: expected a sequence of move/focus indices, got "
            f"{type(actions).__name__}={actions!r}"
        ) from exc

    normalised: list[int] = []
    for index, action in enumerate(items):
        normalised.append(_as_action(action, f"{name}[{index}]"))
    return normalised


def _as_action(action: Any, name: str) -> int:
    if isinstance(action, bool) or not isinstance(action, numbers.Integral):
        raise ProtocolError(
            f"{name}: expected an int in 0..{N_MOVE_FOCUS - 1}, got "
            f"{type(action).__name__}={action!r}"
        )
    value = int(action)
    if not 0 <= value < N_MOVE_FOCUS:
        raise ProtocolError(
            f"{name}: action index out of range: got {value}, "
            f"allowed 0..{N_MOVE_FOCUS - 1}"
        )
    return value


# --------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------


def normalize_plane(plane: np.ndarray) -> np.ndarray:
    """Normalise one ``(112, 96)`` uint8 plane to float32 in ``[0, 1]``.

    The result is byte-for-byte identical to ``plane.astype(np.float32) / 255.0``
    so that later CPU/GPU parity checks (WP01.1) compare against one recipe.
    """

    checked = _as_uint8_array(plane, "normalize_plane(plane)", tuple(PLAY_SHAPE))
    normalised = checked.astype(np.float32) / 255.0
    if normalised.dtype != np.float32:  # pragma: no cover - defensive
        normalised = normalised.astype(np.float32)
    return normalised


def stack_frames(frames: Sequence[np.ndarray]) -> np.ndarray:
    """Stack exactly :data:`FRAME_STACK` uint8 planes oldest-first.

    ``frames[0]`` is the oldest frame (``t-3``) and ``frames[-1]`` is the
    current frame (``t``).  The order is preserved verbatim and the returned
    array is a new ``(4, 112, 96)`` uint8 array.
    """

    if isinstance(frames, (str, bytes, bytearray)):
        raise ProtocolError(
            f"stack_frames: expected {FRAME_STACK} uint8 planes oldest-first, got "
            f"{type(frames).__name__}={frames!r}"
        )
    try:
        items = list(frames)
    except TypeError as exc:
        raise ProtocolError(
            f"stack_frames: expected {FRAME_STACK} uint8 planes oldest-first, got "
            f"{type(frames).__name__}={frames!r}"
        ) from exc

    if len(items) != FRAME_STACK:
        raise ProtocolError(
            f"stack_frames: expected exactly {FRAME_STACK} frames oldest-first, "
            f"got {len(items)}"
        )

    planes = [
        _as_uint8_array(frame, f"stack_frames(frames[{index}])", tuple(PLAY_SHAPE))
        for index, frame in enumerate(items)
    ]
    return np.stack(planes, axis=0)


def build_action_history(
    actions: Sequence[int] | None = None,
    current: int | None = None,
    *,
    reset: bool = False,
) -> np.ndarray:
    """Build the ``(8, 18)`` uint8 one-hot action history.

    Parameters
    ----------
    actions:
        Already executed move/focus actions, oldest-first.  When ``current`` is
        provided and equals the last element, that trailing element is dropped
        so the history never contains the current action.  When ``current`` is
        ``None``, ``actions`` is treated as past actions only; the caller must
        not append the current action.
    current:
        The action currently selected / just executed, excluded from history.
    reset:
        Stage change: clear the history to all zeros regardless of ``actions``.

    The most recent :data:`ACTION_HISTORY` actions are kept; missing older
    slots stay all-zero at the front of the returned matrix.
    """

    history = np.zeros(_ACT_HIST_SHAPE, dtype=np.uint8)
    if reset:
        return history

    current_index: int | None = None
    if current is not None:
        current_index = _as_action(current, "build_action_history(current=...)")

    if actions is None:
        return history

    executed = _as_action_list(actions, "build_action_history(actions=...)")

    # ``actions`` may already end with the current action; drop it once.
    if current_index is not None and executed and executed[-1] == current_index:
        executed = executed[:-1]

    window = executed[-ACTION_HISTORY:]
    if not window:
        return history

    start = ACTION_HISTORY - len(window)
    rows = np.arange(start, ACTION_HISTORY, dtype=np.int64)
    history[rows, np.asarray(window, dtype=np.int64)] = 1
    return history


def encode_observation(
    play_stack: np.ndarray,
    hud: np.ndarray,
    act_hist: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assemble the policy observation dict from raw planes.

    Returns exactly four keys: ``play``, ``play_norm``, ``hud`` and ``act_hist``.
    The inputs are never mutated and the returned arrays do not alias them.
    """

    play = _as_uint8_array(play_stack, "encode_observation(play_stack)", _PLAY_STACK_SHAPE)
    hud_checked = _as_uint8_array(hud, "encode_observation(hud)", _HUD_SHAPE)
    hist_checked = _as_uint8_array(act_hist, "encode_observation(act_hist)", _ACT_HIST_SHAPE)

    play_out = np.array(play, dtype=np.uint8, copy=True, order="C")
    return {
        "play": play_out,
        "play_norm": play_out.astype(np.float32) / 255.0,
        "hud": np.array(hud_checked, dtype=np.uint8, copy=True, order="C"),
        "act_hist": np.array(hist_checked, dtype=np.uint8, copy=True, order="C"),
    }


def assert_cpu_gpu_parity(*args: Any, **kwargs: Any) -> Any:
    """Deferred to WP01.1.

    CPU (numpy) and GPU (torch) frame normalisation/stacks are not compared yet;
    claiming parity without the WP01.1 fixtures would be unsupported evidence.
    """

    raise NotImplementedError(
        "assert_cpu_gpu_parity is not implemented in WP01.0; CPU/GPU parity is "
        "scheduled for WP01.1"
    )
