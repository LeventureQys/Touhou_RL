"""Pixel path for v3.8.0: frame -> playfield -> actor input.

Three jobs, each with a failure mode that has already hurt this project:

* **crop, do not guess.**  The playfield ROI comes from ``spec``; a frame of the
  wrong shape is refused instead of being cropped at whatever offsets happen to
  fit.
* **refuse a dead frame.**  A minimised or occluded window has historically
  returned the last frame forever while ``BitBlt`` reported success; an all-zero
  or uniform frame is flagged rather than trained on.
* **no silent resize.**  The encoder consumes the native 448x384 playfield.  A
  resize would change what "one cell" means for small bullets, so it is an
  explicit, named operation instead of a default.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import spec

PLAYFIELD_HEIGHT = int(spec.PLAYFIELD_H)
PLAYFIELD_WIDTH = int(spec.PLAYFIELD_W)
FRAME_HEIGHT = 480
FRAME_WIDTH = 640


class PixelError(ValueError):
    """The frame cannot be used as an actor observation."""


@dataclass(frozen=True)
class PlayfieldView:
    """A cropped playfield plus the facts needed to audit it."""

    pixels: np.ndarray  # uint8 [H, W, 3]
    source_shape: tuple[int, int, int]
    roi: tuple[int, int, int, int]
    uniform: bool

    def as_actor_input(self) -> np.ndarray:
        """``float32 [3,H,W]`` in ``[0,1]``; channel-first, no resize."""
        array = np.asarray(self.pixels, dtype=np.float32) / 255.0
        return np.transpose(array, (2, 0, 1)).copy()


def check_frame(frame: np.ndarray) -> np.ndarray:
    """Validate the grabbed client-area frame and return it as ``uint8``."""
    array = np.asarray(frame)
    if array.ndim != 3 or array.shape[2] != 3:
        raise PixelError(f"expected [H,W,3] RGB, got {array.shape}")
    if array.dtype != np.uint8:
        raise PixelError(f"expected uint8 pixels, got {array.dtype}")
    height, width = array.shape[:2]
    if (height, width) != (FRAME_HEIGHT, FRAME_WIDTH):
        raise PixelError(
            f"expected a {FRAME_WIDTH}x{FRAME_HEIGHT} client area, got {width}x{height}: "
            "the window may be scaled or virtualised (DPI)"
        )
    if not array.any():
        raise PixelError("frame is entirely black: the window is probably minimised or occluded")
    return array


def crop_playfield(frame: np.ndarray, *, allow_uniform: bool = False) -> PlayfieldView:
    """Crop the playfield ROI and report whether the result is featureless."""
    array = check_frame(frame)
    x = int(spec.PLAYFIELD_X)
    y = int(spec.PLAYFIELD_Y)
    height = PLAYFIELD_HEIGHT
    width = PLAYFIELD_WIDTH
    pixels = array[y : y + height, x : x + width]
    if pixels.shape[:2] != (height, width):
        raise PixelError(f"playfield crop has shape {pixels.shape}, expected {width}x{height}")
    uniform = bool(pixels.min() == pixels.max())
    if uniform and not allow_uniform:
        raise PixelError(
            "playfield is a single colour: a frozen or wrongly cropped frame, not a "
            "playable observation (pass allow_uniform=True to inspect it anyway)"
        )
    return PlayfieldView(
        pixels=pixels.copy(),
        source_shape=tuple(int(value) for value in array.shape),
        roi=(x, y, width, height),
        uniform=uniform,
    )


def observation_to_tensor(observation, *, require_provenance: bool = True) -> np.ndarray:
    """Turn a live observation into the actor's ``[3,448,384]`` float input.

    ``require_provenance=True`` refuses an observation whose pixels were not
    proven to belong to the reported frame (no fence).  Such pixels are still
    usable for *inference* on a live game -- a deployment cannot pause the game to
    prove anything -- but they must never silently become precise supervision.
    """
    pixels_array = getattr(observation, "pixels", None)
    if pixels_array is None:
        raise PixelError(
            "observation carries no pixels; the legacy self_feat/bullets encoding is "
            "not a deployment observation"
        )
    if require_provenance and not getattr(observation, "pixels_same_frame", False):
        raise PixelError(
            "pixels are not proven to belong to frame "
            f"{getattr(observation, 'frame', '?')}: {getattr(observation, 'note', '')!r}"
        )
    if isinstance(pixels_array, np.ndarray) and pixels_array.shape[:2] == (
        PLAYFIELD_HEIGHT,
        PLAYFIELD_WIDTH,
    ):
        # Already a playfield crop.
        view = PlayfieldView(
            pixels=np.asarray(pixels_array, dtype=np.uint8),
            source_shape=tuple(int(value) for value in pixels_array.shape),
            roi=(0, 0, PLAYFIELD_WIDTH, PLAYFIELD_HEIGHT),
            uniform=bool(pixels_array.min() == pixels_array.max()),
        )
    else:
        view = crop_playfield(np.asarray(pixels_array))
    return view.as_actor_input()


def resize_bilinear(pixels: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Explicit nearest-neighbour-free resize; never called by default.

    Kept separate so a caller that wants a smaller input makes a visible choice
    instead of inheriting one from a helper.
    """
    if out_h <= 0 or out_w <= 0:
        raise PixelError("target size must be positive")
    source = np.asarray(pixels, dtype=np.float32)
    if source.ndim != 3:
        raise PixelError(f"expected [H,W,C], got {source.shape}")
    rows = (np.arange(out_h) + 0.5) * (source.shape[0] / out_h) - 0.5
    cols = (np.arange(out_w) + 0.5) * (source.shape[1] / out_w) - 0.5
    rows = np.clip(rows, 0, source.shape[0] - 1)
    cols = np.clip(cols, 0, source.shape[1] - 1)
    top = np.floor(rows).astype(np.int64)
    bottom = np.minimum(top + 1, source.shape[0] - 1)
    left = np.floor(cols).astype(np.int64)
    right = np.minimum(left + 1, source.shape[1] - 1)
    row_weight = (rows - top)[:, None, None]
    col_weight = (cols - left)[None, :, None]
    top_left = source[top][:, left]
    top_right = source[top][:, right]
    bottom_left = source[bottom][:, left]
    bottom_right = source[bottom][:, right]
    top_values = top_left * (1.0 - col_weight) + top_right * col_weight
    bottom_values = bottom_left * (1.0 - col_weight) + bottom_right * col_weight
    blended = top_values * (1.0 - row_weight) + bottom_values * row_weight
    return np.clip(blended, 0, 255).astype(np.uint8)


class TensorObservationEnv:
    """Wrap an environment that reports ``LiveObservation`` as its tensor input.

    The driver and the learner speak tensors; the fence environment deliberately
    speaks :class:`~touhou_rl.v380.live.LiveObservation` so the pixels carry their
    provenance.  This is the single conversion point between them, and it keeps
    the provenance check: a frame that is not proven to belong to the reported
    logic frame raises instead of being trained on.

    ``torch`` is imported lazily so this module stays cheap to import for the
    provenance and pixel tests.
    """

    def __init__(self, env, *, require_provenance: bool = True) -> None:
        self.env = env
        self.require_provenance = bool(require_provenance)

    def _convert(self, observation):
        import torch

        from .live import ActorObservation

        array = observation_to_tensor(
            observation, require_provenance=self.require_provenance
        )
        return ActorObservation(
            tensor=torch.from_numpy(array),
            privileged=getattr(observation, "privileged", None),
        )

    def reset(self):
        observation, frame = self.env.reset()
        return self._convert(observation), frame

    def step(self, action: int, frames: int):
        from dataclasses import replace

        result = self.env.step(action, frames)
        return replace(result, next_observation=self._convert(result.next_observation))

    def close(self) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
