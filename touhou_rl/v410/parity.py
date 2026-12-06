"""v4.1.0 WP01.1a CPU/GPU and forward-parity checks for the frozen v3 student.

This module is offline-only: it never launches the game, never trains, never
collects data and never writes into the v400/v380 trees.  It loads the frozen
``v400-student-checkpoint-3`` model through
:func:`touhou_rl.v400.student.model_v3.load_checkpoint_v3`, builds the policy
observation through the v4.1.0 adapter
(:func:`touhou_rl.v410.adapters.encode_observation`) and compares the ``move``
logits of three paths:

* **offline**: a whole batch assembled from the on-disk array slice in one
  adapter call and forwarded once;
* **online**: the same frames, one decision at a time, the way the live loop
  feeds them (``stack_frames`` -> ``encode_observation`` -> forward with B=1);
* **CPU vs CUDA**: the same batch forwarded on both devices.

Model-input convention (read off ``model_v3.py`` / ``train_v3.batch_tensors``,
not guessed)::

    play      uint8 (B,4,112,96) -> float32 play_norm in [0,1] (obs-v3 /255.0)
    hud       uint8 (B,56,160)   -> float32 (B,1,56,160) /255.0
    act_hist  uint8 (B,8,18)     -> float32 (B,8,18)

``HudEncoder`` starts with a convolution, so the HUD strip must be float; it is
scaled by 255.0 and given an explicit channel axis exactly like
``train_v3.batch_tensors`` (``float().div_(255.0).unsqueeze(1)``), so the frozen
checkpoint sees the numbers it was trained with.  ``ActionHistoryEncoder``
casts to float itself; this module passes float directly for the same reason.

``StudentV3`` has no RNN/LSTM/GRU module, so there is no recurrent state to
compare; :func:`rnn_state_report` records that fact instead of inventing a
check.

Tolerances: CPU offline-vs-online ``1e-5``; CPU-vs-CUDA ``1e-4``.  A CUDA check
that cannot run returns ``{"skipped": True, "reason": ...}`` and never reports a
pass: a skipped check is not evidence of parity.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch

from touhou_rl.v400.student.model_v3 import StudentV3, load_checkpoint_v3
from touhou_rl.v410.adapters import encode_observation, stack_frames
from touhou_rl.v410.protocol import (
    ACTION_HISTORY,
    FRAME_STACK,
    HUD_SHAPE,
    N_MOVE_FOCUS,
    PLAY_SHAPE,
    ProtocolError,
)

__all__ = [
    "PARITY_SCHEMA",
    "CPU_LOGIT_TOL",
    "CUDA_LOGIT_TOL",
    "ParityError",
    "load_v3",
    "build_batch",
    "forward_logits",
    "offline_vs_online",
    "cpu_gpu_parity",
    "rnn_state_report",
    "load_obs_rows",
    "sha256_file",
    "write_report",
    "build_parity_payload",
    "main",
]

#: Schema tag of ``evidence/WP01/parity.json``.
PARITY_SCHEMA = "v410-wp011a-parity/1"
#: CPU offline-vs-online logit tolerance (WP01.1a).
CPU_LOGIT_TOL = 1e-5
#: CPU-vs-CUDA logit tolerance (WP01.1a).
CUDA_LOGIT_TOL = 1e-4

#: Same HUD recipe as ``touhou_rl.v400.student.train_v3.batch_tensors``.
_HUD_SCALE = 255.0
_BATCH_KEYS = ("play", "play_norm", "hud", "act_hist")
_PLAY_SAMPLE_SHAPE = (FRAME_STACK, *PLAY_SHAPE)
_HUD_SAMPLE_SHAPE = tuple(HUD_SHAPE)
_ACT_HIST_SAMPLE_SHAPE = (ACTION_HISTORY, N_MOVE_FOCUS)
_SAMPLE_SHAPES = {
    "play": _PLAY_SAMPLE_SHAPE,
    "hud": _HUD_SAMPLE_SHAPE,
    "act_hist": _ACT_HIST_SAMPLE_SHAPE,
}
_SHARD_FILES = {
    "play": "play96x112.npy",
    "hud": "hud.npy",
    "act_hist": "act_hist.npy",
}
_ARRAY_KEYS = ("play", "hud", "act_hist")


class ParityError(RuntimeError):
    """A checkpoint, batch, device or report breaks the WP01.1a contract."""


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256_file(path: str | Path, *, chunk: int = 1 << 20) -> str:
    """Streaming SHA-256 of a file (used for checkpoint / shard provenance)."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def _device_type(device: str | torch.device) -> str:
    if isinstance(device, torch.device):
        return device.type
    if isinstance(device, str) and device:
        try:
            return torch.device(device).type
        except (RuntimeError, TypeError) as exc:  # pragma: no cover - defensive
            raise ParityError(f"cannot parse device {device!r}: {exc}") from exc
    raise ParityError(
        f"device must be a non-empty str or torch.device, got "
        f"{type(device).__name__}={device!r}"
    )


def _resolve_device(device: str | torch.device) -> torch.device:
    """Parse a device and fail closed when CUDA was asked for but is absent."""

    device_type = _device_type(device)
    target = device if isinstance(device, torch.device) else torch.device(device)
    if target.type not in ("cpu", "cuda"):
        raise ParityError(
            f"device type {target.type!r} is not supported; only 'cpu' and "
            f"'cuda[:index]' are, got {str(target)!r}"
        )
    if target.type == "cuda":
        if not torch.cuda.is_available():
            raise ParityError(
                "device 'cuda' requested but torch.cuda.is_available() is False"
            )
        count = torch.cuda.device_count()
        if target.index is not None and not 0 <= target.index < count:
            raise ParityError(
                f"cuda device index {target.index} out of range (count={count})"
            )
    return target


def _device_matches(actual: torch.device, target: torch.device) -> bool:
    if actual.type != target.type:
        return False
    return target.index is None or actual.index == target.index


def _check_model_device(model: torch.nn.Module, target: torch.device) -> list[str]:
    """Return the parameter devices, or raise when the model sits elsewhere."""

    devices = sorted({str(parameter.device) for parameter in model.parameters()})
    if not devices:
        raise ParityError("model has no parameters; refusing a parity claim")
    mismatched = [
        name for name in devices if not _device_matches(torch.device(name), target)
    ]
    if mismatched:
        raise ParityError(
            f"model parameters live on {devices} but the forward was asked to run "
            f"on {str(target)!r}; device moves must be explicit"
        )
    return devices


def _as_stacked(
    value: Any,
    name: str,
    sample_shape: tuple[int, ...],
    dtype: type[np.generic],
) -> np.ndarray:
    """Return ``value`` as a ``(B, *sample_shape)`` array (unbatched allowed)."""

    shape_text = ",".join(str(size) for size in sample_shape)
    if not isinstance(value, np.ndarray):
        raise ParityError(
            f"{name}: expected a numpy.ndarray of dtype {np.dtype(dtype).name} with "
            f"shape (B,{shape_text}) or {sample_shape}, got "
            f"{type(value).__name__}"
        )
    if value.dtype != dtype:
        raise ParityError(
            f"{name}: expected dtype {np.dtype(dtype).name}, got {value.dtype}"
        )
    if tuple(value.shape) == tuple(sample_shape):
        return value[np.newaxis, ...]
    if value.ndim != len(sample_shape) + 1 or tuple(value.shape[1:]) != tuple(sample_shape):
        raise ParityError(
            f"{name}: expected shape (B,{shape_text}) or {sample_shape}, "
            f"got {tuple(value.shape)}"
        )
    if value.shape[0] < 1:
        raise ParityError(f"{name}: batch size must be >= 1, got {value.shape[0]}")
    return value


def _check_batch(batch: Any) -> dict[str, np.ndarray]:
    """Validate a batch dict from :func:`build_batch` without copying it."""

    if not isinstance(batch, Mapping):
        raise ParityError(
            f"batch: expected a mapping with keys {list(_BATCH_KEYS)}, got "
            f"{type(batch).__name__}"
        )
    missing = [key for key in _BATCH_KEYS if key not in batch]
    if missing:
        raise ParityError(
            f"batch: missing keys {missing}; got {sorted(batch.keys())}"
        )
    extra = [key for key in batch if key not in _BATCH_KEYS]
    if extra:
        raise ParityError(
            f"batch: unexpected keys {sorted(extra)}; expected {list(_BATCH_KEYS)}"
        )

    checked: dict[str, np.ndarray] = {}
    for key, dtype, sample_shape in (
        ("play", np.uint8, _PLAY_SAMPLE_SHAPE),
        ("play_norm", np.float32, _PLAY_SAMPLE_SHAPE),
        ("hud", np.uint8, _HUD_SAMPLE_SHAPE),
        ("act_hist", np.uint8, _ACT_HIST_SAMPLE_SHAPE),
    ):
        array = batch[key]
        shape_text = ",".join(str(size) for size in sample_shape)
        if not isinstance(array, np.ndarray):
            raise ParityError(
                f"batch[{key!r}]: expected numpy.ndarray, got "
                f"{type(array).__name__}"
            )
        if array.dtype != dtype:
            raise ParityError(
                f"batch[{key!r}]: expected dtype {np.dtype(dtype).name}, got "
                f"{array.dtype}"
            )
        if array.ndim != len(sample_shape) + 1 or tuple(array.shape[1:]) != tuple(sample_shape):
            raise ParityError(
                f"batch[{key!r}]: expected shape (B,{shape_text}), got "
                f"{tuple(array.shape)}"
            )
        if array.shape[0] < 1:
            raise ParityError(
                f"batch[{key!r}]: batch size must be >= 1, got {array.shape[0]}"
            )
        checked[key] = array

    sizes = {key: int(array.shape[0]) for key, array in checked.items()}
    if len(set(sizes.values())) != 1:
        raise ParityError(f"batch rows disagree: {sizes}")
    if not np.isfinite(checked["play_norm"]).all():
        raise ParityError("batch['play_norm'] contains NaN or infinity")
    return checked


# ---------------------------------------------------------------------------
# model loading
# ---------------------------------------------------------------------------
def load_v3(
    checkpoint: str | Path,
    device: str | torch.device = "cpu",
) -> tuple[StudentV3, dict[str, Any]]:
    """Load the frozen v3 student in eval/no-grad mode, fail-closed.

    Every failure mode (missing file, empty file, garbage bytes, wrong schema or
    arch, mismatched obs spec, missing state-dict keys, wrong device) raises
    :class:`ParityError`; nothing is silently coerced.  The returned model has
    ``requires_grad`` cleared and is in ``eval()`` so BatchNorm uses its running
    statistics (a training-mode forward would fold the batch into the outputs
    and make any parity number meaningless).
    """

    target = _resolve_device(device)
    path = Path(checkpoint)
    if not path.is_file():
        raise ParityError(f"checkpoint does not exist or is not a file: {path}")
    if path.stat().st_size <= 0:
        raise ParityError(f"checkpoint is empty: {path}")

    try:
        model, meta = load_checkpoint_v3(path, device=str(target))
    except Exception as exc:  # noqa: BLE001 - fail-closed by design
        raise ParityError(
            f"{path}: cannot load a v3 checkpoint on {str(target)!r}: {exc}"
        ) from exc

    if not isinstance(model, StudentV3):
        raise ParityError(
            f"{path}: loader returned {type(model).__name__}, expected StudentV3"
        )
    model.eval()
    model.requires_grad_(False)
    if model.training:
        raise ParityError(f"{path}: model is still in training mode after load")
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise ParityError(f"{path}: model still has trainable parameters after load")
    _check_model_device(model, target)
    return model, dict(meta)


# ---------------------------------------------------------------------------
# batch construction
# ---------------------------------------------------------------------------
def build_batch(
    play_rows: np.ndarray,
    hud_rows: np.ndarray,
    act_hist_rows: np.ndarray,
) -> dict[str, np.ndarray]:
    """Run the v4.1.0 adapter over ``B`` rows and stack the result.

    ``play_rows`` is ``(B,4,112,96)`` uint8, ``hud_rows`` ``(B,56,160)`` uint8
    and ``act_hist_rows`` ``(B,8,18)`` uint8; the unbatched forms
    (``(4,112,96)`` / ``(56,160)`` / ``(8,18)``) are accepted as ``B=1``.

    Returns a new dict with exactly ``play`` / ``play_norm`` / ``hud`` /
    ``act_hist`` numpy arrays, each carrying the batch axis.  The returned
    arrays never alias the inputs and the inputs are never mutated.
    """

    play = _as_stacked(play_rows, "play_rows", _PLAY_SAMPLE_SHAPE, np.uint8)
    hud = _as_stacked(hud_rows, "hud_rows", _HUD_SAMPLE_SHAPE, np.uint8)
    act_hist = _as_stacked(
        act_hist_rows, "act_hist_rows", _ACT_HIST_SAMPLE_SHAPE, np.uint8
    )
    sizes = {
        "play_rows": int(play.shape[0]),
        "hud_rows": int(hud.shape[0]),
        "act_hist_rows": int(act_hist.shape[0]),
    }
    if len(set(sizes.values())) != 1:
        raise ParityError(f"batch rows disagree: {sizes}")

    rows: list[dict[str, np.ndarray]] = []
    for index in range(int(play.shape[0])):
        try:
            rows.append(encode_observation(play[index], hud[index], act_hist[index]))
        except ProtocolError as exc:
            raise ParityError(f"adapter rejected row {index}: {exc}") from exc

    return {key: np.stack([row[key] for row in rows], axis=0) for key in _BATCH_KEYS}


# ---------------------------------------------------------------------------
# forward
# ---------------------------------------------------------------------------
def forward_logits(
    model: StudentV3,
    batch: Mapping[str, np.ndarray],
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Forward one batch and return the ``move`` logits plus their argmax.

    ``play_norm`` is fed as float32, ``hud`` as ``float32 / 255.0`` with a
    channel axis and ``act_hist`` as float32, i.e. the exact tensors
    ``train_v3.batch_tensors`` builds.  The model must already live on
    ``device``; moving it here implicitly would hide device bugs.
    """

    target = _resolve_device(device)
    checked = _check_batch(batch)
    parameter_devices = _check_model_device(model, target)

    play = torch.from_numpy(
        np.array(checked["play_norm"], dtype=np.float32, copy=True, order="C")
    ).to(target)
    hud = torch.from_numpy(
        np.array(checked["hud"], dtype=np.uint8, copy=True, order="C")
    ).to(target)
    act_hist = torch.from_numpy(
        np.array(checked["act_hist"], dtype=np.uint8, copy=True, order="C")
    ).to(target)

    hud_float = hud.float().div_(_HUD_SCALE).unsqueeze(1)
    act_hist_float = act_hist.float()

    with torch.no_grad():
        output = model(play, hud_float, act_hist_float)

    move = output.move
    batch_size = int(play.shape[0])
    if move.ndim != 2 or tuple(move.shape) != (batch_size, N_MOVE_FOCUS):
        raise ParityError(
            f"model returned move logits of shape {tuple(move.shape)}, expected "
            f"({batch_size},{N_MOVE_FOCUS})"
        )
    logits = np.array(
        move.detach().to(device="cpu", dtype=torch.float32).numpy(),
        dtype=np.float32,
        copy=True,
    )
    if not np.isfinite(logits).all():
        raise ParityError("move logits contain NaN or infinity")

    return {
        "move": logits,
        "argmax": np.argmax(logits, axis=1).astype(np.int64),
        "batch_size": batch_size,
        "device": str(target),
        "parameter_devices": parameter_devices,
        "input_devices": {
            "play": str(play.device),
            "hud": str(hud_float.device),
            "act_hist": str(act_hist_float.device),
        },
        "input_dtypes": {
            "play": str(play.dtype),
            "hud": str(hud_float.dtype),
            "act_hist": str(act_hist_float.dtype),
        },
    }


def rnn_state_report(model: torch.nn.Module) -> dict[str, Any]:
    """Record whether the model has recurrent state that parity must carry.

    ``StudentV3`` is stateless (no ``RNN``/``LSTM``/``GRU``), so WP01.1a has no
    hidden state to compare; this function makes that explicit instead of
    letting the report imply a check that never happened.
    """

    module_types = sorted(
        {
            type(module).__name__
            for module in model.modules()
            if isinstance(module, torch.nn.RNNBase)
        }
    )
    present = bool(module_types)
    if present:  # pragma: no cover - the v3 checkpoint has no recurrent modules
        note = "recurrent modules present: " + ", ".join(module_types)
    else:
        note = "StudentV3 has no RNN/LSTM/GRU module; 无 RNN 状态可检查"
    return {"present": present, "modules": module_types, "note": note}


# ---------------------------------------------------------------------------
# parity checks
# ---------------------------------------------------------------------------
def _split_arrays(arrays: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Validate the ``{"play","hud","act_hist"}`` disk arrays used offline."""

    if not isinstance(arrays, Mapping):
        raise ParityError(
            "arrays_from_disk: expected a mapping with keys "
            f"{list(_ARRAY_KEYS)}, got {type(arrays).__name__}"
        )
    missing = [key for key in _ARRAY_KEYS if key not in arrays]
    if missing:
        raise ParityError(
            f"arrays_from_disk: missing keys {missing}; got {sorted(arrays.keys())}"
        )
    extra = [key for key in arrays if key not in _ARRAY_KEYS]
    if extra:
        raise ParityError(
            f"arrays_from_disk: unexpected keys {sorted(extra)}; expected "
            f"{list(_ARRAY_KEYS)}"
        )
    play = _as_stacked(arrays["play"], "arrays_from_disk['play']",
                       _PLAY_SAMPLE_SHAPE, np.uint8)
    hud = _as_stacked(arrays["hud"], "arrays_from_disk['hud']",
                      _HUD_SAMPLE_SHAPE, np.uint8)
    act_hist = _as_stacked(arrays["act_hist"], "arrays_from_disk['act_hist']",
                           _ACT_HIST_SAMPLE_SHAPE, np.uint8)
    sizes = [int(play.shape[0]), int(hud.shape[0]), int(act_hist.shape[0])]
    if len(set(sizes)) != 1:
        raise ParityError(
            f"arrays_from_disk rows disagree: play={sizes[0]} hud={sizes[1]} "
            f"act_hist={sizes[2]}"
        )
    return play, hud, act_hist


def offline_vs_online(
    checkpoint: str | Path,
    arrays_from_disk: Mapping[str, np.ndarray],
    *,
    device: str | torch.device = "cpu",
    tolerance: float | None = None,
) -> dict[str, Any]:
    """Compare the offline batch path with the per-decision online path.

    ``arrays_from_disk`` holds the raw ``uint8`` rows read from the shard's
    ``play96x112.npy`` / ``hud.npy`` / ``act_hist.npy``.  The offline path runs
    :func:`build_batch` (one adapter call over the whole slice) and one forward;
    the online path rebuilds each decision with ``stack_frames`` +
    :func:`encode_observation` and forwards it with ``B=1``, exactly like the
    live loop.  Logits must agree within ``tolerance`` (default ``1e-5`` on CPU,
    ``1e-4`` on CUDA), argmax must match per row, and the ``play`` planes and
    ``play_norm`` values must be byte-exact.  Inputs are hashed before and after
    to prove nothing was rewritten.
    """

    target = _resolve_device(device)
    if tolerance is None:
        tolerance = CPU_LOGIT_TOL if target.type == "cpu" else CUDA_LOGIT_TOL
    if isinstance(tolerance, bool) or not isinstance(tolerance, (int, float)):
        raise ParityError(f"tolerance must be a positive number, got {tolerance!r}")
    if not float(tolerance) > 0:
        raise ParityError(f"tolerance must be positive, got {tolerance!r}")
    tolerance = float(tolerance)

    play, hud, act_hist = _split_arrays(arrays_from_disk)
    batch_size = int(play.shape[0])
    checkpoint_path = Path(checkpoint)
    checkpoint_sha = sha256_file(checkpoint_path)
    before = {key: _array_sha256(value) for key, value in
              (("play", play), ("hud", hud), ("act_hist", act_hist))}

    model, meta = load_v3(checkpoint_path, target)

    started = time.perf_counter()
    offline_started = time.perf_counter()
    offline_batch = build_batch(play, hud, act_hist)
    offline = forward_logits(model, offline_batch, target)
    offline_seconds = time.perf_counter() - offline_started

    online_seconds = 0.0
    online_moves: list[np.ndarray] = []
    online_play: list[np.ndarray] = []
    online_play_norm: list[np.ndarray] = []
    for index in range(batch_size):
        row_started = time.perf_counter()
        frames = stack_frames(
            [play[index, frame] for frame in range(FRAME_STACK)]
        )
        observation = encode_observation(frames, hud[index], act_hist[index])
        row_batch = {
            key: observation[key][np.newaxis, ...] for key in _BATCH_KEYS
        }
        row = forward_logits(model, row_batch, target)
        online_seconds += time.perf_counter() - row_started
        online_moves.append(row["move"][0])
        online_play.append(observation["play"])
        online_play_norm.append(observation["play_norm"])

    online_move = np.stack(online_moves, axis=0)
    delta = np.abs(offline["move"] - online_move)
    max_abs = float(delta.max()) if delta.size else 0.0
    per_row = [float(value) for value in delta.max(axis=1)]
    argmax_online = np.argmax(online_move, axis=1).astype(np.int64)
    argmax_match = int(np.count_nonzero(offline["argmax"] == argmax_online))

    play_uint8_equal = all(
        offline_batch["play"][index].tobytes() == play[index].tobytes()
        and online_play[index].tobytes() == play[index].tobytes()
        for index in range(batch_size)
    )
    reference_norm = play.astype(np.float32) / 255.0
    play_norm_exact = bool(
        np.array_equal(offline_batch["play_norm"], reference_norm)
        and all(
            np.array_equal(online_play_norm[index], reference_norm[index])
            for index in range(batch_size)
        )
    )
    after = {key: _array_sha256(value) for key, value in
             (("play", play), ("hud", hud), ("act_hist", act_hist))}
    inputs_unchanged = before == after

    passed = bool(
        max_abs <= tolerance
        and argmax_match == batch_size
        and play_uint8_equal
        and play_norm_exact
        and inputs_unchanged
    )
    return {
        "schema": PARITY_SCHEMA,
        "check": "offline_vs_online",
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_parameters": meta.get("parameters"),
        "checkpoint_arch": meta.get("arch"),
        "device": str(target),
        "batch_size": batch_size,
        "online_batch_size": 1,
        "tolerance": tolerance,
        "max_abs": max_abs,
        "max_abs_per_row": per_row,
        "mean_abs": float(delta.mean()) if delta.size else 0.0,
        "argmax_match": argmax_match,
        "argmax_total": batch_size,
        "argmax_all_equal": argmax_match == batch_size,
        "offline_argmax": [int(value) for value in offline["argmax"]],
        "online_argmax": [int(value) for value in argmax_online],
        "play_uint8_equal": bool(play_uint8_equal),
        "play_norm_exact": play_norm_exact,
        "inputs_unchanged": bool(inputs_unchanged),
        "input_sha256": before,
        "rnn": rnn_state_report(model),
        "offline_seconds": offline_seconds,
        "online_seconds": online_seconds,
        "seconds": time.perf_counter() - started,
        "passed": passed,
    }


def _skipped_cpu_gpu_report(
    checkpoint: Path,
    checkpoint_sha: str,
    batch_size: int,
    reason: str,
) -> dict[str, Any]:
    return {
        "schema": PARITY_SCHEMA,
        "check": "cpu_gpu_parity",
        "skipped": True,
        "reason": reason,
        "passed": False,
        "batch_size": int(batch_size),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": checkpoint_sha,
        "tolerance": CUDA_LOGIT_TOL,
    }


def cpu_gpu_parity(
    checkpoint: str | Path,
    batch: Mapping[str, np.ndarray],
    *,
    device: str | torch.device = "cuda",
) -> dict[str, Any]:
    """Forward ``batch`` on CPU and CUDA and compare the ``move`` logits.

    Requires ``max_abs <= 1e-4`` and per-row argmax equality, and additionally
    proves that both models sit on the requested devices with identical weights
    (a CPU/GPU logit match from two different checkpoints would prove nothing).
    When CUDA is unavailable the function returns
    ``{"skipped": True, "reason": ..., "passed": False}``; it never fabricates a
    pass.
    """

    if _device_type(device) != "cuda":
        raise ParityError(
            f"cpu_gpu_parity needs a CUDA device, got {device!r}"
        )
    checked = _check_batch(batch)
    batch_size = int(checked["play"].shape[0])
    checkpoint_path = Path(checkpoint)
    checkpoint_sha = sha256_file(checkpoint_path)
    if not torch.cuda.is_available():
        return _skipped_cpu_gpu_report(
            checkpoint_path,
            checkpoint_sha,
            batch_size,
            "torch.cuda.is_available() is False; no CPU/GPU comparison was run",
        )

    target = _resolve_device(device)
    started = time.perf_counter()
    cpu_model, cpu_meta = load_v3(checkpoint_path, "cpu")
    gpu_model, gpu_meta = load_v3(checkpoint_path, target)
    if gpu_meta.get("parameters") != cpu_meta.get("parameters"):
        raise ParityError(
            "the CPU and GPU loads disagree on the checkpoint parameter count: "
            f"{cpu_meta.get('parameters')} vs {gpu_meta.get('parameters')}"
        )

    cpu_state = cpu_model.state_dict()
    gpu_state = gpu_model.state_dict()
    if tuple(cpu_state) != tuple(gpu_state):
        raise ParityError("CPU and GPU models expose different state_dict keys")
    weights_max_abs_diff = 0.0
    weights_identical = True
    for key, cpu_value in cpu_state.items():
        gpu_value = gpu_state[key]
        if cpu_value.shape != gpu_value.shape or cpu_value.dtype != gpu_value.dtype:
            raise ParityError(
                f"state_dict[{key!r}] differs between the CPU and GPU models: "
                f"{tuple(cpu_value.shape)}/{cpu_value.dtype} vs "
                f"{tuple(gpu_value.shape)}/{gpu_value.dtype}"
            )
        cpu_flat = cpu_value.detach().to(device="cpu").float()
        gpu_flat = gpu_value.detach().to(device="cpu").float()
        if cpu_flat.numel():
            weights_max_abs_diff = max(
                weights_max_abs_diff, float((cpu_flat - gpu_flat).abs().max())
            )
        if not torch.equal(cpu_flat, gpu_flat):
            weights_identical = False

    cpu_out = forward_logits(cpu_model, checked, "cpu")
    torch.cuda.synchronize(target)
    gpu_out = forward_logits(gpu_model, checked, target)
    torch.cuda.synchronize(target)

    delta = np.abs(cpu_out["move"] - gpu_out["move"])
    max_abs = float(delta.max()) if delta.size else 0.0
    argmax_match = int(
        np.count_nonzero(cpu_out["argmax"] == gpu_out["argmax"])
    )
    devices_ok = bool(
        all(name == "cpu" for name in cpu_out["parameter_devices"])
        and all(name.startswith("cuda") for name in gpu_out["parameter_devices"])
        and cpu_out["input_devices"]["play"] == "cpu"
        and gpu_out["input_devices"]["play"].startswith("cuda")
    )
    passed = bool(
        weights_identical
        and max_abs <= CUDA_LOGIT_TOL
        and argmax_match == batch_size
        and devices_ok
    )
    report = {
        "schema": PARITY_SCHEMA,
        "check": "cpu_gpu_parity",
        "skipped": False,
        "checkpoint": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha,
        "checkpoint_parameters": cpu_meta.get("parameters"),
        "batch_size": batch_size,
        "cpu_device": "cpu",
        "gpu_device": str(target),
        "gpu_name": torch.cuda.get_device_name(target),
        "torch": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "tolerance": CUDA_LOGIT_TOL,
        "max_abs": max_abs,
        "mean_abs": float(delta.mean()) if delta.size else 0.0,
        "argmax_match": argmax_match,
        "argmax_total": batch_size,
        "argmax_all_equal": argmax_match == batch_size,
        "cpu_argmax": [int(value) for value in cpu_out["argmax"]],
        "gpu_argmax": [int(value) for value in gpu_out["argmax"]],
        "weights_identical": bool(weights_identical),
        "weights_max_abs_diff": weights_max_abs_diff,
        "cpu_parameter_devices": cpu_out["parameter_devices"],
        "gpu_parameter_devices": gpu_out["parameter_devices"],
        "cpu_input_devices": cpu_out["input_devices"],
        "gpu_input_devices": gpu_out["input_devices"],
        "cpu_input_dtypes": cpu_out["input_dtypes"],
        "devices_ok": devices_ok,
        "rnn": rnn_state_report(cpu_model),
        "seconds": time.perf_counter() - started,
        "passed": passed,
    }
    del gpu_model, gpu_state
    torch.cuda.empty_cache()
    return report


# ---------------------------------------------------------------------------
# disk readers
# ---------------------------------------------------------------------------
def _row_index(rows: Any) -> np.ndarray:
    if isinstance(rows, bool):
        raise ParityError(f"rows must be row indices, got bool {rows!r}")
    if isinstance(rows, (int, np.integer)):
        values = [int(rows)]
    else:
        if isinstance(rows, (str, bytes, bytearray)):
            raise ParityError(
                f"rows must be ints, got {type(rows).__name__}={rows!r}"
            )
        try:
            values = [int(value) for value in rows]
        except (TypeError, ValueError) as exc:
            raise ParityError(f"rows must be ints, got {rows!r}: {exc}") from exc
    if not values:
        raise ParityError("rows must select at least one row")
    if any(value < 0 for value in values):
        raise ParityError(f"rows must be >= 0, got {values}")
    return np.asarray(values, dtype=np.int64)


def load_obs_rows(
    obs_dir: str | Path,
    rows: Iterable[int] | int = (0,),
) -> dict[str, np.ndarray]:
    """Read selected rows of a D1 shard ``obs/`` directory through ``mmap``.

    Only the selected rows are materialised as writable copies; the shard files
    are opened with ``mmap_mode="r"`` so a 145 MB ``play96x112.npy`` is never
    loaded whole.  Returns ``{"play","hud","act_hist"}`` arrays with the batch
    axis, ready for :func:`build_batch` / :func:`offline_vs_online`.
    """

    directory = Path(obs_dir)
    if not directory.is_dir():
        raise ParityError(f"observation directory does not exist: {directory}")
    index = _row_index(rows)
    arrays: dict[str, np.ndarray] = {}
    counts: set[int] = set()
    for key in _ARRAY_KEYS:
        path = directory / _SHARD_FILES[key]
        if not path.is_file():
            raise ParityError(f"missing observation file: {path}")
        data = np.load(path, mmap_mode="r")
        sample_shape = _SAMPLE_SHAPES[key]
        shape_text = ",".join(str(size) for size in sample_shape)
        if not isinstance(data, np.ndarray):
            raise ParityError(f"{path}: expected one .npy array")
        if data.dtype != np.uint8:
            raise ParityError(f"{path}: expected uint8, got {data.dtype}")
        if data.ndim != len(sample_shape) + 1 or tuple(data.shape[1:]) != tuple(sample_shape):
            raise ParityError(
                f"{path}: expected shape (N,{shape_text}), got {tuple(data.shape)}"
            )
        count = int(data.shape[0])
        counts.add(count)
        out_of_range = index[index >= count]
        if out_of_range.size:
            raise ParityError(
                f"{path}: row {int(out_of_range[0])} out of range for {count} rows"
            )
        arrays[key] = np.array(data[index], dtype=np.uint8, copy=True, order="C")
    if len(counts) != 1:
        raise ParityError(f"shard arrays disagree on row count: {sorted(counts)}")
    return arrays


def write_report(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write ``payload`` as UTF-8 JSON with LF newlines and a trailing newline.

    The file is written as bytes so no platform newline translation can sneak a
    CRLF into the evidence; non-serialisable payloads (including NaN/Infinity)
    raise :class:`ParityError` instead of emitting invalid JSON.
    """

    if not isinstance(payload, Mapping):
        raise ParityError(
            f"payload: expected a mapping, got {type(payload).__name__}"
        )
    try:
        text = json.dumps(dict(payload), ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ParityError(f"payload is not JSON-serialisable: {exc}") from exc
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_bytes((text + "\n").encode("utf-8"))
    return destination


def _environment() -> dict[str, Any]:
    cuda_available = bool(torch.cuda.is_available())
    return {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "cuda_available": cuda_available,
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "gpu": torch.cuda.get_device_name(0) if cuda_available else None,
        "platform": platform.platform(),
    }


# ---------------------------------------------------------------------------
# evidence payload
# ---------------------------------------------------------------------------
def build_parity_payload(
    checkpoint: str | Path,
    arrays_from_disk: Mapping[str, np.ndarray],
    *,
    obs_dir: str | Path | None = None,
    rows: Iterable[int] | int | None = None,
    cuda_device: str | torch.device = "cuda",
    include_cuda: bool = True,
) -> dict[str, Any]:
    """Assemble the complete ``parity.json`` payload for WP01.1a.

    Runs the offline-vs-online check at ``B=1`` and ``B=min(4, rows)``, then the
    CPU-vs-CUDA check for both batches (or records an explicit skip).  The
    payload only reports ``passed`` when every executed check passed *and* the
    CUDA half actually ran.
    """

    checkpoint_path = Path(checkpoint)
    checkpoint_sha = sha256_file(checkpoint_path)
    play, hud, act_hist = _split_arrays(arrays_from_disk)
    total = int(play.shape[0])
    if total < 1:
        raise ParityError("arrays_from_disk must contain at least one row")

    one = {"play": play[:1], "hud": hud[:1], "act_hist": act_hist[:1]}
    batch_n = min(total, 4)
    four = {
        "play": play[:batch_n],
        "hud": hud[:batch_n],
        "act_hist": act_hist[:batch_n],
    }

    started = time.perf_counter()
    model, meta = load_v3(checkpoint_path, "cpu")
    rnn = rnn_state_report(model)
    del model

    offline_one = offline_vs_online(checkpoint_path, one)
    offline_n = offline_vs_online(checkpoint_path, four)

    if include_cuda:
        gpu_one = cpu_gpu_parity(
            checkpoint_path, build_batch(one["play"], one["hud"], one["act_hist"]),
            device=cuda_device,
        )
        gpu_n = cpu_gpu_parity(
            checkpoint_path,
            build_batch(four["play"], four["hud"], four["act_hist"]),
            device=cuda_device,
        )
    else:
        reason = "CUDA half disabled by include_cuda=False"
        gpu_one = _skipped_cpu_gpu_report(
            checkpoint_path, checkpoint_sha, 1, reason
        )
        gpu_n = _skipped_cpu_gpu_report(
            checkpoint_path, checkpoint_sha, batch_n, reason
        )

    cuda_skipped = bool(gpu_one.get("skipped") or gpu_n.get("skipped"))
    offline_passed = bool(offline_one["passed"] and offline_n["passed"])
    cuda_passed = (not cuda_skipped) and bool(
        gpu_one.get("passed") and gpu_n.get("passed")
    )

    if rows is None:
        selected_rows = list(range(total))
    elif isinstance(rows, (int, np.integer)) and not isinstance(rows, bool):
        selected_rows = [int(rows)]
    else:
        selected_rows = [int(value) for value in rows]

    sample: dict[str, Any] = {
        "dir": str(Path(obs_dir)) if obs_dir is not None else None,
        "rows": selected_rows,
        "row_count": len(selected_rows),
        "batch_sizes": [1, batch_n],
        "shape": {
            key: list(_SAMPLE_SHAPES[key]) for key in _ARRAY_KEYS
        },
        "sha256": {},
        "source": {},
    }
    if obs_dir is not None:
        directory = Path(obs_dir)
        for key in _ARRAY_KEYS:
            path = directory / _SHARD_FILES[key]
            sample["source"][key] = str(path)
            sample["sha256"][key] = (
                sha256_file(path) if path.is_file() else None
            )

    payload: dict[str, Any] = {
        "schema": PARITY_SCHEMA,
        "generated_at": _utc_now(),
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": checkpoint_sha,
            "bytes": int(checkpoint_path.stat().st_size),
            "schema": meta.get("schema"),
            "arch": meta.get("arch"),
            "obs_spec_version": meta.get("obs_spec_version"),
            "parameters": meta.get("parameters"),
            "canonical_architecture": meta.get("canonical_architecture"),
        },
        "model_inputs": {
            "play": "play_norm float32 (B,4,112,96), uint8 / 255.0",
            "hud": "uint8 (B,56,160) / 255.0 -> float32 (B,1,56,160)",
            "act_hist": "uint8 (B,8,18) -> float32 (B,8,18)",
            "source": "model_v3.HudEncoder / ActionHistoryEncoder, train_v3.batch_tensors",
        },
        "tolerances": {
            "cpu_offline_vs_online": CPU_LOGIT_TOL,
            "cpu_vs_cuda": CUDA_LOGIT_TOL,
        },
        "sample": sample,
        "checks": {
            "offline_vs_online_batch1": offline_one,
            "offline_vs_online_batchN": offline_n,
            "cpu_vs_cuda_batch1": gpu_one,
            "cpu_vs_cuda_batchN": gpu_n,
        },
        "cuda_skipped": cuda_skipped,
        "skip_reason": (
            gpu_one.get("reason") if cuda_skipped else None
        ),
        "rnn": rnn,
        "environment": _environment(),
        "limitations": [
            "only the selected rows of one D1 shard were used; this is not the "
            "full D1 dataset",
            "no game launch, no training, no data collection",
            "one frozen checkpoint (v3-bc1) only",
            "StudentV3 has no RNN/LSTM/GRU; 无 RNN 状态可检查",
        ],
        "seconds": time.perf_counter() - started,
        "passed": bool(offline_passed and cuda_passed),
    }
    return payload


# ---------------------------------------------------------------------------
# command line front-end
# ---------------------------------------------------------------------------
def _parse_rows(text: str) -> list[int]:
    if not isinstance(text, str):
        raise ParityError(f"--rows must be a comma separated string, got {text!r}")
    values: list[int] = []
    for chunk in text.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        try:
            values.append(int(chunk))
        except ValueError as exc:
            raise ParityError(f"--rows: {chunk!r} is not an int") from exc
    if not values:
        raise ParityError(f"--rows selected no rows: {text!r}")
    return values


def main(argv: Sequence[str] | None = None) -> int:
    """``python -m touhou_rl.v410.parity`` entry point (evidence generation)."""

    parser = argparse.ArgumentParser(
        prog="python -m touhou_rl.v410.parity",
        description=(
            "WP01.1a offline/online and CPU/GPU forward parity for the v3 "
            "student (offline only: no game, no training, no collection)."
        ),
    )
    parser.add_argument("--checkpoint", required=True, help="v3 checkpoint path")
    parser.add_argument(
        "--obs-dir", required=True, help="D1 shard obs/ directory"
    )
    parser.add_argument(
        "--rows", default="0", help="comma separated shard row indices (default 0)"
    )
    parser.add_argument("--out", default="", help="write the JSON report here")
    parser.add_argument(
        "--cuda-device", default="cuda", help="CUDA device (default 'cuda')"
    )
    parser.add_argument(
        "--no-cuda",
        action="store_true",
        help="skip the CUDA half explicitly (never reported as a pass)",
    )
    args = parser.parse_args(list(argv) if argv is not None else None)

    checkpoint = Path(args.checkpoint)
    obs_dir = Path(args.obs_dir)
    try:
        rows = _parse_rows(args.rows)
        arrays = load_obs_rows(obs_dir, rows)
        payload = build_parity_payload(
            checkpoint,
            arrays,
            obs_dir=obs_dir,
            rows=rows,
            cuda_device=args.cuda_device,
            include_cuda=not args.no_cuda,
        )
        command = "python -m touhou_rl.v410.parity " + " ".join(
            [f"--checkpoint {checkpoint}", f"--obs-dir {obs_dir}",
             f"--rows {','.join(str(row) for row in rows)}"]
            + ([] if args.no_cuda else [f"--cuda-device {args.cuda_device}"])
            + ([f"--out {args.out}"] if args.out else [])
        )
        payload["command"] = command
        if args.out:
            destination = Path(args.out)
            payload["report_path"] = str(destination)
            write_report(destination, payload)
    except ParityError as exc:
        print(f"parity: {exc}", file=sys.stderr)
        return 2

    checks = payload["checks"]
    summary = {
        "passed": payload["passed"],
        "cuda_skipped": payload["cuda_skipped"],
        "offline_vs_online_batch1_max_abs": checks[
            "offline_vs_online_batch1"
        ]["max_abs"],
        "offline_vs_online_batchN_max_abs": checks[
            "offline_vs_online_batchN"
        ]["max_abs"],
        "cpu_vs_cuda_batch1_max_abs": checks["cpu_vs_cuda_batch1"].get("max_abs"),
        "cpu_vs_cuda_batchN_max_abs": checks["cpu_vs_cuda_batchN"].get("max_abs"),
        "report_path": payload.get("report_path"),
    }
    print(json.dumps(summary, ensure_ascii=False, sort_keys=True))
    if payload["cuda_skipped"]:
        print(
            "parity: CUDA half skipped; CPU-only parity does not satisfy "
            "WP01.1a",
            file=sys.stderr,
        )
    return 0 if payload["passed"] else 1


if __name__ == "__main__":  # pragma: no cover - exercised via the CLI
    raise SystemExit(main())
