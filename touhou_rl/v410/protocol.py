"""v4.1.0 WP01.0 minimal protocol: constants, seed policy, decision alignment.

This module is deliberately pure: it imports only the standard library, never
launches the game, never trains, never collects data and never touches sealed
assets.  It is the single source of truth for the protocol constants that
``configs/v410/protocol.json`` mirrors, so that a config edit that drifts from
the code is detectable (:func:`config_payload` is the exact expected document).

The contract implemented here is the v4.1.0 §4.2 / WP01.0 slice:

* a decision spans :data:`DECISION_FRAMES` (2) frames;
* a collection block spans :data:`COLLECTION_BLOCK_FRAMES` (4) frames, i.e.
  exactly 2 decision slots, and each slot keeps its *own* label;
* the observation stacks the last :data:`FRAME_STACK` (4) frames oldest-first;
* the action space is :data:`N_MOVE_FOCUS` (18) move/focus actions plus a
  binary bomb channel (:data:`BOMB_BINARY`);
* the action history is the last :data:`ACTION_HISTORY` (8) executed actions,
  oldest-first, excluding the current action;
* seeds are partitioned by purpose and the partitions must stay disjoint.
"""

from __future__ import annotations

import hashlib
import json
import numbers
from typing import Any, Iterable

__all__ = [
    "PROTOCOL_VERSION",
    "DECISION_FRAMES",
    "COLLECTION_BLOCK_FRAMES",
    "FRAME_STACK",
    "STACK_ORDER",
    "N_MOVE_FOCUS",
    "BOMB_BINARY",
    "ACTION_HISTORY",
    "PLAY_SHAPE",
    "HUD_SHAPE",
    "PLAY_DTYPE",
    "NORMALIZE",
    "TERMINATION_TYPES",
    "SEED_PURPOSES",
    "ProtocolError",
    "assert_seed_allowed",
    "validate_action_history",
    "decision_alignment",
    "protocol_digest",
    "protocol_constants",
    "canonical_json",
    "seed_ranges_spec",
    "config_payload",
]

# --------------------------------------------------------------------------
# Constants (v4.1.0 §4.2)
# --------------------------------------------------------------------------

PROTOCOL_VERSION = "v410-protocol/1"

DECISION_FRAMES = 2
COLLECTION_BLOCK_FRAMES = 4
FRAME_STACK = 4
STACK_ORDER = "oldest-first t-3,t-2,t-1,t"

N_MOVE_FOCUS = 18
BOMB_BINARY = 2

ACTION_HISTORY = 8

PLAY_SHAPE = (112, 96)
HUD_SHAPE = (56, 160)

PLAY_DTYPE = "uint8"
NORMALIZE = "float32 / 255.0"

TERMINATION_TYPES = ("first_death", "stage_clear", "game_over", "cap")

SEED_PURPOSES = ("train", "dev", "confirm", "diagnostic")


class ProtocolError(RuntimeError):
    """Raised when a protocol invariant, seed policy or shape contract breaks."""


# --------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------


def _as_int(value: Any, name: str) -> int:
    """Return ``value`` as ``int`` or raise :class:`ProtocolError`.

    ``bool`` is rejected even though it is an ``int`` subclass: a boolean seed
    or action index is always a bug, never an intent.
    """

    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ProtocolError(
            f"{name}: expected an int, got {type(value).__name__}={value!r}"
        )
    return int(value)


def _as_sequence(value: Any, name: str) -> list[Any]:
    if isinstance(value, (str, bytes, bytearray)):
        raise ProtocolError(
            f"{name}: expected a sequence of ints, got {type(value).__name__}={value!r}"
        )
    try:
        return list(value)
    except TypeError as exc:  # not iterable
        raise ProtocolError(
            f"{name}: expected a sequence of ints, got {type(value).__name__}={value!r}"
        ) from exc


# --------------------------------------------------------------------------
# Seed policy
# --------------------------------------------------------------------------


def seed_ranges_spec() -> dict[str, Any]:
    """Return the seed partition as a JSON-ready dict (inclusive bounds).

    * ``train``      1..49_999, excluding 1_000..1_099 (development diagnostics
      and candidate selection) and 60_000..60_199 (legacy confirmation seeds,
      permanently banned from training).
    * ``dev``        1_000..1_099, the only seeds for development diagnostics,
      candidate selection and reserved development checks.
    * ``confirm``    61_000..61_499, the new formal confirmation batch.  Never
      usable for training.
    * ``diagnostic`` 1..49_999, excluding 60_000..60_199; informal diagnostics
      only, which must be labelled as *not* confirmation.
    """

    return {
        "train": {
            "start": 1,
            "end": 49999,
            "exclude": [[1000, 1099], [60000, 60199]],
            "purpose": "training only",
            "rationale": (
                "development and legacy-confirmation seeds stay out of training "
                "so that dev selection and formal confirmation remain unbiased"
            ),
        },
        "dev": {
            "start": 1000,
            "end": 1099,
            "exclude": [],
            "purpose": "development diagnostics, candidate selection, reserved dev checks",
            "rationale": "dev seeds must never be trained on",
        },
        "confirm": {
            "start": 61000,
            "end": 61499,
            "exclude": [],
            "purpose": "new formal confirmation batch",
            "rationale": "confirmation seeds must never be trained on",
        },
        "diagnostic": {
            "start": 1,
            "end": 49999,
            "exclude": [[60000, 60199]],
            "purpose": "informal diagnostics; never confirmation evidence",
            "rationale": "diagnostic runs must be labelled as non-confirmation",
        },
    }


def assert_seed_allowed(seed: int, purpose: str) -> int:
    """Validate ``seed`` against the partition for ``purpose`` and return it.

    Every rejection message names the seed, the purpose and the allowed range,
    so a failing log is self-explanatory.
    """

    if not isinstance(purpose, str):
        raise ProtocolError(
            f"assert_seed_allowed: purpose must be a str, got "
            f"{type(purpose).__name__}={purpose!r} (seed={seed!r}); "
            f"allowed purposes are {list(SEED_PURPOSES)}"
        )
    if purpose not in SEED_PURPOSES:
        raise ProtocolError(
            f"assert_seed_allowed: unknown purpose {purpose!r} for seed {seed!r}; "
            f"allowed purposes are {list(SEED_PURPOSES)}"
        )

    value = _as_int(seed, f"assert_seed_allowed(seed, purpose={purpose!r})")
    spec = seed_ranges_spec()[purpose]
    low, high = int(spec["start"]), int(spec["end"])
    excludes = [tuple(int(v) for v in pair) for pair in spec["exclude"]]

    if not low <= value <= high:
        raise ProtocolError(
            f"assert_seed_allowed: seed {value} is outside the allowed range for "
            f"purpose {purpose!r}: allowed {low}..{high}"
            + (f" excluding {excludes}" if excludes else "")
        )
    for ex_low, ex_high in excludes:
        if ex_low <= value <= ex_high:
            raise ProtocolError(
                f"assert_seed_allowed: seed {value} is reserved and forbidden for "
                f"purpose {purpose!r}: allowed {low}..{high} excluding "
                f"{ex_low}..{ex_high}"
            )
    return value


# --------------------------------------------------------------------------
# Action history
# --------------------------------------------------------------------------


def validate_action_history(
    history: Iterable[int], *, length: int = ACTION_HISTORY
) -> tuple[int, ...]:
    """Normalise an action history to a tuple of ``length`` actions.

    The history is oldest-first, contains only move/focus actions in
    ``0..N_MOVE_FOCUS-1`` and must *not* contain the current action.  When more
    than ``length`` actions are supplied the most recent ``length`` entries are
    kept; fewer than ``length`` entries is an error (use the adapter to pad).
    """

    window = _as_int(length, "validate_action_history(length=...)")
    if window <= 0:
        raise ProtocolError(
            f"validate_action_history: length must be positive, got {window}"
        )

    items = _as_sequence(history, "validate_action_history(history)")
    if len(items) < window:
        raise ProtocolError(
            f"validate_action_history: expected at least {window} actions, "
            f"got {len(items)}"
        )

    tail = items[-window:]
    normalised: list[int] = []
    for offset, action in enumerate(tail):
        index = len(items) - window + offset
        if isinstance(action, bool) or not isinstance(action, numbers.Integral):
            raise ProtocolError(
                f"validate_action_history: action at index {index} must be an int "
                f"in 0..{N_MOVE_FOCUS - 1}, got "
                f"{type(action).__name__}={action!r}"
            )
        value = int(action)
        if not 0 <= value < N_MOVE_FOCUS:
            raise ProtocolError(
                f"validate_action_history: action at index {index} is out of range: "
                f"got {value}, allowed 0..{N_MOVE_FOCUS - 1}"
            )
        normalised.append(value)
    return tuple(normalised)


# --------------------------------------------------------------------------
# Decision / collection alignment
# --------------------------------------------------------------------------


def decision_alignment(
    collection_block_frames: int = COLLECTION_BLOCK_FRAMES,
) -> dict[str, Any]:
    """Describe how a collection block maps onto decision slots.

    A collection block of :data:`COLLECTION_BLOCK_FRAMES` (4) frames is exactly
    two 2-frame decision slots.  The label of a slot belongs to that slot only:
    the second slot's label must never be reused as the first slot's label.
    """

    block = _as_int(collection_block_frames, "decision_alignment(collection_block_frames)")
    if block <= 0:
        raise ProtocolError(
            f"decision_alignment: collection_block_frames must be positive, got {block}"
        )
    if block % DECISION_FRAMES != 0:
        raise ProtocolError(
            f"decision_alignment: a collection block of {block} frames is not a "
            f"whole number of {DECISION_FRAMES}-frame decisions"
        )

    slots = block // DECISION_FRAMES
    return {
        "block_frames": block,
        "decision_frames": DECISION_FRAMES,
        "slots_per_block": slots,
        "slot_frames": [
            [slot * DECISION_FRAMES, (slot + 1) * DECISION_FRAMES - 1]
            for slot in range(slots)
        ],
        "frame_stack": FRAME_STACK,
        "stack_order": STACK_ORDER,
        "label_owner": "slot",
        "label_scope": "current slot only",
        "label_policy": (
            "exactly one label per decision slot; a slot's label is valid for that "
            "slot's frames only and must never be attributed to another slot (the "
            "second slot's label must never be used as the first slot's label, and "
            "vice versa)"
        ),
        "forbidden_label_reuse": [
            "second slot label used as first slot label",
            "first slot label used as second slot label",
            "block-level label substituted for either slot label",
        ],
        "label_bleed_allowed": False,
        "sample_scope": "decision",
        "collection_block_scope": (
            "a 4-frame collection block is stored as 2 independent decision samples"
        ),
    }


# --------------------------------------------------------------------------
# Canonical digest / config mirror
# --------------------------------------------------------------------------


def canonical_json(payload: Any) -> str:
    """Return the canonical JSON used by :func:`protocol_digest`."""

    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    )


def config_payload() -> dict[str, Any]:
    """Return the exact document expected in ``configs/v410/protocol.json``."""

    return {
        "schema": "v410-protocol-config/1",
        "protocol_version": PROTOCOL_VERSION,
        "decision_frames": DECISION_FRAMES,
        "collection_block_frames": COLLECTION_BLOCK_FRAMES,
        "frame_stack": FRAME_STACK,
        "stack_order": STACK_ORDER,
        "n_move_focus": N_MOVE_FOCUS,
        "bomb_binary": BOMB_BINARY,
        "action_history": ACTION_HISTORY,
        "play_shape": list(PLAY_SHAPE),
        "hud_shape": list(HUD_SHAPE),
        "play_dtype": PLAY_DTYPE,
        "normalize": NORMALIZE,
        "termination_types": list(TERMINATION_TYPES),
        "seed_ranges": seed_ranges_spec(),
        "decision_alignment": decision_alignment(COLLECTION_BLOCK_FRAMES),
        "notes": [
            "protocol only: no game launch, no collection, no training",
            "seed partitions are disjoint by design; dev and confirmation seeds are never trainable",
            "diagnostic runs are not confirmation evidence",
        ],
    }


def protocol_constants() -> dict[str, Any]:
    """Return the canonical constant payload hashed by :func:`protocol_digest`.

    It is :func:`config_payload` without the config-only ``schema`` and
    ``notes`` keys, so the digest can be recomputed directly from the checked-in
    ``configs/v410/protocol.json`` document.
    """

    payload = config_payload()
    payload.pop("schema", None)
    payload.pop("notes", None)
    return payload


def protocol_digest() -> str:
    """Return the lowercase hex sha256 of the canonical protocol constants."""

    return hashlib.sha256(
        canonical_json(protocol_constants()).encode("utf-8")
    ).hexdigest()
