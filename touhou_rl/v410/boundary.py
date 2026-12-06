"""v4.1.0 WP01.2a information boundary, strict feedback and termination semantics.

The module is deliberately pure numpy / stdlib: it never launches the game,
never trains, never collects data and never reads referee or engine memory.  It
pins down the *pixel-only* information boundary of the v4.1.0 policy contract:

* :func:`strict_observation` exposes exactly the four observation keys produced
  by :func:`touhou_rl.v410.adapters.encode_observation` and nothing else;
* :data:`PRIVILEGED_KEYS` names every field that must never reach a policy,
  a feedback path or a termination classifier, and
  :func:`assert_no_privilege` enforces that recursively;
* :class:`StrictPixelPolicy` is a deterministic **interface stub** that maps
  ``play_norm`` / ``hud`` / ``act_hist`` to 18 move logits plus one bomb logit.
  It is *not* a capability claim: the weights are fixed splitmix64-derived
  constants, it uses no RNG, reads no global or referee state and learns
  nothing;
* :func:`strict_feedback` derives ``reward`` / ``done`` / ``reset`` /
  ``sample_selected`` from pixel event fields only, rejecting privileged
  fields and recording ignored unknown ones;
* :func:`classify_termination` returns one of
  :data:`touhou_rl.v410.protocol.TERMINATION_TYPES` with an explicit precedence
  (``game_over`` > ``stage_clear`` > ``first_death`` > ``cap``), never counts a
  menu/pause frame as alive and only applies ``cap`` when no terminal pixel
  event is visible and ``frame >= cap``;
* :func:`validate_resources` keeps ``standard`` resources (S1N / RUNN) and
  ``practice`` resources (PSN practice start points) disjoint;
* :func:`boundary_report` returns a JSON-ready description of these design
  constraints.  It contains no execution result: the executed counts live in
  ``Document/Update/Alpha/v4.1.0/evidence/WP01/boundary.json``.

Everything is fail-closed: wrong dtype/shape, a privileged field, an unknown
suite or a non-positive cap raises
:class:`touhou_rl.v410.protocol.ProtocolError` instead of coercing.
"""

from __future__ import annotations

import math
import numbers
from functools import lru_cache
from typing import Any, Iterable, Mapping, MutableSequence

import numpy as np

from touhou_rl.v410.adapters import encode_observation
from touhou_rl.v410.protocol import (
    ACTION_HISTORY,
    DECISION_FRAMES,
    FRAME_STACK,
    HUD_SHAPE,
    N_MOVE_FOCUS,
    PLAY_SHAPE,
    TERMINATION_TYPES,
    ProtocolError,
)

__all__ = [
    "REQUIRED_PRIVILEGED_KEYS",
    "PRIVILEGED_KEYS",
    "OBSERVATION_KEYS",
    "PIXEL_EVENT_FIELDS",
    "FEEDBACK_KEYS",
    "TERMINATION_PRECEDENCE",
    "STANDARD_RESOURCES",
    "PRACTICE_RESOURCES",
    "SUITE_RESOURCES",
    "StrictPixelPolicy",
    "strict_observation",
    "assert_no_privilege",
    "strict_feedback",
    "classify_termination",
    "validate_resources",
    "boundary_report",
]


# ---------------------------------------------------------------------------
# Boundary vocabulary
# ---------------------------------------------------------------------------

#: Fields whose information comes from the engine/referee, not from pixels.
#: They must never reach a policy input, a feedback dict or a termination
#: classifier.  Comparison is case/whitespace insensitive.
REQUIRED_PRIVILEGED_KEYS = (
    "deaths",
    "lives",
    "bombs",
    "stage",
    "game_over",
    "teacher_margin",
    "future_danger",
    "verified_mask",
    "snapshot_start",
    "engine_reward",
    "engine_done",
    "referee_state",
)

PRIVILEGED_KEYS = frozenset(
    REQUIRED_PRIVILEGED_KEYS
    + (
        "engine_score",
        "referee_input",
        "teacher_logits",
        "rng_state",
        "seed_state",
    )
)

#: The exact keys :func:`strict_observation` may return.
OBSERVATION_KEYS = frozenset({"play", "play_norm", "hud", "act_hist"})

#: Pixel-visible event fields accepted by :func:`strict_feedback` and
#: :func:`classify_termination`.  All of them are read off the rendered frame,
#: never out of engine memory.
PIXEL_EVENT_FIELDS = (
    "death_visible",
    "stage_clear_visible",
    "game_over_visible",
    "menu_visible",
    "paused_visible",
    "resource_delta",
    "frame",
)

_PIXEL_EVENT_FIELDS = frozenset(PIXEL_EVENT_FIELDS)

#: Exact keys returned by :func:`strict_feedback`.
FEEDBACK_KEYS = ("reward", "done", "reset", "sample_selected")

#: Terminal precedence, most severe first.  ``cap`` is last because it is a
#: budget artefact, not an observed game event.
TERMINATION_PRECEDENCE = ("game_over", "stage_clear", "first_death", "cap")

#: ``standard`` resources: a natural start with normal lives/bombs (S1N, RUNN).
STANDARD_RESOURCES = ("S1N", "RUNN")
#: ``practice`` resources: practice start points only (PSN).
PRACTICE_RESOURCES = ("PSN",)

SUITE_RESOURCES = {
    "standard": STANDARD_RESOURCES,
    "practice": PRACTICE_RESOURCES,
}

_POLICY_ID = "strict-pixel-stub/1"


# ---------------------------------------------------------------------------
# Small validators
# ---------------------------------------------------------------------------


def _normalise_key(key: Any) -> str:
    """Return the comparison form of a mapping key (case/space insensitive)."""

    return str(key).strip().lower()


def _as_bool(value: Any, name: str) -> bool:
    """Return ``value`` when it is a real ``bool`` (``0``/``1`` are rejected)."""

    if not isinstance(value, bool):
        raise ProtocolError(
            f"{name}: expected a bool, got {type(value).__name__}={value!r}"
        )
    return value


def _as_frame(value: Any, name: str) -> int:
    """Return a non-negative integer frame index."""

    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ProtocolError(
            f"{name}: expected a non-negative int frame index, got "
            f"{type(value).__name__}={value!r}"
        )
    frame = int(value)
    if frame < 0:
        raise ProtocolError(f"{name}: frame index must be >= 0, got {frame}")
    return frame


def _as_cap(value: Any, name: str) -> int:
    """Return a strictly positive integer cap."""

    if isinstance(value, bool) or not isinstance(value, numbers.Integral):
        raise ProtocolError(
            f"{name}: expected a positive int cap, got "
            f"{type(value).__name__}={value!r}"
        )
    cap = int(value)
    if cap <= 0:
        raise ProtocolError(f"{name}: cap must be positive, got {cap}")
    return cap


def _as_finite_number(value: Any, name: str) -> float:
    """Return a finite real number as ``float``."""

    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ProtocolError(
            f"{name}: expected a finite real number, got "
            f"{type(value).__name__}={value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise ProtocolError(f"{name}: expected a finite real number, got {number!r}")
    return number


# ---------------------------------------------------------------------------
# Privilege guard
# ---------------------------------------------------------------------------


def _walk_no_privilege(value: Any, path: str, seen: set[int]) -> None:
    """Recursively reject privileged mapping keys below ``value``."""

    if isinstance(value, Mapping):
        ident = id(value)
        if ident in seen:  # defensive: cyclic structures are not re-walked
            return
        seen.add(ident)
        for key, sub in value.items():
            name = _normalise_key(key)
            if name in PRIVILEGED_KEYS:
                raise ProtocolError(
                    f"{path}: privileged field {key!r} is forbidden on a "
                    f"pixel-only boundary (privileged keys: "
                    f"{sorted(PRIVILEGED_KEYS)})"
                )
            _walk_no_privilege(sub, f"{path}.{key}", seen)
        return

    if isinstance(value, (list, tuple, set, frozenset)):
        ident = id(value)
        if ident in seen:
            return
        seen.add(ident)
        for index, sub in enumerate(value):
            _walk_no_privilege(sub, f"{path}[{index}]", seen)


def assert_no_privilege(mapping: Mapping[str, Any]) -> Mapping[str, Any]:
    """Reject any privileged key in ``mapping`` (recursively) and return it.

    This is the gate for strict training / evaluation entry points: a caller
    that tries to smuggle ``deaths``, ``lives``, ``stage``, ``engine_done``,
    ``teacher_margin`` or any other field of :data:`PRIVILEGED_KEYS` into a
    pixel-only path fails loudly.  Nested mappings/lists are inspected too.

    Key comparison is case- and whitespace-insensitive, so ``"Deaths"`` is
    rejected exactly like ``"deaths"``.
    """

    if not isinstance(mapping, Mapping):
        raise ProtocolError(
            f"assert_no_privilege: expected a mapping, got "
            f"{type(mapping).__name__}={mapping!r}"
        )
    _walk_no_privilege(mapping, "assert_no_privilege(mapping)", set())
    return mapping


# ---------------------------------------------------------------------------
# Strict observation
# ---------------------------------------------------------------------------


def strict_observation(
    play_stack: np.ndarray,
    hud: np.ndarray,
    act_hist: np.ndarray,
) -> dict[str, np.ndarray]:
    """Return exactly the four pixel observation keys, never a privileged one.

    The dtype/shape contract is delegated to
    :func:`touhou_rl.v410.adapters.encode_observation`, so a non-array input, a
    wrong dtype or a wrong shape raises
    :class:`~touhou_rl.v410.protocol.ProtocolError`.  The returned dict has
    exactly :data:`OBSERVATION_KEYS` and its arrays never alias the inputs.
    """

    observation = encode_observation(play_stack, hud, act_hist)
    keys = frozenset(observation)
    if keys != OBSERVATION_KEYS:
        raise ProtocolError(
            f"strict_observation: encode_observation returned keys "
            f"{sorted(keys)}, expected exactly {sorted(OBSERVATION_KEYS)}"
        )
    assert_no_privilege(observation)
    return observation


# ---------------------------------------------------------------------------
# Deterministic interface stub policy
# ---------------------------------------------------------------------------

_SPLITMIX_ADD = np.uint64(0x9E3779B97F4A7C15)
_SPLITMIX_MUL1 = np.uint64(0xBF58476D1CE4E5B9)
_SPLITMIX_MUL2 = np.uint64(0x94D049BB133111EB)
_U64_MASK = (1 << 64) - 1
_TWO_POW_53 = float(1 << 53)
_SALT_PLAY = 0x1000_0001
_SALT_HUD = 0x2000_0002
_SALT_HIST = 0x3000_0003
_COLUMN_STRIDE = 0x9E37_79B1


def _mix64(index: np.ndarray, salt: int) -> np.ndarray:
    """Return the splitmix64 mix of ``index`` shifted by ``salt``.

    Integer arithmetic only: the result is bit-identical on every run, on
    every process and independently of any RNG state.
    """

    z = index.astype(np.uint64, copy=False) + np.uint64(salt & _U64_MASK)
    z = z + _SPLITMIX_ADD
    z = (z ^ (z >> np.uint64(30))) * _SPLITMIX_MUL1
    z = (z ^ (z >> np.uint64(27))) * _SPLITMIX_MUL2
    return z ^ (z >> np.uint64(31))


def _unit(index: np.ndarray, salt: int) -> np.ndarray:
    """Return deterministic float64 values in ``[-1, 1]`` for ``index``."""

    mantissa = (_mix64(index, salt) >> np.uint64(11)).astype(np.float64)
    return mantissa * (2.0 / _TWO_POW_53) - 1.0


@lru_cache(maxsize=1)
def _weight_matrix(rows: int, salt: int) -> np.ndarray:
    """Return a fixed ``(rows, N_MOVE_FOCUS + 1)`` projection matrix.

    Column ``0..17`` projects onto the 18 move/focus logits, column ``18``
    projects onto the binary bomb logit.  The matrix is a pure function of its
    arguments, so it is a constant, not learned state.
    """

    index = np.arange(rows, dtype=np.uint64)
    weights = np.empty((rows, N_MOVE_FOCUS + 1), dtype=np.float64)
    for column in range(N_MOVE_FOCUS + 1):
        weights[:, column] = _unit(index, salt + column * _COLUMN_STRIDE)
    return weights


@lru_cache(maxsize=1)
def _play_weights() -> np.ndarray:
    rows = FRAME_STACK * PLAY_SHAPE[0] * PLAY_SHAPE[1]
    return _weight_matrix(rows, _SALT_PLAY)


@lru_cache(maxsize=1)
def _hud_weights() -> np.ndarray:
    rows = HUD_SHAPE[0] * HUD_SHAPE[1]
    return _weight_matrix(rows, _SALT_HUD)


@lru_cache(maxsize=1)
def _hist_weights() -> np.ndarray:
    rows = ACTION_HISTORY * N_MOVE_FOCUS
    return _weight_matrix(rows, _SALT_HIST)


def _as_policy_array(
    value: Any,
    name: str,
    shape: tuple[int, ...],
    dtypes: tuple[np.dtype, ...],
) -> np.ndarray:
    """Return ``value`` when it is an ndarray of exactly ``shape``/``dtypes``."""

    if not isinstance(value, np.ndarray):
        raise ProtocolError(
            f"{name}: expected a numpy.ndarray with shape {tuple(shape)}, got "
            f"{type(value).__name__}={value!r}"
        )
    if value.dtype not in dtypes:
        raise ProtocolError(
            f"{name}: expected dtype in "
            f"{[str(dtype) for dtype in dtypes]}, got {value.dtype}"
        )
    if tuple(value.shape) != tuple(shape):
        raise ProtocolError(
            f"{name}: expected shape {tuple(shape)}, got {tuple(value.shape)}"
        )
    return value


class StrictPixelPolicy:
    """Deterministic **interface stub**; not a capability claim.

    The class exists so that the boundary tests (and later the strict
    training/evaluation entry points) have a policy-shaped object that can only
    see pixels and action history.  It holds **no state at all**: its forward
    pass is a fixed linear projection of ``play_norm``, ``hud`` and
    ``act_hist`` onto 18 move logits plus one bomb logit, using
    splitmix64-derived constant weights (no RNG, no globals, no referee/engine
    read).  Identical pixels and history therefore produce bit-identical
    outputs, and it cannot access ``deaths``/``lives``/``stage``/... even if the
    surrounding harness knows them.

    It has learned nothing, is not trained, is not evaluated and says nothing
    about the eventual v4.1.0 policy's capability.
    """

    POLICY_ID = _POLICY_ID
    CAPABILITY_CLAIM = False

    def __init__(self) -> None:  # no state on purpose
        pass

    # -- forward passes ----------------------------------------------------
    def logits(
        self,
        play_stack: np.ndarray,
        hud: np.ndarray,
        act_hist: np.ndarray,
    ) -> dict[str, Any]:
        """Return move/bomb logits for raw pixel planes and action history.

        Only arrays are accepted, so there is no channel through which a
        privileged field could enter.
        """

        observation = strict_observation(play_stack, hud, act_hist)
        return self.logits_from_observation(observation)

    def logits_from_observation(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        """Return move/bomb logits for an already encoded 4-key observation."""

        if not isinstance(observation, Mapping):
            raise ProtocolError(
                f"StrictPixelPolicy.logits_from_observation: expected a mapping, "
                f"got {type(observation).__name__}={observation!r}"
            )
        assert_no_privilege(observation)
        keys = frozenset(observation)
        if keys != OBSERVATION_KEYS:
            raise ProtocolError(
                f"StrictPixelPolicy.logits_from_observation: expected exactly "
                f"{sorted(OBSERVATION_KEYS)}, got {sorted(keys)}"
            )

        play = _as_policy_array(
            observation["play_norm"],
            "StrictPixelPolicy.logits_from_observation(play_norm)",
            (FRAME_STACK,) + tuple(PLAY_SHAPE),
            (np.dtype(np.float32), np.dtype(np.float64)),
        )
        hud_plane = _as_policy_array(
            observation["hud"],
            "StrictPixelPolicy.logits_from_observation(hud)",
            tuple(HUD_SHAPE),
            (np.dtype(np.uint8),),
        )
        history = _as_policy_array(
            observation["act_hist"],
            "StrictPixelPolicy.logits_from_observation(act_hist)",
            (ACTION_HISTORY, N_MOVE_FOCUS),
            (np.dtype(np.uint8),),
        )

        play = np.ascontiguousarray(play, dtype=np.float64)
        hud_plane = np.ascontiguousarray(hud_plane, dtype=np.float64) / 255.0
        history = np.ascontiguousarray(history, dtype=np.float64)

        total = np.dot(play.reshape(-1), _play_weights())
        total = total + np.dot(hud_plane.reshape(-1), _hud_weights())
        total = total + np.dot(history.reshape(-1), _hist_weights())

        move_logits = np.array(total[:N_MOVE_FOCUS], dtype=np.float64, copy=True)
        bomb_logit = float(total[N_MOVE_FOCUS])
        if not np.all(np.isfinite(move_logits)) or not math.isfinite(bomb_logit):
            raise ProtocolError(
                "StrictPixelPolicy: non-finite logits; the stub must stay a pure "
                "deterministic projection of finite pixel inputs"
            )
        return {
            "policy_id": _POLICY_ID,
            "capability_claim": False,
            "move_logits": move_logits,
            "bomb_logit": bomb_logit,
        }

    __call__ = logits

    # -- description -------------------------------------------------------
    @classmethod
    def describe(cls) -> dict[str, Any]:
        """Return a JSON-ready description of the stub (no run results)."""

        return {
            "class": cls.__name__,
            "policy_id": _POLICY_ID,
            "kind": "deterministic fixed linear projection",
            "capability_claim": False,
            "trained": False,
            "rng": "none; splitmix64-derived constant weights",
            "reads": ["play_norm", "hud", "act_hist"],
            "outputs": {
                "move_logits": N_MOVE_FOCUS,
                "bomb_logit": 1,
            },
            "note": "interface stub, not a capability claim",
            "forbidden": sorted(PRIVILEGED_KEYS),
        }


# ---------------------------------------------------------------------------
# Strict feedback
# ---------------------------------------------------------------------------


def _read_pixel_flag(events: Mapping[str, Any], key: str) -> bool:
    if key not in events:
        return False
    return _as_bool(events[key], f"strict_feedback(events[{key!r}])")


def strict_feedback(
    events: Mapping[str, Any],
    *,
    record: MutableSequence[str] | None = None,
) -> dict[str, Any]:
    """Derive ``reward`` / ``done`` / ``reset`` / ``sample_selected`` from pixels.

    Accepted fields are exactly :data:`PIXEL_EVENT_FIELDS`
    (``death_visible``, ``stage_clear_visible``, ``game_over_visible``,
    ``menu_visible``, ``paused_visible``, ``resource_delta``, ``frame``), all
    read off the rendered frame.

    Policy:

    * a privileged key anywhere in ``events`` raises ``ProtocolError`` (it is
      never read);
    * an ordinary unknown key is ignored and appended to ``record`` when a
      mutable sequence is supplied, so ignored input stays auditable;
    * ``done``/``reset`` are ``death_visible or stage_clear_visible or
      game_over_visible``;
    * ``reward`` is the pixel-visible ``resource_delta`` (clipped to
      ``[-1, 1]``) minus 1.0 for a visible death, plus 1.0 for a visible stage
      clear, minus 1.0 for a visible game over; menu/pause frames carry reward
      ``0.0`` because they are not gameplay;
    * ``sample_selected`` is true only on a gameplay frame (no menu, no pause)
      at a decision boundary (``frame % DECISION_FRAMES == 0``); ``frame`` is
      optional and, when omitted, only the menu/pause condition applies.
    """

    if not isinstance(events, Mapping):
        raise ProtocolError(
            f"strict_feedback: expected a mapping of pixel events, got "
            f"{type(events).__name__}={events!r}"
        )
    if record is not None and not isinstance(record, list):
        raise ProtocolError(
            f"strict_feedback(record=...): expected a list, got "
            f"{type(record).__name__}={record!r}"
        )

    assert_no_privilege(events)

    ignored = [key for key in events if _normalise_key(key) not in _PIXEL_EVENT_FIELDS]
    if record is not None:
        record.extend(str(key) for key in ignored)

    death_visible = _read_pixel_flag(events, "death_visible")
    stage_clear_visible = _read_pixel_flag(events, "stage_clear_visible")
    game_over_visible = _read_pixel_flag(events, "game_over_visible")
    menu_visible = _read_pixel_flag(events, "menu_visible")
    paused_visible = _read_pixel_flag(events, "paused_visible")

    resource_delta = 0.0
    if "resource_delta" in events:
        resource_delta = _as_finite_number(
            events["resource_delta"], "strict_feedback(events['resource_delta'])"
        )
        resource_delta = min(1.0, max(-1.0, resource_delta))

    frame: int | None = None
    if "frame" in events:
        frame = _as_frame(events["frame"], "strict_feedback(events['frame'])")

    gameplay = not menu_visible and not paused_visible

    if not gameplay:
        reward = 0.0
    else:
        reward = resource_delta
        if death_visible:
            reward -= 1.0
        if stage_clear_visible:
            reward += 1.0
        if game_over_visible:
            reward -= 1.0
    reward = float(round(reward, 12))

    terminated = bool(death_visible or stage_clear_visible or game_over_visible)
    sample_selected = gameplay and (frame is None or frame % DECISION_FRAMES == 0)

    return {
        "reward": reward,
        "done": terminated,
        "reset": terminated,
        "sample_selected": bool(sample_selected),
    }


# ---------------------------------------------------------------------------
# Termination semantics
# ---------------------------------------------------------------------------


def classify_termination(
    events: Mapping[str, Any],
    frame: int,
    cap: int,
) -> str | None:
    """Return a termination type, or ``None`` while the episode is still alive.

    Precedence (most severe first, documented in
    :data:`TERMINATION_PRECEDENCE`):

    1. ``game_over_visible`` -> ``"game_over"``.  Losing the run is terminal and
       must never be masked by a stale clear banner.
    2. ``stage_clear_visible`` -> ``"stage_clear"``.  A clear outranks a
       simultaneously visible death animation: recording a cleared stage as a
       death would fabricate a failure.
    3. ``death_visible`` -> ``"first_death"``.
    4. no terminal pixel event and ``frame >= cap`` -> ``"cap"``.  ``cap`` is a
       budget artefact, so it never overrides an observed terminal event.

    A menu or pause frame is **not** alive: with no terminal event visible it
    raises ``ProtocolError`` rather than returning ``None`` (or a spurious
    ``"cap"``) for a frame in which gameplay is frozen.  A terminal pixel event
    still wins over menu/pause, because the terminal evidence is explicit.

    Privileged fields (``deaths``, ``lives``, ``stage``, ``engine_done``,
    ``teacher_margin``, ...) raise ``ProtocolError``: the classifier is
    pixel-only and must never read referee memory.
    """

    if not isinstance(events, Mapping):
        raise ProtocolError(
            f"classify_termination: expected a mapping of pixel events, got "
            f"{type(events).__name__}={events!r}"
        )
    assert_no_privilege(events)
    frame_index = _as_frame(frame, "classify_termination(frame)")
    cap_frames = _as_cap(cap, "classify_termination(cap)")

    game_over_visible = _read_pixel_flag(events, "game_over_visible")
    stage_clear_visible = _read_pixel_flag(events, "stage_clear_visible")
    death_visible = _read_pixel_flag(events, "death_visible")
    menu_visible = _read_pixel_flag(events, "menu_visible")
    paused_visible = _read_pixel_flag(events, "paused_visible")

    if game_over_visible:
        return "game_over"
    if stage_clear_visible:
        return "stage_clear"
    if death_visible:
        return "first_death"

    if menu_visible or paused_visible:
        raise ProtocolError(
            "classify_termination: a menu/pause frame is not an alive gameplay "
            "frame; it must never be reported as survival or as 'cap'. Handle "
            "the frozen frame explicitly (e.g. resume the game) instead."
        )

    if frame_index >= cap_frames:
        return "cap"
    return None


# ---------------------------------------------------------------------------
# Resource suites
# ---------------------------------------------------------------------------


def _as_resource_items(resources: Any) -> list[str]:
    if isinstance(resources, str):
        return [resources]
    if isinstance(resources, (bytes, bytearray)):
        raise ProtocolError(
            f"validate_resources(resources=...): expected a str or a sequence of "
            f"str, got {type(resources).__name__}={resources!r}"
        )
    try:
        items = list(resources)
    except TypeError as exc:
        raise ProtocolError(
            f"validate_resources(resources=...): expected a str or a sequence of "
            f"str, got {type(resources).__name__}={resources!r}"
        ) from exc
    return items


def validate_resources(suite: str, resources: Iterable[str] | str) -> dict[str, Any]:
    """Validate a ``suite``/``resources`` pair and return a JSON-ready result.

    * ``standard`` is the only valid suite for S1N / RUNN natural starts: the
      run begins with normal lives and bombs (``standard`` resources).
    * ``practice`` is valid only for PSN practice start points, whose resources
      are explicitly *not* comparable with a standard run.

    Any cross-use (``standard`` + ``PSN``, ``practice`` + ``S1N``/``RUNN``), an
    unknown suite, an unknown resource, an empty selection or a duplicate
    raises :class:`~touhou_rl.v410.protocol.ProtocolError`.
    """

    if not isinstance(suite, str) or suite not in SUITE_RESOURCES:
        raise ProtocolError(
            f"validate_resources: suite must be one of {sorted(SUITE_RESOURCES)}, "
            f"got {type(suite).__name__}={suite!r}"
        )
    allowed = SUITE_RESOURCES[suite]

    items = _as_resource_items(resources)
    if not items:
        raise ProtocolError(
            f"validate_resources: suite {suite!r} requires at least one explicit "
            f"resource from {list(allowed)}; got an empty selection"
        )

    for index, resource in enumerate(items):
        if not isinstance(resource, str):
            raise ProtocolError(
                f"validate_resources: resources[{index}] must be a str, got "
                f"{type(resource).__name__}={resource!r}"
            )
        if resource not in allowed:
            raise ProtocolError(
                f"validate_resources: resource {resource!r} is not valid for "
                f"suite {suite!r}; allowed resources are {list(allowed)} "
                f"(standard = S1N/RUNN natural starts, practice = PSN practice "
                f"start points only)"
            )

    if len(set(items)) != len(items):
        raise ProtocolError(
            f"validate_resources: duplicate resource in {items!r} for suite "
            f"{suite!r}"
        )

    return {
        "suite": suite,
        "resources": list(items),
        "allowed_resources": list(allowed),
        "valid": True,
        "resource_contract": (
            "standard resources for S1N/RUNN natural starts; practice resources "
            "only for PSN practice start points; results from the two suites are "
            "never pooled"
        ),
    }


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def boundary_report() -> dict[str, Any]:
    """Return a JSON-ready description of the boundary design (no run results).

    Every entry is a design constraint enforced by this module, not a measured
    outcome.  The executed check/pass counts and the input shapes belong to the
    WP01.2a evidence document
    ``Document/Update/Alpha/v4.1.0/evidence/WP01/boundary.json``.
    """

    checks = [
        {
            "id": "B01",
            "check": "observation_keys_exact",
            "constraint": (
                "strict_observation returns exactly play, play_norm, hud, act_hist"
            ),
            "enforced_by": "strict_observation",
        },
        {
            "id": "B02",
            "check": "observation_input_contract",
            "constraint": (
                "non-array, wrong dtype or wrong shape raises ProtocolError via "
                "encode_observation"
            ),
            "enforced_by": "strict_observation",
        },
        {
            "id": "B03",
            "check": "privileged_keys_forbidden",
            "constraint": (
                "any privileged key, at any nesting depth and in any letter case, "
                "raises ProtocolError"
            ),
            "enforced_by": "assert_no_privilege",
        },
        {
            "id": "B04",
            "check": "policy_array_only_inputs",
            "constraint": (
                "StrictPixelPolicy.logits accepts arrays only; "
                "logits_from_observation accepts exactly the four pixel keys"
            ),
            "enforced_by": "StrictPixelPolicy",
        },
        {
            "id": "B05",
            "check": "policy_determinism",
            "constraint": (
                "identical pixels/history give bit-identical move logits and bomb "
                "logit; no RNG, no global or referee read, no instance state"
            ),
            "enforced_by": "StrictPixelPolicy",
        },
        {
            "id": "B06",
            "check": "feedback_pixel_fields_only",
            "constraint": (
                "strict_feedback reads only death_visible, stage_clear_visible, "
                "game_over_visible, menu_visible, paused_visible, resource_delta, "
                "frame"
            ),
            "enforced_by": "strict_feedback",
        },
        {
            "id": "B07",
            "check": "feedback_unknown_field_policy",
            "constraint": (
                "privileged keys raise ProtocolError; ordinary unknown keys are "
                "ignored and appended to the optional record list"
            ),
            "enforced_by": "strict_feedback",
        },
        {
            "id": "B08",
            "check": "termination_precedence",
            "constraint": (
                "precedence game_over > stage_clear > first_death > cap"
            ),
            "enforced_by": "classify_termination",
        },
        {
            "id": "B09",
            "check": "menu_pause_not_alive",
            "constraint": (
                "a menu/pause frame without terminal evidence raises "
                "ProtocolError instead of being reported alive or as cap"
            ),
            "enforced_by": "classify_termination",
        },
        {
            "id": "B10",
            "check": "cap_requires_no_event",
            "constraint": (
                "cap is returned only when no terminal pixel event is visible and "
                "frame >= cap"
            ),
            "enforced_by": "classify_termination",
        },
        {
            "id": "B11",
            "check": "resource_suite_separation",
            "constraint": (
                "standard = S1N/RUNN natural starts; practice = PSN practice start "
                "points only; cross-use raises ProtocolError"
            ),
            "enforced_by": "validate_resources",
        },
        {
            "id": "B12",
            "check": "inputs_not_mutated",
            "constraint": (
                "no function mutates its inputs; returned observation arrays are "
                "copies that never alias the caller's buffers"
            ),
            "enforced_by": "strict_observation",
        },
        {
            "id": "B13",
            "check": "no_engine_activity",
            "constraint": (
                "the module launches no game, trains nothing, collects nothing and "
                "opens no sealed asset"
            ),
            "enforced_by": "module scope",
        },
    ]

    return {
        "schema": "v410-boundary-report/1",
        "wp": "WP01.2a",
        "module": "touhou_rl/v410/boundary.py",
        "observation_keys": sorted(OBSERVATION_KEYS),
        "required_privileged_keys": list(REQUIRED_PRIVILEGED_KEYS),
        "privileged_keys": sorted(PRIVILEGED_KEYS),
        "pixel_event_fields": list(PIXEL_EVENT_FIELDS),
        "feedback_keys": list(FEEDBACK_KEYS),
        "termination": {
            "types": list(TERMINATION_TYPES),
            "precedence": list(TERMINATION_PRECEDENCE),
            "cap_rule": (
                "return cap only when no terminal pixel event is visible and "
                "frame >= cap"
            ),
            "menu_pause_rule": (
                "menu/pause frames are not alive: without terminal evidence they "
                "raise ProtocolError and are never reported as survival or cap"
            ),
            "no_termination": None,
            "privileged_evidence": "refused",
        },
        "resources": {
            "standard": list(STANDARD_RESOURCES),
            "practice": list(PRACTICE_RESOURCES),
            "standard_used_by": ["S1N", "RUNN"],
            "practice_used_by": ["PSN practice start points"],
            "cross_use": "rejected",
        },
        "policy_stub": StrictPixelPolicy.describe(),
        "checks": checks,
        "limitations": [
            "StrictPixelPolicy is a deterministic interface stub with fixed "
            "projection weights; it is not a trained policy and proves nothing "
            "about eventual capability",
            "no engine feedback was recorded: every constraint here is a design "
            "guarantee of the module, not a measured game outcome",
            "the module never launches the game, trains or collects data, so it "
            "carries no run result of any kind",
        ],
        "run_results": (
            "not recorded in code; see "
            "Document/Update/Alpha/v4.1.0/evidence/WP01/boundary.json"
        ),
    }
