"""The ``obs-v420-2f`` / ``action-v420-2f`` contract (v4.2.0 WP420-01).

One training sample and one deployment decision must describe the *same*
instant, the *same* history and the *same* duration.  This module is the single
place that decides whether a record satisfies that, and it is deliberately:

* **pure** — every function is a total function of its arguments; nothing here
  opens a file, starts a process, reads an env var or mutates global state;
* **stdlib only** — no numpy, no torch, no ``touhou_rl.v410`` import, so the
  contract is testable anywhere;
* **fail-closed** — every checker raises :class:`ContractError` instead of
  returning a sentinel that a caller could mistake for success, and the two
  classifiers have *no* fall-through value that could be read as "safe".

The tensor shapes are unchanged from ``obs-v3`` (``play`` ``(4,112,96)``, ``hud``
``(1,56,160)``, ``act_hist`` ``(8,18)``), so a v4.1.0 checkpoint still loads
through the original loader.  Only the time/action *semantics* change, which is
why the mismatch matters and why the legacy data must be labelled as legacy
instead of being fed to a two-frame training run.

Constants are mirrored in ``configs/v420/protocol.json``; the protocol test
asserts the two agree, so neither can drift silently.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Iterable, Mapping, Sequence

# The one action table in the repository.  ``touhou_rl.v400.gym.actions`` is
# stdlib-only (it imports ``touhou_rl.spec``), so this stays a pure reuse: the
# v420 contract must not grow a second ``cand = focus * 9 + move`` mapping.
from touhou_rl.v400.gym.actions import (
    N_CAND,
    cand_to_mask as _cand_to_mask,
    mask_to_cand as _mask_to_cand,
)

__all__ = [
    # constants
    "ACTION_CONTRACT",
    "ACTION_HISTORY",
    "BOMB_BINARY",
    "BRANCH_OUTCOMES",
    "CONTRACT_VERSION",
    "DECISION_FRAMES",
    "FORBIDDEN_OUTPUT_MARKERS",
    "FRAME_STACK",
    "HISTORY_SPAN_FRAMES",
    "HUD_SHAPE",
    "LABEL_SOURCE_RULES",
    "LABEL_SOURCES",
    "LEGACY_BLOCK_FRAMES",
    "LEGACY_CONFIRM_SEEDS",
    "LEGACY_LABEL_SOURCES",
    "N_MOVE_FOCUS",
    "OBS_CONTRACT",
    "OUTPUT_KEYS",
    "PLAY_SHAPE",
    "REQUIRED_ASSET_KEYS",
    "RUN_DIR_KEYS",
    "SEED_EXCLUDED",
    "SEED_RANGES",
    "TEACHER_LABEL_FIELDS",
    "TERMINATION_KINDS",
    "VERIFIED_POLICIES",
    # types
    "ContractError",
    "LabelSourceRule",
    "SlotRecord",
    # action table
    "cand_to_mask",
    "mask_to_cand",
    # decision span / block split
    "block_slots",
    "check_decision_span",
    "decision_span",
    # history / render frames
    "check_contiguous_render_frames",
    "check_history_excludes_current",
    "check_history_frames",
    "check_history_length",
    "check_key_timing",
    "check_no_future",
    "history_frames_for",
    # branch outcome / termination
    "classify_branch_outcome",
    "classify_termination",
    "safe_action_set",
    # seed partitions
    "assert_seed_allowed",
    "assert_seeds_allowed",
    "seed_purpose",
    # confirmation / configuration
    "check_config_inputs",
    "require_confirm_enabled",
    # label provenance / slot record
    "build_slot_record",
    "check_label_provenance",
    "contract_constants",
    "label_source_rule",
]

# ---------------------------------------------------------------------------
# 1.1 constants
# ---------------------------------------------------------------------------
CONTRACT_VERSION = "v420-contract/1"
OBS_CONTRACT = "obs-v420-2f"
ACTION_CONTRACT = "action-v420-2f"
#: One decision covers ``[d, d + DECISION_FRAMES)``.
DECISION_FRAMES = 2
#: The four most recently rendered frames, oldest first (``d-4 .. d-1``).
FRAME_STACK = 4
#: ``focus * 9 + move``: 18 move/focus candidates, matching ``N_CAND``.
N_MOVE_FOCUS = 18
#: ``(cand, bomb)`` with a binary bomb channel.
BOMB_BINARY = 2
#: The number of *already executed* two-frame actions in ``act_hist``.
ACTION_HISTORY = 8
PLAY_SHAPE = (112, 96)
HUD_SHAPE = (56, 160)
#: The v4.1.0 collection block, used only to *recognise* legacy data.
LEGACY_BLOCK_FRAMES = 4
TERMINATION_KINDS = ("first_death", "game_over", "stage_clear", "cap", "error")
BRANCH_OUTCOMES = ("queried", "executed", "engine_death", "engine_alive", "unknown")
#: Labels a slot may claim, in registration order.  Each entry has exactly one
#: :class:`LabelSourceRule` in :data:`LABEL_SOURCE_RULES`; the module refuses to
#: import if the two disagree.
#:
#: * ``teacher_slot0`` / ``teacher_slot1`` — the legacy four-frame block's two
#:   decisions, both scored by the teacher's 18-way ranking;
#: * ``teacher_2f`` — a **fresh per-slot two-frame teacher query** (T02d reslot,
#:   consumed by T04's join); it is a teacher 18-way label like the two above;
#: * ``executed_slot1`` — the teacher **executed** this action but never scored
#:   it (T02c's rebuilt second slot).  It is a behaviour target, never a
#:   verified label, and it carries no teacher payload at all;
#: * ``none`` — no label at all (the honest answer for an unscored legacy slot).
LABEL_SOURCES = ("teacher_slot0", "teacher_slot1", "teacher_2f",
                 "executed_slot1", "none")
#: The pre-T01b tuple.  ``configs/v420/protocol.json`` still mirrors *this* one
#: (``configs/**`` is outside T01b's write scope), so the protocol test pins the
#: legacy subset explicitly instead of letting the drift pass silently.  The
#: legacy sources keep their relative order in :data:`LABEL_SOURCES`; the two
#: new names are inserted between ``teacher_slot1`` and ``none``.
LEGACY_LABEL_SOURCES = ("teacher_slot0", "teacher_slot1", "none")
#: The ``teacher_*`` payloads a slot record may carry.  A source that was never
#: scored may not carry any of them, and an unregistered name is refused rather
#: than waved through.
TEACHER_LABEL_FIELDS = ("teacher_scores", "teacher_verified_mask",
                        "teacher_margin")

#: Logical frames one ``act_hist`` buffer spans under this contract: 8 decisions
#: of 2 frames.  The legacy block spans 8 * 4 = 32 frames, which is the whole
#: point of the audit.
HISTORY_SPAN_FRAMES = ACTION_HISTORY * DECISION_FRAMES

if N_MOVE_FOCUS != N_CAND:  # pragma: no cover - frozen table
    raise RuntimeError(
        f"action-v420-2f pins {N_MOVE_FOCUS} candidates, "
        f"touhou_rl.v400.gym.actions.N_CAND is {N_CAND}")

# ---------------------------------------------------------------------------
# seed partitions (inherited from v4.1.0 unchanged)
# ---------------------------------------------------------------------------
#: Purpose -> inclusive ``(low, high)`` window.
SEED_RANGES: dict[str, tuple[int, int]] = {
    "train": (1, 49999),
    "dev": (1000, 1099),
    "confirm": (61000, 61499),
}
#: Ranges carved *out* of a window.  ``train`` must not contain the development
#: seeds and must not contain the legacy confirmation split.
SEED_EXCLUDED: dict[str, tuple[tuple[int, int], ...]] = {
    "train": ((1000, 1099), (60000, 60199)),
    "dev": (),
    "confirm": (),
}
#: The v4.1.0 reserved confirmation split.  Kept as a named constant so a reader
#: can see it is *not* the v4.2.0 confirm window and is never re-used as one.
LEGACY_CONFIRM_SEEDS = (60000, 60199)

#: Paths a v4.2.0 run may never write into: rewriting (or shadowing) a legacy
#: artefact would destroy the only copy of the evidence the audit reasons about.
FORBIDDEN_OUTPUT_MARKERS = (
    ".tmp_v400_",
    ".tmp_v410_",
    "/root/v400-data/d1",
    "Document/Update/Alpha/v4.1.0",
    "Document/Update/Alpha/v4.0.0",
)
#: Asset paths that must be non-empty for a runnable configuration.
REQUIRED_ASSET_KEYS = ("root420", "py420", "engine420", "data_dir", "v420_data")
#: Config keys that name an output, collected by :func:`check_config_inputs`.
OUTPUT_KEYS = ("out", "out_dir", "output", "outputs")
#: Config keys that name a directory a resumed run may already have created.
RUN_DIR_KEYS = ("run_dir", "runs_dir")


class ContractError(RuntimeError):
    """A record, configuration or classifier input violates the contract."""


# ---------------------------------------------------------------------------
# action table (single source of truth, re-exported)
# ---------------------------------------------------------------------------
def cand_to_mask(cand: int, bomb: int = 0) -> int:
    """``(cand, bomb)`` -> engine button mask, via the frozen v4.0.0 table."""

    if isinstance(cand, bool) or not isinstance(cand, int):
        raise ContractError(f"cand must be an int, got {cand!r}")
    if isinstance(bomb, bool) or not isinstance(bomb, int):
        raise ContractError(f"bomb must be an int, got {bomb!r}")
    if not 0 <= cand < N_MOVE_FOCUS:
        raise ContractError(f"cand {cand} outside [0, {N_MOVE_FOCUS})")
    if bomb not in (0, 1):
        raise ContractError(f"bomb must be 0 or 1 (BOMB_BINARY={BOMB_BINARY}), "
                            f"got {bomb!r}")
    return _cand_to_mask(cand, bomb)


def mask_to_cand(mask: int) -> tuple[int, int]:
    """Inverse of :func:`cand_to_mask`; refuses masks the encoder cannot emit."""

    try:
        return _mask_to_cand(int(mask))
    except ValueError as exc:
        raise ContractError(f"mask 0x{int(mask):04x} is not a candidate mask: {exc}") from exc


# ---------------------------------------------------------------------------
# 1.3.1 decision span
# ---------------------------------------------------------------------------
def decision_span(start: int, duration: int = DECISION_FRAMES) -> tuple[int, int]:
    """Return ``(start, start + duration)`` after checking the span is legal."""

    return check_decision_span(start, duration)


def check_decision_span(start: Any, duration: Any = DECISION_FRAMES
                        ) -> tuple[int, int]:
    """``duration`` must be :data:`DECISION_FRAMES`; ``start`` must be aligned.

    A two-frame decision can only start on an even logical frame.  An odd start
    would silently straddle two deployment decisions and make ``history``
    ambiguous, so it is refused rather than rounded.
    """

    if isinstance(start, bool) or not isinstance(start, int):
        raise ContractError(f"decision start must be an int, got {start!r}")
    if isinstance(duration, bool) or not isinstance(duration, int):
        raise ContractError(f"duration must be an int, got {duration!r}")
    if duration != DECISION_FRAMES:
        raise ContractError(
            f"duration {duration} != DECISION_FRAMES {DECISION_FRAMES}: a decision "
            f"covers exactly {DECISION_FRAMES} logical frames")
    if start < 0:
        raise ContractError(f"decision start must be >= 0, got {start}")
    if start % DECISION_FRAMES:
        raise ContractError(
            f"decision start {start} is not a multiple of DECISION_FRAMES "
            f"({DECISION_FRAMES}); a two-frame decision cannot begin mid-pair")
    return start, start + duration


def block_slots(decision_frame: int, block_frames: int = LEGACY_BLOCK_FRAMES,
                decision_frames: int = DECISION_FRAMES
                ) -> tuple[tuple[int, int], ...]:
    """Split one legacy collection block into disjoint decision spans.

    ``block_frames`` must be a positive multiple of ``decision_frames`` so the
    split is exact: a four-frame block becomes ``((d, d+2), (d+2, d+4))``.  The
    spans are returned half-open and are checked to be non-overlapping and to
    cover the block, which is the invariant the legacy shards violate by storing
    only the first slot.
    """

    if isinstance(block_frames, bool) or not isinstance(block_frames, int):
        raise ContractError(f"block_frames must be an int, got {block_frames!r}")
    if isinstance(decision_frames, bool) or not isinstance(decision_frames, int):
        raise ContractError(
            f"decision_frames must be an int, got {decision_frames!r}")
    if block_frames <= 0 or decision_frames <= 0:
        raise ContractError(
            f"block_frames and decision_frames must be positive, got "
            f"{block_frames} / {decision_frames}")
    if block_frames % decision_frames:
        raise ContractError(
            f"block_frames {block_frames} is not a multiple of decision_frames "
            f"{decision_frames}; the block does not split into whole decisions")
    check_decision_span(decision_frame, decision_frames)
    spans = tuple(
        (decision_frame + index * decision_frames,
         decision_frame + (index + 1) * decision_frames)
        for index in range(block_frames // decision_frames))
    for left, right in zip(spans, spans[1:]):
        if left[1] > right[0]:
            raise ContractError(f"block spans overlap: {left} and {right}")
    if spans[0][0] != decision_frame or spans[-1][1] != decision_frame + block_frames:
        raise ContractError(
            f"block spans {spans} do not cover "
            f"[{decision_frame}, {decision_frame + block_frames})")
    return spans


# ---------------------------------------------------------------------------
# 1.3.2/4 history and render-frame checks
# ---------------------------------------------------------------------------
def _as_tuple(values: Any, *, what: str) -> tuple[Any, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise ContractError(f"{what} must be a sequence, got {values!r}")
    return tuple(values)


def check_history_length(history: Any) -> tuple[int, ...]:
    """``history`` must be exactly :data:`ACTION_HISTORY` executed candidates."""

    items = _as_tuple(history, what="history")
    if len(items) != ACTION_HISTORY:
        raise ContractError(
            f"history length {len(items)} != ACTION_HISTORY {ACTION_HISTORY}")
    for value in items:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError(f"history entry {value!r} is not an int candidate")
        if not 0 <= value < N_MOVE_FOCUS:
            raise ContractError(
                f"history entry {value} outside [0, {N_MOVE_FOCUS})")
    return items


def check_history_excludes_current(history: Any, current: Any, *,
                                   history_frames: Sequence[int] | None = None,
                                   decision_frame: int | None = None
                                   ) -> tuple[int, ...]:
    """The newest history entry must not be the current decision's action.

    There are two ways to show that, and the strict one is required by default:

    * **proved** — the caller also supplies ``history_frames``; the last entry
      is then *known* to be decision ``t-1``'s action, so a value equal to
      ``current`` is a genuine repeat (a policy that holds ``idle`` repeats all
      the time) and is legal;
    * **unproved** — without the frames, ``history[-1] == current`` is
      indistinguishable from a leak that recorded the current decision in its
      own input, so it is refused.

    The length must be :data:`ACTION_HISTORY` either way.
    """

    items = check_history_length(history)
    if isinstance(current, bool) or not isinstance(current, int):
        raise ContractError(f"current action must be an int, got {current!r}")
    if not 0 <= current < N_MOVE_FOCUS:
        raise ContractError(f"current action {current} outside [0, {N_MOVE_FOCUS})")
    if history_frames is not None and decision_frame is not None:
        window = check_history_frames(history_frames, decision_frame)
        check_no_future(window, decision_frame)
        return items
    if items[-1] == current:
        raise ContractError(
            f"history[-1] = {current} equals the current action and no "
            f"history_frames were supplied to prove it is decision t-1's action; an "
            f"unproved history that ends on the current action is indistinguishable "
            f"from a leak of the current decision into its own input")
    return items


def check_history_frames(history_frames: Any, decision_frame: int,
                         *, stride: int = DECISION_FRAMES) -> tuple[int, ...]:
    """``history_frames[i]`` must be the decision frame of executed action ``i``.

    Under the two-frame contract the last eight decisions are
    ``d-16, d-14, ..., d-2``.  The window is derived, never taken on trust: an
    eight-decision history built from four-frame collection blocks is
    ``d-32 .. d-4`` and is refused here.
    """

    items = _as_tuple(history_frames, what="history_frames")
    if len(items) != ACTION_HISTORY:
        raise ContractError(
            f"history_frames length {len(items)} != ACTION_HISTORY {ACTION_HISTORY}")
    expected = tuple(decision_frame - stride * (ACTION_HISTORY - index)
                     for index in range(ACTION_HISTORY))
    for index, (got, want) in enumerate(zip(items, expected)):
        if isinstance(got, bool) or not isinstance(got, int):
            raise ContractError(f"history_frames[{index}] {got!r} is not an int")
        if got != want:
            raise ContractError(
                f"history_frames[{index}] is {got}, the {stride}-frame contract "
                f"requires {want} (window {expected[0]}..{expected[-1]})")
    return items


def history_frames_for(decision_frame: int,
                       stride: int = DECISION_FRAMES) -> tuple[int, ...]:
    """The eight decision frames a legal history may come from."""

    check_decision_span(decision_frame)
    if stride != DECISION_FRAMES:
        raise ContractError(
            f"history stride {stride} != DECISION_FRAMES {DECISION_FRAMES}")
    return tuple(decision_frame - stride * (ACTION_HISTORY - index)
                 for index in range(ACTION_HISTORY))


def check_no_future(history_frames: Any, decision_frame: int) -> tuple[int, ...]:
    """Every history frame must be strictly *before* the decision frame."""

    items = _as_tuple(history_frames, what="history_frames")
    if isinstance(decision_frame, bool) or not isinstance(decision_frame, int):
        raise ContractError(f"decision_frame must be an int, got {decision_frame!r}")
    for index, frame in enumerate(items):
        if isinstance(frame, bool) or not isinstance(frame, int):
            raise ContractError(f"history_frames[{index}] {frame!r} is not an int")
        if frame >= decision_frame:
            raise ContractError(
                f"history_frames[{index}] = {frame} is not < decision_frame "
                f"{decision_frame}: the history would contain the current or a "
                f"future action")
    return items


def check_contiguous_render_frames(frames: Any, decision_frame: int) -> tuple[int, ...]:
    """The stack must be the four rendered frames ``d-4 .. d-1``, literally.

    ``AfterDrawFrame`` publishes the frame *before* ``++g_frameCount``, so the
    newest frame visible at decision ``d`` is ``d-1``.  A stack that repeats a
    frame, skips one, or reaches ``d`` would fake continuity across a decision
    boundary and is refused.
    """

    items = _as_tuple(frames, what="obs_render_frames")
    if len(items) != FRAME_STACK:
        raise ContractError(
            f"obs_render_frames length {len(items)} != FRAME_STACK {FRAME_STACK}")
    if isinstance(decision_frame, bool) or not isinstance(decision_frame, int):
        raise ContractError(f"decision_frame must be an int, got {decision_frame!r}")
    expected = tuple(range(decision_frame - FRAME_STACK, decision_frame))
    if decision_frame < FRAME_STACK:
        raise ContractError(
            f"decision_frame {decision_frame} < FRAME_STACK {FRAME_STACK}: a stack "
            f"of {FRAME_STACK} rendered frames does not exist yet; cold start must "
            f"be pre-rolled and recorded, never padded")
    for index, (got, want) in enumerate(zip(items, expected)):
        if isinstance(got, bool) or not isinstance(got, int):
            raise ContractError(
                f"obs_render_frames[{index}] {got!r} is not an int frame number")
        if got != want:
            raise ContractError(
                f"obs_render_frames[{index}] is {got}, expected {want}; the stack "
                f"must be exactly {list(expected)}")
    return items


def check_key_timing(key_send_frame: int, key_effective_frame: int,
                     decision_frame: int) -> tuple[int, int]:
    """The send frame and the first frame the input affects must be distinct.

    Both must lie inside the decision's own span and ``send < effective``: if
    they collapse to one number then either the mask was applied a frame early
    (before its own decision) or the record cannot say when it took effect.
    """

    for name, value in (("key_send_frame", key_send_frame),
                        ("key_effective_frame", key_effective_frame)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError(f"{name} must be an int, got {value!r}")
    start, stop = check_decision_span(decision_frame)
    if not start <= key_send_frame < stop:
        raise ContractError(
            f"key_send_frame {key_send_frame} outside the decision span "
            f"[{start}, {stop})")
    if not start <= key_effective_frame < stop:
        raise ContractError(
            f"key_effective_frame {key_effective_frame} outside the decision span "
            f"[{start}, {stop})")
    if not key_send_frame < key_effective_frame:
        raise ContractError(
            f"key_send_frame {key_send_frame} >= key_effective_frame "
            f"{key_effective_frame}; send and effect must be distinguishable "
            f"(the mask is transmitted at the decision point and first affects the "
            f"next engine frame boundary)")
    return key_send_frame, key_effective_frame


# ---------------------------------------------------------------------------
# 1.3.5 branch outcome
# ---------------------------------------------------------------------------
def classify_branch_outcome(*, queried: Any, executed_frames: Any,
                            requested_frames: Any, engine_dead: Any = None,
                            valid_terminal: Any = False,
                            error: Any = None) -> str:
    """Map one counterfactual branch onto :data:`BRANCH_OUTCOMES`.

    Ordering is the safety property.  A branch that timed out, lost frames or
    crashed is ``unknown`` — full stop — even when the engine had already
    reported a death, because an unverified observation must never enter the
    safe set.  ``engine_dead`` may only produce ``engine_death`` when the branch
    is *verified*: the action was actually committed (at least
    ``DECISION_FRAMES`` frames) and the engine reported death.

    * ``unknown`` — error, or fewer than ``DECISION_FRAMES`` frames committed,
      or a death report that cannot be attributed to a committed action;
    * ``engine_death`` — committed and the engine reported death;
    * ``engine_alive`` — committed, a valid terminal was reached, and the engine
      said it was still alive;
    * ``executed`` — committed the full requested horizon and reached a valid
      terminal, without a death *or* an aliveness observation being recorded;
    * ``queried`` — the teacher was queried but nothing was committed.
    """

    if error is not None:
        return "unknown"
    if isinstance(executed_frames, bool) or not isinstance(executed_frames, int):
        return "unknown"
    if isinstance(requested_frames, bool) or not isinstance(requested_frames, int):
        return "unknown"
    if requested_frames <= 0 or executed_frames < 0:
        return "unknown"
    if executed_frames == 0:
        # Nothing was committed: a queried-but-unexecuted branch is a valid
        # recording (``queried``); an unqueried one says nothing at all.
        return "queried" if bool(queried) else "unknown"
    if executed_frames < DECISION_FRAMES:
        # The candidate action never actually ran for a whole decision.
        return "unknown"
    if engine_dead is not None and not isinstance(engine_dead, bool):
        return "unknown"
    if engine_dead is True:
        if not bool(valid_terminal):
            # A death flag without a declared terminal is an unattributed
            # observation: it cannot be counted as a verified death.
            return "unknown"
        return "engine_death"
    if engine_dead is False:
        return "engine_alive" if bool(valid_terminal) else "unknown"
    if executed_frames >= requested_frames and bool(valid_terminal):
        return "executed"
    return "unknown"


def safe_action_set(outcomes: Mapping[int, str]) -> frozenset[int]:
    """Candidates a *verified* branch showed to be survivable.

    Only ``engine_alive`` and ``executed`` qualify.  ``unknown``, ``queried`` and
    ``engine_death`` never do, and a candidate missing from the mapping is not
    assumed safe: an unverified action cannot join the safe set.
    """

    if not isinstance(outcomes, Mapping):
        raise ContractError(f"outcomes must be a mapping, got {type(outcomes).__name__}")
    safe: set[int] = set()
    for cand, outcome in outcomes.items():
        if isinstance(cand, bool) or not isinstance(cand, int):
            raise ContractError(f"candidate key {cand!r} is not an int")
        if not 0 <= cand < N_MOVE_FOCUS:
            raise ContractError(f"candidate key {cand} outside [0, {N_MOVE_FOCUS})")
        if outcome not in BRANCH_OUTCOMES:
            raise ContractError(f"branch outcome {outcome!r} not in {BRANCH_OUTCOMES}")
        if outcome in ("engine_alive", "executed"):
            safe.add(cand)
    return frozenset(safe)


# ---------------------------------------------------------------------------
# 1.3.6 termination
# ---------------------------------------------------------------------------
def classify_termination(*, deaths_before: Any, deaths_after: Any,
                         lives_remaining: Any, stage_before: Any,
                         stage_after: Any, frame_cap_reached: Any = False,
                         game_over_flag: Any = False,
                         error: Any = None) -> str:
    """Map one episode end onto :data:`TERMINATION_KINDS`.

    The three properties the gate depends on:

    * ``first_death`` and ``game_over`` are separate, exclusive kinds.  A first
      death with lives left is *not* a game over, and merging them would let a
      controller stop inflate or deflate the clear rate;
    * ``stage_clear`` outranks ``cap``: an episode that cleared Stage 1 on the
      very frame the cap was hit is a clear, not a truncation;
    * ``cap`` is truncation, never a clear.  A frame cap that runs out while
      alive says nothing about competence.

    An end that matches no rule raises: guessing here would silently turn an
    unexplained stop into a result.
    """

    if error is not None:
        return "error"
    for name, value in (("deaths_before", deaths_before),
                        ("deaths_after", deaths_after),
                        ("lives_remaining", lives_remaining),
                        ("stage_before", stage_before),
                        ("stage_after", stage_after)):
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ContractError(f"{name} must be a number, got {value!r}")
    if not isinstance(frame_cap_reached, bool):
        raise ContractError(
            f"frame_cap_reached must be a bool, got {frame_cap_reached!r}")
    if not isinstance(game_over_flag, bool):
        raise ContractError(
            f"game_over_flag must be a bool, got {game_over_flag!r}")

    if stage_after > stage_before:
        return "stage_clear"
    if deaths_after > deaths_before:
        if game_over_flag or lives_remaining <= 0:
            return "game_over"
        return "first_death"
    if game_over_flag:
        # The engine said game over but no new death was observed in this
        # episode window: the death happened before the window opened.
        return "game_over"
    if frame_cap_reached:
        return "cap"
    raise ContractError(
        f"cannot classify the episode end: deaths {deaths_before}->{deaths_after}, "
        f"lives_remaining {lives_remaining}, stages {stage_before}->{stage_after}, "
        f"frame_cap_reached={frame_cap_reached}, game_over_flag={game_over_flag}, "
        f"error=None")


# ---------------------------------------------------------------------------
# 1.3.7 seed partitions
# ---------------------------------------------------------------------------
def _in_window(seed: int, window: tuple[int, int]) -> bool:
    return window[0] <= seed <= window[1]


def seed_purpose(seed: int) -> str | None:
    """Return the purpose ``seed`` belongs to, or ``None`` if it belongs to none."""

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError(f"seed must be an int, got {seed!r}")
    if _in_window(seed, LEGACY_CONFIRM_SEEDS):
        return "legacy_confirm"
    for purpose in ("dev", "confirm", "train"):
        window = SEED_RANGES[purpose]
        if not _in_window(seed, window):
            continue
        if any(_in_window(seed, excluded) for excluded in SEED_EXCLUDED[purpose]):
            return None
        return purpose
    return None


def assert_seed_allowed(seed: int, purpose: str) -> int:
    """Return ``seed`` when it is legal for ``purpose``; fail closed otherwise.

    The v4.1.0 partitions are inherited unchanged:

    * ``train`` 1..49999 excluding 1000..1099 and 60000..60199;
    * ``dev`` 1000..1099;
    * ``confirm`` 61000..61499.

    The legacy confirmation split 60000..60199 is refused for *every* purpose: it
    is neither the v4.2.0 confirm window nor a training source, and re-using it
    as either would silently destroy the old split's meaning.
    """

    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ContractError(f"seed must be an int, got {seed!r}")
    if purpose not in SEED_RANGES:
        raise ContractError(
            f"purpose {purpose!r} not in {tuple(SEED_RANGES)}; an unregistered "
            f"purpose cannot be checked against a partition")
    actual = seed_purpose(seed)
    if actual == "legacy_confirm":
        raise ContractError(
            f"seed {seed} is in the v4.1.0 reserved confirm split "
            f"{LEGACY_CONFIRM_SEEDS[0]}-{LEGACY_CONFIRM_SEEDS[1]}; that split is "
            f"refused for every purpose and is not the v4.2.0 confirm window "
            f"{SEED_RANGES['confirm'][0]}-{SEED_RANGES['confirm'][1]}")
    if actual != purpose:
        raise ContractError(
            f"seed {seed} belongs to {actual!r}, not to {purpose!r} "
            f"(train {SEED_RANGES['train']} minus {SEED_EXCLUDED['train']}, "
            f"dev {SEED_RANGES['dev']}, confirm {SEED_RANGES['confirm']})")
    return seed


def assert_seeds_allowed(seeds: Iterable[int], purpose: str) -> tuple[int, ...]:
    """Every seed must be legal for ``purpose`` and the list must be duplicate-free."""

    items = _as_tuple(seeds, what="seeds")
    if not items:
        raise ContractError("no seeds given")
    checked = tuple(assert_seed_allowed(seed, purpose) for seed in items)
    if len(set(checked)) != len(checked):
        raise ContractError(f"duplicate seeds in {list(checked)}")
    return checked


# ---------------------------------------------------------------------------
# 1.3.8 confirmation
# ---------------------------------------------------------------------------
def _is_sha256(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(char in "0123456789abcdef" for char in value))


def require_confirm_enabled(config: Mapping[str, Any],
                            candidate_freeze: Mapping[str, Any] | None,
                            exposure_registry: Mapping[str, Any] | None) -> dict[str, Any]:
    """Authorise confirmation mode; refuse unless all three conditions hold.

    Confirmation is the one place a v4.2.0 run may touch a never-trained split,
    so it is **off by default** and needs, simultaneously:

    1. the configuration asks for it (``confirm_mode: true``) — a config that
       does not ask can never be escalated into confirmation by a flag;
    2. ``candidate_freeze`` is a real freeze record: ``frozen`` true, a sha256 of
       the candidate, and the checkpoint path that hash belongs to;
    3. ``exposure_registry`` lists the batch with **no** conflicts, **no**
       already-exposed seed in the requested list, and training feedback
       disabled for that batch.

    Any missing input is a refusal, never a default-allow.
    """

    if not isinstance(config, Mapping):
        raise ContractError(f"config must be a mapping, got {type(config).__name__}")
    if config.get("confirm_mode") is not True:
        raise ContractError(
            "confirmation mode is disabled by default; the configuration must set "
            "confirm_mode: true explicitly")

    if not isinstance(candidate_freeze, Mapping):
        raise ContractError(
            "confirmation requires a candidate freeze record; got "
            f"{type(candidate_freeze).__name__}")
    if candidate_freeze.get("frozen") is not True:
        raise ContractError(
            "confirmation requires a frozen candidate; "
            f"candidate_freeze.frozen={candidate_freeze.get('frozen')!r}")
    if not _is_sha256(candidate_freeze.get("sha256")):
        raise ContractError(
            "candidate_freeze.sha256 must be 64 lowercase hex characters, got "
            f"{candidate_freeze.get('sha256')!r}")
    checkpoint = candidate_freeze.get("checkpoint")
    if not isinstance(checkpoint, str) or not checkpoint.strip():
        raise ContractError("candidate_freeze.checkpoint must be a non-empty path")

    if not isinstance(exposure_registry, Mapping):
        raise ContractError(
            "confirmation requires an exposure registry; got "
            f"{type(exposure_registry).__name__}")
    batches = exposure_registry.get("batches")
    if not isinstance(batches, Mapping) or not batches:
        raise ContractError("exposure_registry.batches must be a non-empty mapping")
    batch_id = candidate_freeze.get("batch") or config.get("confirm_batch")
    if not isinstance(batch_id, str) or not batch_id.strip():
        raise ContractError(
            "confirmation requires a batch id (candidate_freeze.batch or "
            "config.confirm_batch)")
    batch = batches.get(batch_id)
    if not isinstance(batch, Mapping):
        raise ContractError(
            f"exposure_registry has no batch {batch_id!r} (known: "
            f"{sorted(batches)})")
    conflicts = batch.get("conflicts")
    if conflicts is None:
        raise ContractError(
            f"exposure_registry.batches[{batch_id!r}] has no conflicts field; an "
            f"unregistered batch cannot be shown conflict-free")
    if not isinstance(conflicts, Sequence) or isinstance(conflicts, (str, bytes)):
        raise ContractError(
            f"exposure_registry.batches[{batch_id!r}].conflicts must be a list")
    if conflicts:
        raise ContractError(
            f"exposure_registry.batches[{batch_id!r}] has conflicts: "
            f"{list(conflicts)}")
    exposed = batch.get("exposed_seeds") or []
    if not isinstance(exposed, Sequence) or isinstance(exposed, (str, bytes)):
        raise ContractError(
            f"exposure_registry.batches[{batch_id!r}].exposed_seeds must be a list")
    exposed_set = set(int(seed) for seed in exposed)
    requested = config.get("seeds") or batch.get("seeds") or []
    if not isinstance(requested, Sequence) or isinstance(requested, (str, bytes)):
        raise ContractError("config.seeds must be a list of seeds")
    overlap = sorted(exposed_set.intersection(int(seed) for seed in requested))
    if overlap:
        raise ContractError(
            f"seeds {overlap} of batch {batch_id!r} are already exposed; a "
            f"confirmation run may not re-read them")
    if batch.get("training_feedback") is True:
        raise ContractError(
            f"exposure_registry.batches[{batch_id!r}] allows training feedback; a "
            f"confirmation run must not feed back into training")
    return {
        "confirm": True,
        "batch": batch_id,
        "checkpoint": checkpoint,
        "checkpoint_sha256": str(candidate_freeze["sha256"]),
        "protocol_sha256": candidate_freeze.get("protocol_sha256"),
        "seeds": [int(seed) for seed in requested],
        "exposed_seeds": sorted(exposed_set),
        "training_feedback": False,
    }


# ---------------------------------------------------------------------------
# 1.3.9 configuration inputs
# ---------------------------------------------------------------------------
def _normalise_path(value: str) -> str:
    return value.replace("\\", "/")


def _collect_outputs(config: Mapping[str, Any]) -> list[str]:
    outputs: list[str] = []
    for key in OUTPUT_KEYS:
        value = config.get(key)
        if value is None:
            continue
        if isinstance(value, str):
            outputs.append(value)
        elif isinstance(value, (list, tuple)):
            for item in value:
                if not isinstance(item, str):
                    raise ContractError(
                        f"config[{key!r}] contains a non-string path: {item!r}")
                outputs.append(item)
        else:
            raise ContractError(
                f"config[{key!r}] must be a string or a list of strings, got "
                f"{type(value).__name__}")
    return outputs


def check_config_inputs(config: Mapping[str, Any], *,
                        exists: Callable[[str], bool] | None = None
                        ) -> dict[str, Any]:
    """Validate the asset inputs and the declared outputs of a v4.2.0 config.

    Refuses, in order:

    1. an empty (or whitespace-only) asset path among
       :data:`REQUIRED_ASSET_KEYS` — an unset path is not "use the default", it
       is a configuration that cannot be audited;
    2. an output that lands on a legacy artefact (any of
       :data:`FORBIDDEN_OUTPUT_MARKERS`): v4.0.0/v4.1.0 runs, evidence and the
       ``.tmp_v400_*`` / ``.tmp_v410_*`` trees are read-only history;
    3. an already-existing run directory whose configuration has not declared
       ``resume: true`` or a ``resume_mode`` — silently appending to a previous
       run would make two different experiments share one directory.
    """

    if not isinstance(config, Mapping):
        raise ContractError(f"config must be a mapping, got {type(config).__name__}")
    probe = exists if exists is not None else _default_exists

    assets: dict[str, str] = {}
    for key in REQUIRED_ASSET_KEYS:
        value = config.get(key)
        if not isinstance(value, str) or not value.strip():
            raise ContractError(
                f"config[{key!r}] must be a non-empty absolute path, got {value!r}; "
                f"an empty asset path is a configuration error, not a default")
        assets[key] = value.strip()

    outputs = _collect_outputs(config)
    for output in outputs:
        normalised = _normalise_path(output)
        for marker in FORBIDDEN_OUTPUT_MARKERS:
            if marker in normalised:
                raise ContractError(
                    f"output {output!r} lands on the legacy v4.0.0/v4.1.0 data "
                    f"({marker!r}); v4.2.0 writes only into {assets['v420_data']} "
                    f"or the v4.2.0 evidence tree")

    resume = config.get("resume") is True
    resume_mode = config.get("resume_mode")
    if not resume and not (isinstance(resume_mode, str) and resume_mode.strip()):
        for key in RUN_DIR_KEYS:
            value = config.get(key)
            if value is None:
                continue
            if not isinstance(value, str) or not value.strip():
                raise ContractError(
                    f"config[{key!r}] must be a non-empty path, got {value!r}")
            if probe(value):
                raise ContractError(
                    f"run directory {value!r} already exists; declare resume: true "
                    f"or resume_mode to append to it (only one of the two makes the "
                    f"new records comparable with the old ones)")

    return {**assets, "outputs": outputs,
            "resume": resume,
            "resume_mode": resume_mode if isinstance(resume_mode, str) else None}


def _default_exists(path: str) -> bool:
    from pathlib import Path

    return Path(path).exists()


# ---------------------------------------------------------------------------
# 1.3.10 label source rules
# ---------------------------------------------------------------------------
#: The three legal answers to "may this slot claim ``label_verified``?".
#:
#: * ``required`` — a teacher score vector, and the label must really have been
#:   verified before it may enter training;
#: * ``optional`` — a teacher query whose honest per-slot verdict may be "not
#:   one branch verified", so both flags are representable;
#: * ``forbidden`` — no score vector was ever produced (or there is no label at
#:   all), so ``label_verified=True`` would be a fabrication.
VERIFIED_POLICIES = ("required", "optional", "forbidden")


@dataclasses.dataclass(frozen=True)
class LabelSourceRule:
    """What one :data:`LABEL_SOURCES` entry means and what it may claim.

    This table is the single place that ties a label source to its verified
    constraint.  It replaces the old implicit rule "every source except 'none'
    must be verified", which is exactly what made an executed-but-unscored slot
    unrepresentable: such a slot has a real action and *no* teacher ranking, and
    calling it verified would fabricate a label.
    """

    source: str
    #: True when the source is a teacher 18-way score vector.
    teacher_scored: bool
    #: One of :data:`VERIFIED_POLICIES`.
    verified_policy: str
    #: True when a record of this source may carry :data:`TEACHER_LABEL_FIELDS`.
    allows_teacher_fields: bool
    #: One sentence a refusal can quote back at the caller.
    semantics: str

    @property
    def may_be_verified(self) -> bool:
        """Whether ``label_verified=True`` is legal for this source."""

        return self.verified_policy != "forbidden"

    @property
    def must_be_verified(self) -> bool:
        """Whether ``label_verified=False`` is refused for this source."""

        return self.verified_policy == "required"


#: Source -> rule.  The key order *is* :data:`LABEL_SOURCES`; the import-time
#: check below refuses to load a module where the two drifted apart.
#:
#: ``teacher_slot0`` / ``teacher_slot1`` keep the v4.1.0-era rule unchanged: they
#: are real score vectors and an unverified one is still refused.  ``teacher_2f``
#: (T02d/T04) is a *fresh per-slot* two-frame query, so "nothing verified" is a
#: legitimate outcome it must be able to record.  ``executed_slot1`` (T02c) was
#: executed by the teacher but never scored: unverified, and no ``teacher_*``
#: payload of any name.  ``none`` carries no label at all.
LABEL_SOURCE_RULES: dict[str, LabelSourceRule] = {
    "teacher_slot0": LabelSourceRule(
        source="teacher_slot0",
        teacher_scored=True,
        verified_policy="required",
        allows_teacher_fields=True,
        semantics=("the legacy four-frame block's slot 0, scored by the teacher's "
                   "18-way ranking")),
    "teacher_slot1": LabelSourceRule(
        source="teacher_slot1",
        teacher_scored=True,
        verified_policy="required",
        allows_teacher_fields=True,
        semantics=("the legacy four-frame block's slot 1, scored by the teacher's "
                   "18-way ranking")),
    "teacher_2f": LabelSourceRule(
        source="teacher_2f",
        teacher_scored=True,
        verified_policy="optional",
        allows_teacher_fields=True,
        semantics=("a fresh per-slot two-frame teacher query (T02d reslot, joined "
                   "by T04); verified only when at least one branch really "
                   "verified, so an unverified record is legal and honest")),
    "executed_slot1": LabelSourceRule(
        source="executed_slot1",
        teacher_scored=False,
        verified_policy="forbidden",
        allows_teacher_fields=False,
        semantics=("the teacher executed this action but never scored it (T02c's "
                   "rebuilt slot 1): a behaviour target, never a verified label, "
                   "and no teacher_* payload of any name")),
    "none": LabelSourceRule(
        source="none",
        teacher_scored=False,
        verified_policy="forbidden",
        allows_teacher_fields=False,
        semantics="no label at all"),
}

if tuple(LABEL_SOURCE_RULES) != LABEL_SOURCES:  # pragma: no cover - frozen table
    raise RuntimeError(
        f"LABEL_SOURCE_RULES keys {tuple(LABEL_SOURCE_RULES)} != LABEL_SOURCES "
        f"{LABEL_SOURCES}: every source needs exactly one rule, in order")
if any(source not in LABEL_SOURCES for source in LEGACY_LABEL_SOURCES):  # pragma: no cover
    raise RuntimeError(
        f"a pre-T01b label source {LEGACY_LABEL_SOURCES} was dropped from "
        f"{LABEL_SOURCES}; an extension may add sources but never remove one")
if any(key != rule.source for key, rule in LABEL_SOURCE_RULES.items()):  # pragma: no cover
    raise RuntimeError(
        "a LABEL_SOURCE_RULES entry is filed under a different source name: "
        f"{[(key, rule.source) for key, rule in LABEL_SOURCE_RULES.items()]}")
if any(rule.verified_policy not in VERIFIED_POLICIES  # pragma: no cover - frozen table
       for rule in LABEL_SOURCE_RULES.values()):
    raise RuntimeError(
        f"a LABEL_SOURCE_RULES entry has a verified_policy outside "
        f"{VERIFIED_POLICIES}")
if any(rule.teacher_scored != rule.allows_teacher_fields  # pragma: no cover
       for rule in LABEL_SOURCE_RULES.values()):
    raise RuntimeError(
        "a source either has teacher scores and may carry teacher_* fields, or "
        "has neither; a half-scored source cannot be represented")


def label_source_rule(label_source: Any) -> LabelSourceRule:
    """The registered rule of ``label_source``; an unknown source raises.

    There is deliberately no fallback rule: a source this table does not name
    has no declared verified constraint, so it cannot be checked and must not be
    written into a record.
    """

    if not isinstance(label_source, str):
        raise ContractError(
            f"label_source must be a string, got {label_source!r}")
    rule = LABEL_SOURCE_RULES.get(label_source)
    if rule is None:
        raise ContractError(
            f"label_source {label_source!r} not in {LABEL_SOURCES}; an "
            f"unregistered source has no verified rule and cannot be recorded")
    return rule


def check_label_provenance(label_source: Any, label_verified: Any, *,
                           teacher_fields: Iterable[str] = ()
                           ) -> LabelSourceRule:
    """Check one slot's label provenance against :data:`LABEL_SOURCE_RULES`.

    ``teacher_fields`` names the ``teacher_*`` payloads the caller *holds* (any
    subset of :data:`TEACHER_LABEL_FIELDS`); the check is about provenance, not
    about the values themselves.  Refused, with :class:`ContractError`:

    * a source outside :data:`LABEL_SOURCES`, and a non-bool ``label_verified``;
    * an unregistered ``teacher_*`` field name — an unknown payload would escape
      the rules below;
    * teacher fields on ``executed_slot1`` / ``none``, which were never scored;
    * ``label_verified=False`` on ``teacher_slot0`` / ``teacher_slot1`` (a real
      score vector must have been verified before it may enter training);
    * ``label_verified=True`` on ``executed_slot1`` / ``none`` (a fabrication).

    Returns the rule that was applied.
    """

    rule = label_source_rule(label_source)
    if not isinstance(label_verified, bool):
        raise ContractError(
            f"label_verified must be a bool, got {label_verified!r}")
    if teacher_fields is None:
        present: tuple[str, ...] = ()
    elif isinstance(teacher_fields, str):
        present = (teacher_fields,)
    else:
        present = _as_tuple(teacher_fields, what="teacher_fields")
    for name in present:
        if not isinstance(name, str) or name not in TEACHER_LABEL_FIELDS:
            raise ContractError(
                f"teacher field {name!r} not in {TEACHER_LABEL_FIELDS}; an "
                f"unregistered teacher payload would escape the label-source rules")
    if present and not rule.allows_teacher_fields:
        raise ContractError(
            f"label_source {rule.source!r} must not carry teacher fields "
            f"{list(present)}: {rule.semantics}")
    if rule.must_be_verified and not label_verified:
        raise ContractError(
            f"label_source {rule.source!r} claims a teacher label but "
            f"label_verified is false; an unverified label must not enter training")
    if rule.verified_policy == "forbidden" and label_verified:
        raise ContractError(
            f"label_verified is true while label_source is {rule.source!r}; "
            f"{rule.semantics}")
    return rule


# ---------------------------------------------------------------------------
# SlotRecord
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class SlotRecord:
    """One two-frame decision: the atom a v4.2.0 sample and a deployment share.

    Every field is derived, never inferred: :func:`build_slot_record` recomputes
    the mask from ``(cand, bomb)``, derives ``history`` length and window, and
    refuses a record whose numbers disagree with the contract.
    """

    slot_id: int
    episode_seed: int
    decision_frame: int
    commit_frames: tuple[int, int]
    last_visible_render_frame: int
    key_send_frame: int
    key_effective_frame: int
    duration_frames: int
    cand: int
    bomb: int
    mask: int
    obs_render_frames: tuple[int, ...]
    history: tuple[int, ...]
    history_frames: tuple[int, ...]
    label_source: str
    label_verified: bool
    block_index: int = 0
    slot_in_block: int = 0

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": "v420-slot-record/1",
            "contract": CONTRACT_VERSION,
            "obs_contract": OBS_CONTRACT,
            "action_contract": ACTION_CONTRACT,
            "slot_id": self.slot_id,
            "episode_seed": self.episode_seed,
            "decision_frame": self.decision_frame,
            "commit_frames": list(self.commit_frames),
            "last_visible_render_frame": self.last_visible_render_frame,
            "key_send_frame": self.key_send_frame,
            "key_effective_frame": self.key_effective_frame,
            "duration_frames": self.duration_frames,
            "cand": self.cand,
            "bomb": self.bomb,
            "mask": self.mask,
            "obs_render_frames": list(self.obs_render_frames),
            "history": list(self.history),
            "history_frames": list(self.history_frames),
            "label_source": self.label_source,
            "label_verified": bool(self.label_verified),
            "block_index": self.block_index,
            "slot_in_block": self.slot_in_block,
        }


def build_slot_record(*, slot_id: int, episode_seed: int, decision_frame: int,
                      cand: int, bomb: int = 0,
                      obs_render_frames: Sequence[int],
                      history: Sequence[int],
                      history_frames: Sequence[int] | None = None,
                      label_source: str = "none",
                      label_verified: bool = False,
                      teacher_fields: Iterable[str] = (),
                      block_index: int = 0, slot_in_block: int = 0,
                      duration_frames: int = DECISION_FRAMES) -> SlotRecord:
    """Build a :class:`SlotRecord`, running every applicable validator.

    ``history_frames`` defaults to :func:`history_frames_for`, i.e. the eight
    decision frames ``d-16, d-14, ..., d-2``.  Passing the frames explicitly is
    how a caller with a legacy four-frame window is *refused* rather than
    silently accepted.

    ``label_source`` / ``label_verified`` / ``teacher_fields`` are checked by
    :func:`check_label_provenance`, i.e. against :data:`LABEL_SOURCE_RULES` and
    not against "anything that is not 'none' must be verified".  ``teacher_fields``
    declares the ``teacher_*`` payload the caller holds; the field set of
    :class:`SlotRecord` is frozen and does not store it, so the declaration is
    what the rules can refuse (an executed-but-unscored slot may not carry one).
    """

    start, stop = check_decision_span(decision_frame, duration_frames)
    mask = cand_to_mask(cand, bomb)
    decoded = mask_to_cand(mask)
    if decoded != (cand, bomb):
        raise ContractError(
            f"mask 0x{mask:04x} decodes to {decoded}, not to (cand={cand}, "
            f"bomb={bomb}); the action table is not invertible here")
    frames = check_contiguous_render_frames(obs_render_frames, decision_frame)
    window = (tuple(history_frames) if history_frames is not None
              else history_frames_for(decision_frame))
    executed = check_history_excludes_current(
        history, cand, history_frames=window, decision_frame=decision_frame)
    window = check_history_frames(window, decision_frame)
    check_no_future(window, decision_frame)
    send, effective = check_key_timing(start, start + 1, decision_frame)
    check_label_provenance(label_source, label_verified,
                           teacher_fields=teacher_fields)
    for name, value in (("slot_id", slot_id), ("episode_seed", episode_seed)):
        if isinstance(value, bool) or not isinstance(value, int):
            raise ContractError(f"{name} must be an int, got {value!r}")
    if slot_id < 0:
        raise ContractError(f"slot_id must be >= 0, got {slot_id}")
    if isinstance(block_index, bool) or not isinstance(block_index, int):
        raise ContractError(f"block_index must be an int, got {block_index!r}")
    if isinstance(slot_in_block, bool) or not isinstance(slot_in_block, int):
        raise ContractError(f"slot_in_block must be an int, got {slot_in_block!r}")
    if not 0 <= slot_in_block < LEGACY_BLOCK_FRAMES:
        raise ContractError(
            f"slot_in_block {slot_in_block} outside [0, {LEGACY_BLOCK_FRAMES})")
    return SlotRecord(
        slot_id=slot_id,
        episode_seed=episode_seed,
        decision_frame=decision_frame,
        commit_frames=(start, stop),
        last_visible_render_frame=decision_frame - 1,
        key_send_frame=send,
        key_effective_frame=effective,
        duration_frames=duration_frames,
        cand=cand,
        bomb=bomb,
        mask=mask,
        obs_render_frames=frames,
        history=executed,
        history_frames=window,
        label_source=label_source,
        label_verified=label_verified,
        block_index=block_index,
        slot_in_block=slot_in_block,
    )


def contract_constants() -> dict[str, Any]:
    """The constants block ``configs/v420/protocol.json`` mirrors."""

    return {
        "contract_version": CONTRACT_VERSION,
        "obs_contract": OBS_CONTRACT,
        "action_contract": ACTION_CONTRACT,
        "decision_frames": DECISION_FRAMES,
        "frame_stack": FRAME_STACK,
        "n_move_focus": N_MOVE_FOCUS,
        "bomb_binary": BOMB_BINARY,
        "action_history": ACTION_HISTORY,
        "play_shape": list(PLAY_SHAPE),
        "hud_shape": list(HUD_SHAPE),
        "legacy_block_frames": LEGACY_BLOCK_FRAMES,
        "termination_kinds": list(TERMINATION_KINDS),
        "branch_outcomes": list(BRANCH_OUTCOMES),
        "label_sources": list(LABEL_SOURCES),
        "history_span_frames": HISTORY_SPAN_FRAMES,
        "seed_ranges": {name: list(window) for name, window in SEED_RANGES.items()},
        "seed_excluded": {name: [list(item) for item in window]
                          for name, window in SEED_EXCLUDED.items()},
        "legacy_confirm_seeds": list(LEGACY_CONFIRM_SEEDS),
    }
