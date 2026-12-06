"""T02d: per-two-frame teacher verification labels for a legacy four-frame shard.

The v4.1.0 corpus (``.tmp_v410_s1c/d1/shards/d1-s0d1-n3300-seed<N>-shard``) was
collected with ``replan_decisions=2``: the teacher was queried **once per four
frames**, so a legacy row scores the plan's first two-frame slot only and the
row's second slot has an executed action with no ranking at all.  T02c rebuilt
the *observations* of that second slot by replaying the recorded masks frame by
frame, but it cannot manufacture a teacher ranking — its own report states the
verified coverage is unchanged at 50 %.

This module closes that gap by **re-querying the teacher on the two-frame beat**
and writing one label per two-frame slot::

    RESET -> probe_capabilities() -> probe_child_hazards()
      then for every slot boundary d in 0, 2, 4, ..., 2 * (2 * decisions - 1):
        decide()            # the teacher is queried at d, shadow does not move
        step(mask[d])       # frame d   -- the corpus's own mask, never the teacher's
        step(mask[d + 1])   # frame d+1 -- and the block's hash_post is verified

What this is, exactly:

* **a new query at the two-frame beat, not a shifted or interpolated legacy
  label.**  ``replan_decisions`` is 1, so every slot boundary is a fresh
  planning instant; the legacy corpus has one planning instant per four frames.
  ``TeacherConfig.replan_decisions`` never enters :func:`~touhou_rl.v400.teacher\
.decide.decide` (the caller decides how many slots to commit), so a query at the
  same state with the same profile works to the same 18-way ranking -- but the
  *state* of slot 1 was never queried before, and its scores cannot be derived
  from slot 0's.  ``scores`` from this file and ``teacher_scores`` from T02c are
  therefore **not** comparable value by value, and neither is a translation of
  the old label;
* **a replay, not a re-drive.**  The committed masks always come from the
  corpus's ``step_frames`` (decoded from the recorded row, round-tripped through
  the frozen ``cand_to_mask``), never from the teacher's chosen plan.  The
  teacher's ``chosen`` is *recorded*, never executed.  That is what makes the
  ``hash_post`` equality a meaningful check: the shadow followed the recorded
  trajectory byte for byte, so the observations T02c rebuilt and the labels
  written here describe the same frames;
* **cost-measured, not estimated.**  ``fast`` / ``replan_decisions=1`` is the
  exact profile T03 measured at 66.58 ms/query
  (``evidence/T03/TEACHER_2F_COST.md``), and the engine-side internal frame
  charge is ``horizon * (1 + verify_k) = 64`` frames per query (measured there
  with 773 query rows and 0 exceptions); both are re-counted per run here.

Sequence that must not be reordered (reproduced defect, T03 §3.2)
-----------------------------------------------------------------
``record_child_tape()`` calls ``engine.probe_child_hazards()`` itself.  That
probe **PARks the shadow**, which releases the template ``decide()`` just took,
so the recording child's ``SPAWN <old id>`` is refused with
``EngineError: 'SPAWN 1' -> ERR spawn-template expected=2``.  The probe verdict is
cached per process, so running ``probe_capabilities()`` and then
``probe_child_hazards()`` **once after RESET and before the first decide()**
removes the failure.  :func:`reslot_legacy_shard` does that unconditionally and
fails closed if the cached verdict is not ``available``.

``shoot_pulse_period``
----------------------
Its unit is **decisions**, so the factory value 24 means "one SHOOT release frame
every 96 frames" only at the four-frame beat; at the two-frame beat the same 24
would release every 48 frames.  This run **scales it to 48** so the label's
recorded pulse still means "96 frames" (``SHOOT_PULSE_PERIOD_2F``).  That choice
cannot influence the numbers this module takes — ``scores``, ``verified_mask``,
``chosen`` — because ``decide()`` reads ``shoot_pulse_period`` only to echo it
into ``label.extra``; the release frame is produced by
:func:`touhou_rl.v400.teacher.shoot.release_due` in the *collector's* commit path,
which this module never calls, and the masks it does submit are the corpus's.

Fail-closed rules
-----------------
* the ``RESET`` state hash must equal the first row's ``hash_pre``, else the
  replay is not the recorded trajectory and nothing is written;
* every block's ``hash_post`` (and every block's ``hash_pre``) is compared with
  the corpus; the first mismatch aborts the shard **before** the output file is
  published (rows are streamed into a ``.tmp`` file that is renamed only after
  the self-check passes);
* one slot record that violates a contract check aborts the shard - a slot with
  17 scores, or a ``verified_count`` that disagrees with its mask, is not written
  "best effort".

Output::

    $V420_DATA/T02d/reslot/<shard-key>/teacher_2f.jsonl
    $V420_DATA/T02d/reslot/<shard-key>/meta.json
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import platform
import shutil
import socket
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from touhou_rl.v420 import contracts as C
from touhou_rl.v400.teacher.config import TeacherConfig, get_config
from touhou_rl.v400.teacher.decide import decide as teacher_decide
from touhou_rl.v400.teacher.engine import TeacherEngine, check_engine_binary

# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
SCHEMA = "v420-teacher-2f/1"
SLOT_FILE = "teacher_2f.jsonl"
META_FILE = "meta.json"
#: Directory name under ``$V420_DATA/<run_id>/`` for the published labels.
OUTPUT_DIR_NAME = "reslot"

#: The profile the legacy corpus used (``shard.json.mode == "fast"``) and T03
#: measured at 66.58 ms/query on the two-frame beat.
TEACHER_PROFILE = "fast"
#: One decision per query: the whole point of a two-frame label.
TEACHER_REPLAN_DECISIONS = 1
#: A decision-slot unit must keep meaning "96 frames" across the beat change.
SHOOT_PULSE_PERIOD_2F = 48
#: ``fast``: ``horizon=32``, ``verify_k=1`` -> 32 * (1 + 1) engine frames/query.
TEACHER_INTERNAL_FRAMES_FORMULA = "horizon * (1 + verify_k)"

#: The first decision frame that can satisfy both observation legs of a training
#: sample (four rendered frames and eight executed history decisions).  Identical
#: to :data:`touhou_rl.v420.rebuild.FIRST_DECISION_FRAME`; duplicated here because
#: the rebuild module is owned by another task and this one must not import it.
FIRST_DECISION_FRAME = max(C.FRAME_STACK, C.HISTORY_SPAN_FRAMES)
#: ``2 * decisions`` slots exist, ``2 * (FIRST_DECISION_FRAME // 2)`` of them are
#: cold start: their own observation or history window would begin before frame 0.
COLD_START_DECISION_FRAMES = tuple(range(0, FIRST_DECISION_FRAME, C.DECISION_FRAMES))

#: Legacy ``labels.jsonl`` row alignment (frozen by the v4.0.0 writer).
LEGACY_FRAMES_PER_DECISION = C.LEGACY_BLOCK_FRAMES

#: Every per-slot check :func:`check_label_record` reports, in report order.
CHECK_NAMES = (
    "decision_frame",
    "commit_frames",
    "duration",
    "slot_id",
    "scores_length",
    "scores_finite",
    "verified_mask",
    "verified_count",
    "verified_argmax",
    "chosen_range",
    "bomb",
    "margin",
    "executed_mask",
    "executed_matches_corpus",
    "teacher_profile",
)

#: ``decide_fn`` injection point: ``(engine, config, **kwargs) -> Decision``.
DecideFn = Callable[..., Any]


class ReslotError(RuntimeError):
    """The reslot cannot proceed (bad input, divergent replay, refused path)."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ReslotConfig:
    """Where to read the legacy shard, where the labels may go, and which teacher."""

    repo_root: str
    engine: str
    v420_data: str
    shard_root: str
    source_env_root: str | None = None
    seeds: tuple[int, ...] = (10, 11, 12)
    decisions: int | None = None
    run_id: str = "T02d"
    output_kind: str = OUTPUT_DIR_NAME
    profile: str = TEACHER_PROFILE
    replan_decisions: int = TEACHER_REPLAN_DECISIONS
    shoot_pulse_period: int = SHOOT_PULSE_PERIOD_2F
    #: The tape's "previous plan remainder": one executed candidate per query.
    #: ``"previous_slot"`` feeds the corpus's own last executed action (past, never
    #: future); ``"none"`` records the tape as pure idle-focus.
    committed_mode: str = "previous_slot"
    role: str = "shadow"
    max_frames: int = 200_000
    keep_data: bool = True

    # -- derived paths -----------------------------------------------------
    @property
    def output_root(self) -> Path:
        return Path(self.v420_data) / self.run_id / self.output_kind

    @property
    def data_root(self) -> Path:
        return Path(self.v420_data) / self.run_id / "data"

    def shard_dir(self, seed: int) -> Path:
        return Path(self.shard_root) / f"d1-s0d1-n3300-seed{int(seed)}-shard"

    def slot_dir(self, shard_key: str) -> Path:
        return self.output_root / str(shard_key)

    def data_dir(self, shard_key: str) -> Path:
        return self.data_root / str(shard_key)

    # -- validation --------------------------------------------------------
    def validate(self) -> None:
        """Refuse a configuration whose inputs or outputs break the rules."""

        for name in ("repo_root", "engine", "v420_data", "shard_root"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ReslotError(f"config.{name} must be a non-empty path, got {value!r}")
        if self.decisions is not None:
            if isinstance(self.decisions, bool) or not isinstance(self.decisions, int):
                raise ReslotError(f"decisions must be an int or None, got "
                                  f"{self.decisions!r}")
            if self.decisions <= 0:
                raise ReslotError(f"decisions must be positive, got {self.decisions}")
        try:
            C.assert_seeds_allowed(self.seeds, "train")
        except C.ContractError as exc:
            raise ReslotError(f"seed partition: {exc}") from exc
        if self.role != "shadow":
            raise ReslotError(
                f"reslot requeries the teacher on a shadow process only (role="
                f"{self.role!r}); 'env' would render pixels this module never uses")
        if self.replan_decisions != 1:
            raise ReslotError(
                f"replan_decisions must be 1 for a two-frame slot label, got "
                f"{self.replan_decisions}")
        if self.committed_mode not in ("previous_slot", "none"):
            raise ReslotError(
                f"committed_mode must be 'previous_slot' or 'none', got "
                f"{self.committed_mode!r}")
        for path in (self.output_root, self.data_root, self.slot_dir("x")):
            check_output_path(path, self.v420_data)

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/config",
            "repo_root": self.repo_root,
            "engine": self.engine,
            "v420_data": self.v420_data,
            "shard_root": self.shard_root,
            "source_env_root": self.source_env_root,
            "seeds": list(self.seeds),
            "decisions": self.decisions,
            "run_id": self.run_id,
            "output_kind": self.output_kind,
            "profile": self.profile,
            "replan_decisions": self.replan_decisions,
            "shoot_pulse_period": self.shoot_pulse_period,
            "committed_mode": self.committed_mode,
            "role": self.role,
            "first_decision_frame": FIRST_DECISION_FRAME,
            "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
        }


def default_config(repo_root: str, *, seeds: Sequence[int] = (10, 11, 12)) -> ReslotConfig:
    """The asset-host configuration used by the T02d run scripts."""

    return ReslotConfig(
        repo_root=repo_root,
        engine="/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
        v420_data=str(Path(repo_root) / ".tmp_v420_data"),
        shard_root=str(Path(repo_root) / ".tmp_v410_s1c" / "d1" / "shards"),
        source_env_root="/root/v400-data/s1c",
        seeds=tuple(int(seed) for seed in seeds),
    )


def config_from_json(path: str | Path) -> ReslotConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise ReslotError(f"{path} must hold a JSON object")
    known = {field.name for field in dataclasses.fields(ReslotConfig)}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise ReslotError(f"{path} has unknown config keys: {unknown}")
    values = dict(payload)
    if "seeds" in values:
        values["seeds"] = tuple(int(seed) for seed in values["seeds"])
    return ReslotConfig(**values)


def check_output_path(path: str | Path, v420_data: str | Path) -> Path:
    """Refuse an output outside ``v420_data`` or inside a legacy tree."""

    resolved = Path(path)
    normalised = str(resolved).replace("\\", "/")
    for marker in C.FORBIDDEN_OUTPUT_MARKERS:
        if marker in normalised:
            raise ReslotError(
                f"refusing to write {resolved}: it lands on the legacy artefact "
                f"marker {marker!r}")
    root = str(Path(v420_data)).replace("\\", "/").rstrip("/")
    if normalised != root and not normalised.startswith(root + "/"):
        raise ReslotError(
            f"refusing to write {resolved}: v4.2.0 outputs must live under "
            f"v420_data {v420_data}")
    return resolved


def teacher_config(config: ReslotConfig) -> TeacherConfig:
    """The measured two-frame profile: ``fast`` with ``replan_decisions=1``."""

    base = get_config(config.profile)
    return dataclasses.replace(
        base,
        replan_decisions=int(config.replan_decisions),
        shoot_pulse_period=int(config.shoot_pulse_period),
    )


def profile_snapshot(cfg: TeacherConfig) -> dict[str, Any]:
    """Every field of the teacher profile, plus the digest that pins them."""

    fields = dataclasses.asdict(cfg)
    encoded = json.dumps(fields, sort_keys=True, separators=(",", ":"),
                         default=str).encode("utf-8")
    slots = cfg.horizon // cfg.decision_frames
    return {
        "mode": cfg.mode,
        "horizon": cfg.horizon,
        "decision_frames": cfg.decision_frames,
        "slots_per_horizon": slots,
        "beam": cfg.beam,
        "verify_k": cfg.verify_k,
        "max_iterations": cfg.max_iterations,
        "replan_decisions": cfg.replan_decisions,
        "durations": list(cfg.durations),
        "shoot_pulse_period": cfg.shoot_pulse_period,
        "shoot_pulse_frames": int(cfg.shoot_pulse_period) * int(cfg.decision_frames),
        "record_items": bool(cfg.record_items),
        "bomb_active": bool(cfg.bomb_active),
        "bomb_death": bool(cfg.bomb_death),
        "internal_frames_per_query": int(cfg.horizon) * (1 + int(cfg.verify_k)),
        "internal_frames_formula": TEACHER_INTERNAL_FRAMES_FORMULA,
        "commit_frames_per_query": int(cfg.decision_frames) * int(cfg.replan_decisions),
        "fields": fields,
        "sha256": hashlib.sha256(encoded).hexdigest(),
    }


# ---------------------------------------------------------------------------
# readers (local: the rebuild module belongs to another task)
# ---------------------------------------------------------------------------
def read_shard_json(shard_dir: str | Path) -> dict[str, Any]:
    path = Path(shard_dir) / "shard.json"
    if not path.is_file():
        raise ReslotError(f"shard.json does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ReslotError(f"{path} must hold a JSON object")
    return payload


def read_labels(path: str | Path) -> list[dict[str, Any]]:
    resolved = Path(path)
    if not resolved.is_file():
        raise ReslotError(f"labels file does not exist: {resolved}")
    rows: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise ReslotError(f"{resolved}:{number} is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise ReslotError(f"{resolved}:{number} is not a JSON object")
            rows.append(payload)
    if not rows:
        raise ReslotError(f"{resolved} has no rows")
    return rows


def sha256_file(path: str | Path) -> dict[str, Any]:
    """``{path, sha256, size, mtime}`` for an existing file, ``{}`` when absent."""

    resolved = Path(path)
    try:
        stat = resolved.stat()
    except OSError:
        return {}
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return {
        "path": str(resolved),
        "sha256": digest.hexdigest(),
        "size": int(stat.st_size),
        "mtime": int(stat.st_mtime),
    }


def git_head(root: str | Path) -> str | None:
    """Read ``.git/HEAD`` without running git (no repository side effects)."""

    head = Path(root) / ".git" / "HEAD"
    try:
        text = head.read_text(encoding="utf-8").strip()
    except OSError:
        return None
    if text.startswith("ref:"):
        ref = Path(root) / ".git" / text.split(":", 1)[1].strip()
        try:
            return ref.read_text(encoding="utf-8").strip() or text
        except OSError:
            return text
    return text or None


def _is_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 16
            and all(char in "0123456789abcdef" for char in value))


# ---------------------------------------------------------------------------
# pure slot arithmetic (the naming T02c's slots.jsonl uses)
# ---------------------------------------------------------------------------
def slot_id_for(decision_frame: int) -> int:
    """``decision_frame -> slot_id``, exactly as ``rebuild.build_record_payload``.

    ``rebuild`` numbers the slots it *emits* sequentially, and it emits only the
    slots whose observation and history windows exist, so ``slot 0`` is decision
    frame ``16``.  The inverse of that numbering is ``(d - 16) // 2``; it is
    negative for the eight cold-start boundaries (frames 0..14), which this module
    *does* query (``2 * decisions`` labels) but which are not training samples.
    """

    frame = int(decision_frame)
    if frame < 0 or frame % C.DECISION_FRAMES:
        raise ReslotError(
            f"decision frame {decision_frame!r} is not a two-frame slot boundary")
    return (frame - FIRST_DECISION_FRAME) // C.DECISION_FRAMES


def decision_frame_for(slot_id: int) -> int:
    """Inverse of :func:`slot_id_for` (negative ids are the cold start)."""

    return FIRST_DECISION_FRAME + int(slot_id) * C.DECISION_FRAMES


def is_emitted(decision_frame: int) -> bool:
    """Is this boundary a slot a two-frame training sample can be built from?"""

    return int(decision_frame) >= FIRST_DECISION_FRAME


@dataclasses.dataclass(frozen=True)
class BlockActions:
    """The two executed decisions hidden inside one legacy four-frame row."""

    block_index: int
    masks: tuple[int, int, int, int]
    slot0_cand: int
    slot0_bomb: int
    slot1_cand: int
    slot1_bomb: int
    first_action: int | None
    hash_pre: str
    hash_post: str
    teacher_scores: tuple[float, ...] | None
    teacher_verified: tuple[int, ...] | None

    def mask_at(self, frame: int) -> int:
        """The recorded mask of one frame of the block (``frame % 4``)."""

        return int(self.masks[int(frame) - self.block_index * LEGACY_FRAMES_PER_DECISION])

    @property
    def cand_at(self) -> tuple[int, int]:
        return self.slot0_cand, self.slot1_cand


def decode_block(row: Mapping[str, Any], index: int) -> BlockActions:
    """Decode one legacy row into its four masks and its two executed decisions.

    Only ``step_frames[0]`` and ``step_frames[2]`` are decoded to candidates: the
    block's last frame may have SHOOT cleared by the ``shoot_release`` rule (137
    rows in the seed-10 shard), which is a block-period event with no two-frame
    counterpart.  Nothing reads ``duration``: the plan's hold length is a search
    parameter, not the number of slots committed.
    """

    masks = row.get("step_frames")
    if not isinstance(masks, list) or len(masks) != LEGACY_FRAMES_PER_DECISION:
        raise ReslotError(
            f"row {index}: step_frames must be {LEGACY_FRAMES_PER_DECISION} masks, "
            f"got {masks!r}")
    try:
        step = tuple(int(value) for value in masks)
    except (TypeError, ValueError) as exc:
        raise ReslotError(f"row {index}: step_frames are not integers: {masks!r}") from exc

    plan = row.get("chosen_plan") if isinstance(row.get("chosen_plan"), Mapping) else {}
    first_action = plan.get("first_action")
    if isinstance(first_action, bool) or not isinstance(first_action, int):
        raise ReslotError(f"row {index}: chosen_plan.first_action is not an int: "
                          f"{first_action!r}")

    try:
        cand0, bomb0 = C.mask_to_cand(step[0])
        cand1, bomb1 = C.mask_to_cand(step[2])
    except C.ContractError as exc:
        raise ReslotError(f"row {index}: {exc}") from exc
    for slot, cand, bomb, mask in (("slot0", cand0, bomb0, step[0]),
                                   ("slot1", cand1, bomb1, step[2])):
        if C.cand_to_mask(cand, bomb) != mask:
            raise ReslotError(
                f"row {index}: {slot} mask 0x{mask:04x} is not the round trip of "
                f"(cand={cand}, bomb={bomb})")
    if cand0 != first_action:
        raise ReslotError(
            f"row {index}: executed slot-0 candidate {cand0} != "
            f"chosen_plan.first_action {first_action}; the row's label does not "
            f"describe the action it executed")

    hash_pre = str(row.get("hash_pre", "")).strip().lower()
    hash_post = str(row.get("hash_post", "")).strip().lower()
    for name, value in (("hash_pre", hash_pre), ("hash_post", hash_post)):
        if not _is_hash(value):
            raise ReslotError(f"row {index}: {name} is not a 16-hex state hash: {value!r}")

    scores = row.get("scores")
    teacher_scores = (tuple(float(value) for value in scores)
                      if isinstance(scores, list) and len(scores) == C.N_MOVE_FOCUS
                      else None)
    verified = row.get("verified_mask")
    teacher_verified = (tuple(int(1) if bool(value) else int(0) for value in verified)
                        if isinstance(verified, list) and len(verified) == C.N_MOVE_FOCUS
                        else None)
    return BlockActions(
        block_index=int(index),
        masks=step,
        slot0_cand=int(cand0),
        slot0_bomb=int(bomb0),
        slot1_cand=int(cand1),
        slot1_bomb=int(bomb1),
        first_action=int(first_action),
        hash_pre=hash_pre,
        hash_post=hash_post,
        teacher_scores=teacher_scores,
        teacher_verified=teacher_verified,
    )


@dataclasses.dataclass(frozen=True)
class SlotBoundary:
    """One two-frame slot boundary, before any query happens."""

    decision_frame: int
    block_index: int
    slot_in_block: int
    masks: tuple[int, int]
    executed_cand: int
    executed_bomb: int
    executed_mask: int
    #: The corpus's own last executed candidate before this boundary, or ``None``
    #: at frame 0.  It is *past* information and is what the teacher's tape walks
    #: for its first two frames (11-P1 §2 step 1: "上一轮计划的剩余部分").
    previous_cand: int | None

    @property
    def slot_id(self) -> int:
        return slot_id_for(self.decision_frame)

    @property
    def emitted(self) -> bool:
        return is_emitted(self.decision_frame)

    @property
    def commit_frames(self) -> tuple[int, int]:
        return C.decision_span(self.decision_frame)


def slot_boundaries(blocks: Sequence[BlockActions]) -> tuple[SlotBoundary, ...]:
    """Every two-frame slot boundary of every block, in execution order."""

    boundaries: list[SlotBoundary] = []
    previous: int | None = None
    for block in blocks:
        base = block.block_index * LEGACY_FRAMES_PER_DECISION
        for slot_in_block, cand, bomb in ((0, block.slot0_cand, block.slot0_bomb),
                                          (C.DECISION_FRAMES, block.slot1_cand,
                                           block.slot1_bomb)):
            decision_frame = base + slot_in_block
            mask = block.masks[slot_in_block]
            if int(C.cand_to_mask(cand, bomb)) != int(mask):
                raise ReslotError(
                    f"decision frame {decision_frame}: the corpus mask {mask} is not "
                    f"the round trip of (cand={cand}, bomb={bomb})")
            boundaries.append(SlotBoundary(
                decision_frame=int(decision_frame),
                block_index=int(block.block_index),
                slot_in_block=int(slot_in_block),
                masks=(int(block.masks[slot_in_block]),
                       int(block.masks[slot_in_block + 1])),
                executed_cand=int(cand),
                executed_bomb=int(bomb),
                executed_mask=int(mask),
                previous_cand=previous,
            ))
            previous = int(cand)
    return tuple(boundaries)


def committed_for(boundary: SlotBoundary, mode: str) -> tuple[int, ...]:
    """The tape's "previous plan remainder" for one query.

    At the two-frame beat the previous plan covered exactly one slot, so at most
    one executed candidate is still "the plan being walked".  Feeding the
    corpus's own last executed candidate keeps the recorded hazard walk on the
    trajectory that really happened, and it is a *past* action: no future mask of
    the corpus ever reaches the teacher.
    """

    if mode == "none":
        return ()
    if mode != "previous_slot":
        raise ReslotError(f"unknown committed mode {mode!r}")
    if boundary.previous_cand is None:
        return ()
    return (int(boundary.previous_cand),)


def previous_commit_frame(boundary: SlotBoundary) -> int | None:
    """The frame whose mask supplied :func:`committed_for` (provenance only)."""

    if boundary.previous_cand is None:
        return None
    return int(boundary.decision_frame) - C.DECISION_FRAMES


# ---------------------------------------------------------------------------
# label record construction and field-level validation
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class DecisionView:
    """The five things this module takes from a ``Decision`` (or a test double)."""

    scores: tuple[float, ...]
    verified_mask: tuple[int, ...]
    bomb: int
    margin: float
    chosen: int | None
    chosen_score: float | None
    chosen_duration: int | None
    chosen_death_frame: int | None
    chosen_verified: bool
    verified_count: int

    @property
    def verified_indices(self) -> tuple[int, ...]:
        return tuple(index for index, flag in enumerate(self.verified_mask) if flag)


def _sequence(value: Any) -> tuple[Any, ...]:
    """``None`` -> ``()``, any sequence (numpy included) -> a plain tuple."""

    if value is None:
        return ()
    return tuple(value)


def decision_view(decision: Any) -> DecisionView:
    """Normalise a real :class:`~touhou_rl.v400.teacher.decide.Decision`.

    Accepts any object exposing ``label.scores`` / ``label.verified_mask`` /
    ``label.bomb`` / ``label.margin`` / ``chosen`` (the shipped ``Decision``) so a
    test double never has to import the teacher.  ``label.scores`` is a numpy
    array in the shipped code, so it is materialised instead of truth-tested.
    """

    label = getattr(decision, "label", None)
    if label is None:
        raise ReslotError("decide() returned no label")
    scores = tuple(float(value) for value in _sequence(getattr(label, "scores", None)))
    mask = tuple(int(1) if bool(value) else int(0)
                 for value in _sequence(getattr(label, "verified_mask", None)))
    chosen_plan = getattr(decision, "chosen", None)
    chosen = (int(chosen_plan.first_action) if chosen_plan is not None
              and getattr(chosen_plan, "first_action", None) is not None else None)
    chosen_score = (float(chosen_plan.score) if chosen_plan is not None
                    and getattr(chosen_plan, "score", None) is not None else None)
    chosen_duration = (int(chosen_plan.duration) if chosen_plan is not None
                       and getattr(chosen_plan, "duration", None) is not None else None)
    death_frame = getattr(chosen_plan, "death_frame", None) if chosen_plan else None
    return DecisionView(
        scores=scores,
        verified_mask=mask,
        bomb=int(getattr(label, "bomb", 0) or 0),
        margin=float(getattr(label, "margin", float("nan"))),
        chosen=chosen,
        chosen_score=chosen_score,
        chosen_duration=chosen_duration,
        chosen_death_frame=None if death_frame is None else int(death_frame),
        chosen_verified=bool(getattr(chosen_plan, "verified", False))
        if chosen_plan is not None else False,
        verified_count=int(sum(mask)),
    )


def build_slot_record(*, boundary: SlotBoundary, view: DecisionView, seed: int,
                      shard_key: str, teacher: Mapping[str, Any],
                      hash_pre: str, hash_post: str | None,
                      events: Mapping[str, Any] | None,
                      bombs_left: float | None, deaths: float | None,
                      timing_ms: Mapping[str, float] | None,
                      committed_tape: Sequence[int] = (),
                      corpus_label: Mapping[str, Any] | None) -> dict[str, Any]:
    """The JSON record of one two-frame slot: provenance, then the teacher label."""

    start, stop = boundary.commit_frames
    events = dict(events or {})
    return {
        "schema": SCHEMA,
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "slot_id": boundary.slot_id,
        "emitted": boundary.emitted,
        "cold_start": not boundary.emitted,
        "episode_seed": int(seed),
        "decision_frame": boundary.decision_frame,
        "commit_frames": [int(start), int(stop)],
        "block_index": boundary.block_index,
        "slot_in_block": boundary.slot_in_block,
        "duration": C.DECISION_FRAMES,
        "duration_frames": C.DECISION_FRAMES,
        # -- what the corpus executed (the masks this module really submits) ---
        "executed": {
            "cand": boundary.executed_cand,
            "bomb": boundary.executed_bomb,
            "mask": boundary.executed_mask,
            "frames": [int(value) for value in boundary.masks],
            "source": "step_frames",
        },
        # -- what the teacher said at this boundary ---------------------------
        "scores": [round(float(value), 6) for value in view.scores],
        "verified_mask": [int(value) for value in view.verified_mask],
        "verified_count": int(view.verified_count),
        "chosen": view.chosen,
        "chosen_verified": bool(view.chosen_verified),
        "chosen_score": (None if view.chosen_score is None
                         else round(float(view.chosen_score), 6)),
        "teacher_duration": view.chosen_duration,
        "bomb": int(view.bomb),
        "margin": (None if view.margin != view.margin
                   else round(float(view.margin), 6)),
        "teacher_death_frame": view.chosen_death_frame,
        # -- replay provenance ------------------------------------------------
        "hash_pre": hash_pre,
        "hash_post": hash_post,
        "events": list(events.get("names") or []),
        "frame_event_flags": (None if events.get("frame_event_flags") is None
                              else int(events["frame_event_flags"])),
        "bombs_left": None if bombs_left is None else float(bombs_left),
        "deaths": None if deaths is None else float(deaths),
        "timing_ms": {key: round(float(value), 3)
                      for key, value in (timing_ms or {}).items()},
        "committed_tape": [int(value) for value in committed_tape],
        "committed_frames": ([previous_commit_frame(boundary)]
                             if committed_tape else []),
        "teacher": dict(teacher),
        "corpus": {
            "version": "v420-corpus-2f/1",
            "key": shard_key,
            "source_row": boundary.block_index,
            "source_decision_frame": boundary.block_index * LEGACY_FRAMES_PER_DECISION,
            "slot_in_block_frames": boundary.slot_in_block,
            "legacy_label": dict(corpus_label or {}),
        },
    }


def check_label_record(payload: Mapping[str, Any]) -> dict[str, str]:
    """Run every per-slot check on one label record; return ``{check: error}``.

    The single implementation used while writing (a non-empty result aborts the
    shard) and by :func:`self_check_labels` (where it is counted), so the file
    cannot be written under one rule and audited under another.
    """

    errors: dict[str, str] = {}

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except (ReslotError, C.ContractError) as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    def expect(condition: Any, message: str) -> None:
        if not condition:
            raise ReslotError(message)

    decision_frame = payload.get("decision_frame")
    start, stop = payload.get("commit_frames") or (None, None)

    run("decision_frame", lambda: expect(
        isinstance(decision_frame, int) and not isinstance(decision_frame, bool)
        and decision_frame >= 0 and decision_frame % C.DECISION_FRAMES == 0,
        f"decision_frame {decision_frame!r} is not a two-frame slot boundary"))
    run("commit_frames", lambda: expect(
        (start, stop) == C.decision_span(decision_frame),
        f"commit_frames {(start, stop)} != {C.decision_span(decision_frame)}"))
    run("duration", lambda: expect(
        payload.get("duration") == C.DECISION_FRAMES
        and payload.get("duration_frames") == C.DECISION_FRAMES,
        f"duration {payload.get('duration')!r} / duration_frames "
        f"{payload.get('duration_frames')!r} != {C.DECISION_FRAMES}"))
    run("slot_id", lambda: expect(
        payload.get("slot_id") == slot_id_for(decision_frame)
        and payload.get("emitted") == is_emitted(decision_frame)
        and payload.get("cold_start") == (not is_emitted(decision_frame)),
        f"slot_id {payload.get('slot_id')!r} / emitted "
        f"{payload.get('emitted')!r} disagree with decision frame "
        f"{decision_frame!r}"))

    def scores() -> None:
        values = payload.get("scores")
        expect(isinstance(values, list) and len(values) == C.N_MOVE_FOCUS,
               f"scores must be {C.N_MOVE_FOCUS} numbers, got "
               f"{None if values is None else len(values)}")
        for index, value in enumerate(values):
            expect(isinstance(value, (int, float)) and not isinstance(value, bool),
                   f"scores[{index}] is not a number: {value!r}")
            expect(np.isfinite(float(value)), f"scores[{index}] is not finite: {value!r}")

    run("scores_length", scores)
    run("scores_finite", scores)

    def mask_check() -> None:
        values = payload.get("verified_mask")
        expect(isinstance(values, list) and len(values) == C.N_MOVE_FOCUS,
               f"verified_mask must be {C.N_MOVE_FOCUS} flags, got "
               f"{None if values is None else len(values)}")
        for index, value in enumerate(values):
            expect(value in (0, 1, False, True),
                   f"verified_mask[{index}] is not a 0/1 flag: {value!r}")

    run("verified_mask", mask_check)
    run("verified_count", lambda: expect(
        payload.get("verified_count") == sum(1 for value in
                                            (payload.get("verified_mask") or ())
                                            if value),
        f"verified_count {payload.get('verified_count')!r} != the mask's "
        f"{sum(1 for value in (payload.get('verified_mask') or ()) if value)}"))

    def argmax() -> None:
        flags = payload.get("verified_mask") or ()
        scores_value = payload.get("scores") or ()
        verified = [index for index, flag in enumerate(flags) if flag]
        if not verified:
            return
        chosen = payload.get("chosen")
        expect(chosen is not None,
               "a slot with a verified candidate must have a chosen action")
        expect(isinstance(chosen, int) and not isinstance(chosen, bool),
               f"chosen {chosen!r} is not an int")
        expect(0 <= int(chosen) < len(flags),
               f"chosen {chosen!r} outside [0, {len(flags)})")
        expect(0 <= int(chosen) < len(scores_value),
               f"chosen {chosen!r} outside the {len(scores_value)}-entry score vector")
        expect(bool(flags[int(chosen)]),
               f"chosen {chosen} is not one of the verified candidates {verified}")
        scores = [float(value) for value in scores_value]
        best = max(scores[index] for index in verified)
        expect(scores[int(chosen)] >= best - 1e-9,
               f"scores[chosen={chosen}] = {scores[int(chosen)]} is below the best "
               f"verified score {best}")

    run("verified_argmax", argmax)
    run("chosen_range", lambda: expect(
        payload.get("chosen") is None
        or (isinstance(payload.get("chosen"), int)
            and not isinstance(payload.get("chosen"), bool)
            and 0 <= int(payload["chosen"]) < C.N_MOVE_FOCUS),
        f"chosen {payload.get('chosen')!r} outside [0, {C.N_MOVE_FOCUS})"))
    run("bomb", lambda: expect(
        payload.get("bomb") in (0, 1),
        f"bomb {payload.get('bomb')!r} is not a binary channel"))
    run("margin", lambda: expect(
        payload.get("margin") is None
        or (isinstance(payload.get("margin"), (int, float))
            and not isinstance(payload.get("margin"), bool)
            and np.isfinite(float(payload["margin"]))),
        f"margin {payload.get('margin')!r} is neither a finite number nor null"))

    executed = payload.get("executed") or {}

    def executed_mask() -> None:
        expect(C.cand_to_mask(executed.get("cand"), executed.get("bomb", 0))
               == executed.get("mask"),
               f"executed mask {executed.get('mask')!r} != cand_to_mask("
               f"{executed.get('cand')!r}, {executed.get('bomb', 0)!r})")
        expect(executed.get("source") == "step_frames",
               f"executed.source {executed.get('source')!r} is not 'step_frames'; the "
               f"submitted masks must come from the corpus, not from the teacher")

    run("executed_mask", executed_mask)
    run("executed_matches_corpus", lambda: expect(
        (payload.get("corpus") or {}).get("legacy_label", {}).get("mask")
        in (None, executed.get("mask")),
        f"executed mask {executed.get('mask')!r} != the corpus row's "
        f"{(payload.get('corpus') or {}).get('legacy_label', {}).get('mask')!r}"))
    run("teacher_profile", lambda: expect(
        (payload.get("teacher") or {}).get("replan_decisions") == 1
        and (payload.get("teacher") or {}).get("decision_frames") == C.DECISION_FRAMES,
        "the record does not carry a two-frame teacher profile"))
    return errors


# ---------------------------------------------------------------------------
# engine / data-dir plumbing
# ---------------------------------------------------------------------------
def copy_env_data_dir(src_dir: str | Path, dst_dir: str | Path) -> dict[str, Any]:
    """Copy a shard's engine data directory into a private working copy.

    ``score.dat`` / ``th08.cfg`` are copied (the engine writes them); the two
    large ``.dat`` files stay symlinks to the read-only game data.  The source
    tree is never opened for writing - ``/root/v400-data/**`` and ``.tmp_v410_*``
    are read-only history.
    """

    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise ReslotError(f"engine data directory does not exist: {src}")
    if dst.exists():
        shutil.rmtree(dst)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, symlinks=True)
    files: list[dict[str, Any]] = []
    for entry in sorted(dst.iterdir()):
        if entry.is_symlink():
            info: dict[str, Any] = {"name": entry.name, "kind": "symlink",
                                    "target": os.readlink(entry)}
        elif entry.is_dir():
            info = {"name": entry.name, "kind": "dir"}
        elif entry.is_file():
            info = {"name": entry.name, "kind": "copy"}
            info.update({key: value for key, value in sha256_file(entry).items()
                         if key in ("sha256", "size")})
        else:  # pragma: no cover - exotic entry in the game data directory
            info = {"name": entry.name, "kind": "other"}
        files.append(info)
    return {"source": str(src), "copy": str(dst), "files": files, "copied": True}


def _default_data_dir_factory(src_dir: Path | None, dst_dir: Path) -> Mapping[str, Any]:
    if src_dir is None:
        raise ReslotError(
            "no source_env_root configured: the reslot must run the teacher against "
            "a private copy of a shard's env/ directory")
    return copy_env_data_dir(src_dir, dst_dir)


def _default_engine_factory(config: ReslotConfig, info: "ShardInfo") -> Any:
    """Start a real shadow teacher process (no GL, no pixels)."""

    engine = TeacherEngine(config.engine, info.data_dir, role=config.role)
    engine.start()
    engine.hello()
    return engine


# ---------------------------------------------------------------------------
# shard info
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class ShardInfo:
    seed: int
    shard_key: str
    shard_dir: Path
    meta: Mapping[str, Any]
    rows: tuple[Mapping[str, Any], ...]
    blocks: tuple[BlockActions, ...]
    boundaries: tuple[SlotBoundary, ...]
    data_dir: Path
    source_env_dir: Path | None

    @property
    def decisions(self) -> int:
        return len(self.rows)

    @property
    def frames(self) -> int:
        return self.decisions * LEGACY_FRAMES_PER_DECISION

    @property
    def slots(self) -> int:
        return len(self.boundaries)


def load_shard(config: ReslotConfig, seed: int) -> ShardInfo:
    shard_dir = config.shard_dir(seed)
    if not shard_dir.is_dir():
        raise ReslotError(f"legacy shard does not exist: {shard_dir}")
    meta = read_shard_json(shard_dir)
    declared_seed = meta.get("seed")
    if declared_seed is not None and int(declared_seed) != int(seed):
        raise ReslotError(
            f"{shard_dir}/shard.json records seed {declared_seed}, the directory name "
            f"says {seed}")
    if int(meta.get("frames_per_decision") or 0) != LEGACY_FRAMES_PER_DECISION:
        raise ReslotError(
            f"{shard_dir}: frames_per_decision {meta.get('frames_per_decision')!r} is "
            f"not {LEGACY_FRAMES_PER_DECISION}")
    rows = read_labels(shard_dir / "labels.jsonl")
    if config.decisions is not None:
        rows = rows[: config.decisions]
    blocks = tuple(decode_block(row, index) for index, row in enumerate(rows))
    # The corpus must be one unbroken hash chain: the replay checks ``hash_post``
    # per block, and ``hash_pre`` per block start is only redundant if the chain
    # holds inside the file itself.
    for previous, current in zip(blocks, blocks[1:]):
        if previous.hash_post != current.hash_pre:
            raise ReslotError(
                f"seed {seed}: the corpus hash chain breaks between blocks "
                f"{previous.block_index} and {current.block_index}: "
                f"{previous.hash_post} != {current.hash_pre}")
    shard_key = str(meta.get("shard") or shard_dir.name)
    source_env = (Path(config.source_env_root) / shard_key / "env"
                  if config.source_env_root else None)
    return ShardInfo(
        seed=int(seed),
        shard_key=shard_key,
        shard_dir=shard_dir,
        meta=meta,
        rows=tuple(rows),
        blocks=blocks,
        boundaries=slot_boundaries(blocks),
        data_dir=config.data_dir(shard_key),
        source_env_dir=source_env,
    )


# ---------------------------------------------------------------------------
# self-check
# ---------------------------------------------------------------------------
def self_check_labels(path: str | Path, *, max_samples: int = 3) -> dict[str, Any]:
    """Re-read a written label file and audit every record plus its ordering."""

    resolved = Path(path)
    if not resolved.is_file():
        raise ReslotError(f"{resolved} does not exist")
    counts: Counter[str] = Counter()
    checked: Counter[str] = Counter()
    samples: dict[str, list[dict[str, Any]]] = {}
    rows = 0
    emitted = 0
    cold_start = 0
    previous_frame: int | None = None
    strides: Counter[int] = Counter()
    seeds: set[int] = set()
    verified_total = 0
    verified_slots = 0
    score_rows = 0
    order_errors = 0

    def note(name: str, detail: Mapping[str, Any]) -> None:
        counts[name] += 1
        bucket = samples.setdefault(name, [])
        if len(bucket) < max_samples:
            bucket.append(dict(detail))

    with resolved.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            index = rows
            for name, error in check_label_record(payload).items():
                note(name, {"row": index, "error": error})
            for name in CHECK_NAMES:
                checked[name] += 1
            frame = payload.get("decision_frame")
            if previous_frame is not None:
                strides[frame - previous_frame] += 1
                if frame <= previous_frame:
                    note("decision_frame_order", {"row": index,
                                                  "decision_frame": frame,
                                                  "previous": previous_frame})
                    order_errors += 1
            previous_frame = frame
            if payload.get("emitted"):
                emitted += 1
                if payload.get("slot_id") != index - cold_start:
                    note("slot_id_order", {"row": index,
                                           "slot_id": payload.get("slot_id")})
                    order_errors += 1
            else:
                cold_start += 1
            seeds.add(int(payload.get("episode_seed", -1)))
            scores = payload.get("scores") or []
            if len(scores) == C.N_MOVE_FOCUS:
                score_rows += 1
            count = int(payload.get("verified_count") or 0)
            verified_total += count
            if count:
                verified_slots += 1
            rows += 1

    if len(strides) > 1 or set(strides) - {C.DECISION_FRAMES}:
        note("decision_frame_stride", {"histogram": {str(key): value
                                                     for key, value in strides.items()}})
    if len(seeds) > 1:
        note("episode_seed", {"seeds": sorted(seeds)})
    if order_errors:
        note("slot_order", {"errors": order_errors})

    violations = int(sum(counts.values()))
    return {
        "schema": SCHEMA + "/self-check",
        "path": str(resolved),
        "rows": rows,
        "slots": rows,
        "slots_emitted": emitted,
        "slots_cold_start": cold_start,
        "slots_with_scores": score_rows,
        "slots_with_verified": verified_slots,
        "verified_flags_total": verified_total,
        "checks": {name: {"checked": int(checked.get(name, 0)),
                          "violations": int(counts.get(name, 0)),
                          "samples": samples.get(name, [])}
                   for name in sorted(set(CHECK_NAMES) | set(counts))},
        "violations": {name: int(count) for name, count in sorted(counts.items())},
        "violations_total": violations,
        "passed": violations == 0,
    }


# ---------------------------------------------------------------------------
# reports
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class ShardReport:
    seed: int
    shard_key: str
    shard_dir: str
    slot_dir: str
    decisions: int
    frames: int
    slots_expected: int
    slots_queried: int
    slots_written: int
    slots_emitted: int
    slots_cold_start: int
    slots_with_scores: int
    slots_with_verified: int
    verified_flags_total: int
    verified_coverage: float
    verified_slot_coverage: float
    hash_pre_checks: int
    hash_post_checks: int
    hash_frame_checks: int
    hash_mismatches: int
    hash_first_mismatch: str | None
    reset_hash_matches: bool
    teacher_queries: int
    teacher_internal_frames: int
    engine_frames_advanced: int
    engine: Mapping[str, Any]
    profile: Mapping[str, Any]
    data_dir: Mapping[str, Any]
    source_identity: Mapping[str, Any]
    self_check: Mapping[str, Any]
    wall_s: float
    queries_per_second: float
    ms_per_query: float
    exit_code: int
    limits: list[str] = dataclasses.field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/shard",
            "seed": self.seed,
            "shard_key": self.shard_key,
            "shard_dir": self.shard_dir,
            "slot_dir": self.slot_dir,
            "label_file": str(Path(self.slot_dir) / SLOT_FILE),
            "decisions": self.decisions,
            "frames": self.frames,
            "counts": {
                "slots_expected": self.slots_expected,
                "slots_queried": self.slots_queried,
                "slots_written": self.slots_written,
                "slots_emitted": self.slots_emitted,
                "slots_cold_start": self.slots_cold_start,
                "slots_with_scores": self.slots_with_scores,
                "slots_with_verified": self.slots_with_verified,
                "verified_flags_total": self.verified_flags_total,
                "verified_coverage": round(self.verified_coverage, 6),
                "verified_slot_coverage": round(self.verified_slot_coverage, 6),
            },
            "hash": {
                "reset_hash_matches_first_pre": bool(self.reset_hash_matches),
                "hash_pre_checks": self.hash_pre_checks,
                "hash_post_checks": self.hash_post_checks,
                "frame_hashes_observed": self.hash_frame_checks,
                "mismatches": self.hash_mismatches,
                "first_mismatch": self.hash_first_mismatch,
            },
            "teacher": {
                "queries": self.teacher_queries,
                "internal_frames": self.teacher_internal_frames,
                "engine_frames_advanced": self.engine_frames_advanced,
                "profile": dict(self.profile),
            },
            "engine": dict(self.engine),
            "data_dir": dict(self.data_dir),
            "source_identity": dict(self.source_identity),
            "self_check": dict(self.self_check),
            "wall_s": round(self.wall_s, 3),
            "ms_per_query": round(self.ms_per_query, 3),
            "queries_per_second": round(self.queries_per_second, 3),
            "exit_code": int(self.exit_code),
            "limits": list(self.limits),
        }


@dataclasses.dataclass
class ReslotReport:
    config: dict[str, Any]
    shards: list[ShardReport]
    contract: dict[str, Any]
    profile: dict[str, Any]
    wall_s: float
    totals: dict[str, Any]
    limits: list[str] = dataclasses.field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/report",
            "config": self.config,
            "contract": self.contract,
            "profile": self.profile,
            "wall_s": round(self.wall_s, 3),
            "totals": self.totals,
            "shards": [shard.as_json() for shard in self.shards],
            "limits": self.limits,
        }


def _totals(reports: Sequence[ShardReport]) -> dict[str, Any]:
    def total(name: str) -> int:
        return int(sum(getattr(report, name) for report in reports))

    slots_expected = total("slots_expected")
    queries = total("teacher_queries")
    return {
        "shards": len(reports),
        "seeds": [report.seed for report in reports],
        "decisions": total("decisions"),
        "frames": total("frames"),
        "slots_expected": slots_expected,
        "slots_queried": total("slots_queried"),
        "slots_written": total("slots_written"),
        "slots_emitted": total("slots_emitted"),
        "slots_cold_start": total("slots_cold_start"),
        "slots_with_scores": total("slots_with_scores"),
        "slots_with_verified": total("slots_with_verified"),
        "verified_flags_total": total("verified_flags_total"),
        "verified_coverage": round(total("verified_flags_total")
                                   / (slots_expected * C.N_MOVE_FOCUS), 6)
        if slots_expected else 0.0,
        "verified_slot_coverage": round(total("slots_with_verified") / slots_expected, 6)
        if slots_expected else 0.0,
        "hash_pre_checks": total("hash_pre_checks"),
        "hash_post_checks": total("hash_post_checks"),
        "hash_frame_checks": total("hash_frame_checks"),
        "hash_mismatches": total("hash_mismatches"),
        "reset_hash_matches": all(report.reset_hash_matches for report in reports),
        "teacher_queries": queries,
        "teacher_internal_frames": total("teacher_internal_frames"),
        "engine_frames_advanced": total("engine_frames_advanced"),
        "self_check_violations": int(sum(report.self_check.get("violations_total", 0)
                                         for report in reports)),
        "self_check_passed": all(report.self_check.get("passed") is True
                                 for report in reports),
        "wall_s": round(sum(report.wall_s for report in reports), 3),
    }


LIMITS = [
    "the labels are NEW two-frame-beat queries (replan_decisions=1), not a shift or "
    "an interpolation of the legacy four-frame label; scores are not comparable "
    "value by value with a legacy row's scores",
    "the committed masks of this run always come from the corpus's step_frames; the "
    "teacher's chosen action is recorded and never executed (replay + requery, not "
    "re-drive)",
    "verified coverage is bounded by verify_k=1: at most one of the 18 candidates "
    "per slot can carry an engine verdict, so 17 scores carry the -5.0 "
    "unverified discount",
    "the eight cold-start boundaries (frames 0..14) are queried for completeness "
    "(2 * decisions labels) but are not training samples: their observation or "
    "history window would start before frame 0",
]


# ---------------------------------------------------------------------------
# main loop
# ---------------------------------------------------------------------------
def reslot_legacy_shard(
    config: ReslotConfig, *,
    engine_factory: Callable[[ReslotConfig, ShardInfo], Any] | None = None,
    decide_fn: DecideFn | None = None,
    data_dir_factory: Callable[[Path | None, Path], Mapping[str, Any]] | None = None,
) -> ReslotReport:
    """Write the two-frame teacher labels of every configured seed.

    The engine and the teacher are injectable so the slot arithmetic, the
    fail-closed HASH rule and the "masks come from ``step_frames``" rule are
    unit-testable without an engine (``tests/test_v420_reslot.py``).
    """

    config.validate()
    started = time.perf_counter()
    factory = engine_factory or _default_engine_factory
    decide_call = decide_fn or teacher_decide
    prepare = data_dir_factory or _default_data_dir_factory
    cfg = teacher_config(config)
    profile = profile_snapshot(cfg)
    reports = [
        _reslot_one(config, seed, cfg, profile, factory, decide_call, prepare)
        for seed in config.seeds
    ]
    return ReslotReport(
        config=config.as_json(),
        shards=reports,
        contract={**C.contract_constants(),
                  "first_decision_frame": FIRST_DECISION_FRAME,
                  "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
                  "history_span_frames": C.HISTORY_SPAN_FRAMES,
                  "label_file": SLOT_FILE,
                  "slot_id_rule": "slot_id = (decision_frame - "
                                  f"{FIRST_DECISION_FRAME}) // {C.DECISION_FRAMES}",
                  "profile": TEACHER_PROFILE,
                  "replan_decisions": TEACHER_REPLAN_DECISIONS},
        profile=profile,
        wall_s=time.perf_counter() - started,
        totals=_totals(reports),
        limits=list(LIMITS),
    )


def _reslot_one(config: ReslotConfig, seed: int, cfg: TeacherConfig,
                profile: Mapping[str, Any],
                engine_factory: Callable[[ReslotConfig, ShardInfo], Any],
                decide_call: DecideFn,
                data_dir_factory: Callable[[Path | None, Path], Mapping[str, Any]],
                ) -> ShardReport:
    started = time.perf_counter()
    info = load_shard(config, seed)
    final_dir = config.slot_dir(info.shard_key)
    check_output_path(final_dir, config.v420_data)
    tmp_path = final_dir.with_name(f"{SLOT_FILE}.tmp-{os.getpid()}")
    check_output_path(tmp_path, config.v420_data)
    tmp_meta = final_dir.with_name(f"{META_FILE}.tmp-{os.getpid()}")
    check_output_path(tmp_meta, config.v420_data)
    final_dir.mkdir(parents=True, exist_ok=True)
    for stale in (tmp_path, tmp_meta):
        if stale.exists():
            stale.unlink()

    data_manifest = dict(data_dir_factory(info.source_env_dir, info.data_dir))
    source_before = (sha256_file(info.source_env_dir / "score.dat")
                     if info.source_env_dir is not None else {})

    hash_pre_checks = 0
    hash_post_checks = 0
    hash_frame_checks = 0
    mismatches = 0
    first_mismatch: str | None = None
    reset_ok = False
    engine_frames = 0
    queries = 0
    verified_total = 0
    verified_slots = 0
    score_rows = 0
    written = 0
    emitted = 0
    cold_start = 0
    exit_code = -1
    last_hash: str | None = None
    boundaries = info.boundaries
    gate = check_engine_binary(config.engine, expected=None)
    recorded_engine_sha = str((info.meta.get("engine_shadow") or {}).get("sha256") or "")
    if recorded_engine_sha and gate.get("sha256") != recorded_engine_sha:
        raise ReslotError(
            f"seed {seed}: the engine binary is sha256 {gate.get('sha256')}, but "
            f"shard.json recorded engine_shadow.sha256 {recorded_engine_sha}; the "
            f"replay would not be the recorded build")
    gate["role"] = config.role
    gate["recorded_sha256"] = recorded_engine_sha or None

    engine = None
    try:
        engine = engine_factory(config, info)
        reset = engine.reset(stage=int(info.meta.get("stage", 0)),
                             difficulty=int(info.meta.get("difficulty", 1)),
                             team=int(info.meta.get("team", 0)),
                             seed=int(seed))
        if isinstance(reset, Mapping) and reset.get("ready") not in (None, "1", 1, True):
            raise ReslotError(f"seed {seed}: RESET did not reach a playable state: "
                              f"{dict(reset)}")
        start_frame = int(engine.frame())
        if start_frame != 0:
            raise ReslotError(
                f"seed {seed}: the engine sits on frame {start_frame} after RESET, "
                f"not 0; the corpus starts at frame 0")
        reset_hash = str(engine.hash()).strip().lower()
        expected_pre = info.blocks[0].hash_pre
        reset_ok = reset_hash == expected_pre
        if not reset_ok:
            raise ReslotError(
                f"seed {seed}: RESET hash {reset_hash!r} != the first row's hash_pre "
                f"{expected_pre!r}; the replay is not the recorded trajectory, so no "
                f"label may be written")
        last_hash = reset_hash
        # The probe order is load-bearing: ``record_child_tape`` calls
        # ``probe_child_hazards`` itself, and that probe PARKs the shadow, which
        # releases the template ``decide`` just took ('ERR spawn-template').
        capabilities = engine.probe_capabilities()
        child_hazards = engine.probe_child_hazards()
        if not child_hazards.get("available"):
            raise ReslotError(
                f"seed {seed}: the engine cannot serve CHILD <h> HAZARDS "
                f"({child_hazards.get('reason')!r}); refusing to record on the main "
                f"process")

        with tmp_path.open("w", encoding="utf-8") as handle:
            for boundary in boundaries:
                decision_frame = boundary.decision_frame
                frame_now = int(engine.frame())
                if frame_now != decision_frame:
                    raise ReslotError(
                        f"seed {seed} decision frame {decision_frame}: the engine is on "
                        f"frame {frame_now}; the replay and the slot grid disagree")
                if boundary.slot_in_block == 0:
                    hash_now = str(engine.hash()).strip().lower()
                    hash_pre_checks += 1
                    if hash_now != info.blocks[boundary.block_index].hash_pre:
                        mismatches += 1
                        first_mismatch = first_mismatch or (
                            f"seed {seed} block {boundary.block_index} hash_pre "
                            f"{hash_now} != {info.blocks[boundary.block_index].hash_pre}")
                        raise ReslotError(
                            f"seed {seed} decision frame {decision_frame}: hash_pre "
                            f"{hash_now} != recorded "
                            f"{info.blocks[boundary.block_index].hash_pre}; the replay "
                            f"diverged, so the labels are abandoned instead of being "
                            f"written from a different trajectory")
                    last_hash = hash_now
                committed = committed_for(boundary, config.committed_mode)
                decision = decide_call(
                    engine,
                    cfg,
                    committed=committed,
                    frame=decision_frame,
                    stage=int(info.meta.get("stage", 0)),
                    difficulty=int(info.meta.get("difficulty", 1)),
                    record_source="child",
                    shoot_release=False,
                )
                queries += 1
                if int(engine.frame()) != decision_frame:
                    raise ReslotError(
                        f"seed {seed} decision frame {decision_frame}: the query moved "
                        f"the shadow to frame {int(engine.frame())}; recording must not "
                        f"advance the authoritative process")
                view = decision_view(decision)
                if len(view.scores) == C.N_MOVE_FOCUS:
                    score_rows += 1
                verified_total += int(view.verified_count)
                if view.verified_count:
                    verified_slots += 1
                timing = getattr(decision, "timing_ms", None)
                events = getattr(decision, "events_frame", None)
                row = info.rows[boundary.block_index]
                corpus_label = {
                    "cand": boundary.executed_cand,
                    "bomb": boundary.executed_bomb,
                    "mask": boundary.executed_mask,
                    "first_action": row.get("chosen_plan", {}).get("first_action")
                    if isinstance(row.get("chosen_plan"), Mapping) else None,
                    "scores_present": isinstance(row.get("scores"), list),
                    "decision_frame_of_row": row.get("decision_frame"),
                }
                payload = build_slot_record(
                    boundary=boundary,
                    view=view,
                    seed=seed,
                    shard_key=info.shard_key,
                    teacher={"mode": cfg.mode, "horizon": cfg.horizon,
                             "decision_frames": cfg.decision_frames,
                             "beam": cfg.beam, "verify_k": cfg.verify_k,
                             "replan_decisions": cfg.replan_decisions,
                             "shoot_pulse_period": cfg.shoot_pulse_period,
                             "internal_frames": int(cfg.horizon) * (1 + int(cfg.verify_k)),
                             "profile_sha256": profile.get("sha256")},
                    hash_pre=last_hash or "",
                    hash_post=None,
                    events=events if isinstance(events, Mapping) else None,
                    bombs_left=getattr(decision, "bombs", None),
                    deaths=None,
                    timing_ms=timing if isinstance(timing, Mapping) else None,
                    committed_tape=committed,
                    corpus_label=corpus_label,
                )
                errors = check_label_record(payload)
                if errors:
                    raise ReslotError(
                        f"seed {seed} decision frame {decision_frame}: the label record "
                        f"violates the contract before writing: {errors}")
                # The two frames of the slot, one STEP each, with the corpus mask.
                for offset, mask in enumerate(boundary.masks):
                    frame = decision_frame + offset
                    reply = engine.step(int(mask), 1)
                    if isinstance(reply, Mapping):
                        advanced = int(reply.get("advanced", 1))
                        if advanced != 1:
                            raise ReslotError(
                                f"seed {seed} frame {frame}: STEP advanced {advanced} "
                                f"of 1 frame")
                        reported = reply.get("frame")
                        if reported is not None and int(reported) != frame + 1:
                            raise ReslotError(
                                f"seed {seed} frame {frame}: the engine reports frame "
                                f"{reported} after a single-frame step")
                        observed = str(reply.get("hash", "")).strip().lower()
                        if _is_hash(observed):
                            last_hash = observed
                        if reply.get("exit") == "1" or reply.get("game_over") == "1":
                            raise ReslotError(
                                f"seed {seed} frame {frame}: the engine left the stage "
                                f"(exit={reply.get('exit')} "
                                f"game_over={reply.get('game_over')})")
                    engine_frames += 1
                    hash_frame_checks += 1
                if not _is_hash(last_hash or ""):
                    raise ReslotError(
                        f"seed {seed} decision frame {decision_frame}: no 16-hex state "
                        f"hash was observed for the slot's last frame")
                payload["hash_post"] = last_hash
                if boundary.slot_in_block != 0:
                    # Second slot of the block: the block ends here, so this is the
                    # frame whose hash the corpus recorded as ``hash_post``.
                    hash_post_checks += 1
                    expected_post = info.blocks[boundary.block_index].hash_post
                    if last_hash != expected_post:
                        mismatches += 1
                        first_mismatch = first_mismatch or (
                            f"seed {seed} block {boundary.block_index} hash_post "
                            f"{last_hash} != {expected_post}")
                        raise ReslotError(
                            f"seed {seed} decision frame {decision_frame} (block "
                            f"{boundary.block_index} ends): hash_post {last_hash} != "
                            f"recorded {expected_post}; the replay diverged, so the "
                            f"labels are abandoned")
                handle.write(json.dumps(payload, ensure_ascii=False,
                                        separators=(",", ":")) + "\n")
                written += 1
                if boundary.emitted:
                    emitted += 1
                else:
                    cold_start += 1
        if written != len(boundaries):
            raise ReslotError(
                f"seed {seed}: wrote {written} of {len(boundaries)} slots")
    except BaseException:
        for stale in (tmp_path, tmp_meta):
            if stale.exists():
                stale.unlink()
        raise
    finally:
        if engine is not None:
            close = getattr(engine, "close", None)
            if callable(close):
                try:
                    code = close()
                    exit_code = -1 if code is None else int(code)
                except Exception:  # pragma: no cover - a dead pipe is not a result
                    exit_code = -1

    wall_s = time.perf_counter() - started
    source_after = (sha256_file(info.source_env_dir / "score.dat")
                    if info.source_env_dir is not None else {})

    self_check = self_check_labels(tmp_path)
    if not self_check.get("passed"):
        tmp_path.unlink()
        raise ReslotError(
            f"seed {seed}: the written label file fails its own self-check: "
            f"{self_check.get('violations')}")

    sha = sha256_file(tmp_path)
    expected_slots = info.decisions * (LEGACY_FRAMES_PER_DECISION // C.DECISION_FRAMES)
    source_identity = {
        "repo_root": config.repo_root,
        "git_head": git_head(config.repo_root),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "hostname": socket.gethostname(),
        "modules": {
            name: sha256_file(Path(config.repo_root) / name).get("sha256")
            for name in (
                "touhou_rl/v420/reslot.py",
                "touhou_rl/v420/contracts.py",
                "touhou_rl/v400/teacher/decide.py",
                "touhou_rl/v400/teacher/config.py",
                "touhou_rl/v400/teacher/engine.py",
                "touhou_rl/v400/teacher/child_record.py",
                "touhou_rl/v400/teacher/hazard_tape.py",
                "touhou_rl/v400/teacher/search.py",
                "touhou_rl/v400/teacher/verify.py",
                "touhou_rl/v400/gym/actions.py",
            )
        },
        "engine_binary": {key: gate.get(key) for key in
                          ("path", "sha256", "expected", "match", "role",
                           "recorded_sha256")},
        "source_score_dat_before": dict(source_before),
        "source_score_dat_after": dict(source_after),
        "source_score_dat_unchanged": (not source_before or not source_after
                                       or source_before.get("sha256")
                                       == source_after.get("sha256")),
    }
    report = ShardReport(
        seed=int(seed),
        shard_key=info.shard_key,
        shard_dir=str(info.shard_dir),
        slot_dir=str(final_dir),
        decisions=info.decisions,
        frames=info.frames,
        slots_expected=expected_slots,
        slots_queried=queries,
        slots_written=written,
        slots_emitted=emitted,
        slots_cold_start=cold_start,
        slots_with_scores=score_rows,
        slots_with_verified=verified_slots,
        verified_flags_total=verified_total,
        verified_coverage=(verified_total / (expected_slots * C.N_MOVE_FOCUS)
                           if expected_slots else 0.0),
        verified_slot_coverage=(verified_slots / expected_slots
                                if expected_slots else 0.0),
        hash_pre_checks=hash_pre_checks,
        hash_post_checks=hash_post_checks,
        hash_frame_checks=hash_frame_checks,
        hash_mismatches=mismatches,
        hash_first_mismatch=first_mismatch,
        reset_hash_matches=reset_ok,
        teacher_queries=queries,
        teacher_internal_frames=int(cfg.horizon) * (1 + int(cfg.verify_k)) * queries,
        engine_frames_advanced=engine_frames,
        engine=dict(gate),
        profile=dict(profile),
        data_dir=dict(data_manifest),
        source_identity=source_identity,
        self_check=self_check,
        wall_s=wall_s,
        ms_per_query=(wall_s * 1000.0 / queries) if queries else 0.0,
        queries_per_second=(queries / wall_s) if wall_s > 0 else 0.0,
        exit_code=exit_code,
        limits=list(LIMITS),
    )
    meta = _meta_payload(config=config, info=info, report=report, sha=sha,
                         capabilities=capabilities, child_hazards=child_hazards,
                         profile=profile, cfg=cfg)
    tmp_meta.write_text(json.dumps(meta, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    os.replace(tmp_path, final_dir / SLOT_FILE)
    os.replace(tmp_meta, final_dir / META_FILE)
    if not config.keep_data and info.data_dir.exists():
        shutil.rmtree(info.data_dir, ignore_errors=True)
    return report


def _meta_payload(*, config: ReslotConfig, info: ShardInfo, report: ShardReport,
                  sha: Mapping[str, Any], capabilities: Mapping[str, Any],
                  child_hazards: Mapping[str, Any], profile: Mapping[str, Any],
                  cfg: TeacherConfig) -> dict[str, Any]:
    return {
        "schema": SCHEMA + "/meta",
        "contract": {
            **C.contract_constants(),
            "schema": SCHEMA,
            "first_decision_frame": FIRST_DECISION_FRAME,
            "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
            "history_span_frames": C.HISTORY_SPAN_FRAMES,
            "slot_id_rule": "slot_id = (decision_frame - "
                            f"{FIRST_DECISION_FRAME}) // {C.DECISION_FRAMES}",
            "label_file": SLOT_FILE,
            "checks": list(CHECK_NAMES),
        },
        "teacher": {
            "profile": dict(profile),
            "mode": cfg.mode,
            "replan_decisions": cfg.replan_decisions,
            "decision_frames": cfg.decision_frames,
            "horizon": cfg.horizon,
            "beam": cfg.beam,
            "verify_k": cfg.verify_k,
            "durations": list(cfg.durations),
            "shoot_pulse_period": cfg.shoot_pulse_period,
            "shoot_pulse_frames": int(cfg.shoot_pulse_period) * int(cfg.decision_frames),
            "internal_frames_per_query": int(cfg.horizon) * (1 + int(cfg.verify_k)),
            "internal_frames_formula": TEACHER_INTERNAL_FRAMES_FORMULA,
            "queries": report.teacher_queries,
            "internal_frames": report.teacher_internal_frames,
            "engine_frames_advanced": report.engine_frames_advanced,
            "capabilities": dict(capabilities),
            "child_hazards": dict(child_hazards),
            "committed_mode": config.committed_mode,
        },
        "shard": {
            "key": info.shard_key,
            "dir": str(info.shard_dir),
            "seed": info.seed,
            "stage": info.meta.get("stage"),
            "difficulty": info.meta.get("difficulty"),
            "team": info.meta.get("team"),
            "legacy_mode": info.meta.get("mode"),
            "legacy_reset_command": info.meta.get("reset_command"),
            "decision_count": info.decisions,
            "frames_replayed": info.frames,
            "legacy_stop_reason": info.meta.get("stop_reason"),
            "legacy_stage_clear": info.meta.get("stage_clear"),
            "legacy_deaths_observed": info.meta.get("deaths_observed"),
            "labels_sha256": info.meta.get("labels", {}).get("sha256")
            if isinstance(info.meta.get("labels"), Mapping) else None,
        },
        "counts": {
            "slots_expected": report.slots_expected,
            "slots_queried": report.slots_queried,
            "slots_written": report.slots_written,
            "slots_emitted": report.slots_emitted,
            "slots_cold_start": report.slots_cold_start,
            "slots_with_scores": report.slots_with_scores,
            "slots_with_verified": report.slots_with_verified,
            "verified_flags_total": report.verified_flags_total,
            "verified_coverage": round(report.verified_coverage, 6),
            "verified_slot_coverage": round(report.verified_slot_coverage, 6),
        },
        "hash": {
            "reset_hash_matches_first_pre": bool(report.reset_hash_matches),
            "hash_pre_checks": report.hash_pre_checks,
            "hash_post_checks": report.hash_post_checks,
            "frame_hashes_observed": report.hash_frame_checks,
            "mismatches": report.hash_mismatches,
            "first_mismatch": report.hash_first_mismatch,
        },
        "engineering": {
            "role": config.role,
            "engine": dict(report.engine),
            "data_dir": dict(report.data_dir),
            "source_env_dir": str(info.source_env_dir) if info.source_env_dir else None,
            "source": dict(report.source_identity),
            "label_file": dict(sha),
            "meta_file": str(Path(report.slot_dir) / META_FILE),
            "module_config": config.as_json(),
        },
        "self_check": dict(report.self_check),
        "wall_s": round(report.wall_s, 3),
        "ms_per_query": round(report.ms_per_query, 3),
        "queries_per_second": round(report.queries_per_second, 3),
        "engine_exit_code": report.exit_code,
        "limits": list(LIMITS),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_seeds(text: str) -> tuple[int, ...]:
    seeds: list[int] = []
    for chunk in str(text).split(","):
        part = chunk.strip()
        if not part:
            continue
        if "-" in part[1:]:
            low, high = part.split("-", 1)
            seeds.extend(range(int(low), int(high) + 1))
        else:
            seeds.append(int(part))
    if not seeds:
        raise ReslotError("no seeds parsed")
    return tuple(seeds)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="v420-reslot",
        description="Per-two-frame teacher verification labels for a legacy "
                    "four-frame S1 shard (replay + requery, shadow role)")
    parser.add_argument("--repo-root", default="/mnt/d/WorkShop/Touhou_RL")
    parser.add_argument("--engine", default=None)
    parser.add_argument("--v420-data", default=None)
    parser.add_argument("--shard-root", default=None)
    parser.add_argument("--source-env-root", default="/root/v400-data/s1c")
    parser.add_argument("--seeds", default="10")
    parser.add_argument("--decisions", type=int, default=None)
    parser.add_argument("--run-id", default="T02d")
    parser.add_argument("--output-kind", default=OUTPUT_DIR_NAME)
    parser.add_argument("--profile", default=TEACHER_PROFILE)
    parser.add_argument("--shoot-pulse-period", type=int,
                        default=SHOOT_PULSE_PERIOD_2F)
    parser.add_argument("--committed-mode", default="previous_slot")
    parser.add_argument("--config-json", default=None)
    parser.add_argument("--drop-data", action="store_true")
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args(argv)

    if args.config_json:
        config = config_from_json(args.config_json)
    else:
        config = default_config(args.repo_root, seeds=_parse_seeds(args.seeds))
    overrides: dict[str, Any] = {}
    if args.engine:
        overrides["engine"] = args.engine
    if args.v420_data:
        overrides["v420_data"] = args.v420_data
    if args.shard_root:
        overrides["shard_root"] = args.shard_root
    if args.source_env_root:
        overrides["source_env_root"] = args.source_env_root
    if args.decisions is not None:
        overrides["decisions"] = int(args.decisions)
    overrides["run_id"] = args.run_id
    overrides["output_kind"] = args.output_kind
    overrides["profile"] = args.profile
    overrides["shoot_pulse_period"] = int(args.shoot_pulse_period)
    overrides["committed_mode"] = args.committed_mode
    if args.drop_data:
        overrides["keep_data"] = False
    if not args.config_json:
        overrides["seeds"] = _parse_seeds(args.seeds)
    config = dataclasses.replace(config, **overrides)

    report = reslot_legacy_shard(config)
    payload = report.as_json()
    text = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out_json:
        out = Path(args.out_json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text + "\n", encoding="utf-8")
    summary = {
        "totals": payload["totals"],
        "shards": [
            {key: shard[key] for key in (
                "seed", "shard_key", "decisions", "frames", "counts", "hash",
                "teacher", "wall_s", "ms_per_query", "queries_per_second",
                "slot_dir", "exit_code")}
            for shard in payload["shards"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if payload["totals"]["self_check_passed"] else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
