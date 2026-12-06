"""T02c: rebuild a legacy four-frame S1 shard as a two-frame slot corpus.

The v4.1.0 collector committed **four** logical frames per label row (two
``action-v420-2f`` decisions) but stored one observation block and one label per
row, so the row's second two-frame slot has an executed action and nothing else.
This module repairs that by **replaying the recorded masks and grabbing the
pixels frame by frame**:

* every frame of the row (``step_frames[0..3]``) is pushed through the real
  engine, byte-for-byte the mask the collector used;
* the pixels published by the engine after each frame are encoded with the
  *frozen* :func:`touhou_rl.v400.student.obs_spec_v3.encode_planes_v3`, so a
  slot's planes are the encoder's own output, not a copy of a neighbour's row;
* the two slots of a block (decision frames ``4i`` and ``4i + 2``) are emitted
  from those per-frame planes: a slot at decision frame ``d`` gets the stack
  ``d-4 .. d-1`` and the HUD of ``d-1`` — which is exactly the thing the legacy
  corpus never stored for the second slot;
* the executed action of each slot is decoded from its **own** lead mask
  (``step_frames[0]`` / ``step_frames[2]``), never inferred from ``duration``;
* ``history`` is the eight *actually executed* two-frame actions at
  ``d-16, d-14, ..., d-2`` (interleaved ``a0, a1`` of the preceding blocks),
  which is a 16-frame window — the deployment beat — and not the legacy 32-frame
  window.

What this module deliberately does **not** do:

* it never copies, interpolates or shifts a label.  Slot 0 keeps the teacher's
  own ``scores``/``verified_mask`` (recorded as ``teacher_*``), slot 1 is
  recorded as ``label_source="executed_slot1"`` with ``label_verified=false``
  and **no** score vector at all.  Its target is a behaviour-cloning target
  ("the teacher executed this action"), not the teacher's 18-way ranking, and it
  must never be counted as a verified label (G420-1);
* it never pads a cold start.  A slot is emitted only when its four rendered
  frames exist (``d >= FRAME_STACK``) *and* its eight history decisions exist
  (``d >= HISTORY_SPAN_FRAMES = 16``).  The eight slots at decision frames
  ``0, 2, ..., 14`` cannot satisfy that and are counted, listed and excluded
  instead of being fabricated;
* it never continues after a HASH mismatch.  ``hash_post`` of every decision is
  compared with the replay, and a mismatch aborts the whole shard **before** the
  output directory is published (the run writes into a temporary directory that
  is renamed only after the self-check passes).

Everything is written under ``$V420_DATA/T02c/<shard-key>/2f/``::

    slots.jsonl                 one JSON record per two-frame slot, in order
    obs/play96x112.npy          (N, 4, 112, 96) uint8, oldest first
    obs/hud.npy                 (N, 56, 160)    uint8, frame d-1
    obs/act_hist.npy            (N, 8, 18)      uint8 one-hot, actual history
    meta.json                   contract version, per-slot counts, HASH
                                statistics, engine/data-dir/source identity

The per-shard run is engine-bound: ``role="env"`` renders every frame, so the
cost is the engine's ~73-78 fps on the asset host (see
``Document/Update/Alpha/v4.2.0/evidence/T03/PILOT_COST.md``), not the shadow
role's ~3,000 fps — shadow cannot publish pixels.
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
from collections import Counter, deque
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from touhou_rl.v420 import contracts as C

# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
SCHEMA = "v420-rebuild-2f/1"
CORPUS_VERSION = "v420-corpus-2f/1"
SLOT_FILE = "slots.jsonl"
PLAY_FILE = "obs/play96x112.npy"
HUD_FILE = "obs/hud.npy"
ACT_HIST_FILE = "obs/act_hist.npy"
META_FILE = "meta.json"
SLOT_DIR_NAME = "2f"

#: Slot 0 keeps the teacher's own 18-way label for that decision.
LABEL_TEACHER_SLOT0 = "teacher_slot0"
#: Slot 1 has an executed action and no teacher scoring.  This source is *not*
#: in :data:`touhou_rl.v420.contracts.LABEL_SOURCES` yet (the contracts module is
#: another owner's file in this task); :func:`contract_label_sources` reports
#: whether the frozen tuple has learned the name, and ``meta.json`` records it.
LABEL_EXECUTED_SLOT1 = "executed_slot1"
LABEL_SOURCES_REBUILD = (LABEL_TEACHER_SLOT0, LABEL_EXECUTED_SLOT1)

#: The first decision frame that can satisfy *both* observation legs: the four
#: rendered frames ``d-4..d-1`` and the eight executed history decisions
#: ``d-16, d-14, ..., d-2``.
FIRST_DECISION_FRAME = max(C.FRAME_STACK, C.HISTORY_SPAN_FRAMES)
#: Decision frames excluded because the frame/history window would start before
#: frame 0.  Counted and listed in ``meta.json``; never padded.
COLD_START_DECISION_FRAMES = tuple(
    range(0, FIRST_DECISION_FRAME, C.DECISION_FRAMES))

#: Legacy ``labels.jsonl`` row alignment (frozen by the v4.0.0 writer).
LEGACY_FRAMES_PER_DECISION = C.LEGACY_BLOCK_FRAMES

#: Every check :func:`check_record` can report, in report order.
CHECK_NAMES = (
    "decision_span",
    "duration_frames",
    "commit_frames",
    "last_visible_render_frame",
    "obs_render_frames",
    "key_timing",
    "decision_frame_grid",
    "slot_in_block",
    "history_length",
    "history_frames",
    "history_no_future",
    "history_excludes_current",
    "mask_roundtrip",
    "cand_range",
    "label_source",
    "label_verified",
    "label_executed_has_no_scores",
    "episode_seed",
    "contract_tags",
)

#: Checks whose failure is *understood* for a rebuilt corpus.  Empty by
#: construction: a rebuilt two-frame slot has no legacy excuse, so every
#: violation is an unexplained diff and must be zero.
EXPLAINED_CHECKS: frozenset[str] = frozenset()


class RebuildError(RuntimeError):
    """The rebuild cannot proceed (bad input, divergent replay, refused path)."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class RebuildConfig:
    """Where to read, which seeds to rebuild, and where the corpus may go."""

    repo_root: str
    engine: str
    v420_data: str
    shard_root: str
    source_env_root: str | None = None
    seeds: tuple[int, ...] = (10, 11, 12)
    decisions: int | None = None
    run_id: str = "T02c"
    include_teacher_scores: bool = True
    verify_legacy_obs: bool = True
    verify_obs_every_slot: bool = True
    role: str = "env"
    shm_prefix: str = "v420t02c"
    max_frames: int = 200_000
    keep_replay_data: bool = True

    # -- derived paths -----------------------------------------------------
    @property
    def rebuild_root(self) -> Path:
        return Path(self.v420_data) / self.run_id / "rebuild"

    @property
    def replay_data_root(self) -> Path:
        return Path(self.v420_data) / self.run_id / "replay_data"

    def shard_dir(self, seed: int) -> Path:
        return Path(self.shard_root) / f"d1-s0d1-n3300-seed{int(seed)}-shard"

    def slot_dir(self, shard_key: str) -> Path:
        return self.rebuild_root / str(shard_key) / SLOT_DIR_NAME

    def replay_data_dir(self, shard_key: str) -> Path:
        return self.replay_data_root / str(shard_key)

    # -- validation --------------------------------------------------------
    def validate(self) -> None:
        """Refuse a configuration whose inputs or outputs break the rules."""

        for name in ("repo_root", "engine", "v420_data", "shard_root"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise RebuildError(
                    f"config.{name} must be a non-empty path, got {value!r}")
        if self.decisions is not None:
            if isinstance(self.decisions, bool) or not isinstance(self.decisions, int):
                raise RebuildError(f"decisions must be an int or None, got "
                                   f"{self.decisions!r}")
            if self.decisions <= 0:
                raise RebuildError(f"decisions must be positive, got {self.decisions}")
        try:
            C.assert_seeds_allowed(self.seeds, "train")
        except C.ContractError as exc:
            raise RebuildError(f"seed partition: {exc}") from exc
        if self.role not in ("env", "shadow"):
            raise RebuildError(f"role must be 'env' or 'shadow', got {self.role!r}")
        for path in (self.rebuild_root, self.replay_data_root, self.replay_data_dir("x")):
            check_output_path(path, self.v420_data)
        # Rebuild outputs may never land on a legacy tree.
        for path in (self.rebuild_root, self.replay_data_root):
            normalised = str(path).replace("\\", "/")
            for marker in C.FORBIDDEN_OUTPUT_MARKERS:
                if marker in normalised:
                    raise RebuildError(
                        f"output {path} lands on the legacy artefact marker "
                        f"{marker!r}; v4.2.0 writes only under {self.v420_data}")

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
            "include_teacher_scores": self.include_teacher_scores,
            "verify_legacy_obs": self.verify_legacy_obs,
            "role": self.role,
            "first_decision_frame": FIRST_DECISION_FRAME,
            "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
        }


def default_config(repo_root: str, *, seeds: Sequence[int] = (10, 11, 12)) -> RebuildConfig:
    """The asset-host configuration used by the T02c run scripts."""

    return RebuildConfig(
        repo_root=repo_root,
        engine="/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
        v420_data=str(Path(repo_root) / ".tmp_v420_data"),
        shard_root=str(Path(repo_root) / ".tmp_v410_s1c" / "d1" / "shards"),
        source_env_root="/root/v400-data/s1c",
        seeds=tuple(int(seed) for seed in seeds),
    )


def config_from_json(path: str | Path) -> RebuildConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise RebuildError(f"{path} must hold a JSON object")
    known = {field.name for field in dataclasses.fields(RebuildConfig)}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise RebuildError(f"{path} has unknown config keys: {unknown}")
    values = dict(payload)
    if "seeds" in values:
        values["seeds"] = tuple(int(seed) for seed in values["seeds"])
    return RebuildConfig(**values)


def check_output_path(path: str | Path, v420_data: str | Path) -> Path:
    """Refuse an output outside ``v420_data`` or inside a legacy tree."""

    resolved = Path(path)
    normalised = str(resolved).replace("\\", "/")
    for marker in C.FORBIDDEN_OUTPUT_MARKERS:
        if marker in normalised:
            raise RebuildError(
                f"refusing to write {resolved}: it lands on the legacy artefact "
                f"marker {marker!r}")
    root = str(Path(v420_data)).replace("\\", "/").rstrip("/")
    if normalised != root and not normalised.startswith(root + "/"):
        raise RebuildError(
            f"refusing to write {resolved}: v4.2.0 outputs must live under "
            f"v420_data {v420_data}")
    return resolved


def contract_label_sources() -> dict[str, Any]:
    """Whether the frozen contract already names the executed-slot-1 source."""

    return {
        "contract_label_sources": list(C.LABEL_SOURCES),
        "executed_slot1_known": LABEL_EXECUTED_SLOT1 in C.LABEL_SOURCES,
        "note": (
            "the rebuild records slot 1 as 'executed_slot1' / verified=false because "
            "the teacher executed the action but never scored it; "
            "contracts.build_slot_record() refuses that pair (it requires every "
            "non-'none' source to be verified), so this module validates the record "
            "field by field with the contracts check_* primitives instead of "
            "relaxing the frozen module"),
    }


# ---------------------------------------------------------------------------
# readers (local, so the rebuild never depends on an audited shard's shape)
# ---------------------------------------------------------------------------
def read_shard_json(shard_dir: str | Path) -> dict[str, Any]:
    path = Path(shard_dir) / "shard.json"
    if not path.is_file():
        raise RebuildError(f"shard.json does not exist: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise RebuildError(f"{path} must hold a JSON object")
    return payload


def read_labels(path: str | Path) -> list[dict[str, Any]]:
    resolved = Path(path)
    if not resolved.is_file():
        raise RebuildError(f"labels file does not exist: {resolved}")
    rows: list[dict[str, Any]] = []
    with resolved.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RebuildError(f"{resolved}:{number} is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise RebuildError(f"{resolved}:{number} is not a JSON object")
            rows.append(payload)
    if not rows:
        raise RebuildError(f"{resolved} has no rows")
    return rows


def sha256_file(path: str | Path) -> dict[str, Any]:
    """``{sha256, size, mtime}`` for an existing file, ``{}`` when absent."""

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


# ---------------------------------------------------------------------------
# pure slot arithmetic
# ---------------------------------------------------------------------------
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
    plan_slot1: int | None
    verified_first: bool
    teacher_scores: tuple[float, ...] | None
    teacher_margin: float | None
    teacher_verified: tuple[int, ...] | None

    @property
    def slot0_mask(self) -> int:
        return self.masks[0]

    @property
    def slot1_mask(self) -> int:
        return self.masks[2]

    @property
    def action_at(self) -> tuple[int, int]:
        """``(cand at 4i, cand at 4i+2)``."""

        return self.slot0_cand, self.slot1_cand


def decode_block_actions(row: Mapping[str, Any], index: int) -> BlockActions:
    """Decode one legacy row into its two executed decisions.

    Only ``step_frames[0]`` and ``step_frames[2]`` are decodable: the block's
    last frame may have the SHOOT bit cleared by the ``shoot_release`` rule
    (137 rows in the seed-10 shard), which is a block-period event with no
    two-frame counterpart.  Nothing here reads ``duration``: the plan's hold
    length is a search parameter, not the number of slots committed.
    """

    masks = row.get("step_frames")
    if not isinstance(masks, list) or len(masks) != LEGACY_FRAMES_PER_DECISION:
        raise RebuildError(
            f"row {index}: step_frames must be {LEGACY_FRAMES_PER_DECISION} masks, "
            f"got {masks!r}")
    try:
        step = tuple(int(value) for value in masks)
    except (TypeError, ValueError) as exc:
        raise RebuildError(f"row {index}: step_frames are not integers: {masks!r}") from exc

    plan = row.get("chosen_plan") if isinstance(row.get("chosen_plan"), Mapping) else {}
    first_action = plan.get("first_action")
    if isinstance(first_action, bool) or not isinstance(first_action, int):
        raise RebuildError(f"row {index}: chosen_plan.first_action is not an int: "
                           f"{first_action!r}")
    slots = plan.get("slots")
    plan_slot1 = int(slots[1]) if isinstance(slots, list) and len(slots) > 1 else None

    try:
        cand0, bomb0 = C.mask_to_cand(step[0])
        cand1, bomb1 = C.mask_to_cand(step[2])
    except C.ContractError as exc:
        raise RebuildError(f"row {index}: {exc}") from exc
    for slot, cand, bomb, mask in (("slot0", cand0, bomb0, step[0]),
                                   ("slot1", cand1, bomb1, step[2])):
        if C.cand_to_mask(cand, bomb) != mask:
            raise RebuildError(
                f"row {index}: {slot} mask 0x{mask:04x} is not the round trip of "
                f"(cand={cand}, bomb={bomb})")
    if cand0 != first_action:
        raise RebuildError(
            f"row {index}: executed slot-0 candidate {cand0} != "
            f"chosen_plan.first_action {first_action}; the row's label does not "
            f"describe the action it executed")

    verified = row.get("verified_mask")
    teacher_verified: tuple[int, ...] | None = None
    verified_first = False
    if isinstance(verified, list) and len(verified) == C.N_MOVE_FOCUS:
        teacher_verified = tuple(int(1) if bool(value) else int(0) for value in verified)
        verified_first = bool(teacher_verified[first_action])

    scores = row.get("scores")
    teacher_scores: tuple[float, ...] | None = None
    if isinstance(scores, list) and len(scores) == C.N_MOVE_FOCUS:
        teacher_scores = tuple(float(value) for value in scores)
    margin = row.get("margin")
    teacher_margin = float(margin) if isinstance(margin, (int, float)) else None

    return BlockActions(
        block_index=int(index),
        masks=step,
        slot0_cand=int(cand0),
        slot0_bomb=int(bomb0),
        slot1_cand=int(cand1),
        slot1_bomb=int(bomb1),
        first_action=int(first_action),
        plan_slot1=plan_slot1,
        verified_first=verified_first,
        teacher_scores=teacher_scores,
        teacher_margin=teacher_margin,
        teacher_verified=teacher_verified,
    )


@dataclasses.dataclass(frozen=True)
class SlotSpec:
    """One two-frame decision derived from a legacy block, before pixels exist."""

    decision_frame: int
    block_index: int
    slot_in_block: int
    cand: int
    bomb: int
    mask: int
    lead_mask: int
    tail_mask: int
    label_source: str
    label_verified: bool
    teacher_scores: tuple[float, ...] | None = None
    teacher_margin: float | None = None
    teacher_verified: tuple[int, ...] | None = None

    @property
    def commit_frames(self) -> tuple[int, int]:
        return C.decision_span(self.decision_frame)

    @property
    def is_teacher_labelled(self) -> bool:
        return self.label_source != LABEL_EXECUTED_SLOT1


def obs_window(decision_frame: int) -> tuple[int, ...]:
    """The four rendered frames of a decision (``d-4 .. d-1``)."""

    C.check_contiguous_render_frames(range(decision_frame - C.FRAME_STACK,
                                           decision_frame), decision_frame)
    return tuple(range(decision_frame - C.FRAME_STACK, decision_frame))


def history_window(decision_frame: int) -> tuple[int, ...]:
    """The eight executed decision frames of a slot (``d-16 .. d-2``)."""

    return C.history_frames_for(decision_frame)


def slot_specs(blocks: Sequence[BlockActions], *,
               include_teacher_scores: bool = True) -> tuple[SlotSpec, ...]:
    """One legacy row -> the two two-frame decisions it actually committed."""

    specs: list[SlotSpec] = []
    for block in blocks:
        base = block.block_index * LEGACY_FRAMES_PER_DECISION
        for slot_in_block, decision_frame in ((0, base), (C.DECISION_FRAMES, base + C.DECISION_FRAMES)):
            if slot_in_block == 0:
                cand, bomb = block.slot0_cand, block.slot0_bomb
                source, verified = LABEL_TEACHER_SLOT0, block.verified_first
                scores = block.teacher_scores if include_teacher_scores else None
                margin = block.teacher_margin if include_teacher_scores else None
                mask = block.slot0_mask
                tail = block.masks[1]
                teacher_verified = (block.teacher_verified
                                    if include_teacher_scores else None)
            else:
                cand, bomb = block.slot1_cand, block.slot1_bomb
                source, verified = LABEL_EXECUTED_SLOT1, False
                scores = None
                margin = None
                mask = block.slot1_mask
                tail = block.masks[3]
                teacher_verified = None
            specs.append(SlotSpec(
                decision_frame=int(decision_frame),
                block_index=block.block_index,
                slot_in_block=int(slot_in_block),
                cand=int(cand),
                bomb=int(bomb),
                mask=int(mask),
                lead_mask=int(mask),
                tail_mask=int(tail),
                label_source=source,
                label_verified=bool(verified),
                teacher_scores=scores,
                teacher_margin=margin,
                teacher_verified=teacher_verified,
            ))
    return tuple(specs)


def eligible_specs(specs: Sequence[SlotSpec]) -> tuple[SlotSpec, ...]:
    """Slots whose observation *and* history windows start at frame >= 0."""

    return tuple(spec for spec in specs if spec.decision_frame >= FIRST_DECISION_FRAME)


def dropped_specs(specs: Sequence[SlotSpec]) -> tuple[SlotSpec, ...]:
    return tuple(spec for spec in specs if spec.decision_frame < FIRST_DECISION_FRAME)


def action_lookup(specs: Sequence[SlotSpec]) -> dict[int, int]:
    """``decision frame -> executed candidate`` for **every** executed slot.

    The cold-start slots (frames 0..14) are not emitted as samples but their
    actions were really executed, so they are legal history entries for the
    first emitted slot at frame 16.
    """

    return {spec.decision_frame: spec.cand for spec in specs}


def history_actions(decision_frame: int, actions: Mapping[int, int]) -> tuple[int, ...]:
    """The eight executed candidates at ``d-16, d-14, ..., d-2``."""

    frames = history_window(decision_frame)
    missing = [frame for frame in frames if frame not in actions]
    if missing:
        raise RebuildError(
            f"decision frame {decision_frame}: history frames {missing} were never "
            f"executed; a two-frame history of eight decisions needs frames "
            f"{frames[0]}..{frames[-1]}")
    return tuple(int(actions[frame]) for frame in frames)


def onehot_history(actions: Sequence[int]) -> np.ndarray:
    """``(8, 18)`` uint8 one-hot, oldest first — the ``obs-v3`` act_hist layout."""

    C.check_history_length(actions)
    plane = np.zeros((C.ACTION_HISTORY, C.N_MOVE_FOCUS), dtype=np.uint8)
    for row, cand in enumerate(actions):
        plane[row, int(cand)] = 1
    return plane


# ---------------------------------------------------------------------------
# record construction and field-level validation
# ---------------------------------------------------------------------------
def build_record_payload(*, spec: SlotSpec, index: int, episode_seed: int,
                         history: Sequence[int], shard_key: str,
                         include_teacher_scores: bool = True) -> dict[str, Any]:
    """The JSON record of one slot, contract fields first, provenance second."""

    start, stop = spec.commit_frames
    payload: dict[str, Any] = {
        "schema": "v420-slot-record/1",
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "slot_id": int(index),
        "episode_seed": int(episode_seed),
        "decision_frame": spec.decision_frame,
        "commit_frames": [int(start), int(stop)],
        "last_visible_render_frame": spec.decision_frame - 1,
        "key_send_frame": int(start),
        "key_effective_frame": int(start) + 1,
        "duration_frames": C.DECISION_FRAMES,
        "cand": int(spec.cand),
        "bomb": int(spec.bomb),
        "mask": int(spec.mask),
        "obs_render_frames": list(obs_window(spec.decision_frame)),
        "history": [int(cand) for cand in history],
        "history_frames": list(history_window(spec.decision_frame)),
        "label_source": spec.label_source,
        "label_verified": bool(spec.label_verified),
        "block_index": spec.block_index,
        "slot_in_block": spec.slot_in_block,
        "corpus": {
            "version": CORPUS_VERSION,
            "key": shard_key,
            "obs_row": int(index),
            "hud_frame": spec.decision_frame - 1,
            "source_row": spec.block_index,
            "source_decision_frame": spec.block_index * LEGACY_FRAMES_PER_DECISION,
            "committed_masks": [int(spec.lead_mask), int(spec.tail_mask)],
            "history_span_frames": C.HISTORY_SPAN_FRAMES,
        },
    }
    if spec.teacher_scores is not None and include_teacher_scores:
        payload["teacher_scores"] = [float(value) for value in spec.teacher_scores]
        payload["teacher_margin"] = (float(spec.teacher_margin)
                                     if spec.teacher_margin is not None else None)
        payload["teacher_verified_mask"] = (
            [int(value) for value in spec.teacher_verified]
            if spec.teacher_verified is not None else None)
    return payload


def check_record(payload: Mapping[str, Any]) -> dict[str, str]:
    """Run every contract check on one slot record; return ``{check: error}``.

    This is the single implementation used both while writing (where a non-empty
    result aborts the run) and by :func:`self_check_corpus` (where it is counted),
    so the corpus cannot be written under one rule and audited under another.
    """

    errors: dict[str, str] = {}

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except C.ContractError as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    decision_frame = payload.get("decision_frame")
    duration = payload.get("duration_frames")
    run("decision_span",
        lambda: C.check_decision_span(decision_frame, duration))
    run("duration_frames", lambda: _expect(duration == C.DECISION_FRAMES,
                                          f"duration_frames {duration!r} != "
                                          f"{C.DECISION_FRAMES}"))
    run("commit_frames", lambda: _expect(
        tuple(payload.get("commit_frames") or ()) == C.decision_span(decision_frame),
        f"commit_frames {payload.get('commit_frames')} != "
        f"{C.decision_span(decision_frame)}"))
    run("last_visible_render_frame", lambda: _expect(
        payload.get("last_visible_render_frame") == decision_frame - 1,
        f"last_visible_render_frame {payload.get('last_visible_render_frame')} != "
        f"{decision_frame - 1}"))
    run("obs_render_frames", lambda: C.check_contiguous_render_frames(
        payload.get("obs_render_frames") or (), decision_frame))
    run("key_timing", lambda: C.check_key_timing(
        payload.get("key_send_frame"), payload.get("key_effective_frame"),
        decision_frame))
    run("decision_frame_grid", lambda: _expect(
        isinstance(decision_frame, int) and not isinstance(decision_frame, bool)
        and decision_frame % C.DECISION_FRAMES == 0
        and decision_frame >= FIRST_DECISION_FRAME,
        f"decision_frame {decision_frame!r} is not an emitted two-frame slot "
        f"(multiple of {C.DECISION_FRAMES} and >= {FIRST_DECISION_FRAME})"))
    run("slot_in_block", lambda: _expect(
        payload.get("slot_in_block") in (0, C.DECISION_FRAMES),
        f"slot_in_block {payload.get('slot_in_block')!r} is not the frame offset "
        f"of a two-frame slot inside a four-frame block"))
    run("history_length", lambda: C.check_history_length(payload.get("history") or ()))
    run("history_frames", lambda: C.check_history_frames(
        payload.get("history_frames") or (), decision_frame))
    run("history_no_future", lambda: C.check_no_future(
        payload.get("history_frames") or (), decision_frame))
    run("history_excludes_current", lambda: C.check_history_excludes_current(
        payload.get("history") or (), payload.get("cand"),
        history_frames=payload.get("history_frames") or (),
        decision_frame=decision_frame))
    run("mask_roundtrip", lambda: _expect(
        C.cand_to_mask(payload.get("cand"), payload.get("bomb", 0))
        == payload.get("mask"),
        f"mask {payload.get('mask')!r} != cand_to_mask({payload.get('cand')!r}, "
        f"{payload.get('bomb', 0)!r})"))
    run("cand_range", lambda: _expect(
        C.cand_to_mask(payload.get("cand")) is not None
        and C.mask_to_cand(payload.get("mask")) == (payload.get("cand"),
                                                    payload.get("bomb", 0)),
        "decoded mask does not return (cand, bomb)"))
    run("label_source", lambda: _expect(
        payload.get("label_source") in LABEL_SOURCES_REBUILD,
        f"label_source {payload.get('label_source')!r} not in "
        f"{LABEL_SOURCES_REBUILD}"))
    run("label_verified", lambda: _expect(
        isinstance(payload.get("label_verified"), bool)
        and (payload.get("label_source") != LABEL_EXECUTED_SLOT1
             or payload.get("label_verified") is False),
        "an executed-slot-1 label must be recorded as unverified; the teacher "
        "never scored that action"))
    run("label_executed_has_no_scores", lambda: _expect(
        payload.get("label_source") != LABEL_EXECUTED_SLOT1
        or ("teacher_scores" not in payload
            and "teacher_verified_mask" not in payload
            and "scores" not in payload),
        "an executed-slot-1 record carries a score vector; that can only be a "
        "shifted copy of slot 0's teacher label"))
    run("episode_seed", lambda: _expect(
        isinstance(payload.get("episode_seed"), int)
        and not isinstance(payload.get("episode_seed"), bool),
        f"episode_seed {payload.get('episode_seed')!r} is not an int"))
    run("contract_tags", lambda: _expect(
        payload.get("contract") == C.CONTRACT_VERSION
        and payload.get("obs_contract") == C.OBS_CONTRACT
        and payload.get("action_contract") == C.ACTION_CONTRACT,
        "record does not carry the obs-v420-2f contract tags"))
    return errors


def _expect(condition: Any, message: str) -> None:
    if not condition:
        raise C.ContractError(message)


# ---------------------------------------------------------------------------
# writer
# ---------------------------------------------------------------------------
class _SlotWriter:
    """Preallocated ``.npy`` planes plus the JSONL index, written in slot order."""

    def __init__(self, slot_dir: str | Path, count: int) -> None:
        self.root = Path(slot_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        (self.root / "obs").mkdir(parents=True, exist_ok=True)
        if count <= 0:
            raise RebuildError(f"no slots to write into {self.root}")
        self.count = int(count)
        self._play = np.lib.format.open_memmap(
            self.root / PLAY_FILE, mode="w+", dtype=np.uint8,
            shape=(self.count, C.FRAME_STACK, *C.PLAY_SHAPE))
        self._hud = np.lib.format.open_memmap(
            self.root / HUD_FILE, mode="w+", dtype=np.uint8,
            shape=(self.count, *C.HUD_SHAPE))
        self._hist = np.lib.format.open_memmap(
            self.root / ACT_HIST_FILE, mode="w+", dtype=np.uint8,
            shape=(self.count, C.ACTION_HISTORY, C.N_MOVE_FOCUS))
        self._handle = (self.root / SLOT_FILE).open("w", encoding="utf-8")
        self.written = 0

    def add(self, payload: Mapping[str, Any], play_stack: np.ndarray,
            hud: np.ndarray, history_plane: np.ndarray) -> None:
        if self.written >= self.count:
            raise RebuildError(
                f"{self.root}: writing slot {self.written} past the {self.count} "
                f"preallocated rows")
        if play_stack.shape != (C.FRAME_STACK, *C.PLAY_SHAPE):
            raise RebuildError(f"play stack shape {play_stack.shape} is not "
                               f"{(C.FRAME_STACK, *C.PLAY_SHAPE)}")
        if hud.shape != C.HUD_SHAPE:
            raise RebuildError(f"hud shape {hud.shape} is not {C.HUD_SHAPE}")
        if history_plane.shape != (C.ACTION_HISTORY, C.N_MOVE_FOCUS):
            raise RebuildError(f"history plane shape {history_plane.shape} is not "
                               f"{(C.ACTION_HISTORY, C.N_MOVE_FOCUS)}")
        self._play[self.written] = play_stack
        self._hud[self.written] = hud
        self._hist[self.written] = history_plane
        self._handle.write(json.dumps(payload, ensure_ascii=False,
                                      separators=(",", ":")))
        self._handle.write("\n")
        self.written += 1

    def close(self) -> None:
        if self._handle.closed:
            return
        self._handle.flush()
        self._handle.close()
        for plane in (self._play, self._hud, self._hist):
            plane.flush()
        del self._play, self._hud, self._hist


# ---------------------------------------------------------------------------
# engine / data-dir plumbing (injectable)
# ---------------------------------------------------------------------------
def copy_env_data_dir(src_dir: str | Path, dst_dir: str | Path) -> dict[str, Any]:
    """Copy a shard's engine data directory into a private working copy.

    ``score.dat``/``th08.cfg`` are copied (the engine writes them); the two
    large ``.dat`` files stay symlinks to the read-only game data.  The source
    tree is never opened for writing — ``/root/v400-data/**`` and
    ``.tmp_v410_*`` are read-only history.
    """

    src = Path(src_dir)
    dst = Path(dst_dir)
    if not src.is_dir():
        raise RebuildError(f"engine data directory does not exist: {src}")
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
            info.update({key: value for key, value in
                         sha256_file(entry).items() if key in ("sha256", "size")})
        else:  # pragma: no cover - exotic entry in the game data directory
            info = {"name": entry.name, "kind": "other"}
        files.append(info)
    return {"source": str(src), "copy": str(dst), "files": files,
            "copied": True}


def _default_data_dir_factory(src_dir: Path | None, dst_dir: Path) -> Mapping[str, Any]:
    if src_dir is None:
        raise RebuildError(
            "no source_env_root configured: the rebuild must run the engine "
            "against a private copy of a shard's env/ directory")
    return copy_env_data_dir(src_dir, dst_dir)


def _default_env_factory(config: RebuildConfig, info: "ShardInfo") -> Any:
    """Start a real ``Th08Env`` in ``role="env"`` (pixels need a renderer)."""

    from touhou_rl.v400.gym.env import Th08Env

    env = Th08Env(
        config.engine,
        info.replay_data_dir,
        shm_name=f"{config.shm_prefix}-s{info.seed}-{os.getpid()}",
        role=config.role,
        decision_frames=C.DECISION_FRAMES,
        max_frames=config.max_frames,
    )
    env.__enter__()
    return env


def _default_encoder(pixels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    from touhou_rl.v400.student.obs_spec_v3 import encode_planes_v3

    return encode_planes_v3(pixels)


def stage_start_for(seed: int, meta: Mapping[str, Any]) -> Any:
    from touhou_rl.v400.gym.env import StageStart

    difficulty = {0: "easy", 1: "normal", 2: "hard", 3: "lunatic"}
    index = int(meta.get("difficulty", 1))
    if index not in difficulty:
        raise RebuildError(f"shard.json difficulty {index} is not in {sorted(difficulty)}")
    return StageStart(
        stage=int(meta.get("stage", 0)),
        difficulty=difficulty[index],
        team=int(meta.get("team", 0)),
        seed=int(seed),
        resources="standard",
    )


def _is_hash(value: Any) -> bool:
    return (isinstance(value, str) and len(value) == 16
            and all(char in "0123456789abcdef" for char in value))


def grab_pixels(source: Any) -> np.ndarray:
    """The frame the engine published after the last step, ``uint8 HxWx4``.

    A real :class:`~touhou_rl.v400.gym.env.Th08Env` exposes it through the shared
    block; the injected fake engine used by the tests exposes ``pixels()``
    directly.  The legacy collector's guards are kept: the block must have
    published pixels and they must be the 640x480 readback the encoder expects.
    """

    shm = getattr(source, "shm", None)
    if shm is not None:
        from touhou_rl.v400.gym.shm import FLAG_PIXELS_VALID

        header = shm.header()
        if not int(header.get("flags", 0)) & FLAG_PIXELS_VALID:
            raise RebuildError(
                "the shared block has no published pixels; a slot cannot be given "
                "a frame the renderer never produced")
        if int(header.get("width", 0)) != 640 or int(header.get("height", 0)) != 480:
            raise RebuildError(
                f"readback is {header.get('width')}x{header.get('height')}, the "
                f"encoder needs 640x480")
        return shm.pixels()
    grab = getattr(source, "pixels", None)
    if callable(grab):
        return grab()
    raise RebuildError(
        f"{type(source).__name__} exposes neither a shared pixel block nor a "
        f"pixels() method")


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
    replay_data_dir: Path
    source_env_dir: Path | None
    plan_agreement: Mapping[str, int] = dataclasses.field(default_factory=dict)

    @property
    def decisions(self) -> int:
        return len(self.rows)

    @property
    def frames(self) -> int:
        return self.decisions * LEGACY_FRAMES_PER_DECISION


def load_shard(config: RebuildConfig, seed: int) -> ShardInfo:
    shard_dir = config.shard_dir(seed)
    if not shard_dir.is_dir():
        raise RebuildError(f"legacy shard does not exist: {shard_dir}")
    meta = read_shard_json(shard_dir)
    declared_seed = meta.get("seed")
    if declared_seed is not None and int(declared_seed) != int(seed):
        raise RebuildError(
            f"{shard_dir}/shard.json records seed {declared_seed}, the directory "
            f"name says {seed}")
    if int(meta.get("frames_per_decision") or 0) != LEGACY_FRAMES_PER_DECISION:
        raise RebuildError(
            f"{shard_dir}: frames_per_decision "
            f"{meta.get('frames_per_decision')!r} is not "
            f"{LEGACY_FRAMES_PER_DECISION}")
    rows = read_labels(shard_dir / "labels.jsonl")
    if config.decisions is not None:
        rows = rows[: config.decisions]
    blocks = tuple(decode_block_actions(row, index) for index, row in enumerate(rows))
    shard_key = str(meta.get("shard") or shard_dir.name)
    source_env = (Path(config.source_env_root) / shard_key / "env"
                  if config.source_env_root else None)
    agreement = {
        "rows": len(blocks),
        "slot0_matches_first_action": sum(
            1 for block in blocks if block.slot0_cand == block.first_action),
        "slot1_matches_planned_slot1": sum(
            1 for block in blocks
            if block.plan_slot1 is not None and block.slot1_cand == block.plan_slot1),
        "slot1_distinct_from_slot0": sum(
            1 for block in blocks if block.slot1_cand != block.slot0_cand),
        "slot0_teacher_verified": sum(1 for block in blocks if block.verified_first),
        "bomb_nonzero": sum(1 for block in blocks if block.slot0_bomb or block.slot1_bomb),
        "tail_mask_clears_shoot": sum(
            1 for block in blocks if block.masks[3] != block.masks[2]),
    }
    return ShardInfo(
        seed=int(seed),
        shard_key=shard_key,
        shard_dir=shard_dir,
        meta=meta,
        rows=tuple(rows),
        blocks=blocks,
        replay_data_dir=config.replay_data_dir(shard_key),
        source_env_dir=source_env,
        plan_agreement=agreement,
    )


def load_legacy_planes(shard_dir: str | Path, decisions: int
                       ) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Read-only ``mmap`` of the stored legacy planes, when they exist."""

    play_path = Path(shard_dir) / PLAY_FILE
    hud_path = Path(shard_dir) / HUD_FILE
    play = hud = None
    if play_path.is_file():
        play = np.load(play_path, mmap_mode="r")
        if play.shape[0] < decisions or play.shape[1:] != (C.FRAME_STACK, *C.PLAY_SHAPE):
            raise RebuildError(f"{play_path} has shape {play.shape}, expected "
                               f"({decisions}, {C.FRAME_STACK}, *{C.PLAY_SHAPE})")
    if hud_path.is_file():
        hud = np.load(hud_path, mmap_mode="r")
        if hud.shape[0] < decisions or hud.shape[1:] != C.HUD_SHAPE:
            raise RebuildError(f"{hud_path} has shape {hud.shape}, expected "
                               f"({decisions}, *{C.HUD_SHAPE})")
    return play, hud


# ---------------------------------------------------------------------------
# self-check
# ---------------------------------------------------------------------------
def self_check_corpus(slot_dir: str | Path, *, max_samples: int = 3,
                      verify_obs: bool = True) -> dict[str, Any]:
    """Re-validate a written corpus with the frozen contract primitives.

    Every slot is read back from ``slots.jsonl``, checked field by field, then
    cross-checked against the planes it is supposed to index: the ``act_hist``
    row must be the one-hot of its own ``history``, and no stored plane row may
    be blank.  A violation is an *unexplained diff*: a rebuilt two-frame slot has
    no legacy excuse.
    """

    root = Path(slot_dir)
    slots_path = root / SLOT_FILE
    if not slots_path.is_file():
        raise RebuildError(f"{slots_path} does not exist")
    play = np.load(root / PLAY_FILE, mmap_mode="r")
    hud = np.load(root / HUD_FILE, mmap_mode="r")
    hist = np.load(root / ACT_HIST_FILE, mmap_mode="r")

    counts: Counter[str] = Counter()
    checked: Counter[str] = Counter()
    samples: dict[str, list[dict[str, Any]]] = {}
    rows = 0
    previous_frame: int | None = None
    stride_counts: Counter[int] = Counter()
    seeds: set[int] = set()
    sources: Counter[str] = Counter()
    verified: Counter[str] = Counter()
    blank_play = 0
    blank_hud = 0
    history_plane_mismatch = 0
    order_errors = 0

    def note(name: str, detail: Mapping[str, Any]) -> None:
        counts[name] += 1
        bucket = samples.setdefault(name, [])
        if len(bucket) < max_samples:
            bucket.append(dict(detail))

    with slots_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            text = line.strip()
            if not text:
                continue
            payload = json.loads(text)
            index = rows
            for name, error in check_record(payload).items():
                note(name, {"row": index, "error": error})
            for name in CHECK_NAMES:
                checked[name] += 1

            if payload.get("slot_id") != index:
                note("slot_id_order", {"row": index,
                                       "slot_id": payload.get("slot_id")})
                order_errors += 1
            frame = payload.get("decision_frame")
            if previous_frame is not None:
                stride_counts[frame - previous_frame] += 1
                if frame <= previous_frame:
                    note("decision_frame_order",
                         {"row": index, "decision_frame": frame,
                          "previous": previous_frame})
                    order_errors += 1
            previous_frame = frame
            seeds.add(int(payload.get("episode_seed", -1)))
            sources[str(payload.get("label_source"))] += 1
            verified[f"{payload.get('label_source')}:"
                     f"{bool(payload.get('label_verified'))}"] += 1

            if rows >= play.shape[0]:
                note("obs_arrays", {"row": index, "error": "jsonl has more rows than "
                                                          "the planes"})
                break
            stack = np.asarray(play[rows])
            if verify_obs and not stack.any():
                blank_play += 1
            if verify_obs and not np.asarray(hud[rows]).any():
                blank_hud += 1
            if not np.array_equal(np.asarray(hist[rows]),
                                  onehot_history(payload.get("history") or ())):
                history_plane_mismatch += 1
                note("history_plane", {"row": index,
                                       "history": payload.get("history")})
            rows += 1

    if rows != play.shape[0] or rows != hud.shape[0] or rows != hist.shape[0]:
        note("obs_arrays", {"rows": rows, "play": int(play.shape[0]),
                            "hud": int(hud.shape[0]), "hist": int(hist.shape[0])})
    if len(stride_counts) > 1 or set(stride_counts) - {C.DECISION_FRAMES}:
        note("decision_frame_stride", {"histogram":
                                       {str(key): value
                                        for key, value in stride_counts.items()}})
    if len(seeds) > 1:
        note("episode_seed", {"seeds": sorted(seeds)})
    if blank_play:
        note("obs_play_blank", {"rows": blank_play})
    if blank_hud:
        note("obs_hud_blank", {"rows": blank_hud})
    if order_errors:
        note("slot_order", {"errors": order_errors})

    violations = int(sum(counts.values()))
    unexplained = int(sum(count for name, count in counts.items()
                          if name not in EXPLAINED_CHECKS))
    return {
        "schema": SCHEMA + "/self-check",
        "slot_dir": str(root),
        "rows": rows,
        "checks": {name: {"checked": int(checked.get(name, 0)),
                          "violations": int(counts.get(name, 0)),
                          "samples": samples.get(name, [])}
                   for name in sorted(set(CHECK_NAMES) | set(counts))},
        "violations": {name: int(count) for name, count in sorted(counts.items())},
        "violations_total": violations,
        "unexplained_diffs": unexplained,
        "explained_checks": sorted(EXPLAINED_CHECKS),
        "decision_frame_stride_histogram": {str(key): value
                                           for key, value in sorted(stride_counts.items())},
        "label_source_counts": dict(sorted(sources.items())),
        "label_verified_counts": dict(sorted(verified.items())),
        "passed": violations == 0,
        "limits": [
            "structural only: no engine is started by the self-check",
            "play/hud rows are checked for blank content and shape, not against a "
            "stored reference (the legacy reference check happens during the replay)",
        ],
    }


# ---------------------------------------------------------------------------
# the rebuild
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
    slots_written: int
    slots_cold_start_dropped: int
    cold_start_decision_frames: list[int]
    slots_with_own_obs: int
    slots_with_own_hud: int
    slots_with_teacher_label: int
    slots_with_executed_action: int
    label_source_counts: dict[str, int]
    label_verified_counts: dict[str, int]
    verified_label_coverage: float
    hash_checks: int
    frame_hashes: int
    hash_post_equal: int
    hash_first_mismatch: Any
    reset_hash_matches: bool
    legacy_play_compared: int
    legacy_play_matches: int
    legacy_hud_compared: int
    legacy_hud_matches: int
    legacy_obs_mismatch_samples: list[dict[str, Any]]
    self_check: dict[str, Any]
    engine: dict[str, Any]
    data_dir: dict[str, Any]
    source_identity: dict[str, Any]
    slot_masks: dict[str, int]
    plan_agreement: dict[str, int]
    wall_s: float
    frames_per_second: float
    meta_path: str
    published: bool
    stale_dirs: list[str]

    def as_json(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["schema"] = SCHEMA + "/shard-report"
        return payload


@dataclasses.dataclass
class RebuildReport:
    config: dict[str, Any]
    shards: list[ShardReport]
    contract: dict[str, Any]
    wall_s: float
    totals: dict[str, Any]
    limits: list[str] = dataclasses.field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/report",
            "config": self.config,
            "contract": self.contract,
            "wall_s": round(self.wall_s, 3),
            "totals": self.totals,
            "shards": [shard.as_json() for shard in self.shards],
            "limits": self.limits,
        }


def rebuild_legacy_shard(config: RebuildConfig, *,
                         env_factory: Callable[[RebuildConfig, ShardInfo], Any] | None = None,
                         data_dir_factory: Callable[[Path | None, Path], Mapping[str, Any]] | None = None,
                         encoder: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None,
                         ) -> RebuildReport:
    """Rebuild every configured seed into its own ``2f`` corpus.

    The engine/pixel/plumbing dependencies are injectable so the slot arithmetic,
    the frame-to-slot capture and the fail-closed HASH rule are unit-testable
    without an engine (``tests/test_v420_rebuild.py``).
    """

    config.validate()
    started = time.perf_counter()
    factory = env_factory or _default_env_factory
    prepare = data_dir_factory or _default_data_dir_factory
    encode = encoder or _default_encoder
    reports = [
        _rebuild_one(config, seed, factory, prepare, encode)
        for seed in config.seeds
    ]
    totals = _totals(reports)
    return RebuildReport(
        config=config.as_json(),
        shards=reports,
        contract={**C.contract_constants(), **contract_label_sources(),
                  "rebuild_label_sources": list(LABEL_SOURCES_REBUILD),
                  "first_decision_frame": FIRST_DECISION_FRAME,
                  "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES)},
        wall_s=time.perf_counter() - started,
        totals=totals,
        limits=[
            "slot 1's target is an executed (behaviour) action, not the teacher's "
            "18-way ranking; it may be used as a BC target and must never be "
            "counted as a verified label for G420-1",
            "the verified-label coverage of this corpus is unchanged at 50% "
            "(slot 0 only): replaying masks cannot manufacture a second score "
            "vector",
            "the eight cold-start slots (decision frames 0..14) are excluded, not "
            "padded: their four-frame stack or eight-decision history would start "
            "before frame 0",
            "pixels are captured under role=\"env\" (software rendering); the "
            "shadow role cannot publish pixels, so this leg cannot be sped up by "
            "the 38x shadow factor",
        ],
    )


def _totals(reports: Sequence[ShardReport]) -> dict[str, Any]:
    def total(field_name: str) -> int:
        return int(sum(getattr(report, field_name) for report in reports))

    label_sources: Counter[str] = Counter()
    for report in reports:
        label_sources.update(report.label_source_counts)
    written = total("slots_written")
    expected = total("slots_expected")
    return {
        "shards": len(reports),
        "seeds": [report.seed for report in reports],
        "decisions": total("decisions"),
        "frames": total("frames"),
        "slots_expected": expected,
        "slots_written": written,
        "slots_cold_start_dropped": total("slots_cold_start_dropped"),
        "slots_with_own_obs": total("slots_with_own_obs"),
        "slots_with_own_hud": total("slots_with_own_hud"),
        "slots_with_teacher_label": total("slots_with_teacher_label"),
        "slots_with_executed_action": total("slots_with_executed_action"),
        "label_source_counts": dict(sorted(label_sources.items())),
        "verified_label_coverage": round(
            total("slots_with_teacher_label") / expected, 6) if expected else 0.0,
        "hash_checks": total("hash_checks"),
        "frame_hashes": total("frame_hashes"),
        "hash_post_equal": total("hash_post_equal"),
        "hash_first_mismatch": None,
        "reset_hash_matches": all(report.reset_hash_matches for report in reports),
        "legacy_play_compared": total("legacy_play_compared"),
        "legacy_play_matches": total("legacy_play_matches"),
        "legacy_hud_compared": total("legacy_hud_compared"),
        "legacy_hud_matches": total("legacy_hud_matches"),
        "self_check_violations": int(sum(report.self_check.get("violations_total", 0)
                                         for report in reports)),
        "self_check_unexplained_diffs": int(
            sum(report.self_check.get("unexplained_diffs", 0) for report in reports)),
        "self_check_passed": all(report.self_check.get("passed") is True
                                 for report in reports),
        "wall_s": round(sum(report.wall_s for report in reports), 3),
    }


def _rebuild_one(config: RebuildConfig, seed: int,
                 env_factory: Callable[[RebuildConfig, ShardInfo], Any],
                 data_dir_factory: Callable[[Path | None, Path], Mapping[str, Any]],
                 encode: Callable[[np.ndarray], tuple[np.ndarray, np.ndarray]],
                 ) -> ShardReport:
    started = time.perf_counter()
    info = load_shard(config, seed)
    all_specs = slot_specs(info.blocks,
                           include_teacher_scores=config.include_teacher_scores)
    specs = eligible_specs(all_specs)
    dropped = dropped_specs(all_specs)
    if not specs:
        raise RebuildError(
            f"seed {seed}: no slot reaches decision frame {FIRST_DECISION_FRAME} "
            f"({len(all_specs)} slots in {info.decisions} decisions)")
    actions = action_lookup(all_specs)

    final_dir = config.slot_dir(info.shard_key)
    check_output_path(final_dir, config.v420_data)
    tmp_dir = final_dir.with_name(f"{SLOT_DIR_NAME}.tmp-{os.getpid()}")
    check_output_path(tmp_dir, config.v420_data)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    stale: list[str] = []

    data_manifest = dict(data_dir_factory(info.source_env_dir, info.replay_data_dir))
    source_before = sha256_file(info.source_env_dir / "score.dat") \
        if info.source_env_dir is not None else {}

    writer = _SlotWriter(tmp_dir, len(specs))
    legacy_play, legacy_hud = (None, None)
    if config.verify_legacy_obs:
        legacy_play, legacy_hud = load_legacy_planes(info.shard_dir, info.decisions)

    hash_checks = 0
    frame_hashes = 0
    reset_ok = False
    legacy_play_compared = legacy_play_matches = 0
    legacy_hud_compared = legacy_hud_matches = 0
    legacy_samples: list[dict[str, Any]] = []
    written = 0

    try:
        source = env_factory(config, info)
        try:
            source.reset(stage_start_for(seed, info.meta))
            reset_hash = str(getattr(source, "last_reset_hash", "") or "").strip().lower()
            expected_pre = str(info.rows[0].get("hash_pre", "")).strip().lower()
            reset_ok = reset_hash == expected_pre
            if not reset_ok:
                raise RebuildError(
                    f"seed {seed}: RESET hash {reset_hash!r} != the first row's "
                    f"hash_pre {expected_pre!r}; the replay is not the recorded "
                    f"trajectory, so no slot may be written")
            window: deque[tuple[int, np.ndarray, np.ndarray]] = deque(maxlen=C.FRAME_STACK)
            pointer = 0
            for index, row in enumerate(info.rows):
                masks = [int(value) for value in row["step_frames"]]
                for offset in range(LEGACY_FRAMES_PER_DECISION):
                    frame = index * LEGACY_FRAMES_PER_DECISION + offset
                    reply = source.advance(masks[offset], 1)
                    if reply.exit or reply.game_over:
                        raise RebuildError(
                            f"seed {seed} decision {index} frame {offset}: the engine "
                            f"left the stage (exit={reply.exit} "
                            f"game_over={reply.game_over}) at frame {reply.frame}")
                    if int(reply.advanced) != 1:
                        raise RebuildError(
                            f"seed {seed} decision {index} frame {offset}: STEP "
                            f"advanced {reply.advanced} of 1 frame")
                    if int(reply.frame) != frame + 1:
                        raise RebuildError(
                            f"seed {seed} decision {index} frame {offset}: engine "
                            f"frame {reply.frame} != {frame + 1} after a single-frame "
                            f"step (off-by-one in the replay cadence)")
                    actual = str(reply.hash or "").strip().lower()
                    if not _is_hash(actual):
                        raise RebuildError(
                            f"seed {seed} decision {index} frame {offset}: no usable "
                            f"16-hex state hash: {reply.hash!r}")
                    frame_hashes += 1
                    if offset == LEGACY_FRAMES_PER_DECISION - 1:
                        expected_post = str(row.get("hash_post", "")).strip().lower()
                        hash_checks += 1
                        if actual != expected_post:
                            raise RebuildError(
                                f"seed {seed} decision {index} (frame {frame}): "
                                f"hash_post {actual} != recorded {expected_post}; "
                                f"the replay diverged, so the corpus is abandoned "
                                f"instead of being written from a different "
                                f"trajectory")
                    play, hud_frame = encode(grab_pixels(source))
                    play = np.asarray(play, dtype=np.uint8)
                    hud_frame = np.asarray(hud_frame, dtype=np.uint8)
                    if play.shape != C.PLAY_SHAPE or hud_frame.shape != C.HUD_SHAPE:
                        raise RebuildError(
                            f"seed {seed} decision {index} frame {offset}: encoder "
                            f"returned {play.shape} / {hud_frame.shape}, expected "
                            f"{C.PLAY_SHAPE} / {C.HUD_SHAPE}")
                    window.append((frame, play, hud_frame))

                    while pointer < len(specs) and specs[pointer].decision_frame == frame + 1:
                        spec = specs[pointer]
                        frames_seen = tuple(item[0] for item in window)
                        expected_window = obs_window(spec.decision_frame)
                        if frames_seen != expected_window:
                            raise RebuildError(
                                f"seed {seed} decision frame {spec.decision_frame}: "
                                f"buffered renders {list(frames_seen)} != required "
                                f"window {list(expected_window)}")
                        history = history_actions(spec.decision_frame, actions)
                        stack = np.stack([item[1] for item in window], axis=0)
                        hud_row = window[-1][2]
                        payload = build_record_payload(
                            spec=spec, index=written, episode_seed=seed,
                            history=history, shard_key=info.shard_key,
                            include_teacher_scores=config.include_teacher_scores)
                        errors = check_record(payload)
                        if errors:
                            raise RebuildError(
                                f"seed {seed} decision frame "
                                f"{spec.decision_frame}: the slot record violates the "
                                f"contract before writing: {errors}")
                        writer.add(payload, stack, hud_row, onehot_history(history))
                        if (config.verify_legacy_obs and legacy_play is not None
                                and spec.slot_in_block == 0 and spec.block_index >= 1):
                            legacy_play_compared += 1
                            if np.array_equal(stack, np.asarray(
                                    legacy_play[spec.block_index])):
                                legacy_play_matches += 1
                            elif len(legacy_samples) < 3:
                                legacy_samples.append({
                                    "block": spec.block_index,
                                    "decision_frame": spec.decision_frame,
                                    "play_equal": False,
                                })
                            if legacy_hud is not None:
                                legacy_hud_compared += 1
                                if np.array_equal(hud_row, np.asarray(
                                        legacy_hud[spec.block_index])):
                                    legacy_hud_matches += 1
                        written += 1
                        pointer += 1
            if pointer != len(specs):
                raise RebuildError(
                    f"seed {seed}: {len(specs) - pointer} slots were never emitted; "
                    f"the replay stopped at frame "
                    f"{info.frames - 1} with slots up to "
                    f"{specs[-1].decision_frame}")
        finally:
            close = getattr(source, "close", None)
            if callable(close):
                close()
    except BaseException:
        writer.close()
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    writer.close()
    if written != len(specs):
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise RebuildError(f"seed {seed}: wrote {written} of {len(specs)} slots")

    source_after = sha256_file(info.source_env_dir / "score.dat") \
        if info.source_env_dir is not None else {}
    source_readonly = (not source_before or not source_after
                       or source_before.get("sha256") == source_after.get("sha256"))

    self_check = self_check_corpus(tmp_dir, verify_obs=config.verify_obs_every_slot)
    meta = _meta_payload(
        config=config, info=info, specs=specs, dropped=dropped, written=written,
        hash_checks=hash_checks, frame_hashes=frame_hashes, reset_ok=reset_ok,
        legacy=(legacy_play_compared, legacy_play_matches, legacy_hud_compared,
                legacy_hud_matches, legacy_samples),
        self_check=self_check, data_manifest=data_manifest,
        source_before=source_before, source_after=source_after,
        source_readonly=source_readonly, wall_s=time.perf_counter() - started)
    (tmp_dir / META_FILE).write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    if final_dir.exists():
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = final_dir.with_name(f"{SLOT_DIR_NAME}.stale-{stamp}")
        shutil.move(str(final_dir), str(target))
        stale.append(str(target))
    shutil.move(str(tmp_dir), str(final_dir))

    report = _shard_report(
        seed=seed, info=info, final_dir=final_dir, specs=specs, dropped=dropped,
        written=written, hash_checks=hash_checks, frame_hashes=frame_hashes,
        reset_ok=reset_ok, legacy=(legacy_play_compared, legacy_play_matches,
                                   legacy_hud_compared, legacy_hud_matches,
                                   legacy_samples),
        self_check=self_check, data_manifest=data_manifest,
        source_identity={
            "repo_root": config.repo_root,
            "git_head": git_head(config.repo_root),
            "python": sys.version.split()[0],
            "platform": platform.platform(),
            "hostname": socket.gethostname(),
            "modules": {
                name: sha256_file(Path(config.repo_root) / name).get("sha256")
                for name in (
                    "touhou_rl/v420/rebuild.py",
                    "touhou_rl/v420/contracts.py",
                    "touhou_rl/v400/student/obs_spec_v3.py",
                    "touhou_rl/v400/student/obs_spec.py",
                    "touhou_rl/v400/gym/env.py",
                    "touhou_rl/v400/gym/actions.py",
                    "touhou_rl/v400/gym/shm.py",
                    "touhou_rl/spec.py",
                    "tools/rl/v400_d1_collect.py",
                )
            },
            "engine": sha256_file(config.engine),
            "source_score_dat_before": source_before,
            "source_score_dat_after": source_after,
            "source_score_dat_unchanged": source_readonly,
        },
        wall_s=time.perf_counter() - started, stale=stale,
    )
    if not config.keep_replay_data and info.replay_data_dir.exists():
        shutil.rmtree(info.replay_data_dir, ignore_errors=True)
    return report


def _shard_report(*, seed: int, info: ShardInfo, final_dir: Path,
                  specs: Sequence[SlotSpec], dropped: Sequence[SlotSpec],
                  written: int, hash_checks: int, frame_hashes: int,
                  reset_ok: bool, legacy: tuple[int, int, int, int, list[dict[str, Any]]],
                  self_check: Mapping[str, Any],
                  data_manifest: Mapping[str, Any],
                  source_identity: Mapping[str, Any], wall_s: float,
                  stale: Sequence[str]) -> ShardReport:
    sources = Counter(spec.label_source for spec in specs)
    verified = Counter(f"{spec.label_source}:{bool(spec.label_verified)}"
                       for spec in specs)
    play_compared, play_matches, hud_compared, hud_matches, legacy_samples = legacy
    slots_expected = info.decisions * (LEGACY_FRAMES_PER_DECISION // C.DECISION_FRAMES)
    teacher_labels = int(sources.get(LABEL_TEACHER_SLOT0, 0))
    fps = (info.frames / wall_s) if wall_s > 0 else 0.0
    return ShardReport(
        seed=int(seed),
        shard_key=info.shard_key,
        shard_dir=str(info.shard_dir),
        slot_dir=str(final_dir),
        decisions=info.decisions,
        frames=info.frames,
        slots_expected=slots_expected,
        slots_written=written,
        slots_cold_start_dropped=len(dropped),
        cold_start_decision_frames=[spec.decision_frame for spec in dropped],
        slots_with_own_obs=written,
        slots_with_own_hud=written,
        slots_with_teacher_label=teacher_labels,
        slots_with_executed_action=written,
        label_source_counts=dict(sorted(sources.items())),
        label_verified_counts=dict(sorted(verified.items())),
        verified_label_coverage=round(teacher_labels / slots_expected, 6)
        if slots_expected else 0.0,
        hash_checks=int(hash_checks),
        frame_hashes=int(frame_hashes),
        hash_post_equal=int(hash_checks),
        hash_first_mismatch=None,
        reset_hash_matches=bool(reset_ok),
        legacy_play_compared=int(play_compared),
        legacy_play_matches=int(play_matches),
        legacy_hud_compared=int(hud_compared),
        legacy_hud_matches=int(hud_matches),
        legacy_obs_mismatch_samples=list(legacy_samples),
        self_check=dict(self_check),
        engine={"path": str(source_identity.get("engine", {}).get("path", "")),
                "sha256": source_identity.get("engine", {}).get("sha256"),
                "role": "env",
                "decision_frames": C.DECISION_FRAMES},
        data_dir=dict(data_manifest),
        source_identity=dict(source_identity),
        slot_masks={
            "slot0_rows": sum(1 for spec in specs if spec.slot_in_block == 0),
            "slot1_rows": sum(1 for spec in specs if spec.slot_in_block != 0),
        },
        plan_agreement=dict(info.plan_agreement or {}),
        wall_s=round(wall_s, 3),
        frames_per_second=round(fps, 3),
        meta_path=str(final_dir / META_FILE),
        published=final_dir.is_dir(),
        stale_dirs=list(stale),
    )


def _meta_payload(*, config: RebuildConfig, info: ShardInfo,
                  specs: Sequence[SlotSpec], dropped: Sequence[SlotSpec],
                  written: int, hash_checks: int, frame_hashes: int, reset_ok: bool,
                  legacy: tuple[int, int, int, int, list[dict[str, Any]]],
                  self_check: Mapping[str, Any],
                  data_manifest: Mapping[str, Any],
                  source_before: Mapping[str, Any],
                  source_after: Mapping[str, Any],
                  source_readonly: bool, wall_s: float) -> dict[str, Any]:
    sources = Counter(spec.label_source for spec in specs)
    verified = Counter(f"{spec.label_source}:{bool(spec.label_verified)}"
                       for spec in specs)
    play_compared, play_matches, hud_compared, hud_matches, legacy_samples = legacy
    slots_expected = info.decisions * (LEGACY_FRAMES_PER_DECISION // C.DECISION_FRAMES)
    teacher_labels = int(sources.get(LABEL_TEACHER_SLOT0, 0))
    return {
        "schema": SCHEMA,
        "corpus_version": CORPUS_VERSION,
        "contract": {
            **C.contract_constants(),
            **contract_label_sources(),
            "rebuild_label_sources": list(LABEL_SOURCES_REBUILD),
            "first_decision_frame": FIRST_DECISION_FRAME,
            "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
            "history_span_frames": C.HISTORY_SPAN_FRAMES,
        },
        "shard": {
            "key": info.shard_key,
            "dir": str(info.shard_dir),
            "seed": info.seed,
            "stage": info.meta.get("stage"),
            "difficulty": info.meta.get("difficulty"),
            "team": info.meta.get("team"),
            "decision_count": info.meta.get("decision_count"),
            "frames_committed": info.meta.get("frames_committed"),
            "frames_per_decision": info.meta.get("frames_per_decision"),
            "decisions_rebuilt": info.decisions,
            "frames_replayed": info.frames,
            "legacy_stop_reason": info.meta.get("stop_reason"),
            "legacy_stage_clear": info.meta.get("stage_clear"),
            "legacy_deaths_observed": info.meta.get("deaths_observed"),
        },
        "counts": {
            "slots_expected": slots_expected,
            "slots_written": written,
            "slots_cold_start_dropped": len(dropped),
            "cold_start_decision_frames": [spec.decision_frame for spec in dropped],
            "slots_with_own_obs": written,
            "slots_with_own_hud": written,
            "slots_with_teacher_label": teacher_labels,
            "slots_with_executed_action": written,
            "verified_label_coverage": round(teacher_labels / slots_expected, 6)
            if slots_expected else 0.0,
            "label_source_counts": dict(sorted(sources.items())),
            "label_verified_counts": dict(sorted(verified.items())),
            "plan_agreement": dict(info.plan_agreement or {}),
        },
        "hash": {
            "decisions_replayed": info.decisions,
            "frames_replayed": info.frames,
            "frame_hashes_observed": frame_hashes,
            "hash_post_checks": hash_checks,
            "hash_post_equal": hash_checks,
            "hash_first_mismatch": None,
            "reset_hash_matches_first_pre": bool(reset_ok),
        },
        "engineering": {
            "role": config.role,
            "decision_frames": C.DECISION_FRAMES,
            "engine": sha256_file(config.engine),
            "data_dir": dict(data_manifest),
            "replay_data_dir": str(info.replay_data_dir),
            "source_env_dir": str(info.source_env_dir) if info.source_env_dir else None,
            "source_score_dat_before": dict(source_before),
            "source_score_dat_after": dict(source_after),
            "source_score_dat_unchanged": bool(source_readonly),
            "source": {
                "repo_root": config.repo_root,
                "git_head": git_head(config.repo_root),
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "hostname": socket.gethostname(),
                "modules": {
                    name: sha256_file(Path(config.repo_root) / name).get("sha256")
                    for name in (
                        "touhou_rl/v420/rebuild.py",
                        "touhou_rl/v420/contracts.py",
                        "touhou_rl/v400/student/obs_spec_v3.py",
                        "touhou_rl/v400/student/obs_spec.py",
                        "touhou_rl/v400/gym/env.py",
                        "touhou_rl/v400/gym/actions.py",
                        "touhou_rl/v400/gym/shm.py",
                        "touhou_rl/spec.py",
                        "tools/rl/v400_d1_collect.py",
                    )
                },
            },
        },
        "legacy_obs_cross_check": {
            "play_compared": play_compared,
            "play_matches": play_matches,
            "hud_compared": hud_compared,
            "hud_matches": hud_matches,
            "note": ("slot 0 of block i must reproduce the stored play[i] stack "
                     "(frames 4i-4..4i-1) and hud[i] (frame 4i-1) byte for byte; "
                     "that is what proves the per-frame capture is not shifted. "
                     "Block 0 is skipped because the legacy writer padded it"),
            "mismatch_samples": legacy_samples,
        },
        "self_check": dict(self_check),
        "wall_s": round(wall_s, 3),
        "limits": [
            "slot 1 target = executed behaviour, teacher never scored it; not a "
            "verified label and not usable for G420-1",
            "verified coverage unchanged at 50% (slot 0 only)",
            "cold-start slots 0..14 excluded, not padded",
            "no timestamp of the original render exists in the legacy corpus; the "
            "rebuild records logical frame indices only",
        ],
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
        raise RebuildError("no seeds parsed")
    return tuple(seeds)


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(
        prog="v420-rebuild",
        description="Rebuild a legacy four-frame S1 shard as a two-frame slot "
                    "corpus (original mask replay + per-frame pixel capture)")
    parser.add_argument("--repo-root", default="/mnt/d/WorkShop/Touhou_RL")
    parser.add_argument("--engine", default=None)
    parser.add_argument("--v420-data", default=None)
    parser.add_argument("--shard-root", default=None)
    parser.add_argument("--source-env-root", default="/root/v400-data/s1c")
    parser.add_argument("--seeds", default="10")
    parser.add_argument("--decisions", type=int, default=None)
    parser.add_argument("--run-id", default="T02c")
    parser.add_argument("--no-legacy-obs-check", action="store_true")
    parser.add_argument("--no-teacher-scores", action="store_true")
    parser.add_argument("--drop-replay-data", action="store_true")
    parser.add_argument("--out-json", default=None)
    parser.add_argument("--config-json", default=None)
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
    if args.run_id:
        overrides["run_id"] = args.run_id
    if args.no_legacy_obs_check:
        overrides["verify_legacy_obs"] = False
    if args.no_teacher_scores:
        overrides["include_teacher_scores"] = False
    if args.drop_replay_data:
        overrides["keep_replay_data"] = False
    if not args.config_json:
        overrides["seeds"] = _parse_seeds(args.seeds)
    config = dataclasses.replace(config, **overrides)

    report = rebuild_legacy_shard(config)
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
                "seed", "shard_key", "decisions", "frames", "slots_expected",
                "slots_written", "slots_cold_start_dropped", "label_source_counts",
                "hash_checks", "hash_post_equal", "reset_hash_matches",
                "legacy_play_matches", "legacy_play_compared", "wall_s",
                "frames_per_second", "slot_dir")}
            for shard in payload["shards"]
        ],
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 0 if payload["totals"]["self_check_passed"] else 1


if __name__ == "__main__":  # pragma: no cover - CLI entry
    raise SystemExit(main())
