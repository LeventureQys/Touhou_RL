"""T04 (G420-0 L1 leg): join the T02c two-frame corpus with the T02d teacher labels.

Two independent agents produced two halves of one corpus:

* **T02c** (``touhou_rl/v420/rebuild.py``) wrote, for every two-frame slot of a
  legacy four-frame shard, the slot's *own* observation — ``play`` ``(4,112,96)``
  covering ``d-4..d-1``, ``hud`` of frame ``d-1``, ``act_hist`` ``(8,18)`` of the
  eight really-executed decisions ``d-16, d-14, ..., d-2`` — plus the executed
  candidate.  It could **not** manufacture a teacher ranking for the slot the
  legacy collector never scored (slot 1), so it recorded those as
  ``label_source="executed_slot1"`` / ``label_verified=false`` with no score
  vector at all.
* **T02d** (``touhou_rl/v420/reslot.py``) re-queried the teacher *on the
  two-frame beat* and wrote one label per slot: ``scores[18]``,
  ``verified_mask[18]``, ``chosen``, ``margin``, and the two state hashes of the
  replay it verified against.

This module is the only place that puts them together.  It is deliberately
narrow:

* **the join key is ``(shard_key, slot_id)``** and ``decision_frame`` must agree.
  A row-order concatenation is refused: the two files are produced by different
  processes with different cold-start bookkeeping (T02d writes the eight
  cold-start boundaries with negative ids ``-8..-1`` and ``emitted=false``), so
  "line 8 of one file" is not "line 8 of the other" by construction, it is only
  true by coincidence.  Any orphan, duplicate or missing label aborts the shard
  **before** the output directory is published;
* **two targets, never mixed up.**  ``executed_cand`` is what the corpus
  executed (a behaviour-cloning target); ``chosen_verified_cand`` is the
  teacher's best *engine-verified* action at that slot (a verification target).
  They live in ``targets.jsonl`` as two separate fields so a BC run has to name
  the one it trains on.  Merging them, or treating one as the other, is the
  defect G420-1 exists to catch;
* **``chosen`` is a verified-set argmax or nothing.**  If a slot carries no
  verified action, ``chosen`` is ``null``, ``chosen_verified`` is ``false``, the
  slot is counted and sampled separately, and an unverified action is **never**
  promoted into a verified target.  Its scores are kept (they are a real teacher
  ranking) but the row cannot be used as a verified label;
* **the planes are never rewritten.**  ``obs/`` holds links (or copies, or a
  reference manifest, by configuration) to T02c's ``.npy`` files, and the
  per-file sha256 is recorded, so this module cannot silently re-encode pixels.

Per shard it writes, under ``$V420_DATA/T04/dataset/<shard-key>/``::

    slots.jsonl    one record per joined slot: contract fields, the teacher
                   label, ``chosen``/``chosen_verified``, the executed action,
                   and the provenance of both halves
    targets.jsonl  ``{slot_id, executed_cand, chosen_verified_cand,
                   chosen_verified, bomb}`` -- the two targets, side by side
    obs/           ``play96x112.npy`` / ``hud.npy`` / ``act_hist.npy``
                   (link, copy or reference) + ``SOURCE.json``
    meta.json      counts, per-file hashes, the two source metas' HASH numbers,
                   the self-check result and the limits of the claim

and ``$V420_DATA/T04/dataset/index.json`` listing the shards.  The build writes
into ``<shard>.tmp-<pid>`` and renames only after the self-check passes; an
existing published directory is moved aside, never deleted.

What this module does **not** claim
-----------------------------------
A dataset that can be trained is not a training run.  Nothing here measures
generalisation, ability, or a gate: the trainability leg (one forward pass, one
explicit CE computation, one 256-slot overfit) lives in
``.tmp_v420_t04a`` and its numbers go into ``evidence/T04/DATASET_2F.md``.
``G420-0 L1``'s "consumed" requirement means this corpus has to enter a
training run, which is T04 proper, not this assembly step.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import shutil
import time
from collections import Counter
from pathlib import Path
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np

from touhou_rl.v420 import contracts as C

# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
SCHEMA = "v420-dataset-2f/1"
DATASET_VERSION = "v420-2f-dataset/1"
SLOT_FILE = "slots.jsonl"
TARGETS_FILE = "targets.jsonl"
META_FILE = "meta.json"
INDEX_FILE = "index.json"
OBS_DIR = "obs"
PLAY_FILE = f"{OBS_DIR}/play96x112.npy"
HUD_FILE = f"{OBS_DIR}/hud.npy"
ACT_HIST_FILE = f"{OBS_DIR}/act_hist.npy"
OBS_SOURCE_FILE = f"{OBS_DIR}/SOURCE.json"

#: T02c's per-shard output layout (read-only input).
CORPUS_SUBDIR = "rebuild"
CORPUS_SLOT_DIR_NAME = "2f"
#: T02d's per-shard output layout (read-only input).
LABEL_SUBDIR = "reslot"
LABEL_FILE = "teacher_2f.jsonl"
#: Where the joined corpus lands, relative to ``$V420_DATA/<run_id>/``.
DATASET_DIR_NAME = "dataset"

#: A joined label is a *fresh two-frame* teacher query (T02d), not a legacy
#: slot-0 label and not a behaviour target.  The frozen
#: :data:`touhou_rl.v420.contracts.LABEL_SOURCES` tuple does not name it yet
#: (registered gap, PROGRESS §6.2), so this module keeps its own tuple and
#: reports the gap through :func:`contract_label_sources`.
LABEL_TEACHER_2F = "teacher_2f"
LABEL_NONE = "none"
LABEL_SOURCES_DATASET = (LABEL_TEACHER_2F, LABEL_NONE)

#: The two target kinds ``targets.jsonl`` keeps apart.
TARGET_EXECUTED = "executed"
TARGET_CHOSEN_VERIFIED = "chosen_verified"
TARGET_KINDS = (TARGET_EXECUTED, TARGET_CHOSEN_VERIFIED)

#: The decision frames a two-frame sample can be built from: four rendered
#: frames (``d-4..d-1``) *and* eight history decisions (``d-16..d-2``).
FIRST_DECISION_FRAME = max(C.FRAME_STACK, C.HISTORY_SPAN_FRAMES)
#: The 24 cold-start boundaries T02c excluded.  Excluded here too, never padded.
COLD_START_DECISION_FRAMES = tuple(
    range(0, FIRST_DECISION_FRAME, C.DECISION_FRAMES))

#: How ``obs/`` may point at T02c's planes.
OBS_MODES = ("link", "copy", "reference")

#: Cheapest-per-slot structural checks.  Every one is re-run while writing (a
#: non-empty result aborts the shard) and while self-checking the published
#: directory, so the corpus cannot be written under one rule and audited under
#: another.
CHECK_NAMES = (
    "contract_tags",
    "decision_span",
    "commit_frames",
    "obs_render_frames",
    "history_length",
    "history_frames",
    "history_no_future",
    "history_excludes_current",
    "executed_mask_roundtrip",
    "scores_length",
    "scores_finite",
    "verified_mask_length",
    "verified_count",
    "chosen_verified_argmax",
    "chosen_matches_teacher",
    "chosen_verified_flag",
    "label_source",
    "label_verified",
    "no_fabricated_verified",
    "provenance",
)

#: File / cross-record checks.  ``EXPLAINED_CHECKS`` is empty by construction: a
#: joined two-frame slot has no legacy excuse, so every violation is an
#: unexplained diff and must be zero for the corpus to be called usable.
FILE_CHECK_NAMES = (
    "join_missing_label",
    "join_orphan_label",
    "join_duplicate_label",
    "slot_id_order",
    "decision_frame_rule",
    "episode_seed",
    "targets_rows",
    "targets_separation",
    "obs_rows",
    "obs_shape_dtype",
    "obs_blank_play",
    "obs_blank_hud",
    "history_plane",
    "hash_chain",
    "hash_reconcile",
    "source_unchanged",
)
EXPLAINED_CHECKS: frozenset[str] = frozenset()


class Dataset2FError(RuntimeError):
    """The join cannot proceed: bad input, misaligned keys, refused path."""


# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class Dataset2FConfig:
    """Where to read the two halves, which seeds to join, and where it may go."""

    repo_root: str
    v420_data: str
    seeds: tuple[int, ...] = (10, 11, 12)
    run_id: str = "T04"
    corpus_run_id: str = "T02c"
    label_run_id: str = "T02d"
    obs_mode: str = "link"
    verify_obs: bool = True
    hash_planes: bool = True
    shard_key_template: str = "d1-s0d1-n3300-seed{seed}-shard"

    # -- derived paths -----------------------------------------------------
    @property
    def dataset_root(self) -> Path:
        return Path(self.v420_data) / self.run_id / DATASET_DIR_NAME

    def shard_key(self, seed: int) -> str:
        return self.shard_key_template.format(seed=int(seed))

    def corpus_slot_dir(self, shard_key: str) -> Path:
        return (Path(self.v420_data) / self.corpus_run_id / CORPUS_SUBDIR
                / str(shard_key) / CORPUS_SLOT_DIR_NAME)

    def label_dir(self, shard_key: str) -> Path:
        return Path(self.v420_data) / self.label_run_id / LABEL_SUBDIR / str(shard_key)

    def label_path(self, shard_key: str) -> Path:
        return self.label_dir(shard_key) / LABEL_FILE

    def dataset_dir(self, shard_key: str) -> Path:
        return self.dataset_root / str(shard_key)

    # -- validation --------------------------------------------------------
    def validate(self) -> None:
        """Refuse a configuration whose inputs or outputs break the rules."""

        for name in ("repo_root", "v420_data"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise Dataset2FError(
                    f"config.{name} must be a non-empty path, got {value!r}")
        for name in ("run_id", "corpus_run_id", "label_run_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or "/" in value:
                raise Dataset2FError(
                    f"config.{name} must be a plain directory name, got {value!r}")
        try:
            C.assert_seeds_allowed(self.seeds, "train")
        except C.ContractError as exc:
            raise Dataset2FError(f"seed partition: {exc}") from exc
        if self.obs_mode not in OBS_MODES:
            raise Dataset2FError(
                f"obs_mode {self.obs_mode!r} is not one of {OBS_MODES}")
        for path in (self.dataset_root, self.dataset_dir("x")):
            check_output_path(path, self.v420_data)
        normalised = str(self.dataset_root).replace("\\", "/")
        for marker in C.FORBIDDEN_OUTPUT_MARKERS:
            if marker in normalised:
                raise Dataset2FError(
                    f"output {self.dataset_root} lands on the legacy artefact "
                    f"marker {marker!r}; v4.2.0 writes only under {self.v420_data}")

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/config",
            "repo_root": self.repo_root,
            "v420_data": self.v420_data,
            "seeds": list(self.seeds),
            "run_id": self.run_id,
            "corpus_run_id": self.corpus_run_id,
            "label_run_id": self.label_run_id,
            "obs_mode": self.obs_mode,
            "verify_obs": bool(self.verify_obs),
            "hash_planes": bool(self.hash_planes),
            "dataset_root": str(self.dataset_root),
            "first_decision_frame": FIRST_DECISION_FRAME,
            "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
            "join_key": ["shard_key", "slot_id"],
            "target_kinds": list(TARGET_KINDS),
        }


def default_config(repo_root: str, *, seeds: Sequence[int] = (10, 11, 12)
                   ) -> Dataset2FConfig:
    """The asset-host configuration used by the T04 run scripts."""

    return Dataset2FConfig(
        repo_root=repo_root,
        v420_data=str(Path(repo_root) / ".tmp_v420_data"),
        seeds=tuple(int(seed) for seed in seeds),
    )


def config_from_json(path: str | Path) -> Dataset2FConfig:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise Dataset2FError(f"{path} must hold a JSON object")
    known = {field.name for field in dataclasses.fields(Dataset2FConfig)}
    unknown = sorted(set(payload) - known)
    if unknown:
        raise Dataset2FError(f"{path} has unknown config keys: {unknown}")
    values = dict(payload)
    if "seeds" in values:
        values["seeds"] = tuple(int(seed) for seed in values["seeds"])
    return Dataset2FConfig(**values)


def check_output_path(path: str | Path, v420_data: str | Path) -> Path:
    """Refuse an output outside ``v420_data`` or inside a legacy tree."""

    resolved = Path(path)
    normalised = str(resolved).replace("\\", "/")
    for marker in C.FORBIDDEN_OUTPUT_MARKERS:
        if marker in normalised:
            raise Dataset2FError(
                f"refusing to write {resolved}: it lands on the legacy artefact "
                f"marker {marker!r}")
    root = str(Path(v420_data)).replace("\\", "/").rstrip("/")
    if normalised != root and not normalised.startswith(root + "/"):
        raise Dataset2FError(
            f"refusing to write {resolved}: the joined corpus must live under "
            f"v420_data {v420_data}")
    return resolved


def contract_label_sources() -> dict[str, Any]:
    """Whether the frozen contract already names this dataset's label source."""

    unknown = [source for source in LABEL_SOURCES_DATASET
               if source not in C.LABEL_SOURCES]
    return {
        "contract_label_sources": list(C.LABEL_SOURCES),
        "dataset_label_sources": list(LABEL_SOURCES_DATASET),
        "unknown_to_contract": unknown,
        "note": (
            "a T02d label is a fresh per-slot two-frame teacher query; the frozen "
            "LABEL_SOURCES tuple names only the legacy slot-0/slot-1 cases, so this "
            "module registers the gap instead of editing contracts.py, and the "
            "dataset records its own label_source vocabulary"),
    }


# ---------------------------------------------------------------------------
# small readers
# ---------------------------------------------------------------------------
def sha256_file(path: str | Path) -> dict[str, Any]:
    """``{path, sha256, size}`` for an existing file; ``{}`` when absent."""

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
    }


def read_json(path: str | Path) -> dict[str, Any]:
    resolved = Path(path)
    if not resolved.is_file():
        raise Dataset2FError(f"{resolved} does not exist")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise Dataset2FError(f"{resolved} must hold a JSON object")
    return payload


def iter_jsonl(path: str | Path) -> Iterator[dict[str, Any]]:
    """Stream a JSONL file, refusing a malformed line instead of skipping it."""

    resolved = Path(path)
    if not resolved.is_file():
        raise Dataset2FError(f"{resolved} does not exist")
    with resolved.open("r", encoding="utf-8") as handle:
        for number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                continue
            try:
                payload = json.loads(text)
            except json.JSONDecodeError as exc:
                raise Dataset2FError(
                    f"{resolved}:{number} is not valid JSON: {exc}") from exc
            if not isinstance(payload, dict):
                raise Dataset2FError(f"{resolved}:{number} is not a JSON object")
            yield payload


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    resolved = Path(path)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    resolved.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8")
    return resolved


def write_jsonl_line(handle: Any, payload: Mapping[str, Any]) -> None:
    handle.write(json.dumps(payload, ensure_ascii=False, separators=(",", ":")))
    handle.write("\n")


# ---------------------------------------------------------------------------
# the action geometry this module re-derives (never trusts)
# ---------------------------------------------------------------------------
def slot_id_for(decision_frame: int) -> int:
    """``decision_frame -> slot_id`` under the corpus numbering (slot 0 = frame 16)."""

    frame = int(decision_frame)
    if frame < 0 or frame % C.DECISION_FRAMES:
        raise Dataset2FError(
            f"decision frame {decision_frame!r} is not a two-frame slot boundary")
    return (frame - FIRST_DECISION_FRAME) // C.DECISION_FRAMES


def decision_frame_for(slot_id: int) -> int:
    return FIRST_DECISION_FRAME + int(slot_id) * C.DECISION_FRAMES


def history_window(decision_frame: int) -> tuple[int, ...]:
    """The eight executed decision frames of a slot (``d-16, d-14, ..., d-2``)."""

    return C.history_frames_for(decision_frame)


def obs_window(decision_frame: int) -> tuple[int, ...]:
    """The four rendered frames of a slot (``d-4, ..., d-1``)."""

    return tuple(range(decision_frame - C.FRAME_STACK, decision_frame))


def history_onehot(actions: Sequence[int]) -> np.ndarray:
    """``(8,18)`` uint8 one-hot, oldest first — byte-identical to ``rebuild``."""

    C.check_history_length(actions)
    plane = np.zeros((C.ACTION_HISTORY, C.N_MOVE_FOCUS), dtype=np.uint8)
    for row, cand in enumerate(actions):
        plane[row, int(cand)] = 1
    return plane


def choose_verified(scores: Sequence[float], verified_mask: Sequence[int]
                    ) -> tuple[int | None, float | None]:
    """Argmax over the **verified** candidates only, lowest index on a tie.

    A slot with no verified candidate returns ``(None, None)``: the caller must
    record ``chosen_verified=false`` rather than fall back to the best unverified
    action, because an unverified action is not a verification target.
    """

    values = [float(value) for value in scores]
    flags = [bool(value) for value in verified_mask]
    if len(values) != len(flags):
        raise Dataset2FError(
            f"scores ({len(values)}) and verified_mask ({len(flags)}) differ in "
            f"length")
    verified = [index for index, flag in enumerate(flags) if flag]
    if not verified:
        return None, None
    best = max(values[index] for index in verified)
    for index in verified:
        if values[index] >= best - 1e-9:
            return int(index), float(values[index])
    return None, None  # pragma: no cover - unreachable, the max is in the list


def decode_executed(slot: Mapping[str, Any]) -> tuple[int, int, int]:
    """``(cand, bomb, mask)`` of a T02c slot, checked against the frozen table."""

    try:
        cand = slot.get("cand")
        bomb = slot.get("bomb", 0)
        mask = slot.get("mask")
        decoded = C.mask_to_cand(int(mask))
        if decoded != (int(cand), int(bomb)):
            raise Dataset2FError(
                f"mask 0x{int(mask):04x} decodes to {decoded}, not to "
                f"(cand={cand}, bomb={bomb})")
        if C.cand_to_mask(int(cand), int(bomb)) != int(mask):
            raise Dataset2FError(
                f"cand_to_mask({cand}, {bomb}) != {mask}")
    except C.ContractError as exc:
        raise Dataset2FError(f"executed action violates the contract: {exc}") from exc
    return int(cand), int(bomb), int(mask)


# ---------------------------------------------------------------------------
# the join
# ---------------------------------------------------------------------------
def build_dataset_record(*, corpus_slot: Mapping[str, Any], label: Mapping[str, Any],
                         shard_key: str) -> dict[str, Any]:
    """Join one T02c slot with its T02d label; raises on any disagreement.

    The key is ``(shard_key, slot_id)`` and every field that describes the *same*
    decision is cross-checked: ``decision_frame``, the executed candidate, the
    observed render frames, the history window, and the two state hashes the
    label carries.  A row pair that agrees on ``slot_id`` but not on
    ``decision_frame`` is refused — that is exactly the "join by line number"
    failure this module exists to make impossible.
    """

    slot_id = corpus_slot.get("slot_id")
    if isinstance(slot_id, bool) or not isinstance(slot_id, int) or slot_id < 0:
        raise Dataset2FError(f"corpus slot_id {slot_id!r} is not a non-negative int")
    frame = corpus_slot.get("decision_frame")
    if isinstance(frame, bool) or not isinstance(frame, int):
        raise Dataset2FError(f"slot {slot_id}: decision_frame {frame!r} is not an int")
    if frame != decision_frame_for(slot_id):
        raise Dataset2FError(
            f"slot {slot_id}: decision_frame {frame} != the corpus numbering's "
            f"{decision_frame_for(slot_id)}")
    if frame < FIRST_DECISION_FRAME:
        raise Dataset2FError(
            f"slot {slot_id}: decision_frame {frame} is a cold-start boundary "
            f"(< {FIRST_DECISION_FRAME}); the corpus must not emit it")

    # -- the (shard_key, slot_id) key, both halves -------------------------
    label_id = label.get("slot_id")
    if label_id != slot_id:
        raise Dataset2FError(
            f"join key mismatch: corpus slot_id {slot_id} vs label slot_id "
            f"{label_id!r} in {shard_key}")
    label_key = (label.get("corpus") or {}).get("key")
    if label_key != shard_key:
        raise Dataset2FError(
            f"join key mismatch: slot {slot_id} of {shard_key} was labelled under "
            f"shard key {label_key!r}")
    label_frame = label.get("decision_frame")
    if label_frame != frame:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: decision_frame {frame} in the corpus "
            f"but {label_frame!r} in the label file; the two halves do not describe "
            f"the same instant")
    if label.get("emitted") is not True:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: the label is marked emitted="
            f"{label.get('emitted')!r}; a cold-start boundary has no observation")
    if label.get("episode_seed") != corpus_slot.get("episode_seed"):
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: episode_seed "
            f"{corpus_slot.get('episode_seed')!r} in the corpus vs "
            f"{label.get('episode_seed')!r} in the label")

    # -- the executed action (corpus is authoritative, label must agree) ----
    cand, bomb, mask = decode_executed(corpus_slot)
    executed = label.get("executed") or {}
    if (executed.get("cand"), executed.get("bomb", 0), executed.get("mask")) != (
            cand, bomb, mask):
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: the label's executed action "
            f"({executed.get('cand')!r}, {executed.get('bomb')!r}, "
            f"{executed.get('mask')!r}) != the corpus's ({cand}, {bomb}, {mask})")
    if executed.get("source") != "step_frames":
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: the label's executed action does not "
            f"come from step_frames (source={executed.get('source')!r})")

    # -- observation / history windows -------------------------------------
    try:
        C.check_decision_span(frame, C.DECISION_FRAMES)
        C.check_contiguous_render_frames(corpus_slot.get("obs_render_frames") or (),
                                         frame)
        history = C.check_history_length(corpus_slot.get("history") or ())
        window = C.check_history_frames(corpus_slot.get("history_frames") or (), frame)
        C.check_no_future(window, frame)
        C.check_history_excludes_current(history, cand, history_frames=window,
                                         decision_frame=frame)
    except C.ContractError as exc:
        raise Dataset2FError(f"slot {slot_id} of {shard_key}: {exc}") from exc
    if tuple(corpus_slot.get("obs_render_frames") or ()) != obs_window(frame):
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: obs_render_frames "
            f"{corpus_slot.get('obs_render_frames')} != {list(obs_window(frame))}")
    if tuple(corpus_slot.get("history_frames") or ()) != history_window(frame):
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: history_frames "
            f"{corpus_slot.get('history_frames')} != {list(history_window(frame))}")

    # -- the teacher label ---------------------------------------------------
    scores = label.get("scores")
    verified = label.get("verified_mask")
    if not isinstance(scores, list) or len(scores) != C.N_MOVE_FOCUS:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: scores must be "
            f"{C.N_MOVE_FOCUS} numbers, got "
            f"{None if scores is None else len(scores)}")
    if not isinstance(verified, list) or len(verified) != C.N_MOVE_FOCUS:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: verified_mask must be "
            f"{C.N_MOVE_FOCUS} flags, got "
            f"{None if verified is None else len(verified)}")
    score_values = [float(value) for value in scores]
    if not all(np.isfinite(value) for value in score_values):
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: scores are not all finite")
    flag_values = [1 if bool(value) else 0 for value in verified]
    verified_count = int(sum(flag_values))
    if label.get("verified_count") != verified_count:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: verified_count "
            f"{label.get('verified_count')!r} != the mask's {verified_count}")

    chosen, chosen_score = choose_verified(score_values, flag_values)
    chosen_verified = chosen is not None
    teacher_chosen = label.get("chosen")
    if teacher_chosen != chosen:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: the verified-argmax rule gives "
            f"chosen={chosen} but the label records chosen={teacher_chosen!r} "
            f"(verified candidates {[i for i, flag in enumerate(flag_values) if flag]})")
    if bool(label.get("chosen_verified")) is not chosen_verified:
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: chosen_verified="
            f"{label.get('chosen_verified')!r} but the verified argmax is "
            f"{chosen!r}")
    teacher_bomb = label.get("bomb")
    if teacher_bomb not in (0, 1):
        raise Dataset2FError(
            f"slot {slot_id} of {shard_key}: teacher bomb {teacher_bomb!r} is not "
            f"a binary channel")

    # -- hashes: the two halves must describe the same trajectory ----------
    hash_pre = str(label.get("hash_pre") or "").strip().lower()
    hash_post = str(label.get("hash_post") or "").strip().lower()
    for name, value in (("hash_pre", hash_pre), ("hash_post", hash_post)):
        if len(value) != 16 or any(char not in "0123456789abcdef" for char in value):
            raise Dataset2FError(
                f"slot {slot_id} of {shard_key}: {name} {value!r} is not a 16-hex "
                f"state hash")

    provenance = {
        "join_key": {"shard_key": str(shard_key), "slot_id": int(slot_id)},
        "corpus": {
            "slot_id": int(slot_id),
            "decision_frame": int(frame),
            "obs_row": int((corpus_slot.get("corpus") or {}).get("obs_row", -1)),
            "block_index": int(corpus_slot.get("block_index", -1)),
            "slot_in_block": int(corpus_slot.get("slot_in_block", -1)),
            "label_source": str(corpus_slot.get("label_source")),
            "label_verified": bool(corpus_slot.get("label_verified")),
        },
        "label": {
            "slot_id": int(label_id),
            "decision_frame": int(label_frame),
            "teacher_profile_sha256": (label.get("teacher") or {}).get(
                "profile_sha256"),
            "margin": (None if label.get("margin") is None
                       else float(label["margin"])),
        },
    }
    payload: dict[str, Any] = {
        "schema": SCHEMA + "/slot",
        "dataset_version": DATASET_VERSION,
        "contract": C.CONTRACT_VERSION,
        "obs_contract": C.OBS_CONTRACT,
        "action_contract": C.ACTION_CONTRACT,
        "shard_key": str(shard_key),
        "episode_seed": int(corpus_slot.get("episode_seed")),
        "slot_id": int(slot_id),
        "decision_frame": int(frame),
        "commit_frames": [int(value) for value in C.decision_span(frame)],
        "duration_frames": C.DECISION_FRAMES,
        "obs_render_frames": [int(value) for value in obs_window(frame)],
        "history_frames": [int(value) for value in history_window(frame)],
        "history": [int(value) for value in history],
        # -- the action the corpus executed (a BC target) ------------------
        "executed_cand": int(cand),
        "bomb": int(bomb),
        "mask": int(mask),
        "executed": {"cand": int(cand), "bomb": int(bomb), "mask": int(mask),
                     "source": "step_frames"},
        # -- the per-slot teacher label (a verification target) ------------
        "scores": [round(float(value), 6) for value in score_values],
        "verified_mask": [int(value) for value in flag_values],
        "verified_count": verified_count,
        "chosen": chosen,
        "chosen_verified": bool(chosen_verified),
        "chosen_score": (None if chosen_score is None
                         else round(float(chosen_score), 6)),
        "teacher_bomb": int(teacher_bomb),
        "margin": (None if label.get("margin") is None else float(label["margin"])),
        "label_source": LABEL_TEACHER_2F,
        "label_verified": bool(verified_count >= 1),
        # -- replay provenance shared by both halves ----------------------
        "hash_pre": hash_pre,
        "hash_post": hash_post,
        "obs": {
            "play": PLAY_FILE,
            "hud": HUD_FILE,
            "act_hist": ACT_HIST_FILE,
            "row": int((corpus_slot.get("corpus") or {}).get("obs_row", -1)),
            "hud_frame": int(frame) - 1,
        },
        "provenance": provenance,
    }
    return payload


def check_dataset_record(payload: Mapping[str, Any]) -> dict[str, str]:
    """Run every per-slot check on one joined record; return ``{check: error}``.

    One implementation, used by the writer (where a non-empty result aborts the
    shard) and by :func:`self_check_dataset` (where it is counted), so the corpus
    cannot be written under one rule and audited under another.
    """

    errors: dict[str, str] = {}

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except (Dataset2FError, C.ContractError) as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    def expect(condition: Any, message: str) -> None:
        if not condition:
            raise Dataset2FError(message)

    frame = payload.get("decision_frame")
    slot_id = payload.get("slot_id")
    run("contract_tags", lambda: expect(
        payload.get("contract") == C.CONTRACT_VERSION
        and payload.get("obs_contract") == C.OBS_CONTRACT
        and payload.get("action_contract") == C.ACTION_CONTRACT
        and payload.get("dataset_version") == DATASET_VERSION,
        "the record does not carry the v4.2.0 contract tags and the dataset version"))
    run("decision_span", lambda: C.check_decision_span(frame,
                                                       payload.get("duration_frames")))
    run("commit_frames", lambda: expect(
        tuple(payload.get("commit_frames") or ()) == C.decision_span(frame),
        f"commit_frames {payload.get('commit_frames')} != {C.decision_span(frame)}"))
    run("obs_render_frames", lambda: expect(
        tuple(payload.get("obs_render_frames") or ()) == obs_window(frame),
        f"obs_render_frames {payload.get('obs_render_frames')} != "
        f"{list(obs_window(frame))}"))
    run("history_length", lambda: C.check_history_length(payload.get("history") or ()))
    run("history_frames", lambda: expect(
        tuple(payload.get("history_frames") or ()) == history_window(frame),
        f"history_frames {payload.get('history_frames')} != {list(history_window(frame))}"))
    run("history_no_future", lambda: C.check_no_future(
        payload.get("history_frames") or (), frame))
    run("history_excludes_current", lambda: C.check_history_excludes_current(
        payload.get("history") or (), payload.get("executed_cand"),
        history_frames=payload.get("history_frames") or (), decision_frame=frame))
    run("executed_mask_roundtrip", lambda: expect(
        C.mask_to_cand(payload.get("mask")) == (payload.get("executed_cand"),
                                                payload.get("bomb"))
        and C.cand_to_mask(payload.get("executed_cand"), payload.get("bomb"))
        == payload.get("mask"),
        f"mask {payload.get('mask')!r} is not the round trip of "
        f"(cand={payload.get('executed_cand')!r}, bomb={payload.get('bomb')!r})"))
    run("scores_length", lambda: expect(
        isinstance(payload.get("scores"), list)
        and len(payload["scores"]) == C.N_MOVE_FOCUS,
        f"scores must be {C.N_MOVE_FOCUS} numbers, got "
        f"{None if payload.get('scores') is None else len(payload['scores'])}"))
    run("scores_finite", lambda: expect(
        all(isinstance(value, (int, float)) and not isinstance(value, bool)
            and np.isfinite(float(value))
            for value in (payload.get("scores") or ())),
        "a score is not a finite number"))
    run("verified_mask_length", lambda: expect(
        isinstance(payload.get("verified_mask"), list)
        and len(payload["verified_mask"]) == C.N_MOVE_FOCUS
        and all(value in (0, 1, False, True)
                for value in payload["verified_mask"]),
        f"verified_mask must be {C.N_MOVE_FOCUS} 0/1 flags, got "
        f"{payload.get('verified_mask')!r}"))
    run("verified_count", lambda: expect(
        payload.get("verified_count") == sum(
            1 for value in (payload.get("verified_mask") or ()) if value),
        f"verified_count {payload.get('verified_count')!r} != the mask's count"))
    run("chosen_verified_argmax", lambda: _check_chosen(payload, expect))
    run("chosen_matches_teacher", lambda: expect(
        payload.get("chosen") == payload.get("provenance", {})
        .get("label", {}).get("teacher_chosen", payload.get("chosen")),
        "the record's chosen disagrees with the teacher's recorded choice"))
    run("chosen_verified_flag", lambda: expect(
        isinstance(payload.get("chosen_verified"), bool)
        and payload["chosen_verified"] is (payload.get("chosen") is not None),
        f"chosen_verified {payload.get('chosen_verified')!r} disagrees with "
        f"chosen {payload.get('chosen')!r}"))
    run("label_source", lambda: expect(
        payload.get("label_source") in LABEL_SOURCES_DATASET,
        f"label_source {payload.get('label_source')!r} not in "
        f"{LABEL_SOURCES_DATASET}"))
    run("label_verified", lambda: expect(
        isinstance(payload.get("label_verified"), bool)
        and payload["label_verified"] is (int(payload.get("verified_count") or 0) >= 1),
        "label_verified must be true exactly when the label verifies at least one "
        "candidate"))
    run("no_fabricated_verified", lambda: expect(
        payload.get("label_source") != LABEL_NONE
        or (payload.get("chosen") is None
            and payload.get("chosen_verified") is False),
        "a label-less slot carries a verified target"))
    run("provenance", lambda: expect(
        (payload.get("provenance") or {}).get("join_key")
        == {"shard_key": payload.get("shard_key"), "slot_id": slot_id}
        and (payload.get("provenance") or {}).get("corpus", {}).get("decision_frame")
        == frame
        and (payload.get("provenance") or {}).get("label", {}).get("decision_frame")
        == frame,
        "the provenance block does not record the (shard_key, slot_id) key that "
        "was joined"))
    return errors


def _check_chosen(payload: Mapping[str, Any], expect: Callable[[Any, str], None]) -> None:
    """``chosen`` must be the verified-set argmax (``null`` when there is none)."""

    scores = [float(value) for value in (payload.get("scores") or ())]
    flags = [1 if bool(value) else 0 for value in (payload.get("verified_mask") or ())]
    if len(scores) != len(flags):
        raise Dataset2FError(
            f"scores ({len(scores)}) and verified_mask ({len(flags)}) differ in "
            f"length")
    expected, _score = choose_verified(scores, flags)
    expect(payload.get("chosen") == expected,
           f"chosen {payload.get('chosen')!r} is not the verified-set argmax "
           f"{expected!r}")
    if expected is not None:
        expect(bool(flags[expected]), "the verified argmax is not flagged verified")
        best = max(scores[index] for index, flag in enumerate(flags) if flag)
        expect(scores[expected] >= best - 1e-9,
               f"scores[chosen={expected}] = {scores[expected]} is below the best "
               f"verified score {best}")


# ---------------------------------------------------------------------------
# targets: the two target kinds, kept apart
# ---------------------------------------------------------------------------
def build_targets_record(record: Mapping[str, Any]) -> dict[str, Any]:
    """One ``targets.jsonl`` row: the executed target next to the verified one."""

    chosen = record.get("chosen")
    return {
        "schema": SCHEMA + "/target",
        "dataset_version": DATASET_VERSION,
        "shard_key": record.get("shard_key"),
        "episode_seed": record.get("episode_seed"),
        "slot_id": record.get("slot_id"),
        "decision_frame": record.get("decision_frame"),
        "executed_cand": record.get("executed_cand"),
        "chosen_verified_cand": chosen,
        "chosen_verified": bool(record.get("chosen_verified")),
        "bomb": record.get("bomb"),
    }


def check_targets_record(payload: Mapping[str, Any],
                         record: Mapping[str, Any]) -> dict[str, str]:
    """The two targets must be the record's own values and never swapped."""

    errors: dict[str, str] = {}

    def expect(condition: Any, message: str) -> None:
        if not condition:
            raise Dataset2FError(message)

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except (Dataset2FError, C.ContractError) as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    run("targets_key", lambda: expect(
        payload.get("slot_id") == record.get("slot_id")
        and payload.get("shard_key") == record.get("shard_key"),
        f"targets row ({payload.get('shard_key')}, {payload.get('slot_id')}) does "
        f"not belong to slot ({record.get('shard_key')}, {record.get('slot_id')})"))
    run("targets_separation", lambda: expect(
        payload.get("executed_cand") == record.get("executed_cand")
        and "executed_cand" in payload
        and payload.get("chosen_verified_cand") == record.get("chosen")
        and payload.get("chosen_verified") is bool(record.get("chosen_verified"))
        and payload.get("bomb") == record.get("bomb"),
        "the two targets in targets.jsonl are not the record's own executed "
        "action and verified teacher action"))
    run("targets_domain", lambda: expect(
        _is_cand(payload.get("executed_cand"))
        and (payload.get("chosen_verified_cand") is None
             or _is_cand(payload.get("chosen_verified_cand")))
        and payload.get("bomb") in (0, 1),
        f"a target leaves the candidate domain: executed="
        f"{payload.get('executed_cand')!r}, verified="
        f"{payload.get('chosen_verified_cand')!r}"))
    run("targets_consistency", lambda: expect(
        (payload.get("chosen_verified") is True)
        is (payload.get("chosen_verified_cand") is not None),
        "chosen_verified and chosen_verified_cand disagree: an unverified slot "
        "must not carry a verified target and a verified one must not lose it"))
    return errors


def _is_cand(value: Any) -> bool:
    return (isinstance(value, int) and not isinstance(value, bool)
            and 0 <= int(value) < C.N_MOVE_FOCUS)


def target_vector(records: Sequence[Mapping[str, Any]], kind: str) -> np.ndarray:
    """``int64 (N,)`` target for one of :data:`TARGET_KINDS`, fail-closed.

    ``kind="chosen_verified"`` refuses to substitute the executed action for a
    slot that has no verified candidate: the caller must filter those rows out
    (or choose the executed target), never paper over them.
    """

    if kind not in TARGET_KINDS:
        raise Dataset2FError(f"target kind {kind!r} is not one of {TARGET_KINDS}")
    values = np.empty(len(records), dtype=np.int64)
    for index, record in enumerate(records):
        if kind == TARGET_EXECUTED:
            value = record.get("executed_cand")
        else:
            if record.get("chosen_verified") is not True:
                raise Dataset2FError(
                    f"slot {record.get('slot_id')} of {record.get('shard_key')} has "
                    f"no verified candidate; it cannot be a 'chosen_verified' target "
                    f"(filter it out or use the executed target)")
            value = record.get("chosen_verified_cand", record.get("chosen"))
        if not _is_cand(value):
            raise Dataset2FError(
                f"slot {record.get('slot_id')} of {record.get('shard_key')}: target "
                f"{value!r} for kind {kind!r} is outside [0, {C.N_MOVE_FOCUS})")
        values[index] = int(value)
    return values


# ---------------------------------------------------------------------------
# observation planes
# ---------------------------------------------------------------------------
def open_corpus_planes(slot_dir: str | Path) -> dict[str, np.ndarray]:
    """Read-only ``mmap`` of T02c's three planes, shape/dtype checked."""

    root = Path(slot_dir)
    expected = {
        "play": (root / PLAY_FILE, (C.FRAME_STACK, *C.PLAY_SHAPE)),
        "hud": (root / HUD_FILE, C.HUD_SHAPE),
        "act_hist": (root / ACT_HIST_FILE, (C.ACTION_HISTORY, C.N_MOVE_FOCUS)),
    }
    planes: dict[str, np.ndarray] = {}
    for name, (path, shape) in expected.items():
        if not path.is_file():
            raise Dataset2FError(f"{path} does not exist")
        array = np.load(path, mmap_mode="r")
        if array.dtype != np.uint8:
            raise Dataset2FError(f"{path} has dtype {array.dtype}, expected uint8")
        if array.ndim != len(shape) + 1 or tuple(array.shape[1:]) != tuple(shape):
            raise Dataset2FError(
                f"{path} has shape {tuple(array.shape)}, expected (N,*{tuple(shape)})")
        planes[name] = array
    lengths = {name: int(array.shape[0]) for name, array in planes.items()}
    if len(set(lengths.values())) != 1:
        raise Dataset2FError(f"{slot_dir}: the three planes disagree in length: "
                             f"{lengths}")
    return planes


def open_dataset_planes(dataset_dir: str | Path) -> dict[str, np.ndarray]:
    """Read-only ``mmap`` of a joined dataset's ``obs/`` planes."""

    return open_corpus_planes(Path(dataset_dir))


def _link_planes(source_dir: Path, target_dir: Path, mode: str) -> list[dict[str, Any]]:
    """Materialise ``obs/`` as links, copies, or a reference manifest.

    ``source_dir`` is the T02c slot directory and ``target_dir`` the joined shard
    directory; the plane names already carry the ``obs/`` prefix.
    """

    files: list[dict[str, Any]] = []
    for name in (PLAY_FILE, HUD_FILE, ACT_HIST_FILE):
        source = Path(source_dir) / name
        target = Path(target_dir) / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.exists() or target.is_symlink():
            target.unlink()
        entry: dict[str, Any] = {"name": name, "source": str(source)}
        if mode == "link":
            relative = os.path.relpath(source, target.parent)
            try:
                os.symlink(relative, target)
                entry.update({"kind": "symlink", "target": relative})
            except OSError:
                try:
                    os.symlink(str(source), target)
                    entry.update({"kind": "symlink", "target": str(source)})
                except OSError:
                    # No symlink privilege on this filesystem (Windows without
                    # developer mode).  A copy is byte-identical and still not a
                    # re-encoding, so fall back to it and record why.
                    shutil.copy2(source, target)
                    entry.update({"kind": "copy", "fallback_from": "link",
                                  "reason": "symlink refused by the filesystem"})
        elif mode == "copy":
            shutil.copy2(source, target)
            entry.update({"kind": "copy"})
        else:
            entry.update({"kind": "reference"})
        files.append(entry)
    write_json(Path(target_dir) / OBS_SOURCE_FILE, {
        "schema": SCHEMA + "/obs-source",
        "mode": mode,
        "corpus_slot_dir": str(source_dir),
        "note": (
            "the planes are T02c's own .npy files; link/copy/reference is a "
            "placement choice and never a re-encoding"),
        "files": files,
    })
    return files


# ---------------------------------------------------------------------------
# self-check
# ---------------------------------------------------------------------------
def _source_files(meta: Mapping[str, Any]) -> list[dict[str, str]]:
    """The ``(path, sha256)`` pairs the build recorded for its two inputs."""

    source = meta.get("source") or {}
    pairs: list[dict[str, str]] = []
    for block_name, hash_field, path_field in (
            ("corpus", "slot_file_sha256", "slot_file"),
            ("corpus", "meta_sha256", "meta_path"),
            ("labels", "label_file_sha256", "label_file"),
            ("labels", "meta_sha256", "meta_path")):
        block = source.get(block_name) or {}
        digest = block.get(hash_field)
        path = block.get(path_field)
        if isinstance(digest, str) and len(digest) == 64 and isinstance(path, str):
            pairs.append({"path": path, "sha256": digest})
    return pairs


def self_check_dataset(dataset_dir: str | Path, *, verify_obs: bool = True,
                       max_samples: int = 3,
                       source_metas: Mapping[str, Any] | None = None,
                       chunk_rows: int = 256) -> dict[str, Any]:
    """Re-validate a written shard with the same checks the writer used.

    Beyond the per-slot contract checks it binds each record to the plane row it
    indexes (``act_hist`` must be the one-hot of the record's own ``history``, no
    stored row may be blank), verifies the per-slot state-hash chain, checks that
    ``targets.jsonl`` still carries the record's own two targets, and reconciles
    the HASH totals against the recorded T02C / T02D meta numbers.
    """

    root = Path(dataset_dir)
    meta_path = root / META_FILE
    if not meta_path.is_file():
        raise Dataset2FError(f"{meta_path} does not exist")
    meta = read_json(meta_path)
    if source_metas is None:
        source_metas = {}
        for key in ("corpus", "labels"):
            recorded = (meta.get("source") or {}).get(key) or {}
            path = recorded.get("meta_path")
            source_metas[key] = (read_json(path) if path and Path(path).is_file()
                                 else {})

    planes = open_dataset_planes(root)
    counts: Counter[str] = Counter()
    samples: dict[str, list[dict[str, Any]]] = {}
    checked: Counter[str] = Counter()

    def note(name: str, detail: Mapping[str, Any]) -> None:
        counts[name] += 1
        remember(name, detail)

    def remember(name: str, detail: Mapping[str, Any]) -> None:
        bucket = samples.setdefault(name, [])
        if len(bucket) < max_samples:
            bucket.append(dict(detail))

    records = list(iter_jsonl(root / SLOT_FILE))
    targets = list(iter_jsonl(root / TARGETS_FILE))
    rows = len(records)
    if len(targets) != len(records):
        note("targets_rows", {"records": len(records), "targets": len(targets)})

    # -- per-slot contract checks -----------------------------------------
    seeds: set[int] = set()
    previous_frame: int | None = None
    previous_post: str | None = None
    sources: Counter[str] = Counter()
    verified_flags = 0
    hash_pairs = 0
    for index, payload in enumerate(records):
        for name, error in check_dataset_record(payload).items():
            note(name, {"row": index, "slot_id": payload.get("slot_id"),
                        "error": error})
        for name in CHECK_NAMES:
            checked[name] += 1
        checked["slot_id_order"] += 1
        checked["decision_frame_rule"] += 1
        checked["episode_seed"] += 1
        if payload.get("slot_id") != index:
            note("slot_id_order", {"row": index, "slot_id": payload.get("slot_id")})
        frame = payload.get("decision_frame")
        if frame != decision_frame_for(index):
            note("decision_frame_rule",
                 {"row": index, "decision_frame": frame,
                  "expected": decision_frame_for(index)})
        if previous_frame is not None and frame != previous_frame + C.DECISION_FRAMES:
            note("decision_frame_rule",
                 {"row": index, "decision_frame": frame, "previous": previous_frame})
        previous_frame = frame
        seeds.add(int(payload.get("episode_seed", -1)))
        sources[str(payload.get("label_source"))] += 1
        verified_flags += int(payload.get("verified_count") or 0)
        pre = str(payload.get("hash_pre") or "")
        post = str(payload.get("hash_post") or "")
        if len(pre) == 16 and len(post) == 16:
            hash_pairs += 1
        if previous_post is not None and pre != previous_post:
            note("hash_chain", {"row": index, "slot_id": payload.get("slot_id"),
                                "hash_pre": pre, "previous_hash_post": previous_post})
        previous_post = post

    if len(seeds) > 1:
        note("episode_seed", {"seeds": sorted(seeds)})
    expected_seed = (meta.get("counts") or {}).get("seed")
    if expected_seed is not None and seeds != {int(expected_seed)}:
        note("episode_seed", {"recorded": expected_seed, "found": sorted(seeds)})

    # -- the join's own coverage, re-derived from the published records ----
    slot_ids = [record.get("slot_id") for record in records]
    if len(set(slot_ids)) != len(slot_ids):
        note("join_duplicate_label", {
            "duplicates": len(slot_ids) - len(set(slot_ids))})
    checked["join_duplicate_label"] += 1
    recorded_counts = meta.get("counts") or {}
    if (recorded_counts.get("corpus_rows") is not None
            and int(recorded_counts["corpus_rows"]) != rows):
        note("join_missing_label", {"corpus_rows": recorded_counts["corpus_rows"],
                                    "rows": rows})
    checked["join_missing_label"] += 1
    if (recorded_counts.get("label_rows_emitted") is not None
            and int(recorded_counts["label_rows_emitted"]) != rows):
        note("join_orphan_label", {"label_rows_emitted":
                                   recorded_counts["label_rows_emitted"],
                                   "rows": rows})
    checked["join_orphan_label"] += 1

    # -- targets ---------------------------------------------------------
    if len(targets) == len(records):
        for index, (payload, target) in enumerate(zip(records, targets)):
            for name, error in check_targets_record(target, payload).items():
                note(name, {"row": index, "slot_id": payload.get("slot_id"),
                            "error": error})
            for name in ("targets_key", "targets_separation", "targets_domain",
                         "targets_consistency"):
                checked[name] += 1
        checked["targets_rows"] += 1

    # -- planes ----------------------------------------------------------
    lengths = {name: int(array.shape[0]) for name, array in planes.items()}
    if set(lengths.values()) != {rows}:
        note("obs_rows", {"records": rows, "planes": lengths})
    checked["obs_rows"] += 1
    expected_shapes = {
        "play": (C.FRAME_STACK, *C.PLAY_SHAPE),
        "hud": C.HUD_SHAPE,
        "act_hist": (C.ACTION_HISTORY, C.N_MOVE_FOCUS),
    }
    for name, shape in expected_shapes.items():
        array = planes[name]
        if array.dtype != np.uint8 or tuple(array.shape[1:]) != tuple(shape):
            note("obs_shape_dtype", {"plane": name, "dtype": str(array.dtype),
                                     "shape": tuple(array.shape)})
        checked["obs_shape_dtype"] += 1
    if verify_obs and lengths.get("play") == rows:
        blank_play = blank_hud = history_mismatch = 0
        for start in range(0, rows, max(1, int(chunk_rows))):
            stop = min(rows, start + max(1, int(chunk_rows)))
            play = np.asarray(planes["play"][start:stop])
            hud = np.asarray(planes["hud"][start:stop])
            hist = np.asarray(planes["act_hist"][start:stop])
            blank_play += int(sum(1 for row in play if not row.any()))
            blank_hud += int(sum(1 for row in hud if not row.any()))
            for offset, row in enumerate(hist):
                payload = records[start + offset]
                if not np.array_equal(np.asarray(row),
                                      history_onehot(payload.get("history") or ())):
                    history_mismatch += 1
                    remember("history_plane", {"row": start + offset,
                                               "history": payload.get("history")})
        if blank_play:
            note("obs_blank_play", {"rows": blank_play})
        if blank_hud:
            note("obs_blank_hud", {"rows": blank_hud})
        checked["obs_blank_play"] += 1
        checked["obs_blank_hud"] += 1
        checked["history_plane"] += rows
        if history_mismatch:
            note("history_plane", {"mismatches": history_mismatch})

    # -- HASH reconciliation against both source metas -------------------
    def hash_block(payload: Mapping[str, Any]) -> dict[str, Any]:
        keys = ("hash_post_checks", "hash_post_equal", "hash_pre_checks",
                "frame_hashes_observed", "mismatches", "reset_hash_matches_first_pre")
        return {key: payload.get(key) for key in keys if key in payload}

    corpus_hash = hash_block((source_metas.get("corpus") or {}).get("hash") or {})
    label_hash = hash_block((source_metas.get("labels") or {}).get("hash") or {})
    recorded = (meta.get("hash") or {})
    problems: list[str] = []
    if hash_pairs != rows:
        problems.append(f"only {hash_pairs} of {rows} slots carry a hash pair")
    for name, block in (("corpus", corpus_hash), ("labels", label_hash)):
        if not block:
            problems.append(f"{name} meta has no hash block")
            continue
        post_checks = block.get("hash_post_checks")
        if post_checks is None:
            problems.append(f"{name} meta records no hash_post_checks")
        if block.get("mismatches") not in (None, 0):
            problems.append(f"{name} meta records {block.get('mismatches')} HASH "
                            f"mismatches")
        if block.get("hash_post_equal") is not None and (
                block.get("hash_post_equal") != post_checks):
            problems.append(f"{name} meta: hash_post_equal "
                            f"{block.get('hash_post_equal')} != hash_post_checks "
                            f"{post_checks}")
        if block.get("reset_hash_matches_first_pre") is False:
            problems.append(f"{name} meta: the RESET hash does not match the first "
                            f"row's hash_pre")
    if recorded.get("corpus_hash_post_checks") != corpus_hash.get("hash_post_checks"):
        problems.append(
            f"the dataset meta records corpus hash_post_checks "
            f"{recorded.get('corpus_hash_post_checks')!r}, the corpus meta says "
            f"{corpus_hash.get('hash_post_checks')!r}")
    if recorded.get("label_hash_post_checks") != label_hash.get("hash_post_checks"):
        problems.append(
            f"the dataset meta records label hash_post_checks "
            f"{recorded.get('label_hash_post_checks')!r}, the label meta says "
            f"{label_hash.get('hash_post_checks')!r}")
    if problems:
        for problem in problems:
            note("hash_reconcile", {"error": problem})
    checked["hash_reconcile"] += 1
    checked["hash_chain"] += rows

    # -- the inputs must be the bytes the build recorded -------------------
    for entry in _source_files(meta):
        actual = sha256_file(entry["path"]).get("sha256")
        if actual != entry["sha256"]:
            note("source_unchanged", {"path": entry["path"],
                                      "recorded": entry["sha256"],
                                      "actual": actual})
        checked["source_unchanged"] += 1
    if not _source_files(meta):
        note("source_unchanged", {"error": "the meta records no source file hash"})
        checked["source_unchanged"] += 1

    violations = int(sum(counts.values()))
    unexplained = int(sum(count for name, count in counts.items()
                          if name not in EXPLAINED_CHECKS))
    return {
        "schema": SCHEMA + "/self-check",
        "dataset_dir": str(root),
        "rows": rows,
        "targets_rows": len(targets),
        "checks": {name: {"checked": int(checked.get(name, 0)),
                          "violations": int(counts.get(name, 0)),
                          "samples": samples.get(name, [])}
                   for name in sorted(set(CHECK_NAMES) | set(FILE_CHECK_NAMES)
                                      | set(counts))},
        "violations": {name: int(count) for name, count in sorted(counts.items())},
        "violations_total": violations,
        "unexplained_diffs": unexplained,
        "explained_checks": sorted(EXPLAINED_CHECKS),
        "hash_pairs": hash_pairs,
        "verified_flags_total": verified_flags,
        "label_source_counts": dict(sorted(sources.items())),
        "passed": violations == 0,
        "limits": [
            "structural only: no engine is started and no pixel is re-encoded",
            "play/hud rows are checked for shape, dtype and blank content; the "
            "byte-for-byte agreement of a rebuilt slot-0 stack with the legacy "
            "corpus is T02c's own measurement (REBUILD_2F.md §3), not re-run here",
        ],
    }


# ---------------------------------------------------------------------------
# the build
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class ShardReport:
    seed: int
    shard_key: str
    dataset_dir: str
    corpus_slot_dir: str
    label_path: str
    slots: int
    corpus_rows: int
    label_rows_emitted: int
    label_rows_cold_start: int
    slots_with_scores: int
    slots_with_verified: int
    slots_without_verified: int
    slots_chosen_verified: int
    slots_executed_neq_chosen: int
    slots_executed_eq_chosen: int
    verified_flags_total: int
    verified_flags_mean: float
    corpus_label_source_counts: dict[str, int]
    corpus_label_verified_counts: dict[str, int]
    hash_pairs: int
    hash_chain_breaks: int
    hash_chain_head_matches_cold_start: bool
    hash_reconciliation: dict[str, Any]
    targets_rows: int
    obs: dict[str, Any]
    sources: dict[str, Any]
    self_check: dict[str, Any]
    wall_s: float
    published: bool
    stale_dirs: list[str]

    def as_json(self) -> dict[str, Any]:
        payload = dataclasses.asdict(self)
        payload["schema"] = SCHEMA + "/shard-report"
        payload["wall_s"] = round(self.wall_s, 3)
        return payload


@dataclasses.dataclass
class Dataset2FReport:
    config: dict[str, Any]
    contract: dict[str, Any]
    shards: list[ShardReport]
    totals: dict[str, Any]
    index_path: str
    wall_s: float
    limits: list[str] = dataclasses.field(default_factory=list)

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/report",
            "dataset_version": DATASET_VERSION,
            "config": self.config,
            "contract": self.contract,
            "totals": self.totals,
            "shards": [shard.as_json() for shard in self.shards],
            "index_path": self.index_path,
            "wall_s": round(self.wall_s, 3),
            "limits": self.limits,
        }


def build_2f_dataset(config: Dataset2FConfig) -> Dataset2FReport:
    """Join every configured shard into ``<v420_data>/<run_id>/dataset``."""

    config.validate()
    started = time.perf_counter()
    reports = [_join_one(config, seed) for seed in config.seeds]
    totals = _totals(reports)
    index_path = write_json(config.dataset_root / INDEX_FILE, {
        "schema": SCHEMA + "/index",
        "dataset_version": DATASET_VERSION,
        "join_key": ["shard_key", "slot_id"],
        "target_kinds": list(TARGET_KINDS),
        "seeds": [report.seed for report in reports],
        "shards": [
            {
                "seed": report.seed,
                "shard_key": report.shard_key,
                "dataset_dir": report.dataset_dir,
                "slots": report.slots,
                "slots_with_verified": report.slots_with_verified,
                "targets_rows": report.targets_rows,
                "self_check_passed": report.self_check.get("passed"),
                "self_check_violations": report.self_check.get("violations_total"),
            }
            for report in reports
        ],
        "totals": totals,
        "contract": {**C.contract_constants(), **contract_label_sources(),
                     "dataset_label_sources": list(LABEL_SOURCES_DATASET)},
    })
    return Dataset2FReport(
        config=config.as_json(),
        contract={**C.contract_constants(), **contract_label_sources(),
                  "first_decision_frame": FIRST_DECISION_FRAME,
                  "cold_start_decision_frames": list(COLD_START_DECISION_FRAMES),
                  "join_key": ["shard_key", "slot_id"],
                  "target_kinds": list(TARGET_KINDS)},
        shards=reports,
        totals=totals,
        index_path=str(index_path),
        wall_s=time.perf_counter() - started,
        limits=LIMITS,
    )


LIMITS = [
    "this is a corpus-assembly report: it contains no learning result, no "
    "generalisation claim and no ability claim",
    "'chosen' is a 1-of-18 verified target (T02d's verify_k=1), not a full teacher "
    "ranking: 17 of the 18 scores per slot carry the unverified discount",
    "the executed target and the verified teacher target are different labels and "
    "must be named separately by any consumer (G420-1); targets.jsonl exists so "
    "they cannot be conflated by accident",
    "the 24 cold-start boundaries (decision frames 0..14 of three shards) stay "
    "excluded: nothing is padded and no candidate is invented",
    "obs planes are T02c's own .npy files (link/copy/reference by configuration); "
    "this module never re-encodes a pixel",
    "the per-slot HASH chain proves the label rows describe the same replayed "
    "trajectory; it does not re-measure the engine",
    "a dataset that can be trained is not a trained policy: the trainability leg "
    "is one forward pass, one explicit CE and one 256-slot overfit, reported in "
    "evidence/T04/DATASET_2F.md",
]


def _join_one(config: Dataset2FConfig, seed: int) -> ShardReport:
    started = time.perf_counter()
    shard_key = config.shard_key(seed)
    slot_dir = config.corpus_slot_dir(shard_key)
    label_path = config.label_path(shard_key)
    if not slot_dir.is_dir():
        raise Dataset2FError(f"T02c slot directory does not exist: {slot_dir}")
    if not label_path.is_file():
        raise Dataset2FError(f"T02d label file does not exist: {label_path}")

    corpus_meta = read_json(slot_dir / META_FILE)
    label_meta = read_json(Path(label_path).parent / META_FILE)
    _check_source_identity(config, seed, shard_key, corpus_meta, label_meta)

    # -- the label half, indexed by the join key's slot_id ----------------
    labels: dict[int, dict[str, Any]] = {}
    cold_start: dict[int, dict[str, Any]] = {}
    duplicates = 0
    for payload in iter_jsonl(label_path):
        slot_id = payload.get("slot_id")
        if isinstance(slot_id, bool) or not isinstance(slot_id, int):
            raise Dataset2FError(f"{label_path}: slot_id {slot_id!r} is not an int")
        if payload.get("emitted") is True:
            if slot_id < 0:
                raise Dataset2FError(
                    f"{label_path}: emitted slot {slot_id} has a negative id")
            if slot_id in labels:
                duplicates += 1
                continue
            labels[slot_id] = payload
        else:
            cold_start[slot_id] = payload
    if duplicates:
        raise Dataset2FError(
            f"{label_path}: {duplicates} duplicate emitted slot_id values; the "
            f"(shard_key, slot_id) key would not be unique")

    # -- the writer, in a temporary directory -----------------------------
    final_dir = config.dataset_dir(shard_key)
    check_output_path(final_dir, config.v420_data)
    tmp_dir = final_dir.with_name(f"{final_dir.name}.tmp-{os.getpid()}")
    check_output_path(tmp_dir, config.v420_data)
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True)
    stale: list[str] = []

    planes = open_corpus_planes(slot_dir)
    corpus_rows = int(planes["play"].shape[0])
    slots_handle = (tmp_dir / SLOT_FILE).open("w", encoding="utf-8")
    targets_handle = (tmp_dir / TARGETS_FILE).open("w", encoding="utf-8")

    written = 0
    sources: Counter[str] = Counter()
    verified_counts: Counter[str] = Counter()
    corpus_sources: Counter[str] = Counter()
    corpus_verified_flags: Counter[str] = Counter()
    verified_flags_total = 0
    with_verified = 0
    chosen_verified_total = 0
    executed_neq = 0
    executed_eq = 0
    hash_chain_breaks = 0
    previous_post: str | None = None
    chain_head_pre: str | None = None
    joined_ids: set[int] = set()
    try:
        for index, corpus_slot in enumerate(iter_jsonl(slot_dir / SLOT_FILE)):
            slot_id = corpus_slot.get("slot_id")
            if slot_id != index:
                raise Dataset2FError(
                    f"{slot_dir / SLOT_FILE}: row {index} has slot_id {slot_id!r}; "
                    f"the corpus must be written in slot order")
            label = labels.get(slot_id)
            if label is None:
                raise Dataset2FError(
                    f"join: slot {slot_id} of {shard_key} has no T02d label "
                    f"({len(labels)} emitted labels for {corpus_rows} corpus rows)")
            joined_ids.add(int(slot_id))
            record = build_dataset_record(corpus_slot=corpus_slot, label=label,
                                          shard_key=shard_key)
            # the teacher's own choice travels in the record's provenance so the
            # published file can be re-checked without the 10 MB label file
            record["provenance"]["label"]["teacher_chosen"] = label.get("chosen")
            errors = check_dataset_record(record)
            if errors:
                raise Dataset2FError(
                    f"slot {slot_id} of {shard_key}: the joined record violates the "
                    f"contract before writing: {errors}")
            if not np.array_equal(
                    np.asarray(planes["act_hist"][index]),
                    history_onehot(record["history"])):
                raise Dataset2FError(
                    f"slot {slot_id} of {shard_key}: the stored act_hist row is not "
                    f"the one-hot of the record's own history")
            write_jsonl_line(slots_handle, record)
            write_jsonl_line(targets_handle, build_targets_record(record))

            verified = int(record["verified_count"])
            verified_flags_total += verified
            verified_counts[str(verified)] += 1
            if verified >= 1:
                with_verified += 1
            if record["chosen_verified"]:
                chosen_verified_total += 1
                if record["chosen"] != record["executed_cand"]:
                    executed_neq += 1
                else:
                    executed_eq += 1
            sources[str(record["label_source"])] += 1
            corpus_sources[str(record["provenance"]["corpus"]["label_source"])] += 1
            corpus_verified_flags[
                "verified" if record["provenance"]["corpus"]["label_verified"]
                else "unverified"] += 1
            if chain_head_pre is None:
                chain_head_pre = record["hash_pre"]
            if previous_post is not None and record["hash_pre"] != previous_post:
                hash_chain_breaks += 1
            previous_post = record["hash_post"]
            written += 1
    except BaseException:
        for handle in (slots_handle, targets_handle):
            if not handle.closed:
                handle.close()
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        for handle in (slots_handle, targets_handle):
            if not handle.closed:
                handle.flush()
                handle.close()

    orphans = sorted(set(labels) - joined_ids)
    if orphans:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise Dataset2FError(
            f"{label_path}: {len(orphans)} labels have no corpus slot (first: "
            f"{orphans[:5]}); the two halves cover different slot sets")
    if written != corpus_rows:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise Dataset2FError(
            f"{shard_key}: wrote {written} of the {corpus_rows} corpus slots")
    if written != len(labels):
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise Dataset2FError(
            f"{shard_key}: {written} corpus slots but {len(labels)} emitted labels; "
            f"the join is not one-to-one")

    obs_files = _link_planes(slot_dir, tmp_dir, config.obs_mode)
    obs_manifest = {
        "mode": config.obs_mode,
        "corpus_slot_dir": str(slot_dir),
        "files": obs_files,
    }
    if config.hash_planes:
        for entry in obs_manifest["files"]:
            source = Path(entry["source"])
            hashed = sha256_file(source)
            entry["sha256"] = hashed.get("sha256")
            entry["size"] = hashed.get("size")

    # -- hash chain head: the first emitted slot continues the cold start --
    head_ok = False
    last_cold = cold_start.get(-1)
    if last_cold is not None and chain_head_pre is not None:
        head_ok = str(last_cold.get("hash_post") or "").strip().lower() == chain_head_pre

    corpus_hash = corpus_meta.get("hash") or {}
    label_hash = label_meta.get("hash") or {}
    hash_reconciliation = {
        "corpus_hash_post_checks": corpus_hash.get("hash_post_checks"),
        "corpus_hash_post_equal": corpus_hash.get("hash_post_equal"),
        "corpus_frame_hashes_observed": corpus_hash.get("frame_hashes_observed"),
        "corpus_reset_hash_matches_first_pre":
            corpus_hash.get("reset_hash_matches_first_pre"),
        "label_hash_pre_checks": label_hash.get("hash_pre_checks"),
        "label_hash_post_checks": label_hash.get("hash_post_checks"),
        "label_mismatches": label_hash.get("mismatches"),
        "label_frame_hashes_observed": label_hash.get("frame_hashes_observed"),
        "label_reset_hash_matches_first_pre":
            label_hash.get("reset_hash_matches_first_pre"),
        "dataset_hash_pairs": written,
        "dataset_hash_chain_breaks": hash_chain_breaks,
        "dataset_chain_head_matches_cold_start": bool(head_ok),
        "agree": {
            "post_checks_equal": (corpus_hash.get("hash_post_checks")
                                  == label_hash.get("hash_post_checks")),
            "corpus_all_equal": (corpus_hash.get("hash_post_equal")
                                 == corpus_hash.get("hash_post_checks")),
            "labels_clean": label_hash.get("mismatches") == 0,
            "frame_hashes_equal": (corpus_hash.get("frame_hashes_observed")
                                   == label_hash.get("frame_hashes_observed")),
        },
    }

    meta = {
        "schema": SCHEMA + "/meta",
        "dataset_version": DATASET_VERSION,
        "contract": {**C.contract_constants(), **contract_label_sources()},
        "counts": {
            "seed": int(seed),
            "shard_key": shard_key,
            "slots": written,
            "corpus_rows": corpus_rows,
            "label_rows_emitted": len(labels),
            "label_rows_cold_start": len(cold_start),
            "slots_with_scores": written,
            "slots_with_verified": with_verified,
            "slots_without_verified": written - with_verified,
            "slots_chosen_verified": chosen_verified_total,
            "slots_executed_neq_chosen": executed_neq,
            "slots_executed_eq_chosen": executed_eq,
            "verified_flags_total": verified_flags_total,
            "verified_flags_mean": (round(verified_flags_total / written, 6)
                                    if written else 0.0),
            "verified_count_histogram": dict(sorted(verified_counts.items())),
            "label_source_counts": dict(sorted(sources.items())),
            "corpus_label_source_counts": dict(sorted(corpus_sources.items())),
            "corpus_label_verified_counts": dict(sorted(corpus_verified_flags.items())),
            "targets_rows": written,
            "first_decision_frame": FIRST_DECISION_FRAME,
            "last_decision_frame": decision_frame_for(written - 1) if written else None,
        },
        "hash": hash_reconciliation,
        "obs": obs_manifest,
        "source": {
            "corpus": {
                "slot_dir": str(slot_dir),
                "meta_path": str(slot_dir / META_FILE),
                "meta_sha256": sha256_file(slot_dir / META_FILE).get("sha256"),
                "slot_file": str(slot_dir / SLOT_FILE),
                "slot_file_sha256": sha256_file(slot_dir / SLOT_FILE).get("sha256"),
                "shard_key": (corpus_meta.get("shard") or {}).get("key"),
                "seed": (corpus_meta.get("shard") or {}).get("seed"),
            },
            "labels": {
                "label_file": str(label_path),
                "meta_path": str(Path(label_path).parent / META_FILE),
                "meta_sha256": sha256_file(Path(label_path).parent / META_FILE)
                .get("sha256"),
                "shard_key": (label_meta.get("shard") or {}).get("key"),
                "seed": (label_meta.get("shard") or {}).get("seed"),
                "label_file_sha256": sha256_file(label_path).get("sha256"),
            },
            "join_key": ["shard_key", "slot_id"],
            "join_rule": (
                "stream the corpus in slot order and look the label up by "
                "slot_id; the label's own corpus.key must equal the shard key and "
                "both decision_frame values must agree; no row-order pairing"),
        },
    }
    meta["wall_s"] = round(time.perf_counter() - started, 3)
    write_json(tmp_dir / META_FILE, meta)

    self_check = self_check_dataset(tmp_dir, verify_obs=config.verify_obs,
                                    source_metas={"corpus": corpus_meta,
                                                  "labels": label_meta})
    if not self_check.get("passed"):
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise Dataset2FError(
            f"{shard_key}: the joined corpus failed its own self-check: "
            f"{self_check.get('violations')}")

    if final_dir.exists():
        stamp = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime())
        target = final_dir.with_name(f"{final_dir.name}.stale-{stamp}")
        shutil.move(str(final_dir), str(target))
        stale.append(str(target))
    shutil.move(str(tmp_dir), str(final_dir))

    return ShardReport(
        seed=int(seed),
        shard_key=shard_key,
        dataset_dir=str(final_dir),
        corpus_slot_dir=str(slot_dir),
        label_path=str(label_path),
        slots=written,
        corpus_rows=corpus_rows,
        label_rows_emitted=len(labels),
        label_rows_cold_start=len(cold_start),
        slots_with_scores=written,
        slots_with_verified=with_verified,
        slots_without_verified=written - with_verified,
        slots_chosen_verified=chosen_verified_total,
        slots_executed_neq_chosen=executed_neq,
        slots_executed_eq_chosen=executed_eq,
        verified_flags_total=verified_flags_total,
        verified_flags_mean=(round(verified_flags_total / written, 6)
                             if written else 0.0),
        corpus_label_source_counts=dict(sorted(corpus_sources.items())),
        corpus_label_verified_counts=dict(sorted(corpus_verified_flags.items())),
        hash_pairs=written,
        hash_chain_breaks=hash_chain_breaks,
        hash_chain_head_matches_cold_start=bool(head_ok),
        hash_reconciliation=hash_reconciliation,
        targets_rows=written,
        obs=obs_manifest,
        sources=meta["source"],
        self_check=self_check,
        wall_s=time.perf_counter() - started,
        published=final_dir.is_dir(),
        stale_dirs=stale,
    )


def _check_source_identity(config: Dataset2FConfig, seed: int, shard_key: str,
                           corpus_meta: Mapping[str, Any],
                           label_meta: Mapping[str, Any]) -> None:
    """Both halves must be the shard the configuration names."""

    for name, meta in (("corpus", corpus_meta), ("labels", label_meta)):
        shard = meta.get("shard") or {}
        if shard.get("key") != shard_key:
            raise Dataset2FError(
                f"{name} meta names shard {shard.get('key')!r}, the configuration "
                f"names {shard_key!r}")
        if shard.get("seed") is not None and int(shard["seed"]) != int(seed):
            raise Dataset2FError(
                f"{name} meta records seed {shard.get('seed')!r} for shard "
                f"{shard_key!r}, the configuration says {seed}")
        try:
            C.assert_seed_allowed(int(shard.get("seed", seed)), "train")
        except C.ContractError as exc:
            raise Dataset2FError(f"{name} seed partition: {exc}") from exc
    contract = corpus_meta.get("contract") or {}
    if contract.get("obs_contract") not in (None, C.OBS_CONTRACT):
        raise Dataset2FError(
            f"corpus meta obs_contract {contract.get('obs_contract')!r} != "
            f"{C.OBS_CONTRACT}")
    label_contract = label_meta.get("contract") or {}
    if label_contract.get("obs_contract") not in (None, C.OBS_CONTRACT):
        raise Dataset2FError(
            f"labels meta obs_contract {label_contract.get('obs_contract')!r} != "
            f"{C.OBS_CONTRACT}")


def _totals(reports: Sequence[ShardReport]) -> dict[str, Any]:
    def total(field: str) -> int:
        return int(sum(getattr(report, field) for report in reports))

    sources: Counter[str] = Counter()
    per_seed: dict[str, int] = {}
    for report in reports:
        sources.update(report.corpus_label_source_counts)
        per_seed[str(report.seed)] = report.slots
    slots = total("slots")
    with_verified = total("slots_with_verified")
    return {
        "shards": len(reports),
        "seeds": [report.seed for report in reports],
        "slots": slots,
        "corpus_rows": total("corpus_rows"),
        "label_rows_emitted": total("label_rows_emitted"),
        "label_rows_cold_start": total("label_rows_cold_start"),
        "slots_with_scores": total("slots_with_scores"),
        "slots_with_verified": with_verified,
        "slots_without_verified": total("slots_without_verified"),
        "slots_chosen_verified": total("slots_chosen_verified"),
        "slots_executed_neq_chosen": total("slots_executed_neq_chosen"),
        "slots_executed_eq_chosen": total("slots_executed_eq_chosen"),
        "verified_flags_total": total("verified_flags_total"),
        "verified_flags_mean": (round(total("verified_flags_total") / slots, 6)
                                if slots else 0.0),
        "verified_slot_coverage": (round(with_verified / slots, 6) if slots else 0.0),
        "corpus_label_source_counts": dict(sorted(sources.items())),
        "slots_by_seed": dict(sorted(per_seed.items())),
        "targets_rows": total("targets_rows"),
        "hash_pairs": total("hash_pairs"),
        "hash_chain_breaks": total("hash_chain_breaks"),
        "hash_chain_heads_ok": sum(
            1 for report in reports if report.hash_chain_head_matches_cold_start),
        "hash_reconcile_all_agree": all(
            all((report.hash_reconciliation.get("agree") or {}).values())
            for report in reports),
        "self_check_violations": int(sum(
            report.self_check.get("violations_total", 0) for report in reports)),
        "self_check_unexplained_diffs": int(sum(
            report.self_check.get("unexplained_diffs", 0) for report in reports)),
        "self_check_passed": all(report.self_check.get("passed") is True
                                 for report in reports),
        "published": all(report.published for report in reports),
        "wall_s": round(sum(report.wall_s for report in reports), 3),
    }


# ---------------------------------------------------------------------------
# downstream readers
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class DatasetShard:
    """One joined shard: its records, its target rows and its mapped planes."""

    dataset_dir: str
    meta: dict[str, Any]
    records: list[dict[str, Any]]
    targets: list[dict[str, Any]]
    planes: dict[str, np.ndarray]

    @property
    def shard_key(self) -> str:
        return str((self.meta.get("counts") or {}).get("shard_key"))

    @property
    def seed(self) -> int:
        return int((self.meta.get("counts") or {}).get("seed"))

    def __len__(self) -> int:
        return len(self.records)

    def indices_with_verified(self) -> list[int]:
        """Rows that can be used as a ``chosen_verified`` target."""

        return [index for index, record in enumerate(self.records)
                if record.get("chosen_verified") is True]

    def targets_for(self, kind: str, indices: Sequence[int] | None = None
                    ) -> np.ndarray:
        rows = ([self.records[index] for index in indices]
                if indices is not None else self.records)
        return target_vector(rows, kind)


def load_dataset_shard(dataset_dir: str | Path, *, mmap: bool = True) -> DatasetShard:
    """Open one joined shard for reading (planes memory-mapped by default)."""

    root = Path(dataset_dir)
    meta = read_json(root / META_FILE)
    records = list(iter_jsonl(root / SLOT_FILE))
    targets = list(iter_jsonl(root / TARGETS_FILE))
    if len(records) != len(targets):
        raise Dataset2FError(
            f"{root}: {len(records)} records but {len(targets)} target rows")
    planes = (open_dataset_planes(root) if mmap
              else {name: np.asarray(array)
                    for name, array in open_dataset_planes(root).items()})
    return DatasetShard(dataset_dir=str(root), meta=meta, records=records,
                        targets=targets, planes=planes)


def load_dataset(config: Dataset2FConfig) -> list[DatasetShard]:
    """Open every shard of a joined dataset (in configuration order)."""

    shards: list[DatasetShard] = []
    for seed in config.seeds:
        path = config.dataset_dir(config.shard_key(seed))
        if not (path / META_FILE).is_file():
            raise Dataset2FError(f"{path} is not a joined dataset shard")
        shards.append(load_dataset_shard(path))
    return shards


def dataset_summary(shards: Sequence[DatasetShard]) -> dict[str, Any]:
    """The counts a consumer needs, recomputed from the published records."""

    records = [record for shard in shards for record in shard.records]
    return {
        "shards": len(shards),
        "seeds": [shard.seed for shard in shards],
        "slots": len(records),
        "slots_with_scores": sum(1 for record in records
                                 if len(record.get("scores") or ()) == C.N_MOVE_FOCUS),
        "slots_with_verified": sum(1 for record in records
                                   if int(record.get("verified_count") or 0) >= 1),
        "slots_without_verified": sum(1 for record in records
                                      if int(record.get("verified_count") or 0) == 0),
        "slots_chosen_verified": sum(1 for record in records
                                     if record.get("chosen_verified") is True),
        "slots_executed_neq_chosen": sum(
            1 for record in records
            if record.get("chosen_verified") is True
            and record.get("chosen") != record.get("executed_cand")),
    }


__all__ = [
    "ACT_HIST_FILE",
    "CHECK_NAMES",
    "COLD_START_DECISION_FRAMES",
    "DATASET_DIR_NAME",
    "DATASET_VERSION",
    "Dataset2FConfig",
    "Dataset2FError",
    "Dataset2FReport",
    "DatasetShard",
    "EXPLAINED_CHECKS",
    "FILE_CHECK_NAMES",
    "FIRST_DECISION_FRAME",
    "HUD_FILE",
    "INDEX_FILE",
    "LABEL_FILE",
    "LABEL_NONE",
    "LABEL_SOURCES_DATASET",
    "LABEL_TEACHER_2F",
    "LIMITS",
    "META_FILE",
    "OBS_MODES",
    "PLAY_FILE",
    "SCHEMA",
    "SLOT_FILE",
    "ShardReport",
    "TARGETS_FILE",
    "TARGET_CHOSEN_VERIFIED",
    "TARGET_EXECUTED",
    "TARGET_KINDS",
    "build_2f_dataset",
    "build_dataset_record",
    "build_targets_record",
    "check_dataset_record",
    "check_output_path",
    "check_targets_record",
    "choose_verified",
    "contract_label_sources",
    "dataset_summary",
    "decision_frame_for",
    "default_config",
    "history_onehot",
    "history_window",
    "load_dataset",
    "load_dataset_shard",
    "obs_window",
    "open_corpus_planes",
    "open_dataset_planes",
    "read_json",
    "self_check_dataset",
    "sha256_file",
    "slot_id_for",
    "target_vector",
]
