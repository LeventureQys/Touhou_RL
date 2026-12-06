"""T04: pack a slice of the joined two-frame dataset into ``BCBatch``-shaped tensors.

The joined corpus (:mod:`touhou_rl.v420.dataset_2f`) stores uint8 planes and JSON
records; a training step needs exactly what the v4.1.0 loader produced, so this
module is a thin, fail-closed adapter between the two:

===================================  ==========================================
``play``    ``(B,4,112,96)``          ``uint8 / 255.0`` -> ``float32``
``hud``     ``(B,1,56,160)``          ``uint8 / 255.0`` -> ``float32``
``act_hist`` ``(B,144)``              ``uint8 (8,18)`` one-hot, C-order flatten
``target``  ``(B,)``                  ``int64``
===================================  ==========================================

The three normalisations are **not** re-implemented: :func:`pack_planes` calls
``touhou_rl.v410.student.s1_data.pack_batch`` (the v4.1.0 loader's own function)
and cross-checks its output against the frozen
:mod:`touhou_rl.v400.student.obs_spec_v3` helpers on the first row, so a future
divergence is caught here instead of being trained on.  The frozen spec stays the
only definition of **how** the flatten is done: ``act_hist`` is the
``(8,18)`` one-hot of the eight executed decisions flattened row-major (oldest
first, 18 candidates per row), which is why ``flat[row * 18 + cand] == 1``.

Two target kinds are supported and never silently substituted
(:data:`TARGET_KINDS`):

* ``executed`` — what the corpus executed (behaviour cloning);
* ``chosen_verified`` — the teacher's best engine-verified action at that slot.
  A row without a verified candidate is refused by
  :func:`touhou_rl.v420.dataset_2f.target_vector`; the caller must filter those
  rows out with :func:`verified_indices`, not fall back onto the executed action.

This module measures nothing: the one-forward / one-CE / 256-slot overfit numbers
live in ``.tmp_v420_t04a`` and are reported in ``evidence/T04/DATASET_2F.md``.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v420 import contracts as C
from touhou_rl.v420.dataset_2f import (
    TARGET_CHOSEN_VERIFIED,
    TARGET_EXECUTED,
    TARGET_KINDS,
    Dataset2FError,
    DatasetShard,
    target_vector,
)

SCHEMA = "v420-batch-2f/1"

#: ``(frames, rows, cols)`` of one play stack.
PLAY_SHAPE = (C.FRAME_STACK, *C.PLAY_SHAPE)
#: ``(rows, cols)`` of one stored HUD plane (obs-v1 stores ``(56,160)``).
HUD_PLANE_SHAPE = C.HUD_SHAPE
#: ``(channels, rows, cols)`` of the HUD *input tensor* the model consumes.
HUD_SHAPE = (1, *C.HUD_SHAPE)
#: ``(decisions, candidates)`` before the C-order flatten.
ACT_HIST_SHAPE = (C.ACTION_HISTORY, C.N_MOVE_FOCUS)
#: The flattened action history the model consumes.
ACT_HIST_FLAT = ACT_HIST_SHAPE[0] * ACT_HIST_SHAPE[1]
N_ACTIONS = C.N_MOVE_FOCUS

#: Which module actually did the normalisation.  ``s1_data.pack_batch`` is the
#: reuse target; the ``obs_spec_v3`` fallback exists so the adapter still works on
#: a checkout without the v4.1.0 loader and is asserted equal to the reuse path.
PACK_SOURCE_S1 = "s1_data.pack_batch"
PACK_SOURCE_V3 = "obs_spec_v3"


class Batch2FError(RuntimeError):
    """A batch request or a packed batch violates the obs-v3 tensor contract."""


# ---------------------------------------------------------------------------
# planes -> normalised tensors
# ---------------------------------------------------------------------------
def _s1_pack_batch() -> Callable[..., dict[str, np.ndarray]] | None:
    try:
        from touhou_rl.v410.student.s1_data import pack_batch
    except Exception:  # pragma: no cover - the fallback path
        return None
    return pack_batch


def pack_source() -> str:
    """Which packer :func:`pack_planes` will use in this process."""

    return PACK_SOURCE_S1 if _s1_pack_batch() is not None else PACK_SOURCE_V3


def _v3_pack(play: np.ndarray, hud: np.ndarray,
             act_hist: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "play": np.stack([obs_spec_v3.normalize_play(row) for row in play]),
        "hud": np.stack([obs_spec_v3.normalize_hud(row) for row in hud]),
        "act_hist": np.stack([obs_spec_v3.normalize_action_history(row)
                              for row in act_hist]),
    }


def check_planes(play: Any, hud: Any, act_hist: Any) -> tuple[np.ndarray, ...]:
    """Check the uint8 batch shapes the obs-v3 contract pins.

    ``hud`` is the *stored* ``(N,56,160)`` plane; the ``(N,1,56,160)`` channel
    axis is added by the frozen ``normalize_hud``, not by this adapter.
    """

    play = np.asarray(play)
    hud = np.asarray(hud)
    act_hist = np.asarray(act_hist)
    if play.ndim != 4 or tuple(play.shape[1:]) != PLAY_SHAPE:
        raise Batch2FError(f"play batch shape {tuple(play.shape)} != (N,*{PLAY_SHAPE})")
    if hud.ndim != 3 or tuple(hud.shape[1:]) != HUD_PLANE_SHAPE:
        raise Batch2FError(
            f"hud batch shape {tuple(hud.shape)} != (N,*{HUD_PLANE_SHAPE})")
    if act_hist.ndim != 3 or tuple(act_hist.shape[1:]) != ACT_HIST_SHAPE:
        raise Batch2FError(
            f"act_hist batch shape {tuple(act_hist.shape)} != "
            f"(N,*{ACT_HIST_SHAPE})")
    if not play.shape[0] == hud.shape[0] == act_hist.shape[0]:
        raise Batch2FError(
            f"the three planes have different lengths: {play.shape[0]} / "
            f"{hud.shape[0]} / {act_hist.shape[0]}")
    for name, array in (("play", play), ("hud", hud), ("act_hist", act_hist)):
        if array.dtype != np.uint8:
            raise Batch2FError(f"{name} batch dtype {array.dtype} is not uint8")
    return play, hud, act_hist


def pack_planes(play: Any, hud: Any, act_hist: Any) -> dict[str, np.ndarray]:
    """uint8 planes -> the obs-v3 normalised float32 tensors.

    ``play`` keeps ``(N,4,112,96)``, ``hud`` becomes ``(N,1,56,160)`` and
    ``act_hist`` becomes the ``(N,144)`` C-order flatten of its ``(8,18)`` one-hot
    rows.  The reuse path is cross-checked against the frozen normalisers on the
    first row, so "equivalent to ``pack_batch``" is measured, not assumed.
    """

    play, hud, act_hist = check_planes(play, hud, act_hist)
    reuse = _s1_pack_batch()
    if reuse is None:  # pragma: no cover - exercised only without v4.1.0
        return _v3_pack(play, hud, act_hist)
    packed = reuse(play, hud, act_hist)
    expected = {
        "play": obs_spec_v3.normalize_play(play[0]),
        "hud": obs_spec_v3.normalize_hud(hud[0]),
        "act_hist": obs_spec_v3.normalize_action_history(act_hist[0]),
    }
    for key, want in expected.items():
        got = np.asarray(packed[key])[0]
        if not np.array_equal(np.asarray(got), np.asarray(want)):
            raise Batch2FError(
                f"pack_batch and obs_spec_v3 disagree on the first {key} row; the "
                f"reused loader is not the frozen normalisation any more")
    return {
        "play": np.ascontiguousarray(packed["play"], dtype=np.float32),
        "hud": np.ascontiguousarray(packed["hud"], dtype=np.float32),
        "act_hist": np.ascontiguousarray(packed["act_hist"], dtype=np.float32),
    }


def one_hot_targets(targets: Sequence[int] | np.ndarray) -> np.ndarray:
    """``(N,)`` candidates -> ``(N,18)`` float32 one-hot (no unknown class)."""

    array = np.asarray(targets, dtype=np.int64)
    if array.ndim != 1:
        raise Batch2FError(f"targets must be 1-D, got shape {array.shape}")
    if array.size and (int(array.min()) < 0 or int(array.max()) >= N_ACTIONS):
        raise Batch2FError(
            f"targets must be in [0,{N_ACTIONS}), got "
            f"[{int(array.min())},{int(array.max())}]")
    out = np.zeros((array.shape[0], N_ACTIONS), dtype=np.float32)
    out[np.arange(array.shape[0]), array] = 1.0
    return out


# ---------------------------------------------------------------------------
# the batch
# ---------------------------------------------------------------------------
@dataclasses.dataclass
class Batch2F:
    """One packed slice: the ``BCBatch`` fields plus where each row came from."""

    play: np.ndarray          # float32 (N,4,112,96)
    hud: np.ndarray           # float32 (N,1,56,160)
    act_hist: np.ndarray      # float32 (N,144)
    target: np.ndarray        # int64   (N,)
    onehot: np.ndarray        # float32 (N,18)
    bomb: np.ndarray          # float32 (N,)
    target_kind: str
    keys: tuple[tuple[str, int], ...]      # (shard_key, slot_id)
    indices: tuple[int, ...]               # row inside its own shard
    shard_keys: tuple[str, ...]
    seed_of_row: np.ndarray                # int64 (N,)

    def __len__(self) -> int:
        return int(self.target.shape[0])

    @property
    def pack_source(self) -> str:
        return pack_source()

    def tensors(self, device: Any = None) -> dict[str, Any]:
        """Torch tensors, ready for the v4.1.0 model's forward signature."""

        import torch

        out = {
            "play": torch.from_numpy(self.play),
            "hud": torch.from_numpy(self.hud),
            "act_hist": torch.from_numpy(self.act_hist),
            "target": torch.from_numpy(self.target),
            "onehot": torch.from_numpy(self.onehot),
            "bomb": torch.from_numpy(self.bomb),
        }
        if device is not None:
            out = {key: value.to(device) for key, value in out.items()}
        return out

    def to_bc_batch(self) -> Any:
        """The same slice as a ``touhou_rl.v410.student.bc.BCBatch``."""

        from touhou_rl.v410.student.bc import BCBatch

        return BCBatch(play=self.play, hud=self.hud, act_hist=self.act_hist,
                       target=self.target, onehot=self.onehot, bomb=self.bomb,
                       keys=self.keys, seed_of_row=self.seed_of_row)

    def summary(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/batch",
            "rows": len(self),
            "target_kind": self.target_kind,
            "pack_source": self.pack_source,
            "shapes": {
                "play": list(self.play.shape),
                "hud": list(self.hud.shape),
                "act_hist": list(self.act_hist.shape),
                "target": list(self.target.shape),
            },
            "dtypes": {
                "play": str(self.play.dtype),
                "hud": str(self.hud.dtype),
                "act_hist": str(self.act_hist.dtype),
                "target": str(self.target.dtype),
            },
            "seeds": sorted({int(value) for value in self.seed_of_row.tolist()}),
            "target_histogram": _histogram(self.target),
            "keys_first": [list(key) for key in self.keys[:3]],
        }


def _histogram(target: np.ndarray) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in np.asarray(target, dtype=np.int64).tolist():
        counts[str(int(value))] = counts.get(str(int(value)), 0) + 1
    return dict(sorted(counts.items(), key=lambda item: int(item[0])))


# ---------------------------------------------------------------------------
# row selection
# ---------------------------------------------------------------------------
def verified_indices(shard: DatasetShard) -> list[int]:
    """Rows of ``shard`` that can carry a ``chosen_verified`` target."""

    return [index for index, record in enumerate(shard.records)
            if record.get("chosen_verified") is True]


def select_spread(shards: Sequence[DatasetShard], total: int, *,
                  require_verified: bool = False
                  ) -> list[tuple[DatasetShard, int]]:
    """``total`` rows spread deterministically over the shards, per shard evenly.

    The allocation is proportional to each shard's length (the seeds do not all
    have the same number of slots) and the rows inside a shard are a strided
    choice, not a head slice: a head slice of a corpus that is written in slot
    order is a slice of one episode prefix.
    """

    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise Batch2FError(f"total must be a positive int, got {total!r}")
    if not shards:
        raise Batch2FError("no dataset shards given")
    pools: list[list[int]] = []
    for shard in shards:
        pool = verified_indices(shard) if require_verified else list(range(len(shard)))
        if not pool:
            raise Batch2FError(
                f"shard {shard.shard_key} has no row that {'has a verified target' if require_verified else 'exists'}")
        pools.append(pool)
    lengths = [len(pool) for pool in pools]
    if sum(lengths) < total:
        raise Batch2FError(
            f"asked for {total} rows but the shards only offer {sum(lengths)}")
    allocation = [total * length // sum(lengths) for length in lengths]
    remainder = total - sum(allocation)
    for index in range(remainder):
        allocation[index % len(allocation)] += 1
    rows: list[tuple[DatasetShard, int]] = []
    for shard, pool, count in zip(shards, pools, allocation):
        if count == 0:
            continue
        positions = np.linspace(0, len(pool) - 1, count).round().astype(np.int64)
        if len(set(positions.tolist())) != count:
            raise Batch2FError(
                f"shard {shard.shard_key}: the stride selection produced duplicate "
                f"rows for {count} of {len(pool)}")
        rows.extend((shard, int(pool[int(position)])) for position in positions)
    return rows


def select_slice(shard: DatasetShard, count: int, *, start: int = 0,
                 require_verified: bool = False) -> list[tuple[DatasetShard, int]]:
    """``count`` consecutive rows of one shard (for the 256-slot overfit check)."""

    pool = (verified_indices(shard) if require_verified
            else list(range(len(shard))))
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise Batch2FError(f"count must be a positive int, got {count!r}")
    if start < 0 or start + count > len(pool):
        raise Batch2FError(
            f"shard {shard.shard_key}: rows [{start},{start + count}) leave the "
            f"{len(pool)}-row pool")
    return [(shard, int(pool[position])) for position in range(start, start + count)]


# ---------------------------------------------------------------------------
# packing a selection
# ---------------------------------------------------------------------------
def build_batch(rows: Sequence[tuple[DatasetShard, int]], *,
                target_kind: str = TARGET_EXECUTED,
                require_verified: bool = False) -> Batch2F:
    """Gather the selected rows and pack them into a :class:`Batch2F`."""

    if target_kind not in TARGET_KINDS:
        raise Batch2FError(f"target kind {target_kind!r} is not one of {TARGET_KINDS}")
    if not rows:
        raise Batch2FError("no rows selected")
    groups: dict[int, list[int]] = {}
    for shard, index in rows:
        if not 0 <= int(index) < len(shard):
            raise Batch2FError(
                f"row {index} is outside shard {shard.shard_key}'s {len(shard)} rows")
        groups.setdefault(id(shard), []).append(int(index))
    by_id = {id(shard): shard for shard, _index in rows}

    records: list[dict[str, Any]] = []
    play_rows: list[np.ndarray] = []
    hud_rows: list[np.ndarray] = []
    hist_rows: list[np.ndarray] = []
    for key, indices in groups.items():
        shard = by_id[key]
        order = np.asarray(indices, dtype=np.int64)
        play_rows.append(np.asarray(shard.planes["play"][order]))
        hud_rows.append(np.asarray(shard.planes["hud"][order]))
        hist_rows.append(np.asarray(shard.planes["act_hist"][order]))
        records.extend(shard.records[index] for index in indices)
    play = np.concatenate(play_rows, axis=0)
    hud = np.concatenate(hud_rows, axis=0)
    act_hist = np.concatenate(hist_rows, axis=0)

    target = target_vector(records, target_kind)
    if require_verified and target_kind == TARGET_CHOSEN_VERIFIED:
        missing = [index for index, record in enumerate(records)
                   if record.get("chosen_verified") is not True]
        if missing:  # pragma: no cover - target_vector already refuses these
            raise Batch2FError(
                f"{len(missing)} rows have no verified target (first: {missing[0]})")
    packed = pack_planes(play, hud, act_hist)
    bomb = np.asarray([float(record.get("bomb") or 0) for record in records],
                      dtype=np.float32)
    keys = tuple((str(shard.shard_key), int(shard.records[index]["slot_id"]))
                 for shard, index in rows)
    return Batch2F(
        play=packed["play"],
        hud=packed["hud"],
        act_hist=packed["act_hist"],
        target=target,
        onehot=one_hot_targets(target),
        bomb=bomb,
        target_kind=str(target_kind),
        keys=keys,
        indices=tuple(int(index) for _shard, index in rows),
        shard_keys=tuple(str(shard.shard_key) for shard, _index in rows),
        seed_of_row=np.asarray([int(shard.seed) for shard, _index in rows],
                               dtype=np.int64),
    )


# ---------------------------------------------------------------------------
# checks (used by the tests and by the trainability script)
# ---------------------------------------------------------------------------
def check_batch(batch: Batch2F) -> dict[str, str]:
    """Every shape / dtype / range property the obs-v3 contract pins."""

    errors: dict[str, str] = {}

    def expect(condition: Any, message: str) -> None:
        if not condition:
            raise Batch2FError(message)

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Batch2FError as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    rows = len(batch)
    run("play_shape", lambda: expect(
        tuple(batch.play.shape) == (rows, *PLAY_SHAPE),
        f"play shape {tuple(batch.play.shape)} != {(rows, *PLAY_SHAPE)}"))
    run("hud_shape", lambda: expect(
        tuple(batch.hud.shape) == (rows, *HUD_SHAPE),
        f"hud shape {tuple(batch.hud.shape)} != {(rows, *HUD_SHAPE)}"))
    run("act_hist_shape", lambda: expect(
        tuple(batch.act_hist.shape) == (rows, ACT_HIST_FLAT),
        f"act_hist shape {tuple(batch.act_hist.shape)} != {(rows, ACT_HIST_FLAT)}"))
    run("target_shape", lambda: expect(
        tuple(batch.target.shape) == (rows,),
        f"target shape {tuple(batch.target.shape)} != {(rows,)}"))
    run("onehot_shape", lambda: expect(
        tuple(batch.onehot.shape) == (rows, N_ACTIONS),
        f"onehot shape {tuple(batch.onehot.shape)} != {(rows, N_ACTIONS)}"))
    run("bomb_shape", lambda: expect(
        tuple(batch.bomb.shape) == (rows,),
        f"bomb shape {tuple(batch.bomb.shape)} != {(rows,)}"))
    run("dtypes", lambda: expect(
        batch.play.dtype == batch.hud.dtype == batch.act_hist.dtype
        == batch.onehot.dtype == batch.bomb.dtype == np.float32
        and batch.target.dtype == np.int64,
        f"dtypes are play={batch.play.dtype} hud={batch.hud.dtype} "
        f"act_hist={batch.act_hist.dtype} target={batch.target.dtype} "
        f"onehot={batch.onehot.dtype} bomb={batch.bomb.dtype}"))
    run("normalisation", lambda: expect(
        bool(batch.play.min() >= 0.0) and bool(batch.play.max() <= 1.0)
        and bool(batch.hud.min() >= 0.0) and bool(batch.hud.max() <= 1.0),
        f"a normalised plane leaves [0,1]: play "
        f"[{batch.play.min()},{batch.play.max()}], hud "
        f"[{batch.hud.min()},{batch.hud.max()}]"))
    run("target_range", lambda: expect(
        bool(batch.target.min() >= 0) and bool(batch.target.max() < N_ACTIONS),
        f"target leaves [0,{N_ACTIONS}): "
        f"[{batch.target.min()},{batch.target.max()}]"))
    run("onehot_target", lambda: expect(
        np.array_equal(batch.onehot.argmax(axis=1), batch.target)
        and np.allclose(batch.onehot.sum(axis=1), 1.0),
        "the one-hot rows do not agree with the int64 targets"))
    run("act_hist_flatten", lambda: _check_flatten(batch, expect))
    run("finite", lambda: expect(
        bool(np.isfinite(batch.play).all()) and bool(np.isfinite(batch.hud).all())
        and bool(np.isfinite(batch.act_hist).all()),
        "a packed plane contains NaN/Inf"))
    return errors


def _check_flatten(batch: Batch2F, expect: Callable[[Any, str], None]) -> None:
    """Each flat 18-block must be a one-hot decision, oldest first."""

    blocks = batch.act_hist.reshape(len(batch), *ACT_HIST_SHAPE)
    expect(np.isin(blocks, (0.0, 1.0)).all(),
           "act_hist has a value other than 0/1")
    sums = blocks.sum(axis=2)
    expect(np.allclose(sums, 1.0),
           f"act_hist rows are not one-hot: sums {np.unique(sums).tolist()}")
    # the flat index of decision k's candidate must be exactly k * 18 + cand
    flat = batch.act_hist
    for row in range(len(batch)):
        hot = np.flatnonzero(flat[row])
        if len(hot) != C.ACTION_HISTORY:
            raise Batch2FError(
                f"row {row}: {len(hot)} hot entries in a {ACT_HIST_FLAT}-wide "
                f"flattened history, expected {C.ACTION_HISTORY}")
        cands = blocks[row].argmax(axis=1)
        expected = np.asarray([block * N_ACTIONS + int(cand)
                               for block, cand in enumerate(cands)], dtype=np.int64)
        if not np.array_equal(hot, expected):
            raise Batch2FError(
                f"row {row}: the flattened history is not the C-order (8,18) "
                f"layout: hot {hot.tolist()} != {expected.tolist()}")


def check_batch_bindings(batch: Batch2F,
                         rows: Sequence[tuple[DatasetShard, int]]) -> dict[str, str]:
    """Bind every packed row back to its record: same key, same history, same target."""

    errors: dict[str, str] = {}

    def expect(condition: Any, message: str) -> None:
        if not condition:
            raise Batch2FError(message)

    def run(name: str, fn: Callable[[], Any]) -> None:
        try:
            fn()
        except Batch2FError as exc:
            errors.setdefault(name, str(exc))
        except (KeyError, TypeError, ValueError) as exc:
            errors.setdefault(name, f"{type(exc).__name__}: {exc}")

    run("row_count", lambda: expect(
        len(batch) == len(rows),
        f"the batch has {len(batch)} rows, the selection has {len(rows)}"))
    run("keys", lambda: expect(
        batch.keys == tuple((str(shard.shard_key),
                             int(shard.records[index]["slot_id"]))
                            for shard, index in rows),
        "the batch keys are not the selected (shard_key, slot_id) pairs"))
    run("history", lambda: _check_history_binding(batch, rows, expect))
    run("target_binding", lambda: _check_target_binding(batch, rows, expect))
    run("raw_planes", lambda: _check_raw_planes(batch, rows, expect))
    return errors


def _check_history_binding(batch: Batch2F, rows: Sequence[tuple[DatasetShard, int]],
                           expect: Callable[[Any, str], None]) -> None:
    blocks = batch.act_hist.reshape(len(batch), *ACT_HIST_SHAPE)
    for row, (shard, index) in enumerate(rows):
        record = shard.records[index]
        history = [int(value) for value in record.get("history") or ()]
        expect(len(history) == C.ACTION_HISTORY,
               f"row {row}: the record's history is not "
               f"{C.ACTION_HISTORY} candidates")
        expect(blocks[row].argmax(axis=1).tolist() == history,
               f"row {row}: the packed act_hist {blocks[row].argmax(axis=1).tolist()} "
               f"!= the record's history {history}")


def _check_target_binding(batch: Batch2F, rows: Sequence[tuple[DatasetShard, int]],
                          expect: Callable[[Any, str], None]) -> None:
    for row, (shard, index) in enumerate(rows):
        record = shard.records[index]
        if batch.target_kind == TARGET_EXECUTED:
            want = record.get("executed_cand")
        elif batch.target_kind == TARGET_CHOSEN_VERIFIED:
            want = record.get("chosen")
            expect(record.get("chosen_verified") is True,
                   f"row {row}: a 'chosen_verified' batch contains a slot without a "
                   f"verified target")
        else:  # pragma: no cover - build_batch refuses unknown kinds
            raise Batch2FError(f"unknown target kind {batch.target_kind!r}")
        expect(int(batch.target[row]) == int(want),
               f"row {row}: packed target {int(batch.target[row])} != the record's "
               f"{want!r} for kind {batch.target_kind!r}")


def _check_raw_planes(batch: Batch2F, rows: Sequence[tuple[DatasetShard, int]],
                      expect: Callable[[Any, str], None]) -> None:
    for row, (shard, index) in enumerate(rows):
        raw_play = np.asarray(shard.planes["play"][index])
        raw_hud = np.asarray(shard.planes["hud"][index])
        expect(np.allclose(batch.play[row],
                           obs_spec_v3.normalize_play(raw_play), atol=0.0),
               f"row {row}: play is not uint8/255 of the stored stack")
        expect(np.allclose(batch.hud[row],
                           obs_spec_v3.normalize_hud(raw_hud), atol=0.0),
               f"row {row}: hud is not uint8/255 of the stored frame")


def batch_summary(batch: Batch2F, *, checks: Mapping[str, Mapping[str, str]] | None = None
                  ) -> dict[str, Any]:
    """A report-friendly description of one packed batch."""

    payload = batch.summary()
    if checks:
        payload["checks"] = {name: {"violations": len(errors),
                                    "errors": list(errors.values())[:3]}
                             for name, errors in checks.items()}
    return payload


__all__ = [
    "ACT_HIST_FLAT",
    "ACT_HIST_SHAPE",
    "Batch2F",
    "Batch2FError",
    "HUD_PLANE_SHAPE",
    "HUD_SHAPE",
    "N_ACTIONS",
    "PACK_SOURCE_S1",
    "PACK_SOURCE_V3",
    "PLAY_SHAPE",
    "SCHEMA",
    "batch_summary",
    "build_batch",
    "check_batch",
    "check_batch_bindings",
    "check_planes",
    "one_hot_targets",
    "pack_planes",
    "pack_source",
    "select_slice",
    "select_spread",
    "verified_indices",
]
