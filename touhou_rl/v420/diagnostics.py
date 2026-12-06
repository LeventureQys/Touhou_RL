"""T04 (WP420-03) layer-1 diagnostics: the stratified holdout and the safe-set rate.

Two jobs, both pure (numpy + the joined corpus' own records, no torch, no engine):

1. **The stratified holdout split.**  The joined two-frame corpus
   (:mod:`touhou_rl.v420.dataset_2f`) has 19,772 slots over three shards (train
   seeds 10/11/12).  The plan requires the layer-1 hold-out report, and it
   requires A0 to **not train on it**.  The split implemented here is
   deterministic, per-shard (stratified), and needs no RNG:

   * holdout = the slots of every shard whose row index is ``index % 5 == 4``,
     i.e. exactly 20 % of each shard (1,318 / 1,318 / 1,317 = 3,953 slots);
   * train = every other slot (15,819).

   A modular rule rather than ``random.sample`` on purpose: it is reproducible
   from the row indices alone, it cannot accidentally depend on a library's RNG,
   and anyone can re-derive the two sets from the published corpus in one line.

2. **The proper safe-set rate.**  Every slot of this corpus carries exactly one
   engine-verified candidate (T02d's ``verify_k=1``), so
   ``safe_set(slot) = {cand : verified_mask[cand] == 1}`` has size 1 — a *proper*
   safe set in the plan's sense (non-empty **and** not all 18 candidates).  The
   layer-1 metric is therefore "the fraction of slots whose predicted argmax lies
   inside the slot's own verified set".  It is reported next to top-1 and says
   something different: top-1 asks "did it reproduce the target it was trained
   on", the safe-set rate asks "did it land on an action the engine proved safe
   at that slot", which is what A1 will eventually supervise.

   The cost error is ``n/a``: this corpus has **no cost label** (T03's branch
   verification did not run, so no bounded-horizon cost exists).  Reporting a
   number there would invent a label; :func:`layer1_declaration` says so.

What this module is not
-----------------------
It contains no learning result.  :func:`safe_set_metrics` and the split are
measurement plumbing; the 256-slot overfit loop itself lives in
:mod:`touhou_rl.v420.train` because it owns the optimiser.  A model that fits 256
slots has demonstrated *memorisation*, not generalisation, and nothing here is
G420-2.
"""

from __future__ import annotations

import dataclasses
from typing import Any, Mapping, Sequence

import numpy as np

from touhou_rl.v420 import contracts as C
from touhou_rl.v420.dataset_2f import DatasetShard

SCHEMA = "v420-diagnostics/1"

#: Layer-1 protocol, frozen **before** the run (the same numbers the T02α
#: trainability probe used, so the two measurements stay comparable).
LAYER1_SLOTS = 256
LAYER1_STEPS = 300
LAYER1_LR = 3e-3
LAYER1_WEIGHT_DECAY = 0.0
LAYER1_BATCH = 256
LAYER1_SEED = 0
LAYER1_DEVICE = "cpu"
LAYER1_CURVE_EVERY = 25

#: The holdout rule: every ``stride``-th slot of each shard, offset ``offset``.
HOLDOUT_STRIDE = 5
HOLDOUT_OFFSET = 4
HOLDOUT_FRACTION = 1.0 / HOLDOUT_STRIDE


class DiagnosticsError(RuntimeError):
    """The split or the safe-set accounting cannot be trusted."""


# ---------------------------------------------------------------------------
# the stratified holdout
# ---------------------------------------------------------------------------
@dataclasses.dataclass(frozen=True)
class SplitRows:
    """The train / holdout rows of a joined corpus, as ``(shard_index, row)``."""

    train: tuple[tuple[int, int], ...]
    holdout: tuple[tuple[int, int], ...]
    per_shard: tuple[dict[str, Any], ...]
    stride: int
    offset: int

    @property
    def train_slots(self) -> int:
        return len(self.train)

    @property
    def holdout_slots(self) -> int:
        return len(self.holdout)

    @property
    def holdout_fraction(self) -> float:
        total = self.train_slots + self.holdout_slots
        return (self.holdout_slots / total) if total else 0.0

    def as_json(self) -> dict[str, Any]:
        return {
            "schema": SCHEMA + "/split",
            "by": "shard",
            "rule": (f"every {self.stride}th slot of each shard (row_index % "
                     f"{self.stride} == {self.offset}) is holdout"),
            "stride": int(self.stride),
            "offset": int(self.offset),
            "train_slots": self.train_slots,
            "holdout_slots": self.holdout_slots,
            "holdout_fraction": round(self.holdout_fraction, 6),
            "per_shard": [dict(entry) for entry in self.per_shard],
            "note": ("a modular rule, not a random sample: the two sets are "
                     "re-derivable from the published row indices alone"),
        }


def split_rows(shards: Sequence[DatasetShard], *, stride: int = HOLDOUT_STRIDE,
               offset: int = HOLDOUT_OFFSET) -> SplitRows:
    """Cut every shard into ``train`` / ``holdout`` by the frozen modular rule."""

    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 2:
        raise DiagnosticsError(f"stride must be an int >= 2, got {stride!r}")
    if isinstance(offset, bool) or not isinstance(offset, int) or not 0 <= offset < stride:
        raise DiagnosticsError(
            f"offset must be an int in [0,{stride}), got {offset!r}")
    if not shards:
        raise DiagnosticsError("no dataset shards to split")
    train: list[tuple[int, int]] = []
    holdout: list[tuple[int, int]] = []
    per_shard: list[dict[str, Any]] = []
    for shard_index, shard in enumerate(shards):
        rows = len(shard)
        if rows < stride:
            raise DiagnosticsError(
                f"shard {shard.shard_key} has {rows} rows, fewer than the stride "
                f"{stride}; the holdout rule cannot be applied")
        is_holdout = np.asarray([row % stride == offset for row in range(rows)])
        shard_holdout = int(is_holdout.sum())
        shard_train = rows - shard_holdout
        if shard_train <= 0 or shard_holdout <= 0:
            raise DiagnosticsError(
                f"shard {shard.shard_key}: the modular rule leaves {shard_train} "
                f"train / {shard_holdout} holdout rows; both must be non-empty")
        holdout.extend((shard_index, int(row))
                       for row in np.flatnonzero(is_holdout))
        train.extend((shard_index, int(row))
                     for row in np.flatnonzero(~is_holdout))
        per_shard.append({
            "shard_index": shard_index,
            "shard_key": shard.shard_key,
            "seed": shard.seed,
            "rows": rows,
            "train_slots": shard_train,
            "holdout_slots": shard_holdout,
            "holdout_fraction": round(shard_holdout / rows, 6),
        })
    split = SplitRows(train=tuple(train), holdout=tuple(holdout),
                      per_shard=tuple(per_shard), stride=int(stride),
                      offset=int(offset))
    if split.train_slots + split.holdout_slots != sum(len(shard) for shard in shards):
        raise DiagnosticsError("the split does not cover every corpus row")
    return split


def select_spread_rows(rows: Sequence[tuple[int, int]], total: int
                       ) -> tuple[tuple[int, int], ...]:
    """``total`` rows spread over the shards of ``rows``, per shard evenly.

    Proportional allocation by shard length and a strided choice inside each
    shard (never a head slice: the corpus is written in slot order, so a head
    slice is a slice of one episode prefix).  Deterministic: the same ``rows``
    and ``total`` always give the same selection.
    """

    if isinstance(total, bool) or not isinstance(total, int) or total <= 0:
        raise DiagnosticsError(f"total must be a positive int, got {total!r}")
    if not rows:
        raise DiagnosticsError("no rows to select from")
    grouped: dict[int, list[int]] = {}
    for shard_index, row in rows:
        grouped.setdefault(int(shard_index), []).append(int(row))
    for bucket in grouped.values():
        bucket.sort()
    lengths = {index: len(bucket) for index, bucket in grouped.items()}
    if sum(lengths.values()) < total:
        raise DiagnosticsError(
            f"asked for {total} rows, the pool only offers {sum(lengths.values())}")
    order = sorted(grouped)
    allocation = {index: total * lengths[index] // sum(lengths.values())
                  for index in order}
    remainder = total - sum(allocation.values())
    for index in order[:remainder]:
        allocation[index] += 1
    selected: list[tuple[int, int]] = []
    for index in order:
        count = allocation[index]
        if count == 0:
            continue
        bucket = grouped[index]
        positions = np.linspace(0, len(bucket) - 1, count).round().astype(np.int64)
        if len(set(positions.tolist())) != count:
            raise DiagnosticsError(
                f"shard index {index}: the strided selection produced duplicate "
                f"rows for {count} of {len(bucket)}")
        selected.extend((index, bucket[int(position)]) for position in positions)
    return tuple(selected)


# ---------------------------------------------------------------------------
# the proper safe set
# ---------------------------------------------------------------------------
def safe_set(record: Mapping[str, Any]) -> frozenset[int]:
    """``{cand : verified_mask[cand] == 1}`` — the engine-verified actions."""

    mask = record.get("verified_mask")
    if not isinstance(mask, (list, tuple)) or len(mask) != C.N_MOVE_FOCUS:
        raise DiagnosticsError(
            f"slot {record.get('slot_id')} of {record.get('shard_key')} has no "
            f"{C.N_MOVE_FOCUS}-wide verified_mask")
    flagged = frozenset(index for index, value in enumerate(mask) if bool(value))
    declared = record.get("verified_count")
    if declared is not None and int(declared) != len(flagged):
        raise DiagnosticsError(
            f"slot {record.get('slot_id')}: verified_count {declared} != the mask's "
            f"{len(flagged)}")
    return flagged


def safe_set_metrics(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """How many slots have an empty / all-safe / proper verified set."""

    empty = all_safe = proper = 0
    histogram: dict[str, int] = {}
    for record in records:
        flagged = safe_set(record)
        size = len(flagged)
        histogram[str(size)] = histogram.get(str(size), 0) + 1
        if size == 0:
            empty += 1
        elif size == C.N_MOVE_FOCUS:
            all_safe += 1
        else:
            proper += 1
    slots = len(records)
    return {
        "slots": slots,
        "safe_set_empty": empty,
        "safe_set_all": all_safe,
        "safe_set_proper": proper,
        "proper_rate": round(proper / slots, 6) if slots else None,
        "verified_count_histogram": dict(sorted(histogram.items(),
                                                key=lambda item: int(item[0]))),
        "definition": ("proper = a non-empty verified set that is not all "
                       f"{C.N_MOVE_FOCUS} candidates; an empty set is never padded "
                       "and an unverified action never joins the set"),
    }


def safe_set_hits(predictions: Sequence[int] | np.ndarray,
                  records: Sequence[Mapping[str, Any]]) -> int:
    """How many predictions land inside their own slot's verified set."""

    predicted = np.asarray(predictions, dtype=np.int64)
    if predicted.ndim != 1:
        raise DiagnosticsError(
            f"predictions must be 1-D, got shape {predicted.shape}")
    if predicted.shape[0] != len(records):
        raise DiagnosticsError(
            f"{predicted.shape[0]} predictions for {len(records)} records")
    hits = 0
    for row, record in enumerate(records):
        flagged = safe_set(record)
        if flagged and int(predicted[row]) in flagged:
            hits += 1
    return int(hits)


def safe_set_rate(predictions: Sequence[int] | np.ndarray,
                  records: Sequence[Mapping[str, Any]]) -> float | None:
    """The proper safe-set action rate (``None`` for an empty row set)."""

    if not records:
        return None
    return safe_set_hits(predictions, records) / len(records)


# ---------------------------------------------------------------------------
# the layer-1 declaration (must travel with the numbers)
# ---------------------------------------------------------------------------
def layer1_declaration() -> dict[str, Any]:
    """What layer 1 proves, and the four things it explicitly does not."""

    return {
        "claim": ("a 256-slot full-batch overfit shows the corpus, the label and the "
                  "optimiser can be fitted end to end"),
        "is_generalisation": False,
        "is_g420_2": False,
        "cost_error": "n/a",
        "cost_error_reason": (
            "this corpus carries no cost label: the bounded-horizon branch cost is "
            "produced by T03/WP420-02, which has not run, so reporting a cost error "
            "would invent a label"),
        "not_proved": [
            "256 slots against 731,802 parameters is memorisation, not learning",
            "the holdout numbers of an overfitted model are reported to show that it "
            "does not transfer; they are not a generalisation score",
            "no game metric is measured here: the layer-1 result is not an ability "
            "claim and cannot open G420-2",
            "the safe-set rate is measured against T02d's single verified candidate "
            "per slot; it is not a full 18-way safety ranking",
        ],
    }


__all__ = [
    "DiagnosticsError",
    "HOLDOUT_FRACTION",
    "HOLDOUT_OFFSET",
    "HOLDOUT_STRIDE",
    "LAYER1_BATCH",
    "LAYER1_CURVE_EVERY",
    "LAYER1_DEVICE",
    "LAYER1_LR",
    "LAYER1_SEED",
    "LAYER1_SLOTS",
    "LAYER1_STEPS",
    "LAYER1_WEIGHT_DECAY",
    "SCHEMA",
    "SplitRows",
    "layer1_declaration",
    "safe_set",
    "safe_set_hits",
    "safe_set_metrics",
    "safe_set_rate",
    "select_spread_rows",
    "split_rows",
]
