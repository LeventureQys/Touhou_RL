"""Append-only budget ledger for the v3.9.0 execution contract.

The batch runs under a hard budget -- 72 h wall clock, 72 h GPU, 500 000
decisions, 100 GB disk -- and no run may reset it by opening a fresh run
directory or bumping a protocol number.  The ledger is what makes that claim
auditable: one JSON line per expenditure, appended and fsynced, ``seq`` strictly
consecutive, and no entry point that rewrites, deletes or renumbers a line.

``append`` refuses a gap in ``seq`` and a schema violation (and writes nothing in
that case), ``read`` refuses a malformed line, ``summarise`` reports used and
remaining per metric (a negative remainder means the budget is overdrawn and is
never clamped), and ``check`` names the overdrawn metrics.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Sequence

LEDGER_SCHEMA: int = 1

ENTRY_KINDS: tuple[str, ...] = (
    "pre_freeze", "design", "audit", "smoke", "capture",
    "train", "eval", "confirm", "replay", "failed",
)

TOTALS: dict[str, int] = {
    "wall_s": 72 * 3600,
    "gpu_s": 72 * 3600,
    "decisions": 500_000,
    "disk_bytes": 100 * 1024 ** 3,
}

T0: str = "2026-11-06T09:28:00+08:00"

#: Field order of a ledger line; ``to_json``/``from_json`` must not reorder it.
FIELDS: tuple[str, ...] = (
    "seq", "stage", "substage", "kind", "command", "run_id", "started_at",
    "wall_s", "gpu_s", "decisions", "logic_frames", "sgd_samples",
    "disk_bytes", "note",
)

TEXT_FIELDS: tuple[str, ...] = ("stage", "substage", "command", "run_id", "note")
SECONDS_FIELDS: tuple[str, ...] = ("wall_s", "gpu_s")
COUNT_FIELDS: tuple[str, ...] = ("decisions", "logic_frames", "sgd_samples", "disk_bytes")
BUCKET_FIELDS: tuple[str, ...] = ("wall_s", "gpu_s", "decisions", "logic_frames", "sgd_samples", "disk_bytes")


class LedgerError(ValueError):
    """A ledger line violates the schema, or ``seq`` is not consecutive."""


def _is_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


@dataclass(frozen=True)
class LedgerEntry:
    """One expenditure line.  ``seq`` starts at 1 and grows by exactly one."""

    seq: int
    stage: str         # "E0".."E5" | "F"
    substage: str      # "A1".."A4" | "B1".. | "" allowed
    kind: str          # one of ENTRY_KINDS
    command: str
    run_id: str
    started_at: str    # ISO8601, must carry a timezone
    wall_s: float
    gpu_s: float
    decisions: int
    logic_frames: int
    sgd_samples: int
    disk_bytes: int
    note: str

    def to_json(self) -> dict:
        """Plain dict with exactly the dataclass field names, in field order."""
        return asdict(self)

    @classmethod
    def from_json(cls, obj: dict) -> "LedgerEntry":
        """Build an entry from a decoded JSON object, validating every field."""
        if not isinstance(obj, dict):
            raise LedgerError(f"entry must be a JSON object, got {type(obj).__name__}")
        missing = [name for name in FIELDS if name not in obj]
        if missing:
            raise LedgerError(f"missing field(s): {', '.join(missing)}")
        unknown = sorted(set(obj) - set(FIELDS))
        if unknown:
            raise LedgerError(f"unknown field(s): {', '.join(unknown)}")
        entry = cls(**{name: obj[name] for name in FIELDS})
        validate(entry)
        return entry


def validate(entry: LedgerEntry) -> None:
    """Raise :class:`LedgerError` unless ``entry`` satisfies the ledger schema."""
    if not _is_int(entry.seq) or entry.seq < 1:
        raise LedgerError(f"seq must be a positive int, got {entry.seq!r}")
    if entry.kind not in ENTRY_KINDS:
        raise LedgerError(f"kind {entry.kind!r} is not one of {', '.join(ENTRY_KINDS)}")
    for name in TEXT_FIELDS:
        value = getattr(entry, name)
        if not isinstance(value, str):
            raise LedgerError(f"{name} must be a str, got {type(value).__name__}")
    if not isinstance(entry.started_at, str) or not entry.started_at:
        raise LedgerError("started_at must be a non-empty ISO8601 string")
    try:
        parsed = datetime.fromisoformat(entry.started_at)
    except ValueError as exc:
        raise LedgerError(f"started_at is not ISO8601: {entry.started_at!r} ({exc})") from exc
    if parsed.tzinfo is None:
        raise LedgerError(f"started_at must carry a timezone: {entry.started_at!r}")
    for name in SECONDS_FIELDS:
        value = getattr(entry, name)
        if not _is_number(value):
            raise LedgerError(f"{name} must be a number, got {type(value).__name__}")
        if value < 0:
            raise LedgerError(f"{name} must be >= 0, got {value!r}")
    for name in COUNT_FIELDS:
        value = getattr(entry, name)
        if not _is_int(value):
            raise LedgerError(f"{name} must be an int, got {type(value).__name__}")
        if value < 0:
            raise LedgerError(f"{name} must be >= 0, got {value!r}")


def append(path: Path, entry: LedgerEntry) -> None:
    """Append one line, refusing a ``seq`` that does not follow the file.

    The entry is validated *before* the file is opened, so a schema violation
    never leaves half a line behind.  The write is flushed and fsynced.
    """
    path = Path(path)
    validate(entry)
    expected = 1
    if path.exists():
        entries = read(path)
        expected = entries[-1].seq + 1 if entries else 1
    if entry.seq != expected:
        raise LedgerError(f"seq must be {expected} (append-only ledger), got {entry.seq}")
    line = json.dumps(entry.to_json(), ensure_ascii=False) + "\n"
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(line)
        handle.flush()
        os.fsync(handle.fileno())


def read(path: Path) -> list[LedgerEntry]:
    """Read the ledger in file order.  Blank lines are ignored, bad lines raise."""
    path = Path(path)
    entries: list[LedgerEntry] = []
    for number, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LedgerError(f"line {number}: not JSON ({exc})") from exc
        try:
            entries.append(LedgerEntry.from_json(obj))
        except LedgerError as exc:
            raise LedgerError(f"line {number}: {exc}") from exc
    return entries


def _empty_bucket() -> dict:
    bucket: dict = {"entries": 0}
    for name in BUCKET_FIELDS:
        bucket[name] = 0.0 if name in SECONDS_FIELDS else 0
    return bucket


def _add(bucket: dict, entry: LedgerEntry) -> None:
    bucket["entries"] += 1
    for name in BUCKET_FIELDS:
        if name in SECONDS_FIELDS:
            bucket[name] += float(getattr(entry, name))
        else:
            bucket[name] += int(getattr(entry, name))


def summarise(entries: Sequence[LedgerEntry]) -> dict:
    """Used/remaining/fraction per budget metric, plus per-stage and per-kind totals."""
    used: dict = {"wall_s": 0.0, "gpu_s": 0.0, "decisions": 0, "disk_bytes": 0}
    by_stage: dict[str, dict] = {}
    by_kind: dict[str, dict] = {}
    for entry in entries:
        for name in ("wall_s", "gpu_s"):
            used[name] += float(getattr(entry, name))
        for name in ("decisions", "disk_bytes"):
            used[name] += int(getattr(entry, name))
        _add(by_stage.setdefault(entry.stage, _empty_bucket()), entry)
        _add(by_kind.setdefault(entry.kind, _empty_bucket()), entry)
    remaining = {name: TOTALS[name] - used[name] for name in TOTALS}
    fraction = {
        name: (used[name] / TOTALS[name] if TOTALS[name] else 0.0) for name in TOTALS
    }
    return {
        "totals": dict(TOTALS),
        "used": used,
        "remaining": remaining,
        "fraction": fraction,
        "by_stage": by_stage,
        "by_kind": by_kind,
        "entries": len(entries),
        "t0": T0,
        "schema": LEDGER_SCHEMA,
    }


def check(entries: Sequence[LedgerEntry]) -> list[str]:
    """Names of the metrics whose used amount exceeds its total; empty means healthy."""
    used = summarise(entries)["used"]
    return [name for name in TOTALS if used[name] > TOTALS[name]]
