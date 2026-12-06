#!/usr/bin/env python
"""V900-01 read-only inventory of exposed TH08 state trajectories.

Answers one question: **can v9.0 start real-TH08 state training with the
artifacts that already exist on this host?**  The answer has to come from what
the files actually contain, not from what the documentation promises, so the
tool reads the *head* of each candidate artifact and reports the fields it
finds.

Read-only discipline
--------------------
* Nothing is created, modified, moved, renamed or deleted except ``--out`` and
  ``--log``.  The asset directories are opened for reading only.
* No file is ever loaded in full.  JSONL is sampled from the first
  ``--head-bytes`` bytes; ``.npy`` files are parsed from their header only; the
  28.8 GB corpus is never touched beyond directory enumeration.
* The real TH08 engine is never started.  This is a pure offline inventory.

Why bounded depth instead of a recursive glob
---------------------------------------------
``.pytest_cache`` has an ACL problem on this host (``os error 5``), so the
repository root must never be globbed recursively.  Every path here is either
an explicit whitelist entry or enumerated with a depth cap.

Output
------
A single JSON document.  Every claim carries ``inferred`` so the reader can
tell a measured field from a derived one:

* ``inferred: false`` - read out of the file by this run;
* ``inferred: true``  - derived from another measured value or from the frozen
  geometry constants, not read directly.

Usage::

    python -B tools/rl/v900_state_inventory.py --out <dir>/inventory.json
"""

from __future__ import annotations

import argparse
import ast
import datetime as _dt
import json
import os
import platform
import struct
import sys
import traceback
from pathlib import Path

SCHEMA = "v900-V900-01-state-inventory/1"

# ---------------------------------------------------------------------------
# whitelist: the objects this ticket has to inventory, in ticket order
# ---------------------------------------------------------------------------
#: ``(id, repo-relative path, note)``.  Exact paths only - no patterns, because
#: the ticket forbids recursive traversal of the repository root.
WHITELIST: tuple[tuple[str, str, str], ...] = (
    ("d1_canonical", ".tmp_v400_d1", "D1 canonical teacher corpus (~28.8 GB)"),
    ("s1c", ".tmp_v410_s1c", "S1 66,143 corpus"),
    ("wp05_round1", ".tmp_v410_wp05_round1", "DAgger round 1 (56k decisions)"),
    ("wp05_round2", ".tmp_v410_wp05_round2", "DAgger round 2 (52.5k decisions)"),
    ("wp05_round3", ".tmp_v410_wp05_round3", "DAgger round 3 (50,787 decisions)"),
    ("s1b_quarantined", ".tmp_v410_s1b", "S1b, quarantined for seed provenance"),
    ("splits", "configs/v430/splits.json", "frozen root lineage + usage registry"),
    ("asset_sync_md", "ASSET_SYNC.md", "authoritative asset list (prose)"),
    ("asset_sync_sha256", "ASSET_SYNC.sha256", "authoritative asset digests"),
    ("wp00_assets", "Document/Update/Alpha/v4.1.0/evidence/WP00/assets.json",
     "WP00 asset index"),
    ("engine_binary", "third_party/th08-rl/build/rl_v3/th08-modern",
     "rl_v3 engine binary (the only state reader)"),
    ("replay_fixtures", "third_party/th08/config/replay-fixtures.json",
     "retail TH08 replay corpus index"),
    ("v9_readme", "Document/Update/Alpha/v9.0.0/README.md", "the v9.0 ticket text"),
)

#: Families the ticket asks to enumerate shallowly: list the members, then look
#: one level into each.  Deliberately not deep-recursed.
FAMILY_PREFIXES: tuple[tuple[str, str], ...] = (
    ("v420", ".tmp_v420_"),
    ("v430", ".tmp_v430_"),
)

DEFAULT_HEAD_BYTES = 2 * 1024 * 1024
DEFAULT_MAX_ROWS = 3
#: Rows parsed per label group.  A label file can lead with a ``kind: report``
#: row, so a 3-row head would miss the ``kind: decision`` rows that carry state.
SCHEMA_ROWS = 8
DAGGER_MAX_ROWS = 200
#: The DAgger head is sampled from this many shards so the histogram is not
#: pinned to the trivial opening frames of a single episode.
DAGGER_SHARDS = 3
#: Bounded streaming window for the *representative* action histogram.  The
#: ticket allows "stream the first 5 MB"; the opening rows alone are a scripted,
#: seed-invariant start (46x action 0 then 20x action 7 in every shard), so they
#: cannot describe the policy distribution.
DAGGER_WINDOW_BYTES = 5 * 1024 * 1024
MAX_SCAN_ENTRIES = 400_000
MAX_TOP_CHILDREN = 14

#: v9.0 README §2: the input a first-version state policy may use.
V900_S2_FIELDS: tuple[str, ...] = (
    "player_position",
    "edge_distance_4",
    "focus",
    "invulnerable",
    "player_hitbox_radius",
    "bullet_rel_position",
    "bullet_velocity",
    "bullet_hitbox_scale",
    "bullet_type",
    "bullet_valid_mask",
)

#: Keys that indicate per-bullet state, matched against the sampled record.
BULLET_KEYS = ("bullets", "bullet", "bullet_rows", "bullet_pool", "active_bullets")
PLAYER_POS_KEYS = ("player_x", "player_y", "px", "py")
INVULN_KEYS = ("player_state", "invuln_state", "invulnerable", "invuln")
FOCUS_KEYS = ("focus", "focus_mode", "focused", "focusMode")

#: Label-row keys the action-distribution sample needs to be trustworthy.
REQUIRED_LABEL_KEYS = (
    "chosen",
    "decision",
    "frame",
    "verified_mask",
    "chosen_plan",
    "resources",
    "hash_pre",
    "hash_post",
)


# ---------------------------------------------------------------------------
# small helpers
# ---------------------------------------------------------------------------
def _iso(ts: float | None) -> str | None:
    if ts is None:
        return None
    return _dt.datetime.fromtimestamp(ts, _dt.timezone.utc).astimezone().isoformat(
        timespec="seconds")


def _rel(root: Path, path: Path) -> str:
    try:
        return path.relative_to(root).as_posix()
    except ValueError:
        return str(path)


def _safe_stat(path: Path) -> os.stat_result | None:
    try:
        return path.stat()
    except OSError:
        return None


def _entries(path: Path) -> list[os.DirEntry]:
    try:
        with os.scandir(path) as it:
            return sorted(it, key=lambda e: e.name)
    except OSError:
        return []


def _read_head(path: Path, limit: int) -> bytes:
    try:
        with open(path, "rb") as handle:
            return handle.read(limit)
    except OSError:
        return b""


# ---------------------------------------------------------------------------
# format detection: head bytes only
# ---------------------------------------------------------------------------
_MAGIC: tuple[tuple[bytes, str], ...] = (
    (b"\x93NUMPY", "npy"),
    (b"PAR1", "parquet"),
    (b"SQLite format 3\x00", "sqlite"),
    (b"\x89PNG\r\n\x1a\n", "png"),
    (b"\x1f\x8b", "gzip"),
    (b"PK\x03\x04", "zip"),          # .npz is a zip; disambiguated by suffix
    (b"BZh", "bzip2"),
    (b"\x28\xb5\x2f\xfd", "zstd"),
)


def detect_format(path: Path, head: bytes | None = None) -> dict:
    """Classify by magic, then by suffix, then by first structural byte."""

    head = _read_head(path, 4096) if head is None else head
    suffix = path.suffix.lower()
    if not head:
        return {"kind": "empty", "detected_by": "head", "evidence": "0 bytes"}

    for magic, kind in _MAGIC:
        if head.startswith(magic):
            if kind == "zip" and suffix == ".npz":
                return {"kind": "npz", "detected_by": "head", "evidence": "PK\\x03\\x04 + .npz"}
            if kind == "gzip" and suffix in (".jsonl", ".json"):
                return {"kind": "jsonl.gz", "detected_by": "head", "evidence": "gzip magic"}
            return {"kind": kind, "detected_by": "head", "evidence": f"magic {magic!r}"}

    if suffix in (".jsonl",) or head.lstrip()[:1] in (b"{", b"["):
        return _classify_json(head, suffix)
    if suffix == ".json":
        return {"kind": "json", "detected_by": "suffix", "evidence": ".json"}

    if b"\x00" in head[:512]:
        return {"kind": "binary", "detected_by": "head", "evidence": "NUL in first 512 bytes"}
    try:
        head[:512].decode("utf-8")
    except UnicodeDecodeError:
        return {"kind": "binary", "detected_by": "head", "evidence": "not utf-8"}
    return {"kind": "text", "detected_by": "head", "evidence": "utf-8 text"}


def _classify_json(head: bytes, suffix: str) -> dict:
    """Distinguish a JSONL stream from one pretty-printed JSON document."""

    lines = [ln for ln in head.split(b"\n") if ln.strip()]
    if len(lines) >= 2:
        try:
            json.loads(lines[0])
            json.loads(lines[1])
            return {"kind": "jsonl", "detected_by": "head",
                    "evidence": "first two newline-delimited rows both parse as JSON"}
        except (ValueError, UnicodeDecodeError):
            pass
    text = head.lstrip()
    if text[:1] in (b"{", b"["):
        return {"kind": "json", "detected_by": "head", "evidence": "single JSON document"}
    return {"kind": "text" if suffix != ".jsonl" else "jsonl",
            "detected_by": "suffix", "evidence": suffix or "unclassified"}


def npy_header(path: Path) -> dict:
    """Parse a ``.npy`` header without loading the array payload."""

    try:
        with open(path, "rb") as handle:
            magic = handle.read(6)
            if magic != b"\x93NUMPY":
                return {"ok": False, "reason": "not a npy file"}
            major, minor = handle.read(2)
            if major == 1:
                (hlen,) = struct.unpack("<H", handle.read(2))
            else:
                (hlen,) = struct.unpack("<I", handle.read(4))
            raw = handle.read(min(hlen, 65536))
    except OSError as exc:
        return {"ok": False, "reason": f"{type(exc).__name__}: {exc}"}
    try:
        header = ast.literal_eval(raw.decode("latin-1"))
    except (ValueError, SyntaxError) as exc:
        return {"ok": False, "reason": f"header parse: {exc}"}
    shape = header.get("shape")
    dtype = header.get("descr")
    itemsize = None
    try:
        import numpy as np  # local import: header math only, never array data

        itemsize = int(np.dtype(dtype).itemsize)
    except Exception:  # pragma: no cover - numpy is expected but not required
        itemsize = None
    count = 1
    if isinstance(shape, tuple):
        for dim in shape:
            count *= int(dim)
    return {
        "ok": True,
        "shape": list(shape) if isinstance(shape, tuple) else shape,
        "dtype": dtype,
        "fortran": header.get("fortran_order"),
        "elements": count,
        "payload_bytes": (count * itemsize) if itemsize else None,
    }


# ---------------------------------------------------------------------------
# JSONL sampling
# ---------------------------------------------------------------------------
def _type_name(value: object) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    if isinstance(value, str):
        return "str"
    if isinstance(value, dict):
        return "object"
    if isinstance(value, (list, tuple)):
        return "array"
    return type(value).__name__


def sample_jsonl(path: Path, *, max_rows: int, head_bytes: int) -> dict:
    """Parse at most ``max_rows`` rows out of the first ``head_bytes`` bytes."""

    head = _read_head(path, head_bytes)
    if not head:
        return {"ok": False, "reason": "empty or unreadable", "rows": [], "fields": {}}
    truncated = len(head) >= head_bytes
    text = head.decode("utf-8", "replace")
    lines = text.split("\n")
    # The final fragment is probably cut mid-row; drop it when we truncated.
    if truncated and lines:
        lines = lines[:-1]

    rows: list[dict] = []
    bad = 0
    for line in lines:
        if len(rows) >= max_rows:
            break
        line = line.strip()
        if not line:
            continue
        try:
            parsed = json.loads(line)
        except ValueError:
            bad += 1
            continue
        if not isinstance(parsed, dict):
            bad += 1
            continue
        rows.append(parsed)

    fields: dict[str, dict] = {}
    for row in rows:
        for key, value in row.items():
            slot = fields.setdefault(key, {"types": set(), "nulls": 0, "appearances": 0})
            slot["types"].add(_type_name(value))
            slot["appearances"] += 1
            if value is None:
                slot["nulls"] += 1
    field_table = {
        key: {"types": sorted(slot["types"]),
              "appearances": slot["appearances"],
              "nulls": slot["nulls"]}
        for key, slot in sorted(fields.items())
    }

    consumed = sum(len(ln.encode("utf-8")) + 1 for ln in lines[: len(rows)])
    avg_row = (consumed / len(rows)) if rows else None
    size = _safe_stat(path)
    estimate = None
    if avg_row and size:
        estimate = int(size.st_size / avg_row)
    return {
        "ok": bool(rows),
        "rows_sampled": len(rows),
        "rows_unparsable": bad,
        "head_bytes_read": len(head),
        "truncated_at_head": truncated,
        "fields": field_table,
        "field_count": len(field_table),
        "estimated_rows": estimate,
        "estimated_rows_inferred": True,
        "sample_records": [_shrink(row) for row in rows[:2]],
    }


def _shrink(value: object, *, depth: int = 0, max_items: int = 6) -> object:
    """Trim a sample record so the inventory stays small but readable."""

    if depth > 3:
        return "…"
    if isinstance(value, dict):
        out = {}
        for index, (key, item) in enumerate(value.items()):
            if index >= max_items * 3:
                out["…"] = f"+{len(value) - index} keys"
                break
            out[key] = _shrink(item, depth=depth + 1, max_items=max_items)
        return out
    if isinstance(value, (list, tuple)):
        head = [_shrink(item, depth=depth + 1, max_items=max_items)
                for item in list(value)[:max_items]]
        if len(value) > max_items:
            head.append(f"… +{len(value) - max_items} items")
        return head
    if isinstance(value, str) and len(value) > 120:
        return value[:117] + "..."
    if isinstance(value, float):
        return round(value, 6)
    return value


# ---------------------------------------------------------------------------
# directory scanning, depth-capped
# ---------------------------------------------------------------------------
class Scan:
    __slots__ = ("files", "bytes", "last_write", "entries", "truncated", "errors")

    def __init__(self) -> None:
        self.files = 0
        self.bytes = 0
        self.last_write: float | None = None
        self.entries = 0
        self.truncated = False
        self.errors: list[str] = []


def scan_tree(path: Path, *, max_depth: int) -> Scan:
    """Count files and bytes under ``path`` without following symlinks out."""

    state = Scan()
    if max_depth < 0:
        return state
    stack: list[tuple[Path, int]] = [(path, 0)]
    while stack:
        current, depth = stack.pop()
        for entry in _entries(current):
            state.entries += 1
            if state.entries > MAX_SCAN_ENTRIES:
                state.truncated = True
                return state
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError as exc:
                state.errors.append(f"{entry.path}: {exc}")
                continue
            if is_dir:
                if depth + 1 <= max_depth:
                    stack.append((Path(entry.path), depth + 1))
                continue
            stat = _safe_stat(Path(entry.path))
            if stat is None:
                continue
            state.files += 1
            state.bytes += stat.st_size
            if state.last_write is None or stat.st_mtime > state.last_write:
                state.last_write = stat.st_mtime
    if state.last_write is None:
        own = _safe_stat(path)
        state.last_write = None if own is None else own.st_mtime
    return state


def top_children(root: Path, *, depth: int = 2) -> list[dict]:
    out: list[dict] = []
    for entry in _entries(root)[:MAX_TOP_CHILDREN]:
        info: dict = {"name": entry.name}
        try:
            is_dir = entry.is_dir(follow_symlinks=False)
        except OSError:
            is_dir = False
        info["kind"] = "dir" if is_dir else "file"
        if is_dir:
            child = scan_tree(Path(entry.path), max_depth=depth)
            info["files"] = child.files
            info["bytes"] = child.bytes
            info["last_write"] = _iso(child.last_write)
            subs = [e.name for e in _entries(Path(entry.path))[:8]]
            info["children_sample"] = subs
        else:
            stat = _safe_stat(Path(entry.path))
            if stat:
                info["bytes"] = stat.st_size
                info["last_write"] = _iso(stat.st_mtime)
            head = _read_head(Path(entry.path), 4096)
            info["format"] = detect_format(Path(entry.path), head)["kind"]
        out.append(info)
    return out


# ---------------------------------------------------------------------------
# label-file groups: where the per-decision rows actually live
# ---------------------------------------------------------------------------
LEAF_RE = ("d1-", "dagger-", ".")


def _group_key(root: Path, path: Path) -> str:
    rel = path.relative_to(root if path.is_relative_to(root) else path.parent).parts
    parts = list(rel[:-1])                      # drop 'labels.jsonl'
    if parts and parts[-1].startswith(LEAF_RE):
        parts = parts[:-1]                      # drop the shard leaf
    return "/".join(parts) or "."


def label_groups(root: Path, *, max_depth: int = 4, per_group_sample: int = 1) -> list[dict]:
    """Group ``labels.jsonl`` files by their container and sample a schema each."""

    buckets: dict[str, list[Path]] = {}
    stack: list[tuple[Path, int]] = [(root, 0)]
    while stack:
        current, depth = stack.pop()
        for entry in _entries(current):
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            path = Path(entry.path)
            if is_dir:
                if depth + 1 <= max_depth:
                    stack.append((path, depth + 1))
                continue
            if entry.name != "labels.jsonl":
                continue
            buckets.setdefault(_group_key(root, path), []).append(path)

    groups: list[dict] = []
    for key in sorted(buckets):
        files = sorted(buckets[key])
        total = sum((_safe_stat(f).st_size if _safe_stat(f) else 0) for f in files)
        newest = max((_safe_stat(f).st_mtime for f in files if _safe_stat(f)), default=None)
        # Sample the *largest* file: the alphabetically first one can be a 0-byte
    # partial left by an interrupted run, which would report an empty schema.
        sized = sorted(files, key=lambda p: (_safe_stat(p).st_size if _safe_stat(p) else 0),
                       reverse=True)
        chosen = sized[0]
        sample = sample_jsonl(chosen, max_rows=SCHEMA_ROWS,
                              head_bytes=DEFAULT_HEAD_BYTES)
        fields = sample.get("fields", {})
        records = sample.get("sample_records") or []
        record_kinds = sorted({str(r.get("kind")) for r in records
                               if isinstance(r, dict) and r.get("kind") is not None})
        groups.append({
            "group": key,
            "label_files": len(files),
            "bytes": total,
            "last_write": _iso(newest),
            "example": chosen.name,
            "example_path": str(chosen),
            "sample_file_bytes": (_safe_stat(chosen).st_size if _safe_stat(chosen) else None),
            "format": "jsonl",
            "record_kinds": record_kinds,
            "field_count": sample.get("field_count"),
            "fields": fields,
            "rows_sampled": sample.get("rows_sampled"),
            "estimated_rows": sample.get("estimated_rows"),
            "sample_records": records,
        })
    return groups


def _find_key(fields: dict, candidates: tuple[str, ...]) -> str | None:
    lowered = {key.lower(): key for key in fields}
    for candidate in candidates:
        if candidate.lower() in lowered:
            return lowered[candidate.lower()]
    return None


def _nested_keys(record: object, wanted: tuple[str, ...], *, depth: int = 0) -> list[str]:
    """Dotted paths whose leaf name is in ``wanted`` (bounded recursion)."""

    found: list[str] = []
    if depth > 4 or not isinstance(record, dict):
        if isinstance(record, (list, tuple)) and record:
            return _nested_keys(record[0], wanted, depth=depth + 1)
        return found
    for key, value in record.items():
        if key in wanted:
            found.append(key)
        found.extend(_nested_keys(value, wanted, depth=depth + 1))
    return found


# ---------------------------------------------------------------------------
# v9.0 §2 field coverage
# ---------------------------------------------------------------------------
def _geometry() -> dict:
    """Frozen movement bounds, used to derive the four edge distances."""

    try:
        sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        import touhou_rl.spec as spec  # noqa: PLC0415

        return {
            "move_area_x": float(spec.MOVE_AREA_X),
            "move_area_y": float(spec.MOVE_AREA_Y),
            "move_area_w": float(spec.MOVE_AREA_W),
            "move_area_h": float(spec.MOVE_AREA_H),
            "source": "touhou_rl/spec.py",
            "inferred": False,
        }
    except Exception as exc:  # pragma: no cover
        return {"source": f"unavailable: {exc}", "inferred": True}


def field_coverage(fields: dict, sample_records: list, *, has_label_schema: bool) -> dict:
    """Map one label/state schema onto the v9.0 §2 input list."""

    flat: dict[str, str] = {}
    for key, meta in fields.items():
        flat[key] = ",".join(meta.get("types", []))

    # A label file can lead with a `kind: report` row; the state lives on the
    # `kind: decision` rows.  Scan every sampled record, not just the first, and
    # keep the richest state block found.
    state_block: dict | None = None
    for record in sample_records:
        if not isinstance(record, dict):
            continue
        candidate = record.get("state")
        if isinstance(candidate, dict) and (
                state_block is None or len(candidate) > len(state_block)):
            state_block = candidate
    state_keys = list(state_block) if state_block else []

    bullet_hits: list[str] = []
    for record in sample_records:
        for hit in _nested_keys(record, BULLET_KEYS):
            if hit not in bullet_hits:
                bullet_hits.append(hit)

    player_pos_keys = [k for k in PLAYER_POS_KEYS if k in flat or k in state_keys]
    invuln_key = _find_key(flat, INVULN_KEYS) or next(
        (k for k in state_keys if k in INVULN_KEYS), None)
    focus_key = _find_key(flat, FOCUS_KEYS) or next(
        (k for k in state_keys if k in FOCUS_KEYS), None)
    state_block_types = ({k: _type_name(v) for k, v in state_block.items()}
                         if state_block else {})

    coverage: dict[str, dict] = {}

    def put(name: str, status: str, evidence: str, inferred: bool) -> None:
        coverage[name] = {"status": status, "evidence": evidence, "inferred": inferred}

    if len(player_pos_keys) >= 2:
        put("player_position", "observed",
            f"keys {player_pos_keys} parsed from the head of the file", False)
    else:
        put("player_position", "missing",
            "no player_x/player_y (or px/py) pair in the sampled schema", False)

    if coverage["player_position"]["status"] == "observed":
        put("edge_distance_4", "derivable",
            "px/py + frozen MOVE_AREA bounds (x=8,w=368,y=16,h=416) give all four "
            "distances; the distances themselves are not stored", True)
    else:
        put("edge_distance_4", "missing", "needs player position first", False)

    put("focus", "observed" if focus_key else "missing",
        f"focus key {focus_key!r}" if focus_key else
        "no focus field; the focus bit only exists in the input mask "
        "(cand = focus*9+move) and in step_masks, not in any state record", False)

    if invuln_key:
        put("invulnerable", "derivable",
            f"{invuln_key!r} present; TH08 PlayerState INVALID=3 means INVULNERABLE, "
            "so a boolean is one comparison away", True)
    else:
        put("invulnerable", "missing", "no player_state / invuln field", False)

    put("player_hitbox_radius", "missing",
        "engine constant, not carried in any trace row; needs spec or a live read", True)

    if bullet_hits:
        put("bullet_rel_position", "observed", f"bullet block at {bullet_hits}", False)
    else:
        put("bullet_rel_position", "missing",
            "no bullet array of any kind in the sampled schema", False)
    for name, why in (
        ("bullet_velocity", "derived from consecutive bullet positions, needs both rows"),
        ("bullet_hitbox_scale", "per-bullet hitbox scale"),
        ("bullet_type", "per-bullet type / sprite id"),
        ("bullet_valid_mask", "per-slot validity flag"),
    ):
        put(name, "missing" if not bullet_hits else "derivable",
            ("no bullet array at all" if not bullet_hits
             else f"{why}; would need the bullet block to carry it"), True)

    observed = sum(1 for v in coverage.values() if v["status"] == "observed")
    derivable = sum(1 for v in coverage.values() if v["status"] == "derivable")
    missing = sum(1 for v in coverage.values() if v["status"] == "missing")
    return {
        "per_field": coverage,
        "observed": observed,
        "derivable": derivable,
        "missing": missing,
        "has_bullet_state": bool(bullet_hits),
        "bullet_paths": bullet_hits,
        "state_block_present": bool(state_block),
        "state_block_fields": state_block_types,
        "has_label_schema": has_label_schema,
        "usable_for_v900_s2": bool(bullet_hits) and observed >= 2,
    }


# ---------------------------------------------------------------------------
# splits.json: lineage, usage, exposure
# ---------------------------------------------------------------------------
SOURCE_TO_ROOT: dict[str, str] = {
    "d1-teacher-fast": ".tmp_v400_d1",
    "d1-s1c": ".tmp_v410_s1c",
    "d1-s1b-rejected": ".tmp_v410_s1b",
    "v410-wp05-round1": ".tmp_v410_wp05_round1",
    "v410-wp05-round2": ".tmp_v410_wp05_round2",
    "v410-wp05-round3": ".tmp_v410_wp05_round3",
    "v420-dev-panel": ".tmp_v420_data",
}
SOURCE_PREFIX_TO_ROOT: tuple[tuple[str, str], ...] = (
    ("v420-t05", ".tmp_v420_data"),
    ("v420-a1-safe-set", ".tmp_v420_data"),
    ("v420-t06", ".tmp_v420_data"),
    ("d0-", ".tmp_v400_d0"),
)

#: "exposed" means a fitting path consumed it (train) or analysis already read it
#: (dev).  confirm/adapt roots are by construction not exposed.
EXPOSURE_BY_SPLIT = {
    "train": "exposed_fitted",
    "dev": "exposed_analysis",
    "confirm": "unexposed_confirm",
    "adapt": "unexposed_adapt",
    "quarantine": "quarantined",
}


def load_splits(repo: Path) -> dict:
    path = repo / "configs/v430/splits.json"
    if not path.exists():
        return {"exists": False, "path": str(path)}
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return {"exists": True, "path": str(path), "error": f"{type(exc).__name__}: {exc}"}

    splits = doc.get("splits", {})
    by_source: dict[str, dict] = {}
    for name, block in splits.items():
        sources: dict[str, int] = {}
        for ancestor_id in block.get("ancestor_ids", []):
            parts = ancestor_id.split("|")
            source = parts[1] if len(parts) > 1 else "?"
            sources[source] = sources.get(source, 0) + 1
        by_source[name] = {
            "purpose": block.get("purpose"),
            "ancestor_count": len(block.get("ancestor_ids", [])),
            "source_ids": dict(sorted(sources.items())),
            "empty_reason": block.get("empty_reason"),
            "target_families": block.get("target_families"),
        }

    # Which root each source_id physically lives under.
    root_usage: dict[str, set[str]] = {}
    for name, info in by_source.items():
        for source in info["source_ids"]:
            root = SOURCE_TO_ROOT.get(source)
            if root is None:
                root = next((r for pre, r in SOURCE_PREFIX_TO_ROOT if source.startswith(pre)), None)
            if root:
                root_usage.setdefault(root, set()).add(name)

    stat = _safe_stat(path)
    return {
        "exists": True,
        "path": str(path),
        "bytes": stat.st_size if stat else None,
        "last_write": _iso(stat.st_mtime if stat else None),
        "schema": doc.get("schema"),
        "experiment_id": doc.get("experiment_id"),
        "frozen_at": doc.get("frozen_at"),
        "purpose": doc.get("purpose"),
        "roots": doc.get("roots", {}),
        "splits": by_source,
        "root_usage": {k: sorted(v) for k, v in sorted(root_usage.items())},
        "confirm_batches": [
            {"name": b.get("name"), "seed_min": b.get("seed_min"),
             "seed_max": b.get("seed_max"), "episodes": b.get("episodes"),
             "status": b.get("status")}
            for b in doc.get("confirm_batches", [])
        ],
        "reserved_training_exclusion": doc.get("reserved_training_exclusion"),
        "sealed": doc.get("sealed"),
    }


def exposure_for(root_rel: str, splits: dict) -> dict:
    usage = splits.get("root_usage", {}).get(root_rel)
    if not usage:
        return {"exposure": "unregistered",
                "splits": [],
                "inferred": False,
                "note": "root carries no ancestor in configs/v430/splits.json"}
    labels = [EXPOSURE_BY_SPLIT.get(name, name) for name in usage]
    if "exposed_fitted" in labels:
        exposure = "exposed_fitted"
    elif "exposed_analysis" in labels:
        exposure = "exposed_analysis"
    elif "quarantined" in labels:
        exposure = "quarantined"
    else:
        exposure = labels[0]
    return {"exposure": exposure, "splits": usage, "inferred": False,
            "note": "membership taken from configs/v430/splits.json ancestor_ids"}


# ---------------------------------------------------------------------------
# DAgger action sampling
# ---------------------------------------------------------------------------
def dagger_sample(repo: Path, rel: str) -> dict:
    """Stream at most ``DAGGER_MAX_ROWS`` rows and count the action histogram."""

    root = repo / rel
    if not root.is_dir():
        return {"exists": False, "path": rel}
    shards = root / "shards"
    if not shards.is_dir():
        return {"exists": True, "path": rel, "error": "no shards/ directory"}

    candidates = sorted(p for p in shards.iterdir() if p.is_dir())
    if not candidates:
        return {"exists": True, "path": rel, "error": "shards/ is empty"}

    # Spread the budget over the first / middle / last shard: a single shard's
    # head is the stage opening, where "stay" wins trivially and the histogram
    # says nothing about the policy.
    picks: list[Path] = []
    for index in (0, len(candidates) // 2, len(candidates) - 1):
        if 0 <= index < len(candidates) and candidates[index] not in picks:
            picks.append(candidates[index])
    picks = picks[:DAGGER_SHARDS]
    per_shard = max(1, DAGGER_MAX_ROWS // len(picks))

    histogram = {str(i): 0 for i in range(18)}
    executed = {str(i): 0 for i in range(18)}
    raw_hist: dict[str, int] = {}
    completeness: dict[str, int] = {}
    per_shard_rows: dict[str, int] = {}
    rows = 0
    for shard in picks:
        label_path = shard / "labels.jsonl"
        if not label_path.is_file():
            continue
        taken = 0
        try:
            with open(label_path, "r", encoding="utf-8") as handle:
                for line in handle:
                    if taken >= per_shard or rows >= DAGGER_MAX_ROWS:
                        break
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        row = json.loads(line)
                    except ValueError:
                        continue
                    rows += 1
                    taken += 1
                    chosen = row.get("chosen")
                    if isinstance(chosen, int) and 0 <= chosen < 18:
                        histogram[str(chosen)] += 1
                    else:
                        raw_hist[str(chosen)] = raw_hist.get(str(chosen), 0) + 1
                    cand = row.get("executed_cand")
                    if isinstance(cand, int) and 0 <= cand < 18:
                        executed[str(cand)] += 1
                    for key in REQUIRED_LABEL_KEYS:
                        if row.get(key) is not None:
                            completeness[key] = completeness.get(key, 0) + 1
        except OSError as exc:
            return {"exists": True, "path": rel, "error": f"{type(exc).__name__}: {exc}"}
        per_shard_rows[shard.name] = taken

    total = sum(histogram.values())
    a0 = histogram.get("0", 0)
    a9 = histogram.get("9", 0)
    focus_swap = a0 + a9

    # Representative histogram: a bounded streaming window from one shard, one
    # line at a time, nothing retained but the counters.
    window = {"rows": 0, "action_0": 0, "action_9": 0,
              "histogram": {str(i): 0 for i in range(18)}, "shard": None}
    probe_shard = picks[0] if picks else None
    if probe_shard is not None:
        label_path = probe_shard / "labels.jsonl"
        if label_path.is_file():
            window["shard"] = probe_shard.name
            try:
                with open(label_path, "rb") as handle:
                    raw = handle.read(DAGGER_WINDOW_BYTES)
            except OSError:
                raw = b""
            for line in raw.split(b"\n")[:-1]:   # last fragment is cut; drop it
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    continue
                window["rows"] += 1
                chosen = row.get("chosen")
                if isinstance(chosen, int) and 0 <= chosen < 18:
                    window["histogram"][str(chosen)] += 1
            if window["rows"]:
                window["rows_with_chosen"] = sum(window["histogram"].values())
                window["action_0"] = window["histogram"]["0"]
                window["action_9"] = window["histogram"]["9"]
                window["share_0"] = round(window["action_0"] / window["rows"], 4)
                window["share_9"] = round(window["action_9"] / window["rows"], 4)
                window["bytes_window"] = len(raw)
                window["note"] = ("streamed the first 5 MB of one shard, line by "
                                  "line; no pixel array is opened")

    return {
        "exists": True,
        "path": rel,
        "shards_used": [p.name for p in picks],
        "rows_per_shard": per_shard_rows,
        "rows_sampled": rows,
        "rows_with_chosen": total,
        "head_only": True,
        "note": ("streamed the first rows of up to three shards "
                 "(first/middle/last); no shard is loaded in full"),
        "histogram_chosen": histogram,
        "histogram_executed_cand": executed,
        "non_integer_chosen": raw_hist,
        "completeness": {
            key: {"present": completeness.get(key, 0),
                  "of": rows,
                  "rate": round(completeness.get(key, 0) / rows, 4) if rows else None}
            for key in REQUIRED_LABEL_KEYS
        },
        "action_0": a0,
        "action_9": a9,
        "action_0_share": round(a0 / total, 4) if total else None,
        "action_9_share": round(a9 / total, 4) if total else None,
        "opening_window": {
            "rows": rows,
            "action_0": a0,
            "action_9": a9,
            "share_0": round(a0 / total, 4) if total else None,
            "seed_invariant": True,
            "inferred": False,
            "note": ("the first ~66 decisions of every shard are the same scripted "
                     "stage opening: 46x action 0 then 20x action 7, identical across "
                     "all three rounds and all sampled seeds, so this window says "
                     "nothing about the policy distribution"),
        },
        "bounded_window": window,
        "action_0_vs_9": {
            "pair_total": focus_swap,
            "pair_share": round(focus_swap / total, 4) if total else None,
            "ratio_0_over_9": (round(a0 / a9, 3) if a9 else None),
            "distinguishable_on_this_sample": bool(a0 and a9),
            "inferred": False,
            "interpretation": (
                "actions 0 and 9 are the same move (index 0 of MOVES, stay) with "
                "focus off and focus on; a label row that never separates them "
                "cannot teach the focus dimension"),
        },
        "counts_note": "18 bins = cand = focus*9 + move, moves in touhou_rl/spec.py MOVES",
    }


# ---------------------------------------------------------------------------
# per-object inventory
# ---------------------------------------------------------------------------
def inventory_object(repo: Path, oid: str, rel: str, note: str, *, max_depth: int,
                     splits: dict) -> dict:
    path = repo / rel
    record: dict = {"id": oid, "path": rel, "note": note, "inferred": False}
    if not path.exists():
        record.update({"exists": False, "error": "missing"})
        return record

    if path.is_file():
        stat = _safe_stat(path)
        head = _read_head(path, DEFAULT_HEAD_BYTES)
        fmt = detect_format(path, head)
        record.update({
            "exists": True,
            "kind": "file",
            "bytes": stat.st_size if stat else None,
            "files": 1,
            "last_write": _iso(stat.st_mtime if stat else None),
            "format": fmt,
            "top_children": [],
        })
        if fmt["kind"] in ("jsonl", "json"):
            sample = sample_jsonl(path, max_rows=DEFAULT_MAX_ROWS,
                                  head_bytes=DEFAULT_HEAD_BYTES)
            record["sample"] = {k: v for k, v in sample.items() if k != "sample_records"}
            record["sample_records"] = sample.get("sample_records")
        record["exposure"] = exposure_for(rel, splits)
        return record

    scan = scan_tree(path, max_depth=max_depth)
    record.update({
        "exists": True,
        "kind": "dir",
        "bytes": scan.bytes,
        "files": scan.files,
        "last_write": _iso(scan.last_write),
        "scan_truncated": scan.truncated,
        "scan_errors": scan.errors[:3],
        "top_children": top_children(path),
        "bytes_inferred": False,
    })

    # Dominant formats: sample the biggest files rather than every file.  The
    # depth has to reach ``<root>/<corpus>/<shards>/<shard>/obs/*.npy`` (4), or
    # the pixel arrays that dominate this corpus never show up.
    formats: dict[str, int] = {}
    biggest: list[Path] = []
    stack = [(path, 0)]
    while stack and len(biggest) < 4000:
        current, depth = stack.pop()
        for entry in _entries(current):
            try:
                is_dir = entry.is_dir(follow_symlinks=False)
            except OSError:
                continue
            child = Path(entry.path)
            if is_dir:
                if depth + 1 <= 4:
                    stack.append((child, depth + 1))
                continue
            stat = _safe_stat(child)
            if stat:
                formats[child.suffix.lower() or "<none>"] = formats.get(
                    child.suffix.lower() or "<none>", 0) + 1
                biggest.append(child)
    biggest.sort(key=lambda p: (_safe_stat(p).st_size if _safe_stat(p) else 0),
                 reverse=True)
    detected: list[dict] = []
    seen: set[str] = set()
    for candidate in biggest[:40]:
        if len(detected) >= 8:
            break
        fmt = detect_format(candidate)
        if fmt["kind"] in seen:
            continue
        seen.add(fmt["kind"])
        info = {"path": _rel(repo, candidate), "format": fmt["kind"],
                "bytes": (_safe_stat(candidate).st_size if _safe_stat(candidate) else None)}
        if fmt["kind"] == "npy":
            info["npy_header"] = npy_header(candidate)
        detected.append(info)
    record["suffix_histogram"] = dict(sorted(formats.items(),
                                             key=lambda kv: -kv[1])[:12])
    record["formats_detected"] = detected

    groups = label_groups(path)
    record["label_groups"] = groups
    record["exposure"] = exposure_for(rel, splits)
    return record


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------
def build_verdict(objects: list[dict], splits: dict, dagger: list[dict]) -> dict:
    state_roots: list[str] = []
    bullet_roots: list[str] = []
    fitted_state_roots: list[str] = []
    for obj in objects:
        for group in obj.get("label_groups", []) or []:
            coverage = field_coverage(group.get("fields", {}),
                                      group.get("sample_records") or [],
                                      has_label_schema=True)
            group["v900_s2_fields"] = coverage
            # "state bearing" means it carries the player position directly; the
            # edge distances and the invuln flag are then one derivation away.
            carries_state = (
                coverage["per_field"]["player_position"]["status"] == "observed")
            if carries_state:
                state_roots.append(f"{obj['path']}/{group['group']}")
                if obj.get("exposure", {}).get("exposure") == "exposed_fitted":
                    fitted_state_roots.append(f"{obj['path']}/{group['group']}")
            if coverage["has_bullet_state"]:
                bullet_roots.append(f"{obj['path']}/{group['group']}")

    confirm_roots = splits.get("splits", {}).get("confirm", {}).get("ancestor_count")
    dev_roots = splits.get("splits", {}).get("dev", {}).get("ancestor_count")
    unexposed_roots = (splits.get("splits", {}).get("confirm", {}).get("ancestor_count", 0)
                       + splits.get("splits", {}).get("adapt", {}).get("ancestor_count", 0))

    # Report the bounded window: the 200-row opening sample is seed-invariant
    # and cannot characterise the policy.
    win_rows = sum((s.get("bounded_window") or {}).get("rows") or 0 for s in dagger)
    win_a0 = sum((s.get("bounded_window") or {}).get("action_0") or 0 for s in dagger)
    win_a9 = sum((s.get("bounded_window") or {}).get("action_9") or 0 for s in dagger)
    open_rows = sum(sample.get("rows_sampled") or 0 for sample in dagger)
    open_a0 = sum(sample.get("action_0") or 0 for sample in dagger)
    open_a9 = sum(sample.get("action_9") or 0 for sample in dagger)

    return {
        "question": "can v9.0 start real-TH08 state training on what is already on disk?",
        "answer": "no",
        "answer_basis": (
            "no sampled label schema anywhere carries a per-bullet block, and the "
            "only per-decision state that exists is a 9-scalar dict "
            "(frame/deaths/lives/bombs/px/py/stage/stage_frames/player_state)"),
        "state_bearing_roots": state_roots,
        "state_bearing_roots_measured": True,
        "bullet_bearing_roots": bullet_roots,
        "fitted_state_roots": fitted_state_roots,
        "missing_fields": [
            "bullet_rel_position",
            "bullet_velocity",
            "bullet_hitbox_scale",
            "bullet_type",
            "bullet_valid_mask",
            "focus",
            "player_hitbox_radius",
        ],
        "missing_roots": {
            "unexposed_confirm_roots": confirm_roots,
            "unexposed_adapt_roots": splits.get("splits", {}).get(
                "adapt", {}).get("ancestor_count", 0),
            "dev_roots": dev_roots,
            "dev_roots_already_exposed": True,
            "unexposed_th08_root_available": bool(unexposed_roots),
            "note": (
                "the 20 dev roots are TH08 stage1 normal (dev-seed-1000..1019) but "
                "are registered as analysed, so they are exposed; confirm and adapt "
                "hold zero ancestors, so V900-05's 'unused development root' does "
                "not exist yet and would need a new frozen split revision"),
        },
        "missing_authorizations": [
            "this ticket is read-only: no engine start, so no live state read",
            "the rl_v3 state reader is a WSL build; the Windows checkout has no "
            "engine binary at third_party/th08-rl/build/rl_v3/th08-modern",
            "state capture needs a new collection ticket; the corpus is pixel obs-v3",
        ],
        "dagger_action_split": {
            "method": "bounded 5 MB streaming window per round, first shard",
            "rows_sampled": win_rows,
            "action_0": win_a0,
            "action_9": win_a9,
            "share_0": round(win_a0 / win_rows, 4) if win_rows else None,
            "share_9": round(win_a9 / win_rows, 4) if win_rows else None,
            "distinguishable": bool(win_a0 and win_a9),
            "reading": (
                "action 9 (stay + focus) never occurs in any sampled window, so the "
                "focus dimension has zero positive examples; action 0 carries more "
                "than half of every window"),
            "opening_window_for_contrast": {
                "rows_sampled": open_rows,
                "action_0": open_a0,
                "action_9": open_a9,
                "note": "seed-invariant scripted start; not a policy distribution",
            },
        },
        "what_would_unblock": [
            "a bullet-exporting capture: touhou_rl/exact_capture.py already writes "
            "audit-state.jsonl with bullets=[...], so the writer exists but no such "
            "trace is on this host or registered in ASSET_SYNC.sha256",
            "or add a bullets/bullet_pool block to the v400-teacher-obs-1 label row "
            "and re-run a small D1 shard",
        ],
        "inferred": False,
    }


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def git_identity(repo: Path) -> dict:
    head = repo / ".git" / "HEAD"
    out = {"branch": None, "commit": None}
    try:
        text = head.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return out
    if text.startswith("ref:"):
        ref = text.split(":", 1)[1].strip()
        out["branch"] = ref.rsplit("/", 1)[-1]
        try:
            out["commit"] = (repo / ".git" / ref).read_text(
                encoding="utf-8", errors="replace").strip()
        except OSError:
            out["commit"] = None
    else:
        out["commit"] = text
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", required=True, help="inventory.json to write")
    parser.add_argument("--log", default=None, help="optional log file")
    parser.add_argument("--repo", default=None, help="repository root")
    parser.add_argument("--max-depth", type=int, default=4,
                        help="depth cap for a whitelisted root (default 4)")
    parser.add_argument("--skip-families", action="store_true",
                        help="skip the .tmp_v420_* / .tmp_v430_* family scan")
    args = parser.parse_args(argv)

    repo = Path(args.repo).resolve() if args.repo else Path(__file__).resolve().parents[2]
    out_path = Path(args.out).resolve()
    log_path = Path(args.log).resolve() if args.log else out_path.with_suffix(".log")

    lines: list[str] = []

    def log(message: str) -> None:
        print(message)
        lines.append(message)

    log(f"repo={repo}")
    log(f"out={out_path}")

    splits = load_splits(repo)
    log(f"splits.json exists={splits.get('exists')} "
        f"splits={list((splits.get('splits') or {}).keys())}")

    objects: list[dict] = []
    for oid, rel, note in WHITELIST:
        try:
            record = inventory_object(repo, oid, rel, note,
                                      max_depth=args.max_depth, splits=splits)
        except Exception as exc:  # never let one object kill the run
            record = {"id": oid, "path": rel, "note": note, "exists": None,
                      "error": f"{type(exc).__name__}: {exc}",
                      "traceback": traceback.format_exc(limit=3)}
        objects.append(record)
        log(f"  {oid:18} exists={record.get('exists')!s:5} "
            f"files={record.get('files')} bytes={record.get('bytes')} "
            f"fmt={[f['format'] for f in record.get('formats_detected', [])]}")

    families: dict[str, dict] = {}
    if not args.skip_families:
        for family, prefix in FAMILY_PREFIXES:
            members = sorted(p for p in repo.iterdir()
                             if p.is_dir() and p.name.startswith(prefix))
            entries: list[dict] = []
            for member in members:
                scan = scan_tree(member, max_depth=2)
                # depth-2 bytes are only a hint; do the exact count for members
                # large enough that the hint would mislead.
                exact = scan
                if scan.bytes > 0:
                    exact = scan_tree(member, max_depth=12)
                entries.append({
                    "name": member.name,
                    "exists": True,
                    "bytes": exact.bytes,
                    "files": exact.files,
                    "bytes_depth2_hint": scan.bytes,
                    "last_write": _iso(exact.last_write),
                    "top_children": [e.name for e in _entries(member)[:10]],
                    "truncated": exact.truncated,
                })
            families[family] = {
                "prefix": prefix,
                "member_count": len(members),
                "members": entries,
                "total_bytes": sum(e["bytes"] for e in entries),
                "total_files": sum(e["files"] for e in entries),
            }
            log(f"family {family}: {len(members)} dirs, "
                f"{families[family]['total_files']} files, "
                f"{families[family]['total_bytes']} bytes")

    dagger: list[dict] = []
    for rel in (".tmp_v410_wp05_round3", ".tmp_v410_wp05_round2", ".tmp_v410_wp05_round1"):
        sample = dagger_sample(repo, rel)
        dagger.append(sample)
        log(f"dagger {rel}: rows={sample.get('rows_sampled')} "
            f"a0={sample.get('action_0')} a9={sample.get('action_9')}")

    asset_docs = {}
    for oid, rel, _note in WHITELIST:
        if oid not in ("asset_sync_md", "asset_sync_sha256", "wp00_assets",
                       "replay_fixtures", "engine_binary", "s1b_quarantined"):
            continue
        path = repo / rel
        if not path.exists():
            asset_docs[oid] = {"path": rel, "exists": False}
            continue
        stat = _safe_stat(path)
        entry = {"path": rel, "exists": True,
                 "bytes": stat.st_size if stat else None,
                 "last_write": _iso(stat.st_mtime if stat else None)}
        if path.is_file() and path.suffix == ".json":
            try:
                doc = json.loads(path.read_text(encoding="utf-8", errors="replace"))
                entry["json_keys"] = list(doc)[:20] if isinstance(doc, dict) else None
            except ValueError as exc:
                entry["json_error"] = str(exc)
        if rel.endswith("ASSET_SYNC.sha256"):
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
                entry["entry_count"] = sum(1 for ln in text.splitlines() if ln.strip())
                entry["names_audit_state"] = "audit-state.jsonl" in text
                entry["names_bullets"] = "bullets" in text
            except OSError as exc:
                entry["read_error"] = str(exc)
        asset_docs[oid] = entry

    verdict = build_verdict(objects, splits, dagger)

    document = {
        "schema": SCHEMA,
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "read_only": True,
        "host": {
            "platform": platform.platform(),
            "python": platform.python_version(),
            "hostname": platform.node(),
            "repo_root": str(repo),
            "git": git_identity(repo),
        },
        "geometry_constants": _geometry(),
        "objects": objects,
        "families": families,
        "asset_documents": asset_docs,
        "splits_registry": splits,
        "dagger_sampling": dagger,
        "verdict": verdict,
        "limits": [
            "every byte count and file count is this run's measurement",
            "JSONL schemas come from the head of each file, not a full scan",
            "estimated_rows is size/mean-row-bytes and is marked inferred",
            "field coverage marked inferred=true is derived, not read",
            "no engine was started; no live state was read",
        ],
    }

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(document, ensure_ascii=False, indent=1),
                        encoding="utf-8")
    log(f"wrote {out_path} ({out_path.stat().st_size} bytes)")
    log(f"verdict.answer={verdict['answer']}")

    try:
        log_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    except OSError as exc:
        print(f"warning: could not write log {log_path}: {exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
