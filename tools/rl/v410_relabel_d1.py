#!/usr/bin/env python3
"""v4.1.0 WP03.1a — re-label the surviving D1 work labels against the stored obs.

Why this tool exists
--------------------
D1 (``.tmp_v400_d1/d1/shards``) kept the observation planes of 142 shards but
only 15 of them still have the *work* JSONL
(``.tmp_v400_d1/work/<shard>/labels.jsonl``) that carries the per-plan
``verified`` detail (``died`` / ``max_position_error`` / ``frames_advanced`` /
``trajectory_matches`` / ``events`` / ``end_xy``).  The D1 shard
``labels.jsonl`` next to the obs is the *old* ``v400-teacher-obs-1`` schema: it
keeps ``verified_mask`` / ``verified_count`` only, so it cannot be re-labelled
under the WP02.4 calibrated rule by itself.  The work JSONL is therefore the
only surviving copy of the verified detail for those observations.

This tool pairs the two per shard, verifies that the pairing is real, converts
every decision row with
:func:`touhou_rl.v410.teacher_calibration.convert_teacher_row_calibrated` and
writes the labels next to nothing but themselves: **no obs file is copied, no
game is launched, nothing is trained, no new data is collected.**

Alignment
---------
The pairing is *verified*, never positional-only:

* the shard obs length must equal the shard ``labels.jsonl`` row count and the
  ``shard.json`` ``decision_count`` (fail-closed otherwise);
* work decision rows must be contiguous from 0 — a duplicated or missing
  decision in the middle is an error, not a shift;
* for every decision ``i``: work ``decision == i``, shard ``decision == i``,
  shard ``hash_pre`` == work ``hash_pre["hash"]`` and shard ``decision_frame``
  == work ``hash_pre["frames"]``;
* a work run that wrote the stage-transition decision *after* the last stored
  observation keeps one trailing row.  Those rows can only be trimmed, never
  paired: each trailing row must advance beyond the last observation frame, and
  the count/reason is recorded per shard (``trimmed_decisions``).

Frame semantics (the one thing that looks like a mismatch and is not)
--------------------------------------------------------------------
``work_row["frame"]`` is the frame *after* the decision's step
(``4 * (i + 1)``), the shard row's ``frame`` / ``decision_frame`` is the frame
*before* it (``4 * i``), and ``obs`` row ``i`` is the pre-commit observation of
decision ``i``.  The pair is keyed on ``hash_pre`` (recorded at the pre-commit
frame), which is why ``frame`` is deliberately not the alignment key.

Outputs
-------
``<out>/<shard>/labels_v410.jsonl``
    one calibrated label row per *aligned* decision, with the converter's
    ``query_status`` / ``survival_status`` / ``verified`` detail plus an ``obs``
    block (shard, row, ``decision_frame``, plane paths) — labels only, no obs.
``relabel_manifest.json``
    schema ``v410-relabel-manifest/1``: one entry per shard (inputs, obs
    relative paths + sha256, label sha256, decisions, stage/seed, alignment and
    trim, alive/dead/unknown, model_mismatch, horizon_missing) plus totals and
    the two partial-scope verdicts.
``s1_partial_audit.json``
    schema ``v410-s1-partial-audit/1``: the stage-0 shards only, against the
    D410-S1 thresholds (50,000 decisions / 20 seeds) and the D410-MULTI targets
    (2,000,000 frames / 150,000 per stage / 8 stages), reported honestly as
    ``shortfall``.

Fail-closed rules
-----------------
* a shard directory with work labels but no obs / shard labels raises
  ``RelabelInputError``; a shard directory without work labels is simply not
  part of the slice (127 of 142);
* a bad JSON line raises (blank lines are skipped and counted) — a holed corpus
  never becomes a clean one;
* obs sha256 / shape recorded in ``shard.json`` are verified against the files
  on disk; a mismatch refuses the shard instead of relabelling changed pixels;
* ``aligned decisions + trimmed decisions`` must equal the work report's
  ``decisions``, and the shard obs length must equal the shard decisions.

Nothing here claims D410-S1 or D410-MULTI: the slice is 15 shards of one
difficulty over two stages, with no new observations.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v410 import __version__ as PACKAGE_VERSION  # noqa: E402
from touhou_rl.v410 import teacher_calibration as tc  # noqa: E402

#: Schema tag of the relabel manifest this tool writes.
MANIFEST_SCHEMA = "v410-relabel-manifest/1"
#: Schema tag of the S1 partial audit this tool writes.
S1_AUDIT_SCHEMA = "v410-s1-partial-audit/1"
#: Schema tag of the label rows on disk (the WP02.4 calibrated row schema).
LABEL_SCHEMA = tc.CALIBRATED_LABEL_SCHEMA

#: Observation planes of one D1 shard, in the order they are recorded.
OBS_PLANES: tuple[str, ...] = ("play96x112", "hud", "act_hist")
#: The only plane that must exist for a shard to be re-labelled.
REQUIRED_PLANES: tuple[str, ...] = ("play96x112",)
#: Per-shard label file written under ``--out``.
LABEL_FILE_NAME = "labels_v410.jsonl"

#: D410-S1 thresholds (``touhou_rl.v410.dataset_plan``).
S1_MIN_DECISIONS = 50_000
S1_MIN_SEEDS = 20
#: The seeds the D410-S1 plan asks for; the D1 shards use their own 1..8.
S1_PLAN_SEEDS: tuple[int, ...] = tuple(range(1000, 1020))
#: D410-MULTI targets (``touhou_rl.v410.dataset_plan``).
MULTI_TARGET_FRAMES = 2_000_000
MULTI_MIN_FRAMES_PER_STAGE = 150_000
MULTI_TARGET_STAGES = 8

EXIT_OK = 0
EXIT_INPUT_MISSING = 2
EXIT_RELABEL_FAILED = 3


class RelabelError(RuntimeError):
    """A shard cannot be re-labelled without guessing."""


class RelabelInputError(RelabelError):
    """An input file is missing, unreadable or changed."""


class RelabelAlignmentError(RelabelError):
    """The work labels and the shard observations cannot be paired."""


# ---------------------------------------------------------------------------
# small IO helpers
# ---------------------------------------------------------------------------


def relpath(path: str | Path, base: Path = REPO_ROOT) -> str:
    """``path`` relative to ``base`` (posix) when possible, else absolute posix."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(Path(base).resolve()).as_posix()
    except ValueError:
        return resolved.as_posix()


def sha256_file(path: str | Path, chunk_size: int = 1 << 20) -> str:
    """sha256 of the file bytes (the same bytes ``shard.json`` recorded)."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_jsonl(path: str | Path) -> tuple[list[dict[str, Any]], int]:
    """Parse a JSONL file.  Blank lines are skipped and counted, bad JSON raises."""
    rows: list[dict[str, Any]] = []
    blank = 0
    with open(path, encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            text = line.strip()
            if not text:
                blank += 1
                continue
            try:
                row = json.loads(text)
            except json.JSONDecodeError as exc:
                raise RelabelError(f"{path}: line {line_number}: bad JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise RelabelError(
                    f"{path}: line {line_number}: expected a JSON object, "
                    f"got {type(row).__name__}"
                )
            rows.append(row)
    return rows, blank


def count_jsonl_lines(path: str | Path) -> int:
    """Non-blank line count, without parsing (used by :func:`discover_shards`)."""
    count = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                count += 1
    return count


def npy_meta(path: str | Path) -> dict[str, Any]:
    """Shape/dtype/bytes of an ``.npy`` file, header only (mmap, no read)."""
    array = np.load(path, mmap_mode="r")
    return {
        "shape": [int(value) for value in array.shape],
        "dtype": str(array.dtype),
        "bytes": Path(path).stat().st_size,
    }


def write_json(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write ``payload`` as indented UTF-8 JSON, creating parent directories."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, ensure_ascii=False) + "\n"
    target.write_text(text, encoding="utf-8")
    return target


def _utc_now() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def _require_int(value: Any, name: str, *, minimum: int = 0) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RelabelError(f"{name}: expected int, got {type(value).__name__} ({value!r})")
    if value < minimum:
        raise RelabelError(f"{name}: expected int >= {minimum}, got {value}")
    return value


def _work_hash_pre(row: Mapping[str, Any]) -> tuple[str | None, int | None]:
    """``(sha, frame)`` of a work decision row's ``hash_pre``.

    The work rows store ``{"hash": str, "frames": int}``; a bare string is
    accepted with ``frame=None`` but then the frame check cannot run.
    """
    value = row.get("hash_pre")
    if isinstance(value, Mapping):
        sha = value.get("hash")
        frames = value.get("frames")
    elif isinstance(value, str):
        sha, frames = value, None
    else:
        return None, None
    if sha is not None and not isinstance(sha, str):
        raise RelabelAlignmentError(f"hash_pre.hash: expected str, got {type(sha).__name__}")
    if frames is not None:
        _require_int(frames, "hash_pre.frames")
    return sha, frames


def _hash_pre_sha(row: Mapping[str, Any]) -> str | None:
    value = row.get("hash_pre")
    if isinstance(value, Mapping):
        value = value.get("hash")
    return value if isinstance(value, str) and value else None


def _shard_decision_frame(row: Mapping[str, Any]) -> int:
    """The pre-commit frame of a shard label row (``decision_frame`` else ``frame``)."""
    for key in ("decision_frame", "frame"):
        value = row.get(key)
        if value is not None:
            return _require_int(value, f"shard row {key}")
    raise RelabelAlignmentError(
        f"shard row decision={row.get('decision')}: no decision_frame/frame to align on"
    )


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def discover_shards(
    d1_root: str | Path,
    work_root: str | Path,
) -> list[dict[str, Any]]:
    """Shards that have **both** stored observations and work-level labels.

    Returns one JSON-ready dict per shard: ``shard``, paths, work label line
    count, obs shape(s), ``obs_length`` and ``shard_decisions``.  A shard
    directory without work labels is not part of the slice and is skipped; a
    shard with work labels but missing obs / shard labels raises
    :class:`RelabelInputError` (a hole is never silent).
    """
    d1 = Path(d1_root)
    work = Path(work_root)
    shards_dir = d1 / "shards"
    if not shards_dir.is_dir():
        raise RelabelInputError(f"d1_root has no shards/ directory: {shards_dir}")
    if not work.is_dir():
        raise RelabelInputError(f"work_root is not a directory: {work}")

    found: list[dict[str, Any]] = []
    for shard_dir in sorted((item for item in shards_dir.iterdir() if item.is_dir()),
                            key=lambda item: item.name):
        name = shard_dir.name
        work_labels = work / name / "labels.jsonl"
        if not work_labels.is_file():
            continue  # 127 of 142 D1 shards have no work copy: expected
        shard_labels = shard_dir / "labels.jsonl"
        if not shard_labels.is_file():
            raise RelabelInputError(
                f"{name}: work labels exist but the shard labels.jsonl is missing "
                f"({shard_labels})"
            )
        obs: dict[str, dict[str, Any]] = {}
        for plane in OBS_PLANES:
            path = shard_dir / "obs" / f"{plane}.npy"
            if not path.is_file():
                if plane in REQUIRED_PLANES:
                    raise RelabelInputError(
                        f"{name}: work labels exist but the required observation "
                        f"plane is missing ({path})"
                    )
                continue
            obs[plane] = {"path": f"obs/{plane}.npy", "file": relpath(path), **npy_meta(path)}
        play = obs[REQUIRED_PLANES[0]]
        if len(play["shape"]) != 4 or list(play["shape"][1:]) != [4, 112, 96]:
            raise RelabelInputError(
                f"{name}: obs/play96x112.npy shape {play['shape']} is not "
                f"(rows, 4, 112, 96)"
            )
        obs_length = int(play["shape"][0])
        shard_decisions = count_jsonl_lines(shard_labels)
        found.append(
            {
                "shard": name,
                "shard_dir": str(shard_dir),
                "work_dir": str(work / name),
                "work_labels": str(work_labels),
                "shard_labels": str(shard_labels),
                "shard_json": str(shard_dir / "shard.json")
                if (shard_dir / "shard.json").is_file()
                else None,
                "obs_dir": str(shard_dir / "obs"),
                "obs": obs,
                "obs_shape": play["shape"],
                "obs_length": obs_length,
                "work_label_rows": count_jsonl_lines(work_labels),
                "shard_decisions": shard_decisions,
                "obs_matches_shard_decisions": obs_length == shard_decisions,
            }
        )
    return found


# ---------------------------------------------------------------------------
# alignment
# ---------------------------------------------------------------------------


def align_labels(
    work_rows: Sequence[Mapping[str, Any]],
    shard_meta: Mapping[str, Any],
    obs_length: int,
) -> dict[str, Any]:
    """Pair work decision rows with shard decision rows, or fail closed.

    ``work_rows`` are the parsed rows of ``work/<shard>/labels.jsonl`` (one
    ``report`` row first, then one ``decision`` row per decision).
    ``shard_meta`` must carry ``rows`` — the parsed shard ``labels.jsonl`` rows
    — and may repeat the shard decision count as ``decisions``.

    ``obs_length`` is the number of stored observation rows (the first
    dimension of ``obs/play96x112.npy``); it must equal the shard decision
    count, otherwise some observation row would have no label (or the reverse).

    Trailing work decisions beyond the stored observations are trimmed — that
    is the stage-transition row D1 did not record pixels for — and reported as
    ``trimmed_decisions`` with the reason.  Missing/duplicated decisions in the
    middle, a hash or frame mismatch, or a shorter work file raise
    :class:`RelabelAlignmentError`.
    """
    if not isinstance(shard_meta, Mapping):
        raise RelabelAlignmentError(f"shard_meta: expected a mapping, got {type(shard_meta).__name__}")
    rows = shard_meta.get("rows")
    if rows is None:
        raise RelabelAlignmentError("shard_meta.rows is required: alignment verifies every decision")
    rows = list(rows)
    declared = shard_meta.get("decisions")
    if declared is not None and _require_int(declared, "shard_meta.decisions") != len(rows):
        raise RelabelAlignmentError(
            f"shard_meta.decisions {declared} != {len(rows)} shard label row(s)"
        )
    shard_decisions = len(rows)
    obs_length = _require_int(obs_length, "obs_length")
    if obs_length != shard_decisions:
        raise RelabelAlignmentError(
            f"obs length {obs_length} != shard decisions {shard_decisions}: refusing to "
            "pair observations with a different number of labels"
        )

    report: Mapping[str, Any] | None = None
    decisions: list[tuple[int, Mapping[str, Any]]] = []
    for index, row in enumerate(work_rows):
        if not isinstance(row, Mapping):
            raise RelabelAlignmentError(f"work row {index + 1}: expected a mapping")
        kind = row.get("kind")
        if kind == "report":
            if report is not None:
                raise RelabelAlignmentError("work labels: more than one report row")
            if index != 0:
                raise RelabelAlignmentError(
                    f"work labels: the report row must be first, found at line {index + 1}"
                )
            report = row
        elif kind == "decision":
            decisions.append((index, row))
        else:
            raise RelabelAlignmentError(
                f"work labels line {index + 1}: kind={kind!r}; expected 'report' or 'decision'"
            )
    if report is None:
        raise RelabelAlignmentError("work labels: no report row; the run stage/seed cannot be read")
    if not decisions:
        raise RelabelAlignmentError("work labels: no decision rows")

    for position, (line, row) in enumerate(decisions):
        decision = _require_int(row.get("decision"), f"work line {line + 1}.decision")
        if decision != position:
            raise RelabelAlignmentError(
                f"work decision {decision} at position {position} (line {line + 1}): "
                "decisions must be contiguous from 0 — a missing or duplicated row "
                "cannot be aligned"
            )
    if len(decisions) < shard_decisions:
        raise RelabelAlignmentError(
            f"work labels have {len(decisions)} decision(s) but the shard stores "
            f"{shard_decisions} observation row(s): "
            f"{shard_decisions - len(decisions)} observation(s) would have no label"
        )

    pairs: list[dict[str, Any]] = []
    for index in range(shard_decisions):
        line, work_row = decisions[index]
        shard_row = rows[index]
        shard_decision = _require_int(
            shard_row.get("decision"), f"shard row {index}.decision"
        )
        if shard_decision != index:
            raise RelabelAlignmentError(
                f"shard row {index}: decision={shard_decision}; shard decisions must be "
                "contiguous from 0"
            )
        shard_sha = _hash_pre_sha(shard_row)
        if shard_sha is None:
            raise RelabelAlignmentError(
                f"shard decision {index}: hash_pre missing; alignment cannot be verified"
            )
        work_sha, work_frames = _work_hash_pre(work_row)
        if work_sha is None:
            raise RelabelAlignmentError(
                f"work decision {index}: hash_pre missing; alignment cannot be verified"
            )
        if shard_sha != work_sha:
            raise RelabelAlignmentError(
                f"decision {index}: hash_pre mismatch: shard {shard_sha} != work {work_sha}"
            )
        decision_frame = _shard_decision_frame(shard_row)
        if work_frames is not None and decision_frame != work_frames:
            raise RelabelAlignmentError(
                f"decision {index}: decision_frame mismatch: shard {decision_frame} "
                f"!= work hash_pre.frames {work_frames}"
            )
        pairs.append(
            {
                "index": index,
                "decision": index,
                "decision_frame": decision_frame,
                "work_line": line + 1,
                "work_row": work_row,
                "shard_row": shard_row,
            }
        )

    last_frame = pairs[-1]["decision_frame"]
    transitions = {
        item.get("decision")
        for item in (report.get("stage_transitions") or [])
        if isinstance(item, Mapping)
    }
    trimmed: list[dict[str, Any]] = []
    for line, work_row in decisions[shard_decisions:]:
        decision = _require_int(work_row.get("decision"), f"work line {line + 1}.decision")
        _, work_frames = _work_hash_pre(work_row)
        if work_frames is None:
            raise RelabelAlignmentError(
                f"trailing work decision {decision}: hash_pre.frames missing; it cannot be "
                "shown to lie beyond the last observed frame"
            )
        if work_frames <= last_frame:
            raise RelabelAlignmentError(
                f"trailing work decision {decision} (frame {work_frames}) does not advance "
                f"beyond the last observation frame {last_frame}"
            )
        reason = "stage_transition_trim" if decision in transitions else "trailing_decision_trim"
        trimmed.append(
            {
                "decision": decision,
                "work_line": line + 1,
                "frame": work_row.get("frame"),
                "decision_frame": work_frames,
                "reason": reason,
            }
        )

    trim_reasons = sorted({item["reason"] for item in trimmed})
    return {
        "pairs": pairs,
        "decisions": shard_decisions,
        "work_decisions": len(decisions),
        "shard_decisions": shard_decisions,
        "obs_length": obs_length,
        "trimmed_decisions": len(trimmed),
        "trimmed": trimmed,
        "trim_reason": (
            "none" if not trimmed
            else trim_reasons[0] if len(trim_reasons) == 1
            else "mixed:" + ",".join(trim_reasons)
        ),
        "report": report,
        "alignment_keys": ["decision", "hash_pre", "decision_frame"],
    }


# ---------------------------------------------------------------------------
# per-shard relabel
# ---------------------------------------------------------------------------


def _empty_counts() -> dict[str, int]:
    return {
        "decisions": 0,
        "verified_plans_total": 0,
        "alive": 0,
        "dead": 0,
        "unknown": 0,
        "model_mismatch": 0,
        "incomplete": 0,
        "horizon_missing": 0,
        "moving_alive": 0,
        "idle_alive": 0,
        "died_true_plans": 0,
        "died_false_plans": 0,
        "model_match_true": 0,
        "model_match_false": 0,
        "model_match_missing": 0,
        "conservative_alive": 0,
        "conservative_dead": 0,
        "conservative_unknown": 0,
        "decision_alive": 0,
        "decision_dead": 0,
        "decision_unknown": 0,
        "query_verified": 0,
        "query_unknown": 0,
        "decisions_with_verified_query": 0,
    }


def accumulate(counts: dict[str, int], label: Mapping[str, Any]) -> None:
    """Count one calibrated label row (per plan *and* per decision)."""
    counts["decisions"] += 1
    if label.get("horizon_missing"):
        counts["horizon_missing"] += 1
    statuses = list(label.get("survival_status") or [])
    plans = list(label.get("verified") or [])
    if len(statuses) != len(plans):
        raise RelabelError(
            f"decision {label.get('decision')}: {len(plans)} plan(s) but "
            f"{len(statuses)} survival verdict(s)"
        )
    query = list(label.get("query_status") or [])
    if not query:
        raise RelabelError(f"decision {label.get('decision')}: empty query_status")
    counts["query_verified"] += query.count("verified")
    counts["query_unknown"] += query.count("unknown")
    if "verified" in query:
        counts["decisions_with_verified_query"] += 1
    counts["verified_plans_total"] += len(plans)

    for index, (plan, status) in enumerate(zip(plans, statuses)):
        died = plan.get("died")
        if died is True:
            counts["died_true_plans"] += 1
        elif died is False:
            counts["died_false_plans"] += 1
        else:
            raise RelabelError(
                f"decision {label.get('decision')} verified[{index}].died: expected bool, "
                f"got {died!r}"
            )
        if status == "verified_alive":
            counts["alive"] += 1
            if int(plan.get("first_action") or 0) == 0:
                counts["idle_alive"] += 1
            else:
                counts["moving_alive"] += 1
        elif status == "verified_dead":
            counts["dead"] += 1
        elif status == "unknown":
            counts["unknown"] += 1
            reason = plan.get("survival_reason")
            if reason == tc.REASON_MODEL_MISMATCH:
                counts["model_mismatch"] += 1
            elif reason == tc.REASON_INCOMPLETE:
                counts["incomplete"] += 1
            else:
                raise RelabelError(
                    f"decision {label.get('decision')} verified[{index}].survival_reason: "
                    f"an unknown plan must be {tc.REASON_MODEL_MISMATCH!r} or "
                    f"{tc.REASON_INCOMPLETE!r}, got {reason!r}"
                )
        else:
            raise RelabelError(
                f"decision {label.get('decision')} verified[{index}].survival_status: "
                f"{status!r} is not one of {tc.SURVIVAL_STATUSES}"
            )
        match = plan.get("model_match")
        if match is True:
            counts["model_match_true"] += 1
        elif match is False:
            counts["model_match_false"] += 1
        elif match is None:
            counts["model_match_missing"] += 1
        else:
            raise RelabelError(
                f"decision {label.get('decision')} verified[{index}].model_match: "
                f"expected bool or null, got {match!r}"
            )

    conservative = list(label.get("conservative_survival_status") or [])
    for status in conservative:
        if status == "verified_alive":
            counts["conservative_alive"] += 1
        elif status == "verified_dead":
            counts["conservative_dead"] += 1
        elif status == "unknown":
            counts["conservative_unknown"] += 1
        else:
            raise RelabelError(f"conservative_survival_status: {status!r} is not a v410 status")

    if "verified_dead" in statuses:
        counts["decision_dead"] += 1
    elif "verified_alive" in statuses:
        counts["decision_alive"] += 1
    else:
        counts["decision_unknown"] += 1


def _obs_block(
    shard: str,
    row: int,
    decision_frame: int,
    planes: Sequence[str],
) -> dict[str, Any]:
    """The per-row observation pointer (paths are relative to the shard dir)."""
    return {
        "shard": shard,
        "row": row,
        "decision_frame": decision_frame,
        "observation_time": "decision_time_before_commit",
        "planes": {plane: f"obs/{plane}.npy" for plane in planes},
    }


def relabel_shard(
    shard: Mapping[str, Any],
    *,
    tolerance: float | None = None,
    out_dir: str | Path | None = None,
    write_labels: bool = True,
    obs_sha256: bool = True,
) -> dict[str, Any]:
    """Re-label one discovered shard and return its manifest entry.

    The observations are read for metadata/hashes only: nothing is copied and
    no ``.npy`` is written.  ``write_labels`` writes
    ``<out_dir>/<shard>/labels_v410.jsonl`` (labels only).
    """
    name = str(shard["shard"])
    shard_dir = Path(shard["shard_dir"])
    work_dir = Path(shard["work_dir"])

    work_rows, work_blank = read_jsonl(shard["work_labels"])
    shard_rows, shard_blank = read_jsonl(shard["shard_labels"])
    if len(shard_rows) != int(shard["shard_decisions"]):
        raise RelabelInputError(
            f"{name}: shard labels.jsonl has {len(shard_rows)} row(s) but discovery "
            f"counted {shard['shard_decisions']}"
        )

    shard_json: dict[str, Any] = {}
    if shard.get("shard_json"):
        try:
            shard_json = json.loads(Path(shard["shard_json"]).read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive
            raise RelabelInputError(f"{name}: shard.json is not valid JSON: {exc}") from exc

    integrity: dict[str, Any] = {
        "shard_json": relpath(shard["shard_json"]) if shard.get("shard_json") else None,
        "labels_sha256_matches": None,
        "obs_sha256_matches": {},
        "decision_count_matches": None,
    }
    declared = shard_json.get("decision_count")
    if declared is not None:
        if _require_int(declared, f"{name}.shard.json.decision_count") != len(shard_rows):
            raise RelabelInputError(
                f"{name}: shard.json decision_count {declared} != {len(shard_rows)} "
                "shard label row(s)"
            )
        integrity["decision_count_matches"] = True
    recorded_labels = (shard_json.get("labels") or {}).get("sha256")
    if recorded_labels is not None:
        actual_labels = sha256_file(shard["shard_labels"])
        if actual_labels != recorded_labels:
            raise RelabelInputError(
                f"{name}: shard labels.jsonl sha256 {actual_labels} != shard.json "
                f"{recorded_labels}: refusing to align against changed labels"
            )
        integrity["labels_sha256_matches"] = True

    obs_meta: dict[str, dict[str, Any]] = {}
    for plane in shard["obs"]:
        path = shard_dir / "obs" / f"{plane}.npy"
        actual = npy_meta(path)
        recorded = ((shard_json.get("obs") or {}).get(plane) or {})
        entry: dict[str, Any] = {
            "path": f"obs/{plane}.npy",
            "file": relpath(path),
            "shape": actual["shape"],
            "dtype": actual["dtype"],
            "bytes": actual["bytes"],
            "sha256": None,
        }
        if int(actual["shape"][0]) != int(shard["obs_length"]):
            raise RelabelInputError(
                f"{name}: obs/{plane}.npy has {actual['shape'][0]} row(s) but "
                f"play96x112 has {shard['obs_length']}"
            )
        if recorded.get("shape") is not None and [int(v) for v in recorded["shape"]] != actual["shape"]:
            raise RelabelInputError(
                f"{name}: obs/{plane}.npy shape {actual['shape']} != shard.json "
                f"{recorded['shape']}"
            )
        if obs_sha256:
            digest = sha256_file(path)
            entry["sha256"] = digest
            if recorded.get("sha256") is not None:
                matches = digest == recorded["sha256"]
                entry["sha256_matches_shard_json"] = matches
                integrity["obs_sha256_matches"][plane] = matches
                if not matches:
                    raise RelabelInputError(
                        f"{name}: obs/{plane}.npy sha256 {digest} != shard.json "
                        f"{recorded['sha256']}: refusing to relabel changed observations"
                    )
        obs_meta[plane] = entry

    aligned = align_labels(
        work_rows,
        {"decisions": len(shard_rows), "rows": shard_rows},
        int(shard["obs_length"]),
    )
    report = aligned["report"]
    stage = _require_int(report.get("stage"), f"{name}.report.stage")
    seed = _require_int(report.get("seed"), f"{name}.report.seed")
    decision_frames = _require_int(
        report.get("committed_frames_per_decision"),
        f"{name}.report.committed_frames_per_decision",
        minimum=1,
    )
    config = report.get("config") if isinstance(report.get("config"), Mapping) else {}
    if config.get("horizon") is None:
        horizon = tc.DEFAULT_HORIZON
        horizon_source = "teacher_calibration.DEFAULT_HORIZON"
    else:
        horizon = _require_int(config.get("horizon"), f"{name}.report.config.horizon", minimum=1)
        horizon_source = "work_report.config.horizon"
    if tolerance is None:
        try:
            tol = tc.require_model_match_tolerance()
        except tc.TeacherCalibrationError as exc:
            raise RelabelInputError(
                f"{name}: no data-derived MODEL_MATCH_TOLERANCE: {exc}"
            ) from exc
    else:
        tol = float(tolerance)
        if not np.isfinite(tol) or tol <= 0.0:
            raise RelabelInputError(f"tolerance: expected a finite number > 0, got {tolerance!r}")

    declared_decisions = report.get("decisions")
    if declared_decisions is not None:
        declared_int = _require_int(declared_decisions, f"{name}.report.decisions")
        if declared_int != aligned["decisions"] + aligned["trimmed_decisions"]:
            raise RelabelInputError(
                f"{name}: report.decisions {declared_int} != {aligned['decisions']} aligned "
                f"+ {aligned['trimmed_decisions']} trimmed: the shard does not account for "
                "every work decision"
            )

    label_stages = sorted(
        {
            item.get("stage")
            for item in shard_rows
            if isinstance(item.get("stage"), int) and not isinstance(item.get("stage"), bool)
        }
    )

    planes = list(obs_meta)
    counts = _empty_counts()
    rows_out: list[dict[str, Any]] = []
    for pair in aligned["pairs"]:
        try:
            label = tc.convert_teacher_row_calibrated(
                pair["work_row"],
                tolerance=tol,
                decision_frames=decision_frames,
                horizon=horizon,
            )
        except tc.TeacherCalibrationError as exc:
            raise RelabelError(
                f"{name}: decision {pair['decision']} (work line {pair['work_line']}): "
                f"{exc}"
            ) from exc
        if label is None:  # pragma: no cover - a decision row always converts
            raise RelabelError(
                f"{name}: decision {pair['decision']} converted to None; the work row is "
                "not a decision row"
            )
        if label.get("decision") != pair["decision"]:
            raise RelabelError(
                f"{name}: converted decision {label.get('decision')} != aligned decision "
                f"{pair['decision']}"
            )
        label["decision_frame"] = pair["decision_frame"]
        label["obs_row"] = pair["index"]
        label["obs"] = _obs_block(name, pair["index"], pair["decision_frame"], planes)
        label["work_line"] = pair["work_line"]
        rows_out.append(label)
        accumulate(counts, label)

    if counts["decisions"] != aligned["decisions"]:
        raise RelabelError(
            f"{name}: {counts['decisions']} label row(s) for {aligned['decisions']} "
            "aligned decision(s)"
        )

    labels_output: dict[str, Any] = {
        "path": None,
        "sha256": None,
        "rows": len(rows_out),
        "bytes": 0,
        "written": False,
    }
    if write_labels:
        if out_dir is None:
            raise RelabelInputError(
                f"{name}: out_dir is required when write_labels is true"
            )
        target = Path(out_dir) / name / LABEL_FILE_NAME
        target.parent.mkdir(parents=True, exist_ok=True)
        with open(target, "w", encoding="utf-8", newline="\n") as handle:
            for label in rows_out:
                handle.write(
                    json.dumps(label, ensure_ascii=False, separators=(",", ":")) + "\n"
                )
        labels_output = {
            "path": relpath(target),
            "sha256": sha256_file(target),
            "rows": len(rows_out),
            "bytes": target.stat().st_size,
            "written": True,
        }

    report_block = {
        "status": report.get("status"),
        "stop_reason": report.get("stop_reason"),
        "mode": report.get("mode"),
        "decisions": report.get("decisions"),
        "survival_frames": report.get("survival_frames"),
        "frames_committed": report.get("frames_committed"),
        "deaths_observed": report.get("deaths_observed"),
        "stage_clear": report.get("stage_clear"),
        "stages_visited": report.get("stages_visited"),
        "stage_transitions": report.get("stage_transitions"),
    }
    return {
        "shard": name,
        "stage": stage,
        "stage_source": "work_report.stage",
        "shard_label_stage": label_stages,
        "seed": seed,
        "difficulty": report.get("difficulty"),
        "team": report.get("team"),
        "mode": report.get("mode"),
        "stop_reason": report.get("stop_reason"),
        "decisions": aligned["decisions"],
        "work_decisions": aligned["work_decisions"],
        "shard_decisions": aligned["shard_decisions"],
        "work_label_rows": int(shard["work_label_rows"]),
        "work_label_rows_includes_report": True,
        "obs": {
            "dir": relpath(shard_dir / "obs"),
            "rows": int(shard["obs_length"]),
            "shape": [int(value) for value in shard["obs_shape"]],
            "planes": obs_meta,
            "obs_length_matches_shard_decisions": int(shard["obs_length"])
            == aligned["shard_decisions"],
            "copied": False,
        },
        "inputs": {
            "shard_dir": relpath(shard_dir),
            "work_dir": relpath(work_dir),
            "shard_labels": {
                "path": relpath(shard["shard_labels"]),
                "sha256": sha256_file(shard["shard_labels"]),
                "rows": len(shard_rows),
                "blank_lines": shard_blank,
            },
            "work_labels": {
                "path": relpath(shard["work_labels"]),
                "sha256": sha256_file(shard["work_labels"]),
                "rows": len(work_rows),
                "blank_lines": work_blank,
            },
        },
        "integrity": integrity,
        "alignment": {
            "by": aligned["alignment_keys"],
            "verified_pairs": len(aligned["pairs"]),
            "trimmed_decisions": aligned["trimmed_decisions"],
            "trimmed": aligned["trimmed"],
            "trim_reason": aligned["trim_reason"],
        },
        "rule": {
            "tolerance": tol,
            "tolerance_source": "touhou_rl.v410.teacher_calibration.MODEL_MATCH_TOLERANCE"
            if tolerance is None
            else "argument",
            "decision_frames": decision_frames,
            "decision_frames_source": "work_report.committed_frames_per_decision",
            "horizon": horizon,
            "horizon_source": horizon_source,
            "label_schema": LABEL_SCHEMA,
            "survival_statuses": list(tc.SURVIVAL_STATUSES),
        },
        "labels_output": labels_output,
        "counts": counts,
        "alive": counts["alive"],
        "dead": counts["dead"],
        "unknown": counts["unknown"],
        "model_mismatch": counts["model_mismatch"],
        "horizon_missing": counts["horizon_missing"],
        "report": report_block,
    }


# ---------------------------------------------------------------------------
# totals / audits
# ---------------------------------------------------------------------------


def _sum_counts(entries: Sequence[Mapping[str, Any]]) -> dict[str, int]:
    totals = _empty_counts()
    for entry in entries:
        for key, value in (entry.get("counts") or {}).items():
            if key in totals:
                totals[key] += int(value)
    return totals


def _stage_summary(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    stages: dict[str, dict[str, Any]] = {}
    for entry in entries:
        key = str(entry["stage"])
        bucket = stages.setdefault(
            key, {"shards": [], "decisions": 0, "work_decisions": 0, "seeds": []}
        )
        bucket["shards"].append(entry["shard"])
        bucket["decisions"] += int(entry["decisions"])
        bucket["work_decisions"] += int(entry["work_decisions"])
        bucket["seeds"].append(int(entry["seed"]))
    for bucket in stages.values():
        bucket["seeds"] = sorted(set(bucket["seeds"]))
        bucket["shard_count"] = len(bucket["shards"])
    return stages


def _frames_from_decisions(entries: Sequence[Mapping[str, Any]]) -> int:
    return sum(int(entry["decisions"]) * int(entry["rule"]["decision_frames"]) for entry in entries)


def _frames_from_report(entries: Sequence[Mapping[str, Any]]) -> int:
    total = 0
    for entry in entries:
        value = (entry.get("report") or {}).get("survival_frames")
        if isinstance(value, int) and not isinstance(value, bool):
            total += value
    return total


def build_multi_partial(entries: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """D410-MULTI coverage of the processed slice (all stages), honestly short."""
    stages = _stage_summary(entries)
    decisions = sum(int(entry["decisions"]) for entry in entries)
    frames_obs = _frames_from_decisions(entries)
    frames_report = _frames_from_report(entries)
    per_stage: list[dict[str, Any]] = []
    for key in sorted(stages, key=lambda value: int(value)):
        bucket = stages[key]
        decision_frames = int(entries[0]["rule"]["decision_frames"]) if entries else 0
        frames = int(bucket["decisions"]) * decision_frames
        per_stage.append(
            {
                "stage": int(key),
                "shards": bucket["shard_count"],
                "decisions": int(bucket["decisions"]),
                "frames_from_obs_decisions": frames,
                "min_frames": MULTI_MIN_FRAMES_PER_STAGE,
                "shortfall_frames": max(0, MULTI_MIN_FRAMES_PER_STAGE - frames),
            }
        )
    checks = [
        {
            "name": "stages_ge_target",
            "ok": len(stages) >= MULTI_TARGET_STAGES,
            "detail": f"{len(stages)} stage(s) < {MULTI_TARGET_STAGES}",
            "severity": "coverage",
        },
        {
            "name": "total_frames_ge_target",
            "ok": frames_obs >= MULTI_TARGET_FRAMES,
            "detail": f"{frames_obs} < {MULTI_TARGET_FRAMES}",
            "severity": "coverage",
        },
    ]
    for item in per_stage:
        checks.append(
            {
                "name": f"stage_{item['stage']}_frames_ge_min",
                "ok": item["frames_from_obs_decisions"] >= MULTI_MIN_FRAMES_PER_STAGE,
                "detail": (
                    f"{item['frames_from_obs_decisions']} "
                    f"{' >= ' if item['frames_from_obs_decisions'] >= MULTI_MIN_FRAMES_PER_STAGE else ' < '}"
                    f"{MULTI_MIN_FRAMES_PER_STAGE}"
                ),
                "severity": "coverage",
            }
        )
    passed = all(check["ok"] for check in checks)
    return {
        "schema": "v410-multi-partial/1",
        "scope": "D410-MULTI",
        "scope_shards": "all processed shards (stage 0 and stage 1)",
        "passed": passed,
        "status": "passed" if passed else "shortfall",
        "thresholds": {
            "target_frames": MULTI_TARGET_FRAMES,
            "min_frames_per_stage": MULTI_MIN_FRAMES_PER_STAGE,
            "target_stages": MULTI_TARGET_STAGES,
        },
        "metrics": {
            "shards": len(entries),
            "stages_present": len(stages),
            "decisions": decisions,
            "work_decisions": sum(int(entry["work_decisions"]) for entry in entries),
            "frames_from_obs_decisions": frames_obs,
            "frames_from_report_survival": frames_report,
        },
        "per_stage": per_stage,
        "shortfall_frames": max(0, MULTI_TARGET_FRAMES - frames_obs),
        "shortfall_stages": max(0, MULTI_TARGET_STAGES - len(stages)),
        "checks": checks,
        "reasons": [check["detail"] for check in checks if not check["ok"]],
    }


def build_s1_partial_audit(
    entries: Sequence[Mapping[str, Any]],
    *,
    generated_at: str,
    command: Sequence[str],
    manifest_path: str | Path | None,
) -> dict[str, Any]:
    """The stage-0 partial audit against D410-S1 (50,000 decisions / 20 seeds)."""
    stage0 = [entry for entry in entries if int(entry["stage"]) == 0]
    excluded = [
        {"shard": entry["shard"], "stage": entry["stage"]}
        for entry in entries
        if int(entry["stage"]) != 0
    ]
    counts = _sum_counts(stage0)
    decisions = sum(int(entry["decisions"]) for entry in stage0)
    work_decisions = sum(int(entry["work_decisions"]) for entry in stage0)
    trimmed = sum(int(entry["alignment"]["trimmed_decisions"]) for entry in stage0)
    seeds = sorted({int(entry["seed"]) for entry in stage0})
    frames_obs = _frames_from_decisions(stage0)
    frames_report = _frames_from_report(stage0)
    obs_rows_ok = all(
        int(entry["obs"]["rows"]) == int(entry["decisions"]) for entry in stage0
    )
    observations_present = bool(stage0) and obs_rows_ok
    shortfall_decisions = max(0, S1_MIN_DECISIONS - decisions)
    shortfall_seeds = max(0, S1_MIN_SEEDS - len(seeds))
    checks = [
        {
            "name": "decisions_ge_min",
            "ok": decisions >= S1_MIN_DECISIONS,
            "detail": f"{decisions} {'>=' if decisions >= S1_MIN_DECISIONS else '<'} "
            f"{S1_MIN_DECISIONS}",
            "severity": "label",
        },
        {
            "name": "unique_seeds_ge_min",
            "ok": len(seeds) >= S1_MIN_SEEDS,
            "detail": f"{len(seeds)} {'>=' if len(seeds) >= S1_MIN_SEEDS else '<'} "
            f"{S1_MIN_SEEDS}",
            "severity": "label",
        },
        {
            "name": "observations_present",
            "ok": observations_present,
            "detail": (
                f"every aligned decision has an observation row "
                f"({decisions} decision(s), {frames_obs} frame(s) from 4-frame decisions)"
                if observations_present
                else "at least one stage-0 shard has no matching observation row"
            ),
            "severity": "observation",
        },
        {
            "name": "seed_set_matches_s1_plan",
            "ok": set(seeds) == set(S1_PLAN_SEEDS),
            "detail": (
                "seeds are the D1 shard seeds "
                f"{seeds}, not the D410-S1 plan seeds {list(S1_PLAN_SEEDS)}"
            ),
            "severity": "plan",
        },
    ]
    passed = all(check["ok"] for check in checks)
    return {
        "schema": S1_AUDIT_SCHEMA,
        "scope": "D410-S1",
        "generated_at": generated_at,
        "tool": {
            "module": "tools/rl/v410_relabel_d1.py",
            "version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "command": list(command),
        },
        "manifest": relpath(manifest_path) if manifest_path is not None else None,
        "selection": {
            "rule": (
                "stage == 0 as recorded by the work report; the D1 shard "
                "labels.jsonl records stage=0 for every shard (including the "
                "stage-1 runs), so it is recorded but never used to select"
            ),
            "stage0_shards": [entry["shard"] for entry in stage0],
            "stage0_shard_count": len(stage0),
            "excluded_shards": excluded,
        },
        "observations_present": observations_present,
        "observation_planes": [plane for plane in OBS_PLANES],
        "observation_rows": sum(int(entry["obs"]["rows"]) for entry in stage0),
        "decisions": decisions,
        "work_decisions": work_decisions,
        "trimmed_decisions": trimmed,
        "unique_seeds": len(seeds),
        "seeds": seeds,
        "failed_shards": [],
        "alive": counts["alive"],
        "dead": counts["dead"],
        "unknown": counts["unknown"],
        "survival_counts": {
            "verified_alive": counts["alive"],
            "verified_dead": counts["dead"],
            "unknown": counts["unknown"],
        },
        "model_mismatch": counts["model_mismatch"],
        "incomplete": counts["incomplete"],
        "horizon_missing": counts["horizon_missing"],
        "verified_plans_total": counts["verified_plans_total"],
        "frames_from_obs_decisions": frames_obs,
        "frames_from_report_survival": frames_report,
        "against_s1": {
            "schema": "v410-s1-partial-coverage/1",
            "scope": "D410-S1",
            "passed": passed,
            "status": "passed" if passed else "shortfall",
            "thresholds": {
                "min_decisions": S1_MIN_DECISIONS,
                "min_seeds": S1_MIN_SEEDS,
                "min_decisions_per_seed": 1,
                "observations_present_required": True,
                "synthetic_padding_allowed": False,
            },
            "metrics": {
                "shards": len(stage0),
                "decisions": decisions,
                "work_decisions": work_decisions,
                "trimmed_decisions": trimmed,
                "unique_seeds": len(seeds),
                "seeds": seeds,
                "alive": counts["alive"],
                "dead": counts["dead"],
                "unknown": counts["unknown"],
                "observations_present": observations_present,
            },
            "shortfall_decisions": shortfall_decisions,
            "shortfall_seeds": shortfall_seeds,
            "checks": checks,
            "reasons": [check["detail"] for check in checks if not check["ok"]],
            "note": (
                "this is a PARTIAL slice of D410-S1: the decisions exist with real "
                "observations, but the slice is below the 50,000-decision / 20-seed "
                "threshold, so it is reported as shortfall and must never be read as "
                "an S1 pass"
            ),
        },
        "multi_partial": build_multi_partial(entries),
        "not_claimed": _not_claimed(decisions, len(seeds)),
        "limits": _limits_note(entries),
    }


def _not_claimed(decisions: int, seeds: int) -> list[str]:
    return [
        "not a dataset: this is a re-label of existing D1 observations, no obs was "
        "copied, no run was launched, nothing was trained or collected",
        "not D410-S1: the stage-0 slice is "
        f"{decisions} aligned decision(s) over {seeds} seed(s), below 50,000 / 20",
        "not D410-MULTI: the whole 15-shard slice is 2 stages and far below "
        "2,000,000 frames / 150,000 per stage",
        "not a new teacher run: the labels come from the existing work JSONL "
        "verified detail, converted under the WP02.4 calibrated rule",
        "verified_alive is the calibrated model-consistency verdict, not a survival "
        "guarantee; unknown is never a negative sample",
    ]


def _limits_note(entries: Sequence[Mapping[str, Any]]) -> list[str]:
    stages = sorted({int(entry["stage"]) for entry in entries})
    difficulties = sorted(
        {entry["difficulty"] for entry in entries if isinstance(entry["difficulty"], int)}
    )
    return [
        f"only {len(entries)} of the D1 shard directories kept a work labels.jsonl; the "
        "other shards cannot be re-labelled from work-level verified detail",
        "the work JSONL is the only surviving copy of the per-plan verified detail for "
        "these observations: the D1 shard labels.jsonl keeps only verified_mask/count",
        f"the slice covers stage(s) {stages} and difficulty {difficulties}; it is not a "
        "multi-stage or multi-difficulty dataset",
        "trailing stage-transition decisions have no observation row and are trimmed "
        "(recorded per shard, never silently dropped)",
        "the observations were recorded before commit while the work row frame is after "
        "it; alignment is keyed on hash_pre + decision_frame, and every label row carries "
        "its obs row index and decision_frame",
        "D1 shard labels.jsonl records stage=0 for every shard; the work report stage is "
        "what this manifest trusts",
        "obs sha256 values are verified against shard.json where it recorded them",
    ]


# ---------------------------------------------------------------------------
# driver
# ---------------------------------------------------------------------------


def run_relabel(
    *,
    d1_root: str | Path,
    work_root: str | Path,
    out_dir: str | Path,
    manifest_path: str | Path | None,
    s1_audit_path: str | Path | None,
    tolerance: float | None = None,
    write_labels: bool = True,
    obs_sha256: bool = True,
    command: Sequence[str] | None = None,
    log: Any = None,
) -> dict[str, Any]:
    """Discover, relabel and write the manifest / S1 partial audit."""
    d1 = Path(d1_root)
    work = Path(work_root)
    out = Path(out_dir)
    shards = discover_shards(d1, work)
    if not shards:
        raise RelabelInputError(
            f"no shard has both observations and work labels under {d1} / {work}"
        )
    shard_dirs_seen = len([item for item in (d1 / "shards").iterdir() if item.is_dir()])
    entries: list[dict[str, Any]] = []
    for shard in shards:
        if log is not None:
            log(
                f"{shard['shard']}: work rows {shard['work_label_rows']}, "
                f"shard decisions {shard['shard_decisions']}, obs {shard['obs_shape']}"
            )
        entry = relabel_shard(
            shard,
            tolerance=tolerance,
            out_dir=out,
            write_labels=write_labels,
            obs_sha256=obs_sha256,
        )
        entries.append(entry)
        if log is not None:
            log(
                f"  -> decisions {entry['decisions']}, trimmed "
                f"{entry['alignment']['trimmed_decisions']}, alive {entry['alive']}, "
                f"dead {entry['dead']}, unknown {entry['unknown']}"
            )

    generated_at = _utc_now()
    argv = list(command if command is not None else sys.argv)
    totals = _sum_counts(entries)
    stages = _stage_summary(entries)
    multi = build_multi_partial(entries)
    s1_audit = build_s1_partial_audit(
        entries,
        generated_at=generated_at,
        command=argv,
        manifest_path=manifest_path,
    )
    manifest: dict[str, Any] = {
        "schema": MANIFEST_SCHEMA,
        "generated_at": generated_at,
        "tool": {
            "module": "tools/rl/v410_relabel_d1.py",
            "version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "command": argv,
        },
        "inputs": {
            "d1_root": relpath(d1),
            "work_root": relpath(work),
            "out_dir": relpath(out),
            "shards_dir": relpath(d1 / "shards"),
        },
        "source": {
            "shard_dirs_seen": shard_dirs_seen,
            "shards_with_work_labels": len(shards),
            "shards_processed": len(entries),
            "shards_failed": [],
            "shard_dirs_without_work_labels": shard_dirs_seen - len(shards),
        },
        "rule": {
            "converter": "touhou_rl.v410.teacher_calibration.convert_teacher_row_calibrated",
            "label_schema": LABEL_SCHEMA,
            "tolerance": entries[0]["rule"]["tolerance"] if entries else tolerance,
            "tolerance_source": entries[0]["rule"]["tolerance_source"] if entries else None,
            "calibration_rule": tc.MODEL_MATCH_RULE,
            "coverage_target": tc.COVERAGE_TARGET,
            "error_grid": [float(value) for value in tc.ERROR_GRID],
            "error_grid_cap": float(tc.ERROR_GRID_CAP),
            "tolerance_provenance": tc.MODEL_MATCH_TOLERANCE_SOURCE,
            "tolerance_status": tc.MODEL_MATCH_TOLERANCE_STATUS,
            "decision_frames": entries[0]["rule"]["decision_frames"] if entries else None,
            "decision_frames_source": (
                entries[0]["rule"]["decision_frames_source"] if entries else None
            ),
            "horizon": entries[0]["rule"]["horizon"] if entries else None,
            "horizon_source": entries[0]["rule"]["horizon_source"] if entries else None,
        },
        "shards": entries,
        "totals": {
            "shards_processed": len(entries),
            "decisions": totals["decisions"],
            "work_decisions": sum(int(entry["work_decisions"]) for entry in entries),
            "trimmed_decisions": sum(
                int(entry["alignment"]["trimmed_decisions"]) for entry in entries
            ),
            "verified_plans_total": totals["verified_plans_total"],
            "alive": totals["alive"],
            "dead": totals["dead"],
            "unknown": totals["unknown"],
            "model_mismatch": totals["model_mismatch"],
            "incomplete": totals["incomplete"],
            "horizon_missing": totals["horizon_missing"],
            "moving_alive": totals["moving_alive"],
            "idle_alive": totals["idle_alive"],
            "decision_alive": totals["decision_alive"],
            "decision_dead": totals["decision_dead"],
            "decision_unknown": totals["decision_unknown"],
            "conservative_alive": totals["conservative_alive"],
            "conservative_dead": totals["conservative_dead"],
            "conservative_unknown": totals["conservative_unknown"],
            "died_true_plans": totals["died_true_plans"],
            "died_false_plans": totals["died_false_plans"],
            "frames_from_obs_decisions": _frames_from_decisions(entries),
            "frames_from_report_survival": _frames_from_report(entries),
        },
        "stages": stages,
        "s1_partial": {
            "status": s1_audit["against_s1"]["status"],
            "passed": s1_audit["against_s1"]["passed"],
            "decisions": s1_audit["decisions"],
            "unique_seeds": s1_audit["unique_seeds"],
            "shortfall_decisions": s1_audit["against_s1"]["shortfall_decisions"],
            "shortfall_seeds": s1_audit["against_s1"]["shortfall_seeds"],
            "audit": relpath(s1_audit_path) if s1_audit_path is not None else None,
        },
        "multi_partial": multi,
        "not_claimed": _not_claimed(s1_audit["decisions"], s1_audit["unique_seeds"]),
        "limits": _limits_note(entries),
    }
    if manifest_path is not None:
        write_json(manifest_path, manifest)
    if s1_audit_path is not None:
        write_json(s1_audit_path, s1_audit)
    return {"manifest": manifest, "s1_audit": s1_audit}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v410_relabel_d1",
        description=(
            "WP03.1a: re-label the surviving D1 work labels against the stored obs "
            "(no game, no training, no data collection)"
        ),
    )
    parser.add_argument("--d1-root", default=".tmp_v400_d1/d1",
                        help="D1 root containing shards/ (default: .tmp_v400_d1/d1)")
    parser.add_argument("--work-root", default=".tmp_v400_d1/work",
                        help="work labels root (default: .tmp_v400_d1/work)")
    parser.add_argument("--out", default=".tmp_v410_wp03_relabel",
                        help="output directory for labels_v410.jsonl (default: "
                             ".tmp_v410_wp03_relabel)")
    parser.add_argument(
        "--manifest",
        default="Document/Update/Alpha/v4.1.0/evidence/WP03/relabel_manifest.json",
        help="relabel manifest path (default: WP03 evidence)",
    )
    parser.add_argument(
        "--s1-audit",
        default="Document/Update/Alpha/v4.1.0/evidence/WP03/s1_partial_audit.json",
        help="S1 partial audit path (default: WP03 evidence)",
    )
    parser.add_argument("--tolerance", type=float, default=None,
                        help="override the model-match tolerance in px (default: the "
                             "data-derived teacher_calibration.MODEL_MATCH_TOLERANCE)")
    parser.add_argument("--write-labels", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="write <out>/<shard>/labels_v410.jsonl (default: write)")
    parser.add_argument("--obs-sha256", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="hash the obs planes and verify shard.json (default: on)")
    parser.add_argument("--quiet", action="store_true", help="suppress progress lines")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = list(sys.argv if argv is None else ["tools/rl/v410_relabel_d1.py", *argv])

    def log(message: str) -> None:
        print(f"[v410r] {message}", file=sys.stderr, flush=True)

    try:
        result = run_relabel(
            d1_root=args.d1_root,
            work_root=args.work_root,
            out_dir=args.out,
            manifest_path=args.manifest,
            s1_audit_path=args.s1_audit,
            tolerance=args.tolerance,
            write_labels=bool(args.write_labels),
            obs_sha256=bool(args.obs_sha256),
            command=command,
            log=None if args.quiet else log,
        )
    except RelabelInputError as exc:
        print(f"v410_relabel_d1: {exc}", file=sys.stderr)
        return EXIT_INPUT_MISSING
    except (RelabelError, tc.TeacherCalibrationError) as exc:
        print(f"v410_relabel_d1: {exc}", file=sys.stderr)
        return EXIT_RELABEL_FAILED

    manifest = result["manifest"]
    s1 = result["s1_audit"]
    summary = {
        "manifest": str(args.manifest),
        "s1_audit": str(args.s1_audit),
        "shards_processed": manifest["totals"]["shards_processed"],
        "decisions": manifest["totals"]["decisions"],
        "work_decisions": manifest["totals"]["work_decisions"],
        "trimmed_decisions": manifest["totals"]["trimmed_decisions"],
        "alive": manifest["totals"]["alive"],
        "dead": manifest["totals"]["dead"],
        "unknown": manifest["totals"]["unknown"],
        "model_mismatch": manifest["totals"]["model_mismatch"],
        "horizon_missing": manifest["totals"]["horizon_missing"],
        "stage0_decisions": s1["decisions"],
        "stage0_seeds": s1["unique_seeds"],
        "s1_status": s1["against_s1"]["status"],
        "s1_shortfall_decisions": s1["against_s1"]["shortfall_decisions"],
        "s1_shortfall_seeds": s1["against_s1"]["shortfall_seeds"],
        "multi_status": s1["multi_partial"]["status"],
        "multi_frames": s1["multi_partial"]["metrics"]["frames_from_obs_decisions"],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return EXIT_OK


if __name__ == "__main__":
    raise SystemExit(main())
