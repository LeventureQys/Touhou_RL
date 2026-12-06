#!/usr/bin/env python3
"""v4.1.0 WP03.1c — merge the clean-train D410-S1 shards and audit the seed policy.

Why this tool exists
--------------------
WP03.1b's ``s1_full_audit.json`` reported 65,636 decisions over 20 seeds and let
``passed=true`` stand, but the 20 seeds were ``1-8`` (train) **plus** ``1000-1011``
(dev).  The coverage validator it called only counts seeds; it has no notion of
*which* seeds a set may contain, so a train/dev mix passed the threshold check while
failing the protocol (see ``Document/Update/Alpha/v4.1.0/evidence/WP03/S1_REVIEW.md``).

WP03.1c therefore needs a second gate on top of the coverage numbers: an explicit,
fail-closed **seed policy** check over the merged D410-S1 set.  This tool is that gate.
It does not collect anything, launch the game, copy observations or train anything.

What it verifies
----------------
Two calibrated-label manifests are merged — the WP03.1a slice (the 8 pre-existing
train seeds ``1-8``) and the WP03.1c manifest (the 12 newly collected train seeds
``9-20``) — and every shard is re-verified against the bytes on disk:

* ``shard.json`` exists, ``decision_count`` equals the ``labels.jsonl`` row count and
  the manifest's ``decisions``;
* all three obs planes exist with the recorded shape/dtype and the sha256 recorded in
  ``shard.json`` *and* in the relabel manifest; rows == decisions;
* the work labels (``<work-dir>/work/<shard>/labels.jsonl``) are still present, their
  sha256 still matches the relabel manifest, and every decision row still carries the
  ``verified`` detail the calibrated labels were derived from; the work
  ``hash_pre``/``decision_frame`` sequence still equals the shard labels' one;
* the calibrated label file exists with the recorded sha256 and row count;
* the obs-v3 contract (spec version, frozen digest, planes, shapes, dtype) is identical
  on every shard.

What it refuses to accept
-------------------------
Seed policy (the WP03.1b defect):

* the merged set must have exactly 20 distinct seeds;
* every seed must be a **train** seed: ``1 <= seed <= 49999``, not inside the dev block
  ``1000-1099`` and not inside the confirm block ``60000-60199``;
* the merged set must be exactly the S1C plan seeds ``1..20``, with the existing
  manifest contributing ``1-8`` and the new manifest contributing ``9-20``;
* a dev or confirm seed anywhere in the selected shards fails the audit, and dev seeds
  found in the *inputs* are recorded (they must never be selected).

Coverage (unchanged D410-S1 thresholds): >= 50,000 decisions, >= 20 seeds, observations
present and rows aligned, no duplicate ``(seed, stage, decision)`` key, no synthetic
padding.

``passed`` is true only when the coverage verdict from
``touhou_rl.v410.dataset_plan.validate_s1_coverage`` **and** every seed-policy and
integrity check pass.  Otherwise the audit is written with ``passed=false`` and a
``status`` of ``shortfall`` / ``failed_seed_policy`` / ``failed_integrity`` plus the
recorded gap; a shortfall is never rounded up with synthetic rows.

Run inside WSL (numpy lives in the v400 venv)::

    /root/v400-venv/bin/python tools/rl/v410_s1c_audit.py \\
        --existing-manifest Document/Update/Alpha/v4.1.0/evidence/WP03/relabel_manifest.json \\
        --new-manifest Document/Update/Alpha/v4.1.0/evidence/WP03/s1c_relabel.json \\
        --out Document/Update/Alpha/v4.1.0/evidence/WP03/s1c_full_audit.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:  # pragma: no cover - import bootstrap
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v410 import __version__ as PACKAGE_VERSION  # noqa: E402
from touhou_rl.v410 import dataset_plan  # noqa: E402

#: Schema tag of the audit this tool writes.
AUDIT_SCHEMA = "v410-s1c-full-audit/1"

#: Observation planes of one D1 shard, in the order they are recorded.
PLANES: tuple[str, ...] = ("play96x112", "hud", "act_hist")
PLANE_FILES: dict[str, str] = {
    "play96x112": "play96x112.npy",
    "hud": "hud.npy",
    "act_hist": "act_hist.npy",
}
PLANE_SHAPES: dict[str, tuple[int, ...]] = {
    "play96x112": (4, 112, 96),
    "hud": (56, 160),
    "act_hist": (8, 18),
}

#: 4 committed logic frames per teacher decision.
FRAMES_PER_DECISION = 4

#: The engine the shards were collected with (``rl_v3``, frozen for this task).
ENGINE = "/root/Touhou_RL/third_party/th08-rl/build/rl_v3"
ENGINE_SHA = "691bfd77b7eca3361aa8bb7af0977556a70cc73a070b29a2447222ba7a568ef6"

#: obs-v3 is the only accepted observation contract.
OBS_SPEC_VERSION = "obs-v3"
#: The frozen obs-v3 digest every shard must carry.
FROZEN_OBS_SPEC_DIGEST = (
    "ef2fbd15385f26f425db2bfe855d105ee009023acb08c26916e811963553a105"
)

#: D410-S1 thresholds (``touhou_rl.v410.dataset_plan``), read, never redefined.
S1_MIN_DECISIONS = int(dataset_plan.S1_MIN_DECISIONS)
S1_MIN_SEEDS = int(dataset_plan.S1_MIN_SEEDS)

#: Seed policy of the v4.1.0 data protocol (WP03/S1_REVIEW.md §2, §4).
#: A train seed is the only seed D410-S1 may train on.
TRAIN_SEED_MIN = 1
TRAIN_SEED_MAX = 49_999
DEV_SEED_RANGES: tuple[tuple[int, int], ...] = ((1000, 1099),)
CONFIRM_SEED_RANGES: tuple[tuple[int, int], ...] = ((60000, 60199),)

#: The WP03.1c plan: 8 existing train seeds + 12 new train seeds = 20 train seeds.
S1C_EXISTING_SEEDS: tuple[int, ...] = tuple(range(1, 9))
S1C_NEW_SEEDS: tuple[int, ...] = tuple(range(9, 21))
S1C_PLAN_SEEDS: tuple[int, ...] = S1C_EXISTING_SEEDS + S1C_NEW_SEEDS

EXIT_OK = 0
EXIT_NOT_PASSED = 2
EXIT_INPUT_ERROR = 3


class S1CAuditError(RuntimeError):
    """An input cannot be audited without guessing."""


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


def resolve_path(value: str | Path, base: Path = REPO_ROOT) -> Path:
    """Resolve a manifest path: absolute stays absolute, relative is under ``base``."""
    path = Path(value)
    return path if path.is_absolute() else (Path(base) / path)


def sha256_file(path: str | Path, chunk_size: int = 1 << 22) -> str:
    """sha256 of the file bytes."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path: str | Path) -> Any:
    """Read a JSON document, raising :class:`S1CAuditError` on failure."""
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except OSError as exc:
        raise S1CAuditError(f"{path}: cannot read: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise S1CAuditError(f"{path}: not valid JSON: {exc}") from exc


def count_jsonl_rows(path: str | Path) -> int:
    """Non-blank line count of a JSONL file (no parsing)."""
    rows = 0
    with open(path, encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows += 1
    return rows


def npy_meta(path: str | Path) -> dict[str, Any]:
    """Shape/dtype/bytes of an ``.npy`` file, header only (mmap, no full read)."""
    array = np.load(path, mmap_mode="r")
    return {
        "shape": [int(value) for value in array.shape],
        "dtype": str(array.dtype),
        "bytes": Path(path).stat().st_size,
    }


# ---------------------------------------------------------------------------
# seed policy
# ---------------------------------------------------------------------------
def _in_ranges(seed: int, ranges: Iterable[tuple[int, int]]) -> bool:
    return any(int(low) <= seed <= int(high) for low, high in ranges)


def seed_class(seed: int) -> str:
    """``train`` / ``dev`` / ``confirm`` / ``out_of_range`` for one seed.

    The dev and confirm blocks are checked first: the dev block sits inside the train
    numeric range, and the confirm block sits outside it, so range membership alone can
    never classify a seed.
    """
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise S1CAuditError(f"seed: expected int, got {type(seed).__name__} ({seed!r})")
    if _in_ranges(seed, CONFIRM_SEED_RANGES):
        return "confirm"
    if _in_ranges(seed, DEV_SEED_RANGES):
        return "dev"
    if TRAIN_SEED_MIN <= seed <= TRAIN_SEED_MAX:
        return "train"
    return "out_of_range"


def is_train_seed(seed: int) -> bool:
    """True only for a seed D410-S1 may train on."""
    return seed_class(seed) == "train"


def seed_policy_report(
    seeds: Iterable[int],
    *,
    existing_seeds: Iterable[int] | None = None,
    new_seeds: Iterable[int] | None = None,
) -> dict[str, Any]:
    """The fail-closed seed-policy verdict over the merged D410-S1 seed set.

    ``seeds`` is the merged set; ``existing_seeds`` / ``new_seeds`` are the two input
    sides, checked against the WP03.1c plan (``1-8`` + ``9-20``).
    """
    values = sorted({int(seed) for seed in seeds})
    classes = {str(seed): seed_class(seed) for seed in values}
    rejected = [seed for seed in values if classes[str(seed)] != "train"]
    dev_overlap = [seed for seed in values if classes[str(seed)] == "dev"]
    confirm_overlap = [seed for seed in values if classes[str(seed)] == "confirm"]
    out_of_range = [seed for seed in values if classes[str(seed)] == "out_of_range"]
    plan = sorted(S1C_PLAN_SEEDS)
    missing = sorted(set(plan) - set(values))
    extra = sorted(set(values) - set(plan))
    existing = sorted({int(seed) for seed in existing_seeds}) if existing_seeds is not None else None
    new = sorted({int(seed) for seed in new_seeds}) if new_seeds is not None else None

    checks: list[dict[str, Any]] = []

    def check(name: str, ok: bool, detail: str, severity: str = "seed_policy") -> None:
        checks.append({"name": name, "ok": bool(ok), "detail": detail,
                       "severity": severity})

    check("seeds_count_is_plan", len(values) == len(S1C_PLAN_SEEDS),
          f"{len(values)} seed(s) vs {len(S1C_PLAN_SEEDS)} planned")
    check("seeds_unique", len(values) == len(set(values)),
          f"{len(values)} distinct value(s)")
    check("seeds_all_train", not rejected,
          "every seed is a train seed"
          if not rejected else f"non-train seeds: {rejected}")
    check("seeds_no_dev", not dev_overlap,
          "no dev seed in the set"
          if not dev_overlap else f"dev seeds selected: {dev_overlap}")
    check("seeds_no_confirm", not confirm_overlap,
          "no confirm seed in the set"
          if not confirm_overlap else f"confirm seeds selected: {confirm_overlap}")
    check("seeds_match_s1c_plan", not missing and not extra,
          f"seeds are the D410-S1 train block {plan[0]}-{plan[-1]}"
          if not (missing or extra) else f"missing={missing} extra={extra}")
    if existing is not None:
        check("existing_seeds_are_train_1_8",
              existing == list(S1C_EXISTING_SEEDS),
              f"existing side seeds {existing} == {list(S1C_EXISTING_SEEDS)}")
    if new is not None:
        check("new_seeds_are_train_9_20",
              new == list(S1C_NEW_SEEDS),
              f"new side seeds {new} == {list(S1C_NEW_SEEDS)}")

    reasons = [item["detail"] for item in checks if not item["ok"]]
    return {
        "policy": {
            "train_seed_range": [TRAIN_SEED_MIN, TRAIN_SEED_MAX],
            "dev_seed_ranges": [list(pair) for pair in DEV_SEED_RANGES],
            "confirm_seed_ranges": [list(pair) for pair in CONFIRM_SEED_RANGES],
            "plan_seeds": plan,
            "rule": (
                "D410-S1 trains on train seeds only: 1 <= seed <= 49999 outside the dev "
                "block 1000-1099 and the confirm block 60000-60199"
            ),
        },
        "seeds": values,
        "unique_seeds": len(values),
        "classes": classes,
        "existing_seeds": existing,
        "new_seeds": new,
        "rejected_seeds": rejected,
        "dev_overlap": dev_overlap,
        "confirm_overlap": confirm_overlap,
        "out_of_range": out_of_range,
        "missing_from_plan": missing,
        "unexpected": extra,
        "checks": checks,
        "passed": all(item["ok"] for item in checks),
        "reasons": reasons,
    }


# ---------------------------------------------------------------------------
# per-shard verification
# ---------------------------------------------------------------------------
def _verified_detail(row: Mapping[str, Any]) -> tuple[int, bool]:
    """``(plans, ok)`` of one work decision row's verified block."""
    verified = row.get("verified")
    if not isinstance(verified, list):
        return 0, False
    ok = bool(verified)
    for item in verified:
        if not isinstance(item, Mapping):
            return len(verified), False
        if not isinstance(item.get("died"), bool):
            return len(verified), False
        error = item.get("max_position_error")
        if not isinstance(error, (int, float)) or isinstance(error, bool):
            return len(verified), False
    return len(verified), ok


def scan_shard(
    entry: Mapping[str, Any],
    source: str,
    *,
    repo_root: Path = REPO_ROOT,
    hash_obs: bool = True,
    scan_work: bool = True,
    scan_calibrated: bool = True,
) -> dict[str, Any]:
    """Re-verify one shard against the bytes on disk and return its audit record.

    Raises :class:`S1CAuditError` when the shard directory or ``shard.json`` is missing:
    a shard that cannot be read is not evidence.  Everything else (a hash mismatch, a
    row-count mismatch, a missing work labels file) is recorded in ``problems`` so the
    audit can be written as failed instead of silently passing.
    """
    shard = str(entry["shard"])
    inputs = entry.get("inputs") if isinstance(entry.get("inputs"), Mapping) else {}
    shard_dir = resolve_path(inputs.get("shard_dir") or shard, repo_root)
    if not (shard_dir / "shard.json").is_file():
        raise S1CAuditError(f"{shard}: no shard.json under {shard_dir} ({source} side)")
    meta = read_json(shard_dir / "shard.json")
    seed = int(meta["seed"])
    stage = int(meta.get("stage_index", meta.get("stage", -1)))
    decisions = int(meta.get("decision_count") or meta.get("rows") or 0)
    problems: list[str] = []

    manifest_seed = int(entry["seed"]) if entry.get("seed") is not None else None
    if manifest_seed is not None and manifest_seed != seed:
        problems.append(
            f"manifest seed {manifest_seed} != shard.json seed {seed}: the relabel "
            "manifest and the shard disagree on which seed this shard is")
    manifest_decisions = int(entry.get("decisions") or 0)
    if manifest_decisions != decisions:
        problems.append(
            f"manifest decisions {manifest_decisions} != shard.json decision_count "
            f"{decisions}")

    # --- observations ------------------------------------------------------
    obs: dict[str, dict[str, Any]] = {}
    manifest_planes = ((entry.get("obs") or {}).get("planes") or {})
    for plane in PLANES:
        path = shard_dir / "obs" / PLANE_FILES[plane]
        if not path.is_file():
            problems.append(f"missing observation plane obs/{PLANE_FILES[plane]}")
            obs[plane] = {"path": f"obs/{PLANE_FILES[plane]}", "present": False}
            continue
        local = npy_meta(path)
        recorded = ((meta.get("obs") or {}).get(plane) or {})
        row: dict[str, Any] = {
            "path": f"obs/{PLANE_FILES[plane]}",
            "file": relpath(path, repo_root),
            "present": True,
            "shape": local["shape"],
            "dtype": local["dtype"],
            "bytes": local["bytes"],
            "rows": int(local["shape"][0]),
            "rows_match_decisions": int(local["shape"][0]) == decisions,
            "shape_rest_ok": tuple(local["shape"][1:]) == PLANE_SHAPES[plane],
            "sha256_recorded": recorded.get("sha256"),
            "sha256_manifest": (manifest_planes.get(plane) or {}).get("sha256"),
        }
        if hash_obs:
            digest = sha256_file(path)
            row["sha256"] = digest
            row["sha256_matches_shard_json"] = digest == recorded.get("sha256")
            row["sha256_matches_manifest"] = digest == row["sha256_manifest"]
            if recorded.get("sha256") is None:
                problems.append(f"obs/{PLANE_FILES[plane]}: shard.json records no sha256")
            elif not row["sha256_matches_shard_json"]:
                problems.append(
                    f"obs/{PLANE_FILES[plane]}: sha256 {digest} != shard.json "
                    f"{recorded.get('sha256')}")
            if row["sha256_manifest"] is None:
                problems.append(
                    f"obs/{PLANE_FILES[plane]}: the relabel manifest records no sha256")
            elif not row["sha256_matches_manifest"]:
                problems.append(
                    f"obs/{PLANE_FILES[plane]}: sha256 {digest} != relabel manifest "
                    f"{row['sha256_manifest']}")
        if not row["rows_match_decisions"]:
            problems.append(
                f"obs/{PLANE_FILES[plane]}: {row['rows']} rows != {decisions} decisions")
        if not row["shape_rest_ok"]:
            problems.append(
                f"obs/{PLANE_FILES[plane]}: shape {local['shape']} is not "
                f"(rows, {PLANE_SHAPES[plane]})")
        if local["dtype"] != "uint8":
            problems.append(f"obs/{PLANE_FILES[plane]}: dtype {local['dtype']} != uint8")
        if recorded.get("shape") is not None:
            if [int(value) for value in recorded["shape"]] != local["shape"]:
                problems.append(
                    f"obs/{PLANE_FILES[plane]}: shape {local['shape']} != shard.json "
                    f"{recorded['shape']}")
        obs[plane] = row

    # --- shard labels (the D1 v400-teacher-obs-1 rows) ---------------------
    shard_labels = shard_dir / "labels.jsonl"
    keys: list[tuple[int, int, int]] = []
    hashes: list[str] = []
    label_rows = 0
    label_contiguous = True
    if not shard_labels.is_file():
        problems.append("missing labels.jsonl")
    else:
        with open(shard_labels, encoding="utf-8") as handle:
            for line in handle:
                text = line.strip()
                if not text:
                    continue
                row = json.loads(text)
                if row.get("kind") != "decision":
                    problems.append(
                        f"labels.jsonl line {label_rows + 1}: kind={row.get('kind')!r}")
                    continue
                if int(row["decision"]) != label_rows:
                    label_contiguous = False
                keys.append((seed, stage, int(row["decision"])))
                hashes.append(str((row.get("hash_pre") or {}).get("hash")
                                  if isinstance(row.get("hash_pre"), Mapping)
                                  else row.get("hash_pre")))
                label_rows += 1
        if label_rows != decisions:
            problems.append(
                f"labels.jsonl {label_rows} decision row(s) != {decisions} decisions")
        if not label_contiguous:
            problems.append("labels.jsonl decisions are not contiguous from 0")
        recorded_labels = (meta.get("labels") or {}).get("sha256")
        labels_sha = sha256_file(shard_labels)
        if recorded_labels is not None and labels_sha != recorded_labels:
            problems.append(
                f"labels.jsonl sha256 {labels_sha} != shard.json {recorded_labels}")

    # --- work labels (the verified detail the labels were derived from) ----
    work: dict[str, Any] = {"present": False, "scanned": False}
    work_inputs = inputs.get("work_labels") if isinstance(inputs.get("work_labels"), Mapping) else {}
    if scan_work:
        work_path = work_inputs.get("path") or str(Path(inputs.get("work_dir") or "")
                                                 / "labels.jsonl")
        resolved = resolve_path(work_path, repo_root) if work_path else None
        work = {
            "path": relpath(resolved, repo_root) if resolved is not None else None,
            "present": bool(resolved is not None and resolved.is_file()),
            "scanned": False,
            "rows": None,
            "decision_rows": None,
            "verified_decision_rows": None,
            "verified_plan_entries": None,
            "alignment_hash_pre_matches": None,
            "report_stage": None,
            "report_seed": None,
            "sha256": None,
            "sha256_expected": work_inputs.get("sha256"),
            "sha256_matches_manifest": None,
        }
        if resolved is None or not resolved.is_file():
            problems.append(
                f"work labels missing: the verified detail behind this shard is gone "
                f"({work['path']})")
        else:
            digest = sha256_file(resolved)
            work["sha256"] = digest
            work["sha256_matches_manifest"] = digest == work["sha256_expected"]
            if work["sha256_expected"] is None:
                problems.append("work labels: the relabel manifest records no sha256")
            elif not work["sha256_matches_manifest"]:
                problems.append(
                    f"work labels sha256 {digest} != relabel manifest "
                    f"{work['sha256_expected']}")
            report_row: Mapping[str, Any] | None = None
            work_hashes: list[str] = []
            verified_rows = 0
            verified_entries = 0
            with open(resolved, encoding="utf-8") as handle:
                for line in handle:
                    text = line.strip()
                    if not text:
                        continue
                    row = json.loads(text)
                    kind = row.get("kind")
                    if kind == "report":
                        if report_row is not None:
                            problems.append("work labels: more than one report row")
                        report_row = row
                        continue
                    if kind != "decision":
                        problems.append(f"work labels: unexpected kind {kind!r}")
                        continue
                    plans, ok = _verified_detail(row)
                    if ok:
                        verified_rows += 1
                        verified_entries += plans
                    work_hashes.append(
                        str((row.get("hash_pre") or {}).get("hash")
                            if isinstance(row.get("hash_pre"), Mapping)
                            else row.get("hash_pre")))
            work.update({
                "scanned": True,
                "rows": count_jsonl_rows(resolved),
                "decision_rows": len(work_hashes),
                "verified_decision_rows": verified_rows,
                "verified_plan_entries": verified_entries,
                "report_stage": None if report_row is None else report_row.get("stage"),
                "report_seed": None if report_row is None else report_row.get("seed"),
            })
            if report_row is None:
                problems.append("work labels: no report row")
            else:
                if report_row.get("stage") is not None and int(report_row["stage"]) != stage:
                    problems.append(
                        f"work report stage {report_row['stage']} != shard stage {stage}")
                if report_row.get("seed") is not None and int(report_row["seed"]) != seed:
                    problems.append(
                        f"work report seed {report_row['seed']} != shard seed {seed}")
            if verified_rows != len(work_hashes):
                problems.append(
                    f"work labels: {len(work_hashes) - verified_rows} decision row(s) "
                    "carry no verified detail")
            if len(work_hashes) < decisions:
                problems.append(
                    f"work labels: {len(work_hashes)} decision row(s) < {decisions} "
                    "observed decisions")
            work["alignment_hash_pre_matches"] = work_hashes[:decisions] == hashes
            if not work["alignment_hash_pre_matches"]:
                problems.append(
                    "work labels: hash_pre sequence != shard labels hash_pre sequence")
            trimmed = int((entry.get("alignment") or {}).get("trimmed_decisions") or 0)
            if len(work_hashes) - decisions != trimmed:
                problems.append(
                    f"work labels: {len(work_hashes)} rows - {decisions} obs = "
                    f"{len(work_hashes) - decisions} trailing row(s) != recorded trim "
                    f"{trimmed}")

    # --- calibrated labels (the WP02.4 rows written by the relabel tool) ---
    calibrated: dict[str, Any] = {"present": False, "scanned": False}
    if scan_calibrated:
        output = entry.get("labels_output") if isinstance(entry.get("labels_output"), Mapping) else {}
        out_path = output.get("path")
        resolved_out = resolve_path(out_path, repo_root) if out_path else None
        calibrated = {
            "path": relpath(resolved_out, repo_root) if resolved_out is not None else None,
            "present": bool(resolved_out is not None and resolved_out.is_file()),
            "rows": None,
            "rows_recorded": output.get("rows"),
            "sha256": None,
            "sha256_expected": output.get("sha256"),
            "sha256_matches_manifest": None,
        }
        if resolved_out is None or not resolved_out.is_file():
            problems.append(
                f"calibrated labels missing: no labels_v410.jsonl at {calibrated['path']}")
        else:
            calibrated["rows"] = count_jsonl_rows(resolved_out)
            digest = sha256_file(resolved_out)
            calibrated["sha256"] = digest
            calibrated["sha256_matches_manifest"] = digest == calibrated["sha256_expected"]
            if calibrated["sha256_expected"] is None:
                problems.append("calibrated labels: the relabel manifest records no sha256")
            elif not calibrated["sha256_matches_manifest"]:
                problems.append(
                    f"calibrated labels sha256 {digest} != relabel manifest "
                    f"{calibrated['sha256_expected']}")
            if calibrated["rows"] != decisions:
                problems.append(
                    f"calibrated labels {calibrated['rows']} row(s) != {decisions} decisions")
            if calibrated["rows_recorded"] is not None and int(
                calibrated["rows_recorded"]) != calibrated["rows"]:
                problems.append(
                    f"calibrated labels {calibrated['rows']} row(s) != manifest rows "
                    f"{calibrated['rows_recorded']}")

    counts = entry.get("counts") if isinstance(entry.get("counts"), Mapping) else {}
    spec_version = meta.get("obs_spec_version")
    spec_digest = meta.get("obs_spec_digest")
    contract_ok = (
        spec_version == OBS_SPEC_VERSION
        and spec_digest == FROZEN_OBS_SPEC_DIGEST
        and all(obs[plane].get("present") and obs[plane].get("rows_match_decisions")
                and obs[plane].get("shape_rest_ok") and obs[plane].get("dtype") == "uint8"
                for plane in PLANES)
        and label_rows == decisions
    )
    if spec_version != OBS_SPEC_VERSION:
        problems.append(f"obs_spec_version {spec_version!r} != {OBS_SPEC_VERSION!r}")
    if spec_digest != FROZEN_OBS_SPEC_DIGEST:
        problems.append(f"obs_spec_digest {spec_digest!r} != frozen {FROZEN_OBS_SPEC_DIGEST}")

    return {
        "shard": shard,
        "source": source,
        "stage": stage,
        "seed": seed,
        "seed_class": seed_class(seed),
        "start_mode": meta.get("start_mode", "shard"),
        "decisions": decisions,
        "shard_decisions": int(entry.get("shard_decisions") or decisions),
        "work_decisions": int(entry.get("work_decisions") or 0),
        "trimmed_decisions": int((entry.get("alignment") or {}).get("trimmed_decisions") or 0),
        "label_rows": label_rows,
        "labels_rows_match_decisions": label_rows == decisions,
        "alive": int(counts.get("alive") or 0),
        "dead": int(counts.get("dead") or 0),
        "unknown": int(counts.get("unknown") or 0),
        "model_mismatch": int(counts.get("model_mismatch") or 0),
        "horizon_missing": int(counts.get("horizon_missing") or 0),
        "obs_spec_version": spec_version,
        "obs_spec_digest": spec_digest,
        "obs": obs,
        "obs_rows": {plane: obs[plane].get("rows") for plane in PLANES},
        "obs_rows_match_decisions": all(obs[plane].get("rows_match_decisions")
                                        for plane in PLANES),
        "work_labels": work,
        "calibrated_labels": calibrated,
        "stage_frames": [int(value) for value in (meta.get("stage_frames") or [0, 0])],
        "frames_from_decisions": decisions * FRAMES_PER_DECISION,
        "stop_reason": meta.get("stop_reason"),
        "stage_clear": bool(meta.get("stage_clear")),
        "deaths_observed": int(meta.get("deaths_observed") or 0),
        "contract_ok": bool(contract_ok),
        "problems": problems,
        "_keys": keys,
        "_hashes": hashes,
    }


# ---------------------------------------------------------------------------
# merge
# ---------------------------------------------------------------------------
def merge_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Merge the shard records into one decision set, detecting duplicates."""
    owners: dict[tuple[int, int, int], str] = {}
    duplicate_keys: list[dict[str, Any]] = []
    hash_owner: dict[tuple[int, str], str] = {}
    duplicate_hashes: list[dict[str, Any]] = []
    per_seed: dict[int, int] = {}
    per_seed_shards: dict[int, list[str]] = {}
    per_stage: dict[int, int] = {}
    for record in records:
        shard = str(record["shard"])
        for key in record["_keys"]:
            if key in owners:
                duplicate_keys.append({"key": list(key), "shards": [owners[key], shard]})
            else:
                owners[key] = shard
        for value in record["_hashes"]:
            owner_key = (int(record["seed"]), str(value))
            if owner_key in hash_owner:
                duplicate_hashes.append({"seed": owner_key[0], "hash_pre": owner_key[1],
                                         "shards": [hash_owner[owner_key], shard]})
            else:
                hash_owner[owner_key] = shard
        per_seed[int(record["seed"])] = per_seed.get(int(record["seed"]), 0) + int(
            record["decisions"])
        per_seed_shards.setdefault(int(record["seed"]), []).append(shard)
        per_stage[int(record["stage"])] = per_stage.get(int(record["stage"]), 0) + int(
            record["decisions"])
    total = sum(int(record["decisions"]) for record in records)
    unique = total - len(duplicate_keys)
    observations_present = bool(records) and all(
        bool(record["obs_rows_match_decisions"]) and bool(record["labels_rows_match_decisions"])
        and len(record["obs"]) == len(PLANES)
        and all(record["obs"][plane].get("present") for plane in PLANES)
        for record in records
    )
    return {
        "total_decisions": total,
        "unique_decisions": unique,
        "duplicate_decision_keys": len(duplicate_keys),
        "duplicate_details": duplicate_keys[:20],
        "duplicate_hash_pre": len(duplicate_hashes),
        "duplicate_hash_pre_details": duplicate_hashes[:20],
        "per_seed": per_seed,
        "per_seed_shards": per_seed_shards,
        "per_stage": per_stage,
        "observations_present": observations_present,
        "seeds": sorted(per_seed),
    }


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------
def combine_verdict(
    *,
    seed_policy_passed: bool,
    integrity_ok: bool,
    coverage_passed: bool,
    shortfall_decisions: int,
    shortfall_seeds: int,
) -> dict[str, Any]:
    """Overall D410-S1 verdict: coverage *and* seed policy *and* integrity.

    ``shortfall`` is only used when nothing is *wrong* and the set is simply below the
    thresholds; a seed-policy or integrity failure is ``failed_*`` — a shortfall is a
    gap to fill, a policy failure is a set that must not be trained on at all.
    """
    if not seed_policy_passed:
        status = "failed_seed_policy"
    elif not integrity_ok:
        status = "failed_integrity"
    elif coverage_passed:
        status = "passed"
    elif shortfall_decisions > 0 or shortfall_seeds > 0:
        status = "shortfall"
    else:
        status = "failed_label_coverage"
    return {"passed": status == "passed", "status": status}


def build_audit(
    *,
    repo_root: Path = REPO_ROOT,
    existing_manifest: str | Path,
    new_manifest: str | Path,
    hash_obs: bool = True,
    command: Sequence[str] | None = None,
    started_at: float | None = None,
) -> dict[str, Any]:
    """Merge + verify + audit, returning the audit payload (nothing is written)."""
    began = time.time() if started_at is None else float(started_at)
    existing_path = resolve_path(existing_manifest, repo_root)
    new_path = resolve_path(new_manifest, repo_root)
    existing = read_json(existing_path)
    new = read_json(new_path)
    for name, payload in (("existing", existing), ("new", new)):
        if not isinstance(payload, Mapping) or not isinstance(payload.get("shards"), list):
            raise S1CAuditError(f"{name} manifest has no shards list")

    existing_all = list(existing["shards"])
    new_all = list(new["shards"])
    existing_entries = [entry for entry in existing_all if int(entry.get("stage", -1)) == 0]
    new_entries = list(new_all)
    existing_entries.sort(key=lambda entry: entry["shard"])
    new_entries.sort(key=lambda entry: entry["shard"])
    if not existing_entries:
        raise S1CAuditError(f"{existing_path}: no stage-0 shard to merge")
    if not new_entries:
        raise S1CAuditError(f"{new_path}: no shard to merge")

    records = [scan_shard(entry, "wp03.1a", repo_root=repo_root, hash_obs=hash_obs)
               for entry in existing_entries]
    records += [scan_shard(entry, "wp03.1c", repo_root=repo_root, hash_obs=hash_obs)
                for entry in new_entries]
    merged = merge_records(records)
    seeds = merged["seeds"]

    # Dev/confirm seeds anywhere in the *inputs*: recorded so contamination is visible
    # even when it was excluded from the selection.
    input_dev_entries: list[dict[str, Any]] = []
    for label, entries in (("wp03.1a", existing_all), ("wp03.1c", new_all)):
        for entry in entries:
            if entry.get("seed") is None:
                continue
            klass = seed_class(int(entry["seed"]))
            if klass != "train":
                input_dev_entries.append({
                    "manifest": label,
                    "shard": entry["shard"],
                    "seed": int(entry["seed"]),
                    "stage": entry.get("stage"),
                    "seed_class": klass,
                    "selected": entry in existing_entries or entry in new_entries,
                })

    policy = seed_policy_report(
        seeds,
        existing_seeds=[int(record["seed"]) for record in records
                        if record["source"] == "wp03.1a"],
        new_seeds=[int(record["seed"]) for record in records
                   if record["source"] == "wp03.1c"],
    )
    selected_non_train = [record["shard"] for record in records
                          if record["seed_class"] != "train"]
    policy["input_non_train_entries"] = input_dev_entries
    policy["selected_non_train_shards"] = selected_non_train
    if selected_non_train:
        policy["passed"] = False
        policy["checks"].append({
            "name": "selected_shards_are_train",
            "ok": False,
            "detail": f"non-train shard(s) selected: {selected_non_train}",
            "severity": "seed_policy",
        })
        policy["reasons"].append(f"non-train shard(s) selected: {selected_non_train}")
    else:
        policy["checks"].append({
            "name": "selected_shards_are_train",
            "ok": True,
            "detail": "every selected shard is a train seed",
            "severity": "seed_policy",
        })

    coverage_input = {
        "total_decisions": merged["total_decisions"],
        "unique_decisions": merged["unique_decisions"],
        "seeds": seeds,
        "unique_seeds": len(seeds),
        "per_seed": {str(seed): count for seed, count in sorted(merged["per_seed"].items())},
        "synthetic_padding": False,
        "duplicate_decision_keys": merged["duplicate_decision_keys"],
        "observations_present": merged["observations_present"],
    }
    coverage = dataset_plan.validate_s1_coverage(coverage_input)

    problems: list[str] = []
    for record in records:
        problems.extend(f"{record['shard']}: {text}" for text in record["problems"])

    alive = sum(record["alive"] for record in records)
    dead = sum(record["dead"] for record in records)
    unknown = sum(record["unknown"] for record in records)
    frames = merged["total_decisions"] * FRAMES_PER_DECISION
    shortfall_decisions = max(0, S1_MIN_DECISIONS - merged["total_decisions"])
    shortfall_seeds = max(0, S1_MIN_SEEDS - len(seeds))

    integrity_checks = [
        {"name": "no_shard_problems", "ok": not problems,
         "detail": "every shard verified against the bytes on disk"
         if not problems else f"{len(problems)} problem(s)",
         "severity": "integrity"},
        {"name": "obs_sha256_matches", "ok": all(
            record["obs"][plane].get("sha256_matches_shard_json", True)
            and record["obs"][plane].get("sha256_matches_manifest", True)
            for record in records for plane in PLANES),
         "detail": "obs plane sha256 matches shard.json and the relabel manifest",
         "severity": "integrity"},
        {"name": "work_labels_verified_kept", "ok": all(
            record["work_labels"].get("present")
            and record["work_labels"].get("verified_decision_rows")
            == record["work_labels"].get("decision_rows")
            and int(record["work_labels"].get("decision_rows") or 0) >= record["decisions"]
            and record["work_labels"].get("alignment_hash_pre_matches") is True
            for record in records),
         "detail": "every observed decision still has its work-level verified detail and "
                   "the work hash_pre sequence still matches the shard labels",
         "severity": "integrity"},
        {"name": "calibrated_labels_match", "ok": all(
            record["calibrated_labels"].get("present")
            and record["calibrated_labels"].get("rows") == record["decisions"]
            and record["calibrated_labels"].get("sha256_matches_manifest") is True
            for record in records),
         "detail": "labels_v410.jsonl exists, matches its sha256 and covers every decision",
         "severity": "integrity"},
        {"name": "obs_contract_matches", "ok": all(record["contract_ok"] for record in records),
         "detail": f"every shard is {OBS_SPEC_VERSION} with the frozen digest "
                   f"{FROZEN_OBS_SPEC_DIGEST}",
         "severity": "integrity"},
        {"name": "duplicate_decision_keys_zero",
         "ok": merged["duplicate_decision_keys"] == 0,
         "detail": f"{merged['duplicate_decision_keys']} duplicate (seed, stage, decision) key(s)",
         "severity": "label"},
        {"name": "synthetic_padding_false", "ok": True,
         "detail": "no row was synthesised, copied or interpolated by this audit",
         "severity": "integrity"},
    ]
    integrity_ok = all(check["ok"] for check in integrity_checks)
    verdict = combine_verdict(
        seed_policy_passed=bool(policy["passed"]),
        integrity_ok=integrity_ok,
        coverage_passed=bool(coverage["passed"]),
        shortfall_decisions=shortfall_decisions,
        shortfall_seeds=shortfall_seeds,
    )
    reasons = list(policy["reasons"]) + [check["detail"] for check in integrity_checks
                                         if not check["ok"]] + list(coverage["reasons"])
    if verdict["status"] == "shortfall":
        reasons.append(
            f"shortfall: {shortfall_decisions} decision(s) and {shortfall_seeds} seed(s) "
            "below the D410-S1 thresholds")

    checks = list(policy["checks"]) + integrity_checks + list(coverage["checks"])
    payload: dict[str, Any] = {
        "schema": AUDIT_SCHEMA,
        "scope": "D410-S1",
        "step": "WP03.1c",
        "version": "4.1.0",
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "tool": {
            "module": "tools/rl/v410_s1c_audit.py",
            "package_version": PACKAGE_VERSION,
            "python": platform.python_version(),
            "numpy": np.__version__,
            "command": list(command if command is not None else sys.argv),
            "wall_s": None,
        },
        "inputs": {
            "existing": {
                "source": "WP03.1a calibrated relabel of the pre-existing D1 stage-0 shards",
                "manifest": relpath(existing_path, repo_root),
                "manifest_sha256": sha256_file(existing_path),
                "entries": len(existing_all),
                "stage0_entries": len(existing_entries),
                "excluded_non_stage0": [
                    {"shard": entry["shard"], "stage": entry.get("stage"),
                     "seed": entry.get("seed")}
                    for entry in existing_all if entry not in existing_entries
                ],
                "shards": [entry["shard"] for entry in existing_entries],
                "seeds": sorted({int(entry["seed"]) for entry in existing_entries}),
                "decisions": sum(int(entry.get("decisions") or 0)
                                 for entry in existing_entries),
            },
            "new": {
                "source": "WP03.1c D1 collection (train seeds 9-20) + calibrated relabel",
                "manifest": relpath(new_path, repo_root),
                "manifest_sha256": sha256_file(new_path),
                "entries": len(new_all),
                "shards": [entry["shard"] for entry in new_entries],
                "seeds": sorted({int(entry["seed"]) for entry in new_entries}),
                "decisions": sum(int(entry.get("decisions") or 0) for entry in new_entries),
            },
        },
        "contract": {
            "engine": ENGINE,
            "expected_sha256": ENGINE_SHA,
            "obs_spec_version": OBS_SPEC_VERSION,
            "obs_spec_digest": FROZEN_OBS_SPEC_DIGEST,
            "planes": list(PLANES),
            "plane_shapes": {plane: list(shape) for plane, shape in PLANE_SHAPES.items()},
            "frames_per_decision": FRAMES_PER_DECISION,
            "decision_frames": 2,
            "stack": 4,
        },
        "seed_policy": policy,
        "decisions": merged["total_decisions"],
        "total_decisions": merged["total_decisions"],
        "unique_decisions": merged["unique_decisions"],
        "duplicate_decision_keys": merged["duplicate_decision_keys"],
        "duplicate_details": merged["duplicate_details"],
        "duplicate_hash_pre": merged["duplicate_hash_pre"],
        "seeds": seeds,
        "unique_seeds": len(seeds),
        "per_seed": {str(seed): count for seed, count in sorted(merged["per_seed"].items())},
        "per_seed_shards": {str(seed): value
                           for seed, value in sorted(merged["per_seed_shards"].items())},
        "per_stage": {str(stage): count
                      for stage, count in sorted(merged["per_stage"].items())},
        "synthetic_padding": False,
        "observations_present": merged["observations_present"],
        "observation_planes": list(PLANES),
        "observation_rows": sum(int(record["obs"]["play96x112"].get("rows") or 0)
                                for record in records),
        "work_decisions": sum(int(record["work_decisions"]) for record in records),
        "trimmed_decisions": sum(int(record["trimmed_decisions"]) for record in records),
        "alive": alive,
        "dead": dead,
        "unknown": unknown,
        "survival_counts": {"verified_alive": alive, "verified_dead": dead,
                            "unknown": unknown},
        "model_mismatch": sum(record["model_mismatch"] for record in records),
        "horizon_missing": sum(record["horizon_missing"] for record in records),
        "decisions_with_death": dead,
        "frames_from_obs_decisions": frames,
        "shard_count": len(records),
        "shards": [{key: value for key, value in record.items() if not key.startswith("_")}
                   for record in records],
        "integrity": {
            "checks": integrity_checks,
            "problems": problems,
            "passed": integrity_ok,
        },
        "against_s1": coverage,
        "checks": checks,
        "shortfall": {
            "decisions": shortfall_decisions,
            "seeds": shortfall_seeds,
            "thresholds": {"min_decisions": S1_MIN_DECISIONS, "min_seeds": S1_MIN_SEEDS},
            "details": reasons,
        },
        "review_response": {
            "source": "Document/Update/Alpha/v4.1.0/evidence/WP03/S1_REVIEW.md",
            "items": [
                {
                    "id": "train_dev_mix",
                    "rejection": "seeds 1-8 (train) and 1000-1011 (dev) were merged into "
                                 "one S1 training corpus",
                    "now": (
                        f"the merged set is {len(seeds)} train seed(s) {seeds[0]}-{seeds[-1]}; "
                        f"dev overlap {policy['dev_overlap']}, confirm overlap "
                        f"{policy['confirm_overlap']}"
                    ),
                    "ok": not policy["dev_overlap"] and not policy["confirm_overlap"],
                },
                {
                    "id": "plan_seed_set",
                    "rejection": "plan_seed_set.matches_plan=false was recorded but did not "
                                 "fail the audit",
                    "now": (
                        "the seed set is checked against the S1C plan seeds "
                        f"{plan_label(policy)} and any deviation fails the audit"
                    ),
                    "ok": not policy["missing_from_plan"] and not policy["unexpected"],
                },
                {
                    "id": "dev_leak_into_wp05",
                    "rejection": "dev seeds entering training would corrupt the WP05 "
                                 "development evaluation",
                    "now": (
                        "no dev (1000-1099) or confirm (60000-60199) seed is selected; "
                        f"{len(input_dev_entries)} non-train entries were found in the "
                        "inputs and none of them was selected"
                    ),
                    "ok": all(not entry["selected"] for entry in input_dev_entries),
                },
                {
                    "id": "passed_without_policy",
                    "rejection": "against_s1.passed=true stood even though the protocol "
                                 "identity did not hold",
                    "now": (
                        "passed requires the coverage verdict AND the seed policy AND every "
                        "integrity check; status "
                        f"{verdict['status']} is derived from those three, never from the "
                        "decision count alone"
                    ),
                    "ok": True,
                },
            ],
        },
        "not_claimed": [
            "not a training run: nothing was fitted, trained or evaluated here",
            "not a new collection: this audit only reads the shards WP03.1a and WP03.1c "
            "collected",
            "not D410-MULTI: the set is stage 0 only",
            "verified_alive is the WP02.4 calibrated model-consistency verdict, not a "
            "survival guarantee; unknown rows are never used as negative samples",
            "no synthetic padding, no duplicated decision row and no reused observation: "
            "every decision maps to one stored obs-v3 row",
        ],
        "passed": bool(verdict["passed"]),
        "status": verdict["status"],
        "reasons": reasons,
    }
    payload["shortfall_decisions"] = shortfall_decisions
    payload["shortfall_seeds"] = shortfall_seeds
    payload["tool"]["wall_s"] = round(time.time() - began, 3)
    return payload


def plan_label(policy: Mapping[str, Any]) -> str:
    """``1-20`` for the S1C plan seeds (used in prose, never in a check)."""
    plan = list(policy["policy"]["plan_seeds"])
    return f"{plan[0]}-{plan[-1]}"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="v410_s1c_audit",
        description=(
            "WP03.1c: merge the WP03.1a (train seeds 1-8) and WP03.1c (train seeds 9-20) "
            "calibrated shards and audit D410-S1 against the coverage targets AND the "
            "train/dev/confirm seed policy (no collection, no training)"
        ),
    )
    parser.add_argument(
        "--existing-manifest",
        default="Document/Update/Alpha/v4.1.0/evidence/WP03/relabel_manifest.json",
        help="WP03.1a calibrated relabel manifest (default: WP03 evidence)",
    )
    parser.add_argument(
        "--new-manifest",
        default="Document/Update/Alpha/v4.1.0/evidence/WP03/s1c_relabel.json",
        help="WP03.1c calibrated relabel manifest (default: WP03 evidence)",
    )
    parser.add_argument(
        "--out",
        default="Document/Update/Alpha/v4.1.0/evidence/WP03/s1c_full_audit.json",
        help="audit output path (default: WP03 evidence)",
    )
    parser.add_argument("--hash-obs", action=argparse.BooleanOptionalAction, default=True,
                        help="hash every obs plane and compare with shard.json (default: on)")
    parser.add_argument("--quiet", action="store_true", help="suppress progress lines")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    command = list(sys.argv if argv is None else ["tools/rl/v410_s1c_audit.py", *argv])

    def log(message: str) -> None:
        print(f"[s1c] {message}", file=sys.stderr, flush=True)

    try:
        audit = build_audit(
            existing_manifest=args.existing_manifest,
            new_manifest=args.new_manifest,
            hash_obs=bool(args.hash_obs),
            command=command,
        )
    except S1CAuditError as exc:
        print(f"v410_s1c_audit: {exc}", file=sys.stderr, flush=True)
        return EXIT_INPUT_ERROR
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(audit, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if not args.quiet:
        for record in audit["shards"]:
            log(f"{record['shard']}: seed {record['seed']} decisions {record['decisions']} "
                f"alive {record['alive']} dead {record['dead']} unknown {record['unknown']}")
    summary = {
        "out": str(out),
        "shards": audit["shard_count"],
        "decisions": audit["total_decisions"],
        "unique_seeds": audit["unique_seeds"],
        "seeds": audit["seeds"],
        "seed_policy_passed": audit["seed_policy"]["passed"],
        "dev_overlap": audit["seed_policy"]["dev_overlap"],
        "confirm_overlap": audit["seed_policy"]["confirm_overlap"],
        "rejected_seeds": audit["seed_policy"]["rejected_seeds"],
        "observations_present": audit["observations_present"],
        "duplicate_decision_keys": audit["duplicate_decision_keys"],
        "alive": audit["alive"],
        "dead": audit["dead"],
        "unknown": audit["unknown"],
        "shortfall_decisions": audit["shortfall_decisions"],
        "shortfall_seeds": audit["shortfall_seeds"],
        "coverage_status": audit["against_s1"]["status"],
        "status": audit["status"],
        "passed": audit["passed"],
        "reasons": audit["reasons"][:10],
    }
    print(json.dumps(summary, ensure_ascii=False))
    return EXIT_OK if audit["passed"] else EXIT_NOT_PASSED


if __name__ == "__main__":
    raise SystemExit(main())
