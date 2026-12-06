"""Read-only v3.7.6 exact-capture inventory, not a real-training gate.

Capture validation reuses exact_audit. No real label/event acceptance schema or
independent replay-group certification is implemented here: these remain
``not_run`` even if an input manifest says ``passed``. Windows/frame windows
are never counted as independent episodes. No game is opened.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path

from . import frame_proof
from .exact_audit import ExactAuditError, audit_exact_dataset

SCHEMA = "v376-tactical-readiness/1"


def _json_object(path: Path, root: Path) -> dict:
    # Do not follow a manifest symlink outside the supplied raw directory.
    path.resolve().relative_to(root)
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"{path.name}: expected a JSON object")
    return value


def _optional_manifest(root: Path, names: tuple[str, ...]) -> dict:
    found = []
    for name in names:
        path = root / name
        if not path.exists() and not path.is_symlink():
            continue
        item = {"path": name, "schema": None}
        try:
            item["schema"] = _json_object(path, root).get("schema")
        except (OSError, ValueError, TypeError) as exc:
            item["error"] = str(exc)
        found.append(item)
    return {
        "present": bool(found), "manifests": found,
        "status": "not_run", "passed": None, "trusted_schema": False,
        "reason": "Real label/event schema acceptance is not implemented; input status/passed claims are not evidence.",
    }


def assess_readiness(raw: Path | str, *, deep: bool = False) -> dict:
    """Inventory one exact raw capture without writing to it.

    Invalid/missing evidence is reported as blockers rather than readiness.
    ``capture_ready`` only means the selected upstream audit succeeded; it is
    not proof of real labels, independent episodes or training readiness.
    """
    root = Path(raw).resolve()
    blockers: list[dict] = []
    audit = {"status": "failed", "deep": bool(deep), "summary": None}
    frames: list[int] = []
    stages: Counter = Counter()
    try:
        if not root.is_dir():
            raise ValueError(f"Raw directory does not exist: {root}")
        manifest = _json_object(root / frame_proof.PROOF_MANIFEST_NAME, root)
        rows_path = root / frame_proof.PROOF_ROWS_NAME
        rows_path.resolve().relative_to(root)
        with rows_path.open(encoding="utf-8") as handle:
            for number, line in enumerate(handle, 1):
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError(f"proof row {number}: expected object")
                checks = row.get("checks")
                if not isinstance(checks, dict) or any(
                    checks.get(key) is not True for key in frame_proof.REQUIRED_CHECKS
                ):
                    raise ValueError(f"proof row {number}: checks must be literal JSON true, not status strings")
                logic = row.get("logicFrame")
                if type(logic) is not int or logic < 0:
                    raise ValueError(f"proof row {number}: invalid logicFrame")
                frames.append(logic)
                summary = row.get("stateSummary")
                stage = summary.get("stage") if isinstance(summary, dict) else None
                if isinstance(stage, (int, float)) and not isinstance(stage, bool) and stage >= 0 and float(stage).is_integer():
                    stages[str(int(stage))] += 1
                else:
                    stages["unknown"] += 1
        if manifest.get("invalidExact") is not False:
            raise ValueError("invalidExact must be literal JSON false")
        audit["summary"] = audit_exact_dataset(root, deep=deep, expect_exact=True, require_proof=True)
        audit["status"] = "passed"
    except (ExactAuditError, OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError) as exc:
        audit["error"] = str(exc)
        blockers.append({"code": "exact_audit_failed", "message": str(exc)})

    deltas = [b - a for a, b in zip(frames, frames[1:])]
    labels = _optional_manifest(root, ("labels-manifest.json", "label-manifest.json", "labels/manifest.json", "labels.json"))
    events = _optional_manifest(root, ("events-manifest.json", "event-manifest.json", "events/manifest.json", "events.json"))
    for name, evidence in (("labels", labels), ("events", events)):
        if not evidence["present"]:
            blockers.append({"code": f"{name}_missing", "message": f"No {name} manifest found."})
        blockers.append({"code": f"{name}_acceptance_not_implemented", "message": evidence["reason"]})
    count = 1 if root.is_dir() else 0
    blockers.append({"code": "independent_groups_insufficient", "observed": count,
                     "minimum_required": 2,
                     "message": "One supplied raw directory is at most one capture/replay group; windows, shards, stages and input group claims do not establish independent episodes."})
    return {
        "schema": SCHEMA, "raw": str(root), "read_only": True,
        "capture_ready": audit["status"] == "passed", "real_training_ready": False,
        "exact_audit": audit,
        "logic_frames": {"observed_rows": len(frames), "first": frames[0] if frames else None,
                         "last": frames[-1] if frames else None,
                         "interval_count": len(deltas), "interval_histogram": dict(sorted(Counter(map(str, deltas)).items())),
                         "min_interval": min(deltas) if deltas else None,
                         "max_interval": max(deltas) if deltas else None,
                         "duplicate_intervals": sum(d == 0 for d in deltas),
                         "backwards_intervals": sum(d < 0 for d in deltas),
                         "coverage_status": "audited" if audit["status"] == "passed" else "unverified_partial"},
        "stage_histogram": dict(sorted(stages.items())),
        "source_groups": {"count": count, "unit": "capture/replay", "basis": "single_raw_directory",
                          "independence_validation": "not_run", "windows_are_episodes": False},
        "labels": labels, "events": events, "blockers": blockers,
        "limitations": ["Real label/event acceptance is not implemented; real_training_ready is always false.",
                        "Structural exact audit is not deep byte/build verification unless deep=true.",
                        "This inventory does not change any existing training gate."],
    }


def write_readiness(report: dict, out: Path | str) -> Path:
    """Create a new output directory and readiness.json; never overwrite.

    Output is forbidden inside raw, preserving the read-only input contract.
    Directory creation with exist_ok=False also refuses races/existing paths.
    """
    target = Path(out).absolute()
    raw = Path(report["raw"]).resolve()
    if target.resolve() == raw or raw in target.resolve().parents:
        raise ValueError("Output directory must be outside the raw directory")
    # Serialize before creating anything, so a bad report does not leave output.
    text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    target.mkdir(parents=True, exist_ok=False)
    path = target / "readiness.json"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
    return path


__all__ = ["SCHEMA", "assess_readiness", "write_readiness"]
