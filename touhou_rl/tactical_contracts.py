"""Shared contracts for v3.7.5/v3.7.6: statuses, exit codes and task reports.

WP3's job is to stop every work package from inventing its own report fields.
This module is the first slice: the status vocabulary frozen by
``01-统一契约与验收协议.md`` §3 and the ``v375-task-report/1`` structure from §4,
with pure validation and serialisation (no game, no torch, no filesystem side
effects beyond the explicit write helpers).

Deliberately *not* here yet: event / label / proposal / execution-receipt / trace
contracts.  Those depend on WP2's F2 pre-registration freezing the label fields
(``03-F2标签与数据审计任务书.md`` §3); they are the next slice so that schema and
pre-registration are written together instead of guessed.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Iterable, Mapping

# ---------------------------------------------------------------------------
# Frozen vocabulary (01 §3)
# ---------------------------------------------------------------------------
EXECUTION_STATUSES = ("not_started", "running", "finished", "blocked")
GATE_STATUSES = ("passed", "failed", "not_run", "blocked", "void")
OUTCOMES = ("overfit", "not_learned", "not_supported", "invalid_exact")
EVIDENCE_KINDS = (
    "engineering",
    "synthetic_diagnostic",
    "real_capture",
    "real_training",
    "live_exploratory",
    "live_confirmatory",
)
GATE_IDS = ("G0", "G1", "G2", "G3", "G4", "G5", "G6", "G7")
DOMAINS = ("engineering", "synthetic", "real")

#: ``domain`` is not free-form next to ``evidence_kind``: engineering output may
#: never stand in for a real-domain gate, synthetic diagnostics may never stand in
#: for G4/real, and real evidence must say it is real (01 §3, 验收标准 §1).
DOMAIN_FOR_EVIDENCE = {
    "engineering": "engineering",
    "synthetic_diagnostic": "synthetic",
    "real_capture": "real",
    "real_training": "real",
    "live_exploratory": "real",
    "live_confirmatory": "real",
}

#: Exit codes frozen by 01 §5.  ``pytest`` keeps its own codes and the outer
#: report records the raw value.
EXIT_OK = 0
EXIT_INTERNAL = 1
EXIT_INVALID = 2
EXIT_BLOCKED = 3
EXIT_GATE_FAILED = 4

REPORT_SCHEMA = "v375-task-report/1"
REPORT_FIELDS = (
    "schema",
    "run_id",
    "work_package",
    "task_ids",
    "execution_status",
    "gate_status",
    "evidence_kind",
    "gate_id",
    "domain",
    "reason_code",
    "identity",
    "commands",
    "artifacts",
    "metrics",
    "limitations",
    "next_action",
)
IDENTITY_FIELDS = ("git_head", "dirty_diff_sha256", "config_sha256")

# Optional fields never become required for historical v375-task-report/1 reports.
OPTIONAL_REPORT_FIELDS = ("outcome",)

# Engineering sub-gates remain valid at every stage, without claiming real
# capability. Real verdicts must use evidence appropriate to that stage.
EVIDENCE_FOR_GATE = {
    "G0": ("engineering",),
    "G1": ("engineering",),
    "G2": ("engineering", "real_capture"),
    "G3": ("engineering", "synthetic_diagnostic", "real_capture"),
    "G4": ("engineering", "synthetic_diagnostic", "real_training"),
    "G5": ("engineering", "synthetic_diagnostic", "real_training"),
    "G6": ("engineering", "live_exploratory"),
    "G7": ("engineering", "live_confirmatory"),
}

_RUN_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_WINDOWS_RESERVED = re.compile(r"(?:CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9])(?:\..*)?", re.IGNORECASE)
_WORK_PACKAGE = re.compile(r"^WP[0-9]+(?:/[0-9]+)?$")
_TASK_ID = re.compile(r"^U[0-9]{2}-[0-9]{2}$")
_REASON_CODE = re.compile(r"^[a-z][a-z0-9_]*$")
_GIT_HEAD = re.compile(r"^[0-9a-f]{40}$")


class ContractError(ValueError):
    """A contract violation that must not be silently repaired."""


# ---------------------------------------------------------------------------
# Report validation
# ---------------------------------------------------------------------------
def _problem(problems: list[str], message: str) -> None:
    problems.append(message)


def _check_relative_path(problems: list[str], field: str, value: object) -> None:
    if not isinstance(value, str) or not value or "\x00" in value:
        _problem(problems, f"{field} must be a non-empty path string without NUL")
        return
    text = value
    # Windows quirk: Path("/abs/x") is not "absolute" without a drive, so the
    # leading separator and the drive prefix are checked explicitly.
    if text.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", text):
        _problem(problems, f"{field} must be relative to the report root: {text}")
        return
    candidate = Path(text.replace("\\", "/"))
    parts = [part for part in candidate.parts if part not in ("", ".")]
    if ".." in parts:
        _problem(problems, f"{field} escapes the report root: {text}")


def _lower_sha(problems: list[str], field: str, value: object) -> str | None:
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        _problem(problems, f"{field} must be 64 lower-case hex characters without whitespace")
        return None
    return value


def validate_report(payload: Mapping[str, object], *, check_paths: bool = True) -> list[str]:
    """Return every contract problem with ``payload`` (empty == valid).

    Structural only: it never reads the artifacts.  Use
    :func:`verify_artifacts` when the files are on this machine. ``outcome`` is
    optional (omitted/null preserves historical reports); overfit, not_learned
    and invalid_exact require finished/failed, while not_supported also allows
    finished/not_run. Passed/failed reports require finished execution and
    non-empty commands/artifacts. Engineering sub-gates remain distinct from
    real capability verdicts.
    """
    problems: list[str] = []
    if not isinstance(payload, Mapping):
        return ["report must be an object"]
    missing = [name for name in REPORT_FIELDS if name not in payload]
    extra = sorted((name for name in payload if name not in REPORT_FIELDS + OPTIONAL_REPORT_FIELDS), key=repr)
    if missing:
        _problem(problems, f"missing fields: {missing}")
    if extra:
        _problem(problems, f"unknown fields: {extra}")
    if missing:
        return problems

    if payload.get("schema") != REPORT_SCHEMA:
        _problem(problems, f"schema must be {REPORT_SCHEMA!r}")
    run_id = payload.get("run_id")
    if (not isinstance(run_id, str) or not _RUN_ID.fullmatch(run_id)
            or run_id.endswith(".") or _WINDOWS_RESERVED.fullmatch(run_id)):
        _problem(problems, f"run_id is not directory-safe: {run_id!r}")
    work_package = payload.get("work_package")
    if not isinstance(work_package, str) or not _WORK_PACKAGE.fullmatch(work_package):
        _problem(problems, f"work_package must look like 'WP1': {work_package!r}")

    task_ids = payload.get("task_ids")
    if not isinstance(task_ids, list) or not task_ids:
        _problem(problems, "task_ids must be a non-empty list")
    else:
        invalid = [task for task in task_ids if not isinstance(task, str) or not _TASK_ID.fullmatch(task)]
        if invalid:
            _problem(problems, f"task_ids must look like 'U01-02': {invalid[:3]}")

    execution_status = payload.get("execution_status")
    if execution_status not in EXECUTION_STATUSES:
        _problem(problems, f"execution_status {execution_status!r} not in {EXECUTION_STATUSES}")
    gate_status = payload.get("gate_status")
    if gate_status not in GATE_STATUSES:
        _problem(problems, f"gate_status {gate_status!r} not in {GATE_STATUSES}")
    evidence_kind = payload.get("evidence_kind")
    if evidence_kind not in EVIDENCE_KINDS:
        _problem(problems, f"evidence_kind {evidence_kind!r} not in {EVIDENCE_KINDS}")
    gate_id = payload.get("gate_id")
    if gate_id not in GATE_IDS:
        _problem(problems, f"gate_id {gate_id!r} not in {GATE_IDS}")
    domain = payload.get("domain")
    if domain not in DOMAINS:
        _problem(problems, f"domain {domain!r} not in {DOMAINS}")
    if isinstance(evidence_kind, str) and evidence_kind in DOMAIN_FOR_EVIDENCE and domain in DOMAINS:
        expected = DOMAIN_FOR_EVIDENCE[evidence_kind]
        if domain != expected:
            _problem(
                problems,
                f"evidence_kind {evidence_kind!r} belongs to domain {expected!r}, report says {domain!r} "
                "(engineering output may not stand in for a real gate)",
            )

    if gate_status in ("passed", "failed"):
        if execution_status != "finished":
            _problem(problems, "passed/failed requires execution_status 'finished'")
        if isinstance(gate_id, str) and gate_id in EVIDENCE_FOR_GATE:
            if evidence_kind not in EVIDENCE_FOR_GATE[gate_id]:
                _problem(problems, f"evidence_kind {evidence_kind!r} is incompatible with gate {gate_id}")
        for field in ("commands", "artifacts"):
            if not isinstance(payload.get(field), list) or not payload[field]:
                _problem(problems, f"passed/failed requires non-empty {field}")

    outcome = payload.get("outcome")
    if outcome is not None:
        if outcome not in OUTCOMES:
            _problem(problems, f"outcome {outcome!r} not in {OUTCOMES}")
        else:
            allowed = ("failed", "not_run") if outcome == "not_supported" else ("failed",)
            if gate_status not in allowed or execution_status != "finished":
                _problem(problems, f"outcome {outcome!r} requires finished execution and gate_status in {allowed}")

    reason_code = payload.get("reason_code")
    if reason_code is not None:
        if not isinstance(reason_code, str) or not _REASON_CODE.fullmatch(reason_code):
            _problem(
                problems,
                f"reason_code must be a structured token like 'game_required', got {reason_code!r}",
            )
    if execution_status == "blocked" or gate_status == "blocked":
        if not reason_code:
            _problem(problems, "blocked requires a structured reason_code")
    elif gate_status in ("passed", "failed") and reason_code is not None:
        # A passing/failing gate may carry an outcome code, but a blocked-style
        # excuse must not ride along with a verdict.
        if str(reason_code) in ("game_required", "blocked"):
            _problem(problems, f"gate_status {gate_status!r} may not carry reason_code {reason_code!r}")

    identity = payload.get("identity")
    if not isinstance(identity, Mapping):
        _problem(problems, "identity must be an object")
    else:
        for field in IDENTITY_FIELDS:
            if field not in identity:
                _problem(problems, f"identity.{field} is missing")
        git_head = identity.get("git_head")
        if not isinstance(git_head, str) or not _GIT_HEAD.fullmatch(git_head):
            _problem(problems, f"identity.git_head must be 40 lower-case hex, got {git_head!r}")
        for field in ("dirty_diff_sha256", "config_sha256"):
            if field in identity:
                _lower_sha(problems, f"identity.{field}", identity[field])

    commands = payload.get("commands")
    if not isinstance(commands, list):
        _problem(problems, "commands must be a list")
    else:
        for index, command in enumerate(commands):
            if not isinstance(command, Mapping):
                _problem(problems, f"commands[{index}] must be an object")
                continue
            argv = command.get("argv")
            if not isinstance(argv, list) or not argv or not all(isinstance(arg, str) for arg in argv):
                _problem(problems, f"commands[{index}].argv must be a non-empty string list")
            if type(command.get("exit_code")) is not int:
                _problem(problems, f"commands[{index}].exit_code must be an integer")
            if check_paths:
                _check_relative_path(problems, f"commands[{index}].log_path", command.get("log_path"))

    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        _problem(problems, "artifacts must be a list")
    else:
        for index, artifact in enumerate(artifacts):
            if not isinstance(artifact, Mapping):
                _problem(problems, f"artifacts[{index}] must be an object")
                continue
            if check_paths:
                _check_relative_path(problems, f"artifacts[{index}].path", artifact.get("path"))
            _lower_sha(problems, f"artifacts[{index}].sha256", artifact.get("sha256"))

    if not isinstance(payload.get("metrics"), Mapping):
        _problem(problems, "metrics must be an object")
    limitations = payload.get("limitations")
    if not isinstance(limitations, list) or not all(isinstance(item, str) for item in limitations):
        _problem(problems, "limitations must be a list of strings")
    if not isinstance(payload.get("next_action"), str) or not payload["next_action"].strip():
        _problem(problems, "next_action must be a non-empty string")
    return problems


def canonical_report(payload: Mapping[str, object]) -> dict:
    """Validate and return a key-sorted copy; it never repairs violations.

    An upper-case SHA or an escaped path is a producer bug, so ``canonical_report``
    raises instead of silently normalising it: the report on disk must already be
    canonical.
    """
    problems = validate_report(payload)
    if problems:
        raise ContractError("report violates the contract:\n" + "\n".join(problems))
    return json.loads(json.dumps(dict(payload)))


def build_report(**fields) -> dict:
    """Validate the given fields and return a canonical report object."""
    payload = dict(fields)
    payload.setdefault("schema", REPORT_SCHEMA)
    return canonical_report(payload)


def report_sha256(payload_or_path) -> str:
    """SHA256 of the canonical (sorted, UTF-8) report bytes."""
    if isinstance(payload_or_path, (str, Path)):
        raw = Path(payload_or_path).read_bytes()
        return hashlib.sha256(raw).hexdigest()
    canonical = canonical_report(payload_or_path)
    text = json.dumps(canonical, ensure_ascii=False, indent=2, sort_keys=True)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_report(path: Path, payload: Mapping[str, object], *, overwrite: bool = False) -> Path:
    """Write a validated report atomically; refuse to replace existing output."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise ContractError(f"{path} already exists; write to a new run_id or pass overwrite=True")
    report = canonical_report(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


def load_report(path: Path) -> dict:
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    problems = validate_report(payload)
    if problems:
        raise ContractError(f"{path} violates the contract:\n" + "\n".join(problems))
    return payload


def verify_artifacts(payload: Mapping[str, object], root: Path) -> list[str]:
    """Check artifact structure, containment (including aliases), existence and SHA.

    This helper also accepts an artifact-only object; unrelated report fields are
    not required. No artifact outside the resolved root is read.
    """
    problems: list[str] = []
    if not isinstance(payload, Mapping):
        return ["report must be an object"]
    artifacts = payload.get("artifacts")
    if not isinstance(artifacts, list):
        return ["artifacts must be a list"]
    try:
        root = Path(root).resolve()
    except (OSError, ValueError, RuntimeError) as exc:
        return [f"invalid artifact root: {exc}"]
    for index, artifact in enumerate(artifacts):
        if not isinstance(artifact, Mapping):
            problems.append(f"artifacts[{index}] must be an object")
            continue
        relative = artifact.get("path")
        local: list[str] = []
        _check_relative_path(local, f"artifacts[{index}].path", relative)
        expected = _lower_sha(local, f"artifacts[{index}].sha256", artifact.get("sha256"))
        if local:
            problems.extend(local)
            continue
        try:
            target = (root / relative.replace("\\", "/")).resolve()
            if not target.is_relative_to(root):
                problems.append(f"artifact escapes the report root after resolve: {relative}")
                continue
            if not target.is_file():
                problems.append(f"artifact missing: {relative}")
                continue
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
        except (OSError, ValueError, RuntimeError) as exc:
            problems.append(f"artifact cannot be read: {relative}: {exc}")
            continue
        if actual != expected:
            problems.append(f"artifact changed: {relative}")
    return problems


def gate_exit_code(gate_status: str) -> int:
    """Map a gate verdict to the frozen CLI exit code (01 §5)."""
    if gate_status == "passed":
        return EXIT_OK
    if gate_status == "blocked":
        return EXIT_BLOCKED
    return EXIT_GATE_FAILED


__all__ = [
    "ContractError",
    "DOMAINS",
    "DOMAIN_FOR_EVIDENCE",
    "EVIDENCE_KINDS",
    "EXECUTION_STATUSES",
    "EXIT_BLOCKED",
    "EXIT_GATE_FAILED",
    "EXIT_INTERNAL",
    "EXIT_INVALID",
    "EXIT_OK",
    "GATE_IDS",
    "GATE_STATUSES",
    "OUTCOMES",
    "REPORT_FIELDS",
    "REPORT_SCHEMA",
    "build_report",
    "canonical_report",
    "gate_exit_code",
    "load_report",
    "report_sha256",
    "validate_report",
    "verify_artifacts",
    "write_report",
]
