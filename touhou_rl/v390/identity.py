"""Frozen identity of the v3.9.0 execution contract (``e0-protocol.json``).

Historically whole batches were voided by "the source we trained on was not the
source we described" and by "the evaluation metric quietly changed".  This module
makes the identity machine-checkable before the first real learning run:

* ``freeze_protocol`` writes the protocol once -- git/submodule/source/binary/
  asset/address identity, the runtime software (python/packages/cuda), the frozen
  budget, the task/data/metric/stop trees and a ``verdict`` block -- and refuses to
  overwrite it;
* ``verify`` re-hashes the five hard artefacts (fence exe, canonical exe, address
  table, the two play assets) and reports *soft* drift (git HEAD, dirty count,
  source snapshot) separately, because adding this batch's own source must not be
  mistaken for an identity failure; it is read-only and never edits the protocol;
* ``fill_unverified`` is the only way to replace the ``"unverified"`` sentinel,
  and it records the evidence hash, so an unmeasured field cannot be turned into a
  claimed value after the fact.  It refreshes ``verdict.unverified_fields`` but
  leaves the freeze-time ``hard``/``soft`` snapshot alone.

The environment facts (binaries/addresses) are taken from
``tools/rl/th08_environment.py --json`` rather than re-derived here.  That script
reports asset *sizes* only, so the two asset digests are computed locally by
:func:`file_sha256` and marked as such in the protocol.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Sequence

from .budget import LEDGER_SCHEMA, T0, TOTALS

PROTOCOL_SCHEMA: int = 1

#: Top-level keys of a frozen protocol (the contract the acceptance reads).
PROTOCOL_KEYS: tuple[str, ...] = (
    "schema", "created_at", "t0", "task", "data", "metrics", "stop",
    "identity", "budget", "verdict", "fills",
)

#: Blocks that must exist inside ``identity``.
IDENTITY_KEYS: tuple[str, ...] = (
    "git", "submodules", "environment", "python", "packages", "cuda",
)

LEDGER_PATH: str = "Document/Update/Alpha/v3.9.0/budget-ledger.jsonl"

SOURCE_GLOBS: tuple[str, ...] = (
    "touhou_rl/**/*.py",
    "tools/rl/v390_*.py",
    "third_party/th08/src/**/*.cpp",
    "third_party/th08/src/**/*.hpp",
)

UNVERIFIED: str = "unverified"

REQUIRED_NONEMPTY: tuple[str, ...] = (
    "task.game", "task.build", "task.difficulty", "task.team", "task.stage",
    "task.period_frames", "task.action_space", "task.actuation",
    "data.dev", "data.dev_status", "data.forbidden",
    "metrics.primary", "metrics.secondary", "metrics.effect_size",
    "metrics.forbidden_as_primary",
    "stop.conditions",
)

# An empty list is "not frozen yet" unless a ``fills`` record says it was
# deliberately measured as empty (the A4 audit may find no reusable demo data, and
# an empty audited dev set is a result, not a missing value).
EMPTY_LIST_OK_AFTER_FILL: bool = True

#: Trees that ``freeze_protocol`` stores and that ``verify`` inspects for sentinels.
TREES: tuple[str, ...] = ("task", "data", "metrics", "stop")

FENCE_EXE: str = "third_party/th08/build_fence/th08.exe"
CANONICAL_EXE: str = "third_party/th08/build/th08.exe"
ADDRESS_TABLE: str = "third_party/th08/build_fence/frame-fence-addresses.json"
ASSET_PATHS: dict[str, str] = {
    "th08.dat": "third_party/th08/build/play_fence/th08.dat",
    "thbgm.dat": "third_party/th08/build/play_fence/thbgm.dat",
}

#: check name -> path relative to the repository root (hard: any failure exits 2).
HARD_CHECKS: tuple[tuple[str, str], ...] = (
    ("binaries.fence.sha256", FENCE_EXE),
    ("binaries.canonical.sha256", CANONICAL_EXE),
    ("addresses.sha256", ADDRESS_TABLE),
    ("assets.th08.dat", ASSET_PATHS["th08.dat"]),
    ("assets.thbgm.dat", ASSET_PATHS["thbgm.dat"]),
)

#: Soft-drift check names (printed, never change the exit code).
SOFT_CHECKS: tuple[str, ...] = ("git.head", "git.status_count", "source_snapshot_sha256")

SUBMODULES: tuple[str, ...] = ("third_party/th08",)

ENVIRONMENT_SCRIPT: str = "tools/rl/th08_environment.py"
ENVIRONMENT_EXIT_CODES: tuple[int, ...] = (0, 2, 3)


class IdentityError(RuntimeError):
    """The identity cannot be frozen, cannot be checked, or the field is unverified."""


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def file_sha256(path: Path) -> str:
    """Lower-case SHA-256 of a file's bytes."""
    path = Path(path)
    if not path.is_file():
        raise IdentityError(f"missing file: {path}")
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _relative_posix(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.as_posix()


def tree_sha256(root: Path, globs: Sequence[str]) -> str:
    """SHA-256 over ``(posix relative path, file sha256)`` pairs, sorted by path.

    Glob order does not matter and duplicates collapse; content does.  An empty
    match set hashes the empty byte string.
    """
    root = Path(root)
    matched: dict[str, Path] = {}
    for pattern in globs:
        for path in root.glob(pattern):
            if path.is_file():
                matched[_relative_posix(root, path)] = path
    digest = hashlib.sha256()
    for relative in sorted(matched):
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(file_sha256(matched[relative]).encode("ascii"))
        digest.update(b"\n")
    return digest.hexdigest()


def _git(root: Path, *args: str) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(
            ["git", *args], cwd=str(root), capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=120,
        )
    except OSError as exc:
        raise IdentityError(f"cannot run git in {root}: {exc}") from exc


def git_identity(root: Path) -> dict:
    """``{'head', 'branch', 'status_count', 'status_sha256'}`` for the checkout."""
    root = Path(root)
    head = _git(root, "rev-parse", "HEAD")
    if head.returncode != 0:
        raise IdentityError(f"git rev-parse HEAD failed in {root}: {head.stderr.strip()}")
    branch = _git(root, "rev-parse", "--abbrev-ref", "HEAD")
    status = _git(root, "status", "--porcelain")
    if status.returncode != 0:
        raise IdentityError(f"git status --porcelain failed in {root}: {status.stderr.strip()}")
    lines = [line for line in status.stdout.splitlines() if line.strip()]
    return {
        "head": head.stdout.strip(),
        "branch": branch.stdout.strip() if branch.returncode == 0 else "",
        "status_count": len(lines),
        "status_sha256": hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest(),
    }


def submodule_identity(root: Path, path: str) -> dict:
    """``{'path', 'sha', 'dirty'}`` -- the recorded commit and whether the work tree diverges."""
    root = Path(root)
    sha = ""
    status = _git(root, "submodule", "status", "--", path)
    if status.returncode == 0:
        for line in status.stdout.splitlines():
            fields = line.strip().lstrip("+-U").split()
            if len(fields) >= 2 and fields[1].replace("\\", "/") == path.replace("\\", "/"):
                sha = fields[0]
                break
    if not sha:
        listing = _git(root, "ls-tree", "-d", "HEAD", "--", path)
        fields = listing.stdout.strip().split() if listing.returncode == 0 else []
        if len(fields) >= 3:
            sha = fields[2]
    if not sha:
        raise IdentityError(f"cannot resolve submodule identity for {path!r} in {root}")
    dirty = _git(root, "status", "--porcelain", "--", path)
    return {"path": path, "sha": sha, "dirty": bool(dirty.stdout.strip())}


def environment_identity(root: Path) -> dict:
    """Reuse ``tools/rl/th08_environment.py --json``: binaries, assets, addresses.

    Assets carry both the size the environment script reports and the SHA-256 this
    module computes (the script does not hash assets).
    """
    root = Path(root)
    script = root / ENVIRONMENT_SCRIPT
    if not script.is_file():
        raise IdentityError(f"missing environment script: {script}")
    try:
        proc = subprocess.run(
            [sys.executable, str(script), "--json", "--root", str(root)],
            cwd=str(root), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=1800,
        )
    except OSError as exc:
        raise IdentityError(f"cannot run {ENVIRONMENT_SCRIPT}: {exc}") from exc
    if proc.returncode not in ENVIRONMENT_EXIT_CODES:
        raise IdentityError(
            f"{ENVIRONMENT_SCRIPT} exited {proc.returncode}: {proc.stderr.strip()[:400]}"
        )
    try:
        facts = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        raise IdentityError(f"{ENVIRONMENT_SCRIPT} --json did not print JSON: {exc}") from exc
    if not isinstance(facts, dict):
        raise IdentityError(f"{ENVIRONMENT_SCRIPT} --json printed {type(facts).__name__}, not an object")

    reported_binaries = facts.get("binaries") if isinstance(facts.get("binaries"), dict) else {}
    binaries = {}
    for name in ("build", "fence", "target"):
        record = reported_binaries.get(name) if isinstance(reported_binaries.get(name), dict) else {}
        binaries[name] = {
            "path": str(record.get("path") or ""),
            "present": bool(record.get("present", False)),
            "bytes": int(record.get("bytes") or 0),
            "sha256": str(record.get("sha256") or "") or UNVERIFIED,
            "kind": str(record.get("kind") or ""),
        }

    template = facts.get("templates") if isinstance(facts.get("templates"), dict) else {}
    play_fence = template.get("play_fence") if isinstance(template.get("play_fence"), dict) else {}
    reported_bytes = play_fence.get("asset_bytes") if isinstance(play_fence.get("asset_bytes"), dict) else {}
    assets = {}
    for name, relative in ASSET_PATHS.items():
        path = root / relative
        present = path.is_file()
        size = reported_bytes.get(name)
        assets[name] = {
            "path": relative,
            "present": present,
            "bytes": int(size) if isinstance(size, int) else (path.stat().st_size if present else 0),
            "sha256": file_sha256(path) if present else UNVERIFIED,
        }

    fence = facts.get("fence_identity") if isinstance(facts.get("fence_identity"), dict) else {}
    addresses = {
        "path": str(fence.get("addressTable") or ADDRESS_TABLE),
        "sha256": str(fence.get("addressTableSha256") or "") or UNVERIFIED,
    }

    verdict = facts.get("verdict") if isinstance(facts.get("verdict"), dict) else {}
    dependencies = facts.get("dependencies") if isinstance(facts.get("dependencies"), dict) else {}
    return {
        "script": ENVIRONMENT_SCRIPT,
        "exit_code": int(verdict.get("exit_code", proc.returncode)),
        "checked_at": str(facts.get("checkedAt") or ""),
        "verdict": verdict,
        "binaries": binaries,
        "assets": assets,
        "addresses": addresses,
        "map_sha256": str(fence.get("mapSha256") or "") or UNVERIFIED,
        "python": str(facts.get("python") or ""),
        "packages": {name: dependencies.get(name) for name in sorted(dependencies)},
        "note": "binaries/addresses from the environment script; assets sha256 computed by v390/identity.py",
    }


def _write_new_json(path: Path, payload: dict) -> None:
    """Create ``path`` exclusively (never overwrite) and fsync it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    with path.open("x", encoding="utf-8") as handle:
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())


def _replace_json(path: Path, payload: dict) -> None:
    """Rewrite ``path`` atomically (temp file in the same directory, then replace)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    temporary = path.with_name(path.name + ".tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def freeze_protocol(root: Path, *, task: dict, data: dict, metrics: dict,
                    stop: dict, out: Path) -> dict:
    """Write the protocol once.  An existing ``out`` is an error, never an overwrite."""
    root = Path(root)
    out = Path(out)
    if out.exists():
        raise IdentityError(f"protocol already frozen, refusing to overwrite: {out}")
    protocol = {
        "schema": PROTOCOL_SCHEMA,
        "created_at": _now(),
        "t0": T0,
        "task": task,
        "data": data,
        "metrics": metrics,
        "stop": stop,
        "identity": _identity_block(root),
        "budget": budget_identity(),
        "verdict": {},
        "fills": [],
    }
    protocol["verdict"] = verdict_of(root, protocol)
    try:
        _write_new_json(out, protocol)
    except FileExistsError as exc:
        raise IdentityError(f"protocol already frozen, refusing to overwrite: {out}") from exc
    return protocol


def _identity_block(root: Path) -> dict:
    """git / submodule / source / environment identity plus the runtime software."""
    environment = environment_identity(root)
    packages = environment.pop("packages", {})
    reported_python = environment.pop("python", "")
    snapshot = tree_sha256(root, SOURCE_GLOBS)
    git = git_identity(root)
    git["source_snapshot_sha256"] = snapshot
    return {
        "git": git,
        "submodules": {path: submodule_identity(root, path) for path in SUBMODULES},
        "source_snapshot_sha256": snapshot,
        "environment": environment,
        "python": {
            "version": reported_python or sys.version.split()[0],
            "executable": sys.executable,
            "platform": sys.platform,
            "implementation": platform.python_implementation(),
        },
        "packages": dict(packages) if isinstance(packages, dict) else {},
        "cuda": cuda_identity(),
    }


def budget_identity() -> dict:
    """The frozen budget this protocol is spent against."""
    return {
        "totals": dict(TOTALS),
        "t0": T0,
        "source": "touhou_rl/v390/budget.py::TOTALS",
        "ledger": LEDGER_PATH,
        "ledger_schema": LEDGER_SCHEMA,
    }


CUDA_QUERY: tuple[str, ...] = (
    "nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader",
)


def cuda_identity() -> dict:
    """Read-only CUDA/driver identity (``nvidia-smi``); never allocates the GPU."""
    try:
        proc = subprocess.run(
            list(CUDA_QUERY), capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=120,
        )
    except OSError as exc:
        return {"available": False, "devices": [], "error": f"{type(exc).__name__}: {exc}"}
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip()
        return {"available": False, "devices": [], "error": detail[:200] or f"exit {proc.returncode}"}
    devices = []
    for line in proc.stdout.splitlines():
        fields = [field.strip() for field in line.split(",")]
        if len(fields) >= 3 and fields[0]:
            devices.append({
                "name": fields[0], "driver_version": fields[1], "memory_total": fields[2],
            })
    return {"available": bool(devices), "devices": devices, "error": ""}


def verdict_of(root: Path, protocol: dict) -> dict:
    """The ``verdict`` block written by ``freeze`` (``verify`` itself never writes)."""
    result = verify(root, protocol)
    return {
        "identity_verified": not result["hard"] and not result["unverified"],
        "unverified_fields": result["unverified"],
        "hard": result["hard"],
        "soft": result["soft"],
        "checked_at": _now(),
        "note": "written by freeze; hard/soft are the freeze-time snapshot",
    }


def refresh_verdict(protocol: dict) -> dict:
    """Recompute the fill-relevant part of ``verdict`` after a ``fill``."""
    previous = protocol.get("verdict") if isinstance(protocol.get("verdict"), dict) else {}
    pending = unverified_fields(protocol)
    hard = previous.get("hard") if isinstance(previous.get("hard"), list) else []
    soft = previous.get("soft") if isinstance(previous.get("soft"), list) else []
    return {
        "identity_verified": not hard and not pending,
        "unverified_fields": pending,
        "hard": hard,
        "soft": soft,
        "checked_at": _now(),
        "note": "refreshed by fill; hard/soft are the freeze-time snapshot",
    }


def load_protocol(path: Path) -> dict:
    """Read and structurally validate a protocol file."""
    path = Path(path)
    if not path.is_file():
        raise IdentityError(f"protocol not found: {path}")
    try:
        protocol = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise IdentityError(f"protocol is not JSON: {path} ({exc})") from exc
    if not isinstance(protocol, dict):
        raise IdentityError(f"protocol must be a JSON object: {path}")
    schema = protocol.get("schema")
    if schema != PROTOCOL_SCHEMA:
        raise IdentityError(f"protocol schema {schema!r} is not {PROTOCOL_SCHEMA}")
    missing = [name for name in PROTOCOL_KEYS if name not in protocol]
    if missing:
        raise IdentityError(f"protocol is missing top-level key(s): {', '.join(missing)}")
    missing = [name for name in TREES if not isinstance(protocol.get(name), dict)]
    if missing:
        raise IdentityError(f"protocol is missing tree(s): {', '.join(missing)}")
    identity = protocol.get("identity")
    if not isinstance(identity, dict):
        raise IdentityError("protocol is missing the identity block")
    missing = [name for name in IDENTITY_KEYS if not isinstance(identity.get(name), dict)]
    if missing:
        raise IdentityError(f"protocol identity is missing block(s): {', '.join(missing)}")
    if not isinstance(protocol.get("fills"), list):
        raise IdentityError("protocol field 'fills' is not a list")
    return protocol


def _resolve(protocol: dict, path: str) -> tuple[bool, object]:
    node: object = protocol
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return False, None
        node = node[part]
    return True, node


def _filled_fields(protocol: dict) -> set[str]:
    fills = protocol.get("fills")
    fields: set[str] = set()
    if isinstance(fills, list):
        for record in fills:
            if isinstance(record, dict) and isinstance(record.get("field"), str):
                fields.add(record["field"])
    return fields


def is_unfilled(value: object, *, filled: bool = False) -> bool:
    """Is ``value`` still a "not measured yet" sentinel?

    ``"unverified"`` and ``""`` are always sentinels.  An empty list is a sentinel
    unless a ``fills`` record exists for that field (see ``EMPTY_LIST_OK_AFTER_FILL``).
    Other empty containers are sentinels too.
    """
    if isinstance(value, str):
        return value == UNVERIFIED or value == ""
    if isinstance(value, list):
        return not value and not (EMPTY_LIST_OK_AFTER_FILL and filled)
    if isinstance(value, dict):
        return not value
    return False


def unverified_fields(protocol: dict) -> list[str]:
    """Sorted dotted paths of REQUIRED_NONEMPTY fields that are still unmeasured."""
    filled = _filled_fields(protocol)
    pending: list[str] = []
    for path in REQUIRED_NONEMPTY:
        found, value = _resolve(protocol, path)
        if not found or is_unfilled(value, filled=path in filled):
            pending.append(path)
    return sorted(pending)


def _recorded_sha(protocol: dict, name: str) -> str:
    identity = protocol.get("identity") if isinstance(protocol.get("identity"), dict) else {}
    environment = identity.get("environment")
    scope = environment if isinstance(environment, dict) else identity
    container: object
    if name == "binaries.fence.sha256":
        container = scope.get("binaries")
        container = container.get("fence") if isinstance(container, dict) else None
    elif name == "binaries.canonical.sha256":
        container = scope.get("binaries")
        container = container.get("build") if isinstance(container, dict) else None
    elif name == "addresses.sha256":
        container = scope.get("addresses")
    elif name.startswith("assets."):
        container = scope.get("assets")
        container = container.get(name.split(".", 1)[1]) if isinstance(container, dict) else None
    else:  # pragma: no cover - the table above is closed
        raise IdentityError(f"unknown hard check: {name}")
    if not isinstance(container, dict):
        return ""
    sha = container.get("sha256")
    if not isinstance(sha, str) or sha == UNVERIFIED:
        return ""
    return sha


def verify(root: Path, protocol: dict) -> dict:
    """Re-check the frozen identity.

    Returns ``{'hard', 'soft', 'unverified', 'checks'}``.  ``hard`` holds the names
    of failed hard checks (the caller must exit 2), ``soft`` the drifted
    bookkeeping checks (printed, exit code unchanged), ``unverified`` the sorted
    required fields that are still sentinels (caller exits 3 while non-empty).
    """
    root = Path(root)
    checks: list[dict] = []
    hard: list[str] = []
    soft: list[str] = []

    for name, relative in HARD_CHECKS:
        recorded = _recorded_sha(protocol, name)
        try:
            actual = file_sha256(root / relative)
        except IdentityError:
            actual = ""
        if not recorded:
            ok, detail = False, f"{relative} protocol=<no measured sha256>"
        elif not actual:
            ok, detail = False, f"{relative} missing protocol={recorded[:16]}"
        elif actual == recorded:
            ok, detail = True, f"{relative} sha256={actual[:16]}"
        else:
            ok, detail = False, f"{relative} protocol={recorded[:16]} actual={actual[:16]}"
        checks.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            hard.append(name)

    identity = protocol.get("identity") if isinstance(protocol.get("identity"), dict) else {}
    recorded_git = identity.get("git") if isinstance(identity.get("git"), dict) else {}
    git_error = ""
    current_git: dict = {}
    try:
        current_git = git_identity(root)
    except IdentityError as exc:
        git_error = str(exc)

    recorded_head = str(recorded_git.get("head") or "")
    actual_head = str(current_git.get("head") or "")
    if git_error:
        head_ok, head_detail = False, git_error
    else:
        head_ok = bool(recorded_head) and recorded_head == actual_head
        head_detail = f"protocol={recorded_head[:12]} actual={actual_head[:12]}"
    checks.append({"name": "git.head", "ok": head_ok, "detail": head_detail})
    if not head_ok:
        soft.append("git.head")

    recorded_count = recorded_git.get("status_count")
    actual_count = current_git.get("status_count")
    count_ok = recorded_count == actual_count and isinstance(recorded_count, int)
    checks.append({
        "name": "git.status_count",
        "ok": count_ok,
        "detail": f"protocol={recorded_count} actual={actual_count}",
    })
    if not count_ok:
        soft.append("git.status_count")

    recorded_snapshot = str(identity.get("source_snapshot_sha256") or "")
    if not recorded_snapshot:
        recorded_snapshot = str(recorded_git.get("source_snapshot_sha256") or "")
    try:
        actual_snapshot = tree_sha256(root, SOURCE_GLOBS)
        snapshot_error = ""
    except IdentityError as exc:  # pragma: no cover - a file vanished mid-walk
        actual_snapshot, snapshot_error = "", str(exc)
    if snapshot_error:
        snapshot_ok, snapshot_detail = False, snapshot_error
    else:
        snapshot_ok = bool(recorded_snapshot) and recorded_snapshot == actual_snapshot
        snapshot_detail = f"protocol={recorded_snapshot[:16]} actual={actual_snapshot[:16]}"
    checks.append({"name": "source_snapshot_sha256", "ok": snapshot_ok, "detail": snapshot_detail})
    if not snapshot_ok:
        soft.append("source_snapshot_sha256")

    return {
        "hard": hard,
        "soft": soft,
        "unverified": unverified_fields(protocol),
        "checks": checks,
    }


def fill_unverified(path: Path, *, field: str, value, evidence: Path) -> dict:
    """Replace one ``"unverified"`` sentinel and record the evidence hash."""
    path = Path(path)
    protocol = load_protocol(path)
    if not isinstance(field, str) or not field:
        raise IdentityError(f"field must be a dotted path, got {field!r}")
    parts = field.split(".")
    if any(not part for part in parts):
        raise IdentityError(f"field must be a dotted path, got {field!r}")
    parent: object = protocol
    for part in parts[:-1]:
        if not isinstance(parent, dict) or part not in parent:
            raise IdentityError(f"unknown field: {field}")
        parent = parent[part]
    if not isinstance(parent, dict) or parts[-1] not in parent:
        raise IdentityError(f"unknown field: {field}")
    current = parent[parts[-1]]
    if current != UNVERIFIED:
        raise IdentityError(
            f"field {field} is {current!r}, not {UNVERIFIED!r}: frozen values cannot be rewritten"
        )
    digest = file_sha256(Path(evidence))
    parent[parts[-1]] = value
    fills = protocol.setdefault("fills", [])
    if not isinstance(fills, list):
        raise IdentityError("protocol field 'fills' is not a list")
    fills.append({"field": field, "value": value, "evidence_sha256": digest, "at": _now()})
    protocol["verdict"] = refresh_verdict(protocol)
    _replace_json(path, protocol)
    return protocol
