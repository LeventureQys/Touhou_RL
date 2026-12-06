"""v4.1.0 evidence and state helpers (WP00 minimum).

The module is intentionally small and fail-closed:

* :func:`probe_environment` only observes the machine; it never launches the
  game, trains, collects data or opens sealed assets.
* :func:`check_wp00` validates ``evidence/WP00/assets.json``.  A missing or
  invalid evidence asset exits with 3; an unavailable environment/external
  resource exits with 4.  ``skip`` is never a pass.
* :func:`load_state` validates the execution ledger; a missing or corrupt
  ledger is an error, not an implicit "not started".
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_EVIDENCE = 3
EXIT_ENVIRONMENT = 4
EXIT_EXECUTION = 5
EXIT_BUDGET = 6

ASSETS_SCHEMA = "v410-wp00-assets/1"
RESUMMED_SCHEMA = "v410-wp00-resummed/1"
STATE_SCHEMA = "v410-execution-state/1"
PREFLIGHT_SCHEMA = "v410-preflight/1"

VALID_STATUSES = ("verified", "missing", "invalid")
VALID_GATE_STATES = (
    "not_started",
    "in_progress",
    "passed",
    "failed_valid",
    "invalid",
    "blocked",
    "budget_limited",
)
VALID_OBJECTIVE_STATES = ("not_started", "active", "complete", "blocked", "budget_limited")

#: Assets WP00 must account for.  ``kind`` decides which exit code a missing
#: asset produces: environment/external -> 4, evidence -> 3.
REQUIRED_ASSETS: dict[str, str] = {
    "spec_v410": "evidence",
    "windows_checkout": "evidence",
    "wsl_checkout": "evidence",
    "engine_rl_v3": "environment",
    "engine_rl_laser": "environment",
    "retail_original": "environment",
    "d1_dataset": "evidence",
    "d1_full_gate": "evidence",
    "v3_bc1": "evidence",
    "v3_bc2": "evidence",
    "v3_full": "evidence",
    "m1": "evidence",
    "human_reference": "evidence",
    "g1_s1n_runs": "evidence",
    "g1_psn_runs": "evidence",
    "python_env": "environment",
}


class EvidenceError(RuntimeError):
    """Raised when evidence or the state ledger cannot be trusted."""


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def local_now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(char in "0123456789abcdef" for char in value)
    )


def atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def append_jsonl(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(dict(record), ensure_ascii=False)
    with path.open("a", encoding="utf-8", newline="\n") as handle:
        handle.write(line + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def load_json(path: Path) -> Any:
    if not path.exists():
        raise EvidenceError(f"{path}: missing")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EvidenceError(f"{path}: cannot parse ({exc})") from exc


def _run(argv: list[str], *, timeout: float = 30.0) -> dict[str, Any]:
    """Run a fixed argv (never a shell string) and return a probe record."""
    try:
        completed = subprocess.run(
            argv,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return {
            "argv": argv,
            "exit_code": completed.returncode,
            "stdout": completed.stdout.strip(),
            "stderr": completed.stderr.strip()[-4000:],
        }
    except (OSError, subprocess.SubprocessError) as exc:
        return {"argv": argv, "exit_code": None, "error": f"{type(exc).__name__}: {exc}"}


def _git_head(repo: Path) -> str | None:
    result = _run(["git", "-C", str(repo), "rev-parse", "HEAD"])
    return result["stdout"] if result["exit_code"] == 0 else None


def _git_dirty_count(repo: Path) -> int | None:
    result = _run(["git", "-C", str(repo), "status", "--porcelain"])
    if result["exit_code"] != 0:
        return None
    return len([line for line in result["stdout"].splitlines() if line.strip()])


def _wsl_probe(distro: str) -> dict[str, Any]:
    # Fixed command text: no untrusted value is interpolated.
    script = (
        "cd /root/Touhou_RL && "
        "git rev-parse HEAD && "
        "sha256sum third_party/th08-rl/build/rl_v3/th08-modern && "
        "ls -l third_party/th08-rl/build/rl_v3/th08-modern"
    )
    result = _run(["wsl.exe", "-d", distro, "--", "bash", "-lc", script], timeout=60.0)
    lines = [line.strip() for line in result.get("stdout", "").splitlines() if line.strip()]
    return {
        "probe": result,
        "head": lines[0] if len(lines) >= 1 else None,
        "engine_sha256": lines[1].split()[0] if len(lines) >= 2 and lines[1] else None,
        "engine_listing": lines[2] if len(lines) >= 3 else None,
    }


def _python_probe() -> dict[str, Any]:
    info: dict[str, Any] = {
        "executable": sys.executable,
        "version": sys.version.split()[0],
        "torch": None,
        "cuda_available": None,
        "gpu": None,
        "error": None,
    }
    try:
        import torch  # noqa: PLC0415  (probe only)

        info["torch"] = getattr(torch, "__version__", None)
        info["cuda_available"] = bool(torch.cuda.is_available())
        info["gpu"] = (
            torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
        )
    except Exception as exc:  # pragma: no cover - environment dependent
        info["error"] = f"{type(exc).__name__}: {exc}"
    return info


def default_paths(repo_root: Path) -> dict[str, Any]:
    return {
        "repo_root": str(repo_root),
        "wsl_distro": "Ubuntu",
        "wsl_repo": "/root/Touhou_RL",
        "engine": "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
        "engine_laser": "/root/Touhou_RL/third_party/th08-rl/build/rl_laser/th08-modern",
        "retail_original": str(repo_root / "third_party" / "th08" / "resources" / "th08.exe"),
        "d1_dir": str(repo_root / ".tmp_v400_d1" / "d1"),
        "checkpoints_dir": str(repo_root / ".tmp_v400_p3v3"),
        "obsv2_arms": str(repo_root / ".tmp_v400_obsv2" / "arms"),
        "data_root": str(repo_root / ".tmp_v410_data"),
        "unresolved": [],
    }


def load_local_config(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = load_json(path)
    if not isinstance(payload, dict):
        raise EvidenceError(f"{path}: local config must be a JSON object")
    return payload


def probe_environment(
    repo_root: Path,
    *,
    local: Mapping[str, Any] | None = None,
    wsl_distro: str | None = None,
) -> dict[str, Any]:
    """Observe the machine.  Never starts the game or writes outside ``repo_root``."""
    local = dict(local or {})
    paths = default_paths(repo_root)
    paths.update({key: value for key, value in local.items() if value is not None})
    distro = wsl_distro or str(paths.get("wsl_distro") or "Ubuntu")

    windows = {
        "path": str(repo_root),
        "exists": repo_root.exists(),
        "head": _git_head(repo_root),
        "dirty_count": _git_dirty_count(repo_root),
    }
    wsl = _wsl_probe(distro)
    python_env = _python_probe()
    disk = None
    try:
        usage = shutil.disk_usage(str(repo_root.anchor or repo_root))
        disk = {"free_gb": round(usage.free / (1024**3), 1), "total_gb": round(usage.total / (1024**3), 1)}
    except OSError as exc:
        disk = {"error": f"{type(exc).__name__}: {exc}"}

    candidates = {
        "retail_original": Path(str(paths["retail_original"])),
        "d1_dir": Path(str(paths["d1_dir"])),
        "checkpoints_dir": Path(str(paths["checkpoints_dir"])),
        "obsv2_arms": Path(str(paths["obsv2_arms"])),
        "data_root": Path(str(paths["data_root"])),
    }
    observed = {}
    for name, candidate in candidates.items():
        observed[name] = {
            "path": str(candidate),
            "exists": candidate.exists(),
        }
    checkpoints = {}
    if candidates["checkpoints_dir"].exists():
        for checkpoint in sorted(candidates["checkpoints_dir"].glob("checkpoint-v3-*.pt")):
            checkpoints[checkpoint.name] = {
                "path": str(checkpoint),
                "size_bytes": checkpoint.stat().st_size,
            }
    m1 = candidates["obsv2_arms"] / "m1" / "checkpoint.pt"
    if m1.exists():
        checkpoints["m1.pt"] = {"path": str(m1), "size_bytes": m1.stat().st_size}

    payload = {
        "schema": PREFLIGHT_SCHEMA,
        "created_at": local_now(),
        "repo_root": str(repo_root),
        "windows": windows,
        "wsl": wsl,
        "paths": {key: str(value) for key, value in paths.items()},
        "observed": observed,
        "checkpoints": checkpoints,
        "python": python_env,
        "disk": disk,
        "local_config_present": bool(local),
        "unresolved": list(paths.get("unresolved") or []),
        "game_launched": False,
    }
    payload["ok"] = bool(
        python_env.get("torch")
        and not python_env.get("error")
        and wsl.get("head")
        and wsl.get("engine_sha256")
    )
    return payload


def status_payload(state_path: Path) -> dict[str, Any]:
    payload = load_json(state_path)
    if not isinstance(payload, dict):
        raise EvidenceError(f"{state_path}: state must be a JSON object")
    if payload.get("schema") != STATE_SCHEMA:
        raise EvidenceError(f"{state_path}: unexpected schema {payload.get('schema')!r}")
    objective = payload.get("project_objective")
    if objective not in VALID_OBJECTIVE_STATES:
        raise EvidenceError(f"{state_path}: invalid project_objective {objective!r}")
    gates = payload.get("gates")
    if not isinstance(gates, dict) or not gates:
        raise EvidenceError(f"{state_path}: gates must be a non-empty object")
    bad = {key: value for key, value in gates.items() if value not in VALID_GATE_STATES}
    if bad:
        raise EvidenceError(f"{state_path}: invalid gate states {bad!r}")
    return {
        "schema": "v410-status/1",
        "state": str(state_path),
        "project_objective": objective,
        "active_wp": payload.get("active_wp"),
        "source_commit": payload.get("source_commit"),
        "gates": gates,
        "next_actions": payload.get("next_actions") or [],
        "blockers": payload.get("blockers") or [],
        "budget": payload.get("budget") or {},
        "updated_at": payload.get("updated_at"),
    }


def _normalise_assets(payload: Any) -> list[dict[str, Any]]:
    if not isinstance(payload, dict):
        raise EvidenceError("assets.json must be a JSON object")
    if payload.get("schema") != ASSETS_SCHEMA:
        raise EvidenceError(f"assets.json: unexpected schema {payload.get('schema')!r}")
    assets = payload.get("assets")
    if not isinstance(assets, list) or not assets:
        raise EvidenceError("assets.json: 'assets' must be a non-empty list")
    normalised: list[dict[str, Any]] = []
    for index, entry in enumerate(assets):
        if not isinstance(entry, dict):
            raise EvidenceError(f"assets.json: asset #{index} is not an object")
        asset_id = entry.get("id")
        if not isinstance(asset_id, str) or not asset_id:
            raise EvidenceError(f"assets.json: asset #{index} has no id")
        normalised.append(dict(entry))
    return normalised


def check_wp00(evidence_dir: Path, *, repo_root: Path | None = None) -> dict[str, Any]:
    assets_path = evidence_dir / "assets.json"
    if not assets_path.exists():
        return {
            "schema": "v410-wp00-check/1",
            "wp": "WP00",
            "status": "failed",
            "exit_code": EXIT_EVIDENCE,
            "missing": ["assets.json"],
            "invalid": [],
            "warnings": [],
            "message": f"{assets_path}: missing; WP00 asset audit has not been recorded",
        }
    try:
        entries = _normalise_assets(load_json(assets_path))
    except EvidenceError as exc:
        return {
            "schema": "v410-wp00-check/1",
            "wp": "WP00",
            "status": "failed",
            "exit_code": EXIT_EVIDENCE,
            "missing": [],
            "invalid": [str(exc)],
            "warnings": [],
            "message": "assets.json is not trustworthy",
        }

    by_id = {entry["id"]: entry for entry in entries}
    missing: list[str] = []
    invalid: list[str] = []
    warnings: list[str] = []
    environment_missing = False

    resummed_status = "missing"
    resummed_path = evidence_dir / "resummed.json"
    if not resummed_path.exists():
        missing.append("resummed.json")
    else:
        try:
            resummed = load_json(resummed_path)
            if not isinstance(resummed, dict) or resummed.get("schema") != RESUMMED_SCHEMA:
                invalid.append("resummed.json: unexpected schema")
            else:
                conclusions = resummed.get("conclusions")
                if not isinstance(conclusions, list) or not conclusions:
                    invalid.append("resummed.json: conclusions must be a non-empty list")
                else:
                    asset_shas = {
                        entry.get("sha256")
                        for entry in entries
                        if entry.get("status") == "verified"
                    }
                    for index, conclusion in enumerate(conclusions):
                        if not isinstance(conclusion, dict):
                            invalid.append(f"resummed.json: conclusion #{index} is not an object")
                            continue
                        if not conclusion.get("id") or not conclusion.get("result"):
                            invalid.append(f"resummed.json: conclusion #{index} lacks id/result")
                        if conclusion.get("source_sha256") not in asset_shas:
                            invalid.append(
                                f"resummed.json: conclusion #{index} source_sha256 does not match a verified asset"
                            )
                    resummed_status = "verified"
        except EvidenceError as exc:
            invalid.append(f"resummed.json: {exc}")

    for asset_id, kind in REQUIRED_ASSETS.items():
        entry = by_id.get(asset_id)
        if entry is None:
            missing.append(asset_id)
            environment_missing = environment_missing or kind == "environment"
            continue
        status = entry.get("status")
        if status not in VALID_STATUSES:
            invalid.append(f"{asset_id}: status {status!r} is not one of {VALID_STATUSES}")
            continue
        if status == "missing":
            missing.append(asset_id)
            environment_missing = environment_missing or kind == "environment"
            continue
        if status == "invalid":
            invalid.append(f"{asset_id}: marked invalid")
            continue
        sha = entry.get("sha256")
        if not is_sha256(sha):
            invalid.append(f"{asset_id}: verified but sha256 is invalid or absent")
        path_value = entry.get("path")
        if not isinstance(path_value, str) or not path_value:
            invalid.append(f"{asset_id}: verified but path is empty")
            continue
        # WSL paths are verified by the preflight probe; Windows paths are
        # checked here.  A relative path is resolved against the repo root.
        if path_value.startswith("/"):
            if entry.get("probe") != "wsl":
                warnings.append(f"{asset_id}: WSL path without probe='wsl'")
        else:
            resolved = Path(path_value)
            if not resolved.is_absolute() and repo_root is not None:
                resolved = repo_root / resolved
            if not resolved.exists():
                invalid.append(f"{asset_id}: path does not exist: {resolved}")
        if sha and entry.get("sha256") != sha:
            invalid.append(f"{asset_id}: sha256 changed during the check")
        for warning in entry.get("warnings") or []:
            warnings.append(f"{asset_id}: {warning}")

    unknown = sorted(set(by_id) - set(REQUIRED_ASSETS))
    if unknown:
        warnings.append(f"assets.json has non-required assets: {unknown}")

    if missing or invalid:
        exit_code = EXIT_ENVIRONMENT if environment_missing else EXIT_EVIDENCE
        return {
            "schema": "v410-wp00-check/1",
            "wp": "WP00",
            "status": "failed",
            "exit_code": exit_code,
            "missing": missing,
            "invalid": invalid,
            "warnings": warnings,
            "resummed": resummed_status,
            "message": "WP00 asset gate is not satisfied",
        }
    return {
        "schema": "v410-wp00-check/1",
        "wp": "WP00",
        "status": "passed",
        "exit_code": EXIT_OK,
        "missing": [],
        "invalid": [],
        "warnings": warnings,
        "resummed": resummed_status,
        "message": "WP00 assets verified",
    }


def run_preflight(config_path: Path, out_dir: Path, repo_root: Path) -> dict[str, Any]:
    local = load_local_config(config_path) if config_path.exists() else {}
    payload = probe_environment(repo_root, local=local, wsl_distro=local.get("wsl_distro"))
    out_dir.mkdir(parents=True, exist_ok=True)
    atomic_write_json(out_dir / "preflight.json", payload)
    summary = [
        "# v4.1.0 preflight",
        "",
        f"- repo: `{payload['repo_root']}`",
        f"- Windows HEAD: `{payload['windows']['head']}` (dirty={payload['windows']['dirty_count']})",
        f"- WSL HEAD: `{payload['wsl']['head']}`",
        f"- engine: `{payload['paths']['engine']}`",
        f"- engine sha256: `{payload['wsl']['engine_sha256']}`",
        f"- retail: `{payload['observed']['retail_original']['path']}` exists={payload['observed']['retail_original']['exists']}",
        f"- D1: `{payload['observed']['d1_dir']['path']}` exists={payload['observed']['d1_dir']['exists']}",
        f"- python: {payload['python']['version']} torch={payload['python']['torch']} cuda={payload['python']['cuda_available']}",
        f"- GPU: {payload['python']['gpu']}",
        f"- game launched: {payload['game_launched']}",
        f"- unresolved: {payload['unresolved']}",
    ]
    (out_dir / "preflight.md").write_text("\n".join(summary) + "\n", encoding="utf-8", newline="\n")
    return payload


def preflight_exit_code(payload: Mapping[str, Any]) -> int:
    if payload.get("ok"):
        return EXIT_OK
    return EXIT_ENVIRONMENT
