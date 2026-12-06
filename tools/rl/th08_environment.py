"""Is the TH08 game - source, fence build, assets - actually present and usable?

Run this instead of re-deriving the environment by hand:

    python tools/rl/th08_environment.py            # human-readable verdict
    python tools/rl/th08_environment.py --json     # machine-readable snapshot
    python tools/rl/th08_environment.py --write    # persist a snapshot under evidence/

The tool **never launches the game**: it only inspects files, the process table and
the display metrics.  Exit codes follow the v3.7.5 contract
(``01-统一契约与验收协议.md`` §5): ``0`` environment ready, ``3`` an external
dependency is missing (game source/build/assets), ``2`` a build identity contract
fails (for example a stale address table).

Why this exists: the repository contains the reconstruction sources *and* the
built images *and* the full game assets, but historical configs claimed "no game
available".  One measured command keeps that fact from being re-litigated every
session.  See ``ENVIRONMENT.md`` for the narrative and the route to G2.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl import exact_capture  # noqa: E402  (path bootstrap must run first)

KEY_SOURCES = ("main.cpp", "framefence.cpp", "GameManager.cpp", "Player.cpp", "Supervisor.cpp")
KEY_SCRIPTS = ("build.py", "configure.py", "fence-addresses.py")
REQUIRED_ASSETS = ("th08.dat", "thbgm.dat")
DEFAULT_SNAPSHOT_DIR = "Document/Update/Alpha/v3.7.5/evidence/environment"


def _th08(root: Path) -> Path:
    return Path(root) / "third_party/th08"


def _sha256(path: Path) -> str:
    return exact_capture.sha256_file_lower(path)


def _relative(root: Path, path: Path) -> str:
    try:
        return path.resolve().relative_to(Path(root).resolve()).as_posix()
    except ValueError:
        return path.resolve().as_posix()


def _classify(root: Path, path: Path) -> dict:
    if not path.is_file():
        return {"path": _relative(root, path), "present": False}
    digest = _sha256(path)
    kind = "canonical" if digest in exact_capture.CANONICAL_EXE_SHA256 else "variant"
    return {
        "path": _relative(root, path),
        "present": True,
        "bytes": path.stat().st_size,
        "sha256": digest,
        "kind": kind,
    }


def _template(root: Path, name: Path, expected_exe: Path) -> dict:
    entries = {}
    if name.is_dir():
        for path in sorted(name.iterdir()):
            if path.is_file():
                entries[path.name] = path.stat().st_size
    exe = name / "th08.exe"
    return {
        "path": _relative(root, name),
        "present": name.is_dir(),
        "files": sorted(entries),
        "assets_present": all(asset in entries for asset in REQUIRED_ASSETS),
        "asset_bytes": {asset: entries.get(asset) for asset in REQUIRED_ASSETS},
        "exe_matches_build": bool(
            exe.is_file() and expected_exe.is_file() and _sha256(exe) == _sha256(expected_exe)
        ),
    }


def _running_games() -> dict:
    """Is a th08.exe running right now? Checked, never started."""
    try:
        output = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq th08.exe", "/NH"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
        ).stdout
    except Exception as exc:  # pragma: no cover - diagnostics only
        return {"checked": False, "error": f"{type(exc).__name__}: {exc}", "pids": []}
    pids = []
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 2 and fields[0].lower() == "th08.exe" and fields[1].isdigit():
            pids.append(int(fields[1]))
    return {"checked": True, "running": bool(pids), "pids": pids}


def _display() -> dict:
    try:
        from touhou_rl import winapi

        width = int(winapi.user32.GetSystemMetrics(0))
        height = int(winapi.user32.GetSystemMetrics(1))
        aware = winapi.dpi_aware()
    except Exception as exc:  # pragma: no cover - non-interactive session
        return {"available": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"available": width > 0 and height > 0, "desktop": [width, height], "dpiAware": str(aware)}


def _sessions(root: Path) -> dict:
    session_root = _th08(root) / "build/rl"
    if not session_root.is_dir():
        return {"count": 0, "newest": None}
    dirs = [path for path in session_root.iterdir() if path.is_dir()]
    newest = max(dirs, key=lambda path: path.stat().st_mtime) if dirs else None
    return {
        "count": len(dirs),
        "newest": (
            {
                "name": newest.name,
                "mtime": time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(newest.stat().st_mtime)),
            }
            if newest is not None
            else None
        ),
    }


def _versions() -> dict:
    versions = {}
    for name in ("numpy", "pillow", "torch", "pytest"):
        try:
            versions[name] = importlib.metadata.version(name)
        except Exception:  # pragma: no cover - optional dependency
            versions[name] = None
    return versions


def _git(root: Path) -> dict:
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=root, capture_output=True, text=True,
            encoding="utf-8", errors="replace", timeout=30,
        ).stdout
        return {"head": head, "dirty_entries": len([line for line in status.splitlines() if line.strip()])}
    except Exception as exc:  # pragma: no cover - diagnostics only
        return {"error": f"{type(exc).__name__}: {exc}"}


def collect(root: Path | None = None) -> dict:
    """Gather the environment facts; pure inspection, no game launch."""
    root = Path(root).resolve() if root is not None else ROOT
    th08 = _th08(root)
    build_exe = th08 / "build/th08.exe"
    fence_exe = th08 / "build_fence/th08.exe"
    target_exe = th08 / "resources/th08.exe"
    play = th08 / "build/play"
    play_fence = th08 / "build/play_fence"

    sources = sorted((th08 / "src").glob("*.cpp")) if (th08 / "src").is_dir() else []
    source_facts = {
        "cpp_count": len(sources),
        "present": bool(sources),
        "key_sources": {name: (th08 / "src" / name).is_file() for name in KEY_SOURCES},
        "scripts": {name: (th08 / "scripts" / name).is_file() for name in KEY_SCRIPTS},
    }

    binaries = {
        "build": _classify(root, build_exe),
        "fence": _classify(root, fence_exe),
        "target": _classify(root, target_exe),
    }

    identity = None
    identity_error = None
    identity_exception: BaseException | None = None
    try:
        identity = exact_capture.inspect_build(
            fence_exe, th08 / "build_fence/th08.map", th08 / "build_fence/frame-fence-addresses.json"
        )
    except exact_capture.ExactCaptureError as exc:
        identity_exception = exc
        identity_error = f"{type(exc).__name__}: {exc}"

    templates = {
        "play": _template(root, play, build_exe),
        "play_fence": _template(root, play_fence, fence_exe),
    }

    running = _running_games()
    facts = {
        "schema": "th08-environment/1",
        "checkedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "root": str(root),
        "python": sys.version.split()[0],
        "platform": sys.platform,
        "git": _git(root),
        "dependencies": _versions(),
        "source": source_facts,
        "binaries": binaries,
        "fence_identity": identity,
        "fence_identity_error": identity_error,
        "templates": templates,
        "prior_sessions": _sessions(root),
        "running_process": running,
        "display": _display(),
    }
    game_runnable = bool(
        source_facts["present"]
        and binaries["fence"].get("present", False)
        and templates["play_fence"]["assets_present"]
        and identity is not None
    )
    if game_runnable:
        exit_code = 0
    elif isinstance(identity_exception, exact_capture.ExactDependencyError):
        exit_code = 3  # a file the identity check needs is missing
    elif identity_exception is not None:
        exit_code = 2  # the files are there but do not describe one build
    else:
        exit_code = 3  # source/assets missing
    facts["verdict"] = {
        "game_source_present": source_facts["present"] and source_facts["cpp_count"] > 0,
        "canonical_build_present": binaries["build"].get("present", False),
        "fence_build_present": binaries["fence"].get("present", False),
        "fence_identity_valid": identity is not None,
        "game_assets_present": templates["play"]["assets_present"] and templates["play_fence"]["assets_present"],
        "game_runnable": game_runnable,
        "game_running_now": running.get("running", False),
        "exit_code": exit_code,
    }
    return facts


def write_snapshot(facts: dict, directory: Path | None = None) -> Path:
    directory = Path(directory) if directory is not None else ROOT / DEFAULT_SNAPSHOT_DIR
    directory.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = directory / f"environment-{stamp}.json"
    path.write_text(json.dumps(facts, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
    return path


def _describe(binary: dict) -> str:
    if not binary.get("present"):
        return "missing"
    return f"{binary['bytes']} B  sha256={binary['sha256'][:16]}...  {binary['kind']}"


def render(facts: dict) -> str:
    """ASCII-safe console rendering (Windows consoles are not always UTF-8)."""
    verdict = facts["verdict"]
    template = facts["templates"]
    lines = [
        "TH08 environment check (nothing launched)",
        f"  root  : {facts['root']}",
        f"  time  : {facts['checkedAt']}  python {facts['python']}  "
        f"git {(facts['git'].get('head') or '?')[:12]} (dirty {facts['git'].get('dirty_entries', '?')})",
        "",
        f"  sources             : {facts['source']['cpp_count']} .cpp  framefence.cpp={facts['source']['key_sources']['framefence.cpp']}",
        f"  build/th08.exe      : {_describe(facts['binaries']['build'])}",
        f"  build_fence/th08.exe: {_describe(facts['binaries']['fence'])}",
        f"  resources/th08.exe  : {_describe(facts['binaries']['target'])}",
        f"  address table/build : {'OK' if verdict['fence_identity_valid'] else 'FAIL - ' + str(facts['fence_identity_error'])[:160]}",
        f"  play_fence assets   : {template['play_fence']['asset_bytes']}  exe==build={template['play_fence']['exe_matches_build']}",
        f"  play assets         : {template['play']['asset_bytes']}  exe==build={template['play']['exe_matches_build']}",
        f"  prior sessions      : {facts['prior_sessions']['count']} (newest {facts['prior_sessions']['newest']})",
        f"  th08.exe now        : {facts['running_process']}",
        f"  display             : {facts['display']}",
        "",
        f"  verdict: game_runnable={verdict['game_runnable']}  assets={verdict['game_assets_present']}  "
        f"fence_identity={verdict['fence_identity_valid']}  exit={verdict['exit_code']}",
        "  live capture still needs an explicit authorization; this check starts nothing.",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("th08-environment", description=__doc__)
    parser.add_argument("--json", action="store_true", help="print the machine-readable snapshot only")
    parser.add_argument("--write", action="store_true", help="persist a snapshot under Document/.../evidence/environment/")
    parser.add_argument("--out-dir", default="", help="override the snapshot directory used by --write")
    parser.add_argument("--root", default="", help="repository root (testing/CI override)")
    args = parser.parse_args(argv)

    facts = collect(Path(args.root) if args.root else None)
    if args.write:
        path = write_snapshot(facts, Path(args.out_dir) if args.out_dir else None)
        print(f"[environment] snapshot written: {path}", file=sys.stderr)
    if args.json:
        print(json.dumps(facts, ensure_ascii=False, indent=2, sort_keys=True))
    else:
        print(render(facts))
    return int(facts["verdict"]["exit_code"])


if __name__ == "__main__":
    raise SystemExit(main())
