"""v3.8.0 identity snapshot: what code, data and binaries this work is based on.

The 2026-11 review's first requirement is that a claim can be tied to exact
sources.  This tool records, without starting the game:

* the git commit (and whether the tree is dirty),
* the Python/torch/CUDA/platform versions,
* the ``build`` (plain) and ``build_fence`` (frame fence) executables: size,
  file SHA-256 and ``.text`` SHA-256, compared against the values documented in
  ``DATA-ACQUISITION.md``,
* the fence address table and the linker map it was produced from,
* which replay/dataset assets exist, by name only.

Exit status is 0 when every identity check matches, 2 when one does not (so the
tool can gate a run), 1 on a usage error.  It never launches TH08.

    python tools/rl/v380_identity.py --out Document/Update/Alpha/v3.8.0/evidence/identity-v1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

PLAY_EXE = ROOT / "third_party/th08/build/th08.exe"
FENCE_EXE = ROOT / "third_party/th08/build_fence/th08.exe"
FENCE_ADDRESSES = ROOT / "third_party/th08/build_fence/frame-fence-addresses.json"
FENCE_MAP = ROOT / "third_party/th08/build_fence/th08.map"
DATASETS = ROOT / "third_party/th08/build/rl/datasets"
REPLAYS = ROOT / "th08_replay"

#: Documented in DATA-ACQUISITION.md §8; a mismatch means the binaries moved.
EXPECTED = {
    "play": {
        "size": 898_048,
        "exeSha256": "CDD23BCA0C724941866EFDA5DA280BE67EB6CDD935F83548045C2A8E037F1DDF",
        "textSha256": "7B5B3C8AB5023BFA7960DA309338A01982F651DC6B1E7734BEE92437202ED6DD",
    },
    "fence": {
        "size": 905_728,
        "exeSha256": "BC1894FED48BEAC739F628836629B8B1B1C1B63DBE0097239C2762CB4C8D8565",
        "textSha256": "34A8070B4854672C92A66C95472F9DF7FB3B83C0AFEB6FBD15BBAED45A8593C7",
    },
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def text_section_sha256(path: Path) -> str:
    """Same definition as ``tools/th08/Th08Pipeline.psm1`` ``Get-Th08CodeHash``."""
    import struct

    data = path.read_bytes()
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    count = struct.unpack_from("<H", data, e_lfanew + 6)[0]
    optional_size = struct.unpack_from("<H", data, e_lfanew + 20)[0]
    section_offset = e_lfanew + 24 + optional_size
    for index in range(count):
        offset = section_offset + index * 40
        name = data[offset : offset + 8].split(b"\x00")[0].decode("ascii", "replace")
        if name == ".text":
            raw_size, raw_pointer = struct.unpack_from("<II", data, offset + 16)
            return hashlib.sha256(
                data[raw_pointer : raw_pointer + raw_size]
            ).hexdigest().upper()
    raise ValueError(f"no .text section in {path}")


def _git(*args: str) -> str:
    try:
        completed = subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True, timeout=30
        )
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - env specific
        return f"<unavailable: {exc}>"
    if completed.returncode != 0:
        return f"<git error {completed.returncode}: {completed.stderr.strip()[:200]}>"
    return completed.stdout.strip()


def collect_git() -> dict:
    status = _git("status", "--porcelain")
    entries = [line for line in status.splitlines() if line.strip()]
    return {
        "head": _git("rev-parse", "HEAD"),
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(entries),
        "dirtyEntries": len(entries),
        "dirtySample": entries[:20],
        "submoduleStatus": _git("submodule", "status"),
    }


def collect_environment() -> dict:
    payload = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    try:
        import torch  # noqa: PLC0415 - optional

        payload.update(
            {
                "torch": torch.__version__,
                "cudaAvailable": bool(torch.cuda.is_available()),
                "cudaVersion": getattr(torch.version, "cuda", None),
                "device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            }
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        payload["torch"] = f"<unavailable: {exc}>"
    return payload


def collect_build(label: str, path: Path) -> dict:
    if not path.is_file():
        return {"label": label, "path": str(path), "present": False}
    actual = {
        "size": path.stat().st_size,
        "exeSha256": sha256(path),
        "textSha256": text_section_sha256(path),
    }
    expected = EXPECTED[label]
    differences = {
        key: {"expected": expected[key], "actual": actual[key]}
        for key in expected
        if expected[key] != actual[key]
    }
    return {
        "label": label,
        "path": str(path.relative_to(ROOT)),
        "present": True,
        **actual,
        "expected": expected,
        "matchesDocumented": not differences,
        "differences": differences,
    }


def collect_fence_table() -> dict:
    if not FENCE_ADDRESSES.is_file():
        return {"present": False, "path": str(FENCE_ADDRESSES)}
    table = json.loads(FENCE_ADDRESSES.read_text(encoding="utf-8"))
    payload = {
        "present": True,
        "path": str(FENCE_ADDRESSES.relative_to(ROOT)),
        "sha256": sha256(FENCE_ADDRESSES),
        "schema": table.get("schema"),
        "mapSha256": table.get("mapSha256"),
        "imageBase": table.get("imageBase"),
        "symbols": len(table.get("symbols", {})),
    }
    if FENCE_MAP.is_file():
        actual_map = sha256(FENCE_MAP)
        payload["mapPresent"] = True
        payload["mapActualSha256"] = actual_map
        payload["mapMatchesTable"] = actual_map == payload["mapSha256"]
    else:
        payload["mapPresent"] = False
        payload["mapMatchesTable"] = False
    return payload


def collect_assets() -> dict:
    datasets = []
    if DATASETS.is_dir():
        for entry in sorted(DATASETS.iterdir()):
            if not entry.is_dir():
                continue
            manifest = entry / "manifest.json"
            datasets.append(
                {
                    "name": entry.name,
                    "hasManifest": manifest.is_file(),
                    "manifestSha256": sha256(manifest) if manifest.is_file() else None,
                }
            )
    replays = sorted(path.name for path in REPLAYS.glob("*.rpy")) if REPLAYS.is_dir() else []
    return {
        "datasets": datasets,
        "replayCount": len(replays),
        "replaySample": replays[:10],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser("v380-identity", description=__doc__)
    parser.add_argument(
        "--out",
        default="Document/Update/Alpha/v3.8.0/evidence/identity-v1",
        help="directory that receives identity.json (must not exist)",
    )
    args = parser.parse_args(argv)

    out = Path(args.out)
    if not out.is_absolute():
        out = ROOT / out
    if out.exists():
        print(f"refusing to overwrite {out}; choose a new --out", file=sys.stderr)
        return 1

    builds = [collect_build("play", PLAY_EXE), collect_build("fence", FENCE_EXE)]
    fence_table = collect_fence_table()

    checks = {
        "playBuildMatches": bool(builds[0].get("matchesDocumented")),
        "fenceBuildMatches": bool(builds[1].get("matchesDocumented")),
        # A stale table silently reads the wrong globals: the variant moves them.
        "fenceTableMatchesMap": bool(fence_table.get("mapMatchesTable")),
    }
    payload = {
        "schema": "v380-identity/1",
        "role": "identity snapshot only: no capability claim, no game launched",
        "git": collect_git(),
        "environment": collect_environment(),
        "builds": builds,
        "fenceAddressTable": fence_table,
        "assets": collect_assets(),
        "checks": checks,
        "passed": all(checks.values()),
    }

    out.mkdir(parents=True, exist_ok=False)
    destination = out / "identity.json"
    with destination.open("x", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False)
        handle.write("\n")

    print(json.dumps({"out": str(destination), "checks": checks, "passed": payload["passed"]}, indent=2))
    return 0 if payload["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
