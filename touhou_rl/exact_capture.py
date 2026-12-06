"""Exact capture: frames the frame fence proved were drawn *and* read as one frame.

What "exact" buys
-----------------
``capture_dataset.capture_replay`` reads memory and blits the window while the
game free-runs, so nothing ties the pixels it saves to the state it encodes.
The research-only fence build stops the game inside ``GameWindow::Render`` and
publishes the ticket it is holding (``framefence.py``); a reader that captures
pixels *and* reads state inside that hold can prove both describe one frame.

This module is the fail-closed data link around that protocol (v3.7.5 WP1):

* **preflight before the game starts** - the exe/map/address-table identity is
  checked against each other and against the canonical image, and the address
  table actually *loaded* by ``touhou_rl.spec`` is verified field by field.
  Missing files are an external-dependency failure (exit 3); a contract breach
  (canonical image, stale table, table not honoured) is refused before launch
  (exit 2);
* **one hold, one snapshot** - pixels, state, bullets, read-back input and the
  13 named checks all come from the same ``FrameSample``, and a single failed
  attempt aborts the run instead of being retried away;
* **proof is data, not a string** - ``proofs.jsonl`` holds one row per frame and
  each shard carries an explicit ``proof_index`` array into it, so an association
  cannot be lost by adding a dictionary key to the fixed ``meta`` matrix;
* **publication is a separate step** - ``frame-proof.json`` is only written
  after every PNG hash, row and shard index has been re-read and verified; a
  failure writes ``exact-failure.json`` with ``invalid_exact=true`` and keeps the
  partial assets.  Nothing is padded to the requested frame count and nothing is
  downgraded to ``alignment_unknown``.

Design decision (WP1.2): deferred import, not "set the env var and hope".
``touhou_rl.spec`` binds every address at import time from ``TH08_ADDRESS_FILE``.
The exact path therefore sets that variable *before* ``spec`` is first imported
(``activate_address_table``) and then verifies ``spec.ADDRESS_SOURCE`` and each
``ADDR_*`` constant against the table's own symbol map.  If ``spec`` was already
imported without a table, the run is refused with an instruction to start a
fresh process, because a stale address binding cannot be repaired in place.
See ``Document/Update/Alpha/v3.7.5/开发文档/08-WP1-exact数据链路实现说明.md``.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import os
import re
import struct
import sys
import time
from dataclasses import dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Callable, Mapping

import numpy as np

from . import frame_proof

# NOTE: do not import ``touhou_rl.dataset``/``obs``/``spec`` at module level.
# ``obs`` imports ``spec``, whose addresses bind at import time; the whole point
# of the deferred-import design is that this module can be imported *before*
# ``activate_address_table`` has set TH08_ADDRESS_FILE.

ROOT = Path(__file__).resolve().parents[1]

FENCE_EXE = ROOT / "third_party/th08/build_fence/th08.exe"
FENCE_MAP = ROOT / "third_party/th08/build_fence/th08.map"
FENCE_ADDRESSES = ROOT / "third_party/th08/build_fence/frame-fence-addresses.json"
FENCE_TEMPLATE = ROOT / "third_party/th08/build/play_fence"

ADDRESS_FILE_ENV = "TH08_ADDRESS_FILE"
ADDRESS_TABLE_SCHEMA = "th08-map-addresses/1"
EXACT_CONFIG_SCHEMA = "v375-exact-capture/1"
EXACT_MANIFEST_SCHEMA = frame_proof.PROOF_SCHEMA

# Images that must never back an exact claim: the canonical bugfix build and the
# original 1.00d executable (see third_party/th08/AGENTS.md for the latter's
# canonical hash).  Digests are lower-case to match the v3.7.5 schema.
CANONICAL_EXE_SHA256 = (
    "cdd23bca0c724941866efda5da280be67eb6cdd935f83548045c2a8e037f1ddf",
    "330fbdb58a710829d65277b4f312cfbb38d5448b3df523e79350b879213d924",
)
CANONICAL_TEXT_SHA256 = (
    "7b5b3c8ab5023bfa7960da309338a01982f651dc6b1e7734bee92437202ed6dd",
    "1f2041885c9f32ddf24bb98aa310ecc76ae7f818c8c17f642f61614c890b1760",
)

# Every global the reader resolves through ``touhou_rl.spec``.  A table that
# misses one would silently fall back to the canonical address, so completeness
# is part of the preflight, not a nice-to-have.
ADDRESS_SYMBOL_ATTRIBUTES = {
    "g_Supervisor": "ADDR_SUPERVISOR",
    "g_GameManager": "ADDR_GAME_MANAGER",
    "g_Player": "ADDR_PLAYER",
    "g_BulletManager": "ADDR_BULLET_MANAGER",
    "g_EnemyManager": "ADDR_ENEMY_MANAGER",
    "g_ItemManager": "ADDR_ITEM_MANAGER",
    "g_ReplayManager": "ADDR_REPLAY_MANAGER",
    "g_TitleScreen": "ADDR_TITLE_SCREEN",
    "g_CurFrameInput": "ADDR_CUR_FRAME_INPUT",
    "g_LastFrameInput": "ADDR_LAST_FRAME_INPUT",
    "g_GuiMessageInputCurrent": "ADDR_GUI_INPUT_CURRENT",
    "g_GuiMessageInputPrevious": "ADDR_GUI_INPUT_PREVIOUS",
    "g_Gui": "ADDR_GUI",
}

_CONFIG_KEYS = frozenset(
    {
        "schema",
        "status",
        "game_required",
        "frame_proof",
        "canonical_allowed",
        "required_checks",
        "build_type",
        "requested_frames",
        "max_discarded",
        "accept_current",
        "build",
        "preflight",
        "hold",
        "trial",
        "tag",
        "shard_size",
        "notes",
    }
)
_BUILD_KEYS = frozenset({"exe", "map", "address_table"})
_PREFLIGHT_KEYS = frozenset(
    {
        "precheck_frames",
        "fence_open_timeout_s",
        "bootstrap_timeout_s",
        "sample_timeout_s",
        "gameplay_timeout_s",
    }
)
_HOLD_KEYS = frozenset({"hold_every", "hold_min_us", "hold_max_us", "accept_current"})


# ---------------------------------------------------------------------------
# Errors carry the WP0 exit-code meaning so the CLI does not have to guess
# ---------------------------------------------------------------------------
class ExactCaptureError(RuntimeError):
    """Capture ran (or could not) and the dataset cannot be trusted."""

    exit_code = 1


class ExactPreflightError(ExactCaptureError):
    """Refused before the game starts: contract or configuration is invalid."""

    exit_code = 2


class ExactDependencyError(ExactPreflightError):
    """An external dependency (game build, map, address table) is missing."""

    exit_code = 3


class ExactCaptureAbort(ExactCaptureError):
    """A sample failed; the run stops instead of retrying or padding."""

    exit_code = 1


# ---------------------------------------------------------------------------
# Small shared helpers
# ---------------------------------------------------------------------------
def sha256_file_lower(path: Path, *, chunk: int = 1 << 20) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    """Repo-relative POSIX path when possible, absolute otherwise."""
    resolved = Path(path).resolve()
    try:
        return resolved.relative_to(ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _resolve_repo_path(text: str | os.PathLike) -> Path:
    path = Path(text)
    return path if path.is_absolute() else (ROOT / path)


def _write_json_atomic(path: Path, payload: Mapping[str, object]) -> Path:
    """Write via a sibling temp file + ``os.replace`` so a reader never sees half a file."""
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(dict(payload), ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)
    return path


# ---------------------------------------------------------------------------
# PE / linker-map parsing: build identity that is *checked*, not just recorded
# ---------------------------------------------------------------------------
def pe_image(exe: Path) -> dict:
    """``imageBase``, ``textSha256`` and section count of a PE32 image."""
    data = Path(exe).read_bytes()
    if data[:2] != b"MZ":
        raise ExactPreflightError(f"{exe}: not a PE image (missing MZ header)")
    e_lfanew = struct.unpack_from("<I", data, 0x3C)[0]
    if data[e_lfanew : e_lfanew + 4] != b"PE\0\0":
        raise ExactPreflightError(f"{exe}: not a PE image (missing PE signature)")
    section_count = struct.unpack_from("<H", data, e_lfanew + 6)[0]
    optional_size = struct.unpack_from("<H", data, e_lfanew + 20)[0]
    optional_offset = e_lfanew + 24
    magic = struct.unpack_from("<H", data, optional_offset)[0]
    if magic != 0x10B:
        raise ExactPreflightError(f"{exe}: expected a PE32 image (magic 0x10B), got 0x{magic:04X}")
    image_base = struct.unpack_from("<I", data, optional_offset + 28)[0]
    section_offset = optional_offset + optional_size
    for index in range(section_count):
        offset = section_offset + index * 40
        name = data[offset : offset + 8].split(b"\x00")[0].decode("ascii", "replace")
        if name == ".text":
            raw_size, raw_pointer = struct.unpack_from("<II", data, offset + 16)
            text = data[raw_pointer : raw_pointer + raw_size]
            return {
                "imageBase": int(image_base),
                "textSha256": hashlib.sha256(text).hexdigest(),
                "sectionCount": int(section_count),
            }
    raise ExactPreflightError(f"{exe}: no .text section")


def map_preferred_base(map_path: Path) -> int:
    text = Path(map_path).read_text(encoding="utf-8", errors="replace")
    match = re.search(r"Preferred load address is\s+([0-9A-Fa-f]+)", text)
    if match is None:
        raise ExactPreflightError(f"{map_path}: no 'Preferred load address' record")
    return int(match.group(1), 16)


def inspect_build(
    exe: Path | None = None,
    map_path: Path | None = None,
    address_table: Path | None = None,
) -> dict:
    """Validate the fence build identity *before* any process is launched.

    Checks that a field being present is not mistaken for consistency:

    1. exe / map / address table exist (missing -> dependency failure, exit 3);
    2. the image is not the canonical build (exe SHA *and* .text SHA);
    3. the address table belongs to this link (its ``mapSha256`` equals the map
       file) and declares the same image base as the exe and the map;
    4. the table contains every global the reader resolves.
    """
    exe = Path(exe) if exe is not None else FENCE_EXE
    map_path = Path(map_path) if map_path is not None else FENCE_MAP
    address_table = Path(address_table) if address_table is not None else FENCE_ADDRESSES
    for label, path, hint in (
        ("fence exe", exe, "python third_party/th08/scripts/build.py --build-type fence"),
        ("linker map", map_path, "build the fence image, then point --exact-config at its map"),
        (
            "address table",
            address_table,
            "python third_party/th08/scripts/fence-addresses.py third_party/th08/build_fence/th08.map "
            "third_party/th08/build_fence/frame-fence-addresses.json",
        ),
    ):
        if not path.is_file():
            raise ExactDependencyError(f"missing {label}: {path} (build it: {hint})")

    exe_sha = sha256_file_lower(exe)
    image = pe_image(exe)
    text_sha = image["textSha256"]
    if exe_sha in CANONICAL_EXE_SHA256 or text_sha in CANONICAL_TEXT_SHA256:
        raise ExactPreflightError(
            f"refusing exact capture from the canonical image {exe}: canonical pixels cannot "
            "prove same-frame alignment (build and use the fence variant)"
        )

    try:
        payload = json.loads(address_table.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExactPreflightError(f"{address_table}: unreadable address table ({exc})") from exc
    if payload.get("schema") != ADDRESS_TABLE_SCHEMA:
        raise ExactPreflightError(
            f"{address_table}: schema {payload.get('schema')!r} != {ADDRESS_TABLE_SCHEMA!r}"
        )
    symbols = payload.get("symbols")
    if not isinstance(symbols, dict) or not symbols:
        raise ExactPreflightError(f"{address_table}: empty symbol table")

    map_sha = sha256_file_lower(map_path)
    try:
        declared_map_sha = frame_proof.normalize_sha256(payload.get("mapSha256"), field="mapSha256")
    except ValueError as exc:
        raise ExactPreflightError(f"{address_table}: {exc}") from exc
    if declared_map_sha != map_sha:
        raise ExactPreflightError(
            f"address table is stale: {address_table} records mapSha256 {declared_map_sha}, "
            f"{map_path} hashes to {map_sha}; regenerate it from this link"
        )

    try:
        image_base = int(str(payload.get("imageBase", "0x00400000")), 16)
    except ValueError as exc:
        raise ExactPreflightError(f"{address_table}: bad imageBase {payload.get('imageBase')!r}") from exc
    if image["imageBase"] != image_base:
        raise ExactPreflightError(
            f"image base mismatch: {exe} loads at 0x{image['imageBase']:08X}, "
            f"table declares 0x{image_base:08X}"
        )
    map_base = map_preferred_base(map_path)
    if map_base != image_base:
        raise ExactPreflightError(
            f"image base mismatch: {map_path} prefers 0x{map_base:08X}, "
            f"table declares 0x{image_base:08X}"
        )

    missing_symbols = [name for name in ADDRESS_SYMBOL_ATTRIBUTES if name not in symbols]
    if missing_symbols:
        raise ExactPreflightError(
            f"{address_table}: missing symbols {missing_symbols}; the reader would fall back to "
            "canonical addresses"
        )
    for name in ADDRESS_SYMBOL_ATTRIBUTES:
        entry = symbols[name]
        try:
            int(str(entry["address"]), 16)
        except (KeyError, TypeError, ValueError) as exc:
            raise ExactPreflightError(f"{address_table}: symbol {name} has no usable address") from exc

    return {
        "exe": _display_path(exe),
        "exeSha256": exe_sha,
        "textSha256": text_sha,
        "map": _display_path(map_path),
        "mapSha256": map_sha,
        "addressTable": _display_path(address_table),
        "addressTableSha256": sha256_file_lower(address_table),
        "imageBase": f"0x{image_base:08X}",
        "symbolCount": len(symbols),
    }


# ---------------------------------------------------------------------------
# Address-source activation: verified deferred import
# ---------------------------------------------------------------------------
def _verify_loaded_source(module, source: Mapping[str, object], table_path: Path, table: Mapping) -> None:
    recorded = Path(str(source.get("addressFile", ""))).resolve()
    if recorded != table_path.resolve():
        raise ExactPreflightError(
            f"touhou_rl.spec is bound to {recorded}, not to {table_path.resolve()}; "
            "start a fresh process with the configured address table"
        )
    try:
        loaded_map_sha = frame_proof.normalize_sha256(
            source.get("addressFileSha256"), field="addressFileSha256"
        )
    except ValueError as exc:
        raise ExactPreflightError(f"touhou_rl.spec did not record a usable map hash ({exc})") from exc
    expected_map_sha = frame_proof.normalize_sha256(table.get("mapSha256"), field="mapSha256")
    if loaded_map_sha != expected_map_sha:
        raise ExactPreflightError(
            f"touhou_rl.spec loaded address table for map {loaded_map_sha}, "
            f"the configured table records {expected_map_sha}"
        )
    if getattr(module, "ADDRESS_FILE_ENV", None) != ADDRESS_FILE_ENV:
        raise ExactPreflightError(
            f"spec.ADDRESS_FILE_ENV is {getattr(module, 'ADDRESS_FILE_ENV', None)!r}, "
            f"expected {ADDRESS_FILE_ENV!r}"
        )
    image_base = int(str(table.get("imageBase", "0x00400000")), 16)
    if int(getattr(module, "IMAGE_BASE", 0)) != image_base:
        raise ExactPreflightError(
            f"spec.IMAGE_BASE 0x{int(getattr(module, 'IMAGE_BASE', 0)):08X} != table 0x{image_base:08X}"
        )
    mismatched = []
    for symbol, attribute in ADDRESS_SYMBOL_ATTRIBUTES.items():
        expected = int(str(table["symbols"][symbol]["address"]), 16)
        actual = int(getattr(module, attribute, -1))
        if actual != expected:
            mismatched.append(f"{attribute}=0x{actual:08X} != {symbol}=0x{expected:08X}")
    if mismatched:
        raise ExactPreflightError(
            "touhou_rl.spec does not use the configured address table: " + "; ".join(mismatched)
        )


def activate_address_table(
    address_table: Path | None = None,
    *,
    identity: Mapping[str, object] | None = None,
    module_name: str = "touhou_rl.spec",
    module=None,
):
    """Point ``touhou_rl.spec`` at the fence build's address table, or refuse.

    Must run before ``touhou_rl.spec`` is imported.  When it is already imported
    the recorded ``ADDRESS_SOURCE`` is verified instead of assumed: a process
    that imported the canonical constants cannot be repaired by setting an
    environment variable afterwards.
    """
    table_path = Path(address_table) if address_table is not None else FENCE_ADDRESSES
    if not table_path.is_file():
        raise ExactDependencyError(f"missing address table: {table_path}")
    table = json.loads(table_path.read_text(encoding="utf-8"))
    if table.get("schema") != ADDRESS_TABLE_SCHEMA:
        raise ExactPreflightError(f"{table_path}: schema {table.get('schema')!r} is not supported")
    if identity is not None:
        declared = Path(str(identity.get("addressTable", "")))
        declared_path = _resolve_repo_path(declared) if str(declared) else None
        if declared_path is None or declared_path.resolve() != table_path.resolve():
            raise ExactPreflightError(
                f"identity was built for {identity.get('addressTable')!r}, not {table_path}"
            )

    if module is not None:
        source = dict(getattr(module, "ADDRESS_SOURCE", {}) or {})
        if not source:
            raise ExactPreflightError(
                "the supplied spec module was imported without TH08_ADDRESS_FILE; "
                "exact capture needs a fresh process (deferred-import design)"
            )
        _verify_loaded_source(module, source, table_path, table)
        return source

    existing = sys.modules.get(module_name)
    if existing is not None:
        source = dict(getattr(existing, "ADDRESS_SOURCE", {}) or {})
        if not source:
            raise ExactPreflightError(
                f"{module_name} was imported before the fence address table was configured; "
                "exact capture must start in a fresh process (deferred-import design, see the "
                "WP1 design note 08-WP1-exact data link)"
            )
        _verify_loaded_source(existing, source, table_path, table)
        return source

    os.environ[ADDRESS_FILE_ENV] = str(table_path.resolve())
    spec_module = importlib.import_module(module_name)
    source = dict(getattr(spec_module, "ADDRESS_SOURCE", {}) or {})
    if not source:
        raise ExactPreflightError(
            f"{module_name} ignored {ADDRESS_FILE_ENV}; refusing to capture with canonical addresses"
        )
    _verify_loaded_source(spec_module, source, table_path, table)
    return source


def verify_loaded_address_source(*, module_name: str = "touhou_rl.spec") -> dict:
    """Defence in depth for direct ``capture_replay(frame_proof="exact")`` calls."""
    module = sys.modules.get(module_name)
    if module is None:
        raise ExactPreflightError(
            f"{module_name} is not imported; call activate_address_table() before exact capture"
        )
    source = dict(getattr(module, "ADDRESS_SOURCE", {}) or {})
    if not source:
        raise ExactPreflightError(
            "touhou_rl.spec was imported without the fence address table; exact capture needs a "
            "fresh process with the configured table"
        )
    configured = os.environ.get(ADDRESS_FILE_ENV)
    if configured:
        loaded = Path(str(source.get("addressFile", ""))).resolve()
        if Path(configured).resolve() != loaded:
            raise ExactPreflightError(
                f"{ADDRESS_FILE_ENV} points at {configured} but touhou_rl.spec loaded {loaded}; "
                "the variable was set after the import and has no effect"
            )
    resolve = getattr(module, "_ADDR_OVERRIDES", {}) or {}
    missing = [name for name in ADDRESS_SYMBOL_ATTRIBUTES if name not in resolve]
    if missing:
        raise ExactPreflightError(f"touhou_rl.spec has no override for {missing}")
    return source


# ---------------------------------------------------------------------------
# Environment fingerprint (real values; missing fields are an error)
# ---------------------------------------------------------------------------
def _git_head(repo: Path) -> str:
    """HEAD commit from the repository metadata, without spawning git."""
    dotgit = Path(repo) / ".git"
    gitdir = None
    if dotgit.is_dir():
        gitdir = dotgit
    elif dotgit.is_file():
        text = dotgit.read_text(encoding="utf-8", errors="replace").strip()
        if text.lower().startswith("gitdir:"):
            gitdir = _resolve_repo_path(text.split(":", 1)[1].strip())
    if gitdir is None:
        return ""
    head_path = gitdir / "HEAD"
    try:
        head = head_path.read_text(encoding="utf-8").strip()
    except OSError:
        return ""
    if not head.startswith("ref:"):
        return head if re.fullmatch(r"[0-9a-fA-F]{40}", head) else ""
    ref = head.split(":", 1)[1].strip()
    try:
        return (gitdir / ref).read_text(encoding="utf-8").strip()
    except OSError:
        pass
    try:
        for line in (gitdir / "packed-refs").read_text(encoding="utf-8").splitlines():
            if line.startswith("#") or " " not in line:
                continue
            digest, name = line.split(" ", 1)
            if name.strip() == ref:
                return digest.strip()
    except OSError:
        return ""
    return ""


def _display_adapters() -> list[str]:
    """Installed display adapters as ``"<description> <driver version>"``."""
    try:
        import winreg
    except Exception:  # pragma: no cover - non-Windows import guard
        return []
    adapters: list[str] = []
    class_key = r"SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}"
    try:
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, class_key) as root:
            for index in range(32):
                try:
                    name = winreg.EnumKey(root, index)
                except OSError:
                    break
                if not name.isdigit():
                    continue
                values: dict[str, str] = {}
                try:
                    with winreg.OpenKey(root, name) as adapter:
                        for value_name in ("DriverDesc", "DriverVersion"):
                            try:
                                values[value_name] = str(winreg.QueryValueEx(adapter, value_name)[0])
                            except OSError:
                                continue
                except OSError:
                    continue
                if values.get("DriverDesc"):
                    adapters.append(
                        f"{values['DriverDesc']} {values.get('DriverVersion', '')}".strip()
                    )
    except OSError:
        return []
    return adapters


def _display_condition() -> dict:
    try:
        from . import winapi

        width = int(winapi.user32.GetSystemMetrics(0))
        height = int(winapi.user32.GetSystemMetrics(1))
        dpi = winapi.dpi_aware()
    except Exception:  # pragma: no cover - non-Windows import guard
        return {}
    if width <= 0 or height <= 0:
        return {}
    return {"windowMode": "windowed", "desktop": [width, height], "dpiAware": str(dpi)}


def collect_environment(
    *,
    gpu: object = None,
    display: Mapping[str, object] | None = None,
    git_head: str | None = None,
    extra: Mapping[str, object] | None = None,
    repo: Path | None = None,
) -> dict:
    """Environment fingerprint with real values; incomplete -> refusal.

    A placeholder would make every later "same environment" claim unfalsifiable,
    so a field that cannot be measured raises :class:`ExactPreflightError`.
    """
    fingerprint = frame_proof.environment_fingerprint()
    if gpu is None:
        gpu = _display_adapters()
    if git_head is None:
        git_head = _git_head(Path(repo) if repo is not None else ROOT)
    if display is None:
        display = _display_condition()
    fingerprint.update(
        {
            "gpu": list(gpu or []),
            "gitHead": str(git_head or "").strip(),
            "display": dict(display or {}),
        }
    )
    if extra:
        fingerprint.update(dict(extra))
    missing = [
        key
        for key in frame_proof.ENVIRONMENT_KEYS_EXACT
        if not fingerprint.get(key)
    ]
    if missing:
        raise ExactPreflightError(
            f"environment fingerprint is incomplete (missing {missing}); exact capture must not "
            "record placeholders"
        )
    return fingerprint


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass
class ExactCaptureConfig:
    """Everything one exact run needs, loaded from ``v375-exact-capture/1``."""

    out_dir: Path
    run_id: str = ""
    requested_frames: int = 3000
    precheck_frames: int = 10
    max_discarded: int = 0
    hold_every: int = 2
    hold_min_us: int = 0
    hold_max_us: int = 90_000
    timeout_s: float = 3.0
    bootstrap_timeout_s: float = 5.0
    fence_open_timeout_s: float = 20.0
    gameplay_timeout_s: float = 60.0
    accept_current: bool = True
    trial: bool = True
    shard_size: int = 2048
    tag: str = "exact"
    build_exe: Path = FENCE_EXE
    build_map: Path = FENCE_MAP
    address_table: Path = FENCE_ADDRESSES
    template_dir: Path | None = None
    work_dir: Path | None = None
    replay: Path | None = None
    stage: int | None = None
    max_seconds: float = 3600.0
    verify_pixels_on_publish: bool = True
    verbose: bool = True
    extra_provenance: dict = field(default_factory=dict)
    collection_provenance: dict = field(default_factory=dict)

    def validate(self) -> None:
        if int(self.requested_frames) < 1:
            raise ExactPreflightError("requested_frames must be >= 1")
        if int(self.precheck_frames) < 1:
            raise ExactPreflightError("precheck_frames must be >= 1")
        if int(self.max_discarded) != 0:
            raise ExactPreflightError(
                "exact capture refuses a non-zero discard budget: one failed sample invalidates "
                "the run (invalid_exact), it is never retried into a pass"
            )
        if not self.accept_current:
            raise ExactPreflightError(
                "exact capture requires accept_current=True: waiting for a newer ticket burns the "
                "hold that is already waiting and would drop frames"
            )
        if int(self.hold_every) < 1:
            raise ExactPreflightError("hold_every must be >= 1")
        if int(self.hold_min_us) < 0 or int(self.hold_max_us) <= 0:
            raise ExactPreflightError("hold limits must satisfy 0 <= hold_min_us < hold_max_us")
        if int(self.hold_min_us) >= int(self.hold_max_us):
            raise ExactPreflightError("hold_min_us must be smaller than hold_max_us")
        if float(self.timeout_s) <= 0 or float(self.bootstrap_timeout_s) <= 0:
            raise ExactPreflightError("timeouts must be positive")
        if float(self.fence_open_timeout_s) <= 0:
            raise ExactPreflightError("fence_open_timeout_s must be positive")
        if float(self.gameplay_timeout_s) <= 0:
            raise ExactPreflightError("gameplay_timeout_s must be positive")
        if int(self.shard_size) < 1:
            raise ExactPreflightError("shard_size must be >= 1")
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]*", str(self.tag)):
            raise ExactPreflightError(f"tag {self.tag!r} is not directory safe")
        out_dir = Path(self.out_dir)
        if out_dir.exists() and any(out_dir.iterdir()):
            raise ExactPreflightError(
                f"{out_dir} is not empty; exact capture always writes a new directory so a failed "
                "run can never be mixed with, or mistaken for, a previous one"
            )
        if self.template_dir is not None and not Path(self.template_dir).is_dir():
            raise ExactDependencyError(f"missing session template: {self.template_dir}")


def load_exact_config(
    path: Path,
    *,
    out_dir: Path | None = None,
    run_id: str = "",
    replay: Path | None = None,
    stage: int | None = None,
    work_dir: Path | None = None,
    template_dir: Path | None = None,
    verbose: bool = True,
) -> ExactCaptureConfig:
    """Load and validate a ``v375-exact-capture/1`` config.

    Unknown keys are rejected: a misspelled field would otherwise silently fall
    back to a default and produce a run nobody described.
    """
    path = Path(path)
    if not path.is_file():
        raise ExactDependencyError(f"missing exact capture config: {path}")
    try:
        config_bytes = path.read_bytes()
        payload = json.loads(config_bytes.decode("utf-8"))
    except json.JSONDecodeError as exc:
        raise ExactPreflightError(f"{path}: unreadable config ({exc})") from exc
    unknown = sorted(set(payload) - _CONFIG_KEYS)
    if unknown:
        raise ExactPreflightError(f"{path}: unknown config keys {unknown}")
    if payload.get("schema") != EXACT_CONFIG_SCHEMA:
        raise ExactPreflightError(
            f"{path}: schema {payload.get('schema')!r} != {EXACT_CONFIG_SCHEMA!r}"
        )
    if payload.get("frame_proof") != frame_proof.PROOF_EXACT:
        raise ExactPreflightError(f"{path}: frame_proof must be {frame_proof.PROOF_EXACT!r}")
    if payload.get("canonical_allowed") is not False:
        raise ExactPreflightError(f"{path}: canonical_allowed must be false for exact capture")
    if int(payload.get("required_checks", 0)) != frame_proof.CHECK_COUNT:
        raise ExactPreflightError(
            f"{path}: required_checks must be {frame_proof.CHECK_COUNT} (got {payload.get('required_checks')!r})"
        )
    if payload.get("build_type") not in (None, "fence"):
        raise ExactPreflightError(f"{path}: build_type must be 'fence' for exact capture")
    build = payload.get("build") or {}
    if not isinstance(build, dict):
        raise ExactPreflightError(f"{path}: build must be an object")
    unknown_build = sorted(set(build) - _BUILD_KEYS)
    if unknown_build:
        raise ExactPreflightError(f"{path}: unknown build keys {unknown_build}")
    missing_build = sorted(_BUILD_KEYS - set(build))
    if missing_build:
        raise ExactPreflightError(f"{path}: build is missing {missing_build}")
    preflight = payload.get("preflight") or {}
    if not isinstance(preflight, dict):
        raise ExactPreflightError(f"{path}: preflight must be an object")
    unknown_preflight = sorted(set(preflight) - _PREFLIGHT_KEYS)
    if unknown_preflight:
        raise ExactPreflightError(f"{path}: unknown preflight keys {unknown_preflight}")
    hold = payload.get("hold") or {}
    if not isinstance(hold, dict):
        raise ExactPreflightError(f"{path}: hold must be an object")
    unknown_hold = sorted(set(hold) - _HOLD_KEYS)
    if unknown_hold:
        raise ExactPreflightError(f"{path}: unknown hold keys {unknown_hold}")

    config = ExactCaptureConfig(
        out_dir=Path(out_dir) if out_dir is not None else Path("."),
        run_id=str(run_id or ""),
        requested_frames=int(payload.get("requested_frames", 3000)),
        precheck_frames=int(preflight.get("precheck_frames", 10)),
        max_discarded=int(payload.get("max_discarded", 0)),
        hold_every=int(hold.get("hold_every", 2)),
        hold_min_us=int(hold.get("hold_min_us", 0)),
        hold_max_us=int(hold.get("hold_max_us", 90_000)),
        timeout_s=float(preflight.get("sample_timeout_s", 3.0)),
        bootstrap_timeout_s=float(preflight.get("bootstrap_timeout_s", 5.0)),
        fence_open_timeout_s=float(preflight.get("fence_open_timeout_s", 20.0)),
        gameplay_timeout_s=float(preflight.get("gameplay_timeout_s", 60.0)),
        accept_current=bool(hold.get("accept_current", payload.get("accept_current", True))),
        trial=bool(payload.get("trial", True)),
        shard_size=int(payload.get("shard_size", 2048)),
        tag=str(payload.get("tag", "exact")),
        build_exe=_resolve_repo_path(build["exe"]),
        build_map=_resolve_repo_path(build["map"]),
        address_table=_resolve_repo_path(build["address_table"]),
        template_dir=Path(template_dir) if template_dir is not None else None,
        work_dir=Path(work_dir) if work_dir is not None else None,
        replay=Path(replay) if replay is not None else None,
        stage=stage,
        verbose=bool(verbose),
    )
    config.collection_provenance = {
        "configPath": _display_path(path),
        "configFileSha256": hashlib.sha256(config_bytes).hexdigest(),
        # Matches f2_labels.evidence_sha; preserve default ensure_ascii=True.
        "configSha256": hashlib.sha256(json.dumps(
            payload, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")).hexdigest(),
    }
    if config.replay is not None:
        config.collection_provenance.update(
            replayPath=_display_path(config.replay),
            replaySha256=sha256_file_lower(config.replay),
        )
    config.validate()
    return config


# ---------------------------------------------------------------------------
# Fence bring-up helpers (fake-able; no game code in this module)
# ---------------------------------------------------------------------------
def verify_fence_pid(session_pid: int, fence_header: Mapping[str, object]) -> int:
    """The fence section must belong to the process we just started."""
    published = int(fence_header.get("pid", 0) or 0)
    if published <= 0:
        raise ExactPreflightError("frame fence section does not publish a PID")
    if int(session_pid) <= 0 or published != int(session_pid):
        raise ExactPreflightError(
            f"stale fence section: it belongs to PID {published}, our session is PID {int(session_pid)}"
        )
    return published


def enable_fence_publication(fence, *, hold_max_us: int) -> None:
    """Turn the publisher on **without** holding, before any ticket wait.

    ``framefence.cpp`` zeroes the ticket and returns early while ``CTL_ENABLE``
    is clear, so a reader that waits for a ticket before enabling can never see
    one.  ``hold_every=0`` means "never hold": this phase only proves the game is
    presenting and lets the reader acknowledge one ordinary ticket.
    """
    fence.configure(
        enable=True,
        pixels=False,
        hold_every=0,
        hold_min_us=0,
        hold_max_us=int(hold_max_us),
    )


def arm_fence_hold(fence, *, hold_every: int, hold_min_us: int, hold_max_us: int) -> None:
    """Configure the actual sampling mode: publish pixels and hold every N frames."""
    fence.configure(
        enable=True,
        pixels=True,
        hold_every=int(hold_every),
        hold_min_us=int(hold_min_us),
        hold_max_us=int(hold_max_us),
    )


def wait_for_gameplay(session, *, timeout: float = 60.0, poll: float = 0.02, min_advance: int = 2):
    """Wait until the game is actually simulating the replayed run.

    Merely being in ``STATE_GAME_MANAGER`` with ``is_replay`` is not enough: a
    replay spends ~1.2 s after the menu walk with a frozen logic clock while the
    stage loads, and every present during that window is a "same frame" but not
    gameplay data.  The clock must advance by ``min_advance`` frames.
    """
    from . import spec

    deadline = time.perf_counter() + float(timeout)
    first_frame: int | None = None
    last_supervisor = None
    while time.perf_counter() < deadline:
        state = session.read_state(with_bullets=False)
        last_supervisor = getattr(state, "supervisor_state", None)
        in_game = last_supervisor == spec.STATE_GAME_MANAGER and bool(getattr(state, "is_replay", False))
        if in_game:
            frame = int(getattr(state, "gameplay_frame", 0) or 0)
            if first_frame is None:
                first_frame = frame
            elif frame - first_frame >= int(min_advance):
                return state
        else:
            first_frame = None
        time.sleep(poll)
    raise ExactCaptureAbort(
        f"gameplay did not start within {float(timeout):.1f}s "
        f"(last supervisor_state={last_supervisor!r}; the logic clock never advanced "
        f"by {int(min_advance)} frames)"
    )


def bootstrap_fence(fence, timeout: float = 5.0, *, poll: float = 0.0005) -> int:
    """Acknowledge one ordinary ticket so the game starts honouring holds.

    Explicit timeout: waiting forever here would look like a hung capture.
    """
    start = int(fence.ticket)
    deadline = time.perf_counter() + float(timeout)
    while time.perf_counter() < deadline:
        current = int(fence.ticket)
        if current and current != start:
            fence.ack(current)
            return current
        time.sleep(poll)
    raise ExactCaptureAbort(
        f"the frame fence never published a new ticket within {float(timeout):.1f}s"
    )


# ---------------------------------------------------------------------------
# Proof manifest (dataset-level) for datasets that cannot claim exact
# ---------------------------------------------------------------------------
def unknown_proof_payload(
    *,
    frames: int,
    source: str,
    requested_frames: int | None = None,
    reason: str = (
        "GDI client-area capture cannot prove that the saved pixels and the memory read "
        "describe the same presented frame"
    ),
) -> dict:
    return {
        "schema": EXACT_MANIFEST_SCHEMA,
        "status": frame_proof.STATUS_COMPLETE,
        "frameProof": frame_proof.PROOF_UNKNOWN,
        "frames": int(frames),
        "exactValidFrames": 0,
        "discarded": 0,
        "checkNames": list(frame_proof.REQUIRED_CHECKS),
        "checkCount": frame_proof.CHECK_COUNT,
        "requestedFrames": None if requested_frames is None else int(requested_frames),
        "source": str(source),
        "cannotBeExact": reason,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }


def write_unknown_proof(out_dir: Path, *, frames: int, source: str, **kwargs) -> dict:
    """Mark a legacy capture directory as ``alignment_unknown`` explicitly."""
    payload = unknown_proof_payload(frames=frames, source=source, **kwargs)
    _write_json_atomic(Path(out_dir) / frame_proof.PROOF_MANIFEST_NAME, payload)
    return payload


# ---------------------------------------------------------------------------
# Writer: PNG + JSONL proof rows + shards with an explicit proof index
# ---------------------------------------------------------------------------
def _state_summary(state) -> dict:
    def number(name: str) -> float | int | None:
        value = getattr(state, name, None)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    return {
        "stage": number("stage"),
        "frame": number("gameplay_frame"),
        "stageFrames": number("stage_frames"),
        "runFrames": number("run_frames"),
        "lives": number("lives"),
        "bombs": number("bombs"),
        "power": number("power"),
        "score": number("score"),
        "graze": number("graze"),
        "deaths": number("deaths"),
        "activeBullets": number("active_bullets"),
        "playerState": number("player_state"),
        "focusMode": number("focus_mode"),
        "playerX": number("player_x"),
        "playerY": number("player_y"),
    }


AUDIT_STATE_NAME = "audit-state.jsonl"
AUDIT_STATE_SCHEMA = "th08-exact-audit-state/1"


def _audit_state(sample, record: Mapping[str, object]) -> dict:
    """Copy exposed same-hold values only; never read the process or encode input.

    Slot identifies a pool slot, not a lifetime: reuse needs an external identity
    mapping. Inactive slots are omitted, but all active slots (not top-64) remain.
    """
    state = sample.state
    names = [item.name for item in fields(state)] if is_dataclass(state) else vars(state)
    state_values = {}
    for name in names:
        value = getattr(state, name)
        if isinstance(value, np.generic):
            value = value.item()
        if value is None or isinstance(value, (str, bool, int, float)):
            state_values[name] = value
    row = {
        "schema": AUDIT_STATE_SCHEMA,
        **{name: record[name] for name in (
            "sampleIndex", "ticket", "logicFrame", "imagePath", "imageSha256"
        )},
        "source": "same-hold FrameSample memory state; not independent visual evidence",
        "studentInput": False,
        "coordinates": "game pixels; image origin offset is state.field_x/state.field_y (normally 32,16)",
        "slotIdentity": "pool slot only; reuse is not a persistent track identity",
        "state": state_values,
        "stateSummary": _state_summary(state),
        "bulletsStatus": "unavailable",
        "bullets": None,
        "activeCount": None,
        "poolSlots": None,
        "readComplete": False,
    }
    bullet_field = getattr(sample, "bullets", None)
    required = ("position", "velocity", "state", "disabled", "half_size", "active_mask")
    missing = [name for name in required if not hasattr(bullet_field, name)]
    if missing:
        row["unavailableReason"] = "sample bullet field lacks: " + ", ".join(missing)
        return row
    position = np.asarray(bullet_field.position)
    count = len(position)
    arrays = {name: np.asarray(getattr(bullet_field, name)) for name in required[1:-1]}
    active = np.asarray(bullet_field.active_mask(), dtype=bool)
    if position.shape != (count, 2) or active.shape != (count,) or any(
        len(value) != count for value in arrays.values()
    ):
        raise ExactCaptureAbort("same-hold audit bullet field has inconsistent array shapes")
    # Only exposed optional fields are saved; type must never be guessed from raw bytes.
    for name in ("type", "bullet_type"):
        if hasattr(bullet_field, name):
            value = np.asarray(getattr(bullet_field, name))
            if value.ndim == 0 or len(value) != count:
                raise ExactCaptureAbort(f"same-hold audit bullet field has invalid {name}")
            arrays[name] = value
    row.update(
        bulletsStatus="available", readComplete=True, poolSlots=count,
        activeCount=int(active.sum()),
        bullets=[{
            "slot": int(slot), "position": position[slot].tolist(),
            **{name: value[slot].tolist() for name, value in arrays.items()},
        } for slot in np.flatnonzero(active)],
    )
    return row


class ExactFrameWriter:
    """Writes one exact run: PNGs, proof rows, shards, and the proof manifest."""

    def __init__(
        self,
        config: ExactCaptureConfig,
        *,
        identity: Mapping[str, object],
        environment: Mapping[str, object],
    ):
        config.validate()
        from .dataset import ShardWriter  # local: obs imports spec, which must stay unimported here

        self.config = config
        self.collection_provenance = dict(config.collection_provenance)
        if config.replay is not None and "replaySha256" not in self.collection_provenance:
            self.collection_provenance.update(
                replayPath=_display_path(config.replay), replaySha256=sha256_file_lower(config.replay)
            )
        self.identity = dict(identity)
        self.environment = dict(environment)
        self.out_dir = Path(config.out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        (self.out_dir / frame_proof.FRAMES_DIRNAME).mkdir(exist_ok=True)
        self.build_ref = frame_proof.identity_ref(self.identity)
        self.environment_ref = frame_proof.identity_ref(self.environment)
        self.rows: list[dict] = []
        self.artifacts: list[dict] = []
        self.cleanup_errors: list[str] = []
        self.published_manifest: dict | None = None
        self.failure_payload: dict | None = None
        self._failed = False
        self._closed = False
        self._shards_closed = False
        self._last_ticket = 0
        self._last_logic_frame = -1
        self._proof_handle = (self.out_dir / frame_proof.PROOF_ROWS_NAME).open("x", encoding="utf-8")
        self._audit_handle = (self.out_dir / AUDIT_STATE_NAME).open("x", encoding="utf-8", newline="\n")
        self._audit_digest = hashlib.sha256()
        self._audit_rows = 0
        self._shards = ShardWriter(
            self.out_dir,
            shard_size=config.shard_size,
            tag=config.tag,
            provenance={
                "frameProof": frame_proof.PROOF_EXACT,
                "proofSchema": EXACT_MANIFEST_SCHEMA,
                "proofSidecar": frame_proof.PROOF_ROWS_NAME,
                "proofIndexKey": "proof_index",
                "runId": config.run_id,
                "requestedFrames": int(config.requested_frames),
                "trialMode": bool(config.trial),
                **dict(config.extra_provenance or {}),
            },
            extra_arrays={"proof_index": "int32"},
            strict_meta=True,
        )

    # -- writing ----------------------------------------------------------
    def add(self, sample, *, observation, action, meta: Mapping[str, object]) -> dict:
        index = len(self.rows)
        problems = list(getattr(sample, "problems", []) or [])
        if problems:
            raise ExactCaptureAbort(f"sample {index}: " + "; ".join(problems))
        telemetry = getattr(sample, "telemetry", None)
        state = getattr(sample, "state", None)
        pixels = getattr(sample, "pixels", None)
        if telemetry is None or state is None:
            raise ExactCaptureAbort(f"sample {index}: sampler returned no telemetry/state")
        if pixels is None:
            raise ExactCaptureAbort(f"sample {index}: sampler returned no pixels")
        ticket = int(getattr(sample, "ticket", 0) or 0)
        if ticket <= 0:
            raise ExactCaptureAbort(f"sample {index}: missing ticket")
        if ticket <= self._last_ticket:
            raise ExactCaptureAbort(
                f"sample {index}: ticket {ticket} is not increasing (previous {self._last_ticket})"
            )
        logic_frame = int(getattr(telemetry, "logic_frame", -1))
        if logic_frame < 0:
            raise ExactCaptureAbort(f"sample {index}: invalid logic frame {logic_frame}")
        if logic_frame < self._last_logic_frame:
            raise ExactCaptureAbort(
                f"sample {index}: logic frame went backwards ({logic_frame} < {self._last_logic_frame})"
            )

        try:
            png_bytes = frame_proof.encode_png_bytes(pixels)
            pixel_sha = frame_proof.pixel_sha256(pixels)
        except Exception as exc:
            raise ExactCaptureAbort(f"sample {index}: PNG encode failed ({exc})") from exc
        png_sha = hashlib.sha256(png_bytes).hexdigest()
        relative = f"{frame_proof.FRAMES_DIRNAME}/{index:06d}-ticket-{ticket:06d}.png"
        target = self.out_dir / relative
        try:
            target.write_bytes(png_bytes)
        except OSError as exc:
            raise ExactCaptureAbort(f"sample {index}: writing {relative} failed ({exc})") from exc
        if target.stat().st_size != len(png_bytes):
            raise ExactCaptureAbort(f"sample {index}: {relative} is truncated on disk")

        record = frame_proof.FrameProofRecord(
            proof=frame_proof.PROOF_EXACT,
            logic_frame=logic_frame,
            ticket=ticket,
            checks=dict(getattr(sample, "checks", {}) or {}),
            image_sha256=png_sha,
            image_path=relative,
            build={},
            environment={},
            hold_us=int(getattr(telemetry, "hold_last_us", 0) or 0),
            sample_index=index,
            hold_phase=int(getattr(telemetry, "hold_phase", 0) or 0),
            pixel_sha256=pixel_sha,
            state_summary=_state_summary(state),
            input_readback=int(getattr(state, "gui_input_current", 0) or 0),
            timings_us=dict(getattr(sample, "timings_us", {}) or {}),
            build_ref=self.build_ref,
            environment_ref=self.environment_ref,
        )
        problems = frame_proof.validate_exact_row(
            record, build=self.identity, environment=self.environment
        )
        if problems:
            try:
                target.unlink()  # never leave an unreferenced PNG behind
            except OSError:
                pass
            raise ExactCaptureAbort(f"sample {index}: " + "; ".join(problems))

        audit_line = json.dumps(_audit_state(sample, record.as_dict()), sort_keys=True, allow_nan=False) + "\n"
        self._audit_handle.write(audit_line)
        self._audit_handle.flush()
        self._audit_digest.update(audit_line.encode("utf-8"))
        self._audit_rows += 1
        self._proof_handle.write(json.dumps(record.as_dict(), sort_keys=True) + "\n")
        self._proof_handle.flush()
        self.rows.append(record.as_dict())
        self.artifacts.append({"path": relative, "bytes": len(png_bytes), "sha256": png_sha})
        shard_meta = dict(meta)
        shard_meta["proof_index"] = index
        self._shards.add(observation, action, shard_meta)
        self._last_ticket = ticket
        self._last_logic_frame = logic_frame
        return record.as_dict()

    # -- verification and publication ------------------------------------
    def _read_rows(self) -> list[dict]:
        path = self.out_dir / frame_proof.PROOF_ROWS_NAME
        rows: list[dict] = []
        try:
            for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
                if not line.strip():
                    raise ExactCaptureAbort(f"{path}: blank proof row at line {line_number}")
                rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ExactCaptureAbort(f"{path}: unreadable proof row ({exc})") from exc
        return rows

    def _check_shard_indices(self, frames: int) -> list[dict]:
        shards: list[dict] = []
        combined: list[int] = []
        for name in list(self._shards.shards):
            path = self.out_dir / name
            if not path.is_file():
                raise ExactCaptureAbort(f"shard {name} is missing")
            with np.load(path) as data:
                if "proof_index" not in data.files:
                    raise ExactCaptureAbort(f"shard {name} has no explicit proof_index array")
                index = np.asarray(data["proof_index"])
                if index.ndim != 1 or index.shape[0] != int(data["action"].shape[0]):
                    raise ExactCaptureAbort(f"shard {name}: proof_index does not match its frames")
                values = [int(value) for value in index]
            combined.extend(values)
            shards.append(
                {
                    "name": name,
                    "frames": len(values),
                    "proofIndexKey": "proof_index",
                    "firstSampleIndex": values[0] if values else None,
                    "lastSampleIndex": values[-1] if values else None,
                }
            )
        if combined != list(range(frames)):
            raise ExactCaptureAbort(
                "shard proof_index arrays do not cover the proof rows one-to-one "
                f"(got {len(combined)} indices for {frames} rows)"
            )
        return shards

    def _recheck_artifacts(self, *, verify_pixels: bool) -> None:
        frames_dir = self.out_dir / frame_proof.FRAMES_DIRNAME
        for index, artifact in enumerate(self.artifacts):
            path = self.out_dir / artifact["path"]
            if not path.is_file():
                raise ExactCaptureAbort(f"artifact {artifact['path']} is missing")
            if path.stat().st_size != int(artifact["bytes"]):
                raise ExactCaptureAbort(f"artifact {artifact['path']} changed size")
            if sha256_file_lower(path) != artifact["sha256"]:
                raise ExactCaptureAbort(f"artifact {artifact['path']} does not match its recorded SHA")
            if verify_pixels:
                try:
                    decoded = frame_proof.decode_png_pixels(path)
                except Exception as exc:
                    raise ExactCaptureAbort(f"artifact {path.name} cannot be decoded ({exc})") from exc
                if frame_proof.pixel_sha256(decoded) != self.rows[index]["pixelSha256"]:
                    raise ExactCaptureAbort(f"artifact {path.name} pixel content changed")
        on_disk = sorted(
            entry.name for entry in frames_dir.iterdir() if entry.is_file()
        )
        expected = sorted(Path(artifact["path"]).name for artifact in self.artifacts)
        if on_disk != expected:
            raise ExactCaptureAbort(
                f"{frame_proof.FRAMES_DIRNAME}/ holds {len(on_disk)} files for {len(expected)} rows"
            )

    def finalize(self, *, cleanup_errors: list[str] | None = None) -> dict:
        if self.published_manifest is not None:
            return self.published_manifest
        if self._failed:
            raise ExactCaptureError("this run already reported a failure; refusing to publish")
        self._close_handles()
        self._shards_closed = True
        summary = self._shards.close()
        frames = len(self.rows)
        if frames == 0:
            raise ExactCaptureAbort("no frames were written")
        rows = self._read_rows()
        if len(rows) != frames:
            raise ExactCaptureAbort(f"{frame_proof.PROOF_ROWS_NAME} has {len(rows)} rows for {frames} frames")
        if rows != self.rows:
            raise ExactCaptureAbort("proof rows changed between write and re-read")
        for position, row in enumerate(rows):
            if int(row.get("sampleIndex", -1)) != position:
                raise ExactCaptureAbort(f"proof row {position} has sampleIndex {row.get('sampleIndex')!r}")
            if row.get("proof") != frame_proof.PROOF_EXACT:
                raise ExactCaptureAbort(f"proof row {position} is not exact")
        if len(self.artifacts) != frames:
            raise ExactCaptureAbort(f"{len(self.artifacts)} PNGs for {frames} rows")
        if int(summary["frames"]) != frames:
            raise ExactCaptureAbort(f"shards hold {summary['frames']} frames, proof rows {frames}")
        shards = self._check_shard_indices(frames)
        self._recheck_artifacts(verify_pixels=bool(self.config.verify_pixels_on_publish))
        tickets = [int(row["ticket"]) for row in rows]
        logic_frames = [int(row["logicFrame"]) for row in rows]
        if any(a >= b for a, b in zip(tickets, tickets[1:])):
            raise ExactCaptureAbort("tickets are not strictly increasing")
        if any(a > b for a, b in zip(logic_frames, logic_frames[1:])):
            raise ExactCaptureAbort("logic frames are not monotonic")
        # A frozen clock means every present contains the same simulated frame
        # (stage load / pause).  Those frames are "exact" but not gameplay data,
        # so a run that never advanced must not be published as a capture.
        if frames >= 3 and logic_frames[-1] <= logic_frames[0]:
            raise ExactCaptureAbort(
                "the game logic clock never advanced across the run "
                f"({logic_frames[0]}..{logic_frames[-1]}); refusing to publish frozen-frame data"
            )
        audit_path = self.out_dir / AUDIT_STATE_NAME
        if self._audit_rows != frames or sha256_file_lower(audit_path) != self._audit_digest.hexdigest():
            raise ExactCaptureAbort("audit state rows changed between write and publication")
        audit_asset = {
            "schema": AUDIT_STATE_SCHEMA, "path": AUDIT_STATE_NAME,
            "sha256": sha256_file_lower(audit_path), "bytes": audit_path.stat().st_size,
            "rows": self._audit_rows, "studentInput": False,
            "source": "same-hold memory state; not independent visual evidence",
        }
        precheck_required = min(int(self.config.precheck_frames), frames)
        manifest = {
            "schema": EXACT_MANIFEST_SCHEMA,
            "status": frame_proof.STATUS_COMPLETE,
            "invalidExact": False,
            "frameProof": frame_proof.PROOF_EXACT,
            "runId": self.config.run_id,
            "collectionProvenance": dict(self.collection_provenance),
            "publishedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "requestedFrames": int(self.config.requested_frames),
            "frames": frames,
            "exactValidFrames": frames,
            # A published run has zero discards by construction: the first failed
            # sample aborts and produces a failure report instead.
            "discarded": 0,
            "checkNames": list(frame_proof.REQUIRED_CHECKS),
            "checkCount": frame_proof.CHECK_COUNT,
            "trialMode": bool(self.config.trial),
            "teacherLabels": "disabled",
            "imageContract": frame_proof.pixel_contract(),
            "build": dict(self.identity),
            "environment": dict(self.environment),
            "proofRows": {
                "path": frame_proof.PROOF_ROWS_NAME,
                "rows": frames,
                "sha256": sha256_file_lower(self.out_dir / frame_proof.PROOF_ROWS_NAME),
            },
            "auditState": audit_asset,
            "shards": shards,
            "artifacts": list(self.artifacts),
            "tickets": {"first": tickets[0], "last": tickets[-1], "distinct": len(set(tickets))},
            "logicFrames": {"first": logic_frames[0], "last": logic_frames[-1]},
            "precheck": {
                "required": int(self.config.precheck_frames),
                "frames": precheck_required,
                "passed": precheck_required,
                "mode": "every_frame_validated",
            },
            "cleanupErrors": list(cleanup_errors if cleanup_errors is not None else self.cleanup_errors),
        }
        _write_json_atomic(self.out_dir / frame_proof.PROOF_MANIFEST_NAME, manifest)
        self.published_manifest = manifest
        return manifest

    def fail(
        self,
        reason: str,
        *,
        cleanup_errors: list[str] | None = None,
        discarded: int = 0,
    ) -> dict:
        """Record an invalid_exact failure; never writes a success manifest."""
        if self.published_manifest is not None:
            raise ExactCaptureError("refusing to overwrite a published exact manifest with a failure")
        if self._failed:
            return self.failure_payload
        self._failed = True
        errors: list[str] = []
        try:
            self._close_handles(errors)
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(f"proof handle close failed: {type(exc).__name__}: {exc}")
        try:
            if not self._shards_closed:
                self._shards_closed = True
                self._shards.close()
        except Exception as exc:
            errors.append(f"shard close failed: {type(exc).__name__}: {exc}")
        payload = {
            "schema": EXACT_MANIFEST_SCHEMA,
            "status": frame_proof.STATUS_FAILED,
            "invalidExact": True,
            "frameProof": frame_proof.PROOF_EXACT,
            "runId": self.config.run_id,
            "collectionProvenance": dict(self.collection_provenance),
            "failedAt": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "reason": str(reason),
            "requestedFrames": int(self.config.requested_frames),
            "frames": len(self.rows),
            "exactValidFrames": 0,
            "discarded": int(discarded),
            "artifacts": list(self.artifacts),
            "build": dict(self.identity),
            "environment": dict(self.environment),
            "trialMode": bool(self.config.trial),
            "cleanupErrors": list(cleanup_errors if cleanup_errors is not None else []) + errors,
            "publishedProof": False,
        }
        _write_json_atomic(self.out_dir / frame_proof.FAILURE_NAME, payload)
        self.failure_payload = payload
        return payload

    def _close_handles(self, errors: list[str] | None = None) -> None:
        if self._closed:
            return
        self._closed = True
        for name, handle in (("proof", self._proof_handle), ("audit", self._audit_handle)):
            try:
                handle.close()
            except Exception as exc:  # pragma: no cover - defensive
                if errors is not None:
                    errors.append(f"{name} handle close failed: {type(exc).__name__}: {exc}")
                else:
                    raise

    def close(self) -> None:
        """Release handles without publishing (used by tests/cleanup)."""
        if not self._closed:
            self._close_handles()


# ---------------------------------------------------------------------------
# The capture loop
# ---------------------------------------------------------------------------
def _default_encoder(sample) -> tuple[object, tuple[int, int, int, int], dict]:
    from . import obs, spec

    field = getattr(sample, "bullets", None)
    if field is None:
        raise ExactCaptureAbort("sample does not carry the bullet field read inside the hold")
    state = sample.state
    action = spec.buttons_to_action(int(getattr(state, "gui_input_current", 0) or 0))
    meta = {
        "frame": int(state.gameplay_frame),
        "stage": int(state.stage),
        "score": int(state.score),
        "graze": int(state.graze),
        "lives": float(state.lives),
        "bombs": float(state.bombs),
        "power": float(state.power),
        "deaths": int(state.deaths),
    }
    return obs.encode(state, field), action, meta


def _count_discard_events(sampler) -> int:
    failures = getattr(sampler, "failures", None)
    if failures:
        return len(failures)
    return 0


def run_exact_capture(
    config: ExactCaptureConfig,
    sampler,
    *,
    identity: Mapping[str, object],
    environment: Mapping[str, object],
    encoder: Callable | None = None,
    cleanup: Callable[[], None] | None = None,
) -> dict:
    """Consume a fail-closed sampler into a verified exact dataset.

    ``sampler`` needs ``next(timeout=..., attempts=..., fail_fast=...)`` (the
    real one is :class:`touhou_rl.framefence.FenceFrameSampler`); tests inject a
    fake.  ``cleanup`` releases the game and runs *before* publication, so a
    cleanup problem is recorded instead of lost, and a capture problem never
    skips it.
    """
    config.validate()
    encode = encoder or _default_encoder
    writer = ExactFrameWriter(config, identity=identity, environment=environment)
    cleaned = False

    def run_cleanup() -> list[str]:
        nonlocal cleaned
        if cleaned:
            return []
        cleaned = True
        errors: list[str] = []
        if cleanup is not None:
            try:
                reported = cleanup()
            except BaseException as exc:  # a cleanup interrupt must not hide the capture failure
                errors.append(f"{type(exc).__name__}: {exc}")
            else:
                if isinstance(reported, (list, tuple)):
                    errors.extend(str(item) for item in reported)
        return errors

    try:
        for index in range(int(config.requested_frames)):
            sample = sampler.next(
                timeout=float(config.timeout_s), attempts=1, fail_fast=True
            )
            if sample is None:
                reason = getattr(sampler, "last_failure", None) or "sampler returned no sample"
                raise ExactCaptureAbort(f"sample {index}: {reason}")
            if not getattr(sample, "strict_ok", True):
                raise ExactCaptureAbort(
                    f"sample {index}: " + "; ".join(getattr(sample, "problems", []) or ["not strict_ok"])
                )
            observation, action, meta = encode(sample)
            writer.add(sample, observation=observation, action=action, meta=meta)
            if config.verbose and (index + 1) % 100 == 0:
                print(
                    f"[exact] {index + 1}/{config.requested_frames} frames "
                    f"ticket={int(getattr(sample, 'ticket', 0))}",
                    flush=True,
                )
        cleanup_errors = run_cleanup()
        return writer.finalize(cleanup_errors=cleanup_errors)
    except BaseException as exc:
        cleanup_errors = run_cleanup()
        discarded = _count_discard_events(sampler)
        if discarded == 0 and isinstance(exc, ExactCaptureAbort):
            discarded = 1
        try:
            writer.fail(f"{type(exc).__name__}: {exc}", cleanup_errors=cleanup_errors, discarded=discarded)
        except Exception as report_error:  # never mask the capture failure
            print(f"[exact] could not write the failure report: {report_error}", file=sys.stderr, flush=True)
        raise


__all__ = [
    "ExactCaptureConfig",
    "ExactCaptureError",
    "ExactCaptureAbort",
    "ExactDependencyError",
    "ExactFrameWriter",
    "ExactPreflightError",
    "activate_address_table",
    "arm_fence_hold",
    "bootstrap_fence",
    "collect_environment",
    "enable_fence_publication",
    "inspect_build",
    "load_exact_config",
    "map_preferred_base",
    "pe_image",
    "run_exact_capture",
    "sha256_file_lower",
    "unknown_proof_payload",
    "verify_fence_pid",
    "verify_loaded_address_source",
    "wait_for_gameplay",
    "write_unknown_proof",
]
