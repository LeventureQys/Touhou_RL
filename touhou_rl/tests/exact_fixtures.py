"""Shared fixtures for the v3.7.5 WP1 exact-capture tests.

No game, no fence section, no GPU: a synthetic PE/map/address-table build, a
synthetic ``FrameSample`` and a scripted sampler.  The point is to exercise the
fail-closed logic around the real protocol, not to fake a capture.
"""

from __future__ import annotations

import hashlib
import json
import struct
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from touhou_rl import exact_capture, frame_proof, framefence, obs

PIXELS = np.zeros((480, 640, 3), dtype=np.uint8)


# ---------------------------------------------------------------------------
# Synthetic build identity: a real PE32 header, a real map, a real table
# ---------------------------------------------------------------------------
def write_fake_pe(path: Path, *, text: bytes = b"\x90" * 64, image_base: int = 0x00400000) -> Path:
    """Minimal PE32 with one ``.text`` section (enough for the identity checks)."""
    e_lfanew = 0x80
    optional_size = 0xE0
    section_offset = e_lfanew + 24 + optional_size
    data = bytearray(0x400)
    data[0:2] = b"MZ"
    struct.pack_into("<I", data, 0x3C, e_lfanew)
    data[e_lfanew : e_lfanew + 4] = b"PE\0\0"
    struct.pack_into("<H", data, e_lfanew + 4, 0x014C)  # i386
    struct.pack_into("<H", data, e_lfanew + 6, 1)  # one section
    struct.pack_into("<H", data, e_lfanew + 20, optional_size)
    optional_offset = e_lfanew + 24
    struct.pack_into("<H", data, optional_offset, 0x10B)  # PE32
    struct.pack_into("<I", data, optional_offset + 28, image_base)
    section_header = section_offset
    data[section_header : section_header + 8] = b".text\0\0\0"
    struct.pack_into("<I", data, section_header + 8, len(text))  # VirtualSize
    struct.pack_into("<I", data, section_header + 12, 0x1000)  # VirtualAddress
    raw_pointer = section_offset + 40
    struct.pack_into("<I", data, section_header + 16, len(text))  # SizeOfRawData
    struct.pack_into("<I", data, section_header + 20, raw_pointer)  # PointerToRawData
    data[raw_pointer : raw_pointer + len(text)] = text
    Path(path).write_bytes(bytes(data))
    return Path(path)


def write_fake_build(directory: Path, *, shift: int = 0x3000) -> dict:
    """Create ``th08.exe`` / ``th08.map`` / address table with shifted globals."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    exe = write_fake_pe(directory / "th08.exe")
    map_path = directory / "th08.map"
    map_path.write_text(
        " th08\n\n Preferred load address is 00400000\n\n"
        " Start         Length     Name                   Class\n"
        " 0001:00000000 00000040H .text                   CODE\n",
        encoding="utf-8",
    )
    symbols = {
        name: {"address": f"0x{address + shift:08X}"}
        for name, address in _SYMBOL_DEFAULTS.items()
    }
    table = directory / "frame-fence-addresses.json"
    table.write_text(
        json.dumps(
            {
                "schema": "th08-map-addresses/1",
                "map": "th08.map",
                "mapSha256": hashlib.sha256(map_path.read_bytes()).hexdigest().upper(),
                "imageBase": "0x00400000",
                "symbols": symbols,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return {"exe": exe, "map": map_path, "table": table, "shift": shift}


_SYMBOL_DEFAULTS = {
    "g_Supervisor": 0x017DC380,
    "g_GameManager": 0x0161C7A0,
    "g_Player": 0x017E3120,
    "g_BulletManager": 0x00F620B8,
    "g_EnemyManager": 0x00585148,
    "g_ItemManager": 0x01660880,
    "g_ReplayManager": 0x018C5C50,
    "g_TitleScreen": 0x018CB030,
    "g_CurFrameInput": 0x0165A808,
    "g_LastFrameInput": 0x0165A804,
    "g_GuiMessageInputCurrent": 0x0161C674,
    "g_GuiMessageInputPrevious": 0x0161C678,
    "g_Gui": 0x0161C680,
}


def fake_spec_module(table: Path, *, break_symbol: str | None = None):
    """A stand-in for ``touhou_rl.spec`` bound to the synthetic address table."""
    payload = json.loads(Path(table).read_text(encoding="utf-8"))
    module = SimpleNamespace()
    module.ADDRESS_FILE_ENV = exact_capture.ADDRESS_FILE_ENV
    module.IMAGE_BASE = int(payload["imageBase"], 16)
    module.ADDRESS_SOURCE = {
        "addressFile": str(Path(table).resolve()),
        "addressFileSha256": payload["mapSha256"],
        "addressFileImageBase": module.IMAGE_BASE,
    }
    module._ADDR_OVERRIDES = {}
    for symbol, attribute in exact_capture.ADDRESS_SYMBOL_ATTRIBUTES.items():
        address = int(payload["symbols"][symbol]["address"], 16)
        if break_symbol == symbol:
            address += 0x10
        setattr(module, attribute, address)
        module._ADDR_OVERRIDES[symbol] = address
    return module


def build_identity(build: dict) -> dict:
    return exact_capture.inspect_build(build["exe"], build["map"], build["table"])


def fake_environment() -> dict:
    return {
        "platform": "Windows-test-10.0",
        "python": "3.12.10",
        "machine": "AMD64",
        "gpu": ["Fake Adapter 1.2.3"],
        "gitHead": "0123456789abcdef0123456789abcdef01234567",
        "display": {"windowMode": "windowed", "desktop": [1920, 1080], "dpiAware": "test"},
    }


# ---------------------------------------------------------------------------
# Samples and samplers
# ---------------------------------------------------------------------------
def passing_checks() -> dict:
    return {name: True for name in frame_proof.REQUIRED_CHECKS}


def make_state(logic_frame: int = 5000, *, stage: int = 0, input_mask: int = 0x0100,
               gui_current: int | None = None, gui_previous: int | None = None) -> SimpleNamespace:
    """A same-hold state read; ``gui_*`` are the words the game consumed.

    ``gui_input_current``/``gui_input_previous`` are the replay-fed inputs
    (``g_GuiMessageInputCurrent``), never the physical keyboard (``input_mask``).
    """
    return SimpleNamespace(
        player_x=192.5,
        player_y=384.25,
        player_vx=0.0,
        player_vy=0.0,
        player_state=0,
        focus_mode=0,
        gameplay_frame=logic_frame,
        stage_frames=max(0, logic_frame - 100),
        input_mask=input_mask,
        gui_input_current=input_mask if gui_current is None else gui_current,
        gui_input_previous=input_mask if gui_previous is None else gui_previous,
        active_bullets=7,
        stage=stage,
        score=100,
        graze=3,
        lives=2,
        bombs=3,
        power=1.0,
        deaths=0,
    )


def make_sample(
    *,
    ticket: int = 11,
    logic_frame: int = 5000,
    checks: dict | None = None,
    pixels: np.ndarray | None = None,
    hold_us: int = 8_000,
    hold_phase: int = 1,
    state: SimpleNamespace | None = None,
) -> framefence.FrameSample:
    """A ``FrameSample`` the way a successful fence hold produces one."""
    state = state or make_state(logic_frame)
    telemetry = framefence.FenceTelemetry(
        ticket=ticket,
        logic_frame=logic_frame,
        stage_frames=logic_frame - 100,
        run_frames=logic_frame,
        player_state=0,
        focus_mode=0,
        input_mask=int(state.input_mask),
        gui_input_current=int(state.gui_input_current),
        active_bullets=7,
        digest_ticket=ticket,
        hold_phase=hold_phase,
        hold_last_us=hold_us,
        _bits=tuple(
            struct.unpack("<I", struct.pack("<f", value))[0]
            for value in (state.player_x, state.player_y, 0.0, 0.0)
        ),
    )
    return framefence.FrameSample(
        ticket=ticket,
        telemetry=telemetry,
        state=state,
        checks=dict(passing_checks() if checks is None else checks),
        timings_us={"wait": 10.0, "blit": 20.0, "state": 30.0, "digest": 5.0, "pixels": 4.0, "total": 69.0},
        pixels=np.zeros((480, 640, 3), dtype=np.uint8) if pixels is None else pixels,
        bullets=SimpleNamespace(raw=np.zeros((4, 4), dtype=np.uint8)),
    )


def encode_sample(_sample) -> tuple[object, tuple[int, int, int, int], dict]:
    """Deterministic encoder so tests do not depend on real state encoding."""
    return (
        obs.empty_observation(),
        (1, 1, 0, 0),
        {"frame": 0, "stage": 0, "score": 0, "graze": 0, "lives": 2, "bombs": 3, "power": 0, "deaths": 0},
    )


class ScriptedSampler:
    """Replays a script: a ``FrameSample``, ``None`` (failed attempt) or an exception."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = 0
        self.fail_fast_calls = 0
        self.failures: list[str] = []
        self.last_failure: str | None = None

    def next(self, timeout: float = 2.0, attempts: int = 8, fail_fast: bool | None = None):
        self.calls += 1
        if fail_fast:
            self.fail_fast_calls += 1
        if not self.script:
            self.last_failure = "script exhausted"
            self.failures.append(self.last_failure)
            return None
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if item is None:
            self.last_failure = "scripted hold failure"
            self.failures.append(self.last_failure)
            return None
        return item


def exact_config(
    out_dir: Path,
    build: dict,
    *,
    requested_frames: int = 3,
    precheck_frames: int = 10,
    trial: bool = True,
    shard_size: int = 2048,
    **overrides,
) -> exact_capture.ExactCaptureConfig:
    payload = {
        "out_dir": Path(out_dir),
        "run_id": "wp1-test",
        "requested_frames": requested_frames,
        "precheck_frames": precheck_frames,
        "trial": trial,
        "shard_size": shard_size,
        "build_exe": Path(build["exe"]),
        "build_map": Path(build["map"]),
        "address_table": Path(build["table"]),
        "verbose": False,
    }
    payload.update(overrides)
    return exact_capture.ExactCaptureConfig(**payload)


def run_exact(tmp_path: Path, samples, *, requested_frames: int | None = None, **config_overrides):
    """Build a small exact dataset; returns ``(manifest, config, sampler, out_dir)``."""
    build = write_fake_build(tmp_path / "build")
    out_dir = Path(tmp_path) / "dataset"
    config = exact_config(
        out_dir,
        build,
        requested_frames=len(samples) if requested_frames is None else requested_frames,
        **config_overrides,
    )
    identity = build_identity(build)
    sampler = ScriptedSampler(samples)
    manifest = exact_capture.run_exact_capture(
        config,
        sampler,
        identity=identity,
        environment=fake_environment(),
        encoder=encode_sample,
    )
    return manifest, config, sampler, out_dir, build, identity


def shard_keys(out_dir: Path) -> list[str]:
    names = sorted(Path(out_dir).glob("*.npz"))
    if not names:
        return []
    with np.load(names[0]) as data:
        return list(data.files)


def wait_until(predicate, timeout: float = 1.0) -> bool:
    deadline = time.perf_counter() + timeout
    while time.perf_counter() < deadline:
        if predicate():
            return True
        time.sleep(0.001)
    return predicate()
