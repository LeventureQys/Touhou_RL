"""Tests for the environment doctor (``tools/rl/th08_environment.py``).

The doctor answers "is the game really here and runnable?" without launching it.
These tests pin the answer on a synthetic tree so the tool cannot silently start
reporting "ready" when a build, an asset or the address-table association is
missing.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

import exact_fixtures as fx

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "tools" / "rl") not in sys.path:
    sys.path.insert(0, str(ROOT / "tools" / "rl"))

import th08_environment as doctor  # noqa: E402


def _synthetic_game(root: Path) -> dict:
    """A minimal but complete-looking TH08 tree (no game code is executed)."""
    th08 = root / "third_party/th08"
    for name in ("main.cpp", "framefence.cpp", "GameManager.cpp", "Player.cpp", "Supervisor.cpp"):
        (th08 / "src").mkdir(parents=True, exist_ok=True)
        (th08 / "src" / name).write_text("// stub\n", encoding="utf-8")
    (th08 / "scripts").mkdir(parents=True, exist_ok=True)
    for name in ("build.py", "configure.py", "fence-addresses.py"):
        (th08 / "scripts" / name).write_text("# stub\n", encoding="utf-8")
    build = fx.write_fake_build(th08 / "build_fence")
    (th08 / "build").mkdir(parents=True, exist_ok=True)
    (th08 / "resources").mkdir(parents=True, exist_ok=True)
    canonical = fx.write_fake_pe(th08 / "build/th08.exe", text=b"\x90" * 32)
    target = fx.write_fake_pe(th08 / "resources/th08.exe", text=b"\x90" * 16)
    for template, exe in (("build/play", canonical), ("build/play_fence", build["exe"])):
        directory = th08 / template
        directory.mkdir(parents=True, exist_ok=True)
        (directory / "th08.exe").write_bytes(Path(exe).read_bytes())
        (directory / "th08.dat").write_bytes(b"\0" * 64)
        (directory / "thbgm.dat").write_bytes(b"\0" * 32)
        (directory / "score.dat").write_bytes(b"\0" * 8)
    (th08 / "build/rl/old-session").mkdir(parents=True, exist_ok=True)
    return {"root": root, "th08": th08, "build": build, "canonical": canonical, "target": target}


def test_collect_reports_a_runnable_game(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": False, "pids": []})
    facts = doctor.collect(tree["root"])
    verdict = facts["verdict"]
    assert facts["schema"] == "th08-environment/1"
    assert facts["source"]["cpp_count"] == 5
    assert facts["source"]["key_sources"]["framefence.cpp"] is True
    assert verdict["game_source_present"] is True
    assert verdict["fence_build_present"] is True
    assert verdict["fence_identity_valid"] is True
    assert verdict["game_assets_present"] is True
    assert verdict["game_runnable"] is True
    assert verdict["exit_code"] == 0
    assert facts["templates"]["play_fence"]["exe_matches_build"] is True
    assert facts["prior_sessions"]["count"] == 1
    assert doctor.main(["--root", str(tree["root"]), "--json"]) == 0


def test_canonical_build_is_classified(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": False, "pids": []})
    canonical_sha = doctor._sha256(tree["canonical"])
    monkeypatch.setattr(
        doctor.exact_capture,
        "CANONICAL_EXE_SHA256",
        doctor.exact_capture.CANONICAL_EXE_SHA256 + (canonical_sha,),
    )
    facts = doctor.collect(tree["root"])
    assert facts["binaries"]["build"]["kind"] == "canonical"
    assert facts["binaries"]["fence"]["kind"] == "variant"


def test_missing_asset_makes_the_game_not_runnable(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": False, "pids": []})
    (tree["th08"] / "build/play_fence/th08.dat").unlink()
    facts = doctor.collect(tree["root"])
    assert facts["verdict"]["game_assets_present"] is False
    assert facts["verdict"]["game_runnable"] is False
    assert facts["verdict"]["exit_code"] == 3
    assert doctor.main(["--root", str(tree["root"]), "--json"]) == 3


def test_stale_address_table_is_a_contract_failure(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": False, "pids": []})
    map_path = tree["th08"] / "build_fence/th08.map"
    map_path.write_text(map_path.read_text(encoding="utf-8") + "\n; relinked\n", encoding="utf-8")
    facts = doctor.collect(tree["root"])
    assert facts["verdict"]["fence_identity_valid"] is False
    assert "stale" in (facts["fence_identity_error"] or "")
    assert facts["verdict"]["game_runnable"] is False
    assert facts["verdict"]["exit_code"] == 2


def test_missing_fence_exe_is_a_dependency_failure(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": False, "pids": []})
    (tree["th08"] / "build_fence/th08.exe").unlink()
    facts = doctor.collect(tree["root"])
    assert facts["verdict"]["fence_build_present"] is False
    assert facts["verdict"]["exit_code"] == 3


def test_running_process_is_reported_not_started(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": True, "pids": [4242]})
    facts = doctor.collect(tree["root"])
    assert facts["verdict"]["game_running_now"] is True
    assert facts["running_process"]["pids"] == [4242]


def test_snapshot_write_and_ascii_render(tmp_path, monkeypatch):
    tree = _synthetic_game(tmp_path)
    monkeypatch.setattr(doctor, "_running_games", lambda: {"checked": True, "running": False, "pids": []})
    facts = doctor.collect(tree["root"])
    path = doctor.write_snapshot(facts, tmp_path / "snapshots")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["verdict"]["game_runnable"] is True
    assert path.name.startswith("environment-")
    assert doctor.render(facts).encode("ascii")  # console-safe output
