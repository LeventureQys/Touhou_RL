"""WP00 evidence/state contract tests.

These tests do not launch the game, train or collect data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from touhou_rl.v410 import evidence as ev


SHA = "a" * 64


def _state(tmp_path: Path) -> Path:
    payload = {
        "schema": ev.STATE_SCHEMA,
        "spec": "Document/Update/Alpha/v4.1.0/README.md",
        "spec_sha256": SHA,
        "project_objective": "active",
        "active_wp": "WP00",
        "source_commit": "ca1ae8bee4d6fd43cc932e4b84970a2d0130864a",
        "runtime_config_sha256": None,
        "protocol_sha256": None,
        "gates": {f"G410-{index}": "not_started" for index in range(8)},
        "work_packages": {"WP00": "in_progress"},
        "running_jobs": [],
        "evidence_index": None,
        "budget": {"authorized_remaining_gpu_h": 160},
        "blockers": [],
        "next_actions": ["WP00"],
        "updated_at": "2026-11-13T00:00:00+08:00",
    }
    path = tmp_path / "state.json"
    ev.atomic_write_json(path, payload)
    return path


def _entry(asset_id: str, kind: str, path: Path, **extra: object) -> dict:
    entry = {
        "id": asset_id,
        "kind": kind,
        "status": "verified",
        "path": str(path),
        "sha256": SHA,
    }
    entry.update(extra)
    return entry


def _all_required(tmp_path: Path) -> list[dict]:
    file_ids = {
        "spec_v410",
        "retail_original",
        "d1_full_gate",
        "v3_bc1",
        "v3_bc2",
        "v3_full",
        "m1",
        "human_reference",
        "g1_s1n_runs",
        "g1_psn_runs",
        "python_env",
    }
    entries: list[dict] = []
    for asset_id in sorted(file_ids):
        target = tmp_path / f"{asset_id}.bin"
        target.write_bytes(b"x")
        entries.append(_entry(asset_id, "environment" if asset_id in {"retail_original", "python_env"} else "evidence", target))
    for asset_id in ("engine_rl_v3", "engine_rl_laser"):
        entries.append(
            _entry(asset_id, "environment", f"/root/Touhou_RL/{asset_id}", probe="wsl")
        )
    for asset_id in ("windows_checkout", "wsl_checkout"):
        target = tmp_path / asset_id
        target.mkdir()
        entries.append(
            _entry(asset_id, "evidence", target, probe="wsl" if asset_id.startswith("wsl_") else None)
        )
    d1 = tmp_path / "d1"
    d1.mkdir()
    entries.append(_entry("d1_dataset", "evidence", d1))
    return entries


def _write_assets(tmp_path: Path, entries: list[dict]) -> Path:
    directory = tmp_path / "evidence"
    directory.mkdir()
    ev.atomic_write_json(directory / "assets.json", {"schema": ev.ASSETS_SCHEMA, "assets": entries})
    return directory


def _write_resummed(directory: Path) -> None:
    ev.atomic_write_json(
        directory / "resummed.json",
        {
            "schema": ev.RESUMMED_SCHEMA,
            "conclusions": [
                {"id": "g1_s1n", "source_sha256": SHA, "result": "20/20 clear, 270640 frames, 0 deaths"}
            ],
        },
    )


def test_is_sha256() -> None:
    assert ev.is_sha256(SHA)
    assert not ev.is_sha256("a" * 63)
    assert not ev.is_sha256("A" * 64)
    assert not ev.is_sha256(None)


def test_status_ok(tmp_path: Path) -> None:
    payload = ev.status_payload(_state(tmp_path))
    assert payload["project_objective"] == "active"
    assert payload["gates"]["G410-0"] == "not_started"


def test_status_missing(tmp_path: Path) -> None:
    with pytest.raises(ev.EvidenceError):
        ev.status_payload(tmp_path / "missing.json")


def test_status_corrupt(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ev.EvidenceError):
        ev.status_payload(path)


def test_check_missing_assets(tmp_path: Path) -> None:
    result = ev.check_wp00(tmp_path, repo_root=tmp_path)
    assert result["exit_code"] == ev.EXIT_EVIDENCE
    assert "assets.json" in result["missing"]


def test_check_invalid_sha(tmp_path: Path) -> None:
    entries = _all_required(tmp_path)
    entries[0]["sha256"] = "not-a-sha"
    result = ev.check_wp00(_write_assets(tmp_path, entries), repo_root=tmp_path)
    assert result["exit_code"] == ev.EXIT_EVIDENCE
    assert any("sha256" in item for item in result["invalid"])


def test_check_environment_missing(tmp_path: Path) -> None:
    entries = [entry for entry in _all_required(tmp_path) if entry["id"] != "engine_rl_v3"]
    result = ev.check_wp00(_write_assets(tmp_path, entries), repo_root=tmp_path)
    assert result["exit_code"] == ev.EXIT_ENVIRONMENT
    assert "engine_rl_v3" in result["missing"]


def test_check_evidence_missing(tmp_path: Path) -> None:
    entries = [entry for entry in _all_required(tmp_path) if entry["id"] != "v3_bc1"]
    result = ev.check_wp00(_write_assets(tmp_path, entries), repo_root=tmp_path)
    assert result["exit_code"] == ev.EXIT_EVIDENCE
    assert "v3_bc1" in result["missing"]


def test_check_pass(tmp_path: Path) -> None:
    directory = _write_assets(tmp_path, _all_required(tmp_path))
    _write_resummed(directory)
    result = ev.check_wp00(directory, repo_root=tmp_path)
    assert result["exit_code"] == ev.EXIT_OK
    assert result["status"] == "passed"


def test_check_missing_resummed(tmp_path: Path) -> None:
    directory = _write_assets(tmp_path, _all_required(tmp_path))
    result = ev.check_wp00(directory, repo_root=tmp_path)
    assert result["exit_code"] == ev.EXIT_EVIDENCE
    assert "resummed.json" in result["missing"]


def test_preflight_does_not_launch_game(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_probe(repo_root: Path, *, local=None, wsl_distro=None):  # noqa: ANN001
        return {
            "schema": ev.PREFLIGHT_SCHEMA,
            "created_at": "2026-11-13T00:00:00+08:00",
            "repo_root": str(repo_root),
            "windows": {"head": "0" * 40, "dirty_count": 0},
            "wsl": {"head": "0" * 40, "engine_sha256": SHA},
            "paths": {"engine": "/root/engine"},
            "observed": {"retail_original": {"path": "retail", "exists": False}, "d1_dir": {"path": "d1", "exists": False}},
            "checkpoints": {},
            "python": {"version": "3.12", "torch": "2.14", "cuda_available": True, "gpu": "gpu"},
            "disk": {"free_gb": 1.0},
            "local_config_present": True,
            "unresolved": [],
            "game_launched": False,
            "ok": True,
        }

    monkeypatch.setattr(ev, "probe_environment", fake_probe)
    out = tmp_path / "out"
    payload = ev.run_preflight(tmp_path / "local.json", out, tmp_path)
    assert payload["game_launched"] is False
    assert (out / "preflight.json").exists()
    assert (out / "preflight.md").exists()
    assert ev.preflight_exit_code(payload) == ev.EXIT_OK
