"""Identity tests for v3.9.0 (``touhou_rl/v390/identity.py`` and its CLI).

The protocol is the batch's "this is what we are running" claim.  These tests pin
that the claim is checkable: a changed fence binary or asset is a *hard* failure,
git/source drift is only *soft*, unmeasured fields stay visible until a ``fill``
records its evidence, and ``freeze`` never overwrites.  The fake protocol here is
built in a temporary tree, so nothing depends on the real build being present.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from copy import deepcopy
from datetime import datetime
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl import spec  # noqa: E402
from touhou_rl.v390 import budget, identity  # noqa: E402

UNVERIFIED_FOUR = ["data.dev", "data.dev_status", "task.actuation", "task.stage"]


def _write(path: Path, payload: bytes) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def _load_cli(name: str = "v390_identity"):
    path = ROOT / "tools" / "rl" / f"{name}.py"
    spec_obj = importlib.util.spec_from_file_location(f"tools_{name}", path)
    module = importlib.util.module_from_spec(spec_obj)
    assert spec_obj.loader is not None
    spec_obj.loader.exec_module(module)
    return module


def _fake_root(tmp_path: Path) -> tuple[Path, dict[str, Path]]:
    root = tmp_path / "repo"
    files = {
        "fence": _write(root / identity.FENCE_EXE, b"fence-exe"),
        "canonical": _write(root / identity.CANONICAL_EXE, b"canonical-exe"),
        "addresses": _write(root / identity.ADDRESS_TABLE, b'{"addresses": {}}'),
        "th08.dat": _write(root / identity.ASSET_PATHS["th08.dat"], b"th08-dat"),
        "thbgm.dat": _write(root / identity.ASSET_PATHS["thbgm.dat"], b"thbgm-dat"),
        "source": _write(root / "touhou_rl/sample.py", b"VALUE = 1\n"),
        "cpp": _write(root / "third_party/th08/src/main.cpp", b"int main(){return 0;}\n"),
    }
    return root, files


def _protocol(root: Path, files: dict[str, Path]) -> dict:
    return {
        "schema": identity.PROTOCOL_SCHEMA,
        "created_at": "2026-11-06T09:45:00+08:00",
        "t0": budget.T0,
        "task": {
            "game": "TH08", "build": "build_fence", "difficulty": "normal", "team": 0,
            "stage": "unverified", "period_frames": 2,
            "action_space": {"flat_actions": 72}, "actuation": "unverified",
        },
        "data": {
            "dev": "unverified", "dev_status": "unverified", "confirm": [],
            "confirm_status": "not_created",
            "forbidden": [{"name": "x", "reason": "y", "path": "z"}],
        },
        "metrics": {
            "primary": {"name": "p"}, "secondary": {"name": "s"},
            "effect_size": {"metric": "p"}, "forbidden_as_primary": ["a"],
        },
        "stop": {"conditions": ["c"]},
        "identity": {
            "git": {"head": "a" * 40, "branch": "main", "status_count": 3,
                    "status_sha256": "b" * 64,
                    "source_snapshot_sha256": identity.tree_sha256(root, identity.SOURCE_GLOBS)},
            "submodules": {},
            "source_snapshot_sha256": identity.tree_sha256(root, identity.SOURCE_GLOBS),
            "environment": {
                "script": identity.ENVIRONMENT_SCRIPT, "exit_code": 0, "verdict": {},
                "binaries": {
                    "fence": {"path": identity.FENCE_EXE, "sha256": identity.file_sha256(files["fence"])},
                    "build": {"path": identity.CANONICAL_EXE,
                              "sha256": identity.file_sha256(files["canonical"])},
                },
                "addresses": {"path": identity.ADDRESS_TABLE,
                              "sha256": identity.file_sha256(files["addresses"])},
                "assets": {
                    "th08.dat": {"sha256": identity.file_sha256(files["th08.dat"])},
                    "thbgm.dat": {"sha256": identity.file_sha256(files["thbgm.dat"])},
                },
            },
            "python": {"version": "3.12.10", "executable": "python.exe",
                       "platform": "win32", "implementation": "CPython"},
            "packages": {"torch": "2.5.0"},
            "cuda": {"available": False, "devices": [], "error": "no gpu in tests"},
        },
        "budget": identity.budget_identity(),
        "verdict": {"identity_verified": False, "unverified_fields": [], "hard": [],
                    "soft": [], "checked_at": "2026-11-06T09:45:00+08:00", "note": "test"},
        "fills": [],
    }


def _patch_git(monkeypatch, record: dict | None = None) -> dict:
    current = dict(record or {"head": "a" * 40, "branch": "main", "status_count": 3,
                              "status_sha256": "b" * 64})
    current.setdefault("source_snapshot_sha256", "")
    monkeypatch.setattr(identity, "git_identity", lambda _root: dict(current))
    return current


def _patch_identity_sources(monkeypatch, files: dict[str, Path] | None = None,
                           environment: dict | None = None) -> None:
    base = {
        "script": identity.ENVIRONMENT_SCRIPT, "exit_code": 0, "verdict": {},
        "binaries": {}, "assets": {},
        "addresses": {"path": identity.ADDRESS_TABLE, "sha256": "a" * 64},
        "python": "3.12.10", "packages": {"torch": "2.5.0"},
    }
    if files:
        base["binaries"] = {
            "fence": {"path": identity.FENCE_EXE, "sha256": identity.file_sha256(files["fence"])},
            "build": {"path": identity.CANONICAL_EXE,
                      "sha256": identity.file_sha256(files["canonical"])},
        }
        base["addresses"] = {"path": identity.ADDRESS_TABLE,
                             "sha256": identity.file_sha256(files["addresses"])}
        base["assets"] = {
            "th08.dat": {"sha256": identity.file_sha256(files["th08.dat"])},
            "thbgm.dat": {"sha256": identity.file_sha256(files["thbgm.dat"])},
        }
    base.update(environment or {})
    monkeypatch.setattr(identity, "environment_identity", lambda _root: dict(base))
    monkeypatch.setattr(identity, "submodule_identity", lambda _root, path: {
        "path": path, "sha": "0" * 40, "dirty": False,
    })
    monkeypatch.setattr(identity, "cuda_identity", lambda: {
        "available": False, "devices": [], "error": "test",
    })


def test_frozen_identity_constants():
    assert identity.PROTOCOL_SCHEMA == 1
    assert identity.UNVERIFIED == "unverified"
    assert identity.EMPTY_LIST_OK_AFTER_FILL is True
    assert identity.SOURCE_GLOBS == (
        "touhou_rl/**/*.py",
        "tools/rl/v390_*.py",
        "third_party/th08/src/**/*.cpp",
        "third_party/th08/src/**/*.hpp",
    )
    assert identity.REQUIRED_NONEMPTY == (
        "task.game", "task.build", "task.difficulty", "task.team", "task.stage",
        "task.period_frames", "task.action_space", "task.actuation",
        "data.dev", "data.dev_status", "data.forbidden",
        "metrics.primary", "metrics.secondary", "metrics.effect_size",
        "metrics.forbidden_as_primary",
        "stop.conditions",
    )


def test_tree_sha256_is_order_insensitive(tmp_path):
    root, _ = _fake_root(tmp_path)
    globs = ["touhou_rl/**/*.py", "third_party/th08/src/**/*.cpp"]
    assert identity.tree_sha256(root, globs) == identity.tree_sha256(root, list(reversed(globs)))


def test_tree_sha256_is_content_sensitive(tmp_path):
    root, files = _fake_root(tmp_path)
    before = identity.tree_sha256(root, identity.SOURCE_GLOBS)
    _write(files["source"], b"VALUE = 2\n")
    assert identity.tree_sha256(root, identity.SOURCE_GLOBS) != before


def test_tree_sha256_of_no_matches_is_the_empty_string_digest(tmp_path):
    assert identity.tree_sha256(tmp_path, ("nothing/**/*.py",)) == hashlib.sha256(b"").hexdigest()


def test_file_sha256_matches_hashlib(tmp_path):
    path = _write(tmp_path / "blob.bin", b"abc")
    assert identity.file_sha256(path) == hashlib.sha256(b"abc").hexdigest()


def test_file_sha256_rejects_a_missing_file(tmp_path):
    with pytest.raises(identity.IdentityError, match="missing file"):
        identity.file_sha256(tmp_path / "absent.bin")


def test_verify_accepts_a_matching_tree(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    result = identity.verify(root, protocol)
    assert result["hard"] == []
    assert result["soft"] == []
    assert result["unverified"] == UNVERIFIED_FOUR
    assert [check["name"] for check in result["checks"]] == [
        "binaries.fence.sha256", "binaries.canonical.sha256", "addresses.sha256",
        "assets.th08.dat", "assets.thbgm.dat",
        "git.head", "git.status_count", "source_snapshot_sha256",
    ]


def test_verify_makes_a_changed_fence_exe_a_hard_failure(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    _write(files["fence"], b"a different build")
    result = identity.verify(root, protocol)
    assert result["hard"] == ["binaries.fence.sha256"]
    detail = result["checks"][0]["detail"]
    assert protocol["identity"]["environment"]["binaries"]["fence"]["sha256"][:16] in detail
    assert identity.file_sha256(files["fence"])[:16] in detail


def test_verify_makes_a_missing_asset_a_hard_failure(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    files["thbgm.dat"].unlink()
    result = identity.verify(root, protocol)
    assert result["hard"] == ["assets.thbgm.dat"]
    assert "missing" in result["checks"][4]["detail"]


def test_verify_makes_an_unmeasured_binary_a_hard_failure(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    protocol["identity"]["environment"]["binaries"]["fence"]["sha256"] = identity.UNVERIFIED
    result = identity.verify(root, protocol)
    assert result["hard"] == ["binaries.fence.sha256"]
    assert "no measured sha256" in result["checks"][0]["detail"]


def test_verify_soft_drift_never_touches_hard(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch, {"head": "f" * 40, "branch": "main", "status_count": 9,
                             "status_sha256": "e" * 64})
    _write(root / "touhou_rl/new_module.py", b"NEW = 1\n")
    result = identity.verify(root, protocol)
    assert result["hard"] == []
    assert result["soft"] == ["git.head", "git.status_count", "source_snapshot_sha256"]


def test_verify_reports_empty_lists_that_have_no_fill_record(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    protocol["data"]["forbidden"] = []
    protocol["data"]["dev"] = []
    result = identity.verify(root, protocol)
    assert "data.forbidden" in result["unverified"]
    assert "data.dev" in result["unverified"]


def test_verify_accepts_an_empty_list_after_a_fill_record(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    protocol["data"]["dev"] = []
    protocol["data"]["dev_status"] = "reusable"
    protocol["fills"] = [
        {"field": "data.dev", "value": [], "evidence_sha256": "c" * 64, "at": "2026-11-06T10:00:00+08:00"},
        {"field": "data.dev_status", "value": "reusable", "evidence_sha256": "c" * 64,
         "at": "2026-11-06T10:00:01+08:00"},
    ]
    result = identity.verify(root, protocol)
    assert result["unverified"] == ["task.actuation", "task.stage"]


def test_verify_reports_missing_required_paths(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    _patch_git(monkeypatch)
    del protocol["stop"]["conditions"]
    assert "stop.conditions" in identity.verify(root, protocol)["unverified"]


def test_freeze_refuses_to_overwrite(tmp_path, monkeypatch):
    root, _ = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    out = tmp_path / "e0-protocol.json"
    out.write_text('{"sentinel": true}\n', encoding="utf-8")
    before = out.read_text(encoding="utf-8")
    with pytest.raises(identity.IdentityError, match="refusing to overwrite"):
        identity.freeze_protocol(root, task={}, data={}, metrics={}, stop={}, out=out)
    assert out.read_text(encoding="utf-8") == before


def test_freeze_writes_the_four_trees_verbatim(tmp_path, monkeypatch):
    cli = _load_cli()
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    _patch_identity_sources(monkeypatch, files)
    out = tmp_path / "e0-protocol.json"
    written = identity.freeze_protocol(
        root, task=deepcopy(cli.TASK), data=deepcopy(cli.DATA),
        metrics=deepcopy(cli.METRICS), stop=deepcopy(cli.STOP), out=out,
    )
    loaded = identity.load_protocol(out)
    assert loaded == written
    assert loaded["task"] == cli.TASK
    assert loaded["data"] == cli.DATA
    assert loaded["metrics"] == cli.METRICS
    assert loaded["stop"] == cli.STOP
    assert loaded["fills"] == []
    assert loaded["schema"] == identity.PROTOCOL_SCHEMA
    assert loaded["t0"] == budget.T0
    assert json.loads(out.read_text(encoding="utf-8"))["task"]["action_space"]["flat_actions"] == 72


def test_freeze_writes_the_eleven_top_level_keys(tmp_path, monkeypatch):
    cli = _load_cli()
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    _patch_identity_sources(monkeypatch, files)
    out = tmp_path / "e0-protocol.json"
    identity.freeze_protocol(
        root, task=deepcopy(cli.TASK), data=deepcopy(cli.DATA),
        metrics=deepcopy(cli.METRICS), stop=deepcopy(cli.STOP), out=out,
    )
    raw = json.loads(out.read_text(encoding="utf-8"))
    assert list(raw) == list(identity.PROTOCOL_KEYS)
    assert len(raw) == 11
    assert raw["budget"]["totals"] == budget.TOTALS
    assert raw["budget"]["t0"] == budget.T0
    assert raw["budget"]["source"] == "touhou_rl/v390/budget.py::TOTALS"
    assert raw["budget"]["ledger"] == "Document/Update/Alpha/v3.9.0/budget-ledger.jsonl"
    assert raw["budget"]["ledger_schema"] == budget.LEDGER_SCHEMA
    verdict = raw["verdict"]
    assert verdict["identity_verified"] is False
    assert verdict["unverified_fields"] == UNVERIFIED_FOUR
    assert verdict["hard"] == []
    assert isinstance(verdict["soft"], list)
    datetime.fromisoformat(verdict["checked_at"])
    assert raw["identity"]["python"]["version"]
    assert sorted(raw["identity"]["packages"]) == ["torch"]
    assert raw["identity"]["cuda"]["available"] is False
    datetime.fromisoformat(raw["created_at"])


def test_freeze_output_has_no_replacement_characters(tmp_path, monkeypatch):
    cli = _load_cli()
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    _patch_identity_sources(monkeypatch, files)
    out = tmp_path / "e0-protocol.json"
    identity.freeze_protocol(
        root, task=deepcopy(cli.TASK), data=deepcopy(cli.DATA),
        metrics=deepcopy(cli.METRICS), stop=deepcopy(cli.STOP), out=out,
    )
    text = out.read_text(encoding="utf-8")
    assert text.count("\ufffd") == 0
    raw = json.loads(text)
    definition = raw["metrics"]["primary"]["definition"]
    on_stop = raw["stop"]["on_stop"]
    assert definition and "\ufffd" not in definition
    assert on_stop and "\ufffd" not in on_stop
    assert any("\u4e00" <= char <= "\u9fff" for char in definition)
    assert any("\u4e00" <= char <= "\u9fff" for char in on_stop)


def test_freeze_keeps_the_probe_sentinels(tmp_path, monkeypatch):
    cli = _load_cli()
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    _patch_identity_sources(monkeypatch, files)
    out = tmp_path / "e0-protocol.json"
    protocol = identity.freeze_protocol(
        root, task=deepcopy(cli.TASK), data=deepcopy(cli.DATA),
        metrics=deepcopy(cli.METRICS), stop=deepcopy(cli.STOP), out=out,
    )
    assert protocol["task"]["stage"] == identity.UNVERIFIED
    assert protocol["task"]["actuation"] == identity.UNVERIFIED
    assert protocol["data"]["dev"] == identity.UNVERIFIED
    assert protocol["data"]["dev_status"] == identity.UNVERIFIED
    assert protocol["data"]["confirm_status"] == "not_created"
    assert protocol["identity"]["submodules"]["third_party/th08"]["sha"] == "0" * 40


def test_frozen_action_space_matches_spec():
    cli = _load_cli()
    action_space = cli.TASK["action_space"]
    assert action_space["flat_actions"] * 1 == spec.N_ACTIONS
    assert tuple(action_space["dims"]) == spec.ACTION_DIMS
    assert len(action_space["moves"]) == 9
    assert len(action_space["moves"]) == len(spec.MOVES)
    assert action_space["encode"] == "flat = move*8 + shoot*4 + focus*2 + bomb"
    assert action_space["v380_env_default"]["effective_actions"] == 18


def test_fill_rejects_a_field_that_is_not_a_sentinel(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(_protocol(root, files), ensure_ascii=False), encoding="utf-8")
    evidence = _write(tmp_path / "evidence.json", b"{}")
    before = path.read_text(encoding="utf-8")
    with pytest.raises(identity.IdentityError, match="frozen values cannot be rewritten"):
        identity.fill_unverified(path, field="task.game", value="TH07", evidence=evidence)
    assert path.read_text(encoding="utf-8") == before


def test_fill_rejects_an_unknown_field(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(_protocol(root, files), ensure_ascii=False), encoding="utf-8")
    evidence = _write(tmp_path / "evidence.json", b"{}")
    with pytest.raises(identity.IdentityError, match="unknown field"):
        identity.fill_unverified(path, field="task.nonexistent", value=1, evidence=evidence)


def test_fill_records_the_evidence_hash_and_clears_the_sentinel(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(_protocol(root, files), ensure_ascii=False), encoding="utf-8")
    evidence = _write(tmp_path / "probe.json", b'{"stage": 1}')
    protocol = identity.fill_unverified(path, field="task.stage", value=1, evidence=evidence)
    assert protocol["task"]["stage"] == 1
    record = protocol["fills"][-1]
    assert record["field"] == "task.stage"
    assert record["value"] == 1
    assert record["evidence_sha256"] == hashlib.sha256(b'{"stage": 1}').hexdigest()
    assert record["at"].endswith("+08:00")
    reloaded = identity.load_protocol(path)
    assert reloaded["task"]["stage"] == 1
    assert identity.unverified_fields(reloaded) == [
        "data.dev", "data.dev_status", "task.actuation",
    ]


def test_fill_rejects_a_missing_evidence_file(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(_protocol(root, files), ensure_ascii=False), encoding="utf-8")
    with pytest.raises(identity.IdentityError, match="missing file"):
        identity.fill_unverified(
            path, field="task.stage", value=1, evidence=tmp_path / "absent.json",
        )
    assert identity.load_protocol(path)["task"]["stage"] == identity.UNVERIFIED


def test_load_protocol_rejects_a_foreign_schema(tmp_path):
    path = tmp_path / "e0-protocol.json"
    path.write_text('{"schema": 99}\n', encoding="utf-8")
    with pytest.raises(identity.IdentityError, match="schema"):
        identity.load_protocol(path)


def test_load_protocol_rejects_a_missing_file(tmp_path):
    with pytest.raises(identity.IdentityError, match="not found"):
        identity.load_protocol(tmp_path / "absent.json")


def _fake_environment_script(root: Path, payload: dict, exit_code: int = 0) -> Path:
    script = root / identity.ENVIRONMENT_SCRIPT
    script.parent.mkdir(parents=True, exist_ok=True)
    body = "import json\n"
    body += f"facts = json.loads({json.dumps(json.dumps(payload))})\n"
    body += "print(json.dumps(facts))\n"
    body += f"raise SystemExit({exit_code})\n"
    script.write_text(body, encoding="utf-8")
    return script


def _environment_payload() -> dict:
    return {
        "schema": "th08-environment/1",
        "checkedAt": "2026-11-06T09:50:00",
        "binaries": {
            "build": {"path": identity.CANONICAL_EXE, "present": True, "bytes": 11,
                      "sha256": "c" * 64, "kind": "canonical"},
            "fence": {"path": identity.FENCE_EXE, "present": True, "bytes": 9,
                      "sha256": "f" * 64, "kind": "variant"},
            "target": {"path": "third_party/th08/resources/th08.exe", "present": False},
        },
        "templates": {"play_fence": {"asset_bytes": {"th08.dat": 123, "thbgm.dat": 456},
                                     "assets_present": True}},
        "fence_identity": {"addressTable": identity.ADDRESS_TABLE,
                           "addressTableSha256": "a" * 64, "mapSha256": "d" * 64},
        "verdict": {"exit_code": 0, "game_runnable": True},
    }


def test_environment_identity_keeps_script_bytes_and_computes_asset_sha256(tmp_path):
    root, files = _fake_root(tmp_path)
    _fake_environment_script(root, _environment_payload())
    result = identity.environment_identity(root)
    assert result["exit_code"] == 0
    assert result["binaries"]["fence"]["sha256"] == "f" * 64
    assert result["binaries"]["build"]["sha256"] == "c" * 64
    assert result["addresses"]["sha256"] == "a" * 64
    assert result["assets"]["th08.dat"]["bytes"] == 123
    assert result["assets"]["thbgm.dat"]["bytes"] == 456
    assert result["assets"]["th08.dat"]["sha256"] == identity.file_sha256(files["th08.dat"])
    assert "computed by v390/identity.py" in result["note"]


def test_environment_identity_marks_a_missing_asset_unverified(tmp_path):
    root, files = _fake_root(tmp_path)
    files["th08.dat"].unlink()
    _fake_environment_script(root, _environment_payload())
    result = identity.environment_identity(root)
    assert result["assets"]["th08.dat"]["present"] is False
    assert result["assets"]["th08.dat"]["sha256"] == identity.UNVERIFIED


def test_environment_identity_survives_a_missing_dependency_exit(tmp_path):
    root, _ = _fake_root(tmp_path)
    payload = _environment_payload()
    payload["verdict"]["exit_code"] = 3
    _fake_environment_script(root, payload, exit_code=3)
    assert identity.environment_identity(root)["exit_code"] == 3


def test_environment_identity_rejects_an_unexpected_exit(tmp_path):
    root, _ = _fake_root(tmp_path)
    _fake_environment_script(root, _environment_payload(), exit_code=1)
    with pytest.raises(identity.IdentityError, match="exited 1"):
        identity.environment_identity(root)


def test_git_identity_of_this_checkout():
    result = identity.git_identity(ROOT)
    assert len(result["head"]) == 40
    assert isinstance(result["branch"], str) and result["branch"]
    assert isinstance(result["status_count"], int) and result["status_count"] >= 0
    assert len(result["status_sha256"]) == 64


def test_submodule_identity_of_this_checkout():
    result = identity.submodule_identity(ROOT, "third_party/th08")
    assert result["path"] == "third_party/th08"
    assert len(result["sha"]) == 40
    assert isinstance(result["dirty"], bool)


def test_assets_of_this_checkout_have_a_computable_sha256():
    for name, relative in identity.ASSET_PATHS.items():
        path = ROOT / relative
        assert path.is_file(), f"{name} is missing at {relative}"
        digest = identity.file_sha256(path)
        assert len(digest) == 64 and digest == digest.lower()
        assert all(char in "0123456789abcdef" for char in digest)


def test_cli_verify_exit_codes_and_fill_transition(tmp_path, monkeypatch, capsys):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")
    cli = _load_cli()
    monkeypatch.setattr(cli, "ROOT", root)
    _patch_git(monkeypatch)

    assert cli.main(["verify", "--protocol", str(path)]) == 3
    printed = capsys.readouterr().out
    assert 'unverified: ["data.dev", "data.dev_status", "task.actuation", "task.stage"]' in printed
    assert "hard: []" in printed

    _write(root / identity.FENCE_EXE, b"tampered")
    assert cli.main(["verify", "--protocol", str(path)]) == 2
    capsys.readouterr()

    evidence = _write(tmp_path / "probe.json", b'{"measured": true}')
    fills = (
        ("data.dev", []),
        ("data.dev_status", "reusable"),
        ("task.stage", 1),
        ("task.actuation", {"mask_frames": 1}),
    )
    for field, value in fills:
        assert cli.main([
            "fill", "--protocol", str(path), "--field", field,
            "--value", json.dumps(value), "--evidence", str(evidence),
        ]) == 0
    capsys.readouterr()

    _write(root / identity.FENCE_EXE, b"fence-exe")
    assert cli.main(["verify", "--protocol", str(path)]) == 0
    final = capsys.readouterr().out
    assert "unverified: []" in final
    assert "hard: []" in final


def test_cli_fill_rejects_a_value_that_is_not_json(tmp_path, monkeypatch, capsys):
    root, files = _fake_root(tmp_path)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(_protocol(root, files), ensure_ascii=False), encoding="utf-8")
    evidence = _write(tmp_path / "probe.json", b"{}")
    cli = _load_cli()
    monkeypatch.setattr(cli, "ROOT", root)
    assert cli.main([
        "fill", "--protocol", str(path), "--field", "task.stage",
        "--value", "not-json", "--evidence", str(evidence),
    ]) == 2
    assert "not-json" in capsys.readouterr().err


def test_cli_verify_exits_2_when_the_protocol_is_missing(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    assert cli.main(["verify", "--protocol", str(tmp_path / "absent.json")]) == 2
    assert "protocol not found" in capsys.readouterr().err


def test_cli_freeze_exits_3_when_the_environment_check_fails(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    root, _ = _fake_root(tmp_path)
    payload = _environment_payload()
    payload["verdict"]["exit_code"] = 3
    _fake_environment_script(root, payload, exit_code=3)
    monkeypatch.setattr(cli, "ROOT", root)
    _patch_git(monkeypatch)
    monkeypatch.setattr(identity, "submodule_identity", lambda _root, path: {
        "path": path, "sha": "0" * 40, "dirty": False,
    })
    monkeypatch.setattr(identity, "cuda_identity", lambda: {
        "available": False, "devices": [], "error": "test",
    })
    out = tmp_path / "e0-protocol.json"
    assert cli.main(["freeze", "--out", str(out)]) == 3
    assert out.is_file()
    captured = capsys.readouterr()
    assert "WARNING" in captured.err
    assert cli.main(["freeze", "--out", str(out)]) == 2
    assert "already frozen" in capsys.readouterr().err


def test_fill_refreshes_the_verdict_and_leaves_verify_read_only(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    _patch_git(monkeypatch)
    path = tmp_path / "e0-protocol.json"
    protocol = _protocol(root, files)
    protocol["verdict"] = identity.refresh_verdict(protocol)
    path.write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")
    evidence = _write(tmp_path / "probe.json", b'{"ok": true}')

    identity.fill_unverified(path, field="data.dev", value=[], evidence=evidence)
    identity.fill_unverified(path, field="data.dev_status", value="reusable", evidence=evidence)
    reloaded = identity.load_protocol(path)
    assert reloaded["verdict"]["unverified_fields"] == ["task.actuation", "task.stage"]
    assert reloaded["verdict"]["identity_verified"] is False
    assert reloaded["verdict"]["note"].startswith("refreshed by fill")

    identity.fill_unverified(path, field="task.stage", value=1, evidence=evidence)
    identity.fill_unverified(path, field="task.actuation", value={"mask_frames": 1}, evidence=evidence)
    final = identity.load_protocol(path)
    assert final["verdict"]["unverified_fields"] == []
    assert final["verdict"]["identity_verified"] is True

    before = path.read_bytes()
    assert identity.verify(root, identity.load_protocol(path))["unverified"] == []
    assert path.read_bytes() == before


def test_verify_does_not_write_the_protocol(tmp_path, monkeypatch):
    root, files = _fake_root(tmp_path)
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(_protocol(root, files), ensure_ascii=False), encoding="utf-8")
    cli = _load_cli()
    monkeypatch.setattr(cli, "ROOT", root)
    _patch_git(monkeypatch)
    before = path.read_bytes()
    assert cli.main(["verify", "--protocol", str(path)]) == 3
    assert path.read_bytes() == before


def test_load_protocol_rejects_a_missing_top_level_key(tmp_path):
    root, files = _fake_root(tmp_path)
    protocol = _protocol(root, files)
    protocol.pop("budget")
    path = tmp_path / "e0-protocol.json"
    path.write_text(json.dumps(protocol, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(identity.IdentityError, match="missing top-level key"):
        identity.load_protocol(path)
