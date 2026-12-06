"""Tests for the shared report contract (WP3 / B1).

The contract exists so no work package invents its own report fields or lets
engineering output claim a real gate.  These tests pin the vocabulary, the
structure, the path rules and the fact that the two reports already produced
(G1 and G2) conform without being rewritten.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from touhou_rl import tactical_contracts as contracts

ROOT = Path(__file__).resolve().parents[2]
G1_REPORT = ROOT / "Document/Update/Alpha/v3.7.5/reports/wp1-v375-20261105/report.json"
G2_REPORT = ROOT / "Document/Update/Alpha/v3.7.5/reports/wp1-g2-v375-20261105/report.json"


def _report(**overrides) -> dict:
    payload = {
        "schema": contracts.REPORT_SCHEMA,
        "run_id": "wp-test-20261105",
        "work_package": "WP1",
        "task_ids": ["U01-01"],
        "execution_status": "finished",
        "gate_status": "passed",
        "evidence_kind": "engineering",
        "gate_id": "G1",
        "domain": "engineering",
        "reason_code": None,
        "identity": {
            "git_head": "a" * 40,
            "dirty_diff_sha256": "b" * 64,
            "config_sha256": "c" * 64,
        },
        "commands": [{"argv": ["python", "-c", "pass"], "exit_code": 0, "log_path": "logs/a.log"}],
        "artifacts": [{"path": "artifacts/a.json", "sha256": "d" * 64}],
        "metrics": {"frames": 0},
        "limitations": [],
        "next_action": "none",
    }
    payload.update(overrides)
    return payload


# ---------------------------------------------------------------------------
# Vocabulary and structure
# ---------------------------------------------------------------------------
def test_valid_report_has_no_problems():
    assert contracts.validate_report(_report()) == []


def test_every_required_field_is_enforced():
    for field in contracts.REPORT_FIELDS:
        payload = _report()
        payload.pop(field)
        problems = contracts.validate_report(payload)
        assert problems, field
        assert "missing fields" in problems[0]


def test_unknown_fields_are_rejected():
    problems = contracts.validate_report(_report(verdict="looks good"))
    assert any("unknown fields" in problem for problem in problems)


@pytest.mark.parametrize(
    "field, value",
    [
        ("execution_status", "done"),
        ("gate_status", "green"),
        ("evidence_kind", "engineering_smoke"),
        ("gate_id", "G9"),
        ("domain", "mixed"),
        ("run_id", "../escape"),
        ("work_package", "wp1"),
        ("task_ids", ["01"]),
        ("task_ids", []),
        ("schema", "v375-task-report/2"),
    ],
)
def test_invalid_vocabulary_is_rejected(field, value):
    assert contracts.validate_report(_report(**{field: value}))


def test_engineering_evidence_may_not_claim_a_real_gate():
    problems = contracts.validate_report(
        _report(evidence_kind="engineering", gate_id="G2", domain="real")
    )
    assert any("belongs to domain" in problem for problem in problems)

    # the same gate with real evidence is fine
    assert (
        contracts.validate_report(
            _report(evidence_kind="real_capture", gate_id="G2", domain="real")
        )
        == []
    )


@pytest.mark.parametrize(
    "gate_status, evidence_kind, domain",
    [
        ("failed", "engineering", "engineering"),
        ("not_run", "synthetic_diagnostic", "synthetic"),
        ("void", "real_training", "real"),
    ],
)
def test_gate_verdicts_validate(gate_status, evidence_kind, domain):
    payload = _report(gate_status=gate_status, evidence_kind=evidence_kind, domain=domain, gate_id="G4")
    assert contracts.validate_report(payload) == []


def test_blocked_requires_a_structured_reason_code():
    problems = contracts.validate_report(
        _report(execution_status="blocked", gate_status="not_run", reason_code=None)
    )
    assert any("reason_code" in problem for problem in problems)

    # 01 §3: no colon states inside the enum
    problems = contracts.validate_report(
        _report(execution_status="blocked", gate_status="not_run", reason_code="blocked: game_required")
    )
    assert any("structured token" in problem for problem in problems)

    assert (
        contracts.validate_report(
            _report(execution_status="blocked", gate_status="not_run", reason_code="game_required")
        )
        == []
    )


def test_a_verdict_may_not_ride_with_a_blocked_excuse():
    problems = contracts.validate_report(_report(gate_status="passed", reason_code="game_required"))
    assert any("may not carry reason_code" in problem for problem in problems)


# ---------------------------------------------------------------------------
# Identity, paths and artifacts
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "identity, fragment",
    [
        ({"git_head": "abc", "dirty_diff_sha256": "b" * 64, "config_sha256": "c" * 64}, "git_head"),
        ({"git_head": "A" * 40, "dirty_diff_sha256": "b" * 64, "config_sha256": "c" * 64}, "git_head"),
        ({"git_head": "a" * 40, "dirty_diff_sha256": "B" * 64, "config_sha256": "c" * 64}, "dirty"),
        ({"git_head": "a" * 40, "dirty_diff_sha256": "b" * 64}, "config_sha256"),
    ],
)
def test_identity_is_strictly_checked(identity, fragment):
    problems = contracts.validate_report(_report(identity=identity))
    assert any(fragment in problem for problem in problems), problems


@pytest.mark.parametrize(
    "command_path, artifact_path",
    [
        ("C:/tmp/a.log", "artifacts/a.json"),
        ("logs/a.log", "/abs/a.json"),
        ("../escape.log", "artifacts/a.json"),
        ("logs/a.log", "../../a.json"),
    ],
)
def test_paths_must_stay_inside_the_report_root(command_path, artifact_path):
    payload = _report(
        commands=[{"argv": ["python"], "exit_code": 0, "log_path": command_path}],
        artifacts=[{"path": artifact_path, "sha256": "d" * 64}],
    )
    problems = contracts.validate_report(payload)
    assert problems


def test_artifact_sha_is_validated():
    problems = contracts.validate_report(_report(artifacts=[{"path": "a.bin", "sha256": "nope"}]))
    assert any("sha256" in problem for problem in problems)


# ---------------------------------------------------------------------------
# Serialisation and file helpers
# ---------------------------------------------------------------------------
def test_canonical_report_is_stable_and_refuses_to_repair():
    payload = _report()
    canonical = contracts.canonical_report(payload)
    assert canonical == payload
    assert contracts.validate_report(canonical) == []
    assert contracts.report_sha256(canonical) == contracts.report_sha256(canonical)

    # a producer that emits upper-case SHAs is a bug, not something to fix silently
    upper = _report(artifacts=[{"path": "a.bin", "sha256": "D" * 64}])
    with pytest.raises(contracts.ContractError, match="lower-case"):
        contracts.canonical_report(upper)


def test_write_report_is_atomic_and_refuses_overwrite(tmp_path):
    path = tmp_path / "reports" / "run-1" / "report.json"
    written = contracts.write_report(path, _report(run_id="run-1"))
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["schema"] == contracts.REPORT_SCHEMA
    assert not (path.parent / "report.json.tmp").exists()
    expected = hashlib.sha256(written.read_bytes()).hexdigest()
    assert contracts.report_sha256(path) == expected

    with pytest.raises(contracts.ContractError, match="already exists"):
        contracts.write_report(path, _report(run_id="run-1"))
    contracts.write_report(path, _report(run_id="run-1"), overwrite=True)
    assert contracts.load_report(path)["run_id"] == "run-1"


def test_invalid_report_is_never_written(tmp_path):
    path = tmp_path / "report.json"
    with pytest.raises(contracts.ContractError):
        contracts.write_report(path, _report(gate_status="green"))
    assert not path.exists()


def test_verify_artifacts_detects_tamper(tmp_path):
    artifact = tmp_path / "data.bin"
    artifact.write_bytes(b"hello")
    payload = contracts.canonical_report(
        _report(artifacts=[{"path": "data.bin", "sha256": hashlib.sha256(b"hello").hexdigest()}])
    )
    assert contracts.verify_artifacts(payload, tmp_path) == []
    artifact.write_bytes(b"tampered")
    assert contracts.verify_artifacts(payload, tmp_path)


@pytest.mark.parametrize(
    "status, code",
    [("passed", contracts.EXIT_OK), ("failed", contracts.EXIT_GATE_FAILED), ("blocked", contracts.EXIT_BLOCKED)],
)
def test_gate_exit_codes(status, code):
    assert contracts.gate_exit_code(status) == code


@pytest.mark.parametrize("outcome", contracts.OUTCOMES)
def test_optional_outcomes_round_trip_and_require_compatible_verdict(outcome):
    payload = _report(outcome=outcome, gate_status="failed")
    assert contracts.canonical_report(payload) == payload
    assert contracts.validate_report(_report(outcome=outcome))
    assert contracts.validate_report(_report(outcome=outcome, execution_status="running", gate_status="failed"))
    if outcome == "not_supported":
        assert not contracts.validate_report(_report(outcome=outcome, gate_status="not_run"))
    else:
        assert contracts.validate_report(_report(outcome=outcome, gate_status="not_run"))
    assert not contracts.validate_report(_report(outcome=None))


@pytest.mark.parametrize("status", ["passed", "failed"])
@pytest.mark.parametrize("change", [
    {"execution_status": "running"}, {"execution_status": "blocked", "reason_code": "game_required"},
    {"commands": []}, {"artifacts": []},
])
def test_verdict_requires_finished_execution_and_evidence(status, change):
    assert contracts.validate_report(_report(gate_status=status, **change))


@pytest.mark.parametrize("gate_id", contracts.GATE_IDS)
def test_engineering_subgates_remain_legal(gate_id):
    assert not contracts.validate_report(_report(gate_id=gate_id))


@pytest.mark.parametrize("gate_id,evidence", [
    ("G2", "real_capture"), ("G3", "real_capture"),
    ("G4", "real_training"), ("G5", "real_training"),
    ("G6", "live_exploratory"), ("G7", "live_confirmatory"),
])
def test_real_gate_evidence_compatibility(gate_id, evidence):
    assert not contracts.validate_report(_report(gate_id=gate_id, evidence_kind=evidence, domain="real"))


@pytest.mark.parametrize("evidence", ["real_capture", "real_training", "live_exploratory"])
def test_g7_does_not_accept_weaker_real_evidence(evidence):
    assert contracts.validate_report(_report(gate_id="G7", evidence_kind=evidence, domain="real"))


@pytest.mark.parametrize("run_id", ["CON", "con.txt", "NUL", "AUX.log", "COM1", "lpt9.json", "run.", "run\n"])
def test_run_id_rejects_windows_aliases_and_trailing_newline(run_id):
    assert contracts.validate_report(_report(run_id=run_id))


@pytest.mark.parametrize("value", [None, [], {}, True, 123, "x\n", "unknown"])
@pytest.mark.parametrize("field", contracts.REPORT_FIELDS + ("outcome",))
def test_invalid_json_field_types_never_crash(field, value):
    problems = contracts.validate_report(_report(**{field: value}))
    assert isinstance(problems, list)


@pytest.mark.parametrize("sha", [" " + "a" * 64, "a" * 64 + "\n", "a" * 64 + " ", "A" * 64, 123, [], {}])
def test_sha_values_are_exact_in_report_and_verifier(tmp_path, sha):
    payload = _report(artifacts=[{"path": "data.bin", "sha256": sha}])
    assert contracts.validate_report(payload)
    assert contracts.verify_artifacts(payload, tmp_path)
    payload = _report()
    payload["identity"]["config_sha256"] = sha
    assert contracts.validate_report(payload)


@pytest.mark.parametrize("artifacts", [None, {}, [None], [[]], [{"path": []}], [{"path": "a\x00b"}]])
def test_verify_artifacts_rejects_malformed_json(tmp_path, artifacts):
    assert contracts.verify_artifacts({"artifacts": artifacts}, tmp_path)


@pytest.mark.parametrize("relative", ["../outside.bin", "..\\outside.bin", "/outside.bin", "C:\\outside.bin"])
def test_verifier_rejects_lexical_escape_before_read(tmp_path, relative):
    assert contracts.verify_artifacts({"artifacts": [{"path": relative, "sha256": "a" * 64}]}, tmp_path)


def test_verifier_rejects_resolved_escape_without_reading(tmp_path, monkeypatch):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside.bin"
    outside.write_bytes(b"private")
    original_resolve = Path.resolve
    original_read = Path.read_bytes

    def resolve(path, *args, **kwargs):
        # Deterministically model a symlink/junction alias even on Windows hosts
        # where creating symlinks requires a privilege the tests should not need.
        if path == root / "alias.bin":
            return outside
        return original_resolve(path, *args, **kwargs)

    def read(path):
        assert path != outside, "escaped target must never be read"
        return original_read(path)

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Path, "read_bytes", read)
    problems = contracts.verify_artifacts({"artifacts": [{"path": "alias.bin", "sha256": "a" * 64}]}, root)
    assert any("after resolve" in problem for problem in problems)


@pytest.mark.parametrize("changes", [
    {"commands": [None]}, {"commands": [{"argv": [1], "exit_code": True, "log_path": []}]},
    {"artifacts": [None]}, {"artifacts": [{"path": {}, "sha256": []}]},
    {"identity": {"git_head": [], "dirty_diff_sha256": {}, "config_sha256": True}},
    {"next_action": {"text": "not a string"}}, {"outcome": "invented"},
])
def test_nested_json_types_are_contract_errors(changes):
    payload = _report(**changes)
    assert contracts.validate_report(payload)
    with pytest.raises(contracts.ContractError):
        contracts.canonical_report(payload)


def test_verifier_rejects_actual_directory_symlink_escape(tmp_path):
    root = tmp_path / "root"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "secret.bin").write_bytes(b"secret")
    try:
        (root / "alias").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("host does not permit directory symlinks; resolve-alias test still covers containment")
    payload = {"artifacts": [{"path": "alias/secret.bin", "sha256": hashlib.sha256(b"secret").hexdigest()}]}
    assert any("after resolve" in p for p in contracts.verify_artifacts(payload, root))


# ---------------------------------------------------------------------------
# The reports already produced must conform (no rewrite, no drift)
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("path", [G1_REPORT, G2_REPORT], ids=["G1", "G2"])
def test_produced_reports_conform_to_the_contract(path):
    if not path.is_file():
        pytest.skip(f"{path} not present on this checkout")
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert contracts.validate_report(payload) == []
    # already canonical: rewriting through the writer must not change the bytes
    canonical = contracts.canonical_report(payload)
    assert json.dumps(canonical, ensure_ascii=False, indent=2, sort_keys=True) == path.read_text(
        encoding="utf-8"
    )


def test_g2_report_artifacts_still_match_when_the_dataset_is_present():
    if not G2_REPORT.is_file():
        pytest.skip("G2 report not present")
    payload = json.loads(G2_REPORT.read_text(encoding="utf-8"))
    missing = [a["path"] for a in payload["artifacts"] if not (ROOT / a["path"]).is_file()]
    if missing:
        pytest.skip(f"dataset artifacts not present on this checkout ({len(missing)} missing)")
    assert contracts.verify_artifacts(payload, ROOT) == []
