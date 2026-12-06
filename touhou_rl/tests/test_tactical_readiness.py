"""Synthetic readiness contract tests; no game or real training acceptance."""
import json
from pathlib import Path

import pytest

from touhou_rl import tactical_readiness as readiness
from touhou_rl.tests.exact_fixtures import make_sample, run_exact
from tools.rl.v376_readiness import main


@pytest.fixture
def raw(tmp_path):
    return run_exact(tmp_path / "fixture", [
        make_sample(ticket=11, logic_frame=5000),
        make_sample(ticket=12, logic_frame=5002),
        make_sample(ticket=13, logic_frame=5007),
    ])[3]


def codes(report):
    return {item["code"] for item in report["blockers"]}


def test_fake_capture_inventory_is_not_real_training(raw):
    before = {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}
    report = readiness.assess_readiness(raw, deep=True)
    assert report["capture_ready"] is True
    assert report["exact_audit"]["summary"]["deep"] is True
    assert report["real_training_ready"] is False
    assert report["logic_frames"]["interval_histogram"] == {"2": 1, "5": 1}
    assert report["stage_histogram"] == {"0": 3}
    assert {"labels_missing", "events_missing", "independent_groups_insufficient"} <= codes(report)
    assert report["labels"]["status"] == "not_run"
    assert report["labels"]["passed"] is None
    assert before == {p.relative_to(raw): p.read_bytes() for p in raw.rglob("*") if p.is_file()}


def test_groups_cannot_be_invented_from_windows_or_claims(raw):
    manifest = raw / "manifest.json"
    manifest.write_text(json.dumps({"passed": True, "independent_groups": 100,
        "episodes": [{"group": i} for i in range(100)], "splits": {"train": "passed", "val": "passed"}}))
    report = readiness.assess_readiness(raw)
    assert report["source_groups"]["count"] == 1
    assert report["source_groups"]["windows_are_episodes"] is False
    assert "independent_groups_insufficient" in codes(report)


@pytest.mark.parametrize("payload", [
    {"schema": "v376-real-labels/1", "status": "passed", "passed": True},
    {"schema": "trusted", "passed": "passed", "path": "../../secret.json"},
    ["passed"], "passed",
])
def test_malicious_manifest_never_passes(raw, payload):
    for name in ("labels-manifest.json", "events-manifest.json"):
        (raw / name).write_text(json.dumps(payload), encoding="utf-8")
    report = readiness.assess_readiness(raw)
    for key in ("labels", "events"):
        assert report[key]["present"] is True
        assert report[key]["status"] == "not_run"
        assert report[key]["passed"] is None
        assert report[key]["trusted_schema"] is False
    assert not report["real_training_ready"]


def test_passed_proof_strings_not_accepted(raw):
    path = raw / "proofs.jsonl"
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[0]["checks"] = {name: "passed" for name in rows[0]["checks"]}
    path.write_text("\n".join(map(json.dumps, rows)) + "\n")
    report = readiness.assess_readiness(raw)
    assert not report["capture_ready"]
    assert "exact_audit_failed" in codes(report)


def test_upstream_audit_failure_becomes_blocker(raw):
    next((raw / "frames").glob("*.png")).write_bytes(b"broken")
    report = readiness.assess_readiness(raw)
    assert not report["capture_ready"]
    assert "exact_audit_failed" in codes(report)


def test_missing_malformed_raw_is_inventory_not_success(tmp_path):
    for raw in (tmp_path / "absent", tmp_path):
        report = readiness.assess_readiness(raw)
        assert not report["capture_ready"]
        assert not report["real_training_ready"]
        assert report["exact_audit"]["status"] == "failed"


def test_output_refuses_existing_directory_and_file(raw, tmp_path):
    report = readiness.assess_readiness(raw)
    target = tmp_path / "new" / "output"
    output = readiness.write_readiness(report, target)
    original = output.read_bytes()
    with pytest.raises(FileExistsError):
        readiness.write_readiness(report, target)
    assert output.read_bytes() == original
    occupied = tmp_path / "occupied"
    occupied.write_text("keep")
    with pytest.raises(FileExistsError):
        readiness.write_readiness(report, occupied)
    assert occupied.read_text() == "keep"
    with pytest.raises(ValueError, match="outside"):
        readiness.write_readiness(report, raw / "new-output")
    assert not (raw / "new-output").exists()


def test_deep_option_delegates_existing_audit(raw, monkeypatch):
    calls = []
    original = readiness.audit_exact_dataset
    def spy(path, **kwargs):
        calls.append(kwargs)
        return original(path, **kwargs)
    monkeypatch.setattr(readiness, "audit_exact_dataset", spy)
    readiness.assess_readiness(raw)
    readiness.assess_readiness(raw, deep=True)
    assert calls == [dict(deep=False, expect_exact=True, require_proof=True),
                     dict(deep=True, expect_exact=True, require_proof=True)]


def test_cli_exit_contract(raw, tmp_path):
    assert main(["--raw", str(raw), "--out", str(tmp_path / "ok")]) == 0
    assert main(["--raw", str(raw), "--out", str(tmp_path / "training"), "--require-training"]) == 2
    assert json.loads((tmp_path / "training" / "readiness.json").read_text())["real_training_ready"] is False
    with pytest.raises(SystemExit) as exc:
        main(["--raw", str(raw), "--out", str(tmp_path / "ok")])
    assert exc.value.code == 2
