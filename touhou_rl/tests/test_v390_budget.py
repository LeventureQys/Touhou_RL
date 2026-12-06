"""Budget-ledger tests for v3.9.0 (``touhou_rl/v390/budget.py`` and its CLI).

The ledger is the whole audit trail of a hard budget (72 h wall / 72 h GPU /
500 k decisions / 100 GB), so these tests pin the properties that would let a
batch quietly overspend or hide it: the frozen totals, the ``seq`` continuity,
"a bad line is refused and nothing half-written", an overdrawn metric that stays
visible instead of being clamped, and a CLI that cannot be handed a ``seq``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl.v390 import budget  # noqa: E402


def _entry(seq: int = 1, **overrides) -> budget.LedgerEntry:
    values = dict(
        seq=seq, stage="E0", substage="A1", kind="audit", command="pytest",
        run_id="", started_at="2026-11-06T09:30:00+08:00", wall_s=1.0, gpu_s=0.0,
        decisions=0, logic_frames=0, sgd_samples=0, disk_bytes=0, note="t",
    )
    values.update(overrides)
    return budget.LedgerEntry(**values)


def _load_cli(name: str = "v390_ledger"):
    path = ROOT / "tools" / "rl" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(f"tools_{name}", path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_frozen_ledger_constants():
    assert budget.LEDGER_SCHEMA == 1
    assert budget.TOTALS == {
        "wall_s": 72 * 3600,
        "gpu_s": 72 * 3600,
        "decisions": 500_000,
        "disk_bytes": 100 * 1024 ** 3,
    }
    assert budget.T0 == "2026-11-06T09:28:00+08:00"
    assert budget.ENTRY_KINDS == (
        "pre_freeze", "design", "audit", "smoke", "capture",
        "train", "eval", "confirm", "replay", "failed",
    )


def test_append_requires_seq_one_on_a_new_file(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(budget.LedgerError, match="seq must be 1"):
        budget.append(path, _entry(seq=2))
    assert not path.exists()


def test_append_refuses_a_gap(tmp_path):
    path = tmp_path / "ledger.jsonl"
    budget.append(path, _entry(seq=1))
    with pytest.raises(budget.LedgerError, match="seq must be 2"):
        budget.append(path, _entry(seq=3))
    assert [entry.seq for entry in budget.read(path)] == [1]


def test_append_then_read_roundtrip(tmp_path):
    path = tmp_path / "ledger.jsonl"
    entries = [
        _entry(seq=1, kind="pre_freeze", wall_s=0.0, note="estimate"),
        _entry(seq=2, kind="design", wall_s=2.5, decisions=3, logic_frames=7),
        _entry(seq=3, kind="audit", substage="", stage="E1", run_id="r1", disk_bytes=1024),
    ]
    for entry in entries:
        budget.append(path, entry)
    assert budget.read(path) == entries
    text = path.read_text(encoding="utf-8")
    assert text.count("\n") == 3
    assert json.loads(text.splitlines()[0])["kind"] == "pre_freeze"


def test_append_rejects_unknown_kind_without_writing(tmp_path):
    path = tmp_path / "ledger.jsonl"
    budget.append(path, _entry(seq=1))
    before = path.read_text(encoding="utf-8")
    with pytest.raises(budget.LedgerError, match="kind"):
        budget.append(path, _entry(seq=2, kind="lunch"))
    assert path.read_text(encoding="utf-8") == before


def test_append_rejects_negative_totals(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(budget.LedgerError, match="wall_s"):
        budget.append(path, _entry(seq=1, wall_s=-0.5))
    with pytest.raises(budget.LedgerError, match="decisions"):
        budget.append(path, _entry(seq=1, decisions=-1))
    assert not path.exists()


def test_append_rejects_started_at_without_timezone(tmp_path):
    path = tmp_path / "ledger.jsonl"
    with pytest.raises(budget.LedgerError, match="timezone"):
        budget.append(path, _entry(seq=1, started_at="2026-11-06T09:30:00"))
    assert not path.exists()


def test_append_flushes_and_fsyncs(tmp_path, monkeypatch):
    calls: list[int] = []
    monkeypatch.setattr(budget, "os", types.SimpleNamespace(fsync=lambda fd: calls.append(fd)))
    path = tmp_path / "ledger.jsonl"
    budget.append(path, _entry(seq=1))
    assert len(calls) == 1
    assert path.read_text(encoding="utf-8").endswith("\n")


def test_read_skips_blank_lines(tmp_path):
    path = tmp_path / "ledger.jsonl"
    budget.append(path, _entry(seq=1))
    budget.append(path, _entry(seq=2))
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("\n".join([lines[0], "", lines[1], "   ", ""]), encoding="utf-8")
    assert [entry.seq for entry in budget.read(path)] == [1, 2]


def test_read_reports_bad_json_with_line_number(tmp_path):
    path = tmp_path / "ledger.jsonl"
    budget.append(path, _entry(seq=1))
    with path.open("a", encoding="utf-8") as handle:
        handle.write("{not json\n")
    with pytest.raises(budget.LedgerError, match="line 2: not JSON"):
        budget.read(path)


def test_read_reports_a_missing_field(tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = _entry(seq=1).to_json()
    record.pop("disk_bytes")
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(budget.LedgerError, match="line 1: missing field"):
        budget.read(path)


def test_read_reports_an_unknown_field(tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = _entry(seq=1).to_json()
    record["gpu_hours"] = 3
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(budget.LedgerError, match="line 1: unknown field"):
        budget.read(path)


def test_read_rejects_a_bool_seq(tmp_path):
    path = tmp_path / "ledger.jsonl"
    record = _entry(seq=1).to_json()
    record["seq"] = True
    path.write_text(json.dumps(record) + "\n", encoding="utf-8")
    with pytest.raises(budget.LedgerError, match="seq must be a positive int"):
        budget.read(path)


def test_entry_json_roundtrip_keeps_field_names_and_order():
    entry = _entry(seq=4, stage="E1", substage="A2", kind="capture", run_id="run-7", note="n")
    payload = entry.to_json()
    assert list(payload) == list(budget.FIELDS)
    assert budget.LedgerEntry.from_json(payload) == entry


def test_summarise_reports_used_remaining_and_fraction():
    entries = [_entry(seq=1, wall_s=3600.0, gpu_s=1800.0, decisions=1000, disk_bytes=2048)]
    summary = budget.summarise(entries)
    assert summary["entries"] == 1
    assert summary["schema"] == budget.LEDGER_SCHEMA
    assert summary["t0"] == budget.T0
    assert summary["totals"] == budget.TOTALS
    assert summary["used"] == {"wall_s": 3600.0, "gpu_s": 1800.0, "decisions": 1000, "disk_bytes": 2048}
    assert summary["remaining"]["wall_s"] == pytest.approx(72 * 3600 - 3600.0)
    assert summary["fraction"]["decisions"] == pytest.approx(1000 / 500_000)


def test_summarise_remaining_can_go_negative():
    entries = [_entry(seq=1, decisions=600_000, wall_s=1.0)]
    summary = budget.summarise(entries)
    assert summary["remaining"]["decisions"] == -100_000
    assert summary["fraction"]["decisions"] == pytest.approx(1.2)


def test_summarise_groups_by_stage_and_kind():
    entries = [
        _entry(seq=1, stage="E0", kind="audit", wall_s=1.0, decisions=0),
        _entry(seq=2, stage="E0", kind="design", wall_s=2.0, decisions=10),
        _entry(seq=3, stage="E1", kind="audit", wall_s=4.0, decisions=5, logic_frames=6),
    ]
    summary = budget.summarise(entries)
    assert summary["by_stage"]["E0"]["entries"] == 2
    assert summary["by_stage"]["E0"]["wall_s"] == pytest.approx(3.0)
    assert summary["by_stage"]["E1"]["decisions"] == 5
    assert summary["by_stage"]["E1"]["logic_frames"] == 6
    assert summary["by_kind"]["audit"]["entries"] == 2
    assert summary["by_kind"]["design"]["wall_s"] == pytest.approx(2.0)


def test_check_uses_strict_greater_than():
    exactly = [_entry(seq=1, decisions=500_000, wall_s=72 * 3600)]
    assert budget.check(exactly) == []
    over = [_entry(seq=1, decisions=500_001)]
    assert budget.check(over) == ["decisions"]


def test_check_names_every_overdrawn_metric():
    entries = [_entry(seq=1, wall_s=1.0, gpu_s=72 * 3600 + 1, disk_bytes=100 * 1024 ** 3 + 1)]
    assert budget.check(entries) == ["gpu_s", "disk_bytes"]


def test_cli_append_report_verify_roundtrip(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    ledger = tmp_path / "budget-ledger.jsonl"
    monkeypatch.setattr(cli, "DEFAULT_LEDGER", ledger)
    assert cli.main([
        "append", "--stage", "E0", "--substage", "A1", "--kind", "audit",
        "--command", "test", "--wall-s", "1", "--gpu-s", "0", "--decisions", "0",
        "--logic-frames", "0", "--sgd-samples", "0", "--disk-bytes", "0", "--note", "t",
    ]) == 0
    assert cli.main(["append", "--stage", "E0", "--substage", "A1", "--kind", "design", "--wall-s", "2"]) == 0
    assert cli.main(["report"]) == 0
    report = capsys.readouterr().out
    for name in budget.TOTALS:
        assert f"  {name:<12}" in report
    assert "check: []" in report
    assert cli.main(["verify"]) == 0
    assert [entry.seq for entry in budget.read(ledger)] == [1, 2]


def test_cli_verify_detects_a_broken_sequence(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    ledger = tmp_path / "budget-ledger.jsonl"
    monkeypatch.setattr(cli, "DEFAULT_LEDGER", ledger)
    for index in range(3):
        assert cli.main(["append", "--stage", "E0", "--kind", "audit", "--wall-s", str(index)]) == 0
    lines = ledger.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[1])
    record["seq"] = 99
    lines[1] = json.dumps(record, ensure_ascii=False)
    ledger.write_text("\n".join(lines) + "\n", encoding="utf-8")
    capsys.readouterr()
    assert cli.main(["verify"]) == 2
    errors = capsys.readouterr().err
    assert "line 2" in errors
    assert "seq 99" in errors


def test_cli_append_rejects_negative_wall_s(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    ledger = tmp_path / "budget-ledger.jsonl"
    monkeypatch.setattr(cli, "DEFAULT_LEDGER", ledger)
    assert cli.main(["append", "--stage", "E0", "--kind", "audit", "--wall-s", "-1"]) == 2
    assert not ledger.exists()
    assert "wall_s" in capsys.readouterr().err


def test_cli_append_rejects_an_unknown_kind(tmp_path, monkeypatch):
    cli = _load_cli()
    monkeypatch.setattr(cli, "DEFAULT_LEDGER", tmp_path / "budget-ledger.jsonl")
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["append", "--stage", "E0", "--kind", "lunch"])
    assert exit_info.value.code == 2


def test_cli_report_is_read_only(tmp_path, monkeypatch, capsys):
    cli = _load_cli()
    ledger = tmp_path / "budget-ledger.jsonl"
    monkeypatch.setattr(cli, "DEFAULT_LEDGER", ledger)
    assert cli.main(["append", "--stage", "E0", "--kind", "audit", "--wall-s", "1"]) == 0
    before = ledger.read_bytes()
    assert cli.main(["report"]) == 0
    capsys.readouterr()
    assert cli.main(["verify"]) == 0
    capsys.readouterr()
    assert ledger.read_bytes() == before
