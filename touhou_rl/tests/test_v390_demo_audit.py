"""Tests for the v3.9.0 A4 demonstration-data audit (``tools/rl/v390_demo_audit.py``).

What is pinned here
-------------------
The audit decides whether the v3.8.0 demonstrations may be used as the shared
initialisation of v3.9.0, so its four rules are pinned as pure functions: which
clock a dataset's rows are indexed by, when a dataset counts as ``suspect``, when
a checkpoint counts as usable, and how the overall verdict is composed from those
parts (``must_recollect`` wins over everything, ``reusable_for_init`` requires
"every dataset aligned" *and* a usable checkpoint, anything else is ``mixed`` with
the gap named).

Two behaviours matter for trust and are tested against the real files:

* every ``evidence_lines`` citation in the decoder section resolves to a
  non-blank line of this repository, so a stale citation fails the build instead
  of being published;
* the read guard refuses the pixel ``.npz`` files, the ``frames/`` images, the
  v3.7.5 / v3.7.6 test-split assets and ``Th8_ud2558.rpy``.

Nothing here starts the game, opens a dataset pixel file, or writes outside
``tmp_path``.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "tools/rl/v390_demo_audit.py"


def _load():
    """Import ``tools/rl/v390_demo_audit.py`` (``tools`` is not a package)."""
    spec = importlib.util.spec_from_file_location("v390_demo_audit", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


audit = _load()


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------
def write_dataset(root: Path, name: str, rows: list[dict], probe: dict | None = None) -> Path:
    """A minimal dataset directory: ``dataset/frames.jsonl`` plus an optional probe."""
    directory = root / name
    (directory / "dataset").mkdir(parents=True)
    with (directory / "dataset" / "frames.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    if probe is not None:
        (directory / "probe.json").write_text(json.dumps(probe), encoding="utf-8")
    return directory


def frame_rows(count: int, *, logic: bool = True, stage: bool = False, gui: bool = False) -> list[dict]:
    rows = []
    for index in range(count):
        row = {"frame": 100 + index, "sha256": f"{index:064X}"}
        if logic:
            row["logicFrame"] = 100 + index
        if stage:
            row["stageFrame"] = 100 + index
        if gui:
            row["gui_input_current"] = 0
        rows.append(row)
    return rows


def finding_row(dataset: str, verdict: str) -> dict:
    return {"dataset": dataset, "verdict": verdict}


def checkpoint_row(name: str, verdict: str) -> dict:
    return {"name": name, "verdict": verdict}


# ---------------------------------------------------------------------------
# index field (task book 3.5 step 2)
# ---------------------------------------------------------------------------
def test_logic_frame_keys_select_the_logic_clock():
    assert audit.classify_index_field(["frame", "logicFrame", "sha256"]) == "logicFrame"
    assert audit.classify_index_field(["logic_frame"]) == "logicFrame"


def test_stage_frame_keys_select_the_stage_clock():
    assert audit.classify_index_field(["frame", "stageFrame"]) == "stageFrame"
    assert audit.classify_index_field(["stage_frames"]) == "stageFrame"


def test_both_clocks_is_mixed():
    assert audit.classify_index_field(["logicFrame", "stageFrame"]) == "mixed"


def test_no_clock_is_unknown():
    assert audit.classify_index_field(["frame", "sha256", "file"]) == "unknown"
    assert audit.classify_index_field([]) == "unknown"


# ---------------------------------------------------------------------------
# dataset verdict (task book 3.5 step 4)
# ---------------------------------------------------------------------------
def test_logic_clock_without_a_crosscheck_is_aligned():
    assert audit.dataset_verdict("logicFrame", None) == "aligned"
    assert audit.dataset_verdict("logicFrame", 0.995) == "aligned"


def test_logic_clock_with_a_failing_crosscheck_is_not_aligned():
    assert audit.dataset_verdict("logicFrame", 0.5) == "unverifiable"


def test_stage_clock_is_suspect():
    assert audit.dataset_verdict("stageFrame", None) == "suspect"
    assert audit.dataset_verdict("stageFrame", 1.0) == "suspect"


def test_mixed_and_unknown_are_unverifiable():
    assert audit.dataset_verdict("mixed", None) == "unverifiable"
    assert audit.dataset_verdict("unknown", None) == "unverifiable"


# ---------------------------------------------------------------------------
# decoder verdict (task book 3.4)
# ---------------------------------------------------------------------------
def test_decoder_unaffected_needs_both_logic_answers():
    assert audit.decoder_verdict(False, True, True) == "unaffected"


def test_decoder_affected_needs_the_stage_frame_answer():
    assert audit.decoder_verdict(True, False, False) == "affected"


def test_decoder_indeterminate_when_the_evidence_is_missing():
    assert audit.decoder_verdict(False, False, False) == "indeterminate"
    assert audit.decoder_verdict(False, True, False) == "indeterminate"


# ---------------------------------------------------------------------------
# checkpoint verdict (task book 3.6 step 4)
# ---------------------------------------------------------------------------
def test_checkpoint_with_a_source_is_usable():
    assert audit.checkpoint_verdict(True, {"dataset": "evidence/replay-long-v3"}) == "usable_for_init"
    assert audit.checkpoint_verdict(True, {"initFrom": "warmstart-v1.pt"}) == "usable_for_init"


def test_checkpoint_with_only_iteration_is_usable():
    assert audit.checkpoint_verdict(True, {"iteration": 3}) == "usable_for_init"


def test_checkpoint_without_source_or_iteration_is_ambiguous():
    assert audit.checkpoint_verdict(True, {"mode": "live"}) == "identity_ambiguous"


def test_checkpoint_that_does_not_load_is_unloadable():
    assert audit.checkpoint_verdict(False, {"dataset": "x"}) == "unloadable"


# ---------------------------------------------------------------------------
# overall rule (task book 3.7 v2) -- the population excludes not_a_dataset
# ---------------------------------------------------------------------------
def test_overall_must_recollect_when_the_decoder_is_affected():
    overall, reasons = audit.compose_overall(
        "affected", [finding_row("d", "aligned")], [checkpoint_row("c", "usable_for_init")]
    )
    assert overall == "must_recollect"
    assert any("affected" in reason for reason in reasons)


def test_overall_must_recollect_when_one_population_dataset_is_suspect():
    overall, reasons = audit.compose_overall(
        "unaffected",
        [finding_row("good", "aligned"), finding_row("bad", "suspect")],
        [checkpoint_row("c", "usable_for_init")],
    )
    assert overall == "must_recollect"
    assert any("bad" in reason and "suspect" in reason for reason in reasons)


def test_overall_reusable_when_every_part_lines_up():
    overall, reasons = audit.compose_overall(
        "unaffected",
        [finding_row("a", "aligned"), finding_row("b", "aligned")],
        [checkpoint_row("c", "usable_for_init")],
    )
    assert overall == "reusable_for_init"
    assert reasons and "usable_for_init" in reasons[0]


def test_not_a_dataset_directories_do_not_affect_the_overall_verdict():
    # Seven catalog/diagnostic directories used to drag this to "mixed"; rule 3.7
    # v2 keeps them out of the population, so the verdict follows the 16 real ones.
    datasets = [
        finding_row("replay-real-1", "aligned"),
        finding_row("replay-real-2", "aligned"),
        finding_row("replay-catalog-v1", "not_a_dataset"),
        finding_row("replay-diag-v1", "not_a_dataset"),
    ]
    overall, reasons = audit.compose_overall(
        "unaffected", datasets, [checkpoint_row("c", "usable_for_init")]
    )
    assert overall == "reusable_for_init"
    assert any("2 not_a_dataset excluded" in reason for reason in reasons)


def test_population_only_holds_real_datasets():
    rows = [
        finding_row("a", "aligned"),
        finding_row("b", "not_a_dataset"),
    ]
    assert [row["dataset"] for row in audit.dataset_population(rows)] == ["a"]


def test_overall_mixed_names_every_unmet_item_with_its_cause():
    overall, reasons = audit.compose_overall(
        "unaffected",
        [
            finding_row("a", "aligned"),
            {
                "dataset": "b",
                "verdict": "unverifiable",
                "index_field": "unknown",
                "gui_input_match_rate": None,
            },
            {
                "dataset": "c",
                "verdict": "unverifiable",
                "index_field": "logicFrame",
                "gui_input_match_rate": 0.5,
            },
            finding_row("skip", "not_a_dataset"),
        ],
        [checkpoint_row("c", "usable_for_init")],
    )
    assert overall == "mixed"
    joined = " ".join(reasons)
    # One line per failing dataset, each with its own cause, and no line for the
    # population-excluded directory.
    assert "dataset b is 'unverifiable'" in joined
    assert "neither logicFrame nor stageFrame" in joined
    assert "dataset c is 'unverifiable'" in joined
    assert "0.5000" in joined
    assert "skip" not in joined
    assert "mixed" in joined


def test_overall_mixed_when_no_checkpoint_is_usable():
    overall, reasons = audit.compose_overall(
        "unaffected", [finding_row("a", "aligned")], [checkpoint_row("c", "unloadable")]
    )
    assert overall == "mixed"
    assert any("no checkpoint" in reason for reason in reasons)


# ---------------------------------------------------------------------------
# dataset audit against synthetic directories
# ---------------------------------------------------------------------------
def test_dataset_audit_reads_only_three_rows(tmp_path):
    directory = write_dataset(tmp_path, "replay-fake", frame_rows(9))
    finding, notes = audit.audit_dataset(directory)
    assert finding.rows_checked == 3
    assert finding.rows_with_gui_input == 0
    assert finding.index_field == "logicFrame"
    assert finding.verdict == "aligned"
    assert finding.gui_input_match_rate is None
    assert "logicFrame" in finding.fields_present
    assert notes == []


def test_dataset_audit_records_gui_input_rows(tmp_path):
    directory = write_dataset(tmp_path, "replay-fake", frame_rows(2, gui=True))
    finding, _notes = audit.audit_dataset(directory)
    assert finding.rows_with_gui_input == 2


def test_dataset_without_frames_is_not_a_dataset_and_noted(tmp_path):
    (tmp_path / "replay-empty").mkdir()
    finding, notes = audit.audit_dataset(tmp_path / "replay-empty")
    assert finding.verdict == "not_a_dataset"
    assert finding.rows_checked == 0
    assert finding.fields_present == []
    assert len(notes) == 1 and "frames.jsonl" in notes[0]
    assert "population" in notes[0]


def test_stage_frame_dataset_is_suspect(tmp_path):
    directory = write_dataset(tmp_path, "replay-stage", frame_rows(3, logic=False, stage=True))
    finding, _notes = audit.audit_dataset(directory)
    assert finding.index_field == "stageFrame"
    assert finding.verdict == "suspect"


def test_probe_with_gui_input_words_yields_a_rate(tmp_path):
    probe = {"frames": 100, "gui_input_mismatch": {"current": 1, "previous": 3}}
    directory = write_dataset(tmp_path, "replay-probe", frame_rows(3), probe=probe)
    finding, _notes = audit.audit_dataset(directory)
    assert finding.gui_input_match_rate == pytest.approx(0.96)
    assert finding.verdict == "unverifiable"  # below the 0.99 bar


def test_unreadable_probe_weakens_aligned_to_unverifiable(tmp_path):
    directory = write_dataset(tmp_path, "replay-broken", frame_rows(3))
    (directory / "probe.json").write_text("{not json", encoding="utf-8")
    finding, notes = audit.audit_dataset(directory)
    assert finding.index_field == "logicFrame"
    assert finding.verdict == "unverifiable"
    assert any("cannot be read" in note for note in notes)


def test_unreadable_probe_never_hides_a_suspect(tmp_path):
    directory = write_dataset(
        tmp_path, "replay-broken-stage", frame_rows(3, logic=False, stage=True)
    )
    (directory / "probe.json").write_text("[]", encoding="utf-8")
    finding, _notes = audit.audit_dataset(directory)
    assert finding.verdict == "suspect"


def test_dataset_manifest_sha256_hashes_the_index(tmp_path):
    directory = write_dataset(tmp_path, "replay-digest", frame_rows(2))
    expected = audit.sha256_file(directory / "dataset" / "frames.jsonl")
    assert audit.dataset_manifest_sha256(directory) == expected
    assert len(expected) == 64


# ---------------------------------------------------------------------------
# checkpoint audit: a bad file is a result, a good one is usable
# ---------------------------------------------------------------------------
def test_broken_checkpoint_is_unloadable_not_a_crash(tmp_path):
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    broken = evidence / "warmstart-broken.pt"
    broken.write_bytes(b"not a torch checkpoint")
    finding, notes = audit.audit_checkpoint(broken, root=evidence)
    assert finding.loads is False
    assert finding.verdict == "unloadable"
    assert finding.state_sha256 is None
    assert finding.bytes == broken.stat().st_size
    assert len(finding.sha256) == 64
    assert any("failed" in note for note in notes)


def test_good_checkpoint_is_usable_and_strict_loads(tmp_path):
    from touhou_rl.v380 import checkpoint
    from touhou_rl.v380.perception import EncoderConfig
    from touhou_rl.v380.policy import ActorConfig, RecurrentActor

    evidence = tmp_path / "evidence"
    evidence.mkdir()
    config = ActorConfig(
        action_dim=18,
        encoder=EncoderConfig(width=8, depth=1, pooled_dim=8, in_channels=3),
        context_dim=4,
        hidden_dim=32,
    )
    path = evidence / "warmstart-v1.pt"
    written = checkpoint.save_actor(
        path, RecurrentActor(config), metadata={"dataset": "evidence/replay-long-v3"}
    )
    finding, notes = audit.audit_checkpoint(path, root=evidence)
    assert notes == []
    assert finding.loads is True
    assert finding.verdict == "usable_for_init"
    assert finding.actor_source == "evidence/replay-long-v3"
    assert "dataset" in finding.metadata_keys
    assert finding.state_sha256 == written["stateSha256"]
    assert finding.bytes == written["bytes"]


# ---------------------------------------------------------------------------
# read guard
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "relative",
    [
        "Document/Update/Alpha/v3.8.0/evidence/replay-demo-b/pixels/frame-00000303.npz",
        "Document/Update/Alpha/v3.8.0/evidence/replay-demo-b/frames/00000.png",
        "th08_replay/Th8_ud2558.rpy",
        "Document/Update/Alpha/v3.7.6/reports/wpa-contract-review-20261105/review.md",
    ],
)
def test_forbidden_assets_are_refused(relative):
    audit.reset_access_log()
    with pytest.raises(audit.ForbiddenAssetError):
        audit.note_access(ROOT / relative)
    assert audit.is_forbidden(relative) is True
    audit.reset_access_log()


def test_the_v376_alignment_probe_is_readable():
    audit.reset_access_log()
    path = ROOT / (
        "Document/Update/Alpha/v3.7.6/reports/wpa-contract-review-20261105/alignment-probe.json"
    )
    audit.note_access(path)
    assert audit.forbidden_touched() == []
    audit.reset_access_log()


# ---------------------------------------------------------------------------
# decoder section against this repository
# ---------------------------------------------------------------------------
def test_decoder_section_cites_real_lines():
    section = audit.replay_decoder_section()
    assert section["verdict"] == "unaffected"
    assert section["test_file"] == "touhou_rl/tests/test_v380_replay.py"
    assert section["tests_that_would_catch_this_bug"] == []
    assert len(section["evidence_lines"]) >= 8
    for entry in section["evidence_lines"]:
        path, _, line = entry.rpartition(":")
        assert path and line.isdigit(), entry
        text = (ROOT / path).read_text(encoding="utf-8").splitlines()
        assert 1 <= int(line) <= len(text)
        assert text[int(line) - 1].strip(), entry


def test_a_stale_evidence_line_is_rejected():
    with pytest.raises(audit.AuditError):
        audit.verify_evidence_lines([("touhou_rl/v380/replay.py", 999999, "out of range")])
    with pytest.raises(audit.AuditError):
        audit.verify_evidence_lines([("touhou_rl/v380/no-such-file.py", 1, "missing file")])


# ---------------------------------------------------------------------------
# CLI contract (task book 3.3)
# ---------------------------------------------------------------------------
def test_missing_out_is_a_usage_error(capsys):
    assert audit.main([]) == 2
    assert "--out" in capsys.readouterr().err


def test_existing_out_is_refused(tmp_path):
    existing = tmp_path / "a4-20260101-000000"
    existing.mkdir()
    assert audit.main(["--out", str(existing)]) == 2
    assert list(existing.iterdir()) == []


# ---------------------------------------------------------------------------
# report shape
# ---------------------------------------------------------------------------
def sample_report(forbidden: list[str] | None = None) -> audit.AuditReport:
    return audit.AuditReport(
        schema=1,
        run_id="a4-20260101-000000",
        started_at="2026-01-01T00:00:00+08:00",
        finished_at="2026-01-01T00:01:00+08:00",
        replay_decoder=audit.replay_decoder_section(),
        datasets=[
            audit.ClockFinding(
                dataset="replay-a",
                path="evidence/replay-a",
                index_field="logicFrame",
                fields_present=["frame", "logicFrame"],
                rows_checked=3,
                rows_with_gui_input=0,
                gui_input_match_rate=None,
                verdict="aligned",
            ),
            audit.ClockFinding(
                dataset="replay-catalog-b",
                path="evidence/replay-catalog-b",
                index_field="unknown",
                fields_present=[],
                rows_checked=0,
                rows_with_gui_input=0,
                gui_input_match_rate=None,
                verdict="not_a_dataset",
            ),
        ],
        checkpoints=[
            audit.CheckpointFinding(
                name="warmstart-v1.pt",
                path="evidence/warmstart-v1.pt",
                bytes=1042408,
                sha256="A" * 64,
                loads=True,
                state_sha256="B" * 64,
                actor_source="evidence/replay-long-v3",
                metadata_keys=["dataset", "epochs"],
                verdict="usable_for_init",
            )
        ],
        overall="reusable_for_init",
        reasons=[
            "population: 1 dataset participates in the overall rule; 1 replay-* directory is "
            "'not_a_dataset' and is excluded from the population and from data.dev."
        ],
        forbidden_touched=list(forbidden or []),
    )


def test_markdown_is_short_and_carries_the_verdict(tmp_path):
    report = sample_report()
    text = audit.render_markdown(report)
    assert len(text.splitlines()) <= 80
    assert "reusable_for_init" in text
    assert "unaffected" in text
    assert "touhou_rl/v380/replay.py:63" in text
    assert "population: 1 个数据集参与合成；1 个 not_a_dataset 被排除" in text
    assert "not_a_dataset（1）" in text


def test_write_report_creates_both_files(tmp_path):
    out = tmp_path / "a4-20260101-000000"
    json_path, md_path = audit.write_report(sample_report(), out)
    assert json_path.is_file() and md_path.is_file()
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["schema"] == 1
    assert payload["forbidden_touched"] == []
    assert payload["datasets"][0]["dataset"] == "replay-a"
    assert set(payload["replay_decoder"]) == {
        "uses_stage_frames_as_index",
        "uses_logic_frame_as_index",
        "consumes_one_record_per_logic_frame",
        "has_gui_input_crosscheck",
        "test_file",
        "tests_that_would_catch_this_bug",
        "evidence_lines",
        "verdict",
    }


def test_a_report_that_touched_a_forbidden_path_says_so():
    text = audit.render_markdown(sample_report(forbidden=["x/pixels/frame-1.npz"]))
    assert "不可引用" in text
