"""WP03.1a tests — real obs + calibrated labels re-label of the surviving D1 work JSONL.

Every fixture is a synthetic shard tree (obs ``.npy`` planes, shard
``labels.jsonl``, ``shard.json`` and a work-level ``labels.jsonl`` with the
``verified`` detail) shaped exactly like the D1 files.  The fixtures pin the
alignment/trim/fail-closed contract; the real 15-shard slice is produced
separately by ``python tools/rl/v410_relabel_d1.py`` and written under
``Document/Update/Alpha/v4.1.0/evidence/WP03/``.

No test launches the game, trains or collects data.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
_TOOLS = REPO_ROOT / "tools" / "rl"
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

import v410_relabel_d1 as rd  # noqa: E402  (path bootstrap first)

#: Tolerance used by every fixture (the module default is data-derived).
TOL = 2.0
#: ``report.committed_frames_per_decision`` of every fake run.
DECISION_FRAMES = 4
#: ``report.config.horizon`` of every fake run.
HORIZON = 32


# ---------------------------------------------------------------------------
# fixture builders
# ---------------------------------------------------------------------------


def geo_scores() -> list[float]:
    return [100.0 + index / 10.0 for index in range(18)]


def alive_plan(first_action: int = 1, **overrides) -> dict:
    """``died=False`` with a model match and a full horizon → verified_alive."""
    plan = {
        "first_action": first_action,
        "duration": 2,
        "died": False,
        "death_frame": None,
        "margin": 16.0,
        "frames_advanced": 32,
        "max_position_error": 0.5,
        "trajectory_matches": False,
        "events": [],
        "end_xy": [168.0, 384.0],
    }
    plan.update(overrides)
    return plan


def dead_plan(**overrides) -> dict:
    plan = alive_plan(first_action=2, died=True, death_frame=12)
    plan.update(overrides)
    return plan


def mismatch_plan(**overrides) -> dict:
    """``died=False`` but the engine drifted past the tolerance → unknown."""
    plan = alive_plan(first_action=3, max_position_error=9.0)
    plan.update(overrides)
    return plan


def incomplete_plan(**overrides) -> dict:
    """``died=False`` but the plan advanced fewer frames than required → unknown."""
    plan = alive_plan(first_action=4, frames_advanced=8)
    plan.update(overrides)
    return plan


def _mask(plans) -> list[bool]:
    mask = [False] * 18
    for plan in plans:
        mask[int(plan["first_action"])] = True
    return mask


def work_decision(decision: int, plans=None, **overrides) -> dict:
    """One work ``decision`` row (the schema the work JSONL really uses)."""
    plans = [alive_plan()] if plans is None else list(plans)
    row = {
        "kind": "decision",
        "decision": decision,
        "frame": decision * DECISION_FRAMES + DECISION_FRAMES,
        "hash_pre": {"hash": f"{decision:016x}", "frames": decision * DECISION_FRAMES},
        "hash_post": {"hash": f"p{decision:016x}", "frames": decision * DECISION_FRAMES + 4},
        "geo_score": geo_scores(),
        "verified_mask": _mask(plans),
        "verified": plans,
        "chosen_plan": dict(plans[0]),
        "margin": 16.0,
        "bomb": 0,
        "frame_event_flags": 0,
        "events": ["survive"],
        "timing_ms": {"total": 1.0},
    }
    row.update(overrides)
    return row


def work_report(
    *,
    stage: int = 0,
    seed: int = 1,
    decisions: int = 4,
    decision_frames: int = DECISION_FRAMES,
    horizon: int = HORIZON,
    transitions: list[dict] | None = None,
) -> dict:
    return {
        "kind": "report",
        "status": "ok",
        "stop_reason": "stage_changed",
        "mode": "fast",
        "stage": stage,
        "difficulty": 1,
        "team": 0,
        "seed": seed,
        "decisions": decisions,
        "requested_decisions": decisions,
        "decisions_per_decision_frames": 2,
        "committed_frames_per_decision": decision_frames,
        "frames_committed": decisions * decision_frames,
        "survival_frames": decisions * decision_frames,
        "stage_clear": True,
        "deaths_observed": 0,
        "stage_transitions": transitions or [],
        "config": {"horizon": horizon, "beam": 24, "verify_k": 1, "durations": [1, 2]},
    }


def shard_row(decision: int, *, stage: int = 0, decision_frame: int | None = None) -> dict:
    """One old-schema D1 shard ``labels.jsonl`` row."""
    frame = decision * DECISION_FRAMES if decision_frame is None else decision_frame
    return {
        "kind": "decision",
        "schema": "v400-teacher-obs-1",
        "decision": decision,
        "frame": frame,
        "decision_frame": frame,
        "hash_pre": f"{decision:016x}",
        "hash_post": f"p{decision:016x}",
        "scores": geo_scores(),
        "verified_mask": [False] * 17 + [True],
        "verified_count": 1,
        "stage": stage,
        "difficulty": 1,
        "obs": {"row": decision, "play": "obs/play96x112.npy"},
    }


def write_jsonl(path: Path, rows, *, blank_lines: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    chunks = []
    for index, row in enumerate(rows):
        chunks.append(json.dumps(row, ensure_ascii=False))
        if blank_lines and index == 0:
            chunks.extend([""] * blank_lines)
    path.write_text("\n".join(chunks) + "\n", encoding="utf-8")


def build_tree(
    tmp_path: Path,
    *,
    name: str = "fake-shard",
    shard_decisions: int = 4,
    work_decisions: int | None = None,
    obs_rows: int | None = None,
    stage: int = 0,
    seed: int = 1,
    plans_by_decision=None,
    decision_frames: int = DECISION_FRAMES,
    horizon: int = HORIZON,
    report_decisions: int | None = None,
    trim_transition: bool = True,
    write_shard_json: bool = True,
) -> dict:
    """Build one shard dir + work dir pair and return the paths it wrote."""
    d1 = tmp_path / "d1"
    work = tmp_path / "work"
    shard_dir = d1 / "shards" / name
    work_dir = work / name
    (shard_dir / "obs").mkdir(parents=True, exist_ok=True)
    work_dir.mkdir(parents=True, exist_ok=True)

    rows = shard_decisions if obs_rows is None else obs_rows
    rng = np.random.default_rng(0)
    planes = {
        "play96x112": (rows, 4, 112, 96),
        "hud": (rows, 56, 160),
        "act_hist": (rows, 8, 18),
    }
    for plane, shape in planes.items():
        array = rng.integers(0, 255, size=shape, dtype=np.uint8)
        np.save(shard_dir / "obs" / f"{plane}.npy", array)

    shard_rows = [shard_row(index, stage=stage) for index in range(shard_decisions)]
    write_jsonl(shard_dir / "labels.jsonl", shard_rows)

    if work_decisions is None:
        work_decisions = shard_decisions + (1 if trim_transition else 0)
    plans_by_decision = plans_by_decision or {}
    decisions = [
        work_decision(
            index,
            plans=plans_by_decision[index] if index in plans_by_decision else [alive_plan()],
        )
        for index in range(work_decisions)
    ]
    transitions = (
        [{"decision": shard_decisions, "frame": shard_decisions * decision_frames,
          "from_stage": stage, "to_stage": stage + 1}]
        if work_decisions > shard_decisions
        else []
    )
    report = work_report(
        stage=stage,
        seed=seed,
        decisions=work_decisions if report_decisions is None else report_decisions,
        decision_frames=decision_frames,
        horizon=horizon,
        transitions=transitions,
    )
    write_jsonl(work_dir / "labels.jsonl", [report, *decisions])

    if write_shard_json:
        labels_bytes = (shard_dir / "labels.jsonl").read_bytes()
        obs_block = {}
        for plane in planes:
            path = shard_dir / "obs" / f"{plane}.npy"
            obs_block[plane] = {
                "path": f"obs/{plane}.npy",
                "shape": list(planes[plane]),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        (shard_dir / "shard.json").write_text(
            json.dumps(
                {
                    "schema": "v400-teacher-obs-shard-1",
                    "shard": name,
                    "complete": True,
                    "decision_count": shard_decisions,
                    "decisions": shard_decisions,
                    "decision_frames": 2,
                    "frames_per_decision": decision_frames,
                    "stage": stage,
                    "difficulty": 1,
                    "team": 0,
                    "seed": seed,
                    "labels": {
                        "path": "labels.jsonl",
                        "rows": shard_decisions,
                        "sha256": hashlib.sha256(labels_bytes).hexdigest(),
                    },
                    "obs": obs_block,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return {
        "root": tmp_path,
        "d1": d1,
        "work": work,
        "shard_dir": shard_dir,
        "work_dir": work_dir,
        "shard_labels": shard_dir / "labels.jsonl",
        "work_labels": work_dir / "labels.jsonl",
        "shard_json": shard_dir / "shard.json",
        "obs_rows": rows,
        "shard_decisions": shard_decisions,
        "work_decisions": work_decisions,
    }


def load_work(path: Path) -> list[dict]:
    rows, _ = rd.read_jsonl(path)
    return rows


def align(tree: dict, *, obs_length: int | None = None) -> dict:
    work_rows, _ = rd.read_jsonl(tree["work_labels"])
    shard_rows, _ = rd.read_jsonl(tree["shard_labels"])
    return rd.align_labels(
        work_rows,
        {"decisions": len(shard_rows), "rows": shard_rows},
        tree["obs_rows"] if obs_length is None else obs_length,
    )


def only_shard(tree: dict) -> dict:
    shards = rd.discover_shards(tree["d1"], tree["work"])
    assert len(shards) == 1
    return shards[0]


# ---------------------------------------------------------------------------
# discovery
# ---------------------------------------------------------------------------


def test_discover_returns_name_work_rows_obs_shape_and_shard_decisions(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=5, trim_transition=False)
    shards = rd.discover_shards(tree["d1"], tree["work"])
    assert len(shards) == 1
    shard = shards[0]
    assert shard["shard"] == "fake-shard"
    assert shard["work_label_rows"] == 6  # report + 5 decisions
    assert shard["shard_decisions"] == 5
    assert shard["obs_shape"] == [5, 4, 112, 96]
    assert shard["obs_length"] == 5
    assert shard["obs_matches_shard_decisions"] is True
    assert shard["obs"]["hud"]["shape"] == [5, 56, 160]
    assert shard["obs"]["act_hist"]["shape"] == [5, 8, 18]


def test_discover_skips_shard_without_work_labels(tmp_path):
    tree = build_tree(tmp_path)
    # a second shard with obs but no work labels is not part of the slice
    (tree["d1"] / "shards" / "no-work-shard" / "obs").mkdir(parents=True)
    (tree["d1"] / "shards" / "no-work-shard" / "labels.jsonl").write_text("{}\n", encoding="utf-8")
    shards = rd.discover_shards(tree["d1"], tree["work"])
    assert [shard["shard"] for shard in shards] == ["fake-shard"]


def test_discover_requires_observations_when_work_labels_exist(tmp_path):
    tree = build_tree(tmp_path)
    for path in (tree["shard_dir"] / "obs").glob("*.npy"):
        path.unlink()
    with pytest.raises(rd.RelabelInputError, match="observation"):
        rd.discover_shards(tree["d1"], tree["work"])


# ---------------------------------------------------------------------------
# alignment: one trailing stage-transition decision is trimmed
# ---------------------------------------------------------------------------


def test_align_trims_single_trailing_transition_decision(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=True)
    aligned = align(tree)
    assert aligned["decisions"] == 4
    assert aligned["work_decisions"] == 5
    assert aligned["trimmed_decisions"] == 1
    assert aligned["trim_reason"] == "stage_transition_trim"
    assert aligned["trimmed"][0]["decision"] == 4
    assert aligned["trimmed"][0]["decision_frame"] == 16
    assert [pair["decision"] for pair in aligned["pairs"]] == [0, 1, 2, 3]
    # every pair is keyed on the pre-commit frame, not the post-commit work frame
    for pair in aligned["pairs"]:
        assert pair["decision_frame"] == pair["decision"] * DECISION_FRAMES
        assert pair["work_row"]["frame"] == pair["decision"] * DECISION_FRAMES + DECISION_FRAMES


def test_align_without_trailing_row_trims_nothing(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    aligned = align(tree)
    assert aligned["decisions"] == 4
    assert aligned["trimmed_decisions"] == 0
    assert aligned["trim_reason"] == "none"


def test_relabel_manifest_records_the_trim(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=True)
    entry = rd.relabel_shard(
        only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out", write_labels=True
    )
    assert entry["decisions"] == 4
    assert entry["work_decisions"] == 5
    assert entry["alignment"]["trimmed_decisions"] == 1
    assert entry["alignment"]["trimmed"][0]["reason"] == "stage_transition_trim"
    assert entry["alignment"]["by"] == ["decision", "hash_pre", "decision_frame"]


# ---------------------------------------------------------------------------
# alignment: fail-closed
# ---------------------------------------------------------------------------


def test_align_rejects_missing_middle_decision(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    rows = load_work(tree["work_labels"])
    broken = [rows[0], rows[1], rows[3], rows[4]]  # decision 2 missing
    write_jsonl(tree["work_labels"], broken)
    with pytest.raises(rd.RelabelAlignmentError, match="contiguous"):
        align(tree)


def test_align_rejects_duplicate_decision(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    rows = load_work(tree["work_labels"])
    broken = [rows[0], rows[1], rows[2], rows[2], rows[3], rows[4]]
    write_jsonl(tree["work_labels"], broken)
    with pytest.raises(rd.RelabelAlignmentError, match="contiguous"):
        align(tree)


def test_align_rejects_obs_length_mismatch(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    with pytest.raises(rd.RelabelAlignmentError, match="obs length"):
        align(tree, obs_length=3)


def test_align_rejects_short_work_file(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    rows = load_work(tree["work_labels"])
    write_jsonl(tree["work_labels"], rows[:-1])  # one decision label missing
    with pytest.raises(rd.RelabelAlignmentError, match="no label"):
        align(tree)


def test_align_rejects_hash_pre_mismatch(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    rows = load_work(tree["work_labels"])
    rows[3]["hash_pre"] = {"hash": "deadbeefdeadbeef", "frames": 8}  # decision 2
    write_jsonl(tree["work_labels"], rows)
    with pytest.raises(rd.RelabelAlignmentError, match="hash_pre mismatch"):
        align(tree)


def test_align_rejects_decision_frame_mismatch(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    rows = load_work(tree["work_labels"])
    rows[3]["hash_pre"] = {"hash": f"{2:016x}", "frames": 12}  # decision 2, wrong frame
    write_jsonl(tree["work_labels"], rows)
    with pytest.raises(rd.RelabelAlignmentError, match="decision_frame mismatch"):
        align(tree)


def test_align_rejects_trailing_row_that_does_not_advance(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=True)
    rows = load_work(tree["work_labels"])
    rows[-1]["hash_pre"] = {"hash": f"{4:016x}", "frames": 8}  # inside the obs window
    write_jsonl(tree["work_labels"], rows)
    with pytest.raises(rd.RelabelAlignmentError, match="does not advance"):
        align(tree)


def test_align_requires_a_report_row(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    rows = load_work(tree["work_labels"])
    write_jsonl(tree["work_labels"], rows[1:])
    with pytest.raises(rd.RelabelAlignmentError, match="report"):
        align(tree)


# ---------------------------------------------------------------------------
# calibrated alive / dead / unknown mapping
# ---------------------------------------------------------------------------


def test_relabel_maps_calibrated_alive_dead_unknown(tmp_path):
    tree = build_tree(
        tmp_path,
        shard_decisions=4,
        trim_transition=False,
        plans_by_decision={
            0: [alive_plan(first_action=1)],
            1: [dead_plan()],
            2: [mismatch_plan()],
            3: [incomplete_plan()],
        },
    )
    entry = rd.relabel_shard(
        only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out", write_labels=True
    )
    assert entry["decisions"] == 4
    assert entry["alive"] == 1
    assert entry["dead"] == 1
    assert entry["unknown"] == 2
    assert entry["counts"]["model_mismatch"] == 1
    assert entry["counts"]["incomplete"] == 1
    assert entry["counts"]["died_true_plans"] == 1
    assert entry["counts"]["died_false_plans"] == 3
    assert entry["counts"]["decision_alive"] == 1
    assert entry["counts"]["decision_dead"] == 1
    assert entry["counts"]["decision_unknown"] == 2

    labels = [
        json.loads(line)
        for line in (tmp_path / "out" / "fake-shard" / rd.LABEL_FILE_NAME)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    assert [row["survival_status"][0] for row in labels] == [
        "verified_alive",
        "verified_dead",
        "unknown",
        "unknown",
    ]
    assert labels[2]["verified"][0]["survival_reason"] == "model_mismatch"
    assert labels[3]["verified"][0]["survival_reason"] == "incomplete_execution"
    # the engine verdict wins: a died plan keeps its detail and is never alive
    assert labels[1]["verified"][0]["died"] is True
    assert labels[1]["verified"][0]["death_frame"] == 12


def test_unverified_candidates_are_unknown_in_query_status(tmp_path):
    tree = build_tree(
        tmp_path,
        shard_decisions=2,
        trim_transition=False,
        plans_by_decision={0: [alive_plan(first_action=7)]},
    )
    entry = rd.relabel_shard(
        only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out", write_labels=True
    )
    labels = [
        json.loads(line)
        for line in (tmp_path / "out" / "fake-shard" / rd.LABEL_FILE_NAME)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    first = labels[0]
    assert len(first["query_status"]) == 18
    assert first["query_status"][7] == "verified"
    assert [index for index, value in enumerate(first["query_status"]) if value == "verified"] == [7]
    assert first["query_status"].count("unknown") == 17
    assert entry["counts"]["query_verified"] == 2
    assert entry["counts"]["query_unknown"] == 34


def test_label_rows_point_at_the_obs_row_and_frame(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    rd.relabel_shard(only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out", write_labels=True)
    labels = [
        json.loads(line)
        for line in (tmp_path / "out" / "fake-shard" / rd.LABEL_FILE_NAME)
        .read_text(encoding="utf-8")
        .splitlines()
        if line.strip()
    ]
    for index, row in enumerate(labels):
        assert row["decision"] == index
        assert row["obs_row"] == index
        assert row["decision_frame"] == index * DECISION_FRAMES
        assert row["frame"] == index * DECISION_FRAMES + DECISION_FRAMES
        assert row["obs"]["row"] == index
        assert row["obs"]["decision_frame"] == index * DECISION_FRAMES
        assert row["obs"]["planes"]["play96x112"] == "obs/play96x112.npy"
        assert row["schema"] == rd.LABEL_SCHEMA


# ---------------------------------------------------------------------------
# bad JSON / blank lines / no fake observations
# ---------------------------------------------------------------------------


def test_bad_json_line_raises(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    text = tree["work_labels"].read_text(encoding="utf-8").splitlines()
    text[2] = "{not json"
    tree["work_labels"].write_text("\n".join(text) + "\n", encoding="utf-8")
    with pytest.raises(rd.RelabelError, match="bad JSON"):
        rd.relabel_shard(only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out")


def test_blank_lines_are_counted_not_fatal(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    rows = load_work(tree["work_labels"])
    write_jsonl(tree["work_labels"], rows, blank_lines=2)
    entry = rd.relabel_shard(
        only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out", write_labels=True
    )
    assert entry["decisions"] == 3
    assert entry["inputs"]["work_labels"]["blank_lines"] == 2


def test_relabel_writes_labels_only_never_observations(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4)
    out = tmp_path / "out"
    result = rd.run_relabel(
        d1_root=tree["d1"],
        work_root=tree["work"],
        out_dir=out,
        manifest_path=tmp_path / "evidence" / "relabel_manifest.json",
        s1_audit_path=tmp_path / "evidence" / "s1_partial_audit.json",
        tolerance=TOL,
        command=["tools/rl/v410_relabel_d1.py"],
    )
    entry = result["manifest"]["shards"][0]
    assert entry["obs"]["copied"] is False
    assert list(out.rglob("*.npy")) == []
    labels_files = sorted(out.rglob("*"))
    assert [path.name for path in labels_files if path.is_file()] == [rd.LABEL_FILE_NAME]
    # the per-row obs pointer stays relative to the shard directory
    labels_path = Path(entry["labels_output"]["path"])
    if not labels_path.is_absolute():
        labels_path = REPO_ROOT / labels_path
    assert labels_path.is_file()
    rows = [json.loads(line) for line in labels_path.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == 4
    assert rows[0]["obs"]["planes"]["hud"] == "obs/hud.npy"


def test_obs_sha256_mismatch_fails_closed(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    play = tree["shard_dir"] / "obs" / "play96x112.npy"
    play.write_bytes(play.read_bytes() + b"tampered")
    with pytest.raises(rd.RelabelInputError, match="sha256"):
        rd.relabel_shard(only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out")


def test_obs_shape_mismatch_fails_closed(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    # drop the last observation row of hud: headers disagree with the labels
    hud = np.load(tree["shard_dir"] / "obs" / "hud.npy")
    np.save(tree["shard_dir"] / "obs" / "hud.npy", hud[:-1])
    with pytest.raises(rd.RelabelInputError, match="row"):
        rd.relabel_shard(only_shard(tree), tolerance=TOL, out_dir=tmp_path / "out")


# ---------------------------------------------------------------------------
# manifest fields and SHAs
# ---------------------------------------------------------------------------


def test_manifest_records_counts_paths_and_sha256(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=4, stage=0, seed=3)
    out = tmp_path / "out"
    manifest_path = tmp_path / "evidence" / "relabel_manifest.json"
    audit_path = tmp_path / "evidence" / "s1_partial_audit.json"
    result = rd.run_relabel(
        d1_root=tree["d1"],
        work_root=tree["work"],
        out_dir=out,
        manifest_path=manifest_path,
        s1_audit_path=audit_path,
        tolerance=TOL,
        command=["tools/rl/v410_relabel_d1.py"],
        obs_sha256=True,
    )
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema"] == rd.MANIFEST_SCHEMA
    assert manifest["totals"]["shards_processed"] == 1
    assert manifest["totals"]["decisions"] == 4
    assert manifest["totals"]["alive"] == 4
    assert manifest["totals"]["trimmed_decisions"] == 1
    entry = manifest["shards"][0]
    assert entry["shard"] == "fake-shard"
    assert entry["stage"] == 0
    assert entry["seed"] == 3
    assert entry["decisions"] == 4
    assert entry["obs"]["rows"] == 4
    play_meta = entry["obs"]["planes"]["play96x112"]
    assert play_meta["path"] == "obs/play96x112.npy"
    assert play_meta["sha256"] == rd.sha256_file(tree["shard_dir"] / "obs" / "play96x112.npy")
    assert play_meta["sha256_matches_shard_json"] is True
    assert entry["integrity"]["labels_sha256_matches"] is True
    assert entry["counts"]["decisions"] == 4
    assert entry["alignment"]["verified_pairs"] == 4
    assert entry["rule"]["tolerance"] == TOL
    assert entry["rule"]["decision_frames"] == DECISION_FRAMES
    assert entry["rule"]["horizon"] == HORIZON
    labels_output = entry["labels_output"]
    assert labels_output["rows"] == 4
    labels_path = Path(labels_output["path"])
    if not labels_path.is_absolute():
        labels_path = REPO_ROOT / labels_path
    assert labels_output["sha256"] == rd.sha256_file(labels_path)
    assert result["manifest"]["rule"]["label_schema"] == rd.LABEL_SCHEMA
    assert json.loads(audit_path.read_text(encoding="utf-8"))["schema"] == rd.S1_AUDIT_SCHEMA


# ---------------------------------------------------------------------------
# S1 partial audit: honest shortfall
# ---------------------------------------------------------------------------


def test_s1_partial_audit_reports_shortfall(tmp_path):
    first = build_tree(tmp_path, name="s0-seed1", shard_decisions=5, stage=0, seed=1)
    build_tree(tmp_path, name="s0-seed2", shard_decisions=5, stage=0, seed=2)
    result = rd.run_relabel(
        d1_root=first["d1"],
        work_root=first["work"],
        out_dir=tmp_path / "out",
        manifest_path=tmp_path / "evidence" / "relabel_manifest.json",
        s1_audit_path=tmp_path / "evidence" / "s1_partial_audit.json",
        tolerance=TOL,
        command=["tools/rl/v410_relabel_d1.py"],
    )
    audit = result["s1_audit"]
    assert audit["schema"] == rd.S1_AUDIT_SCHEMA
    assert audit["decisions"] == 10
    assert audit["unique_seeds"] == 2
    assert audit["seeds"] == [1, 2]
    assert audit["observations_present"] is True
    against = audit["against_s1"]
    assert against["passed"] is False
    assert against["status"] == "shortfall"
    assert against["shortfall_decisions"] == rd.S1_MIN_DECISIONS - 10
    assert against["shortfall_seeds"] == rd.S1_MIN_SEEDS - 2
    assert against["thresholds"]["min_decisions"] == 50_000
    assert against["thresholds"]["min_seeds"] == 20
    assert any("50000" in reason or "50,000" in reason for reason in against["reasons"]) or (
        any(not check["ok"] for check in against["checks"])
    )
    # an S1 pass must never be claimed from a partial slice
    assert audit["against_s1"]["passed"] is False
    assert "not D410-S1" in " ".join(audit["not_claimed"])


def test_s1_audit_only_uses_stage_zero_shards(tmp_path):
    first = build_tree(tmp_path, name="s0", shard_decisions=3, stage=0, seed=1)
    build_tree(tmp_path, name="s1", shard_decisions=4, stage=1, seed=2)
    result = rd.run_relabel(
        d1_root=first["d1"],
        work_root=first["work"],
        out_dir=tmp_path / "out",
        manifest_path=None,
        s1_audit_path=None,
        tolerance=TOL,
        command=["tools/rl/v410_relabel_d1.py"],
    )
    audit = result["s1_audit"]
    assert audit["selection"]["stage0_shards"] == ["s0"]
    assert audit["selection"]["excluded_shards"] == [{"shard": "s1", "stage": 1}]
    assert audit["decisions"] == 3
    assert audit["unique_seeds"] == 1
    # the manifest still covers both stages
    assert result["manifest"]["totals"]["shards_processed"] == 2
    assert result["manifest"]["totals"]["decisions"] == 7
    assert set(result["manifest"]["stages"]) == {"0", "1"}


def test_multi_partial_reports_shortfall_in_frames_and_stages(tmp_path):
    tree = build_tree(tmp_path, name="only", shard_decisions=5, stage=0, seed=1)
    result = rd.run_relabel(
        d1_root=tree["d1"],
        work_root=tree["work"],
        out_dir=tmp_path / "out",
        manifest_path=None,
        s1_audit_path=None,
        tolerance=TOL,
        command=["tools/rl/v410_relabel_d1.py"],
    )
    multi = result["s1_audit"]["multi_partial"]
    assert multi["schema"] == "v410-multi-partial/1"
    assert multi["passed"] is False
    assert multi["status"] == "shortfall"
    assert multi["metrics"]["decisions"] == 5
    assert multi["metrics"]["frames_from_obs_decisions"] == 5 * DECISION_FRAMES
    assert multi["metrics"]["stages_present"] == 1
    assert multi["shortfall_frames"] == rd.MULTI_TARGET_FRAMES - 5 * DECISION_FRAMES
    assert multi["shortfall_stages"] == rd.MULTI_TARGET_STAGES - 1
    stage = multi["per_stage"][0]
    assert stage["stage"] == 0
    assert stage["frames_from_obs_decisions"] == 5 * DECISION_FRAMES
    assert stage["shortfall_frames"] == rd.MULTI_MIN_FRAMES_PER_STAGE - 5 * DECISION_FRAMES


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_main_writes_both_evidence_files_and_returns_zero(tmp_path, capsys):
    tree = build_tree(tmp_path, shard_decisions=4, stage=0, seed=4)
    manifest_path = tmp_path / "evidence" / "relabel_manifest.json"
    audit_path = tmp_path / "evidence" / "s1_partial_audit.json"
    code = rd.main(
        [
            "--d1-root", str(tree["d1"]),
            "--work-root", str(tree["work"]),
            "--out", str(tmp_path / "out"),
            "--manifest", str(manifest_path),
            "--s1-audit", str(audit_path),
            "--tolerance", str(TOL),
            "--quiet",
        ]
    )
    assert code == rd.EXIT_OK
    assert manifest_path.is_file()
    assert audit_path.is_file()
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["shards_processed"] == 1
    assert summary["decisions"] == 4
    assert summary["s1_status"] == "shortfall"


def test_main_returns_two_when_no_shard_has_work_labels(tmp_path, capsys):
    tree = build_tree(tmp_path)
    (tree["work"] / "fake-shard" / "labels.jsonl").unlink()
    code = rd.main(
        [
            "--d1-root", str(tree["d1"]),
            "--work-root", str(tree["work"]),
            "--out", str(tmp_path / "out"),
            "--manifest", str(tmp_path / "evidence" / "m.json"),
            "--s1-audit", str(tmp_path / "evidence" / "a.json"),
            "--quiet",
        ]
    )
    assert code == rd.EXIT_INPUT_MISSING
    assert not (tmp_path / "evidence" / "m.json").exists()
    capsys.readouterr()


def test_main_returns_three_on_alignment_failure(tmp_path, capsys):
    tree = build_tree(tmp_path, shard_decisions=4, trim_transition=False)
    rows = load_work(tree["work_labels"])
    write_jsonl(tree["work_labels"], [rows[0], rows[1], rows[3], rows[4]])
    code = rd.main(
        [
            "--d1-root", str(tree["d1"]),
            "--work-root", str(tree["work"]),
            "--out", str(tmp_path / "out"),
            "--manifest", str(tmp_path / "evidence" / "m.json"),
            "--s1-audit", str(tmp_path / "evidence" / "a.json"),
            "--tolerance", str(TOL),
            "--quiet",
        ]
    )
    assert code == rd.EXIT_RELABEL_FAILED
    assert not (tmp_path / "evidence" / "m.json").exists()
    capsys.readouterr()


def test_no_write_labels_leaves_the_output_directory_empty(tmp_path):
    tree = build_tree(tmp_path, shard_decisions=3, trim_transition=False)
    out = tmp_path / "out"
    result = rd.run_relabel(
        d1_root=tree["d1"],
        work_root=tree["work"],
        out_dir=out,
        manifest_path=tmp_path / "m.json",
        s1_audit_path=tmp_path / "a.json",
        tolerance=TOL,
        write_labels=False,
        command=["tools/rl/v410_relabel_d1.py"],
    )
    entry = result["manifest"]["shards"][0]
    assert entry["labels_output"]["written"] is False
    assert entry["labels_output"]["sha256"] is None
    assert entry["decisions"] == 3
    assert not out.exists() or list(out.rglob("*")) == []
