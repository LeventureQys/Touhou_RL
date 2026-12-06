"""WP02.1 teacher-label audit tests.

Every shard here is synthesised under ``tmp_path`` from the *real* D1 row shape
(``v400-teacher-obs-1``: the 16 required fields plus ``obs``), so the tests
exercise the same decoder the real audit uses.  No game, no engine, no training,
no collection, no writes outside ``tmp_path``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from touhou_rl.v410 import teacher_audit as ta

SHARD = "d1-s0d1-n4-seed1-shard"


# ---------------------------------------------------------------------------
# synthetic rows in the real D1 shape
# ---------------------------------------------------------------------------


def _scores(top: int = 7, top_value: float = 117.125, base: float = 111.791667) -> list[float]:
    """18 finite scores with ``top`` set apart, like a verify_k=1 fast label."""
    values = [base + 0.001 * index for index in range(ta.N_CAND)]
    values[top] = top_value
    return values


def _plan(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "first_action": 7,
        "duration": 2,
        "slots": [7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "margin": 16.0,
        "death_frame": None,
        "end_xy": [168.0, 384.0],
        "score": 117.125,
        "verified": True,
        "align": 0.2812,
        "edge": 0.0,
        "high": 0.0,
        "items": 0.0,
        "bottom": 0.0,
        "escape": 0.0,
        "boss": 0.0,
        "top": 0.0,
        "corner": 0.0,
        "laser": 0.0,
        "geo_score": 117.125,
    }
    payload.update(overrides)
    return payload


def _mask(*indices: int) -> list[bool]:
    mask = [False] * ta.N_CAND
    for index in indices:
        mask[index] = True
    return mask


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": "decision",
        "schema": "v400-teacher-obs-1",
        "decision": 0,
        "frame": 0,
        "decision_frame": 0,
        "frames_per_decision": 4,
        "decision_frames": 2,
        "scores": _scores(),
        "verified_mask": _mask(7),
        "verified_count": 1,
        "bomb": 0,
        "margin": 16.0,
        "chosen_plan": _plan(),
        "stage": 0,
        "difficulty": 1,
        "obs": {
            "shard": SHARD,
            "label_frame": 0,
            "label_frames": [0, 1],
            "row": 0,
        },
        "channel": "shadow-labels",
        "pixel_channel": "env",
        "start_mode": "shard",
        "start_frame": 0,
        "hash_pre": "7f04c7361749ed9f",
        "hash_post": "e3b18537a740bc49",
        "step_frames": [65, 65, 65, 65],
        "frame_event_flags": 5120,
        "shoot_release": False,
        "bomb_death_available": True,
    }
    row.update(overrides)
    return row


def _chain(*rows: dict[str, Any], start: int = 0) -> list[dict[str, Any]]:
    """Give rows consecutive ``decision``/``decision_frame``/``obs`` timestamps."""
    out: list[dict[str, Any]] = []
    for offset, row in enumerate(rows):
        item = dict(row)
        decision = start + offset
        frame = decision * int(item["frames_per_decision"])
        item["decision"] = decision
        item["frame"] = frame
        item["decision_frame"] = frame
        obs = dict(item.get("obs") or {})
        obs["row"] = decision
        obs["label_frame"] = frame
        obs["label_frames"] = [frame, frame + 1]
        item["obs"] = obs
        out.append(item)
    return out


def _write_shard(
    root: Path,
    name: str,
    rows: list[dict[str, Any]],
    *,
    meta: dict[str, Any] | None = None,
    raw_lines: list[str] | None = None,
) -> Path:
    shard = root / name
    shard.mkdir(parents=True, exist_ok=True)
    lines = raw_lines if raw_lines is not None else [
        json.dumps(row, ensure_ascii=False) for row in rows
    ]
    (shard / "labels.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if meta is not None:
        (shard / "shard.json").write_text(json.dumps(meta), encoding="utf-8")
    return shard


# ---------------------------------------------------------------------------
# 1. verified_mask True is not survival: death_frame non-null on a verified plan
# ---------------------------------------------------------------------------


def test_verified_mask_true_with_nonnull_death_frame_is_reported_not_survived() -> None:
    rows = _chain(
        _row(chosen_plan=_plan(verified=True, death_frame=13)),
        _row(chosen_plan=_plan(verified=True, death_frame=None)),
    )
    stats = ta.audit_label_rows(rows, shard=SHARD)

    assert stats["rows"] == 2
    assert stats["verified_mask_true_candidates"] == 2
    assert stats["verified_decisions"] == 2
    assert stats["chosen_plan"]["verified_true"] == 2
    assert stats["chosen_plan"]["death_frame_nonnull"] == 1
    assert stats["chosen_plan"]["death_frame_null"] == 1
    assert stats["chosen_plan"]["verified_true_and_death_frame_nonnull"] == 1
    assert stats["chosen_plan"]["death_frame"]["min"] == 13.0
    # the audit must not invent a survivorship field anywhere in its output
    blob = json.dumps(stats).lower()
    assert "survived" not in blob
    assert "survived_count" not in blob
    assert "alive" not in blob


# ---------------------------------------------------------------------------
# 2. verified_count == 0
# ---------------------------------------------------------------------------


def test_verified_count_zero_is_recorded_without_survival_claim() -> None:
    rows = _chain(
        _row(
            scores=[111.0] * ta.N_CAND,
            verified_mask=_mask(),
            verified_count=0,
            chosen_plan=None,
            margin=None,
        ),
        _row(verified_mask=_mask(), verified_count=0, chosen_plan=None, margin=None),
    )
    stats = ta.audit_label_rows(rows, shard=SHARD)

    assert stats["verified_count"]["distribution"] == {"0": 2}
    assert stats["verified_count"]["zero"] == 2
    assert stats["verified_mask_true_candidates"] == 0
    assert stats["verified_decisions"] == 0
    assert stats["unverified_decisions"] == 2
    assert stats["chosen_plan"]["null"] == 2
    assert stats["margin"]["null"] == 2
    assert stats["problems"] == {}


# ---------------------------------------------------------------------------
# 3. missing died / frames_advanced / trajectory_matches / verification_horizon
# ---------------------------------------------------------------------------


def test_missing_died_field_is_absent_never_a_pass() -> None:
    stats = ta.audit_label_rows(_chain(_row(), _row()), shard=SHARD)

    probe = stats["missing_fields"]["probe_fields"]
    for field in ("died", "frames_advanced", "trajectory_matches", "verification_horizon"):
        assert probe[field]["status"] == "absent"
        assert probe[field]["present_rows"] == 0
        assert probe[field]["absent_rows"] == 2
    assert set(stats["missing_fields"]["absent"]) >= {
        "died",
        "frames_advanced",
        "trajectory_matches",
        "verification_horizon",
    }
    assert stats["missing_fields"]["required"]["present"] is True
    plan_probe = stats["missing_fields"]["chosen_plan_probe_fields"]
    assert plan_probe["died"]["status"] == "absent"
    note = stats["missing_fields"]["note"]
    assert "absent" in note and "never as a pass" in note
    assert "ok" not in json.dumps(stats["missing_fields"]).lower()

    # a row that *does* carry died must flip the presence counter
    with_died = _row()
    with_died["died"] = False
    stats2 = ta.audit_label_rows(_chain(with_died), shard=SHARD)
    assert stats2["missing_fields"]["probe_fields"]["died"] == {
        "present_rows": 1,
        "absent_rows": 0,
        "status": "present",
    }


# ---------------------------------------------------------------------------
# 4. fail-closed readers
# ---------------------------------------------------------------------------


def test_bad_json_line_fails_closed_with_line_number(tmp_path: Path) -> None:
    good = json.dumps(_row())
    shard = _write_shard(
        tmp_path, SHARD, [], raw_lines=[good, '{"kind": "decision", broken', good]
    )
    with pytest.raises(ta.TeacherAuditError) as error:
        ta.audit_shard(shard)
    assert error.value.line == 2
    assert "bad JSON" in str(error.value)
    assert str(shard / "labels.jsonl") in str(error.value)


def test_truncated_last_line_fails_closed(tmp_path: Path) -> None:
    text = json.dumps(_row())
    shard = _write_shard(tmp_path, SHARD, [], raw_lines=[text, text[: len(text) // 2]])
    with pytest.raises(ta.TeacherAuditError) as error:
        ta.audit_shard(shard / "labels.jsonl")
    assert error.value.line == 2


def test_blank_line_fails_closed(tmp_path: Path) -> None:
    shard = _write_shard(tmp_path, SHARD, [], raw_lines=[json.dumps(_row()), "   "])
    with pytest.raises(ta.TeacherAuditError) as error:
        ta.audit_shard(shard)
    assert error.value.line == 2
    assert "blank line" in str(error.value)


@pytest.mark.parametrize(
    "mutate, needle",
    [
        (lambda row: row.pop("scores"), "missing required field 'scores'"),
        (lambda row: row.pop("verified_mask"), "missing required field 'verified_mask'"),
        (lambda row: row.__setitem__("scores", [1.0] * 17), "'scores' must be a list of 18"),
        (lambda row: row.__setitem__("verified_count", "1"), "must be an int"),
        (lambda row: row.__setitem__("bomb", 2), "'bomb' must be 0 or 1"),
        (lambda row: row.__setitem__("chosen_plan", {"verified": True}), "first_action"),
        (lambda row: row["chosen_plan"].__setitem__("death_frame", "1"), "death_frame"),
        (lambda row: row["chosen_plan"].__setitem__("first_action", 18), "first_action"),
        (lambda row: row.__setitem__("verified_mask", [0] * 18), "not a bool"),
    ],
    ids=[
        "no-scores",
        "no-verified-mask",
        "scores-17",
        "verified-count-str",
        "bomb-2",
        "plan-without-first-action",
        "plan-death-frame-str",
        "plan-first-action-18",
        "mask-int",
    ],
)
def test_required_field_violations_fail_closed(
    mutate, needle: str
) -> None:
    row = _row()
    mutate(row)
    with pytest.raises(ta.TeacherAuditError) as error:
        ta.audit_label_rows([row], shard=SHARD)
    assert needle in str(error.value)


# ---------------------------------------------------------------------------
# 5. top1-top2 gap and ties
# ---------------------------------------------------------------------------


def test_top1_top2_tie_is_detected() -> None:
    tied = _scores(top=3, top_value=117.125)
    tied[7] = 117.125  # exact tie between first_action 3 and 7
    rows = _chain(
        _row(scores=tied, verified_mask=_mask(3, 7), verified_count=2),
        _row(scores=_scores(top=7, top_value=117.125)),
    )
    stats = ta.audit_label_rows(rows, shard=SHARD)
    scores = stats["scores"]

    assert scores["exact_ties"] == 1
    assert scores["top1_top2_gap"]["min"] == 0.0
    assert scores["top1_top2_gap"]["count"] == 2
    assert scores["top1_top2_gap"]["max"] > 0.0
    # the tie row's argmax is the first index carrying the max value
    assert scores["top1_index"].get("3") == 1
    assert scores["top1_index"].get("7") == 1
    assert scores["top1_is_verified"] == 2


def test_single_verified_gap_below_discount_is_flagged() -> None:
    """The stored gap is raw - (raw - 5), so a gap < 5 is a contradiction."""
    broken = _scores(top=7, top_value=112.0)  # close to the unverified base
    rows = _chain(_row(scores=broken))
    stats = ta.audit_label_rows(rows, shard=SHARD)
    assert stats["scores"]["single_verified_gap_min"] == pytest.approx(
        broken[7] - max(broken[:7] + broken[8:]), abs=1e-9
    )
    assert stats["scores"]["single_verified_gap_below_discount"] == 1
    assert stats["problems"]["gap_below_unverified_discount"] == 1


# ---------------------------------------------------------------------------
# 6. frames_per_decision vs decision_frames
# ---------------------------------------------------------------------------


def test_frames_per_decision_4_vs_decision_frames_2_is_detected_and_explained() -> None:
    stats = ta.audit_label_rows(_chain(_row(), _row(), _row()), shard=SHARD)
    frames = stats["frames"]

    # the two fields are unequal (4 != 2) and the audit records that …
    assert frames["pairs"] == {"4/2": 3}
    assert frames["naive_equality"] == {"equal": 0, "unequal": 3}
    # … but the product relation frames_per_decision == replan x decision_frames
    # holds, so 4 vs 2 is *not* a data defect.
    assert frames["derived_replan_factor"] == {"2": 3}
    assert frames["expected_replan_decisions"] == 2
    assert frames["expected_frames_per_decision"] == 4
    assert frames["relation_holds"] == 3
    assert frames["relation_violated"] == 0
    assert "frames_relation_violated" not in stats["problems"]

    # a genuinely inconsistent pair is flagged
    bad = _row(frames_per_decision=4, decision_frames=3)
    stats_bad = ta.audit_label_rows(
        _chain(bad), shard=SHARD
    )
    assert stats_bad["frames"]["relation_violated"] == 1
    assert stats_bad["frames"]["derived_replan_factor"] == {"non_integer": 1}
    assert stats_bad["problems"]["frames_relation_violated"] == 1


def test_frames_stride_and_label_frames_are_checked() -> None:
    stride_broken = [
        _row(decision=0, decision_frame=0, frame=0),
        _row(decision=1, decision_frame=2, frame=2),  # declared cadence is 4
    ]
    stats = ta.audit_label_rows(stride_broken, shard=SHARD)
    assert stats["frames"]["decision_frame_stride"] == {
        "checked": 1,
        "mismatch": 1,
        "non_monotonic": 0,
        "deltas": {"2": 1},
    }
    assert stats["frames"]["decision_id_stride"] == {"checked": 1, "mismatch": 0}
    assert stats["problems"]["decision_frame_stride_mismatch"] == 1

    row = _row()
    row["obs"] = {"label_frames": [0, 1, 2, 3]}  # 4 frames, decision_frames says 2
    stats2 = ta.audit_label_rows([row], shard=SHARD)
    assert stats2["frames"]["label_frames_length_checked"] == 1
    assert stats2["frames"]["label_frames_length_mismatch"] == 1
    assert stats2["problems"]["label_frames_length_mismatch"] == 1


def test_verified_count_mask_disagreement_is_a_problem() -> None:
    stats = ta.audit_label_rows(_chain(_row(verified_count=2)), shard=SHARD)
    assert stats["verified_count"]["mismatch_with_mask"] == 1
    assert stats["problems"]["verified_count_mismatch"] == 1


# ---------------------------------------------------------------------------
# 7. shard / corpus streaming and metadata
# ---------------------------------------------------------------------------


def test_audit_shard_caps_rows_and_reports_the_cap(tmp_path: Path) -> None:
    rows = _chain(_row(), _row(), _row())
    shard = _write_shard(
        tmp_path,
        SHARD,
        rows,
        meta={"complete": True, "labels": {"rows": 3}, "stage": 0, "difficulty": 1,
              "mode": "fast", "seed": 1},
    )
    info = ta.audit_shard(shard, max_rows=2)
    assert info["rows"] == 2
    assert info["sample"] == {
        "max_rows": 2,
        "rows_read": 2,
        "capped": True,
        "has_more_rows": True,
    }
    assert info["rows_match_declared"] is None
    assert info["meta"]["complete"] is True
    assert info["meta"]["declared_rows"] == 3
    assert info["stage"] == {"0": 2}
    assert len(info["labels_sha256"]) == 64

    full = ta.audit_shard(shard)
    assert full["rows"] == 3
    assert full["sample"]["capped"] is False
    assert full["sample"]["has_more_rows"] is False
    assert full["rows_match_declared"] is True


def test_audit_shard_flags_missing_labels_and_incomplete_meta(tmp_path: Path) -> None:
    empty = tmp_path / "d1-s0d1-n0-seed1-shard"
    empty.mkdir()
    with pytest.raises(ta.TeacherAuditError, match="no labels.jsonl"):
        ta.audit_shard(empty)

    shard = _write_shard(
        tmp_path, SHARD, _chain(_row()), meta={"complete": False, "labels": {"rows": 1}}
    )
    info = ta.audit_shard(shard)
    assert info["problems"]["shard_incomplete"] == 1


def test_audit_corpus_aggregates_per_stage(tmp_path: Path) -> None:
    stage0 = _write_shard(tmp_path, "d1-s0d1-n4-seed1-shard", _chain(_row(), _row()))
    stage1 = _write_shard(
        tmp_path,
        "d1-s1d1-n4-seed10-shard",
        _chain(_row(stage=1, chosen_plan=_plan(verified=True, death_frame=21))),
    )
    corpus = ta.audit_corpus([stage0, stage1], per_shard=5000)

    assert corpus["rows"] == 3
    assert corpus["per_stage"]["0"]["rows"] == 2
    assert corpus["per_stage"]["1"]["rows"] == 1
    assert corpus["per_stage"]["0"]["verified_decisions"] == 2
    assert corpus["per_stage"]["1"]["chosen_plan_death_frame_nonnull"] == 1
    assert corpus["chosen_plan"]["death_frame_nonnull"] == 1
    assert len(corpus["shards"]) == 2
    assert corpus["shards"][0]["label_stream_sha256"] != corpus["shards"][1]["label_stream_sha256"]


def test_audit_corpus_detects_identical_label_streams(tmp_path: Path) -> None:
    rows = _chain(_row(), _row(), _row())
    # different provenance (hash/shards), identical label content
    copy_a = [dict(row, hash_pre="a" * 16, hash_post="b" * 16) for row in rows]
    copy_b = [dict(row, hash_pre="c" * 16, hash_post="d" * 16) for row in rows]
    for row in copy_b:
        row["obs"] = dict(row["obs"], shard="d1-s0d1-n4-seed10-shard")
    shard_a = _write_shard(tmp_path, "d1-s0d1-n4-seed1-shard", copy_a)
    shard_b = _write_shard(tmp_path, "d1-s0d1-n4-seed10-shard", copy_b)

    corpus = ta.audit_corpus([shard_a, shard_b])
    block = corpus["label_stream_diversity"]["0"]
    assert block["distinct_label_streams"] == 1
    assert block["duplicate_stream_groups"] == [["d1-s0d1-n4-seed1-shard",
                                                "d1-s0d1-n4-seed10-shard"]]
    pair = block["pairs"][0]
    assert pair["identical_sampled_window"] is True
    assert pair["identical_prefix_rows"] == pair["compared_rows"] == 3

    # one changed label is enough to break the identical prefix
    divergent = [dict(row) for row in copy_b]
    divergent[1] = dict(divergent[1], margin=15.5)
    shard_c = _write_shard(tmp_path, "d1-s0d1-n4-seed11-shard", divergent)
    corpus2 = ta.audit_corpus([shard_a, shard_c])
    block2 = corpus2["label_stream_diversity"]["0"]
    assert block2["distinct_label_streams"] == 2
    assert block2["pairs"][0]["identical_prefix_rows"] == 1
    assert block2["pairs"][0]["identical_sampled_window"] is False


def test_bomb_without_player_hit_is_counted_and_turned_into_a_finding(
    tmp_path: Path,
) -> None:
    """bomb=1 without the PLAYER_HIT bit can only be decide.py rule 1."""
    rows = _chain(
        _row(bomb=1, frame_event_flags=0),
        _row(bomb=1, frame_event_flags=0x4000),          # still no 0x2 bit
        _row(bomb=1, frame_event_flags=0x4002),          # death bomb: PLAYER_HIT set
        _row(bomb=1, frame_event_flags=None),            # EVENTS unavailable
        _row(bomb=0, frame_event_flags=0),
    )
    stats = ta.audit_label_rows(rows, shard=SHARD)
    bomb = stats["bomb"]
    assert bomb["1"] == 4
    assert bomb["without_player_hit"] == 3
    assert bomb["with_player_hit"] == 1
    assert bomb["frame_event_flags_unavailable"] == 1
    assert bomb["player_hit_flag"] == ta.PLAYER_HIT_FLAG == 0x2
    assert bomb["bomb_rows_with_verified_mask_any"] == 4
    assert bomb["bomb_rows_chosen_plan_death_frame_nonnull"] == 0
    assert bomb["frame_event_flags"] == {"0": 1, "16384": 1, "16386": 1, "null": 1}
    shard = _write_shard(tmp_path, SHARD, rows)
    corpus = ta.audit_corpus([shard])
    findings = ta.build_findings(corpus, ta.code_semantics_report())
    bomb_finding = next(
        item for item in findings
        if item["id"] == "bomb_without_player_hit_proves_engine_death_of_a_verified_plan"
    )
    assert bomb_finding["severity"] == "blocking"
    assert bomb_finding["evidence"]["bomb_without_player_hit"] == 3
    assert bomb_finding["evidence"]["code_evidence"][0]["file"] == ta.DECIDE_PATH
    assert "all_verified_die" in bomb_finding["statement"]


def test_row_stage_disagreement_is_recorded(tmp_path: Path) -> None:
    # rows say stage 0 but the shard is stage 6: the real D1 situation
    shard = _write_shard(
        tmp_path,
        "d1-s6d1-n4-seed10-shard",
        _chain(_row(stage=0, difficulty=0), _row(stage=0, difficulty=0)),
        meta={"complete": True, "labels": {"rows": 2}, "stage": 6, "difficulty": 1},
    )
    info = ta.audit_shard(shard)
    assert info["shard_stage"] == 6
    assert info["stage"] == {"0": 2}
    assert info["row_stage_agrees_with_shard"] is False
    assert info["row_difficulty_agrees_with_shard"] is False
    assert info["problems"]["row_stage_disagrees_with_shard"] == 1
    assert info["problems"]["row_difficulty_disagrees_with_shard"] == 1

    corpus = ta.audit_corpus([shard])
    assert list(corpus["per_stage"]) == ["6"]
    findings = ta.build_findings(corpus, ta.code_semantics_report())
    assert "row_stage_and_difficulty_are_constant" in {item["id"] for item in findings}


# ---------------------------------------------------------------------------
# 8. static code semantics (read-only)
# ---------------------------------------------------------------------------

def test_code_semantics_report_holds_and_is_read_only() -> None:
    decide = Path(ta.REPO_ROOT) / ta.DECIDE_PATH
    before = hashlib.sha256(decide.read_bytes()).hexdigest()
    report = ta.code_semantics_report()
    after = hashlib.sha256(decide.read_bytes()).hexdigest()

    assert before == after, "the audit must not modify the teacher source"
    assert report["schema"] == ta.CODE_SEMANTICS_SCHEMA
    assert report["ok"] is True
    assert report["verified_mask_true_for_all_verified_plans"] is True
    assert report["row_carries_engine_verdict"] is False
    assert set(report["dropped_verified_fields"]) >= {
        "died",
        "frames_advanced",
        "trajectory_matches",
    }
    assert report["claims"] and all(claim["holds"] for claim in report["claims"])
    assert all(constant["holds"] for constant in report["constants"])

    for claim in report["claims"]:
        assert claim["lines"] is not None, claim["id"]
        assert claim["lines"][0] <= claim["lines"][1]
        assert len(claim["evidence"]) == claim["lines"][1] - claim["lines"][0] + 1
        assert all(item["line"] >= 1 for item in claim["evidence"])

    mask_claim = report["claims"][0]
    assert mask_claim["file"] == ta.DECIDE_PATH
    assert any("verified_mask[cand] = True" in item["text"] for item in mask_claim["evidence"])
    # the file has no verified_mask[...] = False anywhere
    source = decide.read_text(encoding="utf-8")
    assert "verified_mask[cand] = False" not in source
    assert "'died'" not in source.split("verified_mask[cand] = True")[0].split("for verified_plan")[-1]


# ---------------------------------------------------------------------------
# 9. CLI
# ---------------------------------------------------------------------------


def test_cli_writes_evidence_and_enforces_min_shards(tmp_path: Path) -> None:
    shard = _write_shard(
        tmp_path / "shards",
        SHARD,
        _chain(_row(), _row(chosen_plan=_plan(verified=True, death_frame=17))),
        meta={"complete": True, "labels": {"rows": 2}, "stage": 0, "mode": "fast"},
    )
    out = tmp_path / "evidence" / "audit.json"
    code = ta.main(
        [
            "--d1-shards",
            str(shard),
            "--per-shard",
            "1",
            "--out",
            str(out),
            "--min-shards",
            "1",
        ]
    )
    assert code == ta.EXIT_OK
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["schema"] == ta.AUDIT_SCHEMA
    assert payload["generated_at"]
    assert payload["rows"] == 1
    assert payload["d1_shards"]["selected"] == [SHARD]
    assert payload["d1_shards"]["per_shard_max_rows"] == 1
    assert payload["missing_fields"]["probe_fields"]["died"]["status"] == "absent"
    assert payload["findings"]
    ids = {finding["id"] for finding in payload["findings"]}
    assert {
        "verified_mask_true_is_not_survived",
        "d1_rows_cannot_recheck_survival",
        "chosen_plan_death_frame_is_model_prediction",
    } <= ids
    assert payload["not_claimed"]
    assert any("G410-1" in item for item in payload["not_claimed"])
    assert any("Not a capability conclusion" in item for item in payload["not_claimed"])
    assert payload["code_semantics"]["ok"] is True
    assert payload["tool"]["command"][:3] == ["python", "-m", "touhou_rl.v410.teacher_audit"]

    too_few = tmp_path / "evidence" / "short.json"
    code = ta.main(["--d1-shards", str(shard), "--out", str(too_few), "--min-shards", "10"])
    assert code == ta.EXIT_AUDIT_FAILED
    assert not too_few.exists()


def test_cli_fails_closed_on_a_bad_shard(tmp_path: Path) -> None:
    shard = _write_shard(
        tmp_path, SHARD, [], raw_lines=[json.dumps(_row()), "not json"]
    )
    code = ta.main(["--d1-shards", str(shard), "--min-shards", "1"])
    assert code == ta.EXIT_AUDIT_FAILED


def test_cli_expands_a_root_deterministically(tmp_path: Path) -> None:
    root = tmp_path / "shards"
    names = [
        "d1-s0d1-n4-seed10-shard",
        "d1-s0d1-n4-seed1-shard",
        "d1-s0d1-n4-seed2-shard",
        "d1-s1d1-n4-seed10-shard",
        "d1-s1d1-n4-seed11-shard",
    ]
    for index, name in enumerate(names):
        stage = 0 if "-s0" in name else 1
        _write_shard(root, name, _chain(_row(stage=stage, decision=index)))
    selected = ta.resolve_shard_dirs([root], stages=(0, 1), per_stage=2)
    assert [path.name for path in selected] == [
        "d1-s0d1-n4-seed1-shard",
        "d1-s0d1-n4-seed10-shard",
        "d1-s1d1-n4-seed10-shard",
        "d1-s1d1-n4-seed11-shard",
    ]
    with pytest.raises(ta.TeacherAuditError, match="no shards for stage"):
        ta.resolve_shard_dirs([root], stages=(0, 1, 6), per_stage=1)
    explicit = ta.resolve_shard_dirs([root / names[0]], stages=(0, 1), per_stage=2)
    assert [path.name for path in explicit] == [names[0]]


def test_rows_are_streamed_not_retained() -> None:
    seen: list[int] = []

    def rows():
        for index in range(3):
            seen.append(index)
            yield _row(decision=index, decision_frame=index * 4, frame=index * 4)

    stats = ta.audit_label_rows(rows(), shard=SHARD)
    assert stats["rows"] == 3
    assert seen == [0, 1, 2]
    assert "_rows" not in stats
