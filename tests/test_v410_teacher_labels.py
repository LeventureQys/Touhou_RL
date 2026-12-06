"""WP02.3 teacher-label contract tests.

Every row here is synthesised from the *real* v4.1.0 teacher JSONL shape
(``kind="decision"`` with ``geo_score`` / ``verified_mask`` / ``verified`` /
``chosen_plan`` / ``timing_ms``), so the converter is exercised on the same
fields the real file carries.  No game, no engine, no training, no collection,
and no writes outside ``tmp_path``.

The tests pin the three things WP02.3 exists for:

* the engine verdict (``died`` / ``frames_advanced`` / ``trajectory_matches`` /
  ``death_frame``) survives the conversion instead of being dropped;
* ``verified_mask`` is tagged as "verification ran", and an unverified candidate
  is ``unknown`` — never ``dead``;
* survival is fail-closed: only ``died=False`` + ``trajectory_matches=True`` +
  enough ``frames_advanced`` becomes ``verified_alive``.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Callable

import pytest

from touhou_rl.v410 import teacher_labels as tl

#: Frames one decision slot advances in the real run (report: 4 committed
#: frames over 2 decision slots).
FPS = 2
DURATION = 2
#: ``duration * frames_per_decision`` — the frames a plan must survive.
REQUIRED = DURATION * FPS


# ---------------------------------------------------------------------------
# synthetic rows in the real teacher JSONL shape
# ---------------------------------------------------------------------------


def _scores(top: int = 7, top_value: float = 117.125, base: float = 111.791667) -> list[float]:
    """18 finite scores with ``top`` set apart, like a verify_k=1 fast decision."""
    values = [base + 0.001 * index for index in range(tl.N_CAND)]
    values[top] = top_value
    return values


def _mask(*indices: int) -> list[bool]:
    mask = [False] * tl.N_CAND
    for index in indices:
        mask[index] = True
    return mask


def _plan(**overrides: Any) -> dict[str, Any]:
    """One ``verified`` element, in the shape ``VerifiedPlan.as_dict`` writes."""
    payload: dict[str, Any] = {
        "first_action": 7,
        "duration": DURATION,
        "died": False,
        "death_frame": None,
        "margin": 16.0,
        "frames_advanced": 32,
        "max_position_error": 4.0,
        "trajectory_matches": True,
        "events": [],
        "end_xy": [168.0, 384.0],
    }
    payload.update(overrides)
    return payload


def _chosen(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "first_action": 7,
        "duration": 2,
        "slots": [7, 7, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        "margin": 16.0,
        "death_frame": None,
        "end_xy": [168.0, 384.0],
        "score": 117.125,
        "verified": True,
        "geo_score": 117.125,
    }
    payload.update(overrides)
    return payload


def _row(**overrides: Any) -> dict[str, Any]:
    row: dict[str, Any] = {
        "kind": "decision",
        "decision": 0,
        "frame": 4,
        "state": {"frame": 4, "lives": 2.0, "bombs": 3.0, "px": 180.0, "py": 384.0},
        "geo_score": _scores(),
        "verified_mask": _mask(7),
        "verified": [_plan()],
        "chosen_plan": _chosen(),
        "margin": 16.0,
        "bomb": 0,
        "bomb_death_available": True,
        "frame_event_flags": 5120,
        "timing_ms": {"record": 15.766, "search": 6.706, "verify": 5.056},
        "events": ["survive", "death_bomb_no_player_hit"],
        "consistency": {"plans_verified": 1, "trajectory_mismatch": 0},
    }
    row.update(overrides)
    return row


def _report(**overrides: Any) -> dict[str, Any]:
    """The ``kind="report"`` first line, with the fields the converter reads."""
    payload: dict[str, Any] = {
        "kind": "report",
        "status": "ok",
        "mode": "fast",
        "stage": 0,
        "seed": 1000,
        "decisions": 1,
        "decisions_per_decision_frames": 2,
        "committed_frames_per_decision": 4,
        "deaths_observed": 0,
        "config": {"horizon": 32, "beam": 24, "verify_k": 1, "durations": [1, 2]},
    }
    payload.update(overrides)
    return payload


def _convert(row: dict[str, Any] | None = None) -> dict[str, Any]:
    label = tl.convert_teacher_row(row if row is not None else _row(), frames_per_decision=FPS)
    assert label is not None
    return label


def _write_jsonl(path: Path, *rows: dict[str, Any] | str) -> Path:
    lines: list[str] = []
    for row in rows:
        lines.append(row if isinstance(row, str) else json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# survival: alive / dead / unknown
# ---------------------------------------------------------------------------


def test_verified_alive_needs_trajectory_match_and_enough_frames() -> None:
    label = _convert()
    assert label["survival_status"] == ["verified_alive"]
    plan = label["verified"][0]
    assert plan["survival_status"] == "verified_alive"
    assert plan["required_frames"] == REQUIRED
    assert plan["frames_advanced"] == 32
    assert label["survival_counts"] == {
        "verified_alive": 1,
        "verified_dead": 0,
        "unknown": 0,
    }


def test_verified_dead_keeps_death_frame_and_verdict() -> None:
    row = _row(verified=[_plan(died=True, death_frame=13, frames_advanced=13)])
    label = _convert(row)
    assert label["survival_status"] == ["verified_dead"]
    plan = label["verified"][0]
    assert plan["died"] is True
    assert plan["death_frame"] == 13
    assert plan["survival_reason"] == "died_true"
    assert label["survival_counts"] == {
        "verified_alive": 0,
        "verified_dead": 1,
        "unknown": 0,
    }


def test_died_false_with_trajectory_mismatch_is_unknown_not_alive() -> None:
    label = _convert(_row(verified=[_plan(trajectory_matches=False)]))
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "trajectory_matches_false"
    assert label["survival_counts"]["verified_alive"] == 0


def test_missing_trajectory_matches_is_unknown_not_alive() -> None:
    plan = _plan()
    plan.pop("trajectory_matches")
    label = _convert(_row(verified=[plan]))
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "trajectory_matches_missing"


def test_missing_frames_advanced_is_unknown_not_alive() -> None:
    label = _convert(_row(verified=[_plan(frames_advanced=None)]))
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "frames_advanced_missing"
    assert label["verified"][0]["required_frames"] == REQUIRED


def test_frames_advanced_below_required_is_unknown() -> None:
    label = _convert(_row(verified=[_plan(frames_advanced=REQUIRED - 1)]))
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "frames_advanced_below_required"


def test_frames_advanced_at_required_is_alive() -> None:
    """The threshold is inclusive: exactly the committed frames is enough."""
    label = _convert(_row(verified=[_plan(frames_advanced=REQUIRED)]))
    assert label["survival_status"] == ["verified_alive"]


def test_missing_frames_per_decision_blocks_alive() -> None:
    label = tl.convert_teacher_row(_row())
    assert label is not None
    assert label["frames_per_decision"] is None
    assert label["frames_per_decision_source"] == "not_found"
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "frames_per_decision_missing"
    assert label["verified"][0]["required_frames"] is None


def test_frames_per_decision_comes_from_the_row_when_not_passed() -> None:
    label = tl.convert_teacher_row(_row(frames_per_decision=4))
    assert label is not None
    assert label["frames_per_decision"] == 4
    assert label["frames_per_decision_source"] == "row.frames_per_decision"
    assert label["verified"][0]["required_frames"] == DURATION * 4
    # 32 frames advanced still clears the bigger budget.
    assert label["survival_status"] == ["verified_alive"]


def test_argument_overrides_row_frames_per_decision() -> None:
    label = _convert(_row(frames_per_decision=64))
    assert label["frames_per_decision"] == FPS
    assert label["frames_per_decision_source"] == "argument"
    assert label["verified"][0]["required_frames"] == REQUIRED


def test_missing_duration_blocks_alive() -> None:
    plan = _plan()
    plan.pop("duration")
    label = _convert(_row(verified=[plan]))
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "duration_missing"


def test_every_status_is_in_the_declared_contract() -> None:
    label = _convert()
    for status in label["survival_status"]:
        assert status in tl.SURVIVAL_STATUSES
    for status in label["query_status"]:
        assert status in tl.QUERY_STATUSES


# ---------------------------------------------------------------------------
# query status and mask semantics
# ---------------------------------------------------------------------------


def test_unverified_candidates_are_unknown_never_dead() -> None:
    label = _convert()
    query = label["query_status"]
    assert len(query) == tl.N_CAND
    assert query[7] == "verified"
    assert query.count("verified") == 1
    assert query.count("unknown") == tl.N_CAND - 1
    assert "dead" not in set(query)
    assert set(query) <= set(tl.QUERY_STATUSES)


def test_mask_is_kept_but_tagged_as_verification_not_survival() -> None:
    label = _convert()
    assert label["verified_mask"] == _mask(7)
    assert label["verified_mask_means"] == "verification_ran_not_survival"
    assert label["verified_mask_means"] != "survived"
    assert label["verified_mask_matches_verified_actions"] is True


def test_mask_that_disagrees_with_verified_plans_is_flagged() -> None:
    label = _convert(_row(verified_mask=_mask(7, 8)))
    assert label["query_status"][8] == "unknown"
    assert label["verified_mask_matches_verified_actions"] is False


def test_no_verified_plan_means_all_unknown_and_no_survival_claim() -> None:
    label = _convert(_row(verified=[], verified_mask=_mask()))
    assert label["plan_count"] == 0
    assert label["survival_status"] == []
    assert label["query_status"] == ["unknown"] * tl.N_CAND
    assert label["survival_counts"] == {
        "verified_alive": 0,
        "verified_dead": 0,
        "unknown": 0,
    }
    assert label["verified_mask_matches_verified_actions"] is True


# ---------------------------------------------------------------------------
# the D1 defect: verified plans must not lose their fields or be merged
# ---------------------------------------------------------------------------


def test_verified_plan_keeps_every_engine_verdict_field() -> None:
    label = _convert()
    plan = label["verified"][0]
    for key in (
        "died",
        "death_frame",
        "frames_advanced",
        "trajectory_matches",
        "max_position_error",
        "margin",
        "events",
        "end_xy",
        "duration",
        "first_action",
    ):
        assert key in plan, f"the label dropped {key!r}, which D1 threw away"
    assert plan["max_position_error"] == 4.0
    assert plan["end_xy"] == [168.0, 384.0]
    assert plan["events"] == []


def test_two_verified_plans_with_the_same_action_stay_two_plans() -> None:
    row = _row(
        verified=[
            _plan(first_action=7),
            _plan(first_action=7, died=True, death_frame=6, frames_advanced=6),
        ],
        verified_mask=_mask(7),
    )
    label = _convert(row)
    plans = label["verified"]
    assert len(plans) == 2
    assert [plan["plan_index"] for plan in plans] == [0, 1]
    assert [plan["survival_status"] for plan in plans] == ["verified_alive", "verified_dead"]
    assert label["survival_status"] == ["verified_alive", "verified_dead"]
    assert label["plan_count"] == 2
    # The same action must not be collapsed into "this action is safe".
    assert label["query_status"][7] == "verified"
    assert label["survival_counts"] == {
        "verified_alive": 1,
        "verified_dead": 1,
        "unknown": 0,
    }


def test_verified_plans_keep_their_distinct_actions() -> None:
    row = _row(
        verified=[_plan(first_action=3), _plan(first_action=11, died=True, death_frame=4)],
        verified_mask=_mask(3, 11),
    )
    label = _convert(row)
    assert [label["query_status"][action] for action in (3, 11)] == ["verified", "verified"]
    assert label["query_status"][5] == "unknown"
    assert label["verified_mask_matches_verified_actions"] is True


# ---------------------------------------------------------------------------
# scores, horizon, passthrough fields
# ---------------------------------------------------------------------------


def test_raw_geo_score_is_the_row_array_verbatim() -> None:
    label = _convert()
    assert label["raw_geo_score"] == pytest.approx(_scores())
    assert len(label["raw_geo_score"]) == tl.N_CAND
    assert label["post_verify_scores"] is None


def test_post_verify_scores_are_recorded_only_when_the_row_states_the_discount() -> None:
    row = _row(unverified_discount=5.0)
    label = _convert(row)
    post = label["post_verify_scores"]
    assert post is not None
    assert post["unverified_discount"] == 5.0
    assert post["source"] == "row.unverified_discount"
    assert post["verified_actions"] == [7]
    assert 7 not in post["unverified_actions"]
    # adding the discount back only moves the unverified candidates
    assert post["implied_raw_geo_score"][7] == pytest.approx(label["raw_geo_score"][7])
    assert post["implied_raw_geo_score"][0] == pytest.approx(label["raw_geo_score"][0] + 5.0)


def test_post_verify_scores_read_a_nested_weights_block() -> None:
    label = _convert(_row(config={"weights": {"unverified_discount": 5.0}}))
    post = label["post_verify_scores"]
    assert post is not None
    assert post["source"] == "row.config.weights.unverified_discount"


def test_horizon_missing_is_recorded_not_guessed() -> None:
    label = _convert()
    assert label["source_horizon"] is None
    assert label["horizon_missing"] is True
    assert label["source_horizon_key"] is None


def test_horizon_present_is_kept() -> None:
    label = _convert(_row(verification_horizon=32))
    assert label["source_horizon"] == 32
    assert label["horizon_missing"] is False
    assert label["source_horizon_key"] == "verification_horizon"


def test_row_fields_are_passed_through() -> None:
    label = _convert()
    assert label["schema"] == tl.LABEL_SCHEMA
    assert label["kind"] == "label"
    assert label["decision"] == 0
    assert label["frame"] == 4
    assert label["margin"] == 16.0
    assert label["bomb"] == 0
    assert label["frame_event_flags"] == 5120
    assert label["chosen_plan"]["first_action"] == 7
    assert label["timing_ms"]["verify"] == 5.056
    assert label["events"] == ["survive", "death_bomb_no_player_hit"]


# ---------------------------------------------------------------------------
# fail-closed shapes
# ---------------------------------------------------------------------------


def _first_plan(row: dict[str, Any]) -> dict[str, Any]:
    return row["verified"][0]


def _scores_short(row: dict[str, Any]) -> None:
    row["geo_score"] = row["geo_score"][:-1]


def _scores_text(row: dict[str, Any]) -> None:
    row["geo_score"][3] = "x"


def _mask_short(row: dict[str, Any]) -> None:
    row["verified_mask"] = row["verified_mask"][:-1]


def _mask_int(row: dict[str, Any]) -> None:
    row["verified_mask"][2] = 1


def _action_high(row: dict[str, Any]) -> None:
    _first_plan(row)["first_action"] = tl.N_CAND


def _action_negative(row: dict[str, Any]) -> None:
    _first_plan(row)["first_action"] = -1


def _action_bool(row: dict[str, Any]) -> None:
    _first_plan(row)["first_action"] = True


def _died_int(row: dict[str, Any]) -> None:
    _first_plan(row)["died"] = 0


def _died_missing(row: dict[str, Any]) -> None:
    _first_plan(row).pop("died")


def _frames_bool(row: dict[str, Any]) -> None:
    _first_plan(row)["frames_advanced"] = True


def _frames_text(row: dict[str, Any]) -> None:
    _first_plan(row)["frames_advanced"] = "32"


def _verified_not_list(row: dict[str, Any]) -> None:
    row["verified"] = {"0": _plan()}


def _verified_entry_not_object(row: dict[str, Any]) -> None:
    row["verified"] = [_plan(), 7]


def _kind_missing(row: dict[str, Any]) -> None:
    row.pop("kind")


def _kind_unknown(row: dict[str, Any]) -> None:
    row["kind"] = "telemetry"


def _decision_text(row: dict[str, Any]) -> None:
    row["decision"] = "0"


def _bomb_bool(row: dict[str, Any]) -> None:
    row["bomb"] = True


@pytest.mark.parametrize(
    "mutate",
    [
        _scores_short,
        _scores_text,
        _mask_short,
        _mask_int,
        _action_high,
        _action_negative,
        _action_bool,
        _died_int,
        _died_missing,
        _frames_bool,
        _frames_text,
        _verified_not_list,
        _verified_entry_not_object,
        _kind_missing,
        _kind_unknown,
        _decision_text,
        _bomb_bool,
    ],
    ids=lambda mutate: mutate.__name__,
)
def test_bad_rows_raise_teacher_label_error(
    mutate: Callable[[dict[str, Any]], None]
) -> None:
    row = _row()
    mutate(row)
    with pytest.raises(tl.TeacherLabelError):
        tl.convert_teacher_row(row, frames_per_decision=FPS)


def test_non_mapping_row_raises() -> None:
    with pytest.raises(tl.TeacherLabelError):
        tl.convert_teacher_row(["not", "a", "row"])  # type: ignore[arg-type]


def test_report_row_returns_none() -> None:
    assert tl.convert_teacher_row(_report()) is None


# ---------------------------------------------------------------------------
# stream_convert
# ---------------------------------------------------------------------------


def test_stream_convert_counts_match_written_lines(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=3),
        _row(decision=0, verified=[_plan()]),
        _row(decision=1, verified=[_plan(died=True, death_frame=9)]),
        _row(decision=2, verified=[_plan(trajectory_matches=False)]),
    )
    out = tmp_path / "labels.jsonl"
    counts = tl.stream_convert(source, out)

    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == counts["decisions"] == counts["written"] == 3
    assert counts["report_rows"] == 1
    assert counts["skipped"] == 0
    assert (counts["alive"], counts["dead"], counts["unknown"]) == (1, 1, 1)
    assert counts["verified_plans_total"] == 3
    assert counts["horizon_missing"] == 3
    assert counts["query_verified"] == 3
    assert counts["query_unknown"] == 3 * (tl.N_CAND - 1)
    assert counts["frames_per_decision_values"] == [FPS]
    assert counts["frames_per_decision_source"].startswith("report.")
    labels = [json.loads(line) for line in lines]
    assert [label["decision"] for label in labels] == [0, 1, 2]
    assert all(label["kind"] == "label" for label in labels)
    assert all(label["schema"] == tl.LABEL_SCHEMA for label in labels)
    assert [label["survival_status"][0] for label in labels] == [
        "verified_alive",
        "verified_dead",
        "unknown",
    ]


def test_stream_convert_skips_report_blank_bad_json_and_bad_rows(tmp_path: Path) -> None:
    bad_mask = _row(decision=3)
    bad_mask["verified_mask"] = bad_mask["verified_mask"][:-1]
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=3),
        _row(decision=0),
        "",  # blank line
        '{"kind": "decision", "decision": 9',  # truncated JSON
        json.dumps(bad_mask),  # 17-entry mask
        _row(decision=1, verified=[_plan(died=True, death_frame=3)]),
    )
    out = tmp_path / "labels.jsonl"
    counts = tl.stream_convert(source, out)

    assert counts["decisions"] == 2
    assert counts["written"] == 2
    assert counts["report_rows"] == 1
    assert counts["skipped"] == 3
    assert counts["error_count"] == 3
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    recorded = {error["line"] for error in counts["errors"]}
    assert recorded == {3, 4, 5}
    assert all(error["error"] for error in counts["errors"])


def test_report_row_is_never_written_as_a_label(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _report(), _row())
    out = tmp_path / "labels.jsonl"
    counts = tl.stream_convert(source, out)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert counts["report_rows"] == 1
    assert json.loads(lines[0])["kind"] == "label"


def test_stream_convert_limit_stops_after_n_labels(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=4),
        _row(decision=0),
        _row(decision=1),
        _row(decision=2),
    )
    out = tmp_path / "labels.jsonl"
    counts = tl.stream_convert(source, out, limit=1)
    assert counts["decisions"] == counts["written"] == 1
    assert len(out.read_text(encoding="utf-8").splitlines()) == 1
    assert counts["report_rows"] == 1


def test_stream_convert_without_out_path_only_counts(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _report(decisions=2), _row(), _row())
    counts = tl.stream_convert(source)
    assert counts["decisions"] == 2
    assert counts["written"] == 0
    assert sorted(path.name for path in tmp_path.iterdir()) == ["teacher.jsonl"]


def test_stream_convert_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(tl.TeacherLabelError):
        tl.stream_convert(tmp_path / "nope.jsonl")


def test_stream_convert_without_report_marks_unknown(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _row())
    counts = tl.stream_convert(source)
    assert counts["report_rows"] == 0
    assert counts["decisions"] == 1
    assert counts["alive"] == 0
    assert counts["unknown"] == 1
    assert counts["frames_per_decision_values"] == []
    assert counts["frames_per_decision_source"] == "not_found"


# ---------------------------------------------------------------------------
# summarize
# ---------------------------------------------------------------------------


def _summary_inputs(tmp_path: Path) -> tuple[Path, list[dict[str, Any]]]:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=3),
        _row(decision=0, verified=[_plan(first_action=0)], verified_mask=_mask(0)),
        _row(
            decision=1,
            verified=[
                _plan(first_action=3, died=True, death_frame=2),
                _plan(first_action=3, trajectory_matches=False),
            ],
            verified_mask=_mask(3),
        ),
        _row(decision=2, verified=[], verified_mask=_mask()),
    )
    labels = [
        tl.convert_teacher_row(row, frames_per_decision=FPS)
        for row in (
            json.loads(line)
            for line in source.read_text(encoding="utf-8").splitlines()
        )
        if row["kind"] == "decision"
    ]
    return source, [label for label in labels if label is not None]


def test_summarize_from_rows_matches_summarize_from_counts(tmp_path: Path) -> None:
    source, labels = _summary_inputs(tmp_path)
    from_rows = tl.summarize(labels)
    from_counts = tl.summarize(tl.stream_convert(source))
    for key in (
        "decisions",
        "skipped",
        "verified_plans_total",
        "query",
        "survival",
        "horizon_missing",
        "per_first_action",
        "mask_mismatch_decisions",
        "decisions_without_verified_plans",
    ):
        assert from_rows[key] == from_counts[key], f"{key} differs between rows and counts"


def test_summarize_counts_query_coverage_and_survival(tmp_path: Path) -> None:
    source, _labels = _summary_inputs(tmp_path)
    summary = tl.summarize(tl.stream_convert(source))
    assert summary["decisions"] == 3
    assert summary["query"]["entries"] == 3 * tl.N_CAND
    # decision 0 has action 0, decision 1 has action 3 (two plans, one action),
    # decision 2 has nothing verified — so 2 of the 54 candidate slots are verified.
    assert summary["query"]["verified"] == 2
    assert summary["query"]["unknown"] == 3 * tl.N_CAND - 2
    assert summary["query"]["verified_fraction"] == pytest.approx(2 / (3 * tl.N_CAND))
    assert summary["survival"]["total"] == 3
    assert summary["survival"]["verified_alive"] == 1
    assert summary["survival"]["verified_dead"] == 1
    assert summary["survival"]["unknown"] == 1
    assert summary["plan_signals"]["died_true"] == 1
    assert summary["plan_signals"]["died_false"] == 2
    assert summary["plan_signals"]["trajectory_matches_true"] == 2
    assert summary["plan_signals"]["trajectory_matches_false"] == 1
    assert summary["plan_signals"]["trajectory_matches_missing"] == 0
    assert summary["horizon_missing"]["decisions"] == 3
    assert summary["horizon_missing"]["fraction"] == 1.0
    assert summary["decisions_without_verified_plans"] == 1
    assert summary["mask_mismatch_decisions"] == 0
    assert len(summary["per_first_action"]) == tl.N_CAND
    by_action = {item["action"]: item for item in summary["per_first_action"]}
    assert by_action[0]["verified_plans"] == 1
    assert by_action[0]["verified_alive"] == 1
    assert by_action[3]["verified_plans"] == 2
    assert by_action[3]["verified_dead"] == 1
    assert by_action[3]["unknown"] == 1


def test_summarize_counts_is_json_ready(tmp_path: Path) -> None:
    source, _labels = _summary_inputs(tmp_path)
    payload = tl.summarize(tl.stream_convert(source))
    text = json.dumps(payload, ensure_ascii=False)
    assert json.loads(text)["schema"] == tl.SUMMARY_SCHEMA


def test_summarize_rejects_a_bad_status() -> None:
    label = _convert()
    label["verified"][0]["survival_status"] = "survived"
    with pytest.raises(tl.TeacherLabelError):
        tl.summarize([label])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_writes_summary_and_sample(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=2),
        _row(decision=0),
        _row(decision=1, verified=[_plan(died=True, death_frame=7)]),
    )
    summary_path = tmp_path / "labels_summary.json"
    sample_path = tmp_path / "labels_sample.jsonl"
    exit_code = tl.main(
        [
            "--input",
            str(source),
            "--summary",
            str(summary_path),
            "--sample",
            str(sample_path),
            "--sample-limit",
            "1",
            "--quiet",
        ]
    )
    assert exit_code == tl.EXIT_OK
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["schema"] == tl.SUMMARY_SCHEMA
    assert payload["source"]["sha256"] == hashlib.sha256(source.read_bytes()).hexdigest()
    assert payload["labels"]["decisions"] == 2
    assert payload["labels"]["survival"]["verified_alive"] == 1
    assert payload["labels"]["survival"]["verified_dead"] == 1
    assert payload["labels"]["horizon_missing"]["decisions"] == 2
    assert payload["sample"]["rows"] == 1
    assert payload["sample"]["sha256"] == hashlib.sha256(sample_path.read_bytes()).hexdigest()
    assert len(sample_path.read_text(encoding="utf-8").splitlines()) == 1
    assert payload["not_claimed"]
    assert any("G410-1" in item for item in payload["not_claimed"])
    assert any("new dataset" in item for item in payload["not_claimed"])
    assert any("capability" in item for item in payload["not_claimed"])
    assert payload["consistency"]["decisions_match_report"] is True
    assert payload["limits"]
    assert payload["diagnostics"]["alive_first_actions"] == [7]
    assert payload["diagnostics"]["alive_only_for_action_0"] is False
    assert "died" in payload["d1_contract_delta"]["d1_dropped_verified_fields"]
    assert payload["d1_contract_delta"]["d1_could_recheck_survival"] is False


def test_cli_missing_input_returns_exit_2(tmp_path: Path) -> None:
    assert (
        tl.main(["--input", str(tmp_path / "absent.jsonl"), "--quiet"])
        == tl.EXIT_INPUT_MISSING
    )


def test_cli_reports_skipped_lines_as_failure(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _report(), _row(), "not json")
    summary_path = tmp_path / "labels_summary.json"
    assert tl.main(["--input", str(source), "--summary", str(summary_path), "--quiet"]) == (
        tl.EXIT_CONVERT_FAILED
    )
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["labels"]["skipped"] == 1
    assert payload["labels"]["decisions"] == 1


def test_cli_rejects_nonpositive_sample_limit(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _report(), _row())
    assert (
        tl.main(
            [
                "--input",
                str(source),
                "--sample",
                str(tmp_path / "sample.jsonl"),
                "--sample-limit",
                "0",
                "--quiet",
            ]
        )
        == tl.EXIT_INPUT_MISSING
    )


def test_cli_sample_is_stratified_and_deterministic(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=3),
        _row(decision=0),
        _row(decision=1, verified=[_plan(trajectory_matches=False)]),
        _row(decision=2, verified=[_plan(died=True, death_frame=5)]),
    )
    first = tmp_path / "sample_a.jsonl"
    second = tmp_path / "sample_b.jsonl"
    for target in (first, second):
        assert (
            tl.main(
                [
                    "--input",
                    str(source),
                    "--sample",
                    str(target),
                    "--sample-limit",
                    "2",
                    "--quiet",
                ]
            )
            == tl.EXIT_OK
        )
    # alive and dead are both present, so the sample covers each instead of
    # taking a prefix that would be all-unknown.
    labels = [json.loads(line) for line in first.read_text(encoding="utf-8").splitlines()]
    assert [label["decision"] for label in labels] == [0, 2]
    assert [label["survival_status"][0] for label in labels] == [
        "verified_alive",
        "verified_dead",
    ]
    assert first.read_bytes() == second.read_bytes()
