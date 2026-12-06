"""WP02.4 model-consistency calibration tests.

Every row here is synthesised from the *real* v4.1.0 teacher JSONL shape
(``kind="decision"`` with ``verified`` plans carrying ``died`` /
``death_frame`` / ``frames_advanced`` / ``trajectory_matches`` /
``max_position_error``), so the calibration is exercised on the same fields the
real file carries.  No game, no engine, no training, no collection, and no
writes outside ``tmp_path``.

The tests pin the four things WP02.4 exists for:

* the tolerance is *derived* by the pre-registered rule (smallest grid value at
  >= 99% coverage of the ``died=False`` plans, capped at 16 px) and the rule
  fails closed instead of relaxing;
* ``died=True`` always wins: no position error can turn a death into a survival;
* ``died=False`` + model match + enough frames is ``verified_alive`` even when
  the 1e-3 px exact-model check would call the same plan a mismatch — and
  everything else stays ``unknown`` with a reason, never ``dead``;
* both readings survive: the WP02.3 conservative counts and the calibrated
  counts are written side by side, so the old evidence is never overwritten.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable

import pytest

from touhou_rl.v410 import teacher_calibration as tc

#: Frames one decision slot advances in the real run (4 committed / 2 slots).
FPS = 2
#: ``report.config.horizon`` of the real run.
HORIZON = 32
#: The tolerance the reference corpus is expected to select (8.0 px).
REFERENCE_TOLERANCE = 8.0

GRID = (0.001, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0)


# ---------------------------------------------------------------------------
# synthetic rows in the real teacher JSONL shape
# ---------------------------------------------------------------------------


def _scores(
    top: int = 7, top_value: float = 117.125, base: float = 111.791667
) -> list[float]:
    """18 finite scores with ``top`` set apart, like a verify_k=1 fast decision."""
    values = [base + 0.001 * index for index in range(tc.N_CAND)]
    values[top] = top_value
    return values


def _mask(*indices: int) -> list[bool]:
    mask = [False] * tc.N_CAND
    for index in indices:
        mask[index] = True
    return mask


def _plan(**overrides: Any) -> dict[str, Any]:
    """One ``verified`` element, in the shape ``VerifiedPlan.as_dict`` writes."""
    payload: dict[str, Any] = {
        "first_action": 7,
        "duration": 1,
        "died": False,
        "death_frame": None,
        "margin": 16.0,
        "frames_advanced": HORIZON,
        "max_position_error": 4.0,
        "trajectory_matches": False,
        "events": [],
        "end_xy": [168.0, 384.0],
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
        "chosen_plan": {"first_action": 7, "duration": 1, "margin": 16.0},
        "margin": 16.0,
        "bomb": 0,
        "bomb_event_available": True,
        "frame_event_flags": 5120,
        "timing_ms": {"record": 15.766, "search": 6.706, "verify": 5.056},
        "events": ["survive"],
    }
    row.update(overrides)
    return row


def _report(**overrides: Any) -> dict[str, Any]:
    """The ``kind="report"`` first line, with the fields the summary reads."""
    payload: dict[str, Any] = {
        "kind": "report",
        "status": "ok",
        "stop_reason": "stage_changed",
        "mode": "fast",
        "stage": 0,
        "difficulty": 1,
        "seed": 1000,
        "decisions": 1,
        "decisions_per_decision_frames": FPS,
        "committed_frames_per_decision": 4,
        "frames_committed": 4,
        "survival_frames": 4,
        "stage_clear": True,
        "deaths_observed": 0,
        "config": {"horizon": HORIZON, "beam": 24, "verify_k": 1, "durations": [1, 2]},
    }
    payload.update(overrides)
    return payload


def _write_jsonl(path: Path, *rows: dict[str, Any] | str) -> Path:
    lines: list[str] = []
    for row in rows:
        lines.append(row if isinstance(row, str) else json.dumps(row, ensure_ascii=False))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _flat(
    error: float | None,
    *,
    action: int = 0,
    died: bool = False,
    frames: int | None = HORIZON,
    duration: int | None = 1,
) -> dict[str, Any]:
    """A calibration-only plan: the three fields :func:`calibrate` reads, plus shape."""
    return {
        "first_action": action,
        "duration": duration,
        "died": died,
        "death_frame": None,
        "frames_advanced": frames,
        "max_position_error": error,
        "trajectory_matches": error is not None and error <= 0.001,
        "events": [],
        "end_xy": [168.0, 384.0],
    }


def _spread(errors: list[float | None], *, action: int = 0) -> list[dict[str, Any]]:
    return [_flat(error, action=action) for error in errors]


# ---------------------------------------------------------------------------
# pre-registered rule and constants
# ---------------------------------------------------------------------------


def test_error_grid_and_rule_are_the_preregistered_constants() -> None:
    assert tc.ERROR_GRID == GRID
    assert tc.COVERAGE_TARGET == 0.99
    assert tc.ERROR_GRID_CAP == 16.0
    assert tc.MODEL_MATCH_RULE == (
        "smallest grid threshold with coverage >= 0.99 of died=false verified plans, "
        "capped at 16.0 px"
    )
    assert tc.HORIZON_SOURCE == "frames_advanced"
    assert tc.DEFAULT_DECISION_FRAMES == FPS
    assert tc.DEFAULT_HORIZON == HORIZON


def test_calibrate_selects_the_smallest_grid_threshold_meeting_the_target() -> None:
    calibration = tc.calibrate(_spread([4.0] * 99 + [100.0]))
    assert calibration["selected_tolerance"] == 4.0
    assert calibration["coverage"] == pytest.approx(0.99)
    assert calibration["mismatch_count"] == 1
    assert calibration["died_false_plans"] == 100
    assert calibration["covered"] == 99
    table = {row["threshold"]: row for row in calibration["threshold_table"]}
    assert len(table) == len(tc.ERROR_GRID)
    assert table[2.0]["covered"] == 0
    assert table[4.0]["covered"] == 99
    assert table[4.0]["meets_coverage_target"] is True
    assert table[4.0]["selected"] is True
    assert sum(1 for row in table.values() if row["selected"]) == 1
    assert "smallest grid value" in calibration["selection_reason"]
    assert "4.0" in calibration["selection_reason"]


def test_calibrate_can_select_the_cap_but_never_above_it() -> None:
    calibration = tc.calibrate(_spread([16.0] * 99 + [100.0]))
    assert calibration["selected_tolerance"] == 16.0
    assert calibration["coverage"] == pytest.approx(0.99)
    assert calibration["threshold_table"][-1]["selected"] is True


def test_calibrate_fails_closed_when_no_threshold_reaches_the_target() -> None:
    with pytest.raises(tc.TeacherCalibrationError) as excinfo:
        tc.calibrate(_spread([8.0] * 98 + [100.0] * 2))
    message = str(excinfo.value)
    assert "fail-closed" in message
    assert "99%" in message
    assert "not relaxed" in message


def test_calibrate_fails_closed_without_any_died_false_plan() -> None:
    with pytest.raises(tc.TeacherCalibrationError):
        tc.calibrate([_flat(1.0, died=True)])


def test_calibrate_excludes_died_plans_from_the_denominator() -> None:
    calibration = tc.calibrate(_spread([4.0] * 99) + [_flat(200.0, died=True)])
    assert calibration["died_true_plans"] == 1
    assert calibration["died_false_plans"] == 99
    assert calibration["selected_tolerance"] == 4.0
    assert calibration["coverage"] == 1.0
    assert calibration["mismatch_count"] == 0


def test_calibrate_never_covers_a_plan_without_a_position_error() -> None:
    # 98 covered + 2 without an error: no threshold reaches 99%, so fail closed.
    with pytest.raises(tc.TeacherCalibrationError):
        tc.calibrate(_spread([4.0] * 98 + [None, None]))
    # 99 covered + 1 missing: exactly 99% at 4.0, still selectable, missing counted.
    calibration = tc.calibrate(_spread([4.0] * 99 + [None]))
    assert calibration["missing_error_plans"] == 1
    assert calibration["selected_tolerance"] == 4.0
    assert calibration["covered"] == 99
    assert calibration["coverage"] == pytest.approx(0.99)
    assert calibration["mismatch_count"] == 1


def test_calibrate_splits_moving_and_idle_coverage() -> None:
    plans = [_flat(0.0, action=0) for _ in range(5)] + [
        _flat(4.0, action=3) for _ in range(5)
    ]
    calibration = tc.calibrate(plans)
    assert calibration["idle_plans"] == 5
    assert calibration["moving_plans"] == 5
    assert calibration["selected_tolerance"] == 4.0
    assert calibration["moving_coverage"] == 1.0
    assert calibration["idle_coverage"] == 1.0
    table = {row["threshold"]: row for row in calibration["threshold_table"]}
    assert table[2.0]["moving_covered"] == 0
    assert table[2.0]["idle_covered"] == 5


def test_calibrate_without_moving_plans_reports_zero_moving_coverage() -> None:
    calibration = tc.calibrate(_spread([1.0] * 10, action=0))
    assert calibration["moving_plans"] == 0
    assert calibration["moving_coverage"] == 0.0
    assert calibration["idle_coverage"] == 1.0


def _died_int(plan: dict[str, Any]) -> None:
    plan["died"] = 0


def _error_negative(plan: dict[str, Any]) -> None:
    plan["max_position_error"] = -1.0


def _error_text(plan: dict[str, Any]) -> None:
    plan["max_position_error"] = "4.0"


def _error_infinite(plan: dict[str, Any]) -> None:
    plan["max_position_error"] = math.inf


def _frames_negative(plan: dict[str, Any]) -> None:
    plan["frames_advanced"] = -1


def _frames_bool(plan: dict[str, Any]) -> None:
    plan["frames_advanced"] = True


def _action_high(plan: dict[str, Any]) -> None:
    plan["first_action"] = tc.N_CAND


def _action_bool(plan: dict[str, Any]) -> None:
    plan["first_action"] = True


def _duration_zero(plan: dict[str, Any]) -> None:
    plan["duration"] = 0


@pytest.mark.parametrize(
    "mutate",
    [
        _died_int,
        _error_negative,
        _error_text,
        _error_infinite,
        _frames_negative,
        _frames_bool,
        _action_high,
        _action_bool,
        _duration_zero,
    ],
    ids=lambda mutate: mutate.__name__,
)
def test_calibrate_rejects_a_malformed_plan(
    mutate: Callable[[dict[str, Any]], None]
) -> None:
    plan = _flat(4.0)
    mutate(plan)
    with pytest.raises(tc.TeacherCalibrationError):
        tc.calibrate([plan])


def test_calibrate_rejects_a_non_mapping_plan() -> None:
    with pytest.raises(tc.TeacherCalibrationError):
        tc.calibrate([["not", "a", "plan"]])  # type: ignore[list-item]


# ---------------------------------------------------------------------------
# the reference corpus: the tolerance must come from the data
# ---------------------------------------------------------------------------


def test_model_match_tolerance_is_computed_from_the_reference_corpus() -> None:
    source = tc.DEFAULT_TEACHER_JSONL
    if not source.is_file():
        pytest.skip("reference teacher JSONL is not present")
    calibration = tc.calibrate_teacher_file(source)
    assert calibration["selected_tolerance"] == REFERENCE_TOLERANCE
    assert calibration["coverage"] == pytest.approx(0.99231, abs=1e-6)
    assert calibration["moving_coverage"] == pytest.approx(0.991274, abs=1e-6)
    assert calibration["mismatch_count"] == 25
    assert calibration["died_false_plans"] == 3251
    assert calibration["died_true_plans"] == 0
    assert tc.MODEL_MATCH_TOLERANCE == calibration["selected_tolerance"]
    assert tc.MODEL_MATCH_TOLERANCE_STATUS == "computed"
    assert tc.require_model_match_tolerance() == REFERENCE_TOLERANCE
    assert "sha256=" in tc.MODEL_MATCH_TOLERANCE_SOURCE


def test_reference_threshold_table_matches_the_measured_coverage() -> None:
    source = tc.DEFAULT_TEACHER_JSONL
    if not source.is_file():
        pytest.skip("reference teacher JSONL is not present")
    calibration = tc.calibrate_teacher_file(source)
    table = {row["threshold"]: row for row in calibration["threshold_table"]}
    assert {threshold: table[threshold]["covered"] for threshold in GRID} == {
        0.001: 795,
        0.5: 795,
        1.0: 795,
        2.0: 1217,
        4.0: 2203,
        8.0: 3226,
        16.0: 3243,
    }
    assert table[2.0]["moving_covered"] == 44
    assert table[4.0]["moving_covered"] == 766
    assert table[8.0]["moving_covered"] == 1704
    assert table[16.0]["moving_covered"] == 1719
    assert table[16.0]["moving_covered"] == calibration["moving_plans"]


# ---------------------------------------------------------------------------
# classify_plan
# ---------------------------------------------------------------------------


def test_died_plan_is_verified_dead_whatever_the_error_is() -> None:
    verdict = tc.classify_plan(_flat(120.0, died=True), tolerance=8.0)
    assert verdict["survival_status"] == "verified_dead"
    assert verdict["survival_reason"] == "died_true"
    assert verdict["model_match"] is False  # informational only, never the verdict


def test_died_false_within_tolerance_and_enough_frames_is_alive() -> None:
    verdict = tc.classify_plan(_flat(4.0), tolerance=8.0)
    assert verdict["survival_status"] == "verified_alive"
    assert verdict["survival_reason"] == "model_match_frames_advanced_ge_required"
    assert verdict["survival_detail"] == "alive"
    assert verdict["model_match"] is True
    assert verdict["model_match_tolerance"] == 8.0
    assert verdict["required_frames"] == HORIZON
    assert verdict["horizon_source"] == "frames_advanced"


def test_error_above_tolerance_is_unknown_model_mismatch() -> None:
    verdict = tc.classify_plan(_flat(9.0), tolerance=8.0)
    assert verdict["survival_status"] == "unknown"
    assert verdict["survival_reason"] == "model_mismatch"
    assert verdict["survival_detail"] == "error_exceeds_tolerance"
    assert verdict["model_match"] is False


def test_error_equal_to_the_tolerance_counts_as_a_match() -> None:
    verdict = tc.classify_plan(_flat(8.0), tolerance=8.0)
    assert verdict["model_match"] is True
    assert verdict["survival_status"] == "verified_alive"


def test_missing_position_error_is_unknown_model_mismatch() -> None:
    verdict = tc.classify_plan(_flat(None), tolerance=8.0)
    assert verdict["survival_status"] == "unknown"
    assert verdict["survival_reason"] == "model_mismatch"
    assert verdict["survival_detail"] == "max_position_error_missing"
    assert verdict["model_match"] is None


def test_insufficient_frames_is_unknown_incomplete_execution() -> None:
    verdict = tc.classify_plan(_flat(4.0, frames=HORIZON - 1), tolerance=8.0)
    assert verdict["survival_status"] == "unknown"
    assert verdict["survival_reason"] == "incomplete_execution"
    assert verdict["survival_detail"] == "frames_advanced_below_required"


def test_missing_frames_is_unknown_incomplete_execution() -> None:
    verdict = tc.classify_plan(_flat(4.0, frames=None), tolerance=8.0)
    assert verdict["survival_status"] == "unknown"
    assert verdict["survival_reason"] == "incomplete_execution"
    assert verdict["survival_detail"] == "frames_advanced_missing"


def test_missing_duration_is_unknown_incomplete_execution() -> None:
    verify_plan = _flat(4.0)
    verify_plan.pop("duration")
    verdict = tc.classify_plan(verify_plan, tolerance=8.0)
    assert verdict["survival_status"] == "unknown"
    assert verdict["survival_reason"] == "incomplete_execution"
    assert verdict["survival_detail"] == "duration_missing"
    assert verdict["required_frames"] is None


def test_required_frames_is_the_larger_of_horizon_and_duration_budget() -> None:
    short = tc.classify_plan(_flat(4.0, duration=2), tolerance=8.0)
    assert short["required_frames"] == HORIZON
    long = tc.classify_plan(
        _flat(4.0, duration=40, frames=79),
        tolerance=8.0,
        decision_frames=2,
        horizon=HORIZON,
    )
    assert long["required_frames"] == 80
    assert long["survival_reason"] == "incomplete_execution"
    enough = tc.classify_plan(
        _flat(4.0, duration=40, frames=80),
        tolerance=8.0,
        decision_frames=2,
        horizon=HORIZON,
    )
    assert enough["required_frames"] == 80
    assert enough["survival_status"] == "verified_alive"


def test_classify_rejects_a_nonpositive_tolerance() -> None:
    for tolerance in (0.0, -1.0, math.nan, math.inf):
        with pytest.raises(tc.TeacherCalibrationError):
            tc.classify_plan(_flat(4.0), tolerance=tolerance)


def test_classify_rejects_a_malformed_plan() -> None:
    with pytest.raises(tc.TeacherCalibrationError):
        tc.classify_plan(_flat(4.0, died=1), tolerance=8.0)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# convert_teacher_row_calibrated: WP02.3 structure + calibrated survival
# ---------------------------------------------------------------------------


def test_convert_keeps_the_engine_fields_and_adds_the_model_fields() -> None:
    label = tc.convert_teacher_row_calibrated(
        _row(verified=[_plan(max_position_error=4.0, trajectory_matches=False)]),
        tolerance=8.0,
    )
    assert label is not None
    plan = label["verified"][0]
    for key in (
        "died",
        "death_frame",
        "frames_advanced",
        "trajectory_matches",
        "max_position_error",
        "events",
        "end_xy",
        "duration",
        "first_action",
    ):
        assert key in plan, f"the calibrated label dropped {key!r}"
    assert plan["max_position_error"] == 4.0
    assert plan["trajectory_matches"] is False
    assert plan["died"] is False
    assert plan["frames_advanced"] == HORIZON
    assert plan["model_match"] is True
    assert plan["model_match_tolerance"] == 8.0
    assert plan["horizon_source"] == "frames_advanced"
    assert label["schema"] == tc.CALIBRATED_LABEL_SCHEMA
    assert label["base_schema"] == "v410-teacher-label/1"
    assert label["model_match_tolerance"] == 8.0


def test_convert_reports_both_survival_readings_per_plan() -> None:
    label = tc.convert_teacher_row_calibrated(
        _row(verified=[_plan(max_position_error=4.0, trajectory_matches=False)]),
        tolerance=8.0,
    )
    assert label is not None
    plan = label["verified"][0]
    assert plan["survival_status"] == "verified_alive"
    assert plan["conservative_survival_status"] == "unknown"
    assert label["survival_status"] == ["verified_alive"]
    assert label["conservative_survival_status"] == ["unknown"]
    assert label["survival_counts"] == {
        "verified_alive": 1,
        "verified_dead": 0,
        "unknown": 0,
    }
    assert label["conservative_survival_counts"] == {
        "verified_alive": 0,
        "verified_dead": 0,
        "unknown": 1,
    }
    assert label["conservative_rule"] == tc.CONSERVATIVE_RULE
    assert label["survival_counts_are_calibrated"] is True


def test_convert_query_status_stays_verified_unknown() -> None:
    label = tc.convert_teacher_row_calibrated(_row(), tolerance=8.0)
    assert label is not None
    query = label["query_status"]
    assert len(query) == tc.N_CAND
    assert query[7] == "verified"
    assert query[8] == "unknown"
    assert query.count("verified") == 1
    assert set(query) <= set(tc.QUERY_STATUSES)
    assert "dead" not in set(query)


def test_convert_never_turns_an_unknown_plan_into_a_death() -> None:
    label = tc.convert_teacher_row_calibrated(
        _row(
            verified=[
                _plan(max_position_error=9.0, trajectory_matches=False),
                _plan(frames_advanced=None, trajectory_matches=False),
            ]
        ),
        tolerance=8.0,
    )
    assert label is not None
    assert label["survival_status"] == ["unknown", "unknown"]
    assert label["survival_counts"] == {
        "verified_alive": 0,
        "verified_dead": 0,
        "unknown": 2,
    }
    assert label["survival_reasons"] == {
        "died_true": 0,
        "model_mismatch": 1,
        "incomplete_execution": 1,
        "model_match_frames_advanced_ge_required": 0,
    }
    assert label["model_match_counts"] == {"true": 1, "false": 1, "missing": 0}


def test_convert_keeps_two_plans_with_the_same_first_action() -> None:
    label = tc.convert_teacher_row_calibrated(
        _row(
            verified=[
                _plan(first_action=7, max_position_error=4.0, trajectory_matches=False),
                _plan(first_action=7, max_position_error=9.0, trajectory_matches=False),
            ],
            verified_mask=_mask(7),
        ),
        tolerance=8.0,
    )
    assert label is not None
    assert len(label["verified"]) == 2
    assert [plan["plan_index"] for plan in label["verified"]] == [0, 1]
    assert [plan["survival_status"] for plan in label["verified"]] == [
        "verified_alive",
        "unknown",
    ]
    assert label["survival_status"] == ["verified_alive", "unknown"]
    assert label["plan_count"] == 2
    assert label["query_status"][7] == "verified"


def test_convert_counts_moving_and_idle_alive_separately() -> None:
    label = tc.convert_teacher_row_calibrated(
        _row(
            verified=[
                _plan(first_action=0, max_position_error=0.0),
                _plan(first_action=7, max_position_error=4.0),
            ],
            verified_mask=_mask(0, 7),
        ),
        tolerance=8.0,
    )
    assert label is not None
    assert label["survival_counts"]["verified_alive"] == 2
    assert label["idle_alive"] == 1
    assert label["moving_alive"] == 1


def test_convert_uses_the_data_derived_tolerance_by_default() -> None:
    if tc.MODEL_MATCH_TOLERANCE is None:
        pytest.skip("no reference corpus, MODEL_MATCH_TOLERANCE is unavailable")
    label = tc.convert_teacher_row_calibrated(
        _row(verified=[_plan(max_position_error=4.0, trajectory_matches=False)])
    )
    assert label is not None
    assert label["model_match_tolerance"] == tc.MODEL_MATCH_TOLERANCE
    assert label["calibration"]["tolerance"] == tc.MODEL_MATCH_TOLERANCE


def test_convert_report_row_returns_none() -> None:
    assert tc.convert_teacher_row_calibrated(_report(), tolerance=8.0) is None


def test_convert_wraps_a_bad_row_in_the_calibration_error() -> None:
    row = _row()
    row["verified_mask"] = row["verified_mask"][:-1]
    with pytest.raises(tc.TeacherCalibrationError):
        tc.convert_teacher_row_calibrated(row, tolerance=8.0)


def test_convert_rejects_a_non_mapping_row() -> None:
    with pytest.raises(tc.TeacherCalibrationError):
        tc.convert_teacher_row_calibrated(["nope"], tolerance=8.0)  # type: ignore[arg-type]


def test_convert_rejects_a_malformed_plan() -> None:
    with pytest.raises(tc.TeacherCalibrationError):
        tc.convert_teacher_row_calibrated(
            _row(verified=[_plan(died=0)]), tolerance=8.0
        )


# ---------------------------------------------------------------------------
# stream_convert_calibrated
# ---------------------------------------------------------------------------


def _mixed_source(tmp_path: Path) -> Path:
    return _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=3),
        _row(
            decision=0,
            verified=[_plan(max_position_error=4.0, trajectory_matches=False)],
        ),
        _row(
            decision=1,
            verified=[_plan(max_position_error=9.0, trajectory_matches=False)],
        ),
        _row(
            decision=2,
            verified=[
                _plan(died=True, death_frame=5, frames_advanced=5, max_position_error=40.0)
            ],
        ),
    )


def test_stream_counts_and_writes_a_bounded_stratified_sample(tmp_path: Path) -> None:
    source = _mixed_source(tmp_path)
    out = tmp_path / "labels_calibrated_sample.jsonl"
    counts = tc.stream_convert_calibrated(source, out, sample_limit=2, tolerance=8.0)

    assert counts["decisions"] == 3
    assert counts["verified_plans"] == counts["verified_plans_total"] == 3
    assert counts["report_rows"] == 1
    assert counts["skipped"] == 0
    assert (counts["alive"], counts["dead"], counts["unknown"]) == (1, 1, 1)
    assert counts["model_mismatch"] == 1
    assert counts["incomplete"] == 0
    assert counts["coverage"] == 0.5
    assert counts["tolerance"] == 8.0
    assert counts["moving_alive"] == 1
    assert counts["idle_alive"] == 0
    assert counts["written"] == counts["sample"]["rows"] == 2
    assert counts["sample"]["classes"] == {"alive": 1, "dead": 1, "unknown": 0}
    lines = out.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    labels = [json.loads(line) for line in lines]
    # Stratified, not a prefix: the prefix would be answer/alive then unknown.
    assert [label["decision"] for label in labels] == [0, 2]
    assert [label["survival_status"] for label in labels] == [
        ["verified_alive"],
        ["verified_dead"],
    ]


def test_stream_skips_blank_bad_json_and_bad_rows(tmp_path: Path) -> None:
    bad_mask = _row(decision=3)
    bad_mask["verified_mask"] = bad_mask["verified_mask"][:-1]
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=2),
        _row(decision=0, verified=[_plan(max_position_error=4.0)]),
        "",  # blank line
        '{"kind": "decision", "decision": 9',  # truncated JSON
        json.dumps(bad_mask),  # 17-entry mask
        _row(decision=1, verified=[_plan(died=True, death_frame=3)]),
    )
    counts = tc.stream_convert_calibrated(source, tolerance=8.0)
    assert counts["decisions"] == 2
    assert counts["written"] == 0
    assert counts["report_rows"] == 1
    assert counts["skipped"] == counts["error_count"] == 3
    assert {error["line"] for error in counts["errors"]} == {3, 4, 5}
    assert all(error["error"] for error in counts["errors"])


def test_stream_without_out_path_only_counts(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _report(decisions=2), _row(), _row())
    counts = tc.stream_convert_calibrated(source, tolerance=8.0)
    assert counts["decisions"] == 2
    assert counts["written"] == 0
    assert counts["sample"] is None
    assert sorted(path.name for path in tmp_path.iterdir()) == ["teacher.jsonl"]


def test_stream_honours_an_explicit_tolerance(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=1),
        _row(verified=[_plan(max_position_error=4.0, trajectory_matches=False)]),
    )
    loose = tc.stream_convert_calibrated(source, tolerance=8.0)
    tight = tc.stream_convert_calibrated(source, tolerance=2.0)
    assert loose["alive"] == 1
    assert loose["tolerance"] == 8.0
    assert tight["alive"] == 0
    assert tight["model_mismatch"] == 1
    assert tight["tolerance"] == 2.0


def test_stream_writes_every_row_when_sample_limit_is_none(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=2),
        _row(decision=0),
        _row(decision=1, verified=[_plan(died=True, death_frame=2)]),
    )
    out = tmp_path / "all.jsonl"
    counts = tc.stream_convert_calibrated(
        source, out, sample_limit=None, tolerance=8.0
    )
    assert counts["written"] == counts["decisions"] == 2
    assert len(out.read_text(encoding="utf-8").splitlines()) == 2
    assert counts["sample"] is None


def test_stream_missing_input_raises(tmp_path: Path) -> None:
    with pytest.raises(tc.TeacherCalibrationError):
        tc.stream_convert_calibrated(tmp_path / "absent.jsonl", tolerance=8.0)


# ---------------------------------------------------------------------------
# summarize: old conservative vs calibrated, both reported
# ---------------------------------------------------------------------------


def _two_rule_source(tmp_path: Path) -> Path:
    return _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=3),
        _row(
            decision=0,
            verified=[_plan(max_position_error=0.0, trajectory_matches=True)],
        ),
        _row(
            decision=1,
            verified=[_plan(max_position_error=4.0, trajectory_matches=False)],
        ),
        _row(
            decision=2,
            verified=[_plan(max_position_error=9.0, trajectory_matches=False)],
        ),
    )


def _two_rule_counts(tmp_path: Path) -> dict[str, Any]:
    return tc.stream_convert_calibrated(_two_rule_source(tmp_path), tolerance=8.0)


def test_summarize_reports_both_readings_and_they_differ(tmp_path: Path) -> None:
    counts = _two_rule_counts(tmp_path)
    summary = tc.summarize(counts)
    assert summary["old_conservative"]["alive"] == 1
    assert summary["old_conservative"]["dead"] == 0
    assert summary["old_conservative"]["unknown"] == 2
    assert summary["calibrated"]["alive"] == 2
    assert summary["calibrated"]["dead"] == 0
    assert summary["calibrated"]["unknown"] == 1
    assert summary["calibrated"]["tolerance"] == 8.0
    assert summary["calibrated"]["model_mismatch"] == 1
    assert summary["delta"] == {"alive": 1, "dead": 0, "unknown": -1}
    assert summary["verified_plans_total"] == 3
    assert summary["decisions"] == 3
    assert summary["horizon_source"] == "frames_advanced"
    assert summary["verification_horizon_missing"] is True


def test_summarize_from_rows_matches_summarize_from_counts(tmp_path: Path) -> None:
    source = _two_rule_source(tmp_path)
    counts = tc.stream_convert_calibrated(source, tolerance=8.0)
    labels = [
        tc.convert_teacher_row_calibrated(json.loads(line), tolerance=8.0)
        for line in source.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("kind") == "decision"
    ]
    from_rows = tc.summarize([label for label in labels if label is not None])
    from_counts = tc.summarize(counts)
    # The rows path sees labels only, so report rows / skipped lines exist only in
    # the counts path; every survival number must agree.
    for key in (
        "decisions",
        "verified_plans_total",
        "old_conservative",
        "calibrated",
        "delta",
        "per_first_action",
        "model_match",
        "horizon_source",
        "verification_horizon_missing",
    ):
        assert from_rows[key] == from_counts[key], f"{key} differs between rows and counts"


def test_summarize_embeds_the_calibration_table_and_is_json_ready(tmp_path: Path) -> None:
    counts = _two_rule_counts(tmp_path)
    calibration = tc.calibrate(_spread([4.0] * 99 + [9.0]))
    summary = tc.summarize(counts, calibration=calibration)
    text = json.dumps(summary, ensure_ascii=False)
    decoded = json.loads(text)
    assert decoded["schema"] == tc.CALIBRATED_SUMMARY_SCHEMA
    assert decoded["calibration"]["rule"] == tc.MODEL_MATCH_RULE
    assert len(decoded["calibration"]["threshold_table"]) == len(GRID)
    assert decoded["calibration"]["selected_tolerance"] == 4.0
    assert decoded["calibration"]["coverage"] == pytest.approx(0.99)


def test_summarize_counts_moving_and_idle_alive(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=2),
        _row(
            decision=0,
            verified=[_plan(first_action=0, max_position_error=0.0)],
            verified_mask=_mask(0),
        ),
        _row(
            decision=1,
            verified=[_plan(first_action=7, max_position_error=4.0)],
        ),
    )
    summary = tc.summarize(tc.stream_convert_calibrated(source, tolerance=8.0))
    assert summary["calibrated"]["alive"] == 2
    assert summary["calibrated"]["moving_alive"] == 1
    assert summary["calibrated"]["idle_alive"] == 1
    by_action = {item["action"]: item for item in summary["per_first_action"]}
    assert by_action[0]["calibrated_alive"] == 1
    assert by_action[7]["calibrated_alive"] == 1


def test_summarize_rejects_a_bad_status() -> None:
    label = tc.convert_teacher_row_calibrated(_row(), tolerance=8.0)
    assert label is not None
    label["verified"][0]["survival_status"] = "alive"
    with pytest.raises(tc.TeacherCalibrationError):
        tc.summarize([label])


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _cli_source(tmp_path: Path) -> Path:
    """99 plans at 4 px + 1 at 9 px: 99% coverage at 4 px, so the rule selects 4.0."""
    rows: list[dict[str, Any]] = [_report(decisions=100)]
    for decision in range(99):
        rows.append(
            _row(
                decision=decision,
                verified=[
                    _plan(
                        first_action=0 if decision % 2 == 0 else 7,
                        max_position_error=4.0,
                        trajectory_matches=False,
                    )
                ],
            )
        )
    rows.append(
        _row(
            decision=99,
            verified=[_plan(first_action=7, max_position_error=9.0, trajectory_matches=False)],
        )
    )
    return _write_jsonl(tmp_path / "teacher.jsonl", *rows)


def test_cli_writes_summary_and_bounded_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Keep the cross-check off a real WP02.3 file here: this corpus is synthetic.
    monkeypatch.setattr(tc, "REFERENCE_LABELS_SUMMARY", tmp_path / "absent.json")
    source = _cli_source(tmp_path)
    summary_path = tmp_path / "labels_calibrated_summary.json"
    sample_path = tmp_path / "labels_calibrated_sample.jsonl"
    exit_code = tc.main(
        [
            "--input",
            str(source),
            "--summary",
            str(summary_path),
            "--sample",
            str(sample_path),
            "--sample-limit",
            "2",
        ]
    )
    assert exit_code == tc.EXIT_OK
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["schema"] == tc.CALIBRATED_SUMMARY_SCHEMA
    assert payload["calibration"]["selected_tolerance"] == 4.0
    assert payload["calibration"]["coverage"] == pytest.approx(0.99)
    assert payload["calibration"]["mismatch_count"] == 1
    assert len(payload["calibration"]["threshold_table"]) == len(GRID)
    assert payload["calibrated"]["alive"] == 99
    assert payload["calibrated"]["dead"] == 0
    assert payload["calibrated"]["unknown"] == 1
    assert payload["old_conservative"]["alive"] == 0
    assert payload["old_conservative"]["unknown"] == 100
    assert payload["old_conservative"]["alive"] != payload["calibrated"]["alive"]
    assert payload["horizon"]["source"] == "frames_advanced"
    assert payload["horizon"]["verification_horizon_missing"] is True
    assert payload["horizon_source"] == "frames_advanced"
    assert payload["verification_horizon_missing"] is True
    assert any("G410-1" in item for item in payload["not_claimed"])
    assert any("new dataset" in item for item in payload["not_claimed"])
    assert any("survival ground truth" in item for item in payload["not_claimed"])
    assert payload["sample"]["rows"] == 2
    assert len(sample_path.read_text(encoding="utf-8").splitlines()) == 2
    assert payload["cross_check"]["available"] is False
    assert payload["limits"]


def test_cli_missing_input_returns_exit_2(tmp_path: Path) -> None:
    assert (
        tc.main(["--input", str(tmp_path / "absent.jsonl"), "--quiet"])
        == tc.EXIT_INPUT_MISSING
    )


def test_cli_rejects_sample_limit_zero_with_a_sample(tmp_path: Path) -> None:
    source = _write_jsonl(tmp_path / "teacher.jsonl", _report(), _row())
    assert (
        tc.main(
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
        == tc.EXIT_INPUT_MISSING
    )


def test_cli_fails_closed_when_the_rule_cannot_be_satisfied(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=2),
        _row(verified=[_plan(max_position_error=40.0)]),
        _row(decision=1, verified=[_plan(max_position_error=80.0)]),
    )
    exit_code = tc.main(["--input", str(source), "--quiet"])
    assert exit_code == tc.EXIT_CONVERT_FAILED
    assert "fail-closed" in capsys.readouterr().err


def test_cli_reports_skipped_lines_as_failure(tmp_path: Path) -> None:
    source = _write_jsonl(
        tmp_path / "teacher.jsonl",
        _report(decisions=1),
        _row(verified=[_plan(max_position_error=4.0)]),
        "not json",
    )
    summary_path = tmp_path / "summary.json"
    exit_code = tc.main(
        ["--input", str(source), "--summary", str(summary_path), "--quiet"]
    )
    assert exit_code == tc.EXIT_CONVERT_FAILED
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    assert payload["source"]["skipped"] == 1
    assert payload["source"]["decisions"] == 1
