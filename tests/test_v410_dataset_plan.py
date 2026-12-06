"""WP03.0 tests — dataset plans, fail-closed coverage and offline label audit.

The audit fixtures are synthetic teacher JSONL rows shaped exactly like the
real fast runs (report + decision rows with ``verified`` plans).  They are used
to pin the contract; the real 20-run audit is produced separately by
``python -m touhou_rl.v410.dataset_plan`` and written under
``Document/Update/Alpha/v4.1.0/evidence/WP03/``.

No test launches the game, trains or collects data.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from touhou_rl.v410 import dataset_plan as dp
from touhou_rl.v410 import teacher_calibration as tc


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


def _tolerance() -> float:
    """The data-derived tolerance, or one derived from the synthetic fixture."""
    if tc.MODEL_MATCH_TOLERANCE is not None:
        return float(tc.MODEL_MATCH_TOLERANCE)
    payload = tc.calibrate(
        [
            {
                "died": False,
                "max_position_error": 0.0,
                "first_action": 1,
                "duration": 2,
                "frames_advanced": 32,
            }
        ]
    )
    return float(payload["selected_tolerance"])


def _report(seed: int, *, decisions: int = 3) -> dict:
    return {
        "kind": "report",
        "status": "ok",
        "stop_reason": "stage_changed",
        "mode": "fast",
        "stage": 0,
        "difficulty": 1,
        "team": 0,
        "seed": seed,
        "decisions": decisions,
        "requested_decisions": 10000,
        "decisions_per_decision_frames": 2,
        "committed_frames_per_decision": 4,
        "frames_committed": decisions * 4,
        "survival_frames": decisions * 4,
        "stage_clear": True,
        "deaths_observed": 0,
        "engine": {"sha256": "a" * 64, "match": True},
        "config": {"horizon": 32, "beam": 8, "verify_k": 1},
    }


def _decision_row(
    decision: int,
    *,
    action: int = 1,
    died: bool = False,
    frames_advanced: int = 32,
    max_position_error: float = 0.0,
    trajectory_matches: bool = False,
) -> dict:
    """One teacher decision row; ``trajectory_matches=False`` proves calibration.

    The calibrated converter must call this plan ``verified_alive`` because the
    engine did not die, the position error is inside the tolerance and the plan
    advanced the required frames — even though the WP02.3 ``trajectory_matches``
    rule would call it ``unknown``.  That is what the audit has to use.
    """
    return {
        "kind": "decision",
        "decision": decision,
        "frame": decision * 4,
        "state": {
            "frame": decision * 4,
            "deaths": 0.0,
            "lives": 2.0,
            "bombs": 3.0,
            "px": 180.0,
            "py": 384.0,
            "stage": 0,
            "stage_frames": 6,
            "player_state": 3,
        },
        "geo_score": [1.0] * 18,
        "verified_mask": [candidate == action for candidate in range(18)],
        "verified": [
            {
                "first_action": action,
                "duration": 2,
                "died": died,
                "death_frame": 2 if died else None,
                "margin": 1.0,
                "frames_advanced": frames_advanced,
                "max_position_error": max_position_error,
                "trajectory_matches": trajectory_matches,
                "events": [],
                "end_xy": [180.0, 384.0],
            }
        ],
        "chosen_plan": None,
        "margin": 1.0,
        "bomb": 0,
        "frame_event_flags": 0,
        "events": [],
        "timing_ms": {},
    }


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


# ---------------------------------------------------------------------------
# plan contracts
# ---------------------------------------------------------------------------


def test_s1_plan_fields_and_seed_count():
    plan = dp.build_s1_plan()
    assert plan["schema"] == dp.PLAN_SCHEMA
    assert plan["scope"] == "D410-S1"
    assert plan["stage"] == 0
    assert plan["difficulty"] == "normal"
    assert plan["team"] == 0
    assert plan["seeds"] == list(range(1000, 1020))
    assert plan["seed_count"] == 20 == dp.S1_MIN_SEEDS
    assert plan["start_modes"] == ["shard"]
    assert plan["min_decisions"] == dp.S1_MIN_DECISIONS == 50_000
    assert plan["decision_frames"] == 2
    assert plan["obs_spec"] == "v410"
    assert plan["observations_required"] is True
    assert plan["labels_required"] is True
    assert plan["no_synthetic_padding"] is True
    assert plan["acceptance"]["observations_present_required"] is True
    assert plan["acceptance"]["synthetic_padding_allowed"] is False
    assert "obs_sha" in plan["required_label_fields"]
    planes = {item["plane"] for item in plan["obs_planes"]}
    assert {"play", "hud", "action_history", "bomb"} <= planes


def test_s1_plan_custom_seed_block():
    plan = dp.build_s1_plan(seeds=range(2000, 2025), stage=2, team=1)
    assert plan["seeds"] == list(range(2000, 2025))
    assert plan["seed_count"] == 25
    assert plan["stage"] == 2
    assert plan["team"] == 1


def test_s1_plan_rejects_short_seed_block():
    with pytest.raises(dp.DatasetPlanError):
        dp.build_s1_plan(seeds=range(1000, 1019))


def test_s1_plan_rejects_duplicate_seeds():
    with pytest.raises(dp.DatasetPlanError):
        dp.build_s1_plan(seeds=list(range(1000, 1020)) + [1000])


def test_multi_plan_targets_and_stage_floor():
    plan = dp.build_multi_plan()
    assert plan["schema"] == dp.PLAN_SCHEMA
    assert plan["scope"] == "D410-MULTI"
    assert plan["stages"] == list(dp.MULTI_STAGES) == list(range(8))
    assert plan["stage_count"] == 8
    assert plan["total_frames_target"] == 2_000_000 == dp.MULTI_TARGET_FRAMES
    assert plan["min_frames_per_stage"] == 150_000 == dp.MULTI_MIN_FRAMES_PER_STAGE
    assert plan["frames_per_stage_target"] == 250_000
    assert sum(item["target_frames"] for item in plan["stage_plan"]) == 2_000_000
    assert all(
        item["target_frames"] >= dp.MULTI_MIN_FRAMES_PER_STAGE
        for item in plan["stage_plan"]
    )
    assert plan["unique_trajectories_required"] is True
    assert plan["min_unique_trajectories"] == 8
    assert plan["observations_required"] is True
    assert plan["labels_required"] is True
    assert plan["no_synthetic_padding"] is True
    mix = {item["start_mode"]: item["min_fraction"] for item in plan["start_mix"]}
    assert mix == {"midway": 0.5, "natural_late": 0.3, "student_failure": 0.2}
    assert sum(mix.values()) == pytest.approx(1.0)


def test_multi_plan_rejects_empty_stage_set():
    with pytest.raises(dp.DatasetPlanError):
        dp.build_multi_plan(stages=[])


# ---------------------------------------------------------------------------
# S1 validator
# ---------------------------------------------------------------------------


def _s1_audit(
    *,
    total_decisions: int = 50_000,
    seeds: list[int] | None = None,
    observations_present: bool | None = True,
    synthetic_padding: bool = False,
    duplicate_decision_keys: int = 0,
) -> dict:
    seed_values = list(range(1000, 1020)) if seeds is None else list(seeds)
    count = len(seed_values)
    base, extra = divmod(total_decisions, count)
    per_seed = {
        str(seed): base + (1 if index < extra else 0)
        for index, seed in enumerate(seed_values)
    }
    payload = {
        "total_decisions": total_decisions,
        "unique_decisions": total_decisions,
        "seeds": seed_values,
        "unique_seeds": count,
        "per_seed": per_seed,
        "synthetic_padding": synthetic_padding,
        "duplicate_decision_keys": duplicate_decision_keys,
    }
    if observations_present is not None:
        payload["observations_present"] = observations_present
    return payload


def test_s1_validator_accepts_exact_50k_and_20_seeds():
    result = dp.validate_s1_coverage(_s1_audit())
    assert result["passed"] is True
    assert result["status"] == "passed"
    assert result["labels_cover_s1"] is True
    assert result["observations_ok"] is True
    assert result["metrics"]["total_decisions"] == 50_000
    assert result["metrics"]["unique_seeds"] == 20


def test_s1_validator_rejects_49999_decisions():
    result = dp.validate_s1_coverage(_s1_audit(total_decisions=49_999))
    assert result["passed"] is False
    assert result["status"] == "failed_label_coverage"
    assert result["labels_cover_s1"] is False
    assert any("total_decisions_ge_min" in reason for reason in result["reasons"])


def test_s1_validator_rejects_19_seeds():
    result = dp.validate_s1_coverage(
        _s1_audit(total_decisions=50_000, seeds=list(range(1000, 1019)))
    )
    assert result["passed"] is False
    assert result["labels_cover_s1"] is False
    assert result["metrics"]["unique_seeds"] == 19


def test_s1_validator_rejects_zero_decision_seed():
    audit = _s1_audit()
    audit["per_seed"]["1000"] = 0
    result = dp.validate_s1_coverage(audit)
    assert result["passed"] is False
    assert result["labels_cover_s1"] is False
    assert any("every_seed_has_decisions" in reason for reason in result["reasons"])


def test_s1_validator_obs_missing_is_blocked_not_passed():
    audit = _s1_audit()
    audit.pop("observations_present")
    result = dp.validate_s1_coverage(audit)
    assert result["passed"] is False
    assert result["status"] == "blocked_missing_observations"
    assert result["blocked"] is True
    assert result["labels_cover_s1"] is True
    assert result["observations_ok"] is False


def test_s1_validator_obs_false_is_blocked():
    result = dp.validate_s1_coverage(_s1_audit(observations_present=False))
    assert result["passed"] is False
    assert result["status"] == "blocked_missing_observations"


def test_s1_validator_obs_string_true_is_not_true():
    audit = _s1_audit()
    audit["observations_present"] = "true"
    result = dp.validate_s1_coverage(audit)
    assert result["passed"] is False
    assert result["status"] == "blocked_missing_observations"
    assert result["labels_cover_s1"] is True


def test_s1_validator_synthetic_padding_fails():
    result = dp.validate_s1_coverage(_s1_audit(synthetic_padding=True))
    assert result["passed"] is False
    assert result["status"] == "failed_synthetic_padding"
    assert result["labels_cover_s1"] is False


def test_s1_validator_duplicate_keys_fail_label_coverage():
    result = dp.validate_s1_coverage(_s1_audit(duplicate_decision_keys=1))
    assert result["passed"] is False
    assert result["status"] == "failed_label_coverage"
    assert any("duplicate_decision_keys_zero" in reason for reason in result["reasons"])


def test_s1_validator_labels_only_cannot_pass():
    """The explicit WP03 rule: perfect labels with no observations are blocked."""
    audit = _s1_audit()
    audit.pop("observations_present")
    assert audit["total_decisions"] == 50_000
    assert audit["unique_seeds"] == 20
    assert audit["synthetic_padding"] is False
    result = dp.validate_s1_coverage(audit)
    assert result["labels_cover_s1"] is True
    assert result["passed"] is False
    assert result["status"] == "blocked_missing_observations"


# ---------------------------------------------------------------------------
# MULTI validator
# ---------------------------------------------------------------------------


def _multi_manifest() -> dict:
    stages = [
        {
            "stage": stage,
            "frames": 250_000,
            "observations_present": True,
            "labels_present": True,
        }
        for stage in range(8)
    ]
    return {
        "total_frames": 2_000_000,
        "stages": stages,
        "trajectories": [f"traj-{stage}" for stage in range(8)],
        "observations_present": True,
        "labels_present": True,
        "synthetic_padding": False,
    }


def test_multi_validator_accepts_exact_targets():
    result = dp.validate_multi_coverage(_multi_manifest())
    assert result["passed"] is True
    assert result["status"] == "passed"
    assert result["metrics"]["total_frames"] == 2_000_000
    assert result["metrics"]["stages_with_target"] == list(range(8))
    assert result["metrics"]["unique_trajectories"] == 8


def test_multi_validator_rejects_1999999_frames():
    manifest = _multi_manifest()
    manifest["total_frames"] = 1_999_999
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False
    assert result["status"] == "failed_total_frames"


def test_multi_validator_accepts_exact_150k_stage():
    manifest = _multi_manifest()
    manifest["stages"][0]["frames"] = 150_000
    manifest["stages"][1]["frames"] = 350_000
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is True
    assert 0 in result["metrics"]["stages_with_target"]


def test_multi_validator_rejects_149999_frame_stage():
    manifest = _multi_manifest()
    manifest["stages"][7]["frames"] = 149_999
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False
    assert 7 in result["metrics"]["stages_below_min"]
    assert result["status"] == "failed_stage_coverage"


def test_multi_validator_rejects_missing_stage():
    manifest = _multi_manifest()
    manifest["stages"] = manifest["stages"][:-1]
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False
    assert result["metrics"]["missing_stages"] == [7]
    assert result["status"] == "failed_stage_coverage"


def test_multi_validator_rejects_duplicate_trajectory():
    manifest = _multi_manifest()
    manifest["trajectories"].append("traj-0")
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False
    assert result["status"] == "failed_trajectory_coverage"
    assert result["metrics"]["unique_trajectories"] == 8
    assert result["metrics"]["trajectory_rows"] == 9
    assert any("trajectory_ids_unique" in reason for reason in result["reasons"])


def test_multi_validator_rejects_missing_observations():
    manifest = _multi_manifest()
    manifest["observations_present"] = False
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False
    assert result["status"] == "blocked_missing_observations"


def test_multi_validator_rejects_missing_labels():
    manifest = _multi_manifest()
    manifest["labels_present"] = False
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False
    assert result["status"] == "blocked_missing_labels"


def test_multi_validator_rejects_absent_observation_flag():
    manifest = _multi_manifest()
    manifest.pop("observations_present")
    result = dp.validate_multi_coverage(manifest)
    assert result["passed"] is False


# ---------------------------------------------------------------------------
# offline audit of synthetic teacher JSONL
# ---------------------------------------------------------------------------


def test_audit_file_uses_calibrated_survival_and_query_coverage(tmp_path: Path):
    path = _write_jsonl(
        tmp_path / "1000.jsonl",
        [
            _report(1000, decisions=3),
            _decision_row(0, died=False, frames_advanced=32),  # calibrated alive
            _decision_row(1, died=True),  # dead
            _decision_row(2, died=False, frames_advanced=4),  # incomplete -> unknown
        ],
    )
    summary = dp.audit_teacher_label_file(path, tolerance=_tolerance())

    assert summary["decisions"] == 3
    assert summary["report_rows"] == 1
    assert summary["seed"] == 1000
    assert summary["verified_plans"] == 3
    # trajectory_matches=False on the first row; the calibrated rule still says alive
    assert summary["alive"] == 1
    assert summary["dead"] == 1
    assert summary["unknown"] == 1
    assert summary["survival_counts"] == {
        "verified_alive": 1,
        "verified_dead": 1,
        "unknown": 1,
    }
    assert summary["query"]["entries"] == 3 * 18
    assert summary["query"]["verified"] == 3
    assert summary["query"]["unknown"] == 51
    assert summary["query"]["coverage"] == pytest.approx(3 / 54, abs=1e-6)
    assert summary["first_action"][1]["verified_plans"] == 3
    assert summary["first_action"][1]["verified_alive"] == 1
    assert summary["first_action"][1]["verified_dead"] == 1
    assert summary["first_action"][1]["unknown"] == 1
    assert summary["duplicate_decision_keys"] == 0
    assert summary["unique_decisions"] == 3
    assert summary["observations_present"] is False
    assert summary["decisions_with_observations"] == 0
    assert summary["tolerance"] == _tolerance()
    assert summary["decision_frames"] == 2


def test_audit_file_reports_observation_bytes_when_present(tmp_path: Path):
    row = _decision_row(0)
    row["obs_sha"] = "b" * 64
    path = _write_jsonl(tmp_path / "1000.jsonl", [_report(1000, decisions=1), row])
    summary = dp.audit_teacher_label_file(path, tolerance=_tolerance())
    assert summary["observations_present"] is True
    assert summary["decisions_with_observations"] == 1
    assert summary["observation_keys_seen"] == ["obs_sha"]


def test_audit_file_bad_json_fails_closed(tmp_path: Path):
    path = tmp_path / "1000.jsonl"
    path.write_text(
        json.dumps(_report(1000, decisions=1)) + "\n{not json}\n", encoding="utf-8"
    )
    with pytest.raises(dp.DatasetPlanError):
        dp.audit_teacher_label_file(path, tolerance=_tolerance())


def test_audit_file_unknown_kind_fails_closed(tmp_path: Path):
    path = _write_jsonl(
        tmp_path / "1000.jsonl",
        [_report(1000, decisions=1), {"kind": "mystery", "decision": 0}],
    )
    with pytest.raises(dp.DatasetPlanError):
        dp.audit_teacher_label_file(path, tolerance=_tolerance())


def test_audit_file_counts_duplicate_decision_keys(tmp_path: Path):
    path = _write_jsonl(
        tmp_path / "1000.jsonl",
        [
            _report(1000, decisions=2),
            _decision_row(0),
            _decision_row(0, action=2),
        ],
    )
    summary = dp.audit_teacher_label_file(path, tolerance=_tolerance())
    assert summary["decisions"] == 2
    assert summary["unique_decisions"] == 1
    assert summary["duplicate_decision_keys"] == 1
    assert summary["duplicate_decisions"] == [0]


def test_audit_dir_aggregates_runs_and_seed_coverage(tmp_path: Path):
    _write_jsonl(
        tmp_path / "1000.jsonl",
        [_report(1000, decisions=2), _decision_row(0), _decision_row(1)],
    )
    _write_jsonl(
        tmp_path / "1001.jsonl",
        [_report(1001, decisions=1), _decision_row(0)],
    )
    # A smoke file is not a four-digit run and must be ignored, even if unparsable.
    (tmp_path / "smoke.jsonl").write_text("not a teacher run\n", encoding="utf-8")

    audit = dp.audit_teacher_label_dir(
        tmp_path, expected_seeds=[1000, 1001], tolerance=_tolerance()
    )
    assert audit["schema"] == dp.S1_AUDIT_SCHEMA
    assert audit["runs"] == 2
    assert audit["seeds"] == [1000, 1001]
    assert audit["unique_seeds"] == 2
    assert audit["total_decisions"] == 3
    assert audit["per_seed"] == {"1000": 2, "1001": 1}
    assert audit["seed_coverage"]["complete"] is True
    assert audit["observations_present"] is False
    assert audit["decisions_with_observations"] == 0
    assert audit["duplicate_decision_keys"] == 0
    assert audit["against_s1"]["passed"] is False
    assert audit["against_s1"]["status"] == "blocked_missing_observations"
    assert audit["against_s1"]["labels_cover_s1"] is False


def test_audit_dir_detects_cross_file_duplicate_seed_decision(tmp_path: Path):
    first = _write_jsonl(
        tmp_path / "first.jsonl",
        [_report(1000, decisions=1), _decision_row(0)],
    )
    second = _write_jsonl(
        tmp_path / "second.jsonl",
        [_report(1000, decisions=1), _decision_row(0)],
    )
    audit = dp.audit_teacher_label_dir(
        [first, second], expected_seeds=[1000], tolerance=_tolerance()
    )
    assert audit["runs"] == 2
    assert audit["unique_seeds"] == 1
    assert audit["total_decisions"] == 2
    assert audit["unique_decisions"] == 1
    assert audit["duplicate_seed_runs"] == [1000]
    assert audit["duplicate_keys"]["cross_file"] == 1
    assert audit["duplicate_decision_keys"] == 1
    assert audit["seed_coverage"]["one_run_per_seed"] is False
    assert audit["against_s1"]["passed"] is False


def test_audit_dir_duplicate_seed_counts_duplicate_rows_once(tmp_path: Path):
    first = _write_jsonl(
        tmp_path / "first.jsonl",
        [_report(1000, decisions=1), _decision_row(0)],
    )
    second = _write_jsonl(
        tmp_path / "second.jsonl",
        [
            _report(1000, decisions=2),
            _decision_row(0),
            _decision_row(0, action=2),
        ],
    )
    audit = dp.audit_teacher_label_dir(
        [first, second], expected_seeds=[1000], tolerance=_tolerance()
    )
    assert audit["total_decisions"] == 3
    assert audit["unique_decisions"] == 1
    assert audit["duplicate_keys"]["within_run"] == 1
    assert audit["duplicate_keys"]["cross_file"] == 1
    assert audit["duplicate_decision_keys"] == 2


def test_audit_file_missing_report_fails_closed(tmp_path: Path):
    path = _write_jsonl(tmp_path / "run.jsonl", [_decision_row(0)])
    with pytest.raises(dp.DatasetPlanError):
        dp.audit_teacher_label_file(path, tolerance=_tolerance())


def test_audit_dir_rejects_seed_mismatch(tmp_path: Path):
    path = _write_jsonl(
        tmp_path / "1001.jsonl",
        [_report(1000, decisions=1), _decision_row(0)],
    )
    with pytest.raises(dp.DatasetPlanError):
        dp.audit_teacher_label_file(path, tolerance=_tolerance())
