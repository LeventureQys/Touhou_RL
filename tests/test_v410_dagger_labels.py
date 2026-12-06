"""WP05.2 -- unit tests for ``touhou_rl/v410/dagger/labels.py``.

Everything here runs **without an engine, a checkpoint or torch**: the adapter is
pure logic plus numpy, so synthetic DAgger rows and a tiny synthetic shard are
enough to pin it.  The contract under test is the one the seed2000 shard is
converted with:

* the WP02.4 rule (``died`` / ``frames_advanced`` / ``max_position_error`` /
  ``duration`` / ``horizon``) decides one ``survival_status`` per verified plan;
* ``unknown`` is never a negative sample;
* the raw teacher fields, the student/teacher/executed/injected record and the
  raw row hash are kept verbatim;
* a converted row is **not** a D1 work-row;
* every structural violation is fail-closed and leaves no output file behind.

What is *not* proved here, and must never be claimed from these tests: that the
real shard converts to these numbers.  That is the job of the real conversion
recorded in ``Document/Update/Alpha/v4.1.0/evidence/WP05/labels_audit.json``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from touhou_rl.v410 import teacher_calibration as tc  # noqa: E402
from touhou_rl.v410.dagger import labels  # noqa: E402
from touhou_rl.v410.protocol import canonical_json  # noqa: E402

N = labels.N_CAND  # 18
assert N == 18


# ---------------------------------------------------------------------------
# synthetic rows (no engine, no checkpoint)
# ---------------------------------------------------------------------------


def _plan(**over):
    """One raw ``verified[]`` element, shaped exactly like a WP05.0 row's."""
    plan = {
        "first_action": 0,
        "duration": 2,
        "died": False,
        "death_frame": None,
        "margin": 1.0,
        "frames_advanced": 32,
        "max_position_error": 0.0,
        "trajectory_matches": False,
        "end_xy": [1.0, 2.0],
        "events": [],
    }
    plan.update(over)
    return plan


def make_row(plans=None, *, first_action=0, decision=0, frame=0, obs_row=0,
             query_status=None, verified_mask=None, **over):
    """One raw ``v410-dagger-label/1`` row with a consistent mask/query pair."""
    plans = [_plan()] if plans is None else [dict(plan) for plan in plans]
    if verified_mask is None:
        actions = {int(plan["first_action"]) for plan in plans}
        verified_mask = [action in actions for action in range(N)]
    if query_status is None:
        query_status = [
            "verified" if flag else "unknown" for flag in verified_mask
        ]
    row = {
        "schema": "v410-dagger-label/1",
        "shard": "dagger-synthetic",
        "seed": 7,
        "stage": 0,
        "difficulty": 1,
        "decision": decision,
        "frame": frame,
        "obs_row": obs_row,
        "student_cand": int(first_action),
        "teacher_cand": int(first_action),
        "executed_cand": int(first_action),
        "executed_bomb": 0,
        "bomb": 0,
        "bomb_death_available": True,
        "frame_event_flags": 0,
        "margin": 1.0,
        "injected": True,
        "draw": 0.125,
        "agreement": True,
        "mixing_source": "teacher",
        "teacher_available": True,
        "teacher_slots": [int(first_action)] * 16,
        "teacher_events": [],
        "chosen": int(first_action),
        "chosen_verified": True,
        "chosen_plan": {
            "first_action": int(first_action),
            "duration": 2,
            "verified": True,
        },
        "query_status": list(query_status),
        "query_status_source": "written directly from verified_mask (verified|unknown)",
        "verified_mask": list(verified_mask),
        "verified_mask_count": sum(1 for flag in verified_mask if flag),
        "verified_count": len(plans),
        "raw_geo_score": [0.0] * N,
        "verified": plans,
        "survival_status": None,
        "survival_status_source": "deferred to the v410 relabel stage",
        "resources": {"bombs": 3, "deaths": 0, "lives": 2, "score": 0},
        "hash_pre": "0" * 16,
        "hash_post": "f" * 16,
        "env_hash_pre": "0" * 16,
        "env_hash_post": "f" * 16,
        "hashes_equal_pre": True,
        "hashes_equal_post": True,
        "frames_advanced": 2,
        "decisions_aligned_at_decision_point": True,
    }
    row.update(over)
    return row


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_shard(
    root: Path,
    rows,
    *,
    seed: int = 7,
    name: str = "dagger-synthetic",
    horizon: int | None = 32,
    complete: bool = True,
    decisions: int | None = None,
    obs_rows: int | None = None,
    act_hist_shape: tuple[int, ...] | None = None,
    sha: bool = True,
    alignment=None,
    decision_frames: int = 2,
    schema: str = labels.SHARD_SCHEMA,
    labels_rows: int | None = None,
) -> Path:
    """Write a minimal but structurally real ``v410-dagger-shard/1``."""
    root = Path(root)
    obs = root / "obs"
    obs.mkdir(parents=True, exist_ok=True)
    n = len(rows) if decisions is None else decisions
    obs_n = n if obs_rows is None else obs_rows
    play = np.zeros((obs_n, 4, 112, 96), dtype=np.uint8)
    hud = np.zeros((obs_n, 1, 56, 160), dtype=np.uint8)
    hist = np.zeros(
        act_hist_shape if act_hist_shape is not None else (obs_n, 8, 18),
        dtype=np.uint8,
    )
    np.save(obs / "play96x112.npy", play)
    np.save(obs / "hud.npy", hud)
    np.save(obs / "act_hist.npy", hist)
    with (root / "labels.jsonl").open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")

    arrays = {"play96x112": play, "hud": hud, "act_hist": hist}
    files = {}
    shapes = {}
    for plane, array in arrays.items():
        path = obs / f"{plane}.npy"
        files[plane] = {
            "path": f"obs/{plane}.npy",
            "shape": [int(value) for value in array.shape],
            "dtype": "uint8",
            "sha256": _sha256(path) if sha else None,
        }
        shapes[plane] = [int(value) for value in array.shape[1:]]

    teacher = {
        "mode": "fast",
        "replan_decisions": 2,
        "decision_frames": decision_frames,
        "unverified_discount": 5.0,
    }
    if horizon is not None:
        teacher["horizon"] = horizon
    shard = {
        "schema": schema,
        "shard": name,
        "seed": seed,
        "rng_seed": seed,
        "stage": 0,
        "difficulty": 1,
        "difficulty_index": 1,
        "beta": 1.0,
        "complete": complete,
        "decisions": n,
        "frames": n * decision_frames,
        "frames_per_decision": decision_frames,
        "alignment": (
            {"all_equal": True, "checkpoints_mismatched": 0, "method": "hash-checkpoint"}
            if alignment is None
            else alignment
        ),
        "teacher": teacher,
        "obs": {
            "rows": obs_n,
            "dtype": "uint8",
            "shapes": shapes,
            "files": files,
        },
        "labels": {
            "file": "labels.jsonl",
            "rows": n if labels_rows is None else labels_rows,
            "schema": "v410-dagger-label/1",
            "sha256": _sha256(root / "labels.jsonl") if sha else None,
        },
    }
    (root / "shard.json").write_text(
        json.dumps(shard, indent=2) + "\n", encoding="utf-8"
    )
    return root


def _two_rows():
    alive = make_row(decision=0, frame=0, obs_row=0)
    unknown = make_row(
        [_plan(first_action=1, max_position_error=9.0)],
        first_action=1,
        decision=1,
        frame=2,
        obs_row=1,
    )
    return alive, unknown


# ---------------------------------------------------------------------------
# the WP02.4 rule on one row
# ---------------------------------------------------------------------------


def test_alive_plan_becomes_verified_alive():
    label = labels.convert_dagger_row(make_row())
    assert label["survival_status"] == ["verified_alive"]
    assert label["survival_counts"] == {
        "verified_alive": 1,
        "verified_dead": 0,
        "unknown": 0,
    }
    assert label["decision_survival_class"] == "alive"
    assert label["verified"][0]["survival_reason"] == "model_match_frames_advanced_ge_required"
    assert label["verified"][0]["model_match"] is True
    assert label["verified"][0]["required_frames"] == 32
    assert label["alive_mask"][0] is True
    assert label["positive_mask"][0] is True
    assert label["negative_mask"] == [False] * N
    assert label["calibration"]["tolerance"] == 8.0
    assert label["calibration"]["horizon"] == 32
    assert label["calibration"]["decision_frames"] == 2
    assert label["calibration"]["wp024_rule"] == tc.MODEL_MATCH_RULE
    assert label["label_rule"] == labels.LABEL_RULE


def test_dead_plan_becomes_verified_dead():
    label = labels.convert_dagger_row(
        make_row([_plan(died=True, death_frame=17, max_position_error=0.0)])
    )
    assert label["survival_status"] == ["verified_dead"]
    assert label["decision_survival_class"] == "dead"
    assert label["verified"][0]["survival_reason"] == "died_true"
    assert label["dead_mask"][0] is True
    assert label["negative_mask"][0] is True
    assert label["positive_mask"][0] is False
    assert label["verified"][0]["death_frame"] == 17


def test_engine_death_wins_over_a_perfect_model_match():
    label = labels.convert_dagger_row(
        make_row([_plan(died=True, max_position_error=0.0)])
    )
    assert label["survival_status"] == ["verified_dead"]
    assert label["verified"][0]["model_match"] is True


def test_error_above_tolerance_is_unknown_model_mismatch():
    label = labels.convert_dagger_row(
        make_row([_plan(max_position_error=8.0001)])
    )
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "model_mismatch"
    assert label["verified"][0]["survival_detail"] == "error_exceeds_tolerance"
    assert label["survival_reasons"]["model_mismatch"] == 1


def test_error_at_the_tolerance_is_alive():
    label = labels.convert_dagger_row(make_row([_plan(max_position_error=8.0)]))
    assert label["survival_status"] == ["verified_alive"]
    assert label["verified"][0]["model_match"] is True


def test_missing_position_error_is_unknown_not_alive():
    label = labels.convert_dagger_row(
        make_row([_plan(max_position_error=None)])
    )
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_detail"] == "max_position_error_missing"
    assert label["verified"][0]["model_match"] is None


def test_short_horizon_is_unknown_incomplete():
    label = labels.convert_dagger_row(make_row([_plan(frames_advanced=31)]))
    assert label["survival_status"] == ["unknown"]
    assert label["verified"][0]["survival_reason"] == "incomplete_execution"
    assert label["verified"][0]["survival_detail"] == "frames_advanced_below_required"
    assert label["verified"][0]["required_frames"] == 32


def test_duration_can_extend_the_required_frames():
    short = labels.convert_dagger_row(
        make_row([_plan(duration=20, frames_advanced=32)])
    )
    assert short["verified"][0]["required_frames"] == 40
    assert short["survival_status"] == ["unknown"]

    long = labels.convert_dagger_row(
        make_row([_plan(duration=20, frames_advanced=40)])
    )
    assert long["verified"][0]["required_frames"] == 40
    assert long["survival_status"] == ["verified_alive"]


def test_tolerance_argument_is_honoured():
    row = make_row([_plan(max_position_error=10.0)])
    assert labels.convert_dagger_row(row)["survival_status"] == ["unknown"]
    assert labels.convert_dagger_row(row, tolerance=16.0)["survival_status"] == [
        "verified_alive"
    ]


def test_unknown_is_never_a_negative_sample():
    label = labels.convert_dagger_row(
        make_row([_plan(max_position_error=99.0)])
    )
    assert label["survival_status"] == ["unknown"]
    assert label["negative_mask"] == [False] * N
    assert label["positive_mask"] == [False] * N
    assert label["alive_mask"] == [False] * N
    assert label["dead_mask"] == [False] * N
    assert label["unknown_mask"] == [True] * N
    assert label["negative_mask_rule"] == labels.NEGATIVE_MASK_RULE
    assert label["survival_counts"]["unknown"] == 1


def test_unknown_query_candidates_are_not_labelled():
    row = make_row([_plan(first_action=4)], first_action=4)
    label = labels.convert_dagger_row(row)
    assert label["query_status"][4] == "verified"
    assert sum(1 for status in label["query_status"] if status == "verified") == 1
    assert label["unknown_mask"][4] is False
    assert sum(label["unknown_mask"]) == N - 1


def test_mixed_plans_keep_one_verdict_per_plan():
    row = make_row(
        [
            _plan(first_action=0, died=True, death_frame=3),
            _plan(first_action=2, max_position_error=0.0),
        ],
        first_action=2,
    )
    label = labels.convert_dagger_row(row)
    assert label["survival_status"] == ["verified_dead", "verified_alive"]
    assert label["decision_survival_class"] == "dead"
    assert label["negative_mask"][0] is True
    assert label["positive_mask"][2] is True
    assert label["survival_counts"] == {
        "verified_alive": 1,
        "verified_dead": 1,
        "unknown": 0,
    }


def test_raw_teacher_fields_are_kept_verbatim():
    row = make_row([_plan(duration=2, frames_advanced=32)])
    label = labels.convert_dagger_row(row)
    assert label["raw_geo_score"] == row["raw_geo_score"]
    assert label["chosen_plan"] == row["chosen_plan"]
    assert label["bomb"] == 0
    assert label["frame_event_flags"] == 0
    assert label["verified"][0]["trajectory_matches"] is False
    assert label["verified"][0]["end_xy"] == [1.0, 2.0]
    assert label["verified"][0]["events"] == []
    assert label["resources"] == row["resources"]
    assert label["teacher_slots"] == row["teacher_slots"]
    assert label["hash_pre"] == row["hash_pre"]
    assert label["raw_row_sha256"] == hashlib.sha256(
        canonical_json(row).encode("utf-8")
    ).hexdigest()


def test_student_teacher_executed_injected_and_draw_are_preserved():
    row = make_row(
        [_plan(first_action=6)],
        first_action=6,
        student_cand=3,
        teacher_cand=6,
        executed_cand=6,
        injected=True,
        draw=0.4,
        agreement=False,
    )
    label = labels.convert_dagger_row(row)
    assert label["injected"] is True
    assert (label["student_cand"], label["teacher_cand"], label["executed_cand"]) == (
        3,
        6,
        6,
    )
    assert label["draw"] == 0.4
    assert label["agreement"] is False
    assert label["query_status_source"] == labels.QUERY_STATUS_SOURCE
    assert label["survival_status_source"] == labels.SURVIVAL_STATUS_SOURCE
    assert label["provenance"]["raw_survival_status"] is None


def test_a_converted_row_is_not_a_d1_work_row():
    label = labels.convert_dagger_row(make_row())
    assert label["schema"] == labels.LABELS_SCHEMA
    assert label["base_schema"] == labels.RAW_LABEL_SCHEMA
    assert label["d1_work_row"] is False
    assert label["work_row_schema"] is None
    assert "d1" not in labels.LABELS_SCHEMA.lower()
    assert label["provenance"]["d1_work_row"] is False
    assert "D1" in label["provenance"]["note"]


def test_a_converted_row_is_accepted_by_the_existing_v410_consumer():
    """The row must be the calibrated row shape ``s1_data`` already expects."""
    from touhou_rl.v410.student.s1_data import parse_label_row

    label = labels.convert_dagger_row(
        make_row([_plan(first_action=3)], first_action=3)
    )
    payload = json.loads(json.dumps(label))  # the written form, not the object
    sample = parse_label_row(payload, shard="dagger-synthetic", seed=7, row=0)
    assert sample.query_status[3] == "verified"
    assert bool(sample.alive_mask[3]) is True
    assert not sample.dead_mask.any()
    assert sample.survival_status[3] == "verified_alive"


# ---------------------------------------------------------------------------
# fail-closed row validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("bad", [0.0, -1.0, float("nan"), float("inf")])
def test_tolerance_must_be_finite_and_positive(bad):
    with pytest.raises(labels.DaggerLabelError):
        labels.convert_dagger_row(make_row(), tolerance=bad)


@pytest.mark.parametrize("bad", [0, -4])
def test_horizon_must_be_positive(bad):
    with pytest.raises(labels.DaggerLabelError):
        labels.convert_dagger_row(make_row(), horizon=bad)


def test_row_must_be_an_object():
    with pytest.raises(labels.DaggerLabelError, match="row: expected an object"):
        labels.convert_dagger_row("not a row")  # type: ignore[arg-type]


def test_schema_must_be_a_dagger_label_row():
    with pytest.raises(labels.DaggerLabelError, match="row.schema"):
        labels.convert_dagger_row(make_row(schema="v410-teacher-label/1"))


def test_query_status_must_have_18_entries():
    with pytest.raises(labels.DaggerLabelError, match="query_status: expected 18"):
        labels.convert_dagger_row(
            make_row(query_status=["unknown"] * (N - 1))
        )


def test_query_status_vocabulary_is_checked():
    bad = ["unknown"] * N
    bad[3] = "maybe"
    with pytest.raises(labels.DaggerLabelError, match="query_status\\[3\\]"):
        labels.convert_dagger_row(make_row(query_status=bad))


def test_verified_mask_must_be_bools():
    with pytest.raises(labels.DaggerLabelError, match="verified_mask\\[0\\]"):
        labels.convert_dagger_row(make_row(verified_mask=[1] + [0] * (N - 1)))


def test_verified_mask_count_must_match_the_mask():
    with pytest.raises(labels.DaggerLabelError, match="verified_mask_count"):
        labels.convert_dagger_row(make_row(verified_mask_count=0))


def test_verified_count_must_match_the_plans():
    with pytest.raises(labels.DaggerLabelError, match="verified_count"):
        labels.convert_dagger_row(make_row(verified_count=2))


def test_query_status_must_be_the_inverse_of_the_mask():
    mask = [False] * N
    mask[5] = True
    query = ["unknown"] * N
    query[6] = "verified"
    with pytest.raises(labels.DaggerLabelError, match="candidate 5"):
        labels.convert_dagger_row(
            make_row([_plan(first_action=5)], query_status=query, verified_mask=mask)
        )


def test_a_plan_must_belong_to_a_queried_candidate():
    with pytest.raises(labels.DaggerLabelError, match="is not queried"):
        labels.convert_dagger_row(
            make_row(
                [_plan(first_action=0)],
                verified_mask=[False] * N,
                query_status=["unknown"] * N,
            )
        )


def test_raw_geo_score_must_be_18_numbers():
    with pytest.raises(labels.DaggerLabelError, match="raw_geo_score: expected 18"):
        labels.convert_dagger_row(make_row(raw_geo_score=[0.0] * (N - 1)))


def test_raw_geo_score_must_not_contain_nan():
    scores = [0.0] * N
    scores[7] = float("nan")
    with pytest.raises(labels.DaggerLabelError, match="raw_geo_score\\[7\\]"):
        labels.convert_dagger_row(make_row(raw_geo_score=scores))


def test_verified_must_be_a_list_of_plans():
    with pytest.raises(labels.DaggerLabelError, match="verified: expected a list"):
        labels.convert_dagger_row(make_row(verified={"first_action": 0}))


def test_verified_plan_needs_a_first_action_in_range():
    with pytest.raises(labels.DaggerLabelError, match="first_action"):
        labels.convert_dagger_row(
            make_row([_plan(first_action=N)], verified_mask=[True] * N, query_status=["verified"] * N)
        )


def test_verified_plan_needs_a_died_verdict():
    plan = _plan()
    del plan["died"]
    with pytest.raises(labels.DaggerLabelError, match="died"):
        labels.convert_dagger_row(make_row([plan]))


def test_injected_decision_must_execute_the_teacher_candidate():
    with pytest.raises(labels.DaggerLabelError, match="injected decision"):
        labels.convert_dagger_row(
            make_row(
                [_plan(first_action=6)],
                first_action=6,
                student_cand=3,
                teacher_cand=6,
                executed_cand=3,
                injected=True,
            )
        )


def test_non_injected_decision_must_execute_the_student_candidate():
    with pytest.raises(labels.DaggerLabelError, match="non-injected decision"):
        labels.convert_dagger_row(
            make_row(
                [_plan(first_action=6)],
                first_action=6,
                student_cand=3,
                teacher_cand=6,
                executed_cand=6,
                injected=False,
            )
        )


def test_teacher_candidate_may_be_absent_when_the_teacher_was_unavailable():
    row = make_row(
        [_plan(first_action=3)],
        first_action=3,
        teacher_cand=None,
        teacher_available=False,
        executed_cand=3,
        injected=False,
        student_cand=3,
        agreement=None,
    )
    label = labels.convert_dagger_row(row)
    assert label["teacher_cand"] is None
    assert label["teacher_available"] is False


def test_injected_decision_needs_a_teacher_candidate():
    with pytest.raises(labels.DaggerLabelError, match="an injected decision must record"):
        labels.convert_dagger_row(
            make_row([_plan(first_action=0)], teacher_cand=None, teacher_available=True)
        )


def test_draw_must_be_a_probability():
    with pytest.raises(labels.DaggerLabelError, match="draw"):
        labels.convert_dagger_row(make_row(draw=1.5))


def test_raw_survival_must_not_contradict_the_calibration():
    with pytest.raises(labels.DaggerLabelError, match="contradicts"):
        labels.convert_dagger_row(
            make_row([_plan()], survival_status=["verified_dead"])
        )


def test_a_conservative_raw_unknown_survival_is_allowed():
    label = labels.convert_dagger_row(
        make_row([_plan()], survival_status=["unknown"])
    )
    assert label["survival_status"] == ["verified_alive"]
    assert label["provenance"]["raw_survival_status"] == ["unknown"]


# ---------------------------------------------------------------------------
# shard conversion
# ---------------------------------------------------------------------------


def test_convert_shard_writes_labels_and_summary(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    out = tmp_path / "out"
    summary = labels.convert_shard(shard, out, tolerance=8.0)

    assert summary["schema"] == labels.SUMMARY_SCHEMA
    labels_path = out / labels.LABELS_FILE
    summary_path = out / labels.SUMMARY_FILE
    assert labels_path.is_file()
    assert summary_path.is_file()

    rows = [
        json.loads(line)
        for line in labels_path.read_text(encoding="utf-8").splitlines()
    ]
    assert len(rows) == 2
    assert [row["schema"] for row in rows] == [labels.LABELS_SCHEMA] * 2
    assert [row["survival_status"] for row in rows] == [
        ["verified_alive"],
        ["unknown"],
    ]

    assert summary["counts"]["decisions"] == 2
    assert summary["counts"]["written"] == 2
    assert summary["counts"]["alive"] == 1
    assert summary["counts"]["dead"] == 0
    assert summary["counts"]["unknown"] == 1
    assert summary["counts"]["model_mismatch"] == 1
    assert summary["counts"]["incomplete"] == 0
    assert summary["counts"]["injected_decisions"] == 2
    assert summary["counts"]["teacher_executed"] == 2
    assert summary["counts"]["student_executed"] == 0
    assert summary["counts"]["teacher_student_agreement"] == 2
    assert summary["counts"]["query_verified_candidates"] == 2
    assert summary["counts"]["query_unknown_candidates"] == 2 * N - 2

    assert summary["query"]["candidate_grid"] == 2 * N
    assert summary["query"]["candidate_coverage"] == pytest.approx(2 / (2 * N))
    assert summary["query"]["rows_with_query"] == 2
    assert summary["query"]["rows_with_plan"] == 2

    assert summary["survival"]["alive"] == 1
    assert summary["survival"]["unknown"] == 1
    assert summary["survival"]["decisions_alive"] == 1
    assert summary["survival"]["decisions_unknown"] == 1
    assert summary["survival"]["candidates_negative"] == 0

    assert summary["checks"]["labels_rows"] == 2
    assert summary["checks"]["shard_decisions"] == 2
    assert summary["checks"]["obs_rows"] == 2
    assert summary["checks"]["decision_aligned"] == 2
    assert summary["checks"]["frame_aligned"] == 2
    assert summary["checks"]["query_status_mask_inverse"] == 2
    assert summary["checks"]["injection_executed_consistent"] == 2
    assert summary["checks"]["horizon_missing_rows"] == 0
    assert summary["checks"]["raw_survival_present"] == 0
    assert summary["checks"]["labels_sha256_verified"] is True
    assert summary["checks"]["obs_sha256_verified"] is True

    assert summary["verification"]["rows"] == 2
    assert summary["verification"]["matches"] is True
    assert summary["verification"]["sha256"] == summary["output"]["labels"]["sha256"]
    assert summary["output"]["labels"]["sha256"] == _sha256(labels_path)
    assert summary["calibration"]["tolerance"] == 8.0
    assert summary["calibration"]["horizon"] == 32
    assert summary["calibration"]["horizon_source"] == labels.HORIZON_SOURCE_SHARD
    assert summary["source"]["decisions"] == 2
    assert summary["not_claimed"]

    assert not (out / (labels.LABELS_FILE + ".tmp")).exists()


def test_convert_shard_uses_the_wp024_module_tolerance_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(labels.tc, "require_model_match_tolerance", lambda: 8.0)
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    summary = labels.convert_shard(shard, tmp_path / "out")
    assert summary["calibration"]["tolerance"] == 8.0
    assert summary["calibration"]["tolerance_source"] == "WP02.4 MODEL_MATCH_TOLERANCE"
    assert summary["counts"]["alive"] == 1
    assert summary["counts"]["unknown"] == 1


def test_convert_shard_downgrades_alive_when_the_shard_states_no_horizon(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown], horizon=None)
    summary = labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)
    assert summary["calibration"]["horizon_missing"] is True
    assert summary["calibration"]["horizon"] == labels.DEFAULT_HORIZON
    assert summary["calibration"]["horizon_source"] == labels.HORIZON_SOURCE_DEFAULT
    assert summary["counts"]["alive"] == 0
    assert summary["counts"]["unknown"] == 2
    assert summary["counts"]["horizon_missing_plans"] == 1
    assert summary["checks"]["horizon_missing_rows"] == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "out" / labels.LABELS_FILE)
        .read_text(encoding="utf-8")
        .splitlines()
    ]
    assert all(row["horizon_missing"] is True for row in rows)
    assert rows[0]["verified"][0]["survival_reason"] == labels.REASON_HORIZON_MISSING


def test_convert_shard_rejects_a_label_row_count_mismatch(tmp_path):
    alive = make_row()
    shard = write_shard(tmp_path / "shard", [alive], decisions=2)
    out = tmp_path / "out"
    with pytest.raises(labels.DaggerLabelError, match="decision"):
        labels.convert_shard(shard, out, tolerance=8.0)
    assert not (out / labels.LABELS_FILE).exists()
    assert not (out / (labels.LABELS_FILE + ".tmp")).exists()


def test_convert_shard_rejects_an_obs_row_count_mismatch(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown], obs_rows=1)
    out = tmp_path / "out"
    with pytest.raises(labels.DaggerLabelError, match="obs/play96x112.npy"):
        labels.convert_shard(shard, out, tolerance=8.0)
    assert not (out / labels.LABELS_FILE).exists()


def test_convert_shard_rejects_a_bad_act_hist_shape(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(
        tmp_path / "shard", [alive, unknown], act_hist_shape=(2, 8, 17)
    )
    with pytest.raises(labels.DaggerLabelError, match="obs/act_hist.npy"):
        labels.convert_shard(tmp_path / "shard", tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_corrupt_obs_plane_sha(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    np.save(shard / "obs" / "hud.npy", np.ones((2, 1, 56, 160), dtype=np.uint8))
    with pytest.raises(labels.DaggerLabelError, match="sha256"):
        labels.convert_shard(tmp_path / "shard", tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_corrupt_labels_sha(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    with (shard / "labels.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(labels.DaggerLabelError, match="labels.jsonl"):
        labels.convert_shard(tmp_path / "shard", tmp_path / "out", tolerance=8.0)


def test_convert_shard_can_skip_sha_verification(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown], sha=False)
    summary = labels.convert_shard(
        shard, tmp_path / "out", tolerance=8.0, verify_sha=False
    )
    assert summary["checks"]["labels_sha256_verified"] is False
    assert summary["checks"]["obs_sha256_verified"] is False
    assert summary["counts"]["decisions"] == 2


def test_convert_shard_rejects_an_incomplete_shard(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown], complete=False)
    with pytest.raises(labels.DaggerLabelError, match="complete"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_missing_labels_file(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    (shard / "labels.jsonl").unlink()
    with pytest.raises(labels.DaggerLabelError, match="labels.jsonl"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_foreign_shard_schema(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown], schema="v400-shard/1")
    with pytest.raises(labels.DaggerLabelError, match="schema"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_broken_env_shadow_alignment(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(
        tmp_path / "shard",
        [alive, unknown],
        alignment={"all_equal": False, "checkpoints_mismatched": 1},
    )
    with pytest.raises(labels.DaggerLabelError, match="alignment"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_frame_misaligned_row(tmp_path):
    alive = make_row(decision=0, frame=3, obs_row=0)
    shard = write_shard(tmp_path / "shard", [alive], decisions=1)
    with pytest.raises(labels.DaggerLabelError, match="frame 3"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_decision_misaligned_row(tmp_path):
    alive = make_row(decision=5, frame=0, obs_row=0)
    shard = write_shard(tmp_path / "shard", [alive], decisions=1)
    with pytest.raises(labels.DaggerLabelError, match="decision"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_foreign_label_row(tmp_path):
    alive = make_row(schema="v410-teacher-label/1")
    shard = write_shard(tmp_path / "shard", [alive], decisions=1)
    with pytest.raises(labels.DaggerLabelError, match="line 1"):
        labels.convert_shard(shard, tmp_path / "out", tolerance=8.0)


def test_convert_shard_rejects_a_blank_label_line(tmp_path):
    alive = make_row()
    shard = write_shard(tmp_path / "shard", [alive], decisions=1, sha=False)
    with (shard / "labels.jsonl").open("a", encoding="utf-8") as handle:
        handle.write("\n")
    with pytest.raises(labels.DaggerLabelError, match="line 2"):
        labels.convert_shard(
            shard, tmp_path / "out", tolerance=8.0, verify_sha=False
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def test_cli_converts_a_shard_and_writes_the_audit(tmp_path, capsys):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    out = tmp_path / "out"
    audit = tmp_path / "audit.json"
    code = labels.main(
        [
            "--shard",
            str(shard),
            "--out",
            str(out),
            "--tolerance",
            "8.0",
            "--audit-json",
            str(audit),
        ]
    )
    assert code == labels.EXIT_OK
    assert (out / labels.LABELS_FILE).is_file()
    payload = json.loads(audit.read_text(encoding="utf-8"))
    assert payload["schema"] == labels.AUDIT_SCHEMA
    assert payload["summary_schema"] == labels.SUMMARY_SCHEMA
    assert payload["counts"]["decisions"] == 2
    assert payload["verification"]["matches"] is True
    captured = capsys.readouterr()
    assert "decisions=2" in captured.out
    assert "alive=1" in captured.out
    assert "unknown=1" in captured.out


def test_cli_returns_2_when_the_shard_is_missing(tmp_path):
    code = labels.main(["--shard", str(tmp_path / "nope"), "--out", str(tmp_path / "out")])
    assert code == labels.EXIT_INPUT_MISSING


def test_cli_returns_2_when_labels_jsonl_is_missing(tmp_path):
    shard = tmp_path / "shard"
    shard.mkdir()
    code = labels.main(["--shard", str(shard), "--out", str(tmp_path / "out")])
    assert code == labels.EXIT_INPUT_MISSING


def test_cli_returns_2_for_a_bad_tolerance(tmp_path):
    alive, unknown = _two_rows()
    shard = write_shard(tmp_path / "shard", [alive, unknown])
    code = labels.main(
        ["--shard", str(shard), "--out", str(tmp_path / "out"), "--tolerance", "0"]
    )
    assert code == labels.EXIT_INPUT_MISSING


def test_cli_returns_3_when_a_row_cannot_be_calibrated(tmp_path, capsys):
    broken = make_row(verified_mask=[False] * N, query_status=["verified"] * N)
    shard = write_shard(tmp_path / "shard", [broken], decisions=1)
    out = tmp_path / "out"
    code = labels.main(["--shard", str(shard), "--out", str(out), "--tolerance", "8.0"])
    assert code == labels.EXIT_CONVERT_FAILED
    assert "fail-closed" in capsys.readouterr().err
    assert not (out / labels.LABELS_FILE).exists()
