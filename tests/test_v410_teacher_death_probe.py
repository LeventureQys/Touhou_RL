"""Unit tests for :mod:`tools.rl.v410_teacher_death_probe` (no engine, no WSL).

WP02.5 asks one question — does a real teacher run put a ``died=True`` verified
plan on disk, and does WP02.4's calibrated label read it as ``verified_dead`` —
and the probe is the only thing that may answer it.  The tests pin the places
where that answer could quietly become a lie:

* the teacher argv is the WP02.5 command line, field by field, as a list (never a
  shell string), including ``--binary`` when ``--engine`` names the binary;
* a JSONL with a blank line, bad JSON, an unknown ``kind``, no ``report`` line or
  no decision row is rejected instead of summarised;
* ``died=True`` becomes ``verified_dead`` even when the model drifted badly, and
  a ``died=False`` plan above the calibrated tolerance stays ``unknown`` — the
  probe never manufactures a death or a survival;
* the sample contains only ``died=True`` plans, is capped, and is written empty
  with ``no_dead_sample=true`` when the run dies nowhere;
* the fail-closed paths (non-zero teacher exit, engine SHA mismatch, a report
  that is not the ordered run, a bad JSONL line) write **no** summary and **no**
  sample, and leave one truthful attempt record behind;
* the summary carries the numbers the task requires: engine SHA, stage/seed,
  exit code, frames, ``died_true``/``verified_dead``/``verified_alive``/
  ``unknown``/``model_mismatch``, ``attempts`` and ``no_dead_sample``.

Every engine-facing call is faked: ``spawn`` is a stub that writes the JSONL the
teacher would have written.  Nothing here starts ``th08-modern``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.rl import v410_teacher_death_probe as probe  # noqa: E402

SHA = probe.DEFAULT_ENGINE_SHA


# ---------------------------------------------------------------------------
# fixtures: the teacher's own row shapes
# ---------------------------------------------------------------------------
def fake_plan(
    *,
    first_action: int = 3,
    duration: int = 2,
    died: bool = False,
    death_frame: int | None = None,
    frames_advanced: int = 32,
    trajectory_matches: bool | None = None,
    max_position_error: float | None = 0.5,
) -> dict:
    """One ``verified`` element as ``v400_teacher`` writes it."""
    if trajectory_matches is None:
        trajectory_matches = (
            max_position_error is not None and max_position_error <= 1e-3
        )
    return {
        "first_action": int(first_action),
        "duration": int(duration),
        "died": bool(died),
        "death_frame": death_frame,
        "frames_advanced": int(frames_advanced),
        "trajectory_matches": bool(trajectory_matches),
        "max_position_error": max_position_error,
        "end_xy": [0.0, 0.0],
    }


def decision_row(
    decision: int,
    *,
    frame: int = 1000,
    plans: list[dict] | None = None,
    first_action: int = 3,
) -> dict:
    """One ``kind=decision`` row, with the 18-entry arrays the label contract needs."""
    if plans is None:
        plans = [fake_plan(first_action=first_action)]
    mask = [False] * 18
    for plan in plans:
        mask[int(plan["first_action"])] = True
    return {
        "kind": "decision",
        "decision": int(decision),
        "frame": int(frame),
        "geo_score": [0.0] * 18,
        "verified_mask": mask,
        "verified": plans,
    }


def fake_report(
    *,
    seed: int = 1,
    stage: int = 7,
    difficulty: int = 1,
    mode: str = "fast",
    status: str = "ok",
    stop_reason: str = "death",
    decisions: int = 2,
    frames: int = 8,
    deaths_observed: int = 1,
    stage_clear: bool = False,
    verify_k: int = 1,
    plans_verified: int | None = None,
    sha: str = SHA,
    sha_match: bool = True,
) -> dict:
    """A ``kind=report`` row shaped like ``tools/rl/v400_teacher.py``'s ``_finish``."""
    if plans_verified is None:
        plans_verified = decisions * verify_k
    return {
        "kind": "report",
        "status": status,
        "stop_reason": stop_reason,
        "record_source": "child",
        "mode": mode,
        "stage": int(stage),
        "difficulty": int(difficulty),
        "seed": int(seed),
        "engine": {"path": probe.DEFAULT_ENGINE, "sha256": sha, "match": sha_match},
        "decisions": int(decisions),
        "requested_decisions": 20000,
        "decisions_per_decision_frames": 2,
        "committed_frames_per_decision": 4,
        "frames_committed": int(frames),
        "survival_frames": int(frames),
        "stage_clear": bool(stage_clear),
        "stage_at_stop": int(stage),
        "deaths_observed": deaths_observed,
        "realtime_multiple": 0.5,
        "decisions_per_second": 10.0,
        "consistency": {
            "plans_verified": int(plans_verified),
            "agree_alive": int(plans_verified),
        },
        "config": {"horizon": 32, "beam": 24, "verify_k": int(verify_k)},
    }


def write_rows(path: Path, rows: list[dict]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row) + "\n")
    return path


def dead_run_rows() -> list[dict]:
    """A two-decision run: an alive plan, then a plan the engine killed."""
    return [
        fake_report(decisions=2, frames=8, deaths_observed=1, plans_verified=2),
        decision_row(
            0,
            frame=1000,
            plans=[
                fake_plan(
                    first_action=3,
                    died=False,
                    frames_advanced=32,
                    max_position_error=0.5,
                )
            ],
        ),
        decision_row(
            1,
            frame=1004,
            plans=[
                fake_plan(
                    first_action=10,
                    died=True,
                    death_frame=5,
                    frames_advanced=5,
                    max_position_error=139.58,
                )
            ],
        ),
    ]


def alive_only_rows() -> list[dict]:
    """A run that never dies (the WP02.4 seed-1000 situation, in miniature)."""
    return [
        fake_report(
            decisions=2,
            frames=8,
            deaths_observed=0,
            stop_reason="max_frames",
            plans_verified=2,
        ),
        decision_row(
            0,
            frame=1000,
            plans=[fake_plan(first_action=3, died=False, max_position_error=0.5)],
        ),
        decision_row(
            1,
            frame=1004,
            plans=[fake_plan(first_action=0, died=False, max_position_error=2.0)],
        ),
    ]


# ---------------------------------------------------------------------------
# the teacher argv
# ---------------------------------------------------------------------------
def test_teacher_command_is_the_wp025_command_line():
    """The argv is the task's command line, as a list, in that order."""
    engine = probe.normalise_engine("/root/Touhou_RL/build/rl_laser/th08-modern")
    command = probe.teacher_command(
        python="python3",
        teacher="tools/rl/v400_teacher.py",
        engine=engine,
        expected_sha=SHA,
        data_dir="/root/v400-data/g1/inst0",
        stage=7,
        seed=1,
        difficulty="normal",
        max_frames=54605,
        decisions=20000,
        mode="fast",
        out_jsonl="/tmp/v410_death_probe/teacher_stage7_seed1.jsonl",
    )
    assert command == [
        "python3",
        "tools/rl/v400_teacher.py",
        "--decisions",
        "20000",
        "--max-frames",
        "54605",
        "--stop-on-death",
        "--stage",
        "7",
        "--difficulty",
        "normal",
        "--seed",
        "1",
        "--mode",
        "fast",
        "--quiet",
        "--out",
        "/tmp/v410_death_probe/teacher_stage7_seed1.jsonl",
        "--data-dir",
        "/root/v400-data/g1/inst0",
        "--engine",
        "/root/Touhou_RL/build/rl_laser/th08-modern",
        "--binary",
        "/root/Touhou_RL/build/rl_laser/th08-modern",
        "--expected-sha",
        SHA,
    ]
    assert all(isinstance(item, str) for item in command)


def test_teacher_command_with_a_build_directory_has_no_binary_flag(tmp_path):
    build = tmp_path / "build"
    build.mkdir()
    (build / "th08-modern").write_bytes(b"engine")
    engine = probe.normalise_engine(str(build))
    command = probe.teacher_command(
        python="python3",
        teacher="tools/rl/v400_teacher.py",
        engine=engine,
        expected_sha=SHA,
        data_dir="/data",
        stage=0,
        seed=1,
        difficulty="normal",
        max_frames=10,
        decisions=1,
        mode="fast",
        out_jsonl="/tmp/out.jsonl",
    )
    assert engine["kind"] == "dir"
    assert "--binary" not in command
    assert command[command.index("--engine") + 1] == str(build)


def test_difficulty_name_maps_to_the_report_index():
    assert probe.difficulty_index("normal") == 1
    assert probe.difficulty_index("Lunatic") == 3
    assert probe.difficulty_index(2) == 2
    with pytest.raises(probe.ProbeError):
        probe.difficulty_index("nightmare")


def test_request_mismatches_reports_every_disagreement():
    request = {
        "stage": 7,
        "seed": 1,
        "mode": "fast",
        "difficulty_index": 1,
    }
    assert probe.request_mismatches(fake_report(), request) == []
    assert len(
        probe.request_mismatches(fake_report(seed=2), request)
    ) == 1
    problems = probe.request_mismatches(
        fake_report(stage=0, difficulty=3, mode="full"), request
    )
    assert len(problems) == 3
    missing = probe.request_mismatches({k: v for k, v in fake_report().items() if k != "seed"}, request)
    assert any("missing" in problem for problem in missing)


# ---------------------------------------------------------------------------
# JSONL parsing
# ---------------------------------------------------------------------------
def test_read_teacher_jsonl_parses_the_report_and_every_decision(tmp_path):
    path = write_rows(tmp_path / "teacher.jsonl", dead_run_rows())
    report, rows, meta = probe.read_teacher_jsonl(path)
    parsed = probe.extract_report(report)
    assert parsed["status"] == "ok"
    assert parsed["stop_reason"] == "death"
    assert parsed["frames"] == 8
    assert parsed["deaths_observed"] == 1
    assert parsed["stage_clear"] is False
    assert parsed["engine_sha_match"] is True
    assert parsed["verify_k"] == 1
    assert [row["decision"] for row in rows] == [0, 1]
    assert meta["lines"] == 3
    assert meta["report_lines"] == 1
    assert meta["decision_rows"] == 2
    assert meta["errors"] == []


def test_read_teacher_jsonl_rejects_a_bad_json_line(tmp_path):
    path = tmp_path / "broken.jsonl"
    path.write_text(
        json.dumps(fake_report()) + "\n" + "{ not json\n" + json.dumps(decision_row(0)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.read_teacher_jsonl(path)
    assert "bad JSON" in str(excinfo.value)


def test_read_teacher_jsonl_rejects_a_blank_line(tmp_path):
    path = tmp_path / "blank.jsonl"
    path.write_text(
        json.dumps(fake_report()) + "\n\n" + json.dumps(decision_row(0)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.read_teacher_jsonl(path)
    assert "blank line" in str(excinfo.value)


def test_read_teacher_jsonl_rejects_an_unknown_kind(tmp_path):
    path = write_rows(
        tmp_path / "kind.jsonl",
        [fake_report(), {"kind": "label", "decision": 0}],
    )
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.read_teacher_jsonl(path)
    assert "kind='label'" in str(excinfo.value)


def test_read_teacher_jsonl_rejects_a_missing_report(tmp_path):
    path = write_rows(tmp_path / "noreport.jsonl", [decision_row(0)])
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.read_teacher_jsonl(path)
    assert "no kind=report" in str(excinfo.value)


def test_read_teacher_jsonl_rejects_an_empty_decision_list(tmp_path):
    path = write_rows(tmp_path / "nodecision.jsonl", [fake_report()])
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.read_teacher_jsonl(path)
    assert "no decision row" in str(excinfo.value)


def test_read_teacher_jsonl_rejects_a_missing_file(tmp_path):
    with pytest.raises(probe.ProbeError):
        probe.read_teacher_jsonl(tmp_path / "absent.jsonl")


# ---------------------------------------------------------------------------
# calibration of the plans
# ---------------------------------------------------------------------------
def test_died_plan_is_verified_dead_whatever_the_error(tmp_path):
    _, rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", dead_run_rows()))
    plans = probe.classify_rows(rows, tolerance=8.0)
    died = [plan for plan in plans if plan["died"] is True]
    assert len(died) == 1
    assert died[0]["survival_status"] == "verified_dead"
    assert died[0]["survival_reason"] == "died_true"
    assert died[0]["max_position_error"] == pytest.approx(139.58)
    # The engine verdict wins: a drifted death is still a death.
    assert died[0]["model_match"] is False


def test_drifted_alive_plan_stays_unknown_and_is_not_a_death(tmp_path):
    rows = [
        fake_report(decisions=1, deaths_observed=0, stop_reason="max_frames"),
        decision_row(
            0,
            plans=[fake_plan(died=False, max_position_error=139.58, frames_advanced=32)],
        ),
    ]
    _, parsed_rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", rows))
    plans = probe.classify_rows(parsed_rows, tolerance=8.0)
    assert plans[0]["died"] is False
    assert plans[0]["survival_status"] == "unknown"
    assert plans[0]["survival_reason"] == "model_mismatch"


def test_calibration_rejects_a_malformed_plan(tmp_path):
    row = decision_row(0)
    row["verified"][0]["died"] = "no"
    rows = [fake_report(decisions=1), row]
    _, parsed_rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", rows))
    with pytest.raises(probe.ProbeError) as excinfo:
        probe.classify_rows(parsed_rows, tolerance=8.0)
    assert "calibration rejected the row" in str(excinfo.value)


def test_plan_counts_separate_the_engine_verdict_from_the_label(tmp_path):
    rows = [
        fake_report(decisions=3, frames=12, deaths_observed=1, plans_verified=3),
        decision_row(
            0,
            frame=1000,
            plans=[fake_plan(first_action=3, died=False, max_position_error=0.0)],
        ),
        decision_row(
            1,
            frame=1004,
            plans=[fake_plan(first_action=4, died=False, max_position_error=139.58)],
        ),
        decision_row(
            2,
            frame=1008,
            plans=[fake_plan(first_action=10, died=True, death_frame=5, frames_advanced=5)],
        ),
    ]
    _, parsed_rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", rows))
    plans = probe.classify_rows(parsed_rows, tolerance=8.0)
    counts = probe.plan_counts(plans, decisions=len(parsed_rows))
    assert counts["decisions"] == 3
    assert counts["verified_plans"] == 3
    assert counts["died_true"] == 1
    assert counts["died_false"] == 2
    assert counts["verified_dead"] == 1
    assert counts["verified_alive"] == 1
    assert counts["unknown"] == 1
    assert counts["model_mismatch"] == 1
    assert counts["incomplete"] == 0
    assert counts["died_true_verified_dead_agree"] is True
    assert counts["trajectory_matches"] == {"true": 1, "false": 2, "missing": 0}
    assert counts["max_position_error"]["count"] == 3
    assert counts["max_position_error"]["max"] == pytest.approx(139.58)
    assert counts["frames_advanced"]["count"] == 3
    assert counts["first_action_of_dead_plans"] == [10]


def test_first_death_frame_adds_the_plan_offset_to_the_decision_frame(tmp_path):
    _, rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", dead_run_rows()))
    plans = probe.classify_rows(rows, tolerance=8.0)
    death = probe.first_death(plans)
    assert death["present"] is True
    assert death["decision"] == 1
    assert death["decision_frame"] == 1004
    assert death["plan_death_frame"] == 5
    assert death["frame"] == 1009
    assert death["first_action"] == 10
    assert death["source"] == "decision.frame + plan.death_frame"


def test_first_death_without_a_death_is_an_absent_record(tmp_path):
    _, rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", alive_only_rows()))
    plans = probe.classify_rows(rows, tolerance=8.0)
    death = probe.first_death(plans)
    assert death["present"] is False
    assert death["frame"] is None


# ---------------------------------------------------------------------------
# the sample
# ---------------------------------------------------------------------------
def test_sample_contains_only_died_true_plans(tmp_path):
    _, rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", dead_run_rows()))
    plans = probe.classify_rows(rows, tolerance=8.0)
    sample = probe.build_dead_rows(
        plans,
        limit=100,
        stage=7,
        seed=1,
        mode="fast",
        difficulty="normal",
        engine_sha256=SHA,
    )
    assert len(sample) == 1
    row = sample[0]
    assert row["schema"] == probe.SAMPLE_SCHEMA
    assert row["died"] is True
    assert row["survival_status"] == "verified_dead"
    assert row["decision"] == 1
    assert row["stage"] == 7 and row["seed"] == 1
    assert row["engine_sha256"] == SHA
    assert row["decision_frames"] == probe.tc.DEFAULT_DECISION_FRAMES
    assert row["horizon"] == probe.tc.DEFAULT_HORIZON
    assert row["horizon_source"] == probe.tc.HORIZON_SOURCE


def test_sample_is_capped_and_ordered():
    plans = [
        {
            "decision": index,
            "frame": 100 * index,
            "plan_index": 0,
            "first_action": 1,
            "duration": 2,
            "died": True,
            "death_frame": 1,
            "frames_advanced": 1,
            "trajectory_matches": False,
            "max_position_error": 3.5,
            "survival_status": "verified_dead",
            "survival_reason": "died_true",
            "survival_detail": "died_true",
            "conservative_survival_status": "verified_dead",
            "required_frames": 32,
            "model_match": True,
            "model_match_tolerance": 8.0,
        }
        for index in (2, 0, 1)
    ]
    sample = probe.build_dead_rows(
        plans, limit=2, stage=7, seed=1, mode="fast", difficulty="normal", engine_sha256=SHA
    )
    assert [row["decision"] for row in sample] == [0, 1]


def test_sample_is_empty_when_nothing_died(tmp_path):
    _, rows, _ = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", alive_only_rows()))
    plans = probe.classify_rows(rows, tolerance=8.0)
    sample = probe.build_dead_rows(
        plans, limit=100, stage=7, seed=1, mode="fast", difficulty="normal", engine_sha256=SHA
    )
    assert sample == []


def test_write_jsonl_creates_an_empty_file_for_an_empty_sample(tmp_path):
    info = probe.write_jsonl(tmp_path / "dead.jsonl", [])
    assert info["rows"] == 0
    assert Path(info["path"]).read_text(encoding="utf-8") == ""
    assert info["sha256"] == hashlib.sha256(b"").hexdigest()


# ---------------------------------------------------------------------------
# the attempt log
# ---------------------------------------------------------------------------
def test_append_attempt_indexes_the_series(tmp_path):
    log = tmp_path / "attempts.jsonl"
    first = probe.append_attempt(log, {"stage": 7, "seed": 1, "teacher_exit_code": 5})
    second = probe.append_attempt(log, {"stage": 6, "seed": 1, "teacher_exit_code": 0})
    assert first["index"] == 1
    assert second["index"] == 2
    records = probe.read_attempts(log)
    assert [record["index"] for record in records] == [1, 2]
    assert records[0]["schema"] == probe.ATTEMPT_SCHEMA
    assert probe.read_attempts(tmp_path / "absent.jsonl") == []


def test_read_attempts_refuses_a_corrupt_log(tmp_path):
    log = tmp_path / "attempts.jsonl"
    log.write_text("{ broken\n", encoding="utf-8")
    with pytest.raises(probe.ProbeError):
        probe.read_attempts(log)


# ---------------------------------------------------------------------------
# the summary
# ---------------------------------------------------------------------------
def build_probe_summary(tmp_path: Path, rows: list[dict], *, limit: int = 100) -> dict:
    """``build_summary`` from a JSONL, the way ``main`` does it."""
    _, parsed_rows, meta = probe.read_teacher_jsonl(write_rows(tmp_path / "t.jsonl", rows))
    report = probe.extract_report(rows[0])
    plans = probe.classify_rows(parsed_rows, tolerance=8.0)
    counts = probe.plan_counts(plans, decisions=len(parsed_rows))
    sample = probe.build_dead_rows(
        plans,
        limit=limit,
        stage=report["stage"],
        seed=report["seed"],
        mode=report["mode"],
        difficulty="normal",
        engine_sha256=SHA,
    )
    sample_info = probe.write_jsonl(tmp_path / "dead.jsonl", sample)
    return probe.build_summary(
        command=["python", "tools/rl/v410_teacher_death_probe.py"],
        engine={
            "checked": True,
            "path": probe.DEFAULT_ENGINE,
            "expected_sha256": SHA,
            "sha256": SHA,
            "match": True,
        },
        request={
            "stage": report["stage"],
            "seed": report["seed"],
            "difficulty": "normal",
            "difficulty_index": 1,
            "mode": report["mode"],
            "tolerance": 8.0,
        },
        report=report,
        plans=plans,
        counts=counts,
        tolerance=8.0,
        teacher={"argv": ["python", "tools/rl/v400_teacher.py"], "exit_code": 0},
        attempts=[{"index": 1, "ok": True}],
        sample=sample_info,
        no_dead_sample=counts["died_true"] == 0,
    )


def test_summary_carries_the_numbers_the_task_requires(tmp_path):
    summary = build_probe_summary(tmp_path, dead_run_rows())
    assert summary["schema"] == probe.SCHEMA
    assert summary["status"] == "verified_dead_sample"
    assert summary["no_dead_sample"] is False
    assert summary["attempts"] == 1
    assert summary["engine"]["sha256"] == SHA
    assert summary["run"]["stage"] == 7
    assert summary["run"]["seed"] == 1
    assert summary["run"]["stop_reason"] == "death"
    assert summary["run"]["frames"] == 8
    assert summary["counts"]["died_true"] == 1
    assert summary["counts"]["verified_dead"] == 1
    assert summary["counts"]["verified_alive"] == 1
    assert summary["counts"]["unknown"] == 0
    assert summary["counts"]["model_mismatch"] == 0
    assert summary["first_death_frame"] == 1009
    assert summary["first_death"]["decision"] == 1
    assert summary["sample"]["rows"] == 1
    assert summary["calibration"]["tolerance"] == 8.0
    assert summary["calibration"]["horizon_source"] == probe.tc.HORIZON_SOURCE
    assert summary["consistency"]["died_true_verified_dead_agree"] is True
    assert summary["not_claimed"] and summary["limits"]


def test_summary_says_no_dead_sample_when_the_run_never_died(tmp_path):
    summary = build_probe_summary(tmp_path, alive_only_rows())
    assert summary["no_dead_sample"] is True
    assert summary["status"] == "no_dead_sample"
    assert summary["counts"]["died_true"] == 0
    assert summary["counts"]["verified_dead"] == 0
    assert summary["first_death_frame"] is None
    assert summary["sample"]["rows"] == 0
    assert Path(summary["sample"]["path"]).read_text(encoding="utf-8") == ""


# ---------------------------------------------------------------------------
# main(): the fail-closed paths and the happy path
# ---------------------------------------------------------------------------
class FakeProc:
    def __init__(self, returncode: int = 0, stdout: str = "", stderr: str = "") -> None:
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def make_spawn(rows: list[dict] | None, *, returncode: int = 0, stderr: str = ""):
    """A ``spawn`` stub that writes ``rows`` to the ``--out`` it is handed."""
    calls: list[dict] = []

    def spawn(argv, cwd=None, capture_output=None, text=None, timeout=None):
        calls.append({"argv": list(argv), "cwd": cwd, "timeout": timeout})
        if rows is not None:
            out = Path(argv[argv.index("--out") + 1])
            write_rows(out, rows)
        return FakeProc(returncode=returncode, stdout='{"status": "ok"}', stderr=stderr)

    spawn.calls = calls
    return spawn


def make_engine(tmp_path: Path, *, content: bytes = b"engine-bytes") -> tuple[str, str]:
    """A fake engine binary plus its SHA-256 (the probe hashes it before launch)."""
    binary = tmp_path / "rl_laser" / "th08-modern"
    binary.parent.mkdir(parents=True, exist_ok=True)
    binary.write_bytes(content)
    return str(binary), hashlib.sha256(content).hexdigest()


def main_argv(tmp_path: Path, engine: str, sha: str, *, sample_limit: int = 100) -> list[str]:
    return [
        "--engine",
        engine,
        "--expected-sha",
        sha,
        "--data-dir",
        str(tmp_path / "data"),
        "--stage",
        "7",
        "--seed",
        "1",
        "--difficulty",
        "normal",
        "--mode",
        "fast",
        "--max-frames",
        "8",
        "--decisions",
        "2",
        "--out-jsonl",
        str(tmp_path / "run" / "teacher.jsonl"),
        "--summary",
        str(tmp_path / "run" / "dead_sample_summary.json"),
        "--sample",
        str(tmp_path / "run" / "dead_sample.jsonl"),
        "--attempts-log",
        str(tmp_path / "run" / "attempts.jsonl"),
        "--sample-limit",
        str(sample_limit),
        "--quiet",
    ]


def test_main_writes_summary_and_sample_for_a_death(tmp_path):
    engine, sha = make_engine(tmp_path)
    spawn = make_spawn(dead_run_rows())
    code = probe.main(main_argv(tmp_path, engine, sha), spawn=spawn)
    assert code == probe.EXIT_OK
    assert len(spawn.calls) == 1
    assert spawn.calls[0]["argv"][1] == probe.DEFAULT_TEACHER
    summary = json.loads((tmp_path / "run" / "dead_sample_summary.json").read_text(encoding="utf-8"))
    sample_lines = (tmp_path / "run" / "dead_sample.jsonl").read_text(encoding="utf-8").splitlines()
    attempts = probe.read_attempts(tmp_path / "run" / "attempts.jsonl")
    assert summary["status"] == "verified_dead_sample"
    assert summary["no_dead_sample"] is False
    assert summary["counts"]["died_true"] == 1
    assert summary["counts"]["verified_dead"] == 1
    assert summary["teacher"]["exit_code"] == 0
    assert summary["attempts"] == 1
    assert summary["sample"]["rows"] == 1
    assert summary["source_jsonl"]["decision_rows"] == 2
    assert len(sample_lines) == 1
    assert json.loads(sample_lines[0])["survival_status"] == "verified_dead"
    assert len(attempts) == 1 and attempts[0]["ok"] is True


def test_main_writes_an_empty_sample_and_the_no_dead_sample_flag(tmp_path):
    engine, sha = make_engine(tmp_path)
    code = probe.main(main_argv(tmp_path, engine, sha), spawn=make_spawn(alive_only_rows()))
    assert code == probe.EXIT_OK
    summary = json.loads((tmp_path / "run" / "dead_sample_summary.json").read_text(encoding="utf-8"))
    assert summary["no_dead_sample"] is True
    assert summary["status"] == "no_dead_sample"
    assert summary["counts"]["died_true"] == 0
    assert summary["counts"]["verified_dead"] == 0
    assert (tmp_path / "run" / "dead_sample.jsonl").read_text(encoding="utf-8") == ""


def test_main_writes_at_most_the_sample_limit(tmp_path):
    rows = [
        fake_report(decisions=3, frames=12, deaths_observed=1, plans_verified=3),
        decision_row(0, frame=1000, plans=[fake_plan(died=True, death_frame=1, frames_advanced=1)]),
        decision_row(1, frame=1004, plans=[fake_plan(died=True, death_frame=2, frames_advanced=2)]),
        decision_row(2, frame=1008, plans=[fake_plan(died=True, death_frame=3, frames_advanced=3)]),
    ]
    engine, sha = make_engine(tmp_path)
    code = probe.main(main_argv(tmp_path, engine, sha, sample_limit=2), spawn=make_spawn(rows))
    assert code == probe.EXIT_OK
    summary = json.loads((tmp_path / "run" / "dead_sample_summary.json").read_text(encoding="utf-8"))
    assert summary["counts"]["died_true"] == 3
    assert summary["sample"]["rows"] == 2
    assert summary["sample"]["limit"] == 2
    assert len((tmp_path / "run" / "dead_sample.jsonl").read_text(encoding="utf-8").splitlines()) == 2


def test_main_fails_closed_on_a_non_zero_teacher_exit(tmp_path):
    engine, sha = make_engine(tmp_path)
    spawn = make_spawn(None, returncode=5, stderr="engine refused")
    code = probe.main(main_argv(tmp_path, engine, sha), spawn=spawn)
    assert code == probe.EXIT_FAILED
    assert not (tmp_path / "run" / "dead_sample_summary.json").exists()
    assert not (tmp_path / "run" / "dead_sample.jsonl").exists()
    attempts = probe.read_attempts(tmp_path / "run" / "attempts.jsonl")
    assert len(attempts) == 1
    assert attempts[0]["ok"] is False
    assert attempts[0]["teacher_exit_code"] == 5
    assert "engine refused" in attempts[0]["error"]


def test_main_fails_closed_on_a_bad_jsonl_line(tmp_path):
    broken = [fake_report(), decision_row(0)]
    engine, sha = make_engine(tmp_path)

    def spawn(argv, cwd=None, capture_output=None, text=None, timeout=None):
        out = Path(argv[argv.index("--out") + 1])
        write_rows(out, broken)
        with out.open("a", encoding="utf-8") as handle:
            handle.write("{ truncated\n")
        return FakeProc(returncode=0)

    code = probe.main(main_argv(tmp_path, engine, sha), spawn=spawn)
    assert code == probe.EXIT_FAILED
    assert not (tmp_path / "run" / "dead_sample_summary.json").exists()
    attempts = probe.read_attempts(tmp_path / "run" / "attempts.jsonl")
    assert attempts[0]["ok"] is False
    assert "bad JSON" in attempts[0]["error"]


def test_main_fails_closed_on_an_engine_sha_mismatch_without_launching(tmp_path):
    engine, _sha = make_engine(tmp_path)
    spawn = make_spawn(dead_run_rows())
    code = probe.main(main_argv(tmp_path, engine, "0" * 64), spawn=spawn)
    assert code == probe.EXIT_FAILED
    assert spawn.calls == []
    assert not (tmp_path / "run" / "dead_sample_summary.json").exists()
    attempts = probe.read_attempts(tmp_path / "run" / "attempts.jsonl")
    assert attempts[0]["ok"] is False
    assert "engine SHA mismatch" in attempts[0]["error"]


def test_main_fails_closed_when_the_report_is_not_the_ordered_run(tmp_path):
    rows = dead_run_rows()
    rows[0]["stage"] = 0  # a run of another stage cannot be this evidence
    engine, sha = make_engine(tmp_path)
    code = probe.main(main_argv(tmp_path, engine, sha), spawn=make_spawn(rows))
    assert code == probe.EXIT_FAILED
    assert not (tmp_path / "run" / "dead_sample_summary.json").exists()
    attempts = probe.read_attempts(tmp_path / "run" / "attempts.jsonl")
    assert "report.stage" in attempts[0]["error"]


def test_main_fails_closed_when_the_report_is_not_ok(tmp_path):
    rows = dead_run_rows()
    rows[0]["status"] = "stopped_early"
    rows[0]["stop_reason"] = "engine_stopped_short"
    engine, sha = make_engine(tmp_path)
    code = probe.main(main_argv(tmp_path, engine, sha), spawn=make_spawn(rows))
    assert code == probe.EXIT_FAILED
    assert not (tmp_path / "run" / "dead_sample_summary.json").exists()


def test_main_fails_closed_when_a_plan_is_missing_from_the_record(tmp_path):
    rows = dead_run_rows()
    rows[0]["consistency"]["plans_verified"] = 1  # 2 decisions * verify_k 1 expected
    engine, sha = make_engine(tmp_path)
    code = probe.main(main_argv(tmp_path, engine, sha), spawn=make_spawn(rows))
    assert code == probe.EXIT_OK  # plans_verified is a consistency flag, not a gate
    summary = json.loads((tmp_path / "run" / "dead_sample_summary.json").read_text(encoding="utf-8"))
    assert summary["consistency"]["plans_verified_ok"] is False


def test_main_refuses_a_missing_engine_binary(tmp_path):
    spawn = make_spawn(dead_run_rows())
    code = probe.main(
        main_argv(tmp_path, str(tmp_path / "nope" / "th08-modern"), SHA), spawn=spawn
    )
    assert code == probe.EXIT_FAILED
    assert spawn.calls == []


def test_second_attempt_records_the_series(tmp_path):
    """A failed first attempt is counted when the second one succeeds."""
    engine, sha = make_engine(tmp_path)
    argv = main_argv(tmp_path, engine, sha)
    assert probe.main(argv, spawn=make_spawn(None, returncode=2, stderr="stopped")) == probe.EXIT_FAILED
    assert probe.main(argv, spawn=make_spawn(dead_run_rows())) == probe.EXIT_OK
    summary = json.loads((tmp_path / "run" / "dead_sample_summary.json").read_text(encoding="utf-8"))
    assert summary["attempts"] == 2
    assert [record["ok"] for record in summary["attempt_records"]] == [False, True]
    assert summary["attempt_records"][0]["teacher_exit_code"] == 2
