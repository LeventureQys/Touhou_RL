"""Unit tests for :mod:`tools.rl.v410_teacher_fast20` (no engine, no WSL, no subprocess).

WP02.2's harness is bookkeeping plus one subprocess call per seed.  The tests pin
the places where a fast-teacher verdict could silently drift:

* the seed grammar and the one-data-dir-per-worker rule (two engine processes on
  one ``score.dat`` would invalidate every number);
* the teacher CLI WP02.2 states (``--decisions 10000 --max-frames 19887 ...
  --mode fast``), including the ``--engine <binary>`` argument the task names;
* the report parser and the execution/verification classification;
* the gate: 18/20 is pass, 17/20 is fail, and the fail note says in words that
  the follow-up collection must use the full/v2h teacher -- while the threshold
  itself is never rewritten;
* the ``v410-fast20/1`` JSON shape and the one-line-per-seed JSONL.

Every engine-facing call is faked: ``spawn`` for a single run, ``runner`` for a
batch.  Nothing here starts ``th08-modern``.
"""

from __future__ import annotations

import json
import sys
import threading
import time
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.rl import v410_teacher_fast20 as fast20  # noqa: E402

SHA = fast20.DEFAULT_ENGINE_SHA
ENGINE = fast20.DEFAULT_ENGINE


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def fake_report(
    seed: int,
    *,
    frames: int = 13292,
    deaths: int = 0,
    stage_clear: bool = True,
    status: str = "ok",
    stop_reason: str = "stage_changed",
    mode: str = "fast",
    decisions: int = 3323,
    verify_k: int = 1,
    plans_verified: int | None = None,
    sha: str = SHA,
    sha_match: bool = True,
) -> dict:
    """A report line shaped like ``tools/rl/v400_teacher.py``'s ``_finish``."""

    return {
        "kind": "report",
        "status": status,
        "stop_reason": stop_reason,
        "mode": mode,
        "stage": 0,
        "difficulty": 1,
        "seed": seed,
        "engine": {"path": "/root/engine/th08-modern", "sha256": sha, "match": sha_match},
        "decisions": decisions,
        "frames_committed": frames,
        "survival_frames": frames,
        "stage_clear": stage_clear,
        "stage_at_stop": 1 if stage_clear else 0,
        "deaths_observed": deaths,
        "bombs_spent": 0.0,
        "realtime_multiple": 2.5,
        "consistency": {
            "geo_dead_engine_alive": 0,
            "geo_alive_engine_dead": 0,
            "agree_alive": decisions,
            "agree_dead": 0,
            "trajectory_mismatch": 0,
            "plans_verified": decisions * verify_k if plans_verified is None else plans_verified,
        },
        "config": {"horizon": 32, "beam": 24, "verify_k": verify_k, "max_iterations": 1},
    }


def write_teacher_jsonl(path: Path, report: dict, decisions: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        handle.write(json.dumps(report, ensure_ascii=False) + "\n")
        for index in range(decisions):
            handle.write(json.dumps({"kind": "decision", "decision": index}, ensure_ascii=False) + "\n")
    return path


def make_run(seed: int, *, slot: int = 0, data_dir: str = "/root/v400-data/g1/inst0", **overrides) -> dict:
    """A finished per-seed record, as ``run_one`` would return it."""

    report = fake_report(seed, **overrides)
    run = {
        "schema": fast20.SCHEMA,
        "seed": seed,
        "mode": "fast",
        "stage": 0,
        "difficulty": "normal",
        "max_frames": 19887,
        "decisions_requested": 10000,
        "worker": slot,
        "data_dir": data_dir,
        "started_at": "2026-11-10T00:00:00",
        "finished_at": "2026-11-10T00:01:00",
        "wall_s": 60.0,
        "exit_code": 0,
        "completed": True,
        "error": None,
        "jsonl": f"/tmp/v410_fast20/{seed}.jsonl",
        "log": f"/tmp/v410_fast20/{seed}.log",
        "report_source": "kind=report",
        "jsonl_lines": 3,
    }
    run.update(fast20.extract_report(report))
    run["report_seed"] = seed
    run["seed"] = seed
    classification = fast20.classify_run(run, mode="fast")
    run["execution_ok"] = classification["execution_ok"]
    run["verification_ok"] = classification["verification_ok"]
    run["plans_verified_expected"] = classification["plans_verified_expected"]
    return run


class FakeCompleted:
    def __init__(self, returncode: int, stdout: str = "", stderr: str = ""):
        self.returncode = returncode
        self.stdout = stdout
        self.stderr = stderr


def options_for(tmp_path: Path, *, mode: str = "fast", engine: str = ENGINE) -> fast20.Options:
    return fast20.Options(
        engine=fast20.resolve_engine(engine),
        expected_sha=SHA,
        mode=mode,
        tmp_dir=tmp_path / "run",
        repo_root=REPO_ROOT,
        timeout_s=30.0,
    )


# ---------------------------------------------------------------------------
# seed parsing
# ---------------------------------------------------------------------------
def test_parse_seeds_range():
    assert fast20.parse_seeds("1000-1019") == list(range(1000, 1020))
    assert fast20.parse_seeds("1000") == [1000]
    assert fast20.parse_seeds(["1000-1002", "1005"]) == [1000, 1001, 1002, 1005]


def test_parse_seeds_list_spaces_and_duplicates():
    assert fast20.parse_seeds("1000, 1002 ,1002, 1004-1005") == [1000, 1002, 1004, 1005]
    assert fast20.parse_seeds("1000 1001") == [1000, 1001]
    # order is preserved (the batch prints seeds in the order given)
    assert fast20.parse_seeds("1019,1000") == [1019, 1000]


def test_parse_seeds_rejects_reversed_range_and_empty():
    with pytest.raises(ValueError):
        fast20.parse_seeds("1019-1000")
    with pytest.raises(ValueError):
        fast20.parse_seeds("")


# ---------------------------------------------------------------------------
# worker / data-dir assignment
# ---------------------------------------------------------------------------
def test_data_dirs_one_directory_per_worker():
    dirs = fast20.data_dirs("/root/v400-data/g1", 6)
    assert dirs == [f"/root/v400-data/g1/inst{index}" for index in range(6)]
    assert len(set(dirs)) == 6


def test_data_dirs_override_must_cover_every_worker():
    assert fast20.data_dirs("/root/v400-data/g1", 2, "/a,/b,/c") == ["/a", "/b"]
    with pytest.raises(ValueError):
        fast20.data_dirs("/root/v400-data/g1", 3, "/a,/b")
    with pytest.raises(ValueError):
        fast20.data_dirs("/root/v400-data/g1", 0)


def test_execute_never_shares_a_data_dir_between_workers():
    seeds = list(range(1000, 1020))
    dirs = [f"/root/v400-data/g1/inst{index}" for index in range(6)]
    locks = {directory: threading.Lock() for directory in dirs}
    seen: list[tuple[int, int, str]] = []
    active = 0
    peak = 0
    guard = threading.Lock()

    def runner(seed, slot, data_dir):
        nonlocal active, peak
        with guard:
            active += 1
            peak = max(peak, active)
        # If two workers ever held the same dir at once this lock would show it.
        assert locks[data_dir].acquire(blocking=False), f"{data_dir} used concurrently"
        try:
            time.sleep(0.01)
            with guard:
                seen.append((seed, slot, data_dir))
            return {"seed": seed, "worker": slot, "data_dir": data_dir, "completed": True, "exit_code": 0}
        finally:
            locks[data_dir].release()
            with guard:
                active -= 1

    records = fast20.execute(seeds, workers=6, dirs=dirs, runner=runner)

    assert sorted(record["seed"] for record in records) == seeds
    assert len(seen) == 20
    assert peak <= 6
    # a slot owns exactly one directory for the whole batch
    slot_to_dir = {slot: directory for _seed, slot, directory in seen}
    assert slot_to_dir == {index: dirs[index] for index in range(6)}
    assert len({directory for _seed, _slot, directory in seen}) == 6


def test_execute_with_one_worker_is_serial_and_keeps_callbacks():
    appended: list[int] = []
    records = fast20.execute(
        [1000, 1001],
        workers=1,
        dirs=["/root/v400-data/g1/inst0"],
        runner=lambda seed, slot, data_dir: {"seed": seed, "worker": slot, "data_dir": data_dir},
        on_record=lambda record: appended.append(record["seed"]),
    )
    assert [record["seed"] for record in records] == [1000, 1001]
    assert appended == [1000, 1001]
    assert {record["worker"] for record in records} == {0}


# ---------------------------------------------------------------------------
# engine resolution + teacher CLI
# ---------------------------------------------------------------------------
def test_resolve_engine_accepts_the_binary_path_the_task_names():
    engine = fast20.resolve_engine("/root/build/rl_laser/th08-modern")
    assert engine["kind"] == "binary"
    assert engine["binary"] == "/root/build/rl_laser/th08-modern"
    assert engine["dir"] == "/root/build/rl_laser"


def test_resolve_engine_accepts_a_build_directory(tmp_path):
    engine = fast20.resolve_engine(str(tmp_path))
    assert engine["kind"] == "dir"
    assert engine["binary"] == str(tmp_path / "th08-modern")


def test_teacher_command_is_the_wp022_cli(tmp_path):
    options = options_for(tmp_path)
    command = fast20.teacher_command(
        seed=1000, out_path="/tmp/v410_fast20/1000.jsonl", data_dir="/root/v400-data/g1/inst0", options=options
    )
    assert command[1] == "tools/rl/v400_teacher.py"
    for flag, value in [
        ("--decisions", "10000"),
        ("--max-frames", "19887"),
        ("--stage", "0"),
        ("--difficulty", "normal"),
        ("--seed", "1000"),
        ("--mode", "fast"),
        ("--out", "/tmp/v410_fast20/1000.jsonl"),
        ("--data-dir", "/root/v400-data/g1/inst0"),
        ("--engine", ENGINE),
        ("--binary", ENGINE),
        ("--expected-sha", SHA),
    ]:
        assert flag in command, flag
        assert command[command.index(flag) + 1] == value
    assert "--stop-on-death" in command
    assert "--quiet" in command


def test_teacher_command_with_a_directory_engine_has_no_binary_flag(tmp_path):
    engine_dir = tmp_path / "rl_laser"
    engine_dir.mkdir()
    options = options_for(tmp_path, engine=str(engine_dir))
    command = fast20.teacher_command(seed=1, out_path="/tmp/x.jsonl", data_dir="/d", options=options)
    assert command[command.index("--engine") + 1] == str(engine_dir)
    assert "--binary" not in command


# ---------------------------------------------------------------------------
# report parsing
# ---------------------------------------------------------------------------
def test_read_report_prefers_the_kind_report_line(tmp_path):
    path = tmp_path / "1000.jsonl"
    write_teacher_jsonl(path, fake_report(1000, frames=1234, deaths=2, stage_clear=False, stop_reason="death"))
    report, source, lines = fast20.read_report(path)
    assert source == "kind=report"
    assert lines == 3
    extracted = fast20.extract_report(report)
    assert extracted["frames"] == 1234
    assert extracted["deaths"] == 2
    assert extracted["stage_clear"] is False
    assert extracted["stop_reason"] == "death"
    assert extracted["verify_k"] == 1
    assert extracted["plans_verified"] == 3323


def test_read_report_falls_back_to_the_last_line(tmp_path):
    path = tmp_path / "1001.jsonl"
    payload = fake_report(1001, frames=99)
    payload.pop("kind")
    path.write_text(json.dumps({"kind": "decision", "decision": 0}) + "\n" + json.dumps(payload) + "\n", encoding="utf-8")
    report, source, _lines = fast20.read_report(path)
    assert source == "last_line"
    assert fast20.extract_report(report)["frames"] == 99


def test_read_report_rejects_a_jsonl_without_a_report(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text(json.dumps({"kind": "decision"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        fast20.read_report(path)


# ---------------------------------------------------------------------------
# one run (fake spawn: nothing is executed)
# ---------------------------------------------------------------------------
def test_run_one_records_a_clean_run(tmp_path):
    options = options_for(tmp_path)
    written: dict = {}

    def spawn(command, **kwargs):
        assert kwargs["cwd"] == str(REPO_ROOT)
        out = Path(command[command.index("--out") + 1])
        write_teacher_jsonl(out, fake_report(1000))
        written["command"] = command
        return FakeCompleted(0, stdout="ok\n")

    record = fast20.run_one(1000, 0, "/root/v400-data/g1/inst0", options=options, spawn=spawn)
    assert record["seed"] == 1000
    assert record["exit_code"] == 0
    assert record["completed"] is True
    assert record["frames"] == 13292
    assert record["deaths"] == 0
    assert record["stage_clear"] is True
    assert record["stop_reason"] == "stage_changed"
    assert record["mode"] == "fast"
    assert record["data_dir"] == "/root/v400-data/g1/inst0"
    assert record["engine_sha256"] == SHA
    assert record["engine_sha_match"] is True
    assert record["execution_ok"] is True
    assert record["verification_ok"] is True
    assert record["wall_s"] is not None and record["wall_s"] >= 0
    assert (tmp_path / "run" / "1000.log").read_text(encoding="utf-8") == "ok\n"
    assert written["command"] == record["command"]


def test_run_one_marks_a_nonzero_exit_as_execution_inconsistent(tmp_path):
    options = options_for(tmp_path)

    def spawn(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        write_teacher_jsonl(
            out, fake_report(1001, status="stopped_early", stop_reason="engine_stopped_short", stage_clear=False)
        )
        return FakeCompleted(2, stdout="", stderr="engine stopped\n")

    record = fast20.run_one(1001, 0, "/root/v400-data/g1/inst0", options=options, spawn=spawn)
    assert record["exit_code"] == 2
    assert record["execution_ok"] is False
    assert record["verification_ok"] is True  # the record is still internally consistent
    assert "[stderr]" in (tmp_path / "run" / "1001.log").read_text(encoding="utf-8")


def test_run_one_writes_no_jsonl_case(tmp_path):
    options = options_for(tmp_path)
    record = fast20.run_one(1002, 0, "/root/v400-data/g1/inst0", options=options, spawn=lambda c, **k: FakeCompleted(0))
    assert record["completed"] is False
    assert record["error"] == "teacher wrote no JSONL"
    assert record["execution_ok"] is False


def test_run_one_flags_a_mode_mismatch(tmp_path):
    options = options_for(tmp_path)

    def spawn(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        write_teacher_jsonl(out, fake_report(1003, mode="v2h"))
        return FakeCompleted(0)

    record = fast20.run_one(1003, 0, "/root/v400-data/g1/inst0", options=options, spawn=spawn)
    assert record["report_mode"] == "v2h"
    assert record["execution_ok"] is True
    assert record["verification_ok"] is False
    # a v2h report must never be counted as a fast result
    summary = fast20.summarize_runs([record], [1003])
    gate = fast20.fast_gate([record], summary, mode="fast")
    assert gate["verification_inconsistent_seeds"] == [1003]
    assert gate["passed"] is False


def test_run_one_flags_a_short_verification(tmp_path):
    options = options_for(tmp_path)

    def spawn(command, **kwargs):
        out = Path(command[command.index("--out") + 1])
        write_teacher_jsonl(out, fake_report(1004, decisions=100, plans_verified=50))
        return FakeCompleted(0)

    record = fast20.run_one(1004, 0, "/root/v400-data/g1/inst0", options=options, spawn=spawn)
    assert record["plans_verified"] == 50
    assert record["plans_verified_expected"] == 100
    assert record["verification_ok"] is False


# ---------------------------------------------------------------------------
# statistics + gate
# ---------------------------------------------------------------------------
def test_summarize_counts_frames_median_and_clears():
    runs = [make_run(1000 + index, frames=13000 + index, deaths=(1 if index == 3 else 0)) for index in range(4)]
    runs[1]["stage_clear"] = False
    summary = fast20.summarize_runs(runs, [1000, 1001, 1002, 1003, 1004])
    assert summary["declared"] == 5
    assert summary["recorded"] == 4
    assert summary["completed"] == 4
    assert summary["missing"] == [1004]
    assert summary["clears"] == 3
    assert summary["not_cleared_seeds"] == [1001]
    assert summary["clear_rate_declared"] == pytest.approx(3 / 5)
    assert summary["frames_mean"] == pytest.approx(13001.5)
    assert summary["frames_median"] == pytest.approx(13001.5)
    assert summary["deaths_total"] == 1
    assert summary["episodes_with_death"] == 1
    assert summary["stop_reasons"] == {"stage_changed": 4}
    assert [row["status"] for row in summary["per_seed"]] == ["ok", "ok", "ok", "ok", "missing"]


def test_gate_passes_at_18_and_keeps_the_threshold_at_18():
    runs = [make_run(1000 + index, stage_clear=(index < 18)) for index in range(20)]
    summary = fast20.summarize_runs(runs, list(range(1000, 1020)))
    gate = fast20.fast_gate(runs, summary, mode="fast")
    assert summary["clears"] == 18
    assert gate["min_clears"] == 18
    assert gate["passed"] is True
    assert gate["recommendation"] == "fast"
    assert "18/20" in gate["note"]


def test_gate_fails_at_17_and_says_to_use_full_or_v2h():
    runs = [make_run(1000 + index, stage_clear=(index < 17)) for index in range(20)]
    summary = fast20.summarize_runs(runs, list(range(1000, 1020)))
    gate = fast20.fast_gate(runs, summary, mode="fast")
    assert summary["clears"] == 17
    assert gate["passed"] is False
    assert gate["min_clears"] == 18  # the threshold is never rewritten to fit
    assert gate["recommendation"] == "full/v2h"
    assert gate["note"] == "fast 未达 18/20，后续应使用完整/v2h 教师"


def test_gate_fails_with_an_execution_inconsistency_even_at_20_clears():
    runs = [make_run(1000 + index) for index in range(20)]
    runs[5]["exit_code"] = 2
    runs[5]["execution_ok"] = False
    summary = fast20.summarize_runs(runs, list(range(1000, 1020)))
    gate = fast20.fast_gate(runs, summary, mode="fast")
    assert summary["clears"] == 20
    assert gate["passed"] is False
    assert gate["execution_ok"] is False
    assert gate["execution_inconsistent_seeds"] == [1005]
    assert gate["recommendation"] == "hold"
    assert "执行/验证不一致" in gate["note"]


def test_gate_refuses_to_judge_a_partial_batch():
    runs = [make_run(1000 + index) for index in range(19)]
    summary = fast20.summarize_runs(runs, list(range(1000, 1020)))
    gate = fast20.fast_gate(runs, summary, mode="fast")
    assert summary["missing"] == [1019]
    assert gate["passed"] is False
    assert gate["complete"] is False
    assert gate["recommendation"] == "hold"


def test_gate_on_a_one_seed_slice_is_not_applicable_and_never_a_pass():
    runs = [make_run(1000)]
    summary = fast20.summarize_runs(runs, [1000])
    gate = fast20.fast_gate(runs, summary, mode="fast")
    assert summary["clears"] == 1
    assert gate["applicable"] is False
    assert gate["required_clears"] == 1
    assert gate["passed"] is False  # a smoke slice is never the 18/20 gate
    assert gate["recommendation"] == "hold"
    assert "smoke" in gate["note"]


# ---------------------------------------------------------------------------
# comparison (read-only)
# ---------------------------------------------------------------------------
def test_compare_v2h_builds_the_paired_delta_table(tmp_path):
    path = tmp_path / "runs.jsonl"
    with open(path, "w", encoding="utf-8") as handle:
        for index in range(20):
            handle.write(
                json.dumps(
                    {
                        "seed": 1000 + index,
                        "frames": 13000 + index,
                        "deaths": 0,
                        "stage_clear": True,
                        "stop_reason": "stage_changed",
                        "completed": True,
                        "wall_s": 800.0,
                    }
                )
                + "\n"
            )
    before = path.read_bytes()
    runs = [make_run(1000 + index, frames=12000 + index) for index in range(20)]
    comparison = fast20.compare_v2h(path, runs, list(range(1000, 1020)))
    assert comparison["available"] is True
    assert comparison["found"] == 20
    assert comparison["v2h_clears"] == 20
    assert comparison["v2h_frames_mean"] == pytest.approx(13009.5)
    assert comparison["fast_frames_mean"] == pytest.approx(12009.5)
    assert comparison["deltas"]["frames_mean"] == pytest.approx(-1000.0)
    assert comparison["deltas"]["seeds_faster"] == 20
    assert comparison["paired"][0]["delta_frames"] == -1000
    assert comparison["source_sha256"]
    assert path.read_bytes() == before  # read-only reference


def test_compare_v2h_missing_file_is_reported_not_fatal(tmp_path):
    comparison = fast20.compare_v2h(tmp_path / "nope.jsonl", [], [1000])
    assert comparison["available"] is False
    assert "not found" in comparison["reason"]


# ---------------------------------------------------------------------------
# summary JSON shape + files
# ---------------------------------------------------------------------------
def test_summary_has_the_v410_fast20_schema_and_files_round_trip(tmp_path):
    runs = [make_run(1000 + index, stage_clear=(index != 7)) for index in range(20)]
    options = options_for(tmp_path)
    comparison = fast20.compare_v2h(tmp_path / "missing.jsonl", runs, list(range(1000, 1020)))
    payload = fast20.build_summary(
        runs=runs,
        seeds=list(range(1000, 1020)),
        options=options,
        comparison=comparison,
        preflight={"checked": False},
        generated_at="2026-11-10T00:00:00",
    )
    assert payload["schema"] == "v410-fast20/1"
    assert payload["mode"] == "fast"
    assert payload["generated_at"] == "2026-11-10T00:00:00"
    assert payload["seeds"] == list(range(1000, 1020))
    assert len(payload["runs"]) == 20
    assert payload["summary"]["clears"] == 19
    assert payload["status"] == "passed"
    assert payload["pass"] is True
    assert payload["fast_gate"]["passed"] is True
    assert payload["engine"]["expected_sha256"] == SHA
    for key in ("runs", "summary", "comparison_v2h", "fast_gate", "status", "pass", "engine", "mode", "seeds"):
        assert key in payload

    jsonl_path = fast20.write_jsonl(tmp_path / "out" / "fast20.jsonl", runs, list(range(1000, 1020)))
    summary_path = fast20.write_summary(tmp_path / "out" / "fast20_summary.json", payload)
    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 20
    assert [line["seed"] for line in lines] == list(range(1000, 1020))
    assert json.loads(summary_path.read_text(encoding="utf-8"))["schema"] == "v410-fast20/1"
    # nothing other than the two named evidence files was left behind
    assert sorted(path.name for path in (tmp_path / "out").iterdir()) == ["fast20.jsonl", "fast20_summary.json"]


def test_summary_status_is_partial_when_a_seed_is_missing(tmp_path):
    runs = [make_run(1000 + index) for index in range(19)]
    payload = fast20.build_summary(
        runs=runs,
        seeds=list(range(1000, 1020)),
        options=options_for(tmp_path),
        comparison=fast20.compare_v2h(tmp_path / "missing.jsonl", runs, list(range(1000, 1020))),
        preflight={"checked": False},
    )
    assert payload["status"] == "partial"
    assert payload["pass"] is False


def test_markdown_table_lists_every_seed():
    runs = [make_run(1000 + index, stage_clear=(index < 18)) for index in range(20)]
    payload = fast20.build_summary(
        runs=runs,
        seeds=list(range(1000, 1020)),
        options=fast20.Options(engine=fast20.resolve_engine(ENGINE), expected_sha=SHA),
        comparison={"available": False},
        preflight={"checked": False},
    )
    table = fast20.markdown_table(payload)
    assert table.count("\n| ") == 20
    assert "clears 18/20" in table
    assert "**true**" in table and "false" in table


# ---------------------------------------------------------------------------
# main() end to end (injected runner: no subprocess, no engine)
# ---------------------------------------------------------------------------
def _main_argv(tmp_path: Path, seeds: str, *, extra=()) -> list[str]:
    return [
        "--engine",
        ENGINE,
        "--expected-sha",
        SHA,
        "--seeds",
        seeds,
        "--mode",
        "fast",
        "--workers",
        "3",
        "--tmp-dir",
        str(tmp_path / "run"),
        "--out-jsonl",
        str(tmp_path / "ev" / "fast20.jsonl"),
        "--out-summary",
        str(tmp_path / "ev" / "fast20_summary.json"),
        "--v2h-runs",
        str(tmp_path / "no-v2h.jsonl"),
        "--no-preflight",
        "--quiet",
        *extra,
    ]


def test_main_exit_zero_when_the_gate_passes(tmp_path):
    calls: list[tuple[int, int, str]] = []

    def runner(seed, slot, data_dir):
        calls.append((seed, slot, data_dir))
        return make_run(seed, slot=slot, data_dir=data_dir, stage_clear=(seed < 1018))

    code = fast20.main(_main_argv(tmp_path, "1000-1019"), runner=runner)
    assert code == 0
    payload = json.loads((tmp_path / "ev" / "fast20_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "passed"
    assert payload["summary"]["clears"] == 18
    assert payload["fast_gate"]["min_clears"] == 18
    assert len(calls) == 20
    lines = (tmp_path / "ev" / "fast20.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 20


def test_main_exit_one_when_fast_misses_the_bar(tmp_path):
    def runner(seed, slot, data_dir):
        return make_run(seed, slot=slot, data_dir=data_dir, stage_clear=(seed < 1017))

    code = fast20.main(_main_argv(tmp_path, "1000-1019"), runner=runner)
    assert code == fast20.EXIT_GATE_FAILED == 1
    payload = json.loads((tmp_path / "ev" / "fast20_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "failed"
    assert payload["pass"] is False
    assert payload["fast_gate"]["recommendation"] == "full/v2h"
    assert payload["fast_gate"]["note"] == "fast 未达 18/20，后续应使用完整/v2h 教师"


def test_main_resumes_and_skips_finished_seeds(tmp_path):
    calls: list[int] = []

    def runner(seed, slot, data_dir):
        calls.append(seed)
        return make_run(seed, slot=slot, data_dir=data_dir)

    argv = _main_argv(tmp_path, "1000-1003")
    assert fast20.main(argv, runner=runner) == 0
    assert calls == [1000, 1001, 1002, 1003]
    # second invocation with the same engine+mode must not buy the seeds again
    calls.clear()
    assert fast20.main(argv, runner=runner) == 0
    assert calls == []
    lines = (tmp_path / "ev" / "fast20.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 4  # still exactly one line per seed


def test_main_rejects_a_reversed_seed_range(tmp_path):
    assert fast20.main(_main_argv(tmp_path, "1019-1000"), runner=lambda *a: {}) == fast20.EXIT_NOT_RUN


def test_main_reports_a_missing_seed_as_partial(tmp_path):
    def runner(seed, slot, data_dir):
        # wrong seed in the record: the requested seed never lands in the JSONL
        return make_run(seed, slot=slot, data_dir=data_dir) if seed != 1005 else {"seed": 9999}

    code = fast20.main(_main_argv(tmp_path, "1000-1009"), runner=runner)
    assert code == fast20.EXIT_NOT_RUN
    payload = json.loads((tmp_path / "ev" / "fast20_summary.json").read_text(encoding="utf-8"))
    assert payload["status"] == "partial"
    assert 1005 in payload["summary"]["missing"]
