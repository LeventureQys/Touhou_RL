"""Timing decomposition tests for v3.9.0 A3 (no game, no torch).

The point of these tests is that a throughput report can be wrong in ways that
still look plausible: a proxy that returns a copy, a missing render component
counted as zero time, a negative `sample` caused by two clocks disagreeing, a
percentile that only works for large n.  Each of those is pinned here.

Every time-related assertion injects a fake clock, so the numbers are exact and
the tests cannot become flaky on a loaded machine.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from touhou_rl.v380.contracts import Termination
from touhou_rl.v380.fence_env import FenceStepEnv
from touhou_rl.v380.provenance import REQUIRED_CHECKS
from touhou_rl.v390.timing import (
    PHASES,
    PhaseTimer,
    TimedKeyboard,
    TimedSampler,
    decisions_per_s,
    extrapolate,
    hold_last_us,
    phase_share,
)


# ---------------------------------------------------------------------------
# fakes
# ---------------------------------------------------------------------------
def sequence_clock(*ticks: float):
    """A clock that returns ``ticks`` in order and fails loudly when exhausted."""
    values = list(ticks)
    state = {"index": 0}

    def clock() -> float:
        index = state["index"]
        if index >= len(values):
            raise AssertionError(f"clock read {index + 1} times, only {len(values)} ticks given")
        state["index"] = index + 1
        return values[index]

    return clock


class FakeTelemetry:
    def __init__(self, *, hold_last_us=1_000, logic_frame=10, input_mask=0):
        self.logic_frame = logic_frame
        self.input_mask = input_mask
        self.hold_last_us = hold_last_us


class FakeSample:
    def __init__(self, *, telemetry=..., ticket=1, pixels=b"px"):
        self.ticket = ticket
        if telemetry is not ...:
            self.telemetry = telemetry
        self.pixels = pixels
        self.checks = {name: True for name in REQUIRED_CHECKS}


class FakeSampler:
    def __init__(self, sample=None):
        self.sample = sample if sample is not None else FakeSample()
        self.calls = 0
        self.timeouts: list = []

    def next(self, timeout=2.0):
        self.calls += 1
        self.timeouts.append(timeout)
        return self.sample


class FakeKeyboard:
    def __init__(self):
        self.history: list[set[str]] = []
        self.released = 0

    def set_keys(self, keys):
        self.history.append(set(keys))
        return "set"

    def release_all(self):
        self.released += 1
        return "released"

    def tap(self, name, hold_s=0.06):
        return (name, hold_s)


class FakeState:
    lives = 3
    supervisor_state = 2
    is_demo = False
    player_state = 0


class FakeSession:
    def __init__(self):
        self.keyboard = FakeKeyboard()


def make_step_sample(frame: int) -> FakeSample:
    sample = FakeSample(telemetry=FakeTelemetry(logic_frame=frame), ticket=frame + 1)
    sample.state = FakeState()
    return sample


# ---------------------------------------------------------------------------
# PhaseTimer.add
# ---------------------------------------------------------------------------
def test_add_rejects_unknown_phase_and_writes_nothing():
    timer = PhaseTimer()
    with pytest.raises(ValueError):
        timer.add("rendering", 1.0)
    assert timer.total_us() == 0.0
    assert all(values == [] for values in timer.as_samples().values())


def test_add_rejects_negative_duration():
    timer = PhaseTimer()
    with pytest.raises(ValueError):
        timer.add("render", -1.0)
    assert timer.as_samples()["render"] == []


def test_add_rejects_non_finite_duration():
    timer = PhaseTimer()
    with pytest.raises(ValueError):
        timer.add("sample", float("nan"))
    with pytest.raises(ValueError):
        timer.add("sample", float("inf"))


def test_as_samples_returns_a_copy():
    timer = PhaseTimer()
    timer.add("render", 5.0)
    snapshot = timer.as_samples()
    snapshot["render"].append(99.0)
    assert timer.as_samples()["render"] == [5.0]


# ---------------------------------------------------------------------------
# PhaseTimer.summary percentiles
# ---------------------------------------------------------------------------
def test_summary_reports_every_phase_with_zeroes_when_empty():
    summary = PhaseTimer().summary()
    assert set(summary) == set(PHASES)
    for phase in PHASES:
        assert summary[phase] == {
            "n": 0,
            "total_us": 0.0,
            "mean_us": 0.0,
            "p50_us": 0.0,
            "p90_us": 0.0,
            "p99_us": 0.0,
        }


def test_summary_percentiles_for_one_sample():
    timer = PhaseTimer()
    timer.add("sample", 1234.0)
    row = timer.summary()["sample"]
    assert row["n"] == 1
    assert row["total_us"] == pytest.approx(1234.0)
    assert row["mean_us"] == pytest.approx(1234.0)
    assert row["p50_us"] == pytest.approx(1234.0)
    assert row["p90_us"] == pytest.approx(1234.0)
    assert row["p99_us"] == pytest.approx(1234.0)


def test_summary_percentiles_for_two_samples():
    timer = PhaseTimer()
    timer.add("inference", 1.0)
    timer.add("inference", 3.0)
    row = timer.summary()["inference"]
    assert row["n"] == 2
    assert row["mean_us"] == pytest.approx(2.0)
    # nearest rank: p50 -> ceil(0.5*2) = 2 ... clamped to rank 1 -> the lower one
    assert row["p50_us"] == pytest.approx(1.0)
    assert row["p90_us"] == pytest.approx(3.0)
    assert row["p99_us"] == pytest.approx(3.0)


def test_summary_percentiles_for_hundred_samples_are_order_insensitive():
    timer = PhaseTimer()
    # feed 1..100 in a scrambled order: percentiles must not depend on arrival order
    order = list(range(1, 101))
    order.sort(key=lambda value: (value * 37) % 101)
    for value in order:
        timer.add("update", float(value))
    row = timer.summary()["update"]
    assert row["n"] == 100
    assert row["total_us"] == pytest.approx(5050.0)
    assert row["mean_us"] == pytest.approx(50.5)
    assert row["p50_us"] == pytest.approx(50.0)
    assert row["p90_us"] == pytest.approx(90.0)
    assert row["p99_us"] == pytest.approx(99.0)


def test_total_us_sums_every_phase_and_totals_are_incremental():
    timer = PhaseTimer()
    timer.add("render", 10.0)
    timer.add("sample", 20.0)
    timer.add("keyboard", 0.5)
    assert timer.total_us() == pytest.approx(30.5)
    totals = timer.totals()
    assert set(totals) == set(PHASES)
    assert totals["render"] == pytest.approx(10.0)
    assert totals["overhead"] == pytest.approx(0.0)


# ---------------------------------------------------------------------------
# TimedSampler
# ---------------------------------------------------------------------------
def test_timed_sampler_returns_the_same_object():
    sample = FakeSample()
    sampler = FakeSampler(sample)
    proxy = TimedSampler(sampler, PhaseTimer(), clock=sequence_clock(0.0, 0.001))
    returned = proxy.next(timeout=1.5)
    assert returned is sample
    assert sampler.timeouts == [1.5]


def test_timed_sampler_splits_render_from_sample():
    timer = PhaseTimer()
    sample = FakeSample(telemetry=FakeTelemetry(hold_last_us=1_000))
    proxy = TimedSampler(FakeSampler(sample), timer, clock=sequence_clock(0.0, 0.004))
    proxy.next(timeout=1.0)
    assert timer.as_samples()["render"] == [pytest.approx(1_000.0)]
    assert timer.as_samples()["sample"] == [pytest.approx(3_000.0)]
    assert proxy.missing_render == 0
    assert proxy.implausible_render == 0


def test_timed_sampler_counts_missing_render_and_keeps_sample_non_negative():
    timer = PhaseTimer()
    sample = FakeSample(telemetry=FakeTelemetry(hold_last_us=None))
    proxy = TimedSampler(FakeSampler(sample), timer, clock=sequence_clock(0.0, 0.002))
    proxy.next()
    assert proxy.missing_render == 1
    assert timer.as_samples()["render"] == [0.0]
    # the whole tick is attributed to sample when render is unknown, never negative
    assert timer.as_samples()["sample"] == [pytest.approx(2_000.0)]
    assert hold_last_us(sample) is None


def test_timed_sampler_treats_negative_hold_as_missing():
    timer = PhaseTimer()
    sample = FakeSample(telemetry=FakeTelemetry(hold_last_us=-5))
    proxy = TimedSampler(FakeSampler(sample), timer, clock=sequence_clock(0.0, 0.001))
    proxy.next()
    assert proxy.missing_render == 1
    assert timer.as_samples()["render"] == [0.0]
    assert timer.as_samples()["sample"] == [pytest.approx(1_000.0)]


def test_timed_sampler_counts_sample_as_zero_when_hold_exceeds_elapsed():
    timer = PhaseTimer()
    # the game claims 5 ms of frame work inside a 1 ms measured window
    sample = FakeSample(telemetry=FakeTelemetry(hold_last_us=5_000))
    proxy = TimedSampler(FakeSampler(sample), timer, clock=sequence_clock(0.0, 0.001))
    proxy.next()
    assert proxy.implausible_render == 1
    assert proxy.missing_render == 0
    assert timer.as_samples()["sample"] == [0.0]
    assert timer.as_samples()["render"] == [pytest.approx(1_000.0)]
    assert all(value >= 0.0 for value in timer.totals().values())


def test_timed_sampler_forwards_unknown_attributes():
    sampler = FakeSampler()
    sampler.marker = "inner"
    proxy = TimedSampler(sampler, PhaseTimer(), clock=sequence_clock(0.0, 0.0))
    assert proxy.marker == "inner"


def test_timed_sampler_unknown_attribute_raises_attribute_error():
    proxy = TimedSampler(FakeSampler(), PhaseTimer(), clock=sequence_clock(0.0, 0.0))
    with pytest.raises(AttributeError):
        proxy.definitely_not_there


# ---------------------------------------------------------------------------
# TimedKeyboard
# ---------------------------------------------------------------------------
def test_timed_keyboard_times_set_keys_and_release_all():
    timer = PhaseTimer()
    keyboard = FakeKeyboard()
    proxy = TimedKeyboard(keyboard, timer, clock=sequence_clock(0.0, 0.001, 0.0, 0.003))
    assert proxy.set_keys({"up"}) == "set"
    assert proxy.release_all() == "released"
    assert keyboard.history == [{"up"}]
    assert keyboard.released == 1
    assert timer.as_samples()["keyboard"] == [pytest.approx(1_000.0), pytest.approx(3_000.0)]


def test_timed_keyboard_forwards_other_methods_without_timing_them():
    timer = PhaseTimer()
    proxy = TimedKeyboard(FakeKeyboard(), timer, clock=sequence_clock())
    assert proxy.tap("z", hold_s=0.1) == ("z", 0.1)
    assert timer.as_samples()["keyboard"] == []


def test_timed_keyboard_unknown_attribute_raises_attribute_error():
    proxy = TimedKeyboard(FakeKeyboard(), PhaseTimer(), clock=sequence_clock())
    with pytest.raises(AttributeError):
        proxy.not_a_keyboard_method


# ---------------------------------------------------------------------------
# decisions_per_s / extrapolate / phase_share
# ---------------------------------------------------------------------------
def test_decisions_per_s_divides():
    assert decisions_per_s(30, 2.0) == pytest.approx(15.0)
    assert decisions_per_s(0, 2.0) == pytest.approx(0.0)


@pytest.mark.parametrize("wall_s", [0.0, -1.0, float("nan")])
def test_decisions_per_s_rejects_bad_wall_time(wall_s):
    with pytest.raises(ValueError):
        decisions_per_s(10, wall_s)


def test_decisions_per_s_rejects_negative_decisions():
    with pytest.raises(ValueError):
        decisions_per_s(-1, 1.0)


def test_extrapolate_computes_both_hours():
    result = extrapolate(20.0, budget_decisions=500_000)
    assert result["decisions_per_s"] == pytest.approx(20.0)
    assert result["budget_decisions"] == 500_000
    assert result["hours_for_budget"] == pytest.approx(500_000 / 20.0 / 3600.0)
    assert result["hours_at_target_100"] == pytest.approx(500_000 / 100.0 / 3600.0)
    # 20/s -> ~6.9 h; 100/s -> ~1.4 h
    assert result["hours_for_budget"] == pytest.approx(6.944, abs=1e-3)
    assert result["hours_at_target_100"] == pytest.approx(1.389, abs=1e-3)


@pytest.mark.parametrize("rate", [0.0, -3.0, float("nan")])
def test_extrapolate_rejects_non_positive_rate(rate):
    with pytest.raises(ValueError):
        extrapolate(rate, budget_decisions=500_000)


def test_extrapolate_rejects_empty_budget():
    with pytest.raises(ValueError):
        extrapolate(20.0, budget_decisions=0)


def test_phase_share_normalises_to_one():
    share = phase_share({"render": 3.0, "sample": 1.0, "inference": 4.0})
    assert set(share) == set(PHASES)
    assert sum(share.values()) == pytest.approx(1.0)
    assert share["render"] == pytest.approx(0.375)
    assert share["sample"] == pytest.approx(0.125)
    assert share["overhead"] == pytest.approx(0.0)


def test_phase_share_rejects_zero_total_instead_of_producing_nan():
    with pytest.raises(ValueError):
        phase_share({})
    with pytest.raises(ValueError):
        phase_share({phase: 0.0 for phase in PHASES})
    with pytest.raises(ValueError):
        phase_share({"render": -1.0, "sample": 2.0})


# ---------------------------------------------------------------------------
# transparency inside the real FenceStepEnv
# ---------------------------------------------------------------------------
def test_proxies_are_transparent_inside_fence_step_env():
    """The proxies must not disturb the stepping environment's own accounting."""
    timer = PhaseTimer()
    samples = [make_step_sample(100), make_step_sample(101), make_step_sample(102)]

    class SequencedSampler:
        def __init__(self):
            self.index = 0
            self.returned = []

        def next(self, timeout=2.0):
            sample = samples[self.index]
            self.index += 1
            self.returned.append(id(sample))
            return sample

    raw_sampler = SequencedSampler()
    session = FakeSession()
    env = FenceStepEnv(
        session,
        fence=None,
        sampler=TimedSampler(raw_sampler, timer),
        period_frames=2,
        task=None,
    )
    session.keyboard = TimedKeyboard(session.keyboard, timer)

    observation, frame = env.reset()
    assert frame == 100
    result = env.step(0, 2)

    assert result.termination is Termination.NONE
    assert result.info["advancedFrames"] == 2
    assert raw_sampler.index == 3
    # every sample was timed as one render/sample pair, the keys once
    assert len(timer.as_samples()["render"]) == 3
    assert len(timer.as_samples()["sample"]) == 3
    assert len(timer.as_samples()["keyboard"]) == 1
    assert len(session.keyboard.history) == 1
    assert timer.totals()["render"] >= 0.0 and timer.totals()["sample"] >= 0.0
    assert observation.pixels_same_frame is True

    env.close()
    assert len(timer.as_samples()["keyboard"]) == 2  # release_all is timed too
    assert set(timer.totals()) == set(PHASES)


# ---------------------------------------------------------------------------
# CLI gates: the A2 precondition by check name, and the run directory chain
#
# These live here because they gate the same deliverable as the timings: a
# throughput number produced on an unverified environment, or inside a run
# directory that lost its identity chain, is not citable.  Run
# a3-20261106-100741 lost that chain and started before A2 had verified the
# environment (problem list Q-19); each of those two failures is pinned below.
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[2]


def _load_cli():
    """The A3 tool, loaded by path (it is a script, not an importable package)."""
    import importlib.util

    path = ROOT / "tools/rl/v390_throughput.py"
    spec = importlib.util.spec_from_file_location("v390_throughput_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _report(*checks: tuple[str, bool]) -> dict:
    return {
        "schema": 1,
        "stage": "E1",
        "substage": "A2",
        "checks": [{"name": name, "ok": ok} for name, ok in checks],
        "all_ok": all(ok for _, ok in checks),
        "failed": [name for name, ok in checks if not ok],
    }


ALL_FIVE = (
    ("step_semantics", True),
    ("action_latency", True),
    ("frame_span", True),
    ("termination_three_way", True),
    ("restart_consistency", True),
)


def test_correctness_gate_accepts_all_five_named_checks():
    cli = _load_cli()
    gate = cli.correctness_gate([("a2-20261106-100643", _report(*ALL_FIVE))])
    assert gate["ok"] is True
    assert gate["missing"] == [] and gate["failed"] == []
    assert {name: entry["source"] for name, entry in gate["table"].items()} == {
        name: "a2-20261106-100643" for name, _ in ALL_FIVE
    }


def test_correctness_gate_names_the_missing_check():
    cli = _load_cli()
    four = [item for item in ALL_FIVE if item[0] != "frame_span"]
    gate = cli.correctness_gate([("a2-20261106-101103", _report(*four))])
    assert gate["ok"] is False
    assert gate["missing"] == ["frame_span"]
    assert gate["failed"] == []
    assert "frame_span: MISSING" in cli.describe_gate(gate)


def test_correctness_gate_refuses_all_ok_report_that_ran_two_checks():
    """The incident: all_ok=true is not a verdict about the checks that never ran."""
    cli = _load_cli()
    payload = _report(("action_latency", True), ("restart_consistency", True))
    assert payload["all_ok"] is True and payload["failed"] == []
    gate = cli.correctness_gate([("a2-20261106-100643", payload)])
    assert gate["ok"] is False
    assert gate["missing"] == [
        "step_semantics",
        "frame_span",
        "termination_three_way",
    ]


def test_correctness_gate_merges_two_reports():
    cli = _load_cli()
    newer = _report(("step_semantics", True), ("action_latency", True))
    older = _report(("frame_span", True), ("termination_three_way", True),
                    ("restart_consistency", True))
    gate = cli.correctness_gate([("a2-new", newer), ("a2-old", older)])
    assert gate["ok"] is True
    assert gate["table"]["frame_span"]["source"] == "a2-old"
    assert gate["table"]["step_semantics"]["source"] == "a2-new"


def test_correctness_gate_prefers_the_newest_report_for_a_duplicate_name():
    cli = _load_cli()
    newer = _report(("frame_span", True))
    older = _report(("frame_span", False))
    gate = cli.correctness_gate([("a2-new", newer), ("a2-old", older)])
    assert gate["table"]["frame_span"] == {"ok": True, "source": "a2-new"}


def test_correctness_gate_reports_a_named_check_that_failed():
    cli = _load_cli()
    checks = [
        (name, False) if name == "frame_span" else (name, True) for name, _ in ALL_FIVE
    ]
    gate = cli.correctness_gate([("a2-new", _report(*checks))])
    assert gate["ok"] is False
    assert gate["failed"] == ["frame_span"]
    assert gate["missing"] == []


# ---------------------------------------------------------------------------
# CLI gates: exit code 2 happens before anything is started
# ---------------------------------------------------------------------------
@pytest.fixture
def cli_with_tmp_reports(tmp_path, monkeypatch):
    """The CLI wired to a temporary reports root and to no real environment check."""
    cli = _load_cli()
    reports = tmp_path / "reports"
    reports.mkdir()

    def must_not_run():
        raise AssertionError("an environment check must not run before the A2 gate")

    monkeypatch.setattr(cli, "REPORTS_ROOT", reports)
    monkeypatch.setattr(cli, "run_environment_check", must_not_run)
    # main() imports this from touhou_rl.v380.rig; keep the address table untouched.
    monkeypatch.setattr("touhou_rl.v380.rig.use_fence_addresses", lambda: None)
    return cli, reports


def _write_report(reports: Path, run_id: str, payload: dict) -> Path:
    directory = reports / run_id
    directory.mkdir()
    path = directory / "e1-correctness.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_main_exits_2_and_names_the_missing_check(cli_with_tmp_reports, tmp_path, capsys):
    cli, reports = cli_with_tmp_reports
    four = [item for item in ALL_FIVE if item[0] != "frame_span"]
    _write_report(reports, "a2-20261106-101103", _report(*four))
    code = cli.main(
        ["--out", str(tmp_path / "out"), "--run-dir", str(tmp_path / "run"),
         "--device", "cpu", "--minutes", "30"]
    )
    assert code == 2
    stderr = capsys.readouterr().err
    assert "frame_span" in stderr and "missing" in stderr


def test_main_exits_2_on_all_ok_report_with_two_checks(
    cli_with_tmp_reports, tmp_path, capsys
):
    cli, reports = cli_with_tmp_reports
    payload = _report(("action_latency", True), ("restart_consistency", True))
    _write_report(reports, "a2-20261106-100643", payload)
    code = cli.main(
        ["--out", str(tmp_path / "out"), "--run-dir", str(tmp_path / "run"),
         "--device", "cpu", "--minutes", "30"]
    )
    assert code == 2
    stderr = capsys.readouterr().err
    assert "step_semantics" in stderr and "termination_three_way" in stderr
    assert not (tmp_path / "run").exists()
    assert not (tmp_path / "out").exists()


def test_main_accepts_five_checks_merged_from_two_reports(
    cli_with_tmp_reports, tmp_path, capsys
):
    """With the gate satisfied the run proceeds past it (to the env self-check)."""
    cli, reports = cli_with_tmp_reports
    _write_report(
        reports, "a2-20261106-100643", _report(("step_semantics", True), ("action_latency", True))
    )
    _write_report(
        reports,
        "a2-20261106-101103",
        _report(("frame_span", True), ("termination_three_way", True),
                ("restart_consistency", True)),
    )
    # Stop at the environment self-check: passing the gate is what is under test,
    # and reaching it proves the gate did not reject a complete set.
    def stop_here():
        raise RuntimeError("reached the environment self-check")

    cli.run_environment_check = stop_here
    with pytest.raises(RuntimeError, match="reached the environment self-check"):
        cli.main(
            ["--out", str(tmp_path / "out"), "--run-dir", str(tmp_path / "run"),
             "--device", "cpu", "--minutes", "30"]
        )
    stdout = capsys.readouterr().out
    assert "[correctness]" in stdout
    for name, _ in ALL_FIVE:
        assert name in stdout


# ---------------------------------------------------------------------------
# CLI gates: the run directory's identity chain (AC-14)
# ---------------------------------------------------------------------------
def _make_run_dir(root: Path, *, protocol_bytes: bytes) -> Path:
    run_dir = root / "a3-20261106-100741"
    run_dir.mkdir()
    (run_dir / "identity.json").write_text("{}", encoding="utf-8")
    (run_dir / "commands.jsonl").write_text("", encoding="utf-8")
    (run_dir / "protocol-copy.json").write_bytes(protocol_bytes)
    return run_dir


def test_verify_run_directory_accepts_a_complete_chain(tmp_path):
    cli = _load_cli()
    protocol = tmp_path / "e0-protocol.json"
    protocol.write_bytes(b'{"schema": 1}')
    run_dir = _make_run_dir(tmp_path, protocol_bytes=protocol.read_bytes())
    result = cli.verify_run_directory(run_dir, protocol_path=protocol)
    assert result["files"] == list(cli.RUN_DIR_FILES)
    assert result["protocol_sha256"] == cli.file_sha256(protocol)


@pytest.mark.parametrize("missing", ["identity.json", "commands.jsonl", "protocol-copy.json"])
def test_verify_run_directory_names_the_missing_file(tmp_path, missing):
    cli = _load_cli()
    protocol = tmp_path / "e0-protocol.json"
    protocol.write_bytes(b'{"schema": 1}')
    run_dir = _make_run_dir(tmp_path, protocol_bytes=protocol.read_bytes())
    (run_dir / missing).unlink()
    with pytest.raises(cli.Precondition, match=missing):
        cli.verify_run_directory(run_dir, protocol_path=protocol)


def test_verify_run_directory_rejects_a_protocol_copy_mismatch(tmp_path):
    cli = _load_cli()
    protocol = tmp_path / "e0-protocol.json"
    protocol.write_bytes(b'{"schema": 1}')
    run_dir = _make_run_dir(tmp_path, protocol_bytes=b'{"schema": 1, "edited": true}')
    with pytest.raises(cli.Precondition) as excinfo:
        cli.verify_run_directory(run_dir, protocol_path=protocol)
    message = str(excinfo.value)
    assert cli.file_sha256(protocol) in message
    assert "protocol-copy.json" in message


def test_verify_run_directory_catches_the_chain_being_wiped_after_the_boot(tmp_path):
    """prepare_run_dir(force=True) rmtree's the rig's directory; the chain must survive."""
    cli = _load_cli()
    protocol = tmp_path / "e0-protocol.json"
    protocol.write_bytes(b'{"schema": 1}')
    run_dir = _make_run_dir(tmp_path, protocol_bytes=protocol.read_bytes())
    assert cli.verify_run_directory(run_dir, protocol_path=protocol)
    # what touhou_rl/v380/rig.py -> session.prepare_run_dir(force=True) does
    import shutil

    shutil.rmtree(run_dir)
    run_dir.mkdir()
    (run_dir / "th08.dat").write_text("material", encoding="utf-8")
    with pytest.raises(cli.Precondition, match="identity.json"):
        cli.verify_run_directory(run_dir, protocol_path=protocol)


def test_rig_directory_is_a_child_of_the_run_directory():
    """Guard against re-introducing the layout that deleted the chain in Q-19c."""
    source = (ROOT / "tools/rl/v390_throughput.py").read_text(encoding="utf-8")
    assert "run_dir=session_dir_for(run_dir, attempt)" in source
    cli = _load_cli()
    for attempt in (1, 2, 6):
        assert cli.session_dir_for(Path("R"), attempt).parent == Path("R")


# ---------------------------------------------------------------------------
# CLI gates: exit code 3 for a smoke run (task book §5 V3/V6)
# ---------------------------------------------------------------------------
def _phases_with_samples() -> dict:
    return {phase: {"n": 1} for phase in PHASES}


def test_exit_code_for_smoke_run_is_3_even_when_everything_else_holds():
    cli = _load_cli()
    assert cli.exit_code_for(
        minutes=0.1, stability_ok=True, phases=_phases_with_samples(), stop_reason=None
    ) == 3
    assert cli.exit_code_for(
        minutes=29.9, stability_ok=True, phases=_phases_with_samples(), stop_reason=None
    ) == 3


def test_exit_code_for_a_clean_formal_run_is_0():
    cli = _load_cli()
    assert cli.exit_code_for(
        minutes=30.0, stability_ok=True, phases=_phases_with_samples(), stop_reason=None
    ) == 0


def test_exit_code_for_is_3_when_a_phase_has_no_samples():
    cli = _load_cli()
    phases = _phases_with_samples()
    phases["update"] = {"n": 0}
    assert cli.exit_code_for(
        minutes=30.0, stability_ok=True, phases=phases, stop_reason=None
    ) == 3


def test_exit_code_for_is_3_when_the_run_stopped_early():
    cli = _load_cli()
    assert cli.exit_code_for(
        minutes=30.0,
        stability_ok=True,
        phases=_phases_with_samples(),
        stop_reason="3 consecutive aborts",
    ) == 3


def test_smoke_minutes_makes_the_stability_check_not_ok():
    """`minutes < 30` is refused by the check itself, not only by the exit code."""
    from touhou_rl.v390.probe import check_long_run_stability

    events = [
        {"t": float(index), "aborts": 0, "decisions": index * 10,
         "frame": index * 20, "pid_ok": True, "hold_alive": True}
        for index in range(1, 6)
    ]
    smoke = check_long_run_stability(events, minutes=2.0)
    assert smoke.ok is False
    assert "minutes=" in (smoke.note or "")
    cli = _load_cli()
    assert cli.exit_code_for(
        minutes=2.0,
        stability_ok=bool(smoke.ok),
        phases=_phases_with_samples(),
        stop_reason=None,
    ) == 3


# ---------------------------------------------------------------------------
# CLI gates: boot attempts are retried, and every attempt is preserved
#
# A boot can fail for reasons outside this tool (TH08 does not reach the title
# screen while its window cannot come forward) and one attempt already spends
# three launches.  The next attempt recreates session/, so without these log
# rows the earlier failures become undiagnosable; that is pinned here.
# ---------------------------------------------------------------------------
class _FakeRig:
    def __init__(self, failures: int):
        self.failures = int(failures)
        self.calls = 0

    def boot(self) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise RuntimeError("could not boot th08 after 3 attempts: timeout")


class _SleepSpy:
    def __init__(self):
        self.calls: list[float] = []

    def __call__(self, seconds: float) -> None:
        self.calls.append(seconds)


def test_boot_with_retries_pauses_between_attempts_and_records_each(tmp_path):
    cli = _load_cli()
    notes: list[str] = []
    sleep = _SleepSpy()
    attempt_log = tmp_path / cli.BOOT_ATTEMPT_LOG
    rigs = []

    def make_rig(attempt):
        rig = _FakeRig(failures=2 if len(rigs) < 2 else 0)
        rigs.append(rig)
        return rig

    attempt, rig = cli.boot_with_retries(
        make_rig,
        run_dir=tmp_path,
        notes=notes,
        attempt_log=attempt_log,
        attempts=6,
        sleep=sleep,
    )
    assert attempt == 3 and len(rigs) == 3 and rig is rigs[-1]
    assert sleep.calls == [cli.BOOT_RETRY_SLEEP_S, cli.BOOT_RETRY_SLEEP_S]
    assert len(notes) == 3  # two failure lines plus the recovery line
    assert notes[0].startswith("boot attempt 1 failed at ")
    assert "boot attempt 2 failed at " in notes[1]
    rows = [
        json.loads(line)
        for line in attempt_log.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert [row["attempt"] for row in rows] == [1, 2]
    assert all("timeout" in row["error"] for row in rows)
    # Each attempt gets its own session directory: reusing one would need the
    # previous (still open) rl-session.log deleted, which fails with WinError 32.
    assert [row["session_dir"].rsplit(chr(92), 1)[-1] for row in rows] == [
        "session",
        "session-2",
    ]


def test_boot_with_retries_gives_up_with_the_attempt_count(tmp_path):
    cli = _load_cli()
    notes: list[str] = []
    sleep = _SleepSpy()
    attempt_log = tmp_path / cli.BOOT_ATTEMPT_LOG
    rigs = []

    def make_rig(attempt):
        rig = _FakeRig(failures=99)
        rigs.append(rig)
        return rig

    with pytest.raises(cli.BootFailed) as excinfo:
        cli.boot_with_retries(
            make_rig,
            run_dir=tmp_path,
            notes=notes,
            attempt_log=attempt_log,
            attempts=6,
            sleep=sleep,
        )
    assert len(rigs) == 6 and all(rig.calls == 1 for rig in rigs)
    assert len(sleep.calls) == 5  # no pointless pause after the last attempt
    assert "6 boot attempts failed" in str(excinfo.value)
    assert len(attempt_log.read_text(encoding="utf-8").splitlines()) == 6
    assert cli.EXIT_INCOMPLETE == 3


def test_session_dir_for_keeps_every_attempt_inside_the_run_directory(tmp_path):
    cli = _load_cli()
    assert cli.session_dir_for(tmp_path, 1) == tmp_path / cli.RIG_SESSION_DIR
    assert cli.session_dir_for(tmp_path, 2) == tmp_path / "session-2"
    assert cli.session_dir_for(tmp_path, 2).parent == tmp_path


def test_boot_failed_is_not_a_precondition_so_it_cannot_exit_2():
    cli = _load_cli()
    assert issubclass(cli.BootFailed, RuntimeError)
    assert not issubclass(cli.BootFailed, cli.Precondition)


def test_boot_with_retries_does_not_pause_after_a_first_try_success(tmp_path):
    cli = _load_cli()
    notes: list[str] = []
    sleep = _SleepSpy()
    attempt_log = tmp_path / cli.BOOT_ATTEMPT_LOG
    rig = _FakeRig(failures=0)
    attempt, returned = cli.boot_with_retries(
        lambda index: rig,
        run_dir=tmp_path,
        notes=notes,
        attempt_log=attempt_log,
        attempts=6,
        sleep=sleep,
    )
    assert attempt == 1 and returned is rig
    assert sleep.calls == []
    assert notes == []
    assert not attempt_log.exists()



