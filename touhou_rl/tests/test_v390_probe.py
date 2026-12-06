"""Offline unit tests for the E1 correctness probe (A2).

Every number below is fabricated: the point is to pin the *rules* the live run
is judged by, not to measure anything.  Each test names the rule it protects so
a failure says which verdict can no longer be trusted.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from touhou_rl.v390 import probe


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _spans(n: int, value: int = 2) -> list[int]:
    return [value] * n


def _latency_sample(position: int, *, sent: int = 0x15) -> dict:
    """A sample whose mask is first consumed at 1-based ``position``."""
    before = sent & 0x10  # "up" held without focus: not the mask we sent
    observed = [before] * (position - 1) + [sent] * (4 - (position - 1))
    return {"sent": sent, "observed": observed}


def _event(*, t: float, aborts: int, frame: int, decisions: int) -> dict:
    return {
        "t": t,
        "aborts": aborts,
        "frame": frame,
        "pid_ok": True,
        "hold_alive": True,
        "decisions": decisions,
    }


def _clean_events(n: int = 61, *, minutes: float = 30.0, decisions: int = 3600) -> list[dict]:
    step = (minutes * 60.0) / (n - 1)
    return [
        _event(t=index * step, aborts=0, frame=index * 40, decisions=decisions)
        for index in range(n)
    ]


def _continuous_case(
    *,
    death_observed: bool = True,
    deaths_max: int = 5,
    reward_at_death: float | None = -0.998,
    reward_no_death: float | None = 0.002,
    termination: str = "none",
    recorded: bool = True,
) -> dict:
    return {
        "case": "death_continuous",
        "death_observed": death_observed,
        "deaths_max": deaths_max,
        "reward_at_death": reward_at_death,
        "reward_no_death": reward_no_death,
        "termination": termination,
        "recorded": recorded,
    }


def _terminal_case(
    *,
    termination: str = "terminal",
    recorded: bool = True,
    decisions_until_death: int = 152,
) -> dict:
    return {
        "case": "death_terminal",
        "termination": termination,
        "recorded": recorded,
        "decisions_until_death": decisions_until_death,
    }


def _budget_case(
    *, termination: str = "truncated", recorded: bool = True, bootstrap=0.0, reward=0.002
) -> dict:
    return {
        "case": "budget",
        "termination": termination,
        "reward": reward,
        "recorded": recorded,
        "bootstrap": bootstrap,
    }


def _abort_case(*, termination: str = "abort", recorded: bool = False) -> dict:
    return {
        "case": "abort",
        "termination": termination,
        "reward": 0.0,
        "recorded": recorded,
        "bootstrap": None,
    }


def _three_way_cases() -> list[dict]:
    return [
        _continuous_case(),
        _terminal_case(),
        _budget_case(),
        _abort_case(),
    ]


def _displacement_sample(direction: str, latency: int) -> dict:
    """A trial whose motion starts at 1-based ``latency``."""
    moving = {
        "up": [0.0, -4.0],
        "down": [0.0, 4.0],
        "left": [-4.0, 0.0],
        "right": [4.0, 0.0],
    }[direction]
    deltas = [[0.0, 0.0]] * (latency - 1) + [moving] * (5 - (latency - 1))
    return {"direction": direction, "deltas": deltas}


def _snapshot(index: int, **overrides) -> dict:
    row = {
        "restart_index": index,
        "stage": 1,
        "lives": 3.0,
        "bombs": 3.0,
        "power": 0.0,
        "stage_frames": 400 + index,
    }
    row.update(overrides)
    return row


# ---------------------------------------------------------------------------
# frozen constants
# ---------------------------------------------------------------------------
def test_check_names_are_the_frozen_set():
    assert probe.CHECK_NAMES == (
        "step_semantics",
        "action_latency",
        "displacement_latency",
        "frame_span",
        "termination_three_way",
        "restart_consistency",
        "long_run_stability",
    )


def test_probe_period_frames_match_the_contract():
    from touhou_rl.v380.contracts import DEFAULT_PERIOD_FRAMES

    assert probe.PROBE_PERIOD_FRAMES == DEFAULT_PERIOD_FRAMES


def test_control_mask_is_the_seven_gameplay_buttons():
    from touhou_rl import spec

    expected = (
        spec.BTN_SHOOT
        | spec.BTN_BOMB
        | spec.BTN_FOCUS
        | spec.BTN_UP
        | spec.BTN_DOWN
        | spec.BTN_LEFT
        | spec.BTN_RIGHT
    )
    assert probe.CONTROL_MASK == expected


def test_percentile_matches_hand_math():
    assert probe.percentile([], 0.5) == 0.0
    assert probe.percentile([7.0], 0.9) == 7.0
    assert probe.percentile([1.0, 2.0, 3.0, 4.0], 0.5) == pytest.approx(2.5)
    assert probe.percentile([1.0, 2.0, 3.0, 4.0], 0.0) == 1.0
    assert probe.percentile([1.0, 2.0, 3.0, 4.0], 1.0) == 4.0
    assert probe.percentile([4.0, 1.0, 3.0, 2.0], 0.5) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# step semantics
# ---------------------------------------------------------------------------
def test_step_semantics_all_exact_is_ok():
    result = probe.check_step_semantics(_spans(200), 2)
    assert result.name == "step_semantics"
    assert result.ok is True
    assert result.detail["n"] == 200
    assert result.detail["exact"] == 200
    assert result.detail["exact_rate"] == pytest.approx(1.0)
    assert result.detail["max_span"] == 2
    assert result.note == ""


def test_step_semantics_one_five_frame_span_fails():
    result = probe.check_step_semantics(_spans(199) + [5], 2)
    assert result.detail["overshoot_gt_2"] == 1
    assert result.ok is False
    assert "overshoot_gt_2" in result.note


def test_step_semantics_zero_span_fails():
    result = probe.check_step_semantics(_spans(199) + [0], 2)
    assert result.detail["zero"] == 1
    assert result.ok is False


def test_step_semantics_ninety_nine_samples_fails():
    result = probe.check_step_semantics(_spans(99), 2)
    assert result.detail["exact_rate"] == pytest.approx(1.0)
    assert result.ok is False
    assert "n=99" in result.note


def test_step_semantics_exact_rate_at_the_boundary_is_ok():
    # 190 of 200 exactly on the period: exact_rate == 0.95 exactly.
    result = probe.check_step_semantics(_spans(190) + _spans(10, 1), 2)
    assert result.detail["exact_rate"] == pytest.approx(0.95)
    assert result.detail["overshoot_gt_2"] == 0
    assert result.detail["zero"] == 0
    assert result.ok is True


def test_step_semantics_exact_rate_just_below_the_boundary_fails():
    result = probe.check_step_semantics(_spans(189) + _spans(11, 1), 2)
    assert result.detail["exact_rate"] == pytest.approx(0.945)
    assert result.ok is False


def test_step_semantics_two_frame_overshoot_is_tolerated():
    result = probe.check_step_semantics(_spans(198) + [4, 4], 2)
    assert result.detail["overshoot_le_2"] == 2
    assert result.detail["overshoot_gt_2"] == 0
    assert result.ok is True


def test_step_semantics_rejects_a_non_positive_request():
    with pytest.raises(ValueError):
        probe.check_step_semantics(_spans(200), 0)


# ---------------------------------------------------------------------------
# action latency
# ---------------------------------------------------------------------------
def test_action_latency_median_one_is_ok():
    samples = [_latency_sample(1) for _ in range(20)]
    result = probe.check_action_latency(samples)
    assert result.ok is True
    assert result.detail["median"] == pytest.approx(1.0)
    assert result.detail["p90"] == pytest.approx(1.0)
    assert result.detail["unknown"] == 0
    assert result.detail["latency_histogram"] == {"1": 20}


def test_action_latency_median_two_is_ok():
    samples = [_latency_sample(2) for _ in range(20)]
    result = probe.check_action_latency(samples)
    assert result.ok is True
    assert result.detail["median"] == pytest.approx(2.0)


def test_action_latency_median_four_fails():
    samples = [_latency_sample(4) for _ in range(20)]
    result = probe.check_action_latency(samples)
    assert result.detail["median"] == pytest.approx(4.0)
    assert result.ok is False


def test_action_latency_unknown_sample_fails():
    samples = [_latency_sample(1) for _ in range(19)] + [{"sent": 0x15, "observed": [0, 0, 0, 0]}]
    result = probe.check_action_latency(samples)
    assert result.detail["unknown"] == 1
    assert result.detail["n"] == 20
    assert result.ok is False


def test_action_latency_nineteen_samples_fails():
    samples = [_latency_sample(1) for _ in range(19)]
    result = probe.check_action_latency(samples)
    assert result.detail["median"] == pytest.approx(1.0)
    assert result.detail["unknown"] == 0
    assert result.ok is False


def test_action_latency_p90_above_three_fails():
    samples = [_latency_sample(1) for _ in range(17)] + [_latency_sample(4) for _ in range(3)]
    result = probe.check_action_latency(samples)
    assert result.detail["median"] == pytest.approx(1.0)
    assert result.detail["p90"] == pytest.approx(4.0)
    assert result.ok is False


def test_action_latency_a_zero_mask_can_never_be_matched():
    result = probe.check_action_latency([{"sent": 0, "observed": [0, 0, 0, 0]}])
    assert result.detail["unknown"] == 1
    assert result.ok is False


# ---------------------------------------------------------------------------
# displacement latency
# ---------------------------------------------------------------------------
def test_displacement_latency_two_frames_is_ok():
    samples = [
        _displacement_sample(direction, 2)
        for direction in ("up", "down", "left", "right") * 3
    ]
    result = probe.check_displacement_latency(samples)
    assert result.ok is True
    assert result.detail["n"] == 12
    assert result.detail["median"] == pytest.approx(2.0)
    assert result.detail["histogram"] == {"2": 12}
    assert result.detail["no_motion"] == 0
    assert result.detail["skipped"] == 0


def test_displacement_latency_three_frames_is_still_ok():
    samples = [_displacement_sample("up", 3) for _ in range(10)]
    result = probe.check_displacement_latency(samples)
    assert result.detail["median"] == pytest.approx(3.0)
    assert result.ok is True


def test_displacement_latency_median_four_fails():
    samples = [_displacement_sample("up", 4) for _ in range(10)]
    result = probe.check_displacement_latency(samples)
    assert result.detail["median"] == pytest.approx(4.0)
    assert result.ok is False
    assert "outside [1, 3]" in result.note


def test_displacement_latency_no_motion_fails():
    samples = [_displacement_sample("up", 2) for _ in range(9)]
    samples.append({"direction": "up", "deltas": [[0.0, 0.0]] * 4})
    result = probe.check_displacement_latency(samples)
    assert result.detail["n"] == 9
    assert result.detail["no_motion"] == 1
    assert result.ok is False


def test_displacement_latency_skipped_trials_are_counted_not_judged():
    samples = [_displacement_sample("left", 2) for _ in range(10)]
    samples.append({"direction": "down", "skipped": True, "reason": "player_state=2"})
    samples.append({"direction": "right", "skipped": True, "reason": "no room"})
    result = probe.check_displacement_latency(samples)
    assert result.detail["skipped"] == 2
    assert result.detail["n"] == 10
    assert result.detail["no_motion"] == 0
    assert result.ok is True


def test_displacement_latency_needs_ten_samples():
    samples = [_displacement_sample("up", 2) for _ in range(9)]
    result = probe.check_displacement_latency(samples)
    assert result.detail["n"] == 9
    assert result.ok is False


def test_displacement_ignores_motion_in_the_old_direction():
    # The player kept moving up for one frame after "down" was pressed.
    sample = {
        "direction": "down",
        "deltas": [[0.0, -4.0], [0.0, 4.0], [0.0, 4.0], [0.0, 4.0]],
    }
    assert probe.displacement_latency("down", sample["deltas"]) == 2
    assert probe.displacement_latency("up", sample["deltas"]) == 1


def test_displacement_latency_rejects_an_unknown_direction():
    with pytest.raises(ValueError):
        probe.displacement_latency("sideways", [[1.0, 0.0]])


# ---------------------------------------------------------------------------
# frame span
# ---------------------------------------------------------------------------
def test_frame_span_is_descriptive_and_needs_a_hundred_samples():
    short = probe.check_frame_span(_spans(99))
    assert short.ok is False
    full = probe.check_frame_span(_spans(190) + _spans(10, 4))
    assert full.ok is True
    assert full.detail["n"] == 200
    assert full.detail["mean"] == pytest.approx((190 * 2 + 10 * 4) / 200)
    assert full.detail["overshoot_rate"] == pytest.approx(0.05)
    assert full.note == ""


def test_frame_span_histogram_keys_are_stringified_integers():
    result = probe.check_frame_span([2, 2, 3, 4])
    assert result.detail["histogram"] == {"2": 2, "3": 1, "4": 1}
    assert result.detail["p50"] == pytest.approx(2.5)
    assert result.detail["p99"] == pytest.approx(3.97)


# ---------------------------------------------------------------------------
# termination three-way (v2: four cases)
# ---------------------------------------------------------------------------
def test_termination_three_way_all_four_present_is_ok():
    result = probe.check_termination_three_way(_three_way_cases())
    assert result.ok is True
    assert result.detail["errors"] == []
    for name in ("death_continuous", "death_terminal", "budget", "abort"):
        assert result.detail[name]["n"] == 1
    assert result.detail["death_terminal"]["terminations"] == ["terminal"]
    assert result.detail["budget"]["bootstraps"] == [pytest.approx(0.0)]
    assert result.detail["abort"]["recorded"] == [False]


def test_termination_continuous_death_with_none_termination_is_ok():
    # Continuous mode: a death does not end the episode, so 'none' is correct.
    result = probe.check_termination_three_way(_three_way_cases())
    assert result.detail["death_continuous"]["terminations"] == ["none"]
    assert result.detail["death_continuous"]["deaths_max"] == [5]
    assert result.detail["death_continuous"]["penalty"] == [pytest.approx(-1.0)]
    assert result.ok is True


def test_termination_continuous_death_without_a_charged_penalty_fails():
    cases = _three_way_cases()
    cases[0] = _continuous_case(reward_at_death=0.002, reward_no_death=0.002)
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("death penalty" in item for item in result.detail["errors"])


def test_termination_continuous_death_not_observed_fails():
    cases = _three_way_cases()
    cases[0] = _continuous_case(death_observed=False, deaths_max=0)
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("no death observed" in item for item in result.detail["errors"])
    assert any("deaths_max" in item for item in result.detail["errors"])


def test_termination_terminal_case_labelled_none_fails():
    cases = _three_way_cases()
    cases[1] = _terminal_case(termination="none")
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("!= 'terminal'" in item for item in result.detail["errors"])


def test_termination_terminal_case_not_recorded_fails():
    cases = _three_way_cases()
    cases[1] = _terminal_case(recorded=False)
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("terminal row not recorded" in item for item in result.detail["errors"])


def test_termination_three_way_abort_recorded_fails():
    cases = _three_way_cases()
    cases[3] = _abort_case(recorded=True)
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("abort was recorded" in item for item in result.detail["errors"])


def test_termination_three_way_budget_without_bootstrap_fails():
    cases = _three_way_cases()
    cases[2] = _budget_case(bootstrap=None)
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("without bootstrap" in item for item in result.detail["errors"])


def test_termination_three_way_missing_a_case_fails():
    cases = [case for case in _three_way_cases() if case["case"] != "death_terminal"]
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert result.detail["death_terminal"]["n"] == 0
    assert any("missing case: death_terminal" in item for item in result.detail["errors"])


def test_termination_three_way_budget_labelled_none_fails():
    cases = _three_way_cases()
    cases[2] = _budget_case(termination="none")
    result = probe.check_termination_three_way(cases)
    assert result.ok is False
    assert any("!= 'truncated'" in item for item in result.detail["errors"])


# ---------------------------------------------------------------------------
# restart consistency
# ---------------------------------------------------------------------------
def test_restart_consistency_identical_entry_points_is_ok():
    snapshots = [_snapshot(index) for index in range(3)]
    result = probe.check_restart_consistency(snapshots)
    assert result.ok is True
    assert result.detail["n"] == 3
    assert result.detail["varying_fields"] == ["stage_frames"]
    assert result.detail["ranges"]["stage"] == [1, 1]


def test_restart_consistency_lives_change_fails():
    snapshots = [_snapshot(0), _snapshot(1), _snapshot(2, lives=2.0)]
    result = probe.check_restart_consistency(snapshots)
    assert result.ok is False
    assert "lives" in result.detail["varying_fields"]
    assert result.detail["ranges"]["lives"] == [2.0, 3.0]


def test_restart_consistency_stage_frames_may_vary():
    snapshots = [_snapshot(0, stage_frames=400), _snapshot(1, stage_frames=450), _snapshot(2, stage_frames=520)]
    result = probe.check_restart_consistency(snapshots)
    assert result.detail["varying_fields"] == ["stage_frames"]
    assert result.ok is True


def test_restart_consistency_ignores_stage_frames_but_not_stage():
    snapshots = [_snapshot(0), _snapshot(1), _snapshot(2, stage=2)]
    result = probe.check_restart_consistency(snapshots)
    assert result.ok is False
    assert "stage" in result.detail["varying_fields"]


def test_restart_consistency_needs_three_restarts():
    result = probe.check_restart_consistency([_snapshot(0), _snapshot(1)])
    assert result.detail["n"] == 2
    assert result.ok is False


# ---------------------------------------------------------------------------
# long-run stability
# ---------------------------------------------------------------------------
def test_long_run_thirty_clean_minutes_is_ok():
    result = probe.check_long_run_stability(_clean_events(), minutes=30)
    assert result.ok is True
    assert result.detail["minutes"] == 30.0
    assert result.detail["aborts"] == 0
    assert result.detail["pid_mismatch"] == 0
    assert result.detail["hold_dead"] == 0
    assert result.detail["frame_regressions"] == 0
    assert result.detail["decisions"] == 3600
    assert result.detail["decisions_per_s"] == pytest.approx(2.0)


def test_long_run_twenty_nine_point_nine_minutes_fails():
    result = probe.check_long_run_stability(_clean_events(minutes=29.9), minutes=29.9)
    assert result.detail["minutes"] == pytest.approx(29.9)
    assert result.ok is False


def test_long_run_single_abort_fails():
    events = _clean_events()
    events[-1] = _event(t=events[-1]["t"], aborts=1, frame=events[-1]["frame"], decisions=3600)
    result = probe.check_long_run_stability(events, minutes=30)
    assert result.detail["aborts"] == 1
    assert result.ok is False


def test_long_run_frame_regression_fails():
    events = _clean_events()
    events[30] = _event(t=events[30]["t"], aborts=0, frame=10, decisions=1800)
    result = probe.check_long_run_stability(events, minutes=30)
    assert result.detail["frame_regressions"] == 1
    assert result.ok is False


def test_long_run_dead_hold_and_pid_mismatch_are_counted():
    events = _clean_events()
    events[5] = dict(events[5], hold_alive=False)
    events[6] = dict(events[6], pid_ok=False)
    result = probe.check_long_run_stability(events, minutes=30)
    assert result.detail["hold_dead"] == 1
    assert result.detail["pid_mismatch"] == 1
    assert result.ok is False


def test_long_run_without_decisions_fails():
    events = _clean_events(decisions=0)
    result = probe.check_long_run_stability(events, minutes=30)
    assert result.detail["decisions"] == 0
    assert result.detail["decisions_per_s"] == pytest.approx(0.0)
    assert result.ok is False


# ---------------------------------------------------------------------------
# CheckResult / summarise
# ---------------------------------------------------------------------------
def test_check_result_rejects_an_unknown_name():
    with pytest.raises(ValueError):
        probe.CheckResult("nonsense", True, {})


def test_check_result_to_json_round_trip():
    result = probe.CheckResult("frame_span", False, {"n": 1}, "why")
    assert result.to_json() == {
        "name": "frame_span",
        "ok": False,
        "detail": {"n": 1},
        "note": "why",
    }


def test_summarise_lists_the_failed_checks():
    results = [
        probe.check_step_semantics(_spans(200), 2),
        probe.check_step_semantics(_spans(99), 2),
        probe.check_frame_span([2, 2, 2]),
    ]
    payload = probe.summarise(results)
    assert payload["schema"] == 1
    assert payload["all_ok"] is False
    assert payload["failed"] == ["step_semantics", "frame_span"]
    assert [item["name"] for item in payload["checks"]] == [
        "step_semantics",
        "step_semantics",
        "frame_span",
    ]
    assert payload["checks"][1]["ok"] is False


def test_summarise_reports_all_ok_when_every_check_passes():
    payload = probe.summarise(
        [
            probe.check_step_semantics(_spans(200), 2),
            probe.check_restart_consistency([_snapshot(index) for index in range(3)]),
        ]
    )
    assert payload["all_ok"] is True
    assert payload["failed"] == []


# ---------------------------------------------------------------------------
# CLI plumbing: the one injected fault and the wrappers it relies on
# ---------------------------------------------------------------------------
def _load_cli():
    import importlib.util

    path = Path(__file__).resolve().parents[2] / "tools/rl/v390_probe.py"
    spec = importlib.util.spec_from_file_location("v390_probe_cli", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _fake_sample(frame: int):
    import types

    from touhou_rl.v380.provenance import REQUIRED_CHECKS

    telemetry = types.SimpleNamespace(logic_frame=frame)
    state = types.SimpleNamespace(
        gui_input_current=5,
        input_mask=5,
        stage=1,
        lives=3.0,
        bombs=3.0,
        power=0.0,
        stage_frames=frame,
        deaths=0,
    )
    return types.SimpleNamespace(
        ticket=frame,
        telemetry=telemetry,
        state=state,
        checks={name: True for name in REQUIRED_CHECKS},
    )


def test_probe_sampler_injects_exactly_once_at_the_fifth_call():
    cli = _load_cli()

    class _Inner:
        def __init__(self):
            self.frame = 100

        def next(self, timeout=2.0, attempts=8, fail_fast=None):
            self.frame += 1
            return _fake_sample(self.frame)

    sampler = cli.ProbeSampler(_Inner(), inject_at=5)
    for _ in range(4):
        sampler.next()
    assert sampler.injection is None
    fifth = sampler.next()
    injected = sampler.injection
    assert injected["check"] == "abort"
    assert injected["at_decision"] == 5
    assert fifth.checks[injected["corrupted"]] is False
    assert sampler.next().checks[injected["corrupted"]] is True
    assert sampler.frames[4]["checks"][injected["corrupted"]] is False
    assert sampler.accepted == 6


def test_abort_on_pixel_error_returns_the_drivers_abort():
    cli = _load_cli()
    from touhou_rl.v380.contracts import Termination
    from touhou_rl.v380.pixels import PixelError

    class _Env:
        last_frame = 4242

        def reset(self):
            return None, 4242

        def step(self, action, frames):
            raise PixelError("failed checks: pixels_frozen")

        def close(self):
            pass

    adapter = cli.AbortOnPixelError(_Env())
    result = adapter.step(9, 2)
    assert result.termination is Termination.ABORT
    assert result.next_frame == 4242
    assert "pixels_frozen" in result.info["reason"]
    assert adapter.aborted is not None


def test_stability_poller_folds_a_relaunch_into_a_monotone_frame_series():
    import time
    import types

    cli = _load_cli()

    class _Fence:
        def __init__(self, pid: int, frame: int) -> None:
            self._pid = pid
            self._frame = frame
            self.ticket = 1
            self.hold_phase = 1

        def header(self):
            return {"pid": self._pid}

        def telemetry(self):
            return types.SimpleNamespace(logic_frame=self._frame)

    class _Session:
        def __init__(self, pid: int) -> None:
            self.pid = pid

    lane = types.SimpleNamespace(
        fence=_Fence(11, 500),
        session=_Session(11),
        sampler=types.SimpleNamespace(accepted=10),
    )
    poller = cli.StabilityPoller(lane, period_frames=2, interval=0.5)
    poller._started = time.perf_counter() - 20.0
    poller._sample()
    poller._sample()
    assert [event["frame"] for event in poller.events] == [500, 500]

    poller.on_restart("begin")
    lane.fence = _Fence(22, 410)
    lane.session = _Session(22)
    poller.on_restart("end")
    poller._sample()
    poller._sample()

    frames = [event["frame"] for event in poller.events]
    assert frames == sorted(frames)
    assert len(poller.relaunches) == 1
    assert all(event["pid_ok"] for event in poller.events)
    assert all(event["hold_alive"] for event in poller.events)
    judged = cli.probe.check_long_run_stability(poller.events, minutes=3)
    assert judged.detail["frame_regressions"] == 0
    assert judged.detail["pid_mismatch"] == 0
    assert judged.ok is False
