"""Verdict tests for the W1 live probe.

The probe itself launches the game, so its pass/fail logic is separated into pure
functions and pinned here.  If the verdict were computed inline in the runner, the
first real run would be the first time the rule was executed -- which is how "it
looked fine" bugs get in.
"""

from __future__ import annotations

import pytest

from touhou_rl.v380.protocol import (
    MAX_FRAMES_PER_DECISION,
    MIN_DECISIONS,
    build_record,
    evaluate_probe,
)


def record(**overrides) -> dict:
    payload = {
        "index": 0,
        "policy": "constant",
        "action": 0,
        "frame": 100,
        "next_frame": 102,
        "frames_advanced": 2,
        "requested_frames": 2,
        "reward": 0.0,
        "termination": "none",
        "player_state": 0,
        "reason": "",
    }
    payload.update(overrides)
    return payload


def good_run(count: int = 3) -> list[dict]:
    return [
        record(index=index, frame=100 + 2 * index, next_frame=102 + 2 * index)
        for index in range(count)
    ]


def test_good_run_passes_and_says_what_it_proved():
    verdict = evaluate_probe(good_run())
    assert verdict.passed is True
    assert all(verdict.checks.values())
    assert any("transition-contract check" in note for note in verdict.notes)


def test_too_few_decisions_fails():
    verdict = evaluate_probe(good_run(MIN_DECISIONS - 1))
    assert verdict.passed is False
    assert verdict.checks["has_enough_decisions"] is False


def test_abort_fails_the_run():
    records = good_run()
    records[1]["termination"] = "abort"
    verdict = evaluate_probe(records)
    assert verdict.passed is False
    assert verdict.checks["no_protocol_abort"] is False


def test_zero_advance_fails():
    records = good_run()
    records[0]["frames_advanced"] = 0
    records[0]["next_frame"] = records[0]["frame"]
    verdict = evaluate_probe(records)
    assert verdict.checks["frames_advanced_positive"] is False


def test_unexpectedly_large_frame_span_fails():
    records = good_run()
    records[0]["frames_advanced"] = MAX_FRAMES_PER_DECISION + 40
    records[0]["next_frame"] = records[0]["frame"] + records[0]["frames_advanced"]
    verdict = evaluate_probe(records)
    assert verdict.checks["frames_advanced_bounded"] is False
    assert any("not under our control" in note for note in verdict.notes)


def test_frame_span_must_match_the_observation_delta():
    records = good_run()
    # Recorded observation says +2 frames, but the game reported +4.
    records[1]["frames_advanced"] = 4
    verdict = evaluate_probe(records)
    assert verdict.checks["observation_matches_frame_span"] is False


def test_dead_player_fails():
    records = good_run()
    records[2]["player_state"] = 2  # dying
    verdict = evaluate_probe(records)
    assert verdict.checks["player_alive"] is False


def test_invulnerable_counts_as_alive_but_is_flagged_weak():
    records = [
        record(index=index, frame=100 + 2 * index, next_frame=102 + 2 * index, player_state=3)
        for index in range(3)
    ]
    verdict = evaluate_probe(records)
    assert verdict.checks["player_alive"] is True
    assert verdict.checks["reached_normal_play"] is False
    assert verdict.passed is False
    assert any("invulnerable" in note for note in verdict.notes)


def test_normal_play_is_required_for_a_pass():
    assert evaluate_probe(good_run()).checks["reached_normal_play"] is True


def test_backwards_clock_fails():
    records = good_run()
    records[2]["frame"] = 90
    verdict = evaluate_probe(records)
    assert verdict.checks["frames_monotonic"] is False


def test_build_record_takes_the_frame_span_from_the_result():
    from touhou_rl.v380 import EnvStepResult, PolicyStep, Termination

    step = PolicyStep(observation=None, action=3, log_prob=0.0, value=0.0,
                      frame=50, episode=0)
    step.attach(
        EnvStepResult(
            next_observation=None,
            next_frame=54,
            frames=4,
            reward=0.5,
            termination=Termination.NONE,
            info={"state": {"player_state": 0}, "termination_reason": ""},
        )
    )
    row = build_record(
        step=step,
        result=step.result,
        action=3,
        requested_frames=2,
        player_state=0,
    )
    assert row["frames_advanced"] == 4  # the game's number, not the request's
    assert row["requested_frames"] == 2
    assert row["frame"] == 50 and row["next_frame"] == 54


def test_build_record_refuses_an_unexecuted_step():
    from touhou_rl.v380 import PolicyStep

    step = PolicyStep(observation=None, action=0, log_prob=0.0, value=0.0,
                      frame=0, episode=0)
    with pytest.raises(ValueError):
        build_record(step=step, result=None, action=0, requested_frames=2, player_state=0)


def test_dry_run_plan_does_not_require_the_game(tmp_path):
    import types

    import tools.rl.v380_live_probe as probe

    args = types.SimpleNamespace(
        out=str(tmp_path / "probe"),
        run_dir=str(tmp_path / "run"),
        difficulty="normal",
        practice_stage=1,
        decisions=3,
        frames=2,
        action=0,
    )
    description = probe.plan(args)
    assert description["decisions"] == 3
    assert description["difficulty"] == "normal"
    assert description["outExists"] is False
    assert description["templateExists"] is True
    assert description["templateExeSha256"]


def test_difficulty_names_map_to_the_spec_constants():
    import tools.rl.v380_live_probe as probe
    from touhou_rl import spec

    assert probe.difficulty_value("normal") == spec.NORMAL == 1
    assert probe.difficulty_value("hard") == spec.HARD
    assert probe.difficulty_value("lunatic") == spec.LUNATIC
    with pytest.raises(SystemExit):
        probe.difficulty_value("nightmare")
