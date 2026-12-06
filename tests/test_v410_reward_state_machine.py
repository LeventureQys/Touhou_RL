"""WP06.1 seven-state machine tests (synthetic; no engine, no training).

Every stream below is hand-built per-frame observation data.  The tests pin the
public state path, the explicit transition table, the visible-vs-engine anchor
separation, resource attribution (reset/extend/bomb/death-frame stock move),
unknown handling (no zero-fill, no back-fill) and fail-closed bad input.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from touhou_rl.v410.reward import events as ev
from touhou_rl.v410.reward import labels as lb
from touhou_rl.v410.reward import state_machine as sm

ALIVE_SIGNALS: dict[str, object] = {
    "player_visible": True,
    "player_stable": True,
    "lives": 3,
    "bombs": 3,
}


def obs(frame: int, **overrides: object) -> sm.Observation:
    """An ALIVE-looking observation with overridable fields."""

    payload: dict[str, object] = {"frame": frame, **ALIVE_SIGNALS}
    payload.update(overrides)
    return sm.Observation(**payload)  # type: ignore[arg-type]


def deaths(machine: sm.RewardStateMachine) -> list[ev.EventRecord]:
    return [record for record in machine.events if record.event is ev.RewardEventType.DEATH]


def events_of(machine: sm.RewardStateMachine, event: str) -> list[ev.EventRecord]:
    target = ev.RewardEventType(event)
    return [record for record in machine.events if record.event is target]


def run(machine: sm.RewardStateMachine, frames: list[sm.Observation]) -> list[sm.StepResult]:
    return [machine.step(frame) for frame in frames]


def alive_frames(start: int, count: int, **overrides: object) -> list[sm.Observation]:
    return [obs(start + index, **overrides) for index in range(count)]


# ---------------------------------------------------------------------------
# canonical cycle and explicit transitions
# ---------------------------------------------------------------------------


def test_typical_alive_hit_respawn_alive_cycle() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        obs(0),
        obs(1, hit_visible=True),
        obs(
            2,
            player_visible=False,
            lives=2,
            death_visible=True,
            death_evidence="sprite_vanish",
        ),
        obs(3, player_visible=False, lives=2),
        obs(4, player_visible=False, lives=2),
        obs(5, player_visible=False, lives=2),
        obs(6, player_visible=False, lives=2),
        obs(7, player_visible=False, lives=2),
        # reappears at the bottom and stays stable for 6 frames (frames 8..13)
        obs(8, player_visible=True, player_stable=True, player_at_bottom=True, lives=2),
        obs(9, player_visible=True, player_stable=True, player_at_bottom=True, lives=2),
        obs(10, player_visible=True, player_stable=True, player_at_bottom=True, lives=2),
        obs(11, player_visible=True, player_stable=True, player_at_bottom=True, lives=2),
        obs(12, player_visible=True, player_stable=True, player_at_bottom=True, lives=2),
        obs(13, player_visible=True, player_stable=True, player_at_bottom=True, lives=2),
    ]
    results = run(machine, stream)

    assert results[1].state is sm.RewardState.HIT_PENDING
    assert results[2].state is sm.RewardState.RESPAWN
    assert results[2].subphase == "dying"
    assert results[3].state is sm.RewardState.RESPAWN
    assert results[13].state is sm.RewardState.ALIVE
    assert results[13].subphase is None

    assert [record.event for record in machine.events] == [
        ev.RewardEventType.HIT_PENDING,
        ev.RewardEventType.DEATH,
        ev.RewardEventType.LIFE_LOSS,
        ev.RewardEventType.RESPAWN,
    ]
    death = deaths(machine)[0]
    assert death.predicted_frame == 2
    assert death.evidence_frame == 2
    respawn = events_of(machine, "respawn")[0]
    assert respawn.evidence_frame == 8
    assert respawn.predicted_frame == 13
    assert respawn.visible_latency == 5  # confirmation frames count
    assert len(deaths(machine)) == 1


def test_repeated_death_evidence_during_dying_counts_one_death() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        obs(0),
        obs(1, player_visible=False, lives=2, death_visible=True, death_evidence="sprite_vanish"),
        # the dissolve keeps looking like death evidence for a few frames
        obs(2, player_visible=False, lives=2, death_visible=True, death_evidence="sprite_vanish"),
        obs(3, player_visible=False, lives=2, death_visible=True, death_evidence="sprite_vanish"),
    ]
    run(machine, stream)
    assert len(deaths(machine)) == 1
    assert len(events_of(machine, "life_loss")) == 1
    assert machine.state is sm.RewardState.RESPAWN


def test_hud_lives_drop_without_visible_death_is_a_death() -> None:
    machine = sm.RewardStateMachine()
    run(machine, [obs(0), obs(1, lives=2)])
    death = deaths(machine)[0]
    assert death.evidence == "hud_lives_decrement"
    assert death.confidence == ev.EVIDENCE_CONFIDENCE["hud_lives_decrement"]
    assert machine.state is sm.RewardState.RESPAWN
    assert len(events_of(machine, "life_loss")) == 1


def test_transition_table_is_closed_and_only_lists_known_events() -> None:
    contract = sm.state_machine_contract()
    assert contract["states"] == list(sm.STATE_ORDER)
    assert len(contract["states"]) == 7
    assert set(contract["state_priority"]) == set(contract["states"])
    assert contract["subphases"] == {"RESPAWN": ["dying"]}
    known = set(ev.EVENT_VALUES)
    for row in contract["transitions"]:
        assert row["from"] is None or row["from"] in contract["states"]
        assert row["to"] is None or row["to"] in contract["states"]
        assert set(row["emits"]) <= known
    json.dumps(contract)  # the contract must be JSON-serialisable
    assert sm.transition_allowed(sm.RewardState.ALIVE, sm.RewardState.RESPAWN)
    assert not sm.transition_allowed(sm.RewardState.HIT_PENDING, sm.RewardState.STAGE_TRANSITION)
    assert sm.transition_allowed(sm.RewardState.UNKNOWN, sm.RewardState.MENU)


def test_an_unlisted_transition_raises_instead_of_drifting() -> None:
    machine = sm.RewardStateMachine()
    machine.step(obs(0))
    machine.step(obs(1, hit_visible=True))
    assert machine.state is sm.RewardState.HIT_PENDING
    with pytest.raises(sm.IllegalTransition):
        machine._set_state(  # noqa: SLF001 - the table must be enforceable
            sm.RewardState.STAGE_TRANSITION, trigger="not_in_table", frame=2
        )
    assert machine.state is sm.RewardState.HIT_PENDING


# ---------------------------------------------------------------------------
# visible anchor vs engine anchor
# ---------------------------------------------------------------------------


def test_visible_death_anchor_differs_from_the_engine_anchor() -> None:
    machine = sm.RewardStateMachine(allow_engine_oracle=True)
    stream = [
        obs(0),
        obs(1),
        obs(2),
        obs(3),
        obs(4),
        obs(5, engine=sm.EngineObservation(frame_event_flags=0x0004)),  # engine death bit
        obs(6, engine=sm.EngineObservation(frame_event_flags=0x0004)),
        obs(
            7,
            player_visible=False,
            lives=2,
            death_visible=True,
            death_evidence="sprite_vanish",
            engine=sm.EngineObservation(frame_event_flags=0x0004),
        ),
    ]
    run(machine, stream)
    death = deaths(machine)[0]
    assert death.evidence_frame == 7
    assert death.predicted_frame == 7
    assert death.visible_latency == 0
    assert death.offline_engine_frame == 5
    assert death.engine_latency == 2
    assert death.as_dict()["anchor_kind"] == "visible"


def test_engine_truth_is_rejected_without_the_offline_oracle_flag() -> None:
    machine = sm.RewardStateMachine()
    frame = obs(0, engine=sm.EngineObservation(frame_event_flags=0x0004))
    with pytest.raises(sm.EngineOracleForbidden):
        machine.step(frame)
    assert machine.frames == 0


def test_engine_oracle_does_not_change_a_single_prediction() -> None:
    base = [
        obs(0),
        obs(1, hit_visible=True),
        obs(2, player_visible=False, lives=2, death_visible=True, death_evidence="sprite_vanish"),
        obs(3, player_visible=False, lives=2),
        obs(4, player_visible=False, lives=2),
    ]
    with_engine = [
        dataclasses.replace(frame, engine=sm.EngineObservation(frame_event_flags=0x0004))
        if frame.frame >= 1
        else frame
        for frame in base
    ]
    plain = sm.RewardStateMachine()
    audited = sm.RewardStateMachine(allow_engine_oracle=True)
    plain_results = run(plain, base)
    audited_results = run(audited, with_engine)

    def signature(results: list[sm.StepResult]) -> list[tuple]:
        return [
            (
                result.frame,
                result.state.value,
                tuple(record.event.value for record in result.events),
                tuple(record.predicted_frame for record in result.events),
                tuple(record.evidence_frame for record in result.events),
            )
            for result in results
        ]

    assert signature(plain_results) == signature(audited_results)
    assert deaths(plain)[0].offline_engine_frame is None
    assert deaths(audited)[0].offline_engine_frame == 1
    assert plain.transition_log == audited.transition_log


def test_stage_clear_has_two_clocks_and_two_events() -> None:
    config = sm.StateMachineConfig(stage_end_confirm_frames=1000)
    machine = sm.RewardStateMachine(config, allow_engine_oracle=True)
    stream = [obs(frame) for frame in range(5)]
    stream.append(obs(5, stage_visible=True))
    for frame in range(6, 120):
        engine = (
            sm.EngineObservation(frame_event_flags=0x0080)
            if frame >= 100
            else None
        )
        stream.append(obs(frame, stage_visible=True, engine=engine))
    run(machine, stream)

    visible = events_of(machine, "stage_clear_visible")
    engine = events_of(machine, "stage_clear_engine")
    assert len(visible) == 1 and len(engine) == 1
    assert visible[0].evidence_frame == 5
    assert visible[0].anchor_kind is ev.AnchorKind.VISIBLE
    assert engine[0].evidence_frame == 100
    assert engine[0].anchor_kind is ev.AnchorKind.ENGINE
    assert engine[0].evidence == "engine_stage_clear_bit"
    # the engine label is never a second scored stage transition
    scored = ev.scored_event_counts(record.event for record in machine.events)
    assert scored["stage_transition"] == 1
    assert machine.state is sm.RewardState.STAGE_TRANSITION


def test_stage_transition_returns_to_alive_after_the_confirm_window() -> None:
    machine = sm.RewardStateMachine()
    stream = [obs(0)]
    stream.append(obs(1, stage_visible=True))
    for frame in range(2, 7):
        stream.append(obs(frame, stage_visible=False))
    results = run(machine, stream)
    assert results[1].state is sm.RewardState.STAGE_TRANSITION
    assert results[2].state is sm.RewardState.STAGE_TRANSITION
    assert results[6].state is sm.RewardState.ALIVE
    assert len(events_of(machine, "stage_clear_visible")) == 1
    assert events_of(machine, "stage_clear_visible")[0].evidence_frame == 1


# ---------------------------------------------------------------------------
# game over, menus and restart
# ---------------------------------------------------------------------------


def test_retry_panel_is_game_over_and_not_a_menu() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        sm.Observation(
            0,
            lives=0,
            bombs=0,
            game_over_visible=False,
            menu_visible=True,
            menu_kind="retry",
        ),
        sm.Observation(1, lives=0, bombs=0, game_over_visible=False, menu_visible=True, menu_kind="title"),
        sm.Observation(2, lives=0, bombs=0, game_over_visible=False, menu_visible=False),
        sm.Observation(3, lives=0, bombs=0, game_over_visible=False, menu_visible=False),
    ]
    results = run(machine, stream)
    assert results[0].state is sm.RewardState.GAME_OVER
    game_over = events_of(machine, "game_over")
    assert len(game_over) == 1
    assert game_over[0].subtype == "retry"
    assert game_over[0].evidence == "retry_panel"
    # the retry panel is GAME_OVER, not a menu entry
    assert not [record for record in results[0].events if record.event is ev.RewardEventType.MENU_ENTER]
    # the title menu after the terminal panel is a real menu entry
    assert results[1].state is sm.RewardState.MENU
    assert [record.event for record in results[1].events] == [ev.RewardEventType.MENU_ENTER]
    # closing the title menu returns to the terminal panel, not to ALIVE
    assert results[3].state is sm.RewardState.GAME_OVER
    assert [record.event for record in results[3].events] == [ev.RewardEventType.MENU_EXIT]


def test_pause_menu_enters_and_exits_without_events_of_death() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        obs(0),
        obs(1, menu_visible=True, menu_kind="pause"),
        obs(2),
        obs(3),
    ]
    results = run(machine, stream)
    assert results[1].state is sm.RewardState.MENU
    assert results[3].state is sm.RewardState.ALIVE
    assert [record.event for record in machine.events] == [
        ev.RewardEventType.MENU_ENTER,
        ev.RewardEventType.MENU_EXIT,
    ]
    assert deaths(machine) == []


def test_last_life_respawn_timeout_ends_in_game_over() -> None:
    config = sm.StateMachineConfig(w_hit=3, respawn_timeout_frames=10)
    machine = sm.RewardStateMachine(config)
    stream = [obs(0, lives=1, bombs=0)]
    stream.append(
        obs(1, player_visible=False, lives=1, bombs=0, death_visible=True, death_evidence="sprite_vanish")
    )
    for frame in range(2, 12):
        stream.append(obs(frame, player_visible=False, lives=0, bombs=0))
    results = run(machine, stream)
    assert results[1].state is sm.RewardState.RESPAWN
    assert results[11].state is sm.RewardState.GAME_OVER
    game_over = events_of(machine, "game_over")[0]
    assert game_over.evidence == "respawn_timeout_last_life"
    assert game_over.subtype == "last_life_timeout"
    assert game_over.confidence == pytest.approx(0.5)
    assert len(deaths(machine)) == 1


def test_restart_returns_to_alive_and_the_reset_window_is_respected() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        sm.Observation(0, lives=0, bombs=0, game_over_visible=True),
        sm.Observation(1, lives=3, bombs=3, game_over_visible=False, player_visible=True, player_stable=True),
        sm.Observation(2, lives=3, bombs=3, game_over_visible=False, player_visible=True, player_stable=True),
        sm.Observation(3, lives=3, bombs=3, game_over_visible=False, player_visible=True, player_stable=True),
        sm.Observation(4, lives=2, bombs=3, player_visible=True, player_stable=True),
    ]
    results = run(machine, stream)
    assert results[0].state is sm.RewardState.GAME_OVER
    assert results[3].state is sm.RewardState.ALIVE
    assert len(events_of(machine, "restart")) == 1
    # the 0 -> 3 lives jump during GAME_OVER is a reset, not an extend
    assert all(change.cause == "reset" for change in results[1].resource_changes)
    # a lives drop right after the restart is inside the reset window
    assert [change.cause for change in results[4].resource_changes] == ["reset"]
    assert len(deaths(machine)) == 1  # only the terminal-panel last-life death


# ---------------------------------------------------------------------------
# resource attribution
# ---------------------------------------------------------------------------


def test_stage_reset_is_attributed_to_reset_not_death() -> None:
    machine = sm.RewardStateMachine()
    stream = [obs(0, player_visible=True, lives=3, bombs=3, score=1000)]
    stream.append(obs(1, stage_visible=True, score=1000))
    stream.append(obs(2, lives=2, bombs=1, score=0))
    results = run(machine, stream)

    assert results[1].state is sm.RewardState.STAGE_TRANSITION
    assert deaths(machine) == []
    assert events_of(machine, "bomb") == []
    changes = results[2].resource_changes
    assert {change.field for change in changes} == {"lives", "bombs", "score"}
    assert {change.cause for change in changes} == {"reset"}
    assert {record.event for record in results[2].events} == {ev.RewardEventType.RESOURCE_RESET}
    assert results[2].state is sm.RewardState.STAGE_TRANSITION


def test_lives_extend_is_not_a_death_nor_a_reset() -> None:
    machine = sm.RewardStateMachine()
    results = run(machine, [obs(0), obs(1, lives=4)])
    change = results[1].resource_changes[0]
    assert (change.cause, change.event) == ("extend", ev.RewardEventType.RESOURCE_EXTEND)
    assert results[1].events[0].event is ev.RewardEventType.RESOURCE_EXTEND
    assert deaths(machine) == []
    # the next drop is outside the reset window and therefore a death
    results.extend(run(machine, [obs(2, lives=3)]))
    assert deaths(machine)[0].evidence == "hud_lives_decrement"


def test_bomb_stock_move_on_the_death_frame_is_not_a_bomb() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        obs(0, lives=3, bombs=3),
        obs(
            1,
            player_visible=False,
            lives=2,
            bombs=2,
            death_visible=True,
            death_evidence="sprite_vanish",
        ),
    ]
    results = run(machine, stream)
    assert deaths(machine)[0].predicted_frame == 1
    assert events_of(machine, "bomb") == []
    assert events_of(machine, "bomb_stock_move")
    bombs_change = next(change for change in results[1].resource_changes if change.field == "bombs")
    assert bombs_change.cause == "death_frame_stock_move"
    assert bombs_change.event is ev.RewardEventType.BOMB_STOCK_MOVE


def test_bomb_during_hit_pending_confirms_a_death_bomb() -> None:
    config = sm.StateMachineConfig(w_hit=3, w_confirm=5)
    machine = sm.RewardStateMachine(config)
    stream = [
        obs(0, lives=3, bombs=3),
        obs(1, lives=3, bombs=3, hit_visible=True),
        obs(2, lives=3, bombs=2),
        obs(3, lives=3, bombs=2),
        obs(4, lives=3, bombs=2),
        obs(5, lives=3, bombs=2),
        obs(6, lives=3, bombs=2),
        obs(7, lives=3, bombs=2),
    ]
    results = run(machine, stream)
    assert results[1].state is sm.RewardState.HIT_PENDING
    assert results[4].state is sm.RewardState.ALIVE  # W_hit expired without a death
    bomb = events_of(machine, "bomb")[0]
    assert bomb.predicted_frame == 2
    death_bomb = events_of(machine, "death_bomb")[0]
    assert death_bomb.predicted_frame == 7  # bomb frame + W_confirm
    assert death_bomb.evidence_frame == 2
    assert death_bomb.subtype == "death_bomb"
    assert death_bomb.visible_latency == 5
    assert deaths(machine) == []


def test_bomb_outside_hit_pending_is_a_plain_bomb() -> None:
    machine = sm.RewardStateMachine()
    run(machine, [obs(0, bombs=3), obs(1, bombs=2)])
    assert [record.event for record in machine.events] == [ev.RewardEventType.BOMB]
    assert machine.events[0].predicted_frame == 1


# ---------------------------------------------------------------------------
# unknown handling
# ---------------------------------------------------------------------------


def test_unknown_state_never_zero_fills_and_recovers_to_the_held_state() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        obs(0, lives=3, bombs=3),
        sm.Observation(1, observation_valid=False, invalid_reason="black_frame"),
        obs(2, lives=3, bombs=3),
    ]
    results = run(machine, stream)
    assert results[1].state is sm.RewardState.UNKNOWN
    assert results[1].observation_valid is False
    assert results[1].unknown_reason == "black_frame"
    assert results[1].hud_unknown is True
    assert results[1].resource_changes == ()
    assert [record.event for record in results[1].events] == [ev.RewardEventType.UNKNOWN_START]
    assert results[2].state is sm.RewardState.ALIVE
    assert results[2].resource_changes == ()
    assert [record.event for record in results[2].events] == [ev.RewardEventType.UNKNOWN_END]
    assert deaths(machine) == []


def test_partial_hud_keeps_the_state_and_flags_it() -> None:
    machine = sm.RewardStateMachine()
    results = run(machine, [obs(0), obs(1, lives=None)])
    assert results[1].state is sm.RewardState.ALIVE
    assert results[1].hud_unknown is True
    assert results[1].resource_changes == ()
    assert results[1].events == ()


def test_an_unknown_reading_is_not_backfilled_into_a_death() -> None:
    machine = sm.RewardStateMachine()
    stream = [obs(0, lives=3), obs(1, lives=None), obs(2, lives=2)]
    results = run(machine, stream)
    assert results[2].state is sm.RewardState.ALIVE
    assert results[2].resource_changes == ()
    assert results[2].events == ()
    assert deaths(machine) == []


def test_no_signal_frame_enters_unknown() -> None:
    machine = sm.RewardStateMachine()
    results = run(machine, [obs(0), sm.Observation(1)])
    assert results[1].state is sm.RewardState.UNKNOWN
    assert results[1].unknown_reason == "no_observation_signal"


def test_long_alive_segment_has_no_events() -> None:
    machine = sm.RewardStateMachine()
    results = run(machine, alive_frames(0, 600, score=1000))
    assert machine.state is sm.RewardState.ALIVE
    assert machine.events == []
    assert sum(len(result.events) for result in results) == 0
    assert all(result.observation_valid for result in results)
    assert all(result.resource_changes == () for result in results)


# ---------------------------------------------------------------------------
# fail-closed inputs
# ---------------------------------------------------------------------------


def test_malformed_observations_fail_closed() -> None:
    with pytest.raises(sm.ObservationError):
        sm.Observation(-1)
    with pytest.raises(sm.ObservationError):
        sm.Observation(0, lives=7)
    with pytest.raises(sm.ObservationError):
        sm.Observation(0, bombs=9)
    with pytest.raises(sm.ObservationError):
        sm.Observation(0, death_visible=True)  # no evidence class
    with pytest.raises(sm.ObservationError):
        sm.Observation(0, death_evidence="looked_sad")
    with pytest.raises(sm.ObservationError):
        sm.Observation(0, menu_kind="bogus")
    with pytest.raises(sm.ObservationError):
        sm.Observation(0, player_visible=1)  # bool required, not an int
    with pytest.raises(sm.ObservationError):
        sm.StateMachineConfig(w_hit=0)
    with pytest.raises(sm.ObservationError):
        sm.StateMachineConfig(w_hit=100, respawn_timeout_frames=10)


def test_frame_sequence_regressions_and_gaps_fail_closed() -> None:
    machine = sm.RewardStateMachine()
    machine.step(obs(5))
    with pytest.raises(sm.FrameSequenceError):
        machine.step(obs(5))
    with pytest.raises(sm.FrameSequenceError):
        machine.step(obs(4))
    with pytest.raises(sm.FrameSequenceError):
        machine.step(obs(7))
    with pytest.raises(sm.ObservationError):
        machine.step(object())  # type: ignore[arg-type]
    assert machine.frames == 1


def test_unpinned_engine_data_and_bad_configs_are_rejected() -> None:
    with pytest.raises(sm.ObservationError):
        sm.RewardStateMachine(config="fast")  # type: ignore[arg-type]
    with pytest.raises(sm.ObservationError):
        sm.RewardStateMachine(allow_engine_oracle="yes")  # type: ignore[arg-type]
    machine = sm.RewardStateMachine()
    with pytest.raises(sm.EngineOracleForbidden):
        machine.step(obs(0, engine=sm.EngineObservation(frame_event_flags=0x0004)))


# ---------------------------------------------------------------------------
# labels integration
# ---------------------------------------------------------------------------


def test_stream_labels_and_sample_report_round_trip() -> None:
    machine = sm.RewardStateMachine()
    stream = [
        obs(0),
        obs(1, player_visible=False, lives=2, death_visible=True, death_evidence="sprite_vanish"),
        obs(2, player_visible=False, lives=2),
    ]
    rows: list[lb.FrameLabel] = []
    for frame in stream:
        step = machine.step(frame)
        rows.extend(
            lb.labels_from_step(
                step,
                frame,
                trajectory_id="traj-1",
                parent_trajectory_id=None,
                ancestor_id="anc-1",
                split_group="train",
                provenance="annotation",
                anchor_version="anchor-v1",
            )
        )
    assert lb.split_isolation_report(rows, minimum_fractions={})["trajectory_conflicts"] == []
    for row in rows:
        lb.require_frame_label(row)
    report = lb.event_sample_report(rows)
    assert report["frames"] == 3
    assert report["scored_counts"]["death"] == 1
    assert report["negative_labels"] == 2  # frames 0 and 2 produced no event
    death_row = next(row for row in rows if row._event_value() == "death")
    assert death_row.state is sm.RewardState.RESPAWN
    assert death_row.visible_anchor == 1
    assert death_row.engine_anchor is None
