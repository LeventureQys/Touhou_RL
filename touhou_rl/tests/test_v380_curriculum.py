"""Curriculum contract tests (W3): admission, grouping, splits, coverage.

The two rules that matter are the ones v3.7.3 did not have: an event must state
what is visible at the decision frame, and it must state the contrast it teaches.
Everything else here protects the split from leaking a group across roles.
"""

from __future__ import annotations

import pytest

from touhou_rl.v380.curriculum import (
    MECHANISMS,
    MIN_EVENT_FRAMES,
    CurriculumError,
    EventRecord,
    assign_splits,
    coverage,
    require_valid,
    review_sheet,
    validate,
)

SHA = "a" * 64


def event(**overrides) -> EventRecord:
    payload = dict(
        event_id="ev-0001",
        replay="Th8_ud3936.rpy",
        replay_sha256=SHA,
        stage=4,
        start_frame=18000,
        end_frame=18400,
        difficulty="Lunatic",
        shot="Youmu",
        mechanism="aimed_burst",
        visible_cues="bullets leave the boss aimed at the player, 40+ frames before arrival",
        should_move="short lateral step after the aim locks",
        should_hold="staying put while the volley is already aimed elsewhere",
        review="reviewed",
        reviewer="reviewer-a",
    )
    payload.update(overrides)
    return EventRecord(**payload)


def test_a_complete_event_is_valid():
    assert event().problems() == []
    require_valid([event()])


def test_event_without_visible_cues_is_refused():
    problems = event(visible_cues="   ").problems()
    assert any("visible_cues" in item for item in problems)


def test_event_without_contrast_is_refused():
    problems = event(should_hold="").problems()
    assert any("contrast" in item for item in problems)


def test_reviewed_event_needs_a_reviewer():
    problems = event(review="reviewed", reviewer="").problems()
    assert any("reviewer" in item for item in problems)


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"start_frame": 200, "end_frame": 200}, "after start_frame"),
        ({"start_frame": 0, "end_frame": MIN_EVENT_FRAMES - 1}, "at least"),
        ({"replay_sha256": "abc"}, "64 hex"),
        ({"mechanism": "laser"}, "unknown mechanism"),
        ({"review": "maybe"}, "unknown review state"),
        ({"stage": -1}, "stage must be"),
        ({"event_id": ""}, "event_id"),
    ],
)
def test_field_problems_are_named(overrides, fragment):
    assert any(fragment in item for item in event(**overrides).problems())


def test_overlapping_windows_in_the_same_group_are_refused():
    first = event(event_id="a", start_frame=1000, end_frame=1400)
    second = event(event_id="b", start_frame=1300, end_frame=1700)
    problems = validate([first, second])
    assert any("overlap" in item for item in problems)


def test_overlap_across_different_replays_is_fine():
    first = event(event_id="a", start_frame=1000, end_frame=1400)
    second = event(event_id="b", replay="other.rpy", replay_sha256="b" * 64,
                   start_frame=1000, end_frame=1400)
    assert validate([first, second]) == []


def test_duplicate_ids_are_refused():
    problems = validate([event(), event()])
    assert any("duplicate event_id" in item for item in problems)


def test_splits_are_group_disjoint_and_deterministic():
    import hashlib

    events = []
    for replay_index in range(6):
        digest = hashlib.sha256(f"replay-{replay_index}".encode()).hexdigest()
        for stage in range(2):
            for window in range(2):
                start = 1000 + 500 * window
                events.append(
                    event(
                        event_id=f"r{replay_index}-s{stage}-w{window}",
                        replay=f"r{replay_index}.rpy",
                        replay_sha256=digest,
                        stage=stage,
                        start_frame=start,
                        end_frame=start + 400,
                    )
                )
    first = assign_splits(events)
    second = assign_splits(list(reversed(events)))
    assert first == second  # order independent

    ids = {role: set(value) for role, value in first.items()}
    assert not (ids["train"] & ids["valid"])
    assert not (ids["train"] & ids["test"])
    assert not (ids["valid"] & ids["test"])
    assert sum(len(value) for value in first.values()) == len(events)

    by_id = {item.event_id: item for item in events}
    for role, members in first.items():
        groups = {by_id[member].group for member in members}
        other = {by_id[member].group for other_role, mem in first.items()
                 if other_role != role for member in mem}
        assert not (groups & other), f"{role} shares a group with another role"


def test_splits_need_three_groups():
    events = [event(event_id=f"e{i}", start_frame=1000 + 400 * i, end_frame=1400 + 400 * i)
              for i in range(3)]
    with pytest.raises(CurriculumError, match="at least 3"):
        assign_splits(events)


def test_fractions_must_sum_to_one():
    events = [event(event_id=f"e{i}", replay=f"r{i}.rpy", replay_sha256=f"{i:064x}",
                    start_frame=0, end_frame=400) for i in range(3)]
    with pytest.raises(CurriculumError, match="sum to 1"):
        assign_splits(events, fractions=(0.5, 0.5, 0.5))


def test_coverage_reports_gaps():
    events = [event(), event(event_id="b", start_frame=2000, end_frame=2400,
                             mechanism="recovery", review="draft", reviewer="")]
    report = coverage(events)
    assert report["events"] == 2
    assert report["groups"] == 1
    assert report["reviewed"] == 1
    assert report["byMechanism"] == {"aimed_burst": 1, "recovery": 1}
    assert "wide_wall" in report["missingMechanisms"]
    assert set(MECHANISMS) - set(report["byMechanism"]) == set(report["missingMechanisms"])


def test_review_sheet_is_a_stable_table():
    sheet = review_sheet([event()])
    text = sheet.as_markdown()
    assert "| event |" in text
    assert "ev-0001" in text
    assert "18000–18400" in text
    assert "aimed_burst" in text
