"""WP06.1 event + label contract tests (synthetic; no engine, no training).

The tests are contract tests: they pin the event vocabulary, the two anchor
families, the match window, the 400/536/550 count readings, the label schema, the
trajectory/ancestor isolation rule and the one-shot confirmation seal.  They use
constructed frames only -- nothing launches the game, reads real data or trains.
"""

from __future__ import annotations

import dataclasses
import json

import pytest

from touhou_rl.v410.reward import build_contract
from touhou_rl.v410.reward import events as ev
from touhou_rl.v410.reward import labels as lb
from touhou_rl.v410.reward.state_machine import (
    Observation,
    RewardState,
    RewardStateMachine,
)

SHA = "a" * 64

REQUIRED_EVENTS = {
    "death",
    "death_bomb",
    "bomb",
    "life_loss",
    "stage_clear_visible",
    "stage_clear_engine",
    "game_over",
    "menu_enter",
    "menu_exit",
    "respawn",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------


def make_label(**overrides: object) -> lb.FrameLabel:
    """A schema-valid frame label with overridable fields."""

    payload: dict[str, object] = {
        "frame": 10,
        "state": RewardState.ALIVE,
        "event": None,
        "visible_anchor": None,
        "engine_anchor": None,
        "resource_li": 3,
        "resource_bo": 3,
        "resource_sc": 1_000,
        "provenance": "annotation",
        "trajectory_id": "t0",
        "parent_trajectory_id": None,
        "ancestor_id": "a0",
        "split_group": "train",
        "anchor_version": "anchor-v1",
    }
    payload.update(overrides)
    return lb.FrameLabel(**payload)  # type: ignore[arg-type]


def death_label(**overrides: object) -> lb.FrameLabel:
    payload: dict[str, object] = {
        "event": "death",
        "visible_anchor": 10,
        "engine_anchor": 8,
        "evidence": "sprite_vanish",
        "confidence": 0.95,
    }
    payload.update(overrides)
    return make_label(**payload)


def balanced_split_labels() -> list[lb.FrameLabel]:
    """6 train / 2 dev / 2 confirmation independent trajectories."""

    plan = {
        "train": ("t1", "t2", "t3", "t4", "t5", "t6"),
        "dev": ("t7", "t8"),
        "confirmation": ("t9", "t10"),
    }
    rows: list[lb.FrameLabel] = []
    for split, trajectories in plan.items():
        for index, trajectory in enumerate(trajectories):
            rows.append(
                make_label(
                    frame=index,
                    trajectory_id=trajectory,
                    ancestor_id=f"anc-{trajectory}",
                    split_group=split,
                )
            )
    return rows


def _components() -> dict[str, str]:
    return {
        "touhou_rl/v410/reward/events.py": "1" * 64,
        "touhou_rl/v410/reward/state_machine.py": "2" * 64,
        "touhou_rl/v410/reward/labels.py": "3" * 64,
    }


def make_seal(**overrides: object) -> lb.ConfirmationSeal:
    payload: dict[str, object] = {
        "seal_id": "conf-1",
        "created_at": "2026-11-13T00:00:00+08:00",
        "anchor_version": "anchor-v1",
        "detector_version": "detector-v1",
        "state_machine_version": "wp06.1-state-machine/1",
        "engine_sha256": SHA,
        "component_sha256": _components(),
        "seed_ranges": ("1000-1099",),
        "trajectory_ids": ("c1", "c2"),
        "event_counts": {name: 400 for name in ev.SCORED_EVENT_CLASSES},
    }
    payload.update(overrides)
    return lb.seal_confirmation(**payload)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# event vocabulary and anchors
# ---------------------------------------------------------------------------


def test_event_vocabulary_covers_every_required_event() -> None:
    assert REQUIRED_EVENTS <= set(ev.EVENT_VALUES)
    assert ev.SCORED_EVENT_CLASSES == (
        "death",
        "bomb",
        "stage_transition",
        "game_over",
        "menu",
    )
    reachable = {spec.scored_class for spec in ev.scored_events()}
    assert reachable == set(ev.SCORED_EVENT_CLASSES)
    for spec in ev.scored_events():
        assert spec.anchor_kind is ev.AnchorKind.VISIBLE


def test_visible_and_engine_anchors_are_different_clocks() -> None:
    visible = ev.visible_anchor(10, "sprite_vanish")
    engine = ev.engine_anchor(122, "engine_stage_clear_bit")
    assert visible.kind is ev.AnchorKind.VISIBLE
    assert engine.kind is ev.AnchorKind.ENGINE
    assert visible.frame == 10 and engine.frame == 122
    assert visible.as_dict()["source"] == "annotation"
    assert engine.as_dict()["source"] == "engine_offline"


def test_anchor_evidence_is_validated_per_clock() -> None:
    with pytest.raises(ev.EventContractError):
        ev.visible_anchor(1, "engine_death_bit")
    with pytest.raises(ev.EventContractError):
        ev.engine_anchor(1, "sprite_vanish")
    with pytest.raises(ev.EventContractError):
        ev.visible_anchor(1, "sprite_vanish", source="wishful_thinking")
    with pytest.raises(ev.EventContractError):
        ev.visible_anchor(-1, "sprite_vanish")


def test_death_evidence_priority_matches_the_frozen_order() -> None:
    assert ev.DEATH_EVIDENCE_CLASSES == (
        "sprite_vanish",
        "death_effect",
        "hud_lives_decrement",
        "respawn_only",
    )
    anchor = ev.resolve_death_anchor(
        {
            "sprite_vanish": None,
            "death_effect": 20,
            "hud_lives_decrement": 24,
            "respawn_only": 60,
        }
    )
    assert (anchor.frame, anchor.evidence) == (20, "death_effect")
    with pytest.raises(ev.EventContractError):
        ev.resolve_death_anchor({"sprite_vanish": None, "death_effect": None})


def test_event_truth_cannot_have_a_missing_anchor_without_unobservable() -> None:
    truth = ev.unobservable_truth("death", "occluded_by_boss_effect")
    assert truth.frame is None and truth.unobservable is True
    assert truth.as_dict()["unobservable_reason"] == "occluded_by_boss_effect"
    with pytest.raises(ev.EventContractError):
        ev.EventTruth(event="death", anchor=None)
    with pytest.raises(ev.EventContractError):
        ev.unobservable_truth("death", "")
    visible = ev.event_truth("death", 10, evidence="sprite_vanish")
    assert visible.frame == 10
    engine = ev.engine_event_truth("stage_clear_engine", 122, evidence="engine_stage_clear_bit")
    assert engine.anchor is not None and engine.anchor.kind is ev.AnchorKind.ENGINE


def test_engine_event_frames_use_rising_edges_not_the_level_bit() -> None:
    flags = [0] * 10 + [0x80] * 80 + [0] * 5 + [0x80] * 3
    assert ev.engine_event_frames(flags, "stage_clear_engine") == (10, 95)
    assert len(flags) == 98
    # 79-frame capture of the level bit is one edge, not 79 events.
    assert ev.engine_event_frames([0] + [0x80] * 79, "stage_clear_engine") == (1,)


def test_unknown_engine_frames_do_not_manufacture_edges() -> None:
    flags: list[int | None] = [0, None, 0x0004, 0x0004]
    assert ev.engine_event_frames(flags, "death") == (2,)
    with pytest.raises(ev.EventContractError):
        ev.rising_edges([0x1FFFF], 0x1)


def test_event_record_reports_predicted_time_evidence_frame_and_confidence() -> None:
    record = ev.EventRecord(
        event="death",
        predicted_frame=13,
        evidence_frame=10,
        anchor_kind="visible",
        confidence=0.9,
        evidence="sprite_vanish",
        offline_engine_frame=8,
    )
    assert record.visible_latency == 3
    assert record.engine_latency == 5
    payload = record.as_dict()
    assert payload["predicted_frame"] == 13
    assert payload["evidence_frame"] == 10
    assert payload["confidence"] == 0.9
    assert payload["scored_class"] == "death"
    assert payload["visible_latency"] == 3


def test_event_record_rejects_an_alarm_before_its_own_evidence() -> None:
    with pytest.raises(ev.EventContractError):
        ev.EventRecord(
            event="death",
            predicted_frame=9,
            evidence_frame=10,
            anchor_kind="visible",
            confidence=0.9,
            evidence="sprite_vanish",
        )
    with pytest.raises(ev.EventContractError):
        ev.EventRecord(
            event="death",
            predicted_frame=10,
            evidence_frame=10,
            anchor_kind="visible",
            confidence=1.5,
            evidence="sprite_vanish",
        )


def test_scored_counts_ignore_diagnostics_and_engine_labels() -> None:
    counts = ev.scored_event_counts(
        [
            "death",
            "life_loss",
            "bomb",
            "death_bomb",
            "stage_clear_visible",
            "stage_clear_engine",
            "menu_enter",
            "menu_exit",
            "game_over",
            "respawn",
        ]
    )
    assert counts == {
        "death": 1,
        "bomb": 2,
        "stage_transition": 1,
        "game_over": 1,
        "menu": 1,
    }


# ---------------------------------------------------------------------------
# matching, latency and count conventions
# ---------------------------------------------------------------------------


def test_match_window_is_visible_anchor_forward_only() -> None:
    result = ev.match_events([10, 100], [9, 10, 15, 101])
    assert result.matches == ((10, 10), (100, 101))
    assert result.false_positives == (9, 15)
    assert result.misses == ()
    assert result.window == (0, 10)


def test_a_prediction_before_the_anchor_is_a_false_positive() -> None:
    result = ev.match_events([10], [9])
    assert result.matches == ()
    assert result.misses == (10,)
    assert result.false_positives == (9,)


def test_one_prediction_matches_at_most_one_event() -> None:
    result = ev.match_events([10, 11], [10])
    assert result.matches == ((10, 10),)
    assert result.misses == (11,)
    assert result.false_positives == ()


def test_latency_summary_uses_nearest_rank_p95_and_reports_zero_samples() -> None:
    summary = ev.latency_summary(list(range(10)))
    assert summary["n"] == 10
    assert summary["p95"] == 9  # ceil(0.95*10)-1 = 9
    assert summary["max"] == 9
    empty = ev.latency_summary([])
    assert empty["status"] == "zero_samples"
    assert empty["p95"] is None and empty["median"] is None


def test_latency_gate_never_passes_on_zero_samples() -> None:
    assert ev.latency_gate([0, 1, 2], p95_max=10)["pass"] is True
    assert ev.latency_gate([0, 30], p95_max=10)["pass"] is False
    assert ev.latency_gate([0, 40], p95_max=60, max_allowed=30)["pass"] is False
    zero = ev.latency_gate([], p95_max=10)
    assert zero["pass"] is False and zero["reason"] == "zero_samples"


def test_wilson_conventions_reproduce_the_wp06_numbers() -> None:
    assert ev.wilson_lower_bound(400, 400) == pytest.approx(0.990488, abs=5e-6)
    assert ev.wilson_lower_bound(400, 400, confidence=0.99) == pytest.approx(
        0.986651, abs=5e-6
    )
    assert ev.required_zero_failure_n(0.99) == 381
    assert ev.required_zero_failure_n(0.99, confidence=0.99) == 536
    assert ev.wilson_lower_bound(536, 536, confidence=0.99) >= 0.99
    assert ev.wilson_lower_bound(535, 535, confidence=0.99) < 0.99


def test_proportion_is_explicit_about_zero_samples() -> None:
    zero = ev.proportion(0, 0)
    assert zero["status"] == "zero_samples"
    assert zero["ratio"] is None and zero["lower_bound"] is None
    with pytest.raises(ev.EventContractError):
        ev.wilson_lower_bound(0, 0)
    with pytest.raises(ev.EventContractError):
        ev.proportion(2, 1)


def test_event_count_requirements_freeze_both_readings() -> None:
    requirements = ev.event_count_requirements()
    assert requirements["minimum_events_per_class"] == 400
    assert requirements["recommended_events_per_class"] == 550
    conventions = {row["id"]: row for row in requirements["confidence_conventions"]}
    assert conventions["readme_95_one_sided"]["zero_failure_n"] == 381
    assert conventions["strict_99_confidence"]["zero_failure_n"] == 536
    assert conventions["strict_99_confidence"]["minimum_events"] == 536


def test_event_count_report_separates_the_two_readings_and_zero_samples() -> None:
    report = ev.event_count_report(
        {
            "death": 0,
            "bomb": 400,
            "stage_transition": 536,
            "game_over": 550,
            "menu": 549,
        }
    )
    rows = report["per_class"]
    assert rows["death"]["status"] == "zero_samples"
    assert rows["death"]["meets_readme_95"] is False
    assert rows["bomb"]["status"] == "meets_95_reading_only"
    assert rows["stage_transition"]["status"] == "meets_both_readings"
    assert rows["menu"]["status"] == "meets_both_readings"
    assert rows["game_over"]["status"] == "meets_recommendation"
    assert report["zero_sample_classes"] == ["death"]
    assert report["ok_readme_95"] is False


def test_four_hundred_events_pass_only_the_readme_reading() -> None:
    report = ev.event_count_report({name: 400 for name in ev.SCORED_EVENT_CLASSES})
    assert report["ok_readme_95"] is True
    assert report["ok_strict_99"] is False
    assert report["ok_recommended"] is False


def test_event_count_report_rejects_unknown_scored_classes() -> None:
    with pytest.raises(ev.EventContractError):
        ev.event_count_report({"deaths": 400})


# ---------------------------------------------------------------------------
# frame label schema
# ---------------------------------------------------------------------------


def test_frame_label_round_trip_has_every_required_field() -> None:
    payload = death_label().as_dict()
    assert payload["schema"] == lb.LABEL_SCHEMA
    for field_name in lb.REQUIRED_LABEL_FIELDS:
        assert field_name in payload, field_name
    assert payload["visible_anchor"] == 10
    assert payload["engine_anchor"] == 8
    assert payload["resource_li"] == 3
    assert payload["resource_bo"] == 3
    assert payload["resource_sc"] == 1_000
    assert payload["trajectory_id"] == "t0"
    assert payload["parent_trajectory_id"] is None
    assert payload["split_group"] == "train"


def test_engine_anchor_may_lie_after_the_visible_frame() -> None:
    # The v4.0 stage-clear bit trails the pixel onset by ~112 frames, so an
    # engine anchor later than the labelled frame is legal.
    label = make_label(
        event="stage_clear_visible",
        visible_anchor=10,
        engine_anchor=122,
        evidence="stage_sequence",
    )
    assert lb.validate_frame_label(label) == []


def test_label_rejects_a_visible_anchor_after_its_frame() -> None:
    label = make_label(visible_anchor=11, event="death", evidence="sprite_vanish")
    assert any("later than frame" in error for error in lb.validate_frame_label(label))
    with pytest.raises(lb.LabelContractError):
        label.as_dict()


def test_missing_hud_reading_must_be_flagged_not_zero_filled() -> None:
    unlabelled = make_label(resource_bo=None, hud_unknown=False)
    assert any("hud_unknown" in error for error in lb.validate_frame_label(unlabelled))
    flagged = make_label(resource_bo=None, hud_unknown=True)
    assert lb.validate_frame_label(flagged) == []
    assert flagged.as_dict()["resource_bo"] is None


def test_event_without_any_anchor_fails_closed() -> None:
    label = make_label(event="death", evidence="sprite_vanish")
    assert any("no anchor" in error for error in lb.validate_frame_label(label))


def test_unobservable_label_needs_a_reason_and_no_anchor() -> None:
    missing_reason = make_label(unobservable=True, unobservable_reason="")
    assert any("needs a non-empty reason" in error for error in lb.validate_frame_label(missing_reason))
    anchored = make_label(
        unobservable=True,
        unobservable_reason="occluded",
        visible_anchor=10,
        event="death",
        evidence="sprite_vanish",
    )
    assert any("cannot carry an anchor" in error for error in lb.validate_frame_label(anchored))
    valid = make_label(unobservable=True, unobservable_reason="occluded")
    assert lb.validate_frame_label(valid) == []


def test_label_rejects_bad_split_provenance_and_self_parent() -> None:
    assert lb.validate_frame_label(make_label(provenance="guess")) != []
    assert lb.validate_frame_label(make_label(split_group="test")) != []
    assert lb.validate_frame_label(make_label(parent_trajectory_id="t0")) != []
    assert lb.validate_frame_label(make_label(anchor_version="")) != []


def test_labels_from_step_emits_one_row_per_event_plus_negatives() -> None:
    machine = RewardStateMachine()
    quiet = Observation(0, player_visible=True, player_stable=True, lives=3, bombs=3)
    quiet_step = machine.step(quiet)
    negative = lb.labels_from_step(
        quiet_step,
        quiet,
        trajectory_id="t0",
        parent_trajectory_id=None,
        ancestor_id="a0",
        split_group="train",
        provenance="annotation",
    )
    assert len(negative) == 1 and negative[0].event is None
    lb.require_frame_label(negative[0])

    dying = Observation(
        1,
        player_visible=False,
        lives=2,
        bombs=3,
        death_visible=True,
        death_evidence="sprite_vanish",
    )
    step = machine.step(dying)
    rows = lb.labels_from_step(
        step,
        dying,
        trajectory_id="t0",
        parent_trajectory_id=None,
        ancestor_id="a0",
        split_group="train",
        provenance="annotation",
    )
    assert {row._event_value() for row in rows} == {"death", "life_loss"}
    for row in rows:
        lb.require_frame_label(row)
    death_row = next(row for row in rows if row._event_value() == "death")
    assert death_row.visible_anchor == 1
    assert death_row.state is RewardState.RESPAWN


# ---------------------------------------------------------------------------
# split isolation
# ---------------------------------------------------------------------------


def test_split_isolation_accepts_an_isolated_balanced_split() -> None:
    report = lb.split_isolation_report(balanced_split_labels())
    assert report["ok"] is True, report["failures"]
    assert report["trajectory_counts"] == {"train": 6, "dev": 2, "confirmation": 2}
    assert report["trajectory_fractions"]["train"] == pytest.approx(0.6)
    assert report["empty_splits"] == []
    lb.require_split_isolation(balanced_split_labels())


def test_split_isolation_rejects_an_ancestor_in_two_splits() -> None:
    rows = balanced_split_labels()
    rows.append(
        make_label(
            frame=1,
            trajectory_id="t99",
            ancestor_id="anc-t1",  # already used by a train trajectory
            split_group="dev",
        )
    )
    report = lb.split_isolation_report(rows)
    assert report["ok"] is False
    assert report["ancestor_conflicts"] == ["anc-t1"]
    with pytest.raises(lb.SplitIsolationError):
        lb.require_split_isolation(rows)


def test_split_isolation_rejects_one_trajectory_with_two_ancestors() -> None:
    rows = [
        make_label(frame=0, trajectory_id="t0", ancestor_id="a0", split_group="train"),
        make_label(frame=1, trajectory_id="t0", ancestor_id="a1", split_group="train"),
        make_label(frame=2, trajectory_id="t1", ancestor_id="a2", split_group="dev"),
        make_label(frame=3, trajectory_id="t2", ancestor_id="a3", split_group="confirmation"),
    ]
    report = lb.split_isolation_report(rows, minimum_fractions={})
    assert report["trajectory_conflicts"] == ["t0"]
    assert report["ok"] is False


def test_split_isolation_rejects_an_empty_split() -> None:
    rows = [row for row in balanced_split_labels() if row.split_group != "confirmation"]
    report = lb.split_isolation_report(rows, minimum_fractions={})
    assert report["empty_splits"] == ["confirmation"]
    assert report["ok"] is False
    with pytest.raises(lb.SplitIsolationError):
        lb.require_split_isolation(rows, minimum_fractions={})


def test_split_isolation_rejects_a_split_below_its_minimum_share() -> None:
    plan = {
        "train": ("t1", "t2", "t3", "t4", "t5"),
        "dev": ("t6",),
        "confirmation": ("t7",),
    }
    rows = [
        make_label(
            frame=index,
            trajectory_id=trajectory,
            ancestor_id=f"anc-{trajectory}",
            split_group=split,
        )
        for split, trajectories in plan.items()
        for index, trajectory in enumerate(trajectories)
    ]
    report = lb.split_isolation_report(rows)
    assert report["ok"] is False
    below = {row["split"] for row in report["below_minimum"]}
    assert below == {"dev", "confirmation"}


# ---------------------------------------------------------------------------
# confirmation seal (one-shot)
# ---------------------------------------------------------------------------


def test_confirmation_seal_opens_exactly_once() -> None:
    seal = make_seal()
    assert seal.opened is False and seal.one_shot is True
    lb.require_unopened(seal)
    opened = lb.open_confirmation(
        seal, opened_by="wp06.5", opened_at="2026-11-20T00:00:00+08:00"
    )
    assert opened.opened is True
    assert opened.opened_by == "wp06.5"
    with pytest.raises(lb.ConfirmationSealError):
        lb.open_confirmation(
            opened, opened_by="wp06.5-again", opened_at="2026-11-21T00:00:00+08:00"
        )
    with pytest.raises(lb.ConfirmationSealError):
        lb.require_unopened(opened)


def test_seal_requires_a_frozen_anchor_and_component_hashes() -> None:
    with pytest.raises(lb.ConfirmationSealError):
        make_seal(anchor_version=lb.ANCHOR_VERSION_UNFROZEN)
    with pytest.raises(lb.ConfirmationSealError):
        make_seal(engine_sha256="not-a-sha")
    with pytest.raises(lb.ConfirmationSealError):
        make_seal(component_sha256={"touhou_rl/v410/reward/events.py": SHA})
    with pytest.raises(lb.ConfirmationSealError):
        make_seal(trajectory_ids=())


def test_seal_round_trip_preserves_the_one_shot_flag() -> None:
    seal = lb.open_confirmation(
        make_seal(), opened_by="wp06.5", opened_at="2026-11-20T00:00:00+08:00"
    )
    rebuilt = lb.seal_from_dict(seal.as_dict())
    assert rebuilt.opened is True
    assert rebuilt.opened_by == "wp06.5"
    assert rebuilt.as_dict()["one_shot"] is True
    with pytest.raises(lb.ConfirmationSealError):
        lb.seal_from_dict({"schema": lb.SEAL_SCHEMA})


def test_confirmation_readiness_flags_zero_samples() -> None:
    seal = make_seal(event_counts={"death": 0, "bomb": 400, "stage_transition": 400,
                                   "game_over": 400, "menu": 400})
    readiness = lb.confirmation_readiness(seal)
    assert readiness["ok"] is False
    assert "zero_sample_classes" in readiness["blocking"]
    ready = lb.confirmation_readiness(make_seal())
    assert ready["ok"] is True, ready["blocking"]


def test_confirmation_labels_must_be_independent_and_not_synthetic() -> None:
    seal = make_seal()
    good = [
        make_label(frame=0, trajectory_id="c1", ancestor_id="a1", split_group="confirmation"),
        make_label(frame=1, trajectory_id="c2", ancestor_id="a2", split_group="confirmation"),
    ]
    report = lb.require_confirmation_labels(good, seal)
    assert report["ok"] is True

    synthetic = [*good, make_label(
        frame=2,
        trajectory_id="c2",
        ancestor_id="a2",
        split_group="confirmation",
        provenance="synthetic",
    )]
    with pytest.raises(lb.ConfirmationSealError):
        lb.require_confirmation_labels(synthetic, seal)

    foreign = [*good, make_label(
        frame=2,
        trajectory_id="not-in-seal",
        ancestor_id="a3",
        split_group="confirmation",
    )]
    bad = lb.validate_confirmation_labels(foreign, seal)
    assert bad["ok"] is False
    assert "trajectories_not_in_seal" in bad["failures"]


# ---------------------------------------------------------------------------
# sample accounting
# ---------------------------------------------------------------------------


def test_event_sample_report_counts_positives_negatives_and_readiness() -> None:
    rows = [
        death_label(frame=10),
        death_label(frame=40),
        make_label(frame=11),
        make_label(frame=12, hud_unknown=True, resource_li=None, resource_bo=None),
    ]
    report = lb.event_sample_report(rows)
    assert report["positive_labels"] == 2
    assert report["negative_labels"] == 2
    assert report["frames"] == 4
    assert report["scored_counts"]["death"] == 2
    assert report["scored_counts"]["bomb"] == 0
    assert report["count_readiness"]["per_class"]["death"]["meets_minimum"] is False
    assert report["zero_sample_events"]
    assert report["hud_unknown_labels"] == 1


def test_frame_label_payload_stream_fails_closed_on_the_first_bad_row() -> None:
    good = make_label()
    bad = dataclasses.replace(good, hud_unknown=False, resource_li=None)
    payloads = lb.frame_label_payloads([good])
    assert len(payloads) == 1
    with pytest.raises(lb.LabelContractError):
        lb.frame_label_payloads([good, bad])


def test_label_contract_schema_lists_required_fields() -> None:
    contract = lb.labels_contract()
    for field_name in (
        "frame",
        "state",
        "event",
        "visible_anchor",
        "engine_anchor",
        "resource_li",
        "resource_bo",
        "resource_sc",
        "provenance",
        "trajectory_id",
        "parent_trajectory_id",
        "ancestor_id",
        "split_group",
    ):
        assert field_name in contract["required_fields"]
    assert contract["seal"]["one_shot"] is True
    assert contract["split_minimum_fractions"] == {"train": 0.6, "dev": 0.2, "confirmation": 0.2}


def test_package_contract_renders_and_is_json_serialisable() -> None:
    contract = build_contract(
        component_sha256={"touhou_rl/v410/reward/events.py": SHA},
        validation={"pytest": "synthetic"},
        generated_at="2026-11-13T00:00:00+08:00",
    )
    json.dumps(contract)  # the evidence payload must be JSON-serialisable
    assert contract["schema"] == "v410-wp06-contract/1"
    assert contract["work_package"] == "v4.1.0 WP06.1"
    assert contract["states"]["states"] == [
        "ALIVE",
        "HIT_PENDING",
        "RESPAWN",
        "STAGE_TRANSITION",
        "GAME_OVER",
        "MENU",
        "UNKNOWN",
    ]
    assert any(spec["event"] == "death" for spec in contract["events"]["event_specs"])
    assert contract["events"]["latency"]["visible_p95_max"] == 10
    assert contract["events"]["latency"]["engine_p95_max"] == 30
    assert contract["events"]["latency"]["engine_max"] == 60
    assert contract["labels"]["required_fields"] == list(lb.REQUIRED_LABEL_FIELDS)
    assert contract["validation"] == {"pytest": "synthetic"}
    assert contract["not_claimed"]
    assert "not G410-3 passed" in contract["not_claimed"][0]
    assert contract["commands"]
