"""Contract tests for the V900-01 action/frame audit.

Every assertion here is the *measured* fact from
:mod:`tools.rl.v900_contract_audit`, including the ones that contradict the
documented contract (candidate 0 == candidate 9, focus ratio 5/9 instead of 1/2,
per-decision displacement not constant, the arena encoder missing focus and
invulnerability).  A test is red only when the audit stops reproducing the
measurement; it is not widened to make a defect disappear.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
for entry in (str(REPO), str(REPO / "tools" / "rl")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

import v900_contract_audit as audit  # noqa: E402
from touhou_rl.training_arena import Arena, Task  # noqa: E402
from touhou_rl.training_arena import scenarios as SC  # noqa: E402


@pytest.fixture(scope="session")
def report() -> dict:
    """The whole audit, computed once: the tests read the same evidence a run writes."""

    return audit.audit()


@pytest.fixture(scope="session")
def vectors(report):
    return report["actions"]


@pytest.fixture(scope="session")
def zero_nine(report):
    return report["zero_nine"]


@pytest.fixture(scope="session")
def focus(report):
    return report["focus"]


@pytest.fixture(scope="session")
def clamp(report):
    return report["clamping"]


@pytest.fixture(scope="session")
def frames(report):
    return report["frames"]


@pytest.fixture(scope="session")
def th08(report):
    return report["th08"]


@pytest.fixture(scope="session")
def fields(report):
    return report["state_fields"]


# ---------------------------------------------------------------------------
# 1. the 18 action directions
# ---------------------------------------------------------------------------
def test_eighteen_actions_exist_with_the_documented_names(vectors):
    rows = vectors["rows"]
    assert len(rows) == 18
    assert [row["cand"] for row in rows] == list(range(18))
    assert [row["focus"] for row in rows] == [0] * 9 + [1] * 9
    assert [row["name"] for row in rows] == list(audit.MOVE_NAMES) * 2


def test_every_direction_is_self_consistent_with_the_y_down_axis(vectors):
    # north = -y, east = +x, south = +y, west = -x, and both diagonals are 45 deg.
    expected = {
        0: (0, 0), 1: (0, -1), 2: (1, -1), 3: (1, 0), 4: (1, 1),
        5: (0, 1), 6: (-1, 1), 7: (-1, 0), 8: (-1, -1),
    }
    for row in vectors["rows"]:
        vx, vy = row["velocity_per_frame"]
        assert (int(np.sign(vx)), int(np.sign(vy))) == expected[row["move"]], row
        if row["move"] % 2 == 0 and row["move"] != 0:
            assert abs(vx) == abs(vy), row
        assert row["direction_self_consistent"] is True, row
    assert vectors["all_directions_self_consistent"] is True
    assert vectors["direction_problems"] == []


def test_opposite_pairs_sum_to_zero(vectors):
    assert len(vectors["opposite_symmetry"]) == 8
    for row in vectors["opposite_symmetry"]:
        assert row["pass"] is True, row
        assert row["sum"] == [0, 0]


def test_per_decision_nominal_is_two_frames_of_the_row(vectors):
    for row in vectors["rows"]:
        assert row["nominal_per_decision"] == [value * 2 for value in row["velocity_per_frame"]]
    assert vectors["axial_component_set"] == {"unfocused": [36], "focused": [20]}
    assert vectors["diagonal_component_set"] == {"unfocused": [25], "focused": [14]}


# ---------------------------------------------------------------------------
# 2. candidate 0 vs candidate 9
# ---------------------------------------------------------------------------
def test_cand_0_and_cand_9_share_the_same_velocity_row(vectors):
    """The known defect, asserted as the measured fact."""

    assert np.array_equal(SC.VELOCITIES[0], SC.VELOCITIES[9])
    assert vectors["rows"][0]["velocity_per_frame"] == [0, 0]
    assert vectors["rows"][9]["velocity_per_frame"] == [0, 0]
    assert vectors["distinct_velocity_count"] == 17
    assert vectors["distinct_velocity_count"] != vectors["distinct_velocity_expected"]
    assert (9, 0) in [tuple(pair) for pair in vectors["duplicate_pairs"]]


def test_cand_0_and_9_trajectories_are_bit_identical(zero_nine):
    """Same seed, same scene, one branch always 0 and one always 9."""

    assert zero_nine["velocity_rows_equal"] is True
    assert len(zero_nine["trajectories"]) >= 8
    for row in zero_nine["trajectories"]:
        assert row["identical"] is True, row
        assert row["first_difference"] is None, row
        assert row["decisions"] >= 1
    assert zero_nine["all_trajectories_identical"] is True

    # The same equality holds when 0 and 9 are interleaved with moving actions.
    assert len(zero_nine["interleaved"]) == 4
    for row in zero_nine["interleaved"]:
        assert row["identical"] is True, row
    assert zero_nine["all_interleaved_identical"] is True

    # And frame by frame, through the per-frame primitive step() calls twice.
    assert len(zero_nine["per_frame"]) == 2
    for row in zero_nine["per_frame"]:
        assert row["identical"] is True, row
        assert row["first_difference"] is None, row
        assert row["frames"] == list(range(1, 9))
        assert len({tuple(position) for position in row["positions"]}) == 1
        assert set(row["outcomes"]) == {0}
    assert zero_nine["all_per_frame_identical"] is True

    # Every physical field agrees; only last_action (and act_hist) can differ.
    after = zero_nine["states_after_one_decision"]
    assert len(after["physical_fields_equal"]) >= 10
    assert all(after["physical_fields_equal"].values())
    assert after["only_last_action_differs"] is True
    assert after["cand_0"]["position"] == after["cand_9"]["position"]
    assert after["cand_0"]["projectiles"] == after["cand_9"]["projectiles"]


def test_the_state_encoder_cannot_tell_cand_0_from_cand_9(zero_nine):
    encoded = zero_nine["encoder"]
    assert encoded is not None, "the v9.0 encoder must be importable on this host"
    assert encoded["equal"] is True
    assert encoded["max_abs_difference"] == 0.0
    assert encoded["features"] == 74


def test_the_arena_geometry_controller_never_emits_cand_9(zero_nine):
    """The smoke script's training labels come from geometry_action."""

    controller = zero_nine["geometry_controller"]
    assert controller["episodes"] == 16
    assert controller["cand_0"] > 0
    assert controller["cand_9"] == 0
    assert controller["cand_9_ever_chosen"] is False
    # The same 16 train seeds the smoke script uses, i.e. the same 1,728 decisions
    # the v9.0 README reports; cand 9 has zero of them.
    assert sum(controller["decision_counts"]) == 1728
    assert controller["decision_counts"][9] == 0


def test_pixels_do_distinguish_0_from_9_by_the_marker(zero_nine):
    """The renderer draws cand>=9 as a point, so pixels leak the focus bit."""

    pixels = zero_nine["pixels"]
    assert pixels["equal"] is False
    assert pixels["differing_pixels"] == 4
    # play is the 4-deep frame stack of the 72x64 playfield.
    assert pixels["total_pixels"] == 4 * SC.PLAY_HEIGHT * SC.PLAY_WIDTH
    assert pixels["total_pixels"] == 18432
    assert pixels["last_action"] == [0, 9]
    assert pixels["act_hist_last"] == [0, 9]


# ---------------------------------------------------------------------------
# 3. focus speed switching
# ---------------------------------------------------------------------------
def test_focus_speeds_per_frame_and_per_decision(focus):
    arena = focus["arena"]
    assert arena["axial_per_frame"] == {"unfocused": 36, "focused": 20}
    assert arena["diagonal_component_per_frame"] == {"unfocused": 25, "focused": 14}
    assert arena["axial_per_decision"] == {"unfocused": 72, "focused": 40}
    assert arena["diagonal_component_per_decision"] == {"unfocused": 50, "focused": 28}
    assert arena["focus_ratio_per_frame"]["axial"] == pytest.approx(5 / 9)
    assert arena["focus_ratio_per_decision"]["axial"] == pytest.approx(5 / 9)
    assert arena["focus_ratio_per_frame"]["diagonal"] == pytest.approx(14 / 25)
    assert arena["per_decision_equals_twice_per_frame"] is True
    assert arena["per_frame_matches_velocity_table"] is True


def test_focus_ratio_does_not_match_the_real_engine(th08, focus):
    """5/9 measured in the arena vs exactly 1/2 recorded from TH08."""

    assert focus["th08"]["available"] is True, focus["th08"].get("reason")
    assert focus["comparison"]["th08_ratios"]["focus_ratio_axial"] == pytest.approx(0.5)
    assert focus["comparison"]["th08_ratios"]["focus_ratio_diagonal"] == pytest.approx(0.5)
    arena_ratio = focus["arena"]["focus_ratio_per_frame"]["axial"]
    assert arena_ratio != pytest.approx(0.5)
    assert focus["comparison"]["focus_ratio_delta_axial"] == pytest.approx(5 / 9 - 0.5)


def test_diagonal_component_is_not_axial_over_sqrt_two(focus):
    arena = focus["arena"]
    assert arena["diagonal_over_axial"]["unfocused"] == pytest.approx(25 / 36)
    assert arena["diagonal_over_axial"]["focused"] == pytest.approx(14 / 20)
    assert arena["diagonal_over_axial"]["unfocused"] < arena["ideal_diagonal_component"]
    assert arena["quantisation_error_vs_sqrt2"]["unfocused"] < 0.0
    # 36 / sqrt(2) = 25.4558 -> stored as 25; 20 / sqrt(2) = 14.1421 -> stored as 14.
    assert arena["ideal_diagonal_component_px"]["unfocused"] > 25.0
    assert arena["ideal_diagonal_component_px"]["focused"] > 14.0
    # TH08 keeps the exact 1/sqrt(2) relationship.
    assert focus["comparison"]["th08_ratios"]["diagonal_over_axial_unfocused"] == pytest.approx(
        1 / np.sqrt(2), rel=1e-6
    )


# ---------------------------------------------------------------------------
# 4. boundary clamping
# ---------------------------------------------------------------------------
def test_clamping_tested_every_action_at_thirteen_positions(clamp):
    assert len(clamp["positions"]) == 13
    assert clamp["combinations_tested"] == 13 * 18
    assert clamp["bounds"] == {"low": [64, 512], "high": [1984, 2192], "span": [1920, 1680]}
    assert clamp["span_px"] == [120.0, 105.0]


def test_center_is_never_clamped_but_edges_and_corners_are(clamp):
    by_name = {row["position"]: row for row in clamp["positions"]}
    assert by_name["center"]["clamped_actions"] == 0
    assert clamp["center_clamped_count"] == 0
    for name in ("low_x", "high_x", "low_y", "high_y"):
        assert by_name[name]["clamped_actions"] > 0, name
    for name in ("corner_low_x_low_y", "corner_high_x_high_y"):
        assert by_name[name]["clamped_actions"] == 10, name
    assert clamp["clamped_combination_count"] == 80
    assert clamp["displacement_constant"] is False


def test_clamped_displacement_matches_the_sequential_clip(clamp):
    assert clamp["sequential_clip_model_holds"] is True
    assert clamp["model_mismatch"] == []
    assert clamp["positions_outside_bounds"] == []
    assert clamp["max_abs_lost_fixed"] == 72
    assert clamp["max_abs_lost_px"] == pytest.approx(4.5)


def test_corner_west_and_idle_are_fully_absorbed(clamp):
    rows = clamp["clamped_rows"]
    corner = next(
        row for row in rows
        if row["position"] == "corner_low_x_low_y" and row["cand"] == 7
    )
    assert corner["nominal_per_decision"] == [-72, 0]
    assert corner["actual_per_decision"] == [0, 0]
    assert corner["lost"] == [-72, 0]
    assert corner["clamped_axes"] == ["x"]

    # Near a wall the clamp is partial, not all-or-nothing.
    near = next(
        row for row in rows
        if row["position"] == "low_x_plus_30" and row["cand"] == 7
    )
    assert near["nominal_per_decision"] == [-72, 0]
    assert near["actual_per_decision"] == [-30, 0]


# ---------------------------------------------------------------------------
# 5. action / frame numbering
# ---------------------------------------------------------------------------
def test_reset_returns_frame_zero(frames):
    assert frames["all_reset_frame_zero"] is True
    assert len(frames["reset"]) == 12
    for row in frames["reset"]:
        assert row["frame"] == 0
        assert row["done"] is False
        assert row["start_matches_episode"] is True


def test_each_step_advances_one_or_two_frames(frames):
    assert frames["all_episode_deltas_in_1_2"] is True
    assert set(frames["episode_step_deltas"]) <= {1, 2}
    assert frames["episode_delta_one_count"] + frames["episode_delta_two_count"] == frames["episode_decisions"]
    assert frames["episode_frame_sequence_head"] == [0, 2, 4, 6, 8, 10, 12, 14]
    assert [row["frame_after"] for row in frames["sample_trace"]] == [0, 2, 4, 6, 8, 10, 12]
    assert all(row.get("delta", 2) == 2 for row in frames["sample_trace"][1:])


def test_first_frame_termination_advances_only_one(frames):
    hit = frames["first_frame_hit"]
    assert hit["delta"] == 1
    assert hit["frame_after"] == hit["frame_before"] + 1
    assert hit["moved_exactly_one_frame"] is True
    assert hit["position_delta"] == hit["velocity_one_frame"] == [0, -36]
    assert hit["terminated"] is True and hit["done"] is True
    assert hit["outcome"] == 1  # Event.HIT


def test_natural_end_runs_two_frames_only_when_both_fit(frames):
    end = frames["end_of_episode"]
    assert end["-2"]["delta"] == 2
    assert end["-2"]["frame_after"] == end["-2"]["duration"]
    assert end["-1"]["delta"] == 1
    assert end["-1"]["frame_after"] == end["-1"]["duration"]
    assert end["-1"]["terminated"] is True


def test_the_action_acts_on_frame_f_plus_1_and_f_plus_2(frames):
    rows = frames["action_acts_on_next_two_frames"]
    assert len(rows) == 18
    for row in rows:
        assert row["equal_to_velocity"] is True, row
        assert row["first_frame_delta"] == row["second_frame_delta"]
        assert row["frame_after_two_frames"] == 4  # started at frame 2
    assert frames["all_actions_act_on_next_two_frames"] is True


def test_a_finished_episode_does_not_advance(frames):
    frozen = frames["frozen_after_end"]
    assert frozen["unchanged"] is True
    assert frozen["frame_after_extra_step"] == frozen["frame_at_end"]


def test_observable_state_at_f_is_used_for_f_plus_1_and_f_plus_2():
    """The same contract, measured directly through the public Arena API."""

    arena = Arena(pixels=False)
    arena.reset(9000, Task("gate", difficulty=1))
    assert arena.frame == 0
    before = arena.position.copy()
    assert SC.VELOCITIES[3].tolist() == [36, 0]
    arena.step(3)
    assert arena.frame == 2
    # frame 0's state + action 3 == frame 2's state (nothing else moved it)
    assert (arena.position - before).tolist() == [72, 0]
    assert arena.position.tolist() == (before + 2 * SC.VELOCITIES[3]).tolist()


# ---------------------------------------------------------------------------
# 6. the real TH08 side
# ---------------------------------------------------------------------------
def test_th08_candidate_masks(th08):
    assert th08["all_masks_distinct"] is True
    assert th08["distinct_mask_count"] == 18
    assert th08["all_roundtrip"] is True
    assert th08["all_shoot"] is True
    assert th08["all_direction_bits_ok"] is True
    assert th08["focus_bit_iff_cand_ge_9"] is True


def test_th08_three_direction_tables_agree(th08):
    assert th08["three_direction_tables_agree"] is True
    for row in th08["rows"]:
        assert row["teacher_direction"] == row["spec_direction"]
        assert row["roundtrip_ok"] is True


def test_th08_cand_0_and_9_differ_only_by_the_focus_bit(th08):
    zero_nine = th08["zero_nine"]
    assert zero_nine["distinct"] is True
    assert zero_nine["xor_is_focus_bit"] is True
    assert zero_nine["directions_equal"] is True
    assert th08["rows"][0]["bits"] == ["shoot"]
    assert th08["rows"][9]["bits"] == ["shoot", "focus"]


def test_th08_displacements_come_from_the_recorded_speeds(th08):
    displacements = th08["displacements"]
    assert displacements is not None
    assert displacements["speeds"] == pytest.approx([4.0, 2.8284270763, 2.0, 1.4142135381], rel=1e-9)
    rows = {row["cand"]: row for row in displacements["rows"]}
    assert rows[1]["per_frame_px"] == pytest.approx([0.0, -4.0])
    assert rows[3]["per_frame_px"] == pytest.approx([4.0, 0.0])
    assert rows[12]["per_frame_px"] == pytest.approx([2.0, 0.0])
    # TH08 keeps the diagonal magnitude equal to the axial speed.
    assert np.hypot(*rows[2]["per_frame_px"]) == pytest.approx(4.0)
    assert np.hypot(*rows[11]["per_frame_px"]) == pytest.approx(2.0)
    # Candidate 0 and 9 share the zero displacement on the TH08 side too...
    assert rows[0]["per_frame_px"] == pytest.approx(rows[9]["per_frame_px"])
    # ...so 17 distinct displacement vectors there as well, but 18 distinct masks.
    assert displacements["distinct_displacements"] == 17
    assert th08["distinct_mask_count"] == 18


def test_th08_frame_doctrine_matches_the_arena(th08):
    doctrine = th08["frame_doctrine"]
    assert doctrine["record_samples_before_first_step"] is True
    assert doctrine["one_frame_input_latency_documented"] is True
    assert doctrine["decision_frames_constant"] == 2


def test_transfer_blockers_are_enumerated(th08):
    blockers = th08["transfer_blockers"]
    assert len(blockers) == 9
    for blocker in blockers:
        assert set(blocker) >= {"id", "blocks_direct_transfer", "detail", "th08_evidence"}
        assert blocker["detail"]
    blocking = [blocker["id"] for blocker in blockers if blocker["blocks_direct_transfer"]]
    assert blocking == [
        "zero_nine_collapse_in_arena",
        "focus_bit_absent_from_arena_state",
        "focus_speed_ratio_mismatch",
        "no_button_word_in_the_arena",
    ]
    convertible = [blocker["id"] for blocker in blockers if not blocker["blocks_direct_transfer"]]
    assert "diagonal_ratio_mismatch" in convertible
    assert "frame_zero_point_differs" in convertible


# ---------------------------------------------------------------------------
# 7. the state field table
# ---------------------------------------------------------------------------
def test_state_field_table_has_the_five_required_columns(fields):
    assert len(fields["rows"]) == 18
    for row in fields["rows"]:
        assert set(fields["columns"]) <= set(row)
        assert set(row) >= {"field", "arena", "th08", "v900_section2", "note"}
    assert fields["columns_cn"] == ["字段", "训练场可取", "TH08 已录状态可取", "v9.0 §2 要求", "备注"]
    assert fields["column_map"]["字段"] == "field"


def test_th08_recorded_state_carries_focus_and_invulnerability(fields):
    available = fields["th08_available"]
    assert available["player_focus"] is True
    assert available["player_invuln"] is True
    assert available["player_lives"] is True
    assert available["player_bombs"] is True
    assert available["player_power"] is True
    assert available["player_hp"] is True
    assert available["player_speeds"] is True
    assert available["player_hurtbox"] is True
    assert available["laser_rows"] is True
    assert available["enemy_rows"] is True
    assert "focus" in fields["th08_containers"]["PlayerSnapshot"]
    assert "invuln_state" in fields["th08_containers"]["PlayerSnapshot"]
    assert "world_position" in fields["th08_containers"]["EnemyRow"]


def test_th08_has_no_goal_field(fields):
    containers = fields["th08_containers"]
    assert "goal" not in containers["PlayerSnapshot"]
    assert "goal" not in containers["HazardTape"]
    row = next(row for row in fields["rows"] if row["field"] == "goal position (window task)")
    assert row["th08_available"] == "no"
    assert row["v900_section2"] is True


def test_arena_encoder_ignores_focus_invuln_and_frame(fields):
    probes = fields["encode_sensitivity_probes"]
    assert probes["position"] is True
    assert probes["projectiles"] is True
    assert probes["frame"] is False
    assert probes["shield"] is False
    assert probes["progress"] is False
    assert probes["cooldown"] is False
    assert probes["focus_and_action_history"] is False
    assert fields["encoder"]["features"] == 74
    assert fields["encoder"]["neighbors"] == 12


def test_the_required_but_missing_arena_fields_are_listed(fields):
    missing = fields["arena_missing_or_partial"]
    for expected in ("focus state", "invulnerability / shield", "distance to the four walls",
                     "frame number / timestamp", "bullet type"):
        assert expected in missing, missing
    assert fields["all_required_present_in_arena"] is False
    # The arena does carry the closest bullet rows, which is what §2 starts from.
    for present in ("bullet position relative to the ship", "bullet velocity",
                    "bullet collision size", "bullet valid / presence bit"):
        assert present not in missing, missing


# ---------------------------------------------------------------------------
# 8. the report itself
# ---------------------------------------------------------------------------
def test_report_is_json_serialisable_and_internally_consistent(report):
    text = json.dumps(audit._jsonable(report), ensure_ascii=False, allow_nan=False)
    restored = json.loads(text)
    assert restored["schema"] == audit.SCHEMA
    assert restored["ticket"] == "V900-01"
    assert restored["summary"]["checks"] == len(restored["checks"])
    assert restored["summary"]["passed"] + restored["summary"]["failed"] == restored["summary"]["checks"]
    assert restored["summary"]["defects"] == len(restored["defects"])
    assert restored["constants"]["decision_frames"] == 2
    assert restored["constants"]["SPAN"] == [1920, 1680]
    for name, value in restored["checks"].items():
        assert set(value) >= {"passed", "measured"}, name


def test_defects_are_recorded_with_the_required_fields(report):
    defects = report["defects"]
    ids = [defect["id"] for defect in defects]
    assert ids == [f"V900-01-D{index:02d}" for index in range(1, len(defects) + 1)]
    for defect in defects:
        assert set(defect) >= {"id", "claim", "evidence", "impact_on_v900"}
        assert defect["claim"]
        assert defect["impact_on_v900"]
        assert defect["evidence"] not in ({}, [], None)
    by_id = {defect["id"]: defect for defect in defects}
    assert by_id["V900-01-D01"]["evidence"]["all_trajectories_identical"] is True
    assert by_id["V900-01-D02"]["evidence"]["xor_is_focus_bit"] is True
    assert by_id["V900-01-D03"]["evidence"]["arena_focus_ratio"] != pytest.approx(0.5)
    assert by_id["V900-01-D04"]["evidence"]["clamped_combinations"] == 80
    assert by_id["V900-01-D05"]["evidence"]["required_but_missing_or_partial"]


def test_questions_are_answered_with_numbers(report):
    questions = report["questions"]
    assert set(questions) == {
        "q1_18_action_directions", "q2_focus_speed", "q3_boundary_clamping",
        "q4_action_frame_numbers", "q5_training_vs_th08_contract", "q6_state_fields",
    }
    for key, block in questions.items():
        assert block["verdict"], key
        assert block["key_numbers"], key
        assert block["evidence_sections"], key
    assert questions["q1_18_action_directions"]["key_numbers"]["cand_0_per_frame"] == [0, 0]
    assert questions["q1_18_action_directions"]["key_numbers"]["distinct_velocity_rows"] == 17
    assert questions["q2_focus_speed"]["key_numbers"]["axial_per_decision"] == {
        "unfocused": 72, "focused": 40,
    }
    assert questions["q3_boundary_clamping"]["key_numbers"]["clamped_combinations"] == 80
    assert questions["q4_action_frame_numbers"]["key_numbers"]["first_frame_termination_delta"] == 1
    assert questions["q5_training_vs_th08_contract"]["key_numbers"]["th08_mask_9"] == "0x0005"
    assert questions["q6_state_fields"]["key_numbers"]["encoder_features"] == 74


def test_failed_checks_are_exactly_the_contract_violations(report):
    failed = set(report["summary"]["failed_ids"])
    assert failed == {
        "action_vectors_18_distinct",
        "cand_0_and_9_distinct_semantics",
        "focus_ratio_matches_th08",
        "per_decision_displacement_constant",
        "state_fields_cover_v900_section2",
    }
    assert report["summary"]["passed"] == 13
    assert report["summary"]["failed"] == 5
