"""Real invariants of the ``obs-v420-2f`` / ``action-v420-2f`` contract (T01).

Every test here pins a property the contract depends on.  None of them asserts
"the code runs"; each one would fail if the property were violated.  The two
cross-checks against the frozen v4.1.0 modules (``obs_spec_v3`` shapes and digest,
``cand_to_mask``) exist so this test file can also prove the frozen observation
contract was *not* touched while the time semantics changed.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from touhou_rl.v400.gym import actions as gym_actions
from touhou_rl.v400.student import obs_spec_v3
from touhou_rl.v420 import contracts as C

REPO_ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = REPO_ROOT / "configs" / "v420" / "protocol.json"
#: The digest the v4.1.0 shards were written with; a change here is an ABI break.
FROZEN_OBS_V3_DIGEST = "ef2fbd15385f26f425db2bfe855d105ee009023acb08c26916e811963553a105"


# ---------------------------------------------------------------------------
# frozen ABI: shapes and encoding unchanged, semantics changed
# ---------------------------------------------------------------------------
def test_shapes_match_obs_v3_and_the_digest_is_untouched():
    assert C.DECISION_FRAMES == obs_spec_v3.DECISION_FRAMES == 2
    assert C.FRAME_STACK == obs_spec_v3.FRAME_STACK == 4
    assert C.PLAY_SHAPE == obs_spec_v3.PLAY_SHAPE == (112, 96)
    assert C.HUD_SHAPE == obs_spec_v3.HUD_SHAPE == (56, 160)
    assert C.ACTION_HISTORY == obs_spec_v3.ACTION_HISTORY_SHAPE[0] == 8
    assert C.N_MOVE_FOCUS == obs_spec_v3.ACTION_HISTORY_SHAPE[1] == 18
    assert obs_spec_v3.OBS_SPEC_VERSION == "obs-v3"
    assert obs_spec_v3.obs_spec_v3_digest() == FROZEN_OBS_V3_DIGEST


def test_action_table_is_the_single_frozen_one():
    assert C.N_MOVE_FOCUS == gym_actions.N_CAND
    for cand in range(C.N_MOVE_FOCUS):
        for bomb in (0, 1):
            assert C.cand_to_mask(cand, bomb) == gym_actions.cand_to_mask(cand, bomb)
            assert C.mask_to_cand(C.cand_to_mask(cand, bomb)) == (cand, bomb)


def test_bomb_defaults_to_zero_and_is_never_inferred():
    """A missing bomb input means 0, not "guess from the event flags"."""

    mask = C.cand_to_mask(7)
    assert mask == C.cand_to_mask(7, 0)
    from touhou_rl.spec import BTN_BOMB

    assert not mask & BTN_BOMB
    assert C.cand_to_mask(7, 1) & BTN_BOMB
    with pytest.raises(C.ContractError):
        C.cand_to_mask(7, 2)
    with pytest.raises(C.ContractError):
        C.cand_to_mask(C.N_MOVE_FOCUS, 0)
    with pytest.raises(C.ContractError):
        C.cand_to_mask(3, True)


def test_protocol_json_mirrors_contract_constants():
    payload = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    constants = C.contract_constants()
    # ``configs/**`` is outside this task's write scope, so the frozen protocol
    # file still lists the *pre-T01b* label vocabulary.  The drift is pinned, not
    # ignored: every other constant must still agree exactly, and the file's
    # label_sources must be the registered legacy subset (same values, same
    # order) rather than merely "a subset".
    assert payload["label_sources"] == list(C.LEGACY_LABEL_SOURCES)
    assert [source for source in C.LABEL_SOURCES
            if source in C.LEGACY_LABEL_SOURCES] == list(C.LEGACY_LABEL_SOURCES)
    mirrored = {key: payload[key] for key in constants
                if key in payload and key != "label_sources"}
    expected = {key: value for key, value in constants.items()
                if key != "label_sources"}
    assert mirrored == expected, (
        "configs/v420/protocol.json and contracts.contract_constants() disagree")
    assert payload["obs_spec_digest"] == FROZEN_OBS_V3_DIGEST


# ---------------------------------------------------------------------------
# 1. decision span / block split
# ---------------------------------------------------------------------------
def test_four_frame_block_splits_into_two_disjoint_slots():
    assert C.block_slots(0) == ((0, 2), (2, 4))
    assert C.block_slots(8) == ((8, 10), (10, 12))
    spans = C.block_slots(400)
    assert spans == ((400, 402), (402, 404))
    # exactly two slots, each DECISION_FRAMES wide, no overlap, full coverage
    assert len(spans) == 2
    assert all(stop - start == C.DECISION_FRAMES for start, stop in spans)
    assert spans[0][1] == spans[1][0]
    assert spans[0][0] == 400 and spans[1][1] == 400 + C.LEGACY_BLOCK_FRAMES


def test_block_split_refuses_a_partial_decision():
    with pytest.raises(C.ContractError):
        C.block_slots(0, block_frames=5)
    with pytest.raises(C.ContractError):
        C.block_slots(0, block_frames=0)
    with pytest.raises(C.ContractError):
        C.block_slots(0, block_frames=4, decision_frames=3)
    # an odd start cannot begin a two-frame decision
    with pytest.raises(C.ContractError):
        C.block_slots(3)


def test_decision_span_enforces_duration_and_alignment():
    assert C.check_decision_span(0) == (0, 2)
    assert C.check_decision_span(13196) == (13196, 13198)
    with pytest.raises(C.ContractError):
        C.check_decision_span(0, 4)
    with pytest.raises(C.ContractError):
        C.check_decision_span(1)
    with pytest.raises(C.ContractError):
        C.check_decision_span(-2)
    with pytest.raises(C.ContractError):
        C.check_decision_span(True)


# ---------------------------------------------------------------------------
# 2/3. history: length, no current, no future, 16-frame window
# ---------------------------------------------------------------------------
LEGAL_HISTORY = (0, 0, 7, 7, 12, 12, 3, 3)


def test_history_must_be_eight_executed_actions():
    assert C.check_history_length(LEGAL_HISTORY) == LEGAL_HISTORY
    with pytest.raises(C.ContractError):
        C.check_history_length(LEGAL_HISTORY[:7])
    with pytest.raises(C.ContractError):
        C.check_history_length(LEGAL_HISTORY + (1,))
    with pytest.raises(C.ContractError):
        C.check_history_length((0, 0, 0, 0, 0, 0, 0, C.N_MOVE_FOCUS))
    with pytest.raises(C.ContractError):
        C.check_history_length(7)


def test_history_ending_on_the_current_action_needs_proof():
    current = 12
    # unproved: the newest entry equals the current action -> refused, because a
    # leak and a repeat are indistinguishable without the frames.
    with pytest.raises(C.ContractError):
        C.check_history_excludes_current(
            (0, 0, 7, 7, 3, 3, 3, current), current)
    # proved by the frames: the newest entry is decision t-1's action, so the
    # equality is a genuine repeat and is allowed.
    decision_frame = 100
    window = C.history_frames_for(decision_frame)
    assert window[-1] == decision_frame - C.DECISION_FRAMES
    assert C.check_history_excludes_current(
        (0, 0, 7, 7, 3, 3, 3, current), current,
        history_frames=window, decision_frame=decision_frame)


def test_history_frames_must_be_the_16_frame_window():
    decision_frame = 200
    window = C.history_frames_for(decision_frame)
    assert window == tuple(range(decision_frame - 16, decision_frame, 2))
    assert C.check_history_frames(window, decision_frame) == window
    # the legacy four-frame window spans 32 frames and is refused
    legacy = tuple(range(decision_frame - 32, decision_frame, 4))
    with pytest.raises(C.ContractError):
        C.check_history_frames(legacy, decision_frame)
    with pytest.raises(C.ContractError):
        C.check_history_frames(window[:-1], decision_frame)


def test_history_may_not_contain_the_current_or_a_future_frame():
    decision_frame = 200
    window = list(C.history_frames_for(decision_frame))
    with pytest.raises(C.ContractError):
        C.check_no_future([*window[:-1], decision_frame], decision_frame)
    with pytest.raises(C.ContractError):
        C.check_no_future([*window[:-1], decision_frame + 2], decision_frame)
    assert C.check_no_future(window, decision_frame) == tuple(window)


# ---------------------------------------------------------------------------
# 4. contiguous render frames
# ---------------------------------------------------------------------------
def test_render_stack_is_literally_the_four_frames_before_the_decision():
    assert C.check_contiguous_render_frames([96, 97, 98, 99], 100) == (96, 97, 98, 99)
    with pytest.raises(C.ContractError):
        C.check_contiguous_render_frames([96, 97, 97, 99], 100)   # repeated
    with pytest.raises(C.ContractError):
        C.check_contiguous_render_frames([96, 97, 98, 100], 100)  # includes d
    with pytest.raises(C.ContractError):
        C.check_contiguous_render_frames([97, 98, 99, 100], 100)  # shifted
    with pytest.raises(C.ContractError):
        C.check_contiguous_render_frames([96, 97, 98], 100)       # short
    # a decision with fewer than FRAME_STACK frames behind it has no legal stack
    with pytest.raises(C.ContractError):
        C.check_contiguous_render_frames([0, 1, 2, 3], 2)


def test_overlapping_stacks_across_decisions_are_legal():
    """At a 2-frame beat consecutive decisions *share* two frames."""

    first = C.check_contiguous_render_frames([96, 97, 98, 99], 100)
    second = C.check_contiguous_render_frames([98, 99, 100, 101], 102)
    assert set(first) & set(second) == {98, 99}


def test_key_send_and_effective_must_be_distinct_and_inside_the_span():
    assert C.check_key_timing(100, 101, 100) == (100, 101)
    with pytest.raises(C.ContractError):
        C.check_key_timing(100, 100, 100)   # indistinguishable
    with pytest.raises(C.ContractError):
        C.check_key_timing(99, 100, 100)    # sent before its own decision
    with pytest.raises(C.ContractError):
        C.check_key_timing(100, 102, 100)   # effective outside the span


# ---------------------------------------------------------------------------
# SlotRecord
# ---------------------------------------------------------------------------
def _slot(**overrides):
    kwargs = dict(
        slot_id=0,
        episode_seed=1000,
        decision_frame=100,
        cand=12,
        bomb=0,
        obs_render_frames=(96, 97, 98, 99),
        history=LEGAL_HISTORY,
        label_source="teacher_slot0",
        label_verified=True,
    )
    kwargs.update(overrides)
    return C.build_slot_record(**kwargs)


def test_slot_record_derives_mask_span_and_window():
    record = _slot()
    assert record.mask == C.cand_to_mask(12, 0)
    assert record.commit_frames == (100, 102)
    assert record.duration_frames == C.DECISION_FRAMES
    assert record.last_visible_render_frame == 99
    assert record.key_send_frame < record.key_effective_frame
    assert record.history_frames == tuple(range(84, 100, 2))
    payload = record.as_json()
    assert payload["schema"] == "v420-slot-record/1"
    assert payload["contract"] == C.CONTRACT_VERSION
    assert payload["commit_frames"] == [100, 102]
    assert payload["obs_render_frames"] == [96, 97, 98, 99]


def test_slot_record_refuses_a_legacy_history_window():
    """The 32-frame legacy window cannot be passed off as a 16-frame history."""

    with pytest.raises(C.ContractError):
        _slot(history_frames=tuple(range(68, 100, 4)))


def test_slot_record_refuses_an_unverified_label():
    with pytest.raises(C.ContractError):
        _slot(label_source="teacher_slot0", label_verified=False)
    with pytest.raises(C.ContractError):
        _slot(label_source="none", label_verified=True)
    with pytest.raises(C.ContractError):
        _slot(label_source="teacher_snapshot")
    # the legacy second slot is honest about having no label
    second = _slot(slot_id=1, decision_frame=102,
                   obs_render_frames=(98, 99, 100, 101),
                   label_source="none", label_verified=False)
    assert second.label_source == "none"
    assert second.label_verified is False


def test_slot_record_carries_the_block_coordinates():
    record = _slot(slot_in_block=1, block_index=0, decision_frame=102,
                   obs_render_frames=(98, 99, 100, 101))
    assert record.slot_in_block == 1
    with pytest.raises(C.ContractError):
        _slot(slot_in_block=4)


# ---------------------------------------------------------------------------
# 5. branch outcome: unknown never becomes a death
# ---------------------------------------------------------------------------
def test_unknown_is_never_mapped_to_engine_death():
    assert C.classify_branch_outcome(
        queried=True, executed_frames=120, requested_frames=120,
        engine_dead=True, valid_terminal=True, error="harness timeout") == "unknown"
    assert C.classify_branch_outcome(
        queried=True, executed_frames=1, requested_frames=120,
        engine_dead=True, valid_terminal=True) == "unknown"
    assert C.classify_branch_outcome(
        queried=True, executed_frames=120, requested_frames=120,
        engine_dead=True, valid_terminal=False) == "unknown"
    assert C.classify_branch_outcome(
        queried=True, executed_frames=120, requested_frames=120,
        engine_dead=None, valid_terminal=True) == "executed"
    assert C.classify_branch_outcome(
        queried=True, executed_frames=0, requested_frames=120,
        engine_dead=None) == "queried"
    assert C.classify_branch_outcome(
        queried=False, executed_frames=0, requested_frames=120,
        engine_dead=None) == "unknown"


def test_branch_outcomes_are_in_the_frozen_vocabulary():
    cases = [
        dict(queried=True, executed_frames=120, requested_frames=120,
             engine_dead=True, valid_terminal=True),
        dict(queried=True, executed_frames=120, requested_frames=120,
             engine_dead=False, valid_terminal=True),
        dict(queried=True, executed_frames=120, requested_frames=120,
             engine_dead=None, valid_terminal=True),
        dict(queried=True, executed_frames=0, requested_frames=120),
        dict(queried=True, executed_frames=120, requested_frames=120,
             error="boom"),
    ]
    observed = [C.classify_branch_outcome(**case) for case in cases]
    assert observed == ["engine_death", "engine_alive", "executed", "queried",
                        "unknown"]
    assert all(value in C.BRANCH_OUTCOMES for value in observed)


def test_safe_set_excludes_unknown_queried_and_dead():
    outcomes = {
        0: "engine_alive",
        1: "executed",
        2: "engine_death",
        3: "unknown",
        4: "queried",
    }
    safe = C.safe_action_set(outcomes)
    assert safe == frozenset({0, 1})
    # a candidate with no outcome recorded is not assumed safe
    assert safe == C.safe_action_set({**{c: "unknown" for c in range(18)}
                                      } | outcomes)
    with pytest.raises(C.ContractError):
        C.safe_action_set({0: "safe"})
    with pytest.raises(C.ContractError):
        C.safe_action_set({18: "engine_alive"})


# ---------------------------------------------------------------------------
# 6. termination kinds
# ---------------------------------------------------------------------------
def test_first_death_and_game_over_are_separate_and_exclusive():
    first = C.classify_termination(
        deaths_before=0, deaths_after=1, lives_remaining=2,
        stage_before=0, stage_after=0)
    over = C.classify_termination(
        deaths_before=0, deaths_after=1, lives_remaining=0,
        stage_before=0, stage_after=0)
    engine_over = C.classify_termination(
        deaths_before=0, deaths_after=0, lives_remaining=2,
        stage_before=0, stage_after=0, game_over_flag=True)
    assert first == "first_death"
    assert over == "game_over"
    assert engine_over == "game_over"
    assert first != over
    assert {first, over} <= set(C.TERMINATION_KINDS)


def test_cap_is_not_a_stage_clear_and_stage_clear_outranks_cap():
    capped = C.classify_termination(
        deaths_before=0, deaths_after=0, lives_remaining=3,
        stage_before=0, stage_after=0, frame_cap_reached=True)
    assert capped == "cap"
    assert capped != "stage_clear"
    cleared_at_the_cap = C.classify_termination(
        deaths_before=0, deaths_after=0, lives_remaining=3,
        stage_before=0, stage_after=1, frame_cap_reached=True)
    assert cleared_at_the_cap == "stage_clear"


def test_termination_reports_error_first_and_refuses_the_unclassifiable():
    assert C.classify_termination(
        deaths_before=0, deaths_after=1, lives_remaining=0,
        stage_before=0, stage_after=1, error="reset failed") == "error"
    with pytest.raises(C.ContractError):
        C.classify_termination(
            deaths_before=0, deaths_after=0, lives_remaining=3,
            stage_before=0, stage_after=0)
    with pytest.raises(C.ContractError):
        C.classify_termination(
            deaths_before=0, deaths_after=0, lives_remaining=3,
            stage_before=0, stage_after=0, frame_cap_reached="yes")


# ---------------------------------------------------------------------------
# 7. seed partitions
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("seed,purpose", [
    (1, "train"), (999, "train"), (1100, "train"), (49999, "train"),
    (1000, "dev"), (1099, "dev"), (61000, "confirm"), (61499, "confirm"),
])
def test_seed_partitions_accept_the_registered_windows(seed, purpose):
    assert C.assert_seed_allowed(seed, purpose) == seed


@pytest.mark.parametrize("seed,purpose", [
    (1000, "train"),           # dev seeds are never trainable
    (1099, "train"),
    (60000, "train"),          # the legacy confirm split
    (60199, "train"),
    (60000, "confirm"),        # ... is not the v4.2.0 confirm window either
    (61000, "dev"),
    (1100, "dev"),
    (50000, "train"),
    (62000, "confirm"),
])
def test_seed_partitions_refuse(seed, purpose):
    with pytest.raises(C.ContractError):
        C.assert_seed_allowed(seed, purpose)


def test_confirm_seeds_are_refused_by_default_and_need_an_intent():
    with pytest.raises(C.ContractError):
        C.assert_seed_allowed(61000, "unregistered")
    assert C.seed_purpose(61000) == "confirm"
    assert C.seed_purpose(60000) == "legacy_confirm"
    assert C.seed_purpose(1000) == "dev"
    assert C.seed_purpose(1) == "train"


# ---------------------------------------------------------------------------
# 8. confirmation needs all three conditions
# ---------------------------------------------------------------------------
EXPOSURE_OK = {
    "batches": {
        "confirm-1": {
            "range": [61000, 61499],
            "conflicts": [],
            "exposed_seeds": [],
            "training_feedback": False,
        }
    }
}
FREEZE_OK = {
    "frozen": True,
    "sha256": "a" * 64,
    "checkpoint": ".tmp_v420_data/T07/candidate.pt",
    "batch": "confirm-1",
}
CONFIG_CONFIRM = {"confirm_mode": True, "confirm_batch": "confirm-1",
                  "seeds": [61000, 61001]}


def test_confirmation_is_off_by_default():
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled({"seeds": [61000]}, FREEZE_OK, EXPOSURE_OK)
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled({**CONFIG_CONFIRM, "confirm_mode": False},
                                  FREEZE_OK, EXPOSURE_OK)


def test_confirmation_needs_a_frozen_candidate():
    for broken in (
        None,
        {k: v for k, v in FREEZE_OK.items() if k != "frozen"},
        {**FREEZE_OK, "frozen": False},
        {**FREEZE_OK, "sha256": "not-a-sha"},
        {**FREEZE_OK, "checkpoint": "   "},
    ):
        with pytest.raises(C.ContractError):
            C.require_confirm_enabled(CONFIG_CONFIRM, broken, EXPOSURE_OK)


def test_confirmation_needs_a_clean_exposure_registry():
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK, None)
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK, {"batches": {}})
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK,
                                  {"batches": {"other": {"conflicts": []}}})
    conflicting = {"batches": {"confirm-1": {
        "conflicts": ["episode 61000 already run in a diagnostic"],
        "exposed_seeds": [], "training_feedback": False}}}
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK, conflicting)
    exposed = {"batches": {"confirm-1": {
        "conflicts": [], "exposed_seeds": [61000], "training_feedback": False}}}
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK, exposed)
    feedback = {"batches": {"confirm-1": {
        "conflicts": [], "exposed_seeds": [], "training_feedback": True}}}
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK, feedback)
    no_conflicts_key = {"batches": {"confirm-1": {"exposed_seeds": []}}}
    with pytest.raises(C.ContractError):
        C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK, no_conflicts_key)


def test_confirmation_passes_when_all_three_hold():
    authorisation = C.require_confirm_enabled(CONFIG_CONFIRM, FREEZE_OK,
                                              EXPOSURE_OK)
    assert authorisation["confirm"] is True
    assert authorisation["batch"] == "confirm-1"
    assert authorisation["checkpoint_sha256"] == "a" * 64
    assert authorisation["seeds"] == [61000, 61001]
    assert authorisation["training_feedback"] is False


# ---------------------------------------------------------------------------
# 9. configuration inputs
# ---------------------------------------------------------------------------
GOOD_CONFIG = {
    "root420": "/mnt/d/WorkShop/Touhou_RL",
    "py420": "/root/v400-venv/bin/python",
    "engine420": "/root/Touhou_RL/third_party/th08-rl/build/rl_v3/th08-modern",
    "data_dir": "/root/v400-data/game",
    "v420_data": "/mnt/d/WorkShop/Touhou_RL/.tmp_v420_data",
    "out": "/mnt/d/WorkShop/Touhou_RL/.tmp_v420_data/T02/time.json",
}


def test_config_inputs_accept_a_clean_config():
    checked = C.check_config_inputs(GOOD_CONFIG, exists=lambda path: False)
    assert checked["root420"] == GOOD_CONFIG["root420"]
    assert checked["outputs"] == [GOOD_CONFIG["out"]]


@pytest.mark.parametrize("key", C.REQUIRED_ASSET_KEYS)
def test_config_inputs_reject_empty_asset_paths(key):
    for empty in ("", "   ", None):
        with pytest.raises(C.ContractError):
            C.check_config_inputs({**GOOD_CONFIG, key: empty},
                                  exists=lambda path: False)


@pytest.mark.parametrize("out", [
    "D:\\WorkShop\\Touhou_RL\\.tmp_v410_s1c\\out.json",
    "/mnt/d/WorkShop/Touhou_RL/.tmp_v400_d1/out.json",
    "/root/v400-data/d1/shards/out.json",
    "Document/Update/Alpha/v4.1.0/evidence/WP04/out.json",
    "Document/Update/Alpha/v4.0.0/evidence/out.json",
])
def test_config_inputs_reject_outputs_on_legacy_assets(out):
    with pytest.raises(C.ContractError):
        C.check_config_inputs({**GOOD_CONFIG, "out": out},
                              exists=lambda path: False)


def test_config_inputs_reject_an_existing_run_dir_without_resume(tmp_path):
    config = {**GOOD_CONFIG, "run_dir": str(tmp_path)}
    with pytest.raises(C.ContractError):
        C.check_config_inputs(config)          # the directory exists
    assert C.check_config_inputs({**config, "resume": True})["resume"] is True
    assert C.check_config_inputs({**config, "resume_mode": "append"
                                  })["resume_mode"] == "append"
    # a directory that does not exist yet is fine
    C.check_config_inputs({**GOOD_CONFIG, "run_dir": str(tmp_path / "new")})


def test_config_inputs_reject_a_non_mapping():
    with pytest.raises(C.ContractError):
        C.check_config_inputs("not a config")


# ---------------------------------------------------------------------------
# history span arithmetic, spelled out
# ---------------------------------------------------------------------------
def test_history_span_is_sixteen_frames_not_thirty_two():
    assert C.HISTORY_SPAN_FRAMES == 16
    assert C.ACTION_HISTORY * C.DECISION_FRAMES == 16
    assert C.ACTION_HISTORY * C.LEGACY_BLOCK_FRAMES == 32
    assert math.isclose(C.HISTORY_SPAN_FRAMES / C.ACTION_HISTORY,
                        C.DECISION_FRAMES)


# ---------------------------------------------------------------------------
# 10. label sources: the enum, the rule table, and the two new producers (T01b)
# ---------------------------------------------------------------------------
def test_label_sources_register_the_executed_and_2f_producers():
    """Both registered gaps (PROGRESS §6 阻塞 2) are now part of the vocabulary."""

    assert C.LABEL_SOURCES == ("teacher_slot0", "teacher_slot1", "teacher_2f",
                               "executed_slot1", "none")
    assert "teacher_2f" in C.LABEL_SOURCES       # T02d / T04 per-slot labels
    assert "executed_slot1" in C.LABEL_SOURCES   # T02c rebuilt slot 1
    # backward compatibility: the legacy three are still registered, in order
    assert [source for source in C.LABEL_SOURCES
            if source in C.LEGACY_LABEL_SOURCES] == list(C.LEGACY_LABEL_SOURCES)
    # the emitted contract block names exactly the registered enum
    assert C.contract_constants()["label_sources"] == list(C.LABEL_SOURCES)


def test_label_source_rules_cover_the_enumeration_one_to_one():
    assert tuple(C.LABEL_SOURCE_RULES) == C.LABEL_SOURCES
    assert set(C.LABEL_SOURCE_RULES) == set(C.LABEL_SOURCES)
    assert len(C.LABEL_SOURCE_RULES) == len(C.LABEL_SOURCES)
    for source, rule in C.LABEL_SOURCE_RULES.items():
        assert rule.source == source
        assert rule.verified_policy in C.VERIFIED_POLICIES
        assert rule.semantics.strip(), f"{source} declares no semantics"
        assert C.label_source_rule(source) is rule
        # a source either has teacher scores and may carry them, or neither
        assert rule.teacher_scored == rule.allows_teacher_fields


@pytest.mark.parametrize("source", C.LABEL_SOURCES)
def test_every_registered_source_accepts_exactly_its_legal_flags(source):
    """One parametrised sweep, so a new source cannot be added unexercised."""

    rule = C.LABEL_SOURCE_RULES[source]
    scored_fields = C.TEACHER_LABEL_FIELDS
    if rule.verified_policy == "forbidden":
        # unverified is the only legal flag, and no teacher payload is legal
        assert C.check_label_provenance(source, False) is rule
        with pytest.raises(C.ContractError):
            C.check_label_provenance(source, True)
        with pytest.raises(C.ContractError):
            C.check_label_provenance(source, False,
                                     teacher_fields=scored_fields)
        return
    assert C.check_label_provenance(source, True,
                                    teacher_fields=scored_fields) is rule
    if rule.verified_policy == "optional":
        assert C.check_label_provenance(source, False) is rule
    else:
        # a real score vector that was not verified is still refused
        with pytest.raises(C.ContractError):
            C.check_label_provenance(source, False)


@pytest.mark.parametrize("source", C.LABEL_SOURCES)
def test_verified_is_required_exactly_for_the_legacy_teacher_sources(source):
    """``teacher_2f`` may be unverified; ``teacher_slot0/1`` may not."""

    rule = C.LABEL_SOURCE_RULES[source]
    assert rule.must_be_verified is (source in ("teacher_slot0", "teacher_slot1"))
    assert rule.may_be_verified is (source not in ("none", "executed_slot1"))


def test_executed_slot1_must_not_be_verified():
    """T02c's executed-but-unscored slot is representable, and only unverified."""

    rule = C.LABEL_SOURCE_RULES["executed_slot1"]
    assert rule.verified_policy == "forbidden"
    assert rule.teacher_scored is False
    assert C.check_label_provenance("executed_slot1", False) is rule
    with pytest.raises(C.ContractError):
        C.check_label_provenance("executed_slot1", True)
    # the old "every non-none source must be verified" rule must not come back
    with pytest.raises(C.ContractError):
        _slot(label_source="executed_slot1", label_verified=True)
    record = _slot(label_source="executed_slot1", label_verified=False)
    assert record.label_source == "executed_slot1"
    assert record.label_verified is False


def test_executed_slot1_must_not_carry_a_teacher_payload():
    with pytest.raises(C.ContractError):
        C.check_label_provenance("executed_slot1", False,
                                 teacher_fields=("teacher_scores",))
    for name in C.TEACHER_LABEL_FIELDS:
        with pytest.raises(C.ContractError):
            C.check_label_provenance("executed_slot1", False,
                                     teacher_fields=(name,))
    with pytest.raises(C.ContractError):
        C.check_label_provenance("none", False,
                                 teacher_fields=("teacher_margin",))
    # ... and the slot builder refuses the same pair rather than dropping it
    with pytest.raises(C.ContractError):
        _slot(label_source="executed_slot1", label_verified=False,
              teacher_fields=("teacher_scores",))
    # a source that *was* scored may carry the same field
    assert C.check_label_provenance(
        "teacher_slot0", True,
        teacher_fields=("teacher_scores",)) is C.LABEL_SOURCE_RULES["teacher_slot0"]
    # an unregistered teacher payload is refused instead of escaping the rules
    with pytest.raises(C.ContractError):
        C.check_label_provenance("teacher_slot0", True,
                                 teacher_fields=("teacher_logits",))


def test_teacher_2f_may_be_verified():
    """T02d/T04's per-slot two-frame teacher label is a real teacher label."""

    rule = C.LABEL_SOURCE_RULES["teacher_2f"]
    assert rule.teacher_scored is True
    assert rule.may_be_verified is True
    assert C.check_label_provenance("teacher_2f", True) is rule
    record = _slot(label_source="teacher_2f", label_verified=True,
                   teacher_fields=C.TEACHER_LABEL_FIELDS)
    assert record.label_source == "teacher_2f"
    assert record.label_verified is True
    # a fresh 2f query that verifies no branch is honest, not an error
    assert C.check_label_provenance("teacher_2f", False) is rule


def test_unknown_label_sources_and_non_bool_flags_are_refused():
    with pytest.raises(C.ContractError):
        C.label_source_rule("teacher_3f")
    with pytest.raises(C.ContractError):
        C.label_source_rule(None)
    with pytest.raises(C.ContractError):
        C.check_label_provenance("teacher_snapshot", True)
    with pytest.raises(C.ContractError):
        C.check_label_provenance("executed_slot1", 0)     # not a bool
    with pytest.raises(C.ContractError):
        C.check_label_provenance("executed_slot1", "false")
    with pytest.raises(C.ContractError):
        _slot(label_source="executed_slot2", label_verified=False)


def test_the_new_validators_are_exported():
    for name in ("check_label_provenance", "label_source_rule",
                 "LABEL_SOURCE_RULES", "LABEL_SOURCES", "LEGACY_LABEL_SOURCES",
                 "LabelSourceRule", "TEACHER_LABEL_FIELDS", "VERIFIED_POLICIES"):
        assert name in C.__all__, f"{name} is not exported"
    missing = sorted(name for name in C.__all__ if not hasattr(C, name))
    assert not missing, f"__all__ names that do not exist: {missing}"
