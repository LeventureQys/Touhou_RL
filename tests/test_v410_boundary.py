"""WP01.2a boundary tests: information boundary, strict feedback, termination.

The tests are pure numpy: they never launch the game, never train, never
collect data and never read referee/engine memory.  They pin down three
properties of :mod:`touhou_rl.v410.boundary`:

1. **information boundary** — a policy or feedback path that only sees pixels
   is bit-for-bit unaffected by any forged referee state, and every privileged
   key is rejected at every entry point;
2. **strict feedback** — ``reward`` / ``done`` / ``reset`` / ``sample_selected``
   move only when pixel events move;
3. **termination semantics** — the four termination types, their precedence,
   the cap rule and the "menu/pause is not alive" rule.

Run with::

    $env:PYTHONPATH='D:\\WorkShop\\Touhou_RL'
    python -m pytest -p no:cacheprovider --basetemp .tmp_v410_wp012_pytest -q \
        tests/test_v410_boundary.py
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from touhou_rl.v410.adapters import encode_observation
from touhou_rl.v410.boundary import (
    FEEDBACK_KEYS,
    OBSERVATION_KEYS,
    PIXEL_EVENT_FIELDS,
    PRIVILEGED_KEYS,
    REQUIRED_PRIVILEGED_KEYS,
    StrictPixelPolicy,
    assert_no_privilege,
    boundary_report,
    classify_termination,
    strict_feedback,
    strict_observation,
    validate_resources,
)
from touhou_rl.v410.protocol import TERMINATION_TYPES, ProtocolError

PLAY_SHAPE = (4, 112, 96)
HUD_SHAPE = (56, 160)
HIST_SHAPE = (8, 18)

#: A plausible full referee/engine state.  Nothing on the pixel-only boundary
#: may read any of it; the mapping is only ever used to *forged* inputs.
REFEREE_STATE = {
    "deaths": 0,
    "lives": 2,
    "bombs": 3,
    "stage": 1,
    "game_over": False,
    "teacher_margin": 0.75,
    "future_danger": 0.5,
    "verified_mask": 255,
    "snapshot_start": False,
    "engine_reward": 1.0,
    "engine_done": False,
    "referee_state": {"lives": 2, "stage": 1},
    "engine_score": 1234,
    "referee_input": {"menu": False},
    "teacher_logits": [0.1, 0.2],
    "rng_state": 7,
    "seed_state": 9,
}

#: Different values for the same keys, used to prove invariance.
OTHER_REFEREE_STATE = {
    "deaths": 5,
    "lives": 0,
    "bombs": 0,
    "stage": 6,
    "game_over": True,
    "teacher_margin": -0.25,
    "future_danger": 1.0,
    "verified_mask": 0,
    "snapshot_start": True,
    "engine_reward": -1.0,
    "engine_done": True,
    "referee_state": {"lives": 0, "stage": 6},
    "engine_score": 98765,
    "referee_input": {"menu": True},
    "teacher_logits": [0.9, -0.9],
    "rng_state": 12345,
    "seed_state": 54321,
}

BASE_EVENTS = {
    "death_visible": False,
    "stage_clear_visible": False,
    "game_over_visible": False,
    "menu_visible": False,
    "paused_visible": False,
    "resource_delta": 0.125,
    "frame": 40,
}


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------


@pytest.fixture()
def obs_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Deterministic pixel planes and one-hot action history."""

    rng = np.random.default_rng(20241113)
    play = rng.integers(0, 256, size=PLAY_SHAPE, dtype=np.uint8)
    hud = rng.integers(0, 256, size=HUD_SHAPE, dtype=np.uint8)
    hist = np.zeros(HIST_SHAPE, dtype=np.uint8)
    hist[np.arange(HIST_SHAPE[0]), rng.integers(0, HIST_SHAPE[1], size=HIST_SHAPE[0])] = 1
    return play, hud, hist


# ---------------------------------------------------------------------------
# vocabulary
# ---------------------------------------------------------------------------


def test_privileged_keys_cover_the_required_set() -> None:
    required = (
        "deaths",
        "lives",
        "bombs",
        "stage",
        "game_over",
        "teacher_margin",
        "future_danger",
        "verified_mask",
        "snapshot_start",
        "engine_reward",
        "engine_done",
        "referee_state",
    )
    assert isinstance(PRIVILEGED_KEYS, frozenset)
    assert set(required) == set(REQUIRED_PRIVILEGED_KEYS)
    assert set(required) <= PRIVILEGED_KEYS
    assert OBSERVATION_KEYS == {"play", "play_norm", "hud", "act_hist"}
    assert set(FEEDBACK_KEYS) == {"reward", "done", "reset", "sample_selected"}
    assert "death_visible" in PIXEL_EVENT_FIELDS


# ---------------------------------------------------------------------------
# strict observation / privilege guard
# ---------------------------------------------------------------------------


def test_strict_observation_returns_exactly_the_four_keys(obs_arrays) -> None:
    observation = strict_observation(*obs_arrays)
    assert set(observation) == set(OBSERVATION_KEYS)
    encoded = encode_observation(*obs_arrays)
    for key in sorted(OBSERVATION_KEYS):
        np.testing.assert_array_equal(observation[key], encoded[key])
    assert observation["play_norm"].dtype == np.float32
    np.testing.assert_allclose(
        observation["play_norm"],
        observation["play"].astype(np.float32) / 255.0,
        rtol=0.0,
        atol=0.0,
    )


def test_strict_observation_carries_no_privileged_key(obs_arrays) -> None:
    observation = strict_observation(*obs_arrays)
    assert_no_privilege(observation)  # must not raise
    assert set(observation) & set(PRIVILEGED_KEYS) == set()


@pytest.mark.parametrize("key", sorted(PRIVILEGED_KEYS))
def test_assert_no_privilege_rejects_every_privileged_key(key: str) -> None:
    with pytest.raises(ProtocolError):
        assert_no_privilege({"play": np.zeros(PLAY_SHAPE, dtype=np.uint8), key: 0})
    with pytest.raises(ProtocolError):
        assert_no_privilege({"pixels": {"nested": [{key: 0}]}})
    with pytest.raises(ProtocolError):  # case/space insensitive
        assert_no_privilege({f"  {key.upper()} ": 0})


def test_assert_no_privilege_accepts_and_returns_clean_mapping() -> None:
    payload = {"death_visible": False, "frame": 3, "play_norm": np.zeros(1)}
    assert assert_no_privilege(payload) is payload


@pytest.mark.parametrize("payload", [None, [], "deaths", 5, 3.5])
def test_assert_no_privilege_rejects_non_mapping(payload) -> None:
    with pytest.raises(ProtocolError):
        assert_no_privilege(payload)


@pytest.mark.parametrize(
    "play,hud,hist",
    [
        (np.zeros((4, 112, 95), np.uint8), np.zeros(HUD_SHAPE, np.uint8),
         np.zeros(HIST_SHAPE, np.uint8)),
        (np.zeros(PLAY_SHAPE, np.uint8), np.zeros((20, 160), np.uint8),
         np.zeros(HIST_SHAPE, np.uint8)),
        (np.zeros(PLAY_SHAPE, np.uint8), np.zeros(HUD_SHAPE, np.uint8),
         np.zeros((4, 18), np.uint8)),
        (np.zeros(PLAY_SHAPE, np.float32), np.zeros(HUD_SHAPE, np.uint8),
         np.zeros(HIST_SHAPE, np.uint8)),
        (np.zeros(PLAY_SHAPE, np.uint8), np.zeros(HUD_SHAPE, np.int32),
         np.zeros(HIST_SHAPE, np.uint8)),
    ],
)
def test_strict_observation_rejects_wrong_shape_or_dtype(play, hud, hist) -> None:
    with pytest.raises(ProtocolError):
        strict_observation(play, hud, hist)


def test_strict_observation_rejects_non_arrays() -> None:
    hud = np.zeros(HUD_SHAPE, np.uint8)
    hist = np.zeros(HIST_SHAPE, np.uint8)
    with pytest.raises(ProtocolError):
        strict_observation(np.zeros(PLAY_SHAPE, np.uint8).tolist(), hud, hist)
    with pytest.raises(ProtocolError):
        strict_observation(None, hud, hist)
    with pytest.raises(ProtocolError):
        strict_observation("pixels", hud, hist)


# ---------------------------------------------------------------------------
# StrictPixelPolicy: interface stub, deterministic and privilege-blind
# ---------------------------------------------------------------------------


def test_policy_output_contract(obs_arrays) -> None:
    result = StrictPixelPolicy().logits(*obs_arrays)
    assert set(result) == {"policy_id", "capability_claim", "move_logits", "bomb_logit"}
    assert result["capability_claim"] is False
    assert result["move_logits"].shape == (18,)
    assert result["move_logits"].dtype == np.float64
    assert np.all(np.isfinite(result["move_logits"]))
    assert isinstance(result["bomb_logit"], float)
    assert np.isfinite(result["bomb_logit"])


def test_policy_has_no_instance_state() -> None:
    assert vars(StrictPixelPolicy()) == {}
    assert StrictPixelPolicy.CAPABILITY_CLAIM is False
    description = StrictPixelPolicy.describe()
    assert description["capability_claim"] is False
    assert description["trained"] is False
    assert description["note"] == "interface stub, not a capability claim"


def test_policy_is_bitwise_deterministic(obs_arrays) -> None:
    play, hud, hist = obs_arrays
    policy = StrictPixelPolicy()
    first = policy.logits(play, hud, hist)
    # an unrelated call in between must not change anything (no hidden state)
    policy.logits(np.zeros_like(play), np.zeros_like(hud), np.zeros_like(hist))
    second = policy.logits(play, hud, hist)
    assert first["move_logits"].tobytes() == second["move_logits"].tobytes()
    assert first["bomb_logit"] == second["bomb_logit"]

    third = StrictPixelPolicy().logits(play, hud, hist)
    assert first["move_logits"].tobytes() == third["move_logits"].tobytes()
    assert first["bomb_logit"] == third["bomb_logit"]


def test_policy_accepts_encoded_observation(obs_arrays) -> None:
    observation = strict_observation(*obs_arrays)
    from_obs = StrictPixelPolicy().logits_from_observation(observation)
    from_arrays = StrictPixelPolicy().logits(*obs_arrays)
    np.testing.assert_array_equal(from_obs["move_logits"], from_arrays["move_logits"])
    assert from_obs["bomb_logit"] == from_arrays["bomb_logit"]

    incomplete = {key: value for key, value in observation.items() if key != "hud"}
    with pytest.raises(ProtocolError):
        StrictPixelPolicy().logits_from_observation(incomplete)
    with pytest.raises(ProtocolError):
        StrictPixelPolicy().logits_from_observation(np.zeros(PLAY_SHAPE, np.uint8))


@pytest.mark.parametrize("key", sorted(PRIVILEGED_KEYS))
def test_policy_is_bitwise_invariant_to_forged_referee_state(obs_arrays, key: str) -> None:
    play, hud, hist = obs_arrays
    base = StrictPixelPolicy().logits(play, hud, hist)

    referee = dict(REFEREE_STATE)
    referee[key] = OTHER_REFEREE_STATE[key]
    forged = {**strict_observation(play, hud, hist), key: referee[key]}

    # 1) the forged mapping cannot even enter the policy
    with pytest.raises(ProtocolError):
        StrictPixelPolicy().logits_from_observation(forged)
    # 2) the array-only path is unaffected by the external referee state
    again = StrictPixelPolicy().logits(play, hud, hist)
    np.testing.assert_array_equal(base["move_logits"], again["move_logits"])
    assert base["move_logits"].tobytes() == again["move_logits"].tobytes()
    assert base["bomb_logit"] == again["bomb_logit"]


@pytest.mark.parametrize("channel", ["play", "hud", "act_hist"])
def test_policy_is_sensitive_to_pixel_changes(obs_arrays, channel: str) -> None:
    play, hud, hist = (np.array(array, copy=True) for array in obs_arrays)
    base = StrictPixelPolicy().logits(play, hud, hist)

    if channel == "play":
        play[0, 0, 0] = np.uint8((int(play[0, 0, 0]) + 137) % 256)
    elif channel == "hud":
        hud[3, 7] = np.uint8((int(hud[3, 7]) + 137) % 256)
    else:
        row = 7
        previous = int(np.argmax(hist[row]))
        hist[row, :] = 0
        hist[row, (previous + 1) % HIST_SHAPE[1]] = 1

    changed = StrictPixelPolicy().logits(play, hud, hist)
    assert not np.array_equal(base["move_logits"], changed["move_logits"])
    assert base["bomb_logit"] != changed["bomb_logit"]


def test_policy_rejects_wrong_encoded_dtypes(obs_arrays) -> None:
    observation = strict_observation(*obs_arrays)
    broken = dict(observation)
    broken["hud"] = observation["hud"].astype(np.float32)
    with pytest.raises(ProtocolError):
        StrictPixelPolicy().logits_from_observation(broken)

    broken = dict(observation)
    broken["play_norm"] = observation["play_norm"][:, :, :95]
    with pytest.raises(ProtocolError):
        StrictPixelPolicy().logits_from_observation(broken)


# ---------------------------------------------------------------------------
# strict feedback
# ---------------------------------------------------------------------------


def test_feedback_returns_exactly_the_four_keys() -> None:
    result = strict_feedback(dict(BASE_EVENTS))
    assert set(result) == set(FEEDBACK_KEYS)
    assert result == {
        "reward": 0.125,
        "done": False,
        "reset": False,
        "sample_selected": True,
    }


@pytest.mark.parametrize("key", sorted(PRIVILEGED_KEYS))
def test_feedback_unchanged_by_external_referee_state(key: str) -> None:
    base = strict_feedback(dict(BASE_EVENTS))
    referee = dict(REFEREE_STATE)
    referee[key] = OTHER_REFEREE_STATE[key]
    again = strict_feedback(dict(BASE_EVENTS))
    assert again == base
    with pytest.raises(ProtocolError):
        strict_feedback({**BASE_EVENTS, key: referee[key]})


def test_feedback_pixel_events_change_the_signal() -> None:
    base = strict_feedback(dict(BASE_EVENTS))

    death = strict_feedback({**BASE_EVENTS, "death_visible": True})
    assert death["done"] is True and death["reset"] is True
    assert death["reward"] != base["reward"]
    assert death["reward"] == pytest.approx(0.125 - 1.0)

    stage_clear = strict_feedback({**BASE_EVENTS, "stage_clear_visible": True})
    assert stage_clear["done"] is True and stage_clear["reset"] is True
    assert stage_clear["reward"] != base["reward"]
    assert stage_clear["reward"] == pytest.approx(0.125 + 1.0)

    game_over = strict_feedback({**BASE_EVENTS, "game_over_visible": True})
    assert game_over["done"] is True and game_over["reset"] is True
    assert game_over["reward"] != base["reward"]

    quiet = strict_feedback({**BASE_EVENTS, "death_visible": False})
    assert quiet == base


def test_feedback_resource_delta_changes_reward() -> None:
    low = strict_feedback({**BASE_EVENTS, "resource_delta": 0.0})
    high = strict_feedback({**BASE_EVENTS, "resource_delta": 0.5})
    assert high["reward"] - low["reward"] == pytest.approx(0.5)
    assert low["done"] is False and high["done"] is False


def test_feedback_sample_selection_follows_pixels_not_referee() -> None:
    on_boundary = strict_feedback({**BASE_EVENTS, "frame": 40})
    off_boundary = strict_feedback({**BASE_EVENTS, "frame": 41})
    assert on_boundary["sample_selected"] is True
    assert off_boundary["sample_selected"] is False

    paused = strict_feedback({**BASE_EVENTS, "paused_visible": True})
    assert paused["sample_selected"] is False
    assert paused["reward"] == 0.0
    assert paused["done"] is False

    menu = strict_feedback({**BASE_EVENTS, "menu_visible": True})
    assert menu["sample_selected"] is False
    assert menu["reward"] == 0.0


def test_feedback_ignores_and_records_unknown_keys() -> None:
    record: list[str] = []
    result = strict_feedback(
        {**BASE_EVENTS, "hp_bar_width": 7, "note": "pixel guess"}, record=record
    )
    assert result == strict_feedback(dict(BASE_EVENTS))
    assert set(result) == set(FEEDBACK_KEYS)
    assert set(record) == {"hp_bar_width", "note"}

    without_record = strict_feedback({**BASE_EVENTS, "hp_bar_width": 7})
    assert without_record == strict_feedback(dict(BASE_EVENTS))


@pytest.mark.parametrize(
    "events",
    [
        {"death_visible": 1},
        {"stage_clear_visible": "true"},
        {"game_over_visible": None},
        {"resource_delta": "0.5"},
        {"resource_delta": float("nan")},
        {"resource_delta": float("inf")},
        {"frame": -1},
        {"frame": 1.5},
        {"frame": True},
        [("death_visible", True)],
        "death_visible",
        None,
    ],
)
def test_feedback_rejects_invalid_events(events) -> None:
    with pytest.raises(ProtocolError):
        strict_feedback(events)


def test_feedback_rejects_non_list_record() -> None:
    with pytest.raises(ProtocolError):
        strict_feedback(dict(BASE_EVENTS), record=("ignored",))


# ---------------------------------------------------------------------------
# termination semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "field,expected",
    [
        ("death_visible", "first_death"),
        ("stage_clear_visible", "stage_clear"),
        ("game_over_visible", "game_over"),
    ],
)
def test_classify_termination_returns_each_type(field: str, expected: str) -> None:
    assert expected in TERMINATION_TYPES
    assert classify_termination({field: True}, 10, 100) == expected
    assert classify_termination({field: False}, 10, 100) is None


def test_classify_termination_cap_rule() -> None:
    assert classify_termination({}, 100, 100) == "cap"
    assert classify_termination({}, 500, 100) == "cap"
    assert classify_termination({}, 99, 100) is None
    assert "cap" in TERMINATION_TYPES


@pytest.mark.parametrize(
    "events,expected",
    [
        ({"game_over_visible": True}, "game_over"),
        ({"stage_clear_visible": True}, "stage_clear"),
        ({"death_visible": True}, "first_death"),
    ],
)
def test_terminal_event_beats_cap(events, expected: str) -> None:
    assert classify_termination(events, 500, 100) == expected


def test_classify_termination_precedence() -> None:
    everything = {
        "game_over_visible": True,
        "stage_clear_visible": True,
        "death_visible": True,
    }
    assert classify_termination(everything, 10, 100) == "game_over"
    assert (
        classify_termination(
            {"stage_clear_visible": True, "death_visible": True}, 10, 100
        )
        == "stage_clear"
    )
    assert classify_termination({"death_visible": True}, 10, 100) == "first_death"


@pytest.mark.parametrize("field", ["menu_visible", "paused_visible"])
def test_menu_pause_is_never_alive(field: str) -> None:
    with pytest.raises(ProtocolError):
        classify_termination({field: True}, 10, 100)
    with pytest.raises(ProtocolError):  # not a silent cap either
        classify_termination({field: True}, 100, 100)
    with pytest.raises(ProtocolError):
        classify_termination({field: True, "death_visible": False}, 500, 100)
    # explicit terminal evidence still wins over menu/pause
    assert classify_termination({field: True, "death_visible": True}, 500, 100) == (
        "first_death"
    )


@pytest.mark.parametrize("key", sorted(PRIVILEGED_KEYS))
def test_classify_termination_rejects_privileged_fields(key: str) -> None:
    with pytest.raises(ProtocolError):
        classify_termination({key: 0}, 10, 100)
    with pytest.raises(ProtocolError):
        classify_termination({"visible": {key: True}}, 10, 100)


@pytest.mark.parametrize(
    "events,frame,cap",
    [
        ({}, -1, 100),
        ({}, True, 100),
        ({}, 1.5, 100),
        ({}, 10, 0),
        ({}, 10, -5),
        ({}, 10, True),
        ({"death_visible": 0}, 10, 100),
        ([], 10, 100),
        (None, 10, 100),
    ],
)
def test_classify_termination_rejects_invalid_arguments(events, frame, cap) -> None:
    with pytest.raises(ProtocolError):
        classify_termination(events, frame, cap)


# ---------------------------------------------------------------------------
# resource suites
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "suite,resources,expected",
    [
        ("standard", "S1N", ["S1N"]),
        ("standard", "RUNN", ["RUNN"]),
        ("standard", ["S1N", "RUNN"], ["S1N", "RUNN"]),
        ("practice", "PSN", ["PSN"]),
        ("practice", ["PSN"], ["PSN"]),
    ],
)
def test_validate_resources_accepts_valid_pairings(suite, resources, expected) -> None:
    result = validate_resources(suite, resources)
    assert result["suite"] == suite
    assert result["resources"] == expected
    assert result["valid"] is True
    assert result["allowed_resources"] == (
        ["S1N", "RUNN"] if suite == "standard" else ["PSN"]
    )
    assert isinstance(result["resource_contract"], str)


@pytest.mark.parametrize(
    "suite,resources",
    [
        ("standard", "PSN"),
        ("practice", "S1N"),
        ("practice", "RUNN"),
        ("standard", ["S1N", "PSN"]),
        ("practice", ["PSN", "S1N"]),
        ("standard", ["S1N", "S1N"]),
        ("standard", []),
        ("practice", []),
        ("standard", [1]),
        ("standard", None),
        ("standard", b"S1N"),
        ("mixed_path", "S1N"),
        ("", "S1N"),
        (None, "S1N"),
        ("standard", "s1n"),
    ],
)
def test_validate_resources_rejects_cross_use(suite, resources) -> None:
    with pytest.raises(ProtocolError):
        validate_resources(suite, resources)


def test_validate_resources_normalises_sequence_input() -> None:
    result = validate_resources("standard", ("RUNN",))
    assert result["resources"] == ["RUNN"]


# ---------------------------------------------------------------------------
# immutability
# ---------------------------------------------------------------------------


def test_inputs_are_not_mutated(obs_arrays) -> None:
    play, hud, hist = obs_arrays
    snapshot = [array.copy() for array in (play, hud, hist)]
    events = dict(BASE_EVENTS)
    events_snapshot = dict(events)
    record: list[str] = []

    observation = strict_observation(play, hud, hist)
    policy = StrictPixelPolicy()
    policy.logits(play, hud, hist)
    policy.logits_from_observation(observation)
    strict_feedback({**events, "unknown_field": 1}, record=record)
    assert classify_termination(dict(events), 40, 100) is None

    for before, array in zip(snapshot, (play, hud, hist)):
        np.testing.assert_array_equal(before, array)
    assert events == events_snapshot
    assert record == ["unknown_field"]

    sources = {"play": play, "hud": hud, "act_hist": hist}
    for key, source in sources.items():
        assert observation[key] is not source
        assert not np.shares_memory(observation[key], source)

    observation["play"][0, 0, 0] = np.uint8(
        (int(observation["play"][0, 0, 0]) + 1) % 256
    )
    np.testing.assert_array_equal(play, snapshot[0])


# ---------------------------------------------------------------------------
# report
# ---------------------------------------------------------------------------


def test_boundary_report_is_json_ready_and_honest() -> None:
    report = boundary_report()
    text = json.dumps(report, sort_keys=True)
    lowered = text.lower()

    assert report["schema"] == "v410-boundary-report/1"
    assert report["wp"] == "WP01.2a"
    assert report["module"] == "touhou_rl/v410/boundary.py"

    assert set(report["observation_keys"]) == set(OBSERVATION_KEYS)
    assert set(report["required_privileged_keys"]) <= set(report["privileged_keys"])
    assert set(report["privileged_keys"]) == set(PRIVILEGED_KEYS)
    assert set(report["pixel_event_fields"]) == set(PIXEL_EVENT_FIELDS)
    assert report["feedback_keys"] == list(FEEDBACK_KEYS)

    termination = report["termination"]
    assert termination["types"] == list(TERMINATION_TYPES)
    assert termination["precedence"] == ["game_over", "stage_clear", "first_death", "cap"]
    assert termination["no_termination"] is None
    assert termination["privileged_evidence"] == "refused"
    assert termination["menu_pause_rule"]
    assert termination["cap_rule"]

    resources = report["resources"]
    assert resources["standard"] == ["S1N", "RUNN"]
    assert resources["practice"] == ["PSN"]
    assert resources["cross_use"] == "rejected"

    stub = report["policy_stub"]
    assert stub["capability_claim"] is False
    assert stub["trained"] is False
    assert stub["note"] == "interface stub, not a capability claim"
    assert stub["reads"] == ["play_norm", "hud", "act_hist"]

    identifiers = [check["id"] for check in report["checks"]]
    assert len(identifiers) >= 10
    assert len(identifiers) == len(set(identifiers))
    for check in report["checks"]:
        assert set(check) == {"id", "check", "constraint", "enforced_by"}
        assert check["constraint"]
        assert check["enforced_by"]

    assert report["limitations"]
    assert "see Document/Update/Alpha/v4.1.0/evidence/WP01/boundary.json" in (
        report["run_results"]
    )

    # no fabricated execution evidence in code
    for banned in ("passed", "pytest", "exit code", "exit_code", "asserted"):
        assert banned not in lowered
    assert "capability claim" in lowered
