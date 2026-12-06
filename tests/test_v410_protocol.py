"""WP01.0 tests: v4.1.0 minimal protocol and observation/action adapters.

Scope: constants, seed policy, decision alignment, digest, frame stacking,
action history, observation encoding and the ``configs/v410/protocol.json``
mirror.  No game launch, no collection, no training, no large files.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pytest

from touhou_rl.v410 import adapters, protocol
from touhou_rl.v410.protocol import ProtocolError

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = REPO_ROOT / "configs" / "v410" / "protocol.json"

DIGEST_RE = re.compile(r"^[0-9a-f]{64}$")

RNG_SEED = 20260401


def _random_plane(rng: np.random.Generator) -> np.ndarray:
    """A random uint8 plane that is guaranteed to contain the 0 and 255 edges."""

    plane = rng.integers(0, 256, size=protocol.PLAY_SHAPE, dtype=np.uint8)
    plane[0, 0] = 0
    plane[0, 1] = 255
    plane[-1, -1] = 255
    plane[-1, -2] = 0
    return plane


def _constant_plane(value: int) -> np.ndarray:
    return np.full(protocol.PLAY_SHAPE, value, dtype=np.uint8)


# --------------------------------------------------------------------------
# Constants
# --------------------------------------------------------------------------


def test_protocol_constants_are_exact():
    assert protocol.PROTOCOL_VERSION == "v410-protocol/1"
    assert protocol.DECISION_FRAMES == 2
    assert protocol.COLLECTION_BLOCK_FRAMES == 4
    assert protocol.FRAME_STACK == 4
    assert protocol.STACK_ORDER == "oldest-first t-3,t-2,t-1,t"
    assert protocol.N_MOVE_FOCUS == 18
    assert protocol.BOMB_BINARY == 2
    assert protocol.ACTION_HISTORY == 8
    assert protocol.PLAY_SHAPE == (112, 96)
    assert protocol.HUD_SHAPE == (56, 160)
    assert protocol.PLAY_DTYPE == "uint8"
    assert protocol.NORMALIZE == "float32 / 255.0"
    assert protocol.TERMINATION_TYPES == (
        "first_death",
        "stage_clear",
        "game_over",
        "cap",
    )
    assert issubclass(ProtocolError, RuntimeError)


# --------------------------------------------------------------------------
# normalize_plane
# --------------------------------------------------------------------------


def test_normalize_plane_matches_float32_reference():
    rng = np.random.default_rng(RNG_SEED)
    for plane in (
        _random_plane(rng),
        _constant_plane(0),
        _constant_plane(255),
        _constant_plane(1),
        _constant_plane(127),
        _constant_plane(128),
    ):
        expected = plane.astype(np.float32) / 255.0
        got = adapters.normalize_plane(plane)

        assert got.shape == protocol.PLAY_SHAPE
        assert got.dtype == np.float32
        # exact per-element equality, not just closeness
        assert np.array_equal(got, expected)
        # and byte-for-byte equality against the required recipe
        assert got.tobytes() == expected.tobytes()
        assert float(got.min()) == 0.0 or float(plane.min()) > 0
        assert float(got.max()) <= 1.0


def test_normalize_plane_rejects_bad_shape_and_dtype():
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(_constant_plane(3).astype(np.float32))
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(_constant_plane(3).astype(np.uint16))
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(np.zeros((112, 97), dtype=np.uint8))
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(np.zeros((4, 112, 96), dtype=np.uint8))
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(np.zeros((96, 112), dtype=np.uint8))
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(np.zeros(protocol.PLAY_SHAPE, dtype=np.uint8).tolist())
    with pytest.raises(ProtocolError):
        adapters.normalize_plane(None)


# --------------------------------------------------------------------------
# stack_frames
# --------------------------------------------------------------------------


def test_stack_frames_preserves_oldest_first_order():
    frames = [_constant_plane(value) for value in (11, 22, 33, 44)]
    stacked = adapters.stack_frames(frames)

    assert stacked.shape == (4, 112, 96)
    assert stacked.dtype == np.uint8
    for index, value in enumerate((11, 22, 33, 44)):
        assert np.array_equal(stacked[index], _constant_plane(value))
        assert int(stacked[index, 0, 0]) == value
    # index 0 is the oldest frame, index -1 the current one
    assert int(stacked[0, 5, 5]) == 11
    assert int(stacked[-1, 5, 5]) == 44
    # inputs are left untouched
    for index, frame in enumerate(frames):
        assert int(frame[5, 5]) == (11, 22, 33, 44)[index]


def test_stack_frames_does_not_reorder_gradient():
    frames = []
    for step in range(protocol.FRAME_STACK):
        plane = np.zeros(protocol.PLAY_SHAPE, dtype=np.uint8)
        plane[step % 112, step % 96] = step + 1
        frames.append(plane)
    stacked = adapters.stack_frames(frames)
    for step in range(protocol.FRAME_STACK):
        assert int(stacked[step, step % 112, step % 96]) == step + 1


def test_stack_frames_rejects_wrong_length_and_shape():
    good = _constant_plane(7)
    with pytest.raises(ProtocolError):
        adapters.stack_frames([good, good, good])
    with pytest.raises(ProtocolError):
        adapters.stack_frames([good, good, good, good, good])
    with pytest.raises(ProtocolError):
        adapters.stack_frames([])
    with pytest.raises(ProtocolError):
        adapters.stack_frames(
            [good, good, good, np.zeros((112, 95), dtype=np.uint8)]
        )
    with pytest.raises(ProtocolError):
        adapters.stack_frames(
            [good, good, good, np.zeros(protocol.PLAY_SHAPE, dtype=np.float32)]
        )
    with pytest.raises(ProtocolError):
        adapters.stack_frames(None)


# --------------------------------------------------------------------------
# build_action_history
# --------------------------------------------------------------------------


def test_build_action_history_one_hot_rows():
    history = adapters.build_action_history([10, 11, 12])

    assert history.shape == (8, 18)
    assert history.dtype == np.uint8
    # only the 18 move/focus actions are encodable
    assert int(history[:, protocol.N_MOVE_FOCUS - 1 :].sum()) == 0
    # padded front rows stay all-zero
    assert np.array_equal(history[:5], np.zeros((5, 18), dtype=np.uint8))
    for row, action in zip(range(5, 8), (10, 11, 12)):
        assert int(history[row, action]) == 1
        assert int(history[row].sum()) == 1
        assert list(np.flatnonzero(history[row])) == [action]
    # oldest-first: the newest action sits in the last row
    assert int(np.argmax(history[7])) == 12


def test_build_action_history_keeps_only_last_eight():
    actions = list(range(12))
    history = adapters.build_action_history(actions)

    assert int(history[:, 0].sum()) == 0
    assert int(history[:, 1].sum()) == 0
    assert int(history[:, 2].sum()) == 0
    assert int(history[:, 3].sum()) == 0
    for row, action in zip(range(8), range(4, 12)):
        assert int(history[row, action]) == 1
        assert int(history[row].sum()) == 1
    assert int(history.sum()) == protocol.ACTION_HISTORY


def test_build_action_history_excludes_current_action():
    actions = [5, 6, 7, 8, 9, 10, 11, 12, 13]
    history = adapters.build_action_history(actions, current=13)

    # the current action never appears anywhere in the history
    assert int(history[:, 13].sum()) == 0
    assert not bool(np.any(np.flatnonzero(history) % 18 == 13))
    # exactly the previous 8 actions remain, oldest-first
    for row, action in zip(range(8), range(5, 13)):
        assert int(history[row, action]) == 1
        assert int(history[row].sum()) == 1


def test_build_action_history_current_dropped_only_once():
    # a repeated action that is also the current one keeps its earlier entries
    history = adapters.build_action_history([3, 3, 3], current=3)
    assert int(history[:, 3].sum()) == 2
    assert [list(np.flatnonzero(row)) for row in history[6:]] == [[3], [3]]


def test_build_action_history_pads_short_and_empty_input():
    for actions in (None, []):
        history = adapters.build_action_history(actions)
        assert history.shape == (8, 18)
        assert history.dtype == np.uint8
        assert int(history.sum()) == 0

    single = adapters.build_action_history([17])
    assert int(single[-1, 17]) == 1
    assert int(single.sum()) == 1


def test_build_action_history_reset_on_stage_change():
    actions = [1, 2, 3, 4, 5, 6, 7, 8]
    assert int(adapters.build_action_history(actions).sum()) == 8

    cleared = adapters.build_action_history(actions, reset=True)
    assert cleared.shape == (8, 18)
    assert cleared.dtype == np.uint8
    assert int(cleared.sum()) == 0
    # an empty list is equivalent to a reset
    assert np.array_equal(adapters.build_action_history([]), cleared)


def test_build_action_history_rejects_bad_actions():
    for bad in ([-1], [18], [protocol.N_MOVE_FOCUS], [3, 99], [1.0], ["3"], [True]):
        with pytest.raises(ProtocolError):
            adapters.build_action_history(bad)
    with pytest.raises(ProtocolError):
        adapters.build_action_history([1, 2, 3], current=-1)
    with pytest.raises(ProtocolError):
        adapters.build_action_history([1, 2, 3], current=18)
    with pytest.raises(ProtocolError):
        adapters.build_action_history(7)  # not iterable


# --------------------------------------------------------------------------
# validate_action_history
# --------------------------------------------------------------------------


def test_validate_action_history_returns_normalised_tail():
    history = protocol.validate_action_history([1, 2, 3, 4, 5, 6, 7, 8, 9, 10])
    assert isinstance(history, tuple)
    assert history == (3, 4, 5, 6, 7, 8, 9, 10)

    exact = protocol.validate_action_history(list(range(8)))
    assert exact == tuple(range(8))

    # numpy integers are accepted and normalised to builtin ints
    np_history = protocol.validate_action_history(
        np.arange(8, 16, dtype=np.int64)
    )
    assert np_history == tuple(range(8, 16))
    assert all(type(value) is int for value in np_history)


def test_validate_action_history_rejects_bad_length_and_range():
    with pytest.raises(ProtocolError):
        protocol.validate_action_history([1, 2, 3])
    with pytest.raises(ProtocolError):
        protocol.validate_action_history([])
    with pytest.raises(ProtocolError):
        protocol.validate_action_history(list(range(8)) + [18])
    with pytest.raises(ProtocolError):
        protocol.validate_action_history(list(range(8)) + [-1])
    with pytest.raises(ProtocolError):
        protocol.validate_action_history(list(range(7)) + [3.0])
    with pytest.raises(ProtocolError):
        protocol.validate_action_history("01234567")
    with pytest.raises(ProtocolError):
        protocol.validate_action_history(None)


# --------------------------------------------------------------------------
# encode_observation
# --------------------------------------------------------------------------


def test_encode_observation_contract():
    rng = np.random.default_rng(RNG_SEED + 1)
    frames = [_random_plane(rng) for _ in range(protocol.FRAME_STACK)]
    play_stack = adapters.stack_frames(frames)
    hud = rng.integers(0, 256, size=protocol.HUD_SHAPE, dtype=np.uint8)
    act_hist = adapters.build_action_history([4, 7, 9, 11], current=11)

    play_before = play_stack.copy()
    hud_before = hud.copy()
    hist_before = act_hist.copy()

    encoded = adapters.encode_observation(play_stack, hud, act_hist)

    assert set(encoded) == {"play", "play_norm", "hud", "act_hist"}

    assert encoded["play"].shape == (4, 112, 96)
    assert encoded["play"].dtype == np.uint8
    assert np.array_equal(encoded["play"], play_before)

    assert encoded["play_norm"].shape == (4, 112, 96)
    assert encoded["play_norm"].dtype == np.float32
    assert np.array_equal(
        encoded["play_norm"], play_before.astype(np.float32) / 255.0
    )
    assert encoded["play_norm"].tobytes() == (
        play_before.astype(np.float32) / 255.0
    ).tobytes()

    assert encoded["hud"].shape == (56, 160)
    assert encoded["hud"].dtype == np.uint8
    assert np.array_equal(encoded["hud"], hud_before)

    assert encoded["act_hist"].shape == (8, 18)
    assert encoded["act_hist"].dtype == np.uint8
    assert np.array_equal(encoded["act_hist"], hist_before)

    # the inputs must not be rewritten ...
    assert np.array_equal(play_stack, play_before)
    assert np.array_equal(hud, hud_before)
    assert np.array_equal(act_hist, hist_before)
    # ... and the outputs must not alias the inputs
    encoded["play"][0, 0, 0] = 0
    assert np.array_equal(play_stack, play_before)
    assert not np.shares_memory(encoded["play"], play_stack)
    assert not np.shares_memory(encoded["play_norm"], play_stack)
    assert not np.shares_memory(encoded["hud"], hud)
    assert not np.shares_memory(encoded["act_hist"], act_hist)


def test_encode_observation_rejects_bad_shapes():
    play_stack = adapters.stack_frames([_constant_plane(1) for _ in range(4)])
    hud = np.zeros(protocol.HUD_SHAPE, dtype=np.uint8)
    act_hist = np.zeros((8, 18), dtype=np.uint8)

    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack[:3], hud, act_hist)
    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack.astype(np.float32), hud, act_hist)
    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack[0], hud, act_hist)
    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack, hud[:55], act_hist)
    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack, hud, act_hist[:7])
    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack, hud, act_hist[:, :17])
    with pytest.raises(ProtocolError):
        adapters.encode_observation(play_stack, hud.astype(np.int64), act_hist)


def test_assert_cpu_gpu_parity_is_deferred_to_wp011():
    with pytest.raises(NotImplementedError):
        adapters.assert_cpu_gpu_parity(np.zeros((4, 112, 96), dtype=np.uint8))


# --------------------------------------------------------------------------
# assert_seed_allowed
# --------------------------------------------------------------------------


@pytest.mark.parametrize("seed", [1, 999, 1100, 49999])
def test_seed_train_accepts(seed):
    assert protocol.assert_seed_allowed(seed, "train") == seed


@pytest.mark.parametrize(
    "seed", [1000, 1019, 1050, 1099, 60000, 60199, 0, -1, 50000, 61000]
)
def test_seed_train_rejects(seed):
    with pytest.raises(ProtocolError) as excinfo:
        protocol.assert_seed_allowed(seed, "train")
    message = str(excinfo.value)
    assert str(seed) in message
    assert "train" in message
    # the message must state the allowed range
    assert "49999" in message or "61000" in message


def test_seed_dev_range():
    for seed in (1000, 1010, 1099):
        assert protocol.assert_seed_allowed(seed, "dev") == seed
    for seed in (999, 1100, 61000, 1, 49999):
        with pytest.raises(ProtocolError):
            protocol.assert_seed_allowed(seed, "dev")


def test_seed_confirm_range_and_cross_purpose_rejection():
    for seed in (61000, 61250, 61499):
        assert protocol.assert_seed_allowed(seed, "confirm") == seed
    for seed in (60999, 61500, 1010, 49999):
        with pytest.raises(ProtocolError):
            protocol.assert_seed_allowed(seed, "confirm")

    # a confirmation seed is never trainable, a dev seed never confirmable
    with pytest.raises(ProtocolError):
        protocol.assert_seed_allowed(61000, "train")
    with pytest.raises(ProtocolError):
        protocol.assert_seed_allowed(1010, "confirm")
    with pytest.raises(ProtocolError):
        protocol.assert_seed_allowed(1010, "train")


def test_seed_diagnostic_range():
    for seed in (7, 49999):
        assert protocol.assert_seed_allowed(seed, "diagnostic") == seed
    for seed in (50000, 60000, 60199, 0):
        with pytest.raises(ProtocolError):
            protocol.assert_seed_allowed(seed, "diagnostic")


@pytest.mark.parametrize("purpose", ["eval", "TRAIN", "", "train ", None, 1])
def test_seed_rejects_unknown_purpose(purpose):
    with pytest.raises(ProtocolError):
        protocol.assert_seed_allowed(1010, purpose)


@pytest.mark.parametrize("seed", [1010.0, "1010", None, True, False, [1010]])
def test_seed_rejects_non_int(seed):
    with pytest.raises(ProtocolError):
        protocol.assert_seed_allowed(seed, "dev")


# --------------------------------------------------------------------------
# decision_alignment
# --------------------------------------------------------------------------


def test_decision_alignment_block_of_four_is_two_slots():
    alignment = protocol.decision_alignment()

    assert alignment["block_frames"] == 4
    assert alignment["decision_frames"] == 2
    assert alignment["slots_per_block"] == 2
    assert (
        alignment["slots_per_block"] * alignment["decision_frames"]
        == alignment["block_frames"]
    )
    assert alignment["slot_frames"] == [[0, 1], [2, 3]]


def test_decision_alignment_label_policy_is_explicit():
    alignment = protocol.decision_alignment()

    policy = alignment["label_policy"]
    assert isinstance(policy, str)
    assert policy.strip()
    assert "must never" in policy
    assert "slot" in policy
    assert alignment["label_owner"] == "slot"
    assert alignment["label_scope"] == "current slot only"
    assert alignment["label_bleed_allowed"] is False
    assert any("second slot" in item for item in alignment["forbidden_label_reuse"])
    # the policy must reject reusing the second slot's label for the first slot
    assert "second slot label used as first slot label" in alignment[
        "forbidden_label_reuse"
    ]


def test_decision_alignment_scales_and_rejects_non_multiples():
    assert protocol.decision_alignment(8)["slots_per_block"] == 4
    assert protocol.decision_alignment(2)["slots_per_block"] == 1
    for bad in (5, 3, 0, -4, "4", 4.0, None):
        with pytest.raises(ProtocolError):
            protocol.decision_alignment(bad)


# --------------------------------------------------------------------------
# protocol_digest
# --------------------------------------------------------------------------


def test_protocol_digest_is_stable_lowercase_hex():
    digest = protocol.protocol_digest()
    assert DIGEST_RE.match(digest)
    assert digest == digest.lower()
    assert len(digest) == 64
    assert digest == protocol.protocol_digest()


def test_protocol_digest_matches_canonical_constants():
    expected = hashlib.sha256(
        protocol.canonical_json(protocol.protocol_constants()).encode("utf-8")
    ).hexdigest()
    assert protocol.protocol_digest() == expected


# --------------------------------------------------------------------------
# configs/v410/protocol.json
# --------------------------------------------------------------------------


def test_config_file_parses_and_mirrors_python_constants():
    document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    assert document["schema"] == "v410-protocol-config/1"
    assert document["protocol_version"] == protocol.PROTOCOL_VERSION
    assert document["decision_frames"] == protocol.DECISION_FRAMES == 2
    assert document["collection_block_frames"] == protocol.COLLECTION_BLOCK_FRAMES == 4
    assert document["frame_stack"] == protocol.FRAME_STACK == 4
    assert document["stack_order"] == protocol.STACK_ORDER
    assert document["n_move_focus"] == protocol.N_MOVE_FOCUS == 18
    assert document["bomb_binary"] == protocol.BOMB_BINARY == 2
    assert document["action_history"] == protocol.ACTION_HISTORY == 8
    assert document["play_shape"] == list(protocol.PLAY_SHAPE)
    assert document["hud_shape"] == list(protocol.HUD_SHAPE)
    assert document["play_dtype"] == protocol.PLAY_DTYPE
    assert document["normalize"] == protocol.NORMALIZE
    assert document["termination_types"] == list(protocol.TERMINATION_TYPES)
    assert document["termination_types"] == [
        "first_death",
        "stage_clear",
        "game_over",
        "cap",
    ]

    # the file is exactly the document the module expects (no drift either way)
    assert document == protocol.config_payload()
    assert document["seed_ranges"] == protocol.seed_ranges_spec()
    assert document["decision_alignment"] == protocol.decision_alignment(
        protocol.COLLECTION_BLOCK_FRAMES
    )


def test_config_seed_ranges_match_the_contract():
    document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    ranges = document["seed_ranges"]

    assert ranges["train"]["start"] == 1
    assert ranges["train"]["end"] == 49999
    assert ranges["train"]["exclude"] == [[1000, 1099], [60000, 60199]]
    assert ranges["dev"]["start"] == 1000
    assert ranges["dev"]["end"] == 1099
    assert ranges["confirm"]["start"] == 61000
    assert ranges["confirm"]["end"] == 61499
    # diagnostic explicitly excludes the legacy confirmation seeds
    assert [60000, 60199] in ranges["diagnostic"]["exclude"]
    # diagnostics must be documented as non-confirmation
    assert "non-confirmation" in ranges["diagnostic"]["rationale"]
    assert "never confirmation" in ranges["diagnostic"]["purpose"]


def test_config_decision_alignment_spells_out_slot_label_ownership():
    document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    alignment = document["decision_alignment"]

    assert alignment["block_frames"] == 4
    assert alignment["decision_frames"] == 2
    assert alignment["slots_per_block"] == 2
    assert alignment["label_scope"] == "current slot only"
    assert alignment["label_bleed_allowed"] is False


def test_config_digest_matches_python_digest():
    document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    payload = {
        key: value
        for key, value in document.items()
        if key not in {"schema", "notes"}
    }
    assert protocol.canonical_json(payload) == protocol.canonical_json(
        protocol.protocol_constants()
    )
    assert (
        hashlib.sha256(protocol.canonical_json(payload).encode("utf-8")).hexdigest()
        == protocol.protocol_digest()
    )


def test_config_contains_only_json_primitives():
    document = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))

    def walk(node):
        if isinstance(node, dict):
            assert all(isinstance(key, str) for key in node)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)
        else:
            assert node is None or isinstance(node, (str, int, float, bool))

    walk(document)
