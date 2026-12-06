"""Tests for the v3.8.0 provenance, checkpoint and pixel modules.

All three are pure offline code: no game, no capture, no training.  They exist
because the review found the old versions either too permissive (provenance),
unversioned (checkpoints) or quietly lossy (pixels).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from touhou_rl import spec
from touhou_rl.v380 import checkpoint, pixels, provenance
from touhou_rl.v380.perception import EncoderConfig
from touhou_rl.v380.policy import ActorConfig, RecurrentActor

GOOD_BUILD = {
    "exeSha256": "A" * 64,
    "textSha256": "B" * 64,
    "addressTableSha256": "C" * 64,
    "mapSha256": "E" * 64,
}
GOOD_ENV = {
    "platform": "Windows-11",
    "gpu": ["RTX 4070 SUPER", "617.42"],
    "driver": "617.42",
    "python": "3.12.10",
    "gitHead": "deadbeef",
    "windowMode": "windowed 640x480, D3D8 COPY, no vsync",
    "clientSize": [640, 480],
    "inputBackend": "SendInput",
}


def good_frame(**overrides) -> provenance.ExactFrame:
    payload = {
        "proof": provenance.PROOF_EXACT,
        "logic_frame": 1200,
        "ticket": 77,
        "checks": {name: True for name in provenance.REQUIRED_CHECKS},
        "image_sha256": "D" * 64,
        "image_path": "frames/0000-ticket-000077.png",
        "build": dict(GOOD_BUILD),
        "environment": dict(GOOD_ENV),
        "hold_us": 7440,
    }
    payload.update(overrides)
    return provenance.ExactFrame(**payload)


# ---------------------------------------------------------------------------
# provenance
# ---------------------------------------------------------------------------
def test_good_frame_has_no_problems():
    assert provenance.problems(good_frame()) == []


def test_canonical_image_cannot_be_exact():
    found = provenance.problems(good_frame(canonical_image=True))
    assert any("canonical" in item for item in found)


@pytest.mark.parametrize("key", provenance.BUILD_KEYS)
def test_every_build_identity_field_is_required(key):
    build = dict(GOOD_BUILD)
    build.pop(key)
    assert any(f"build.{key}" in item for item in provenance.problems(good_frame(build=build)))


@pytest.mark.parametrize("key", provenance.ENVIRONMENT_KEYS)
def test_every_environment_field_is_required(key):
    environment = dict(GOOD_ENV)
    environment.pop(key)
    assert any(
        f"environment.{key}" in item for item in provenance.problems(good_frame(environment=environment))
    )


def test_new_schema_demands_more_than_the_old_one():
    """The old module's key lists are exactly the gap X6 described."""
    from touhou_rl import frame_proof

    assert "mapSha256" not in frame_proof.BUILD_IDENTITY_KEYS
    assert "mapSha256" in provenance.BUILD_KEYS
    for key in ("driver", "windowMode", "clientSize", "inputBackend"):
        assert key not in frame_proof.ENVIRONMENT_KEYS
        assert key in provenance.ENVIRONMENT_KEYS


def test_require_exact_names_the_offending_frame():
    bad = good_frame(checks={name: False for name in provenance.REQUIRED_CHECKS})
    with pytest.raises(ValueError, match="frame 1"):
        provenance.require_exact([good_frame(), bad])


def test_repeated_images_are_a_diagnostic_not_a_failure():
    """X6: two logical frames may legitimately render identical pixels."""
    first = good_frame(logic_frame=10, ticket=1)
    second = good_frame(logic_frame=12, ticket=2)  # same image hash on purpose
    summary = provenance.summarize([first, second])
    assert summary.exact_valid == 2
    assert summary.distinct_images == 1
    assert summary.duplicate_images == 1
    assert summary.as_dict()["duplicateImagesAreDiagnostic"] is True
    assert any("legal" in note for note in summary.notes)
    provenance.require_exact([first, second])  # must not raise


# ---------------------------------------------------------------------------
# checkpoint
# ---------------------------------------------------------------------------
def tiny_actor(seed: int = 0) -> RecurrentActor:
    torch.manual_seed(seed)
    return RecurrentActor(
        ActorConfig(
            action_dim=18,
            encoder=EncoderConfig(width=8, depth=2, pooled_dim=16),
            context_dim=0,
            hidden_dim=32,
        )
    )


def test_checkpoint_round_trip_preserves_outputs(tmp_path):
    model = tiny_actor()
    path = tmp_path / "actor.pt"
    record = checkpoint.save_actor(path, model, metadata={"route": "test"})
    assert record["stateSha256"] == checkpoint.state_hash(model.state_dict())
    loaded, metadata = checkpoint.load_actor(path)
    assert metadata["route"] == "test"

    image = torch.rand(1, 1, 3, 32, 32)
    with torch.no_grad():
        before = model.sequence(image)
        after = loaded.sequence(image)
    assert torch.allclose(before[0], after[0], atol=1e-6)
    assert torch.allclose(before[1], after[1], atol=1e-6)


def test_checkpoint_refuses_to_overwrite(tmp_path):
    path = tmp_path / "actor.pt"
    checkpoint.save_actor(path, tiny_actor())
    with pytest.raises(checkpoint.CheckpointError, match="exists"):
        checkpoint.save_actor(path, tiny_actor(1))


def test_checkpoint_detects_tampering(tmp_path):
    path = tmp_path / "actor.pt"
    checkpoint.save_actor(path, tiny_actor())
    payload = torch.load(path, map_location="cpu", weights_only=True)
    name = next(iter(payload["state"]))
    payload["state"][name] = payload["state"][name] + 1.0
    torch.save(payload, path)
    with pytest.raises(checkpoint.CheckpointError, match="hash mismatch"):
        checkpoint.load_actor(path)


def test_checkpoint_detects_architecture_mismatch(tmp_path):
    path = tmp_path / "actor.pt"
    checkpoint.save_actor(path, tiny_actor())
    payload = torch.load(path, map_location="cpu", weights_only=True)
    payload["config"]["hidden_dim"] = 64
    torch.save(payload, path)
    with pytest.raises(checkpoint.CheckpointError):
        checkpoint.load_actor(path)


def test_describe_reads_without_building_a_model(tmp_path):
    path = tmp_path / "actor.pt"
    checkpoint.save_actor(path, tiny_actor(), metadata={"route": "smoke"})
    described = checkpoint.describe(path)
    assert described["schema"] == checkpoint.SCHEMA
    assert described["metadata"]["route"] == "smoke"
    assert described["tensorCount"] > 0


def test_state_hash_is_stable_and_order_independent():
    model = tiny_actor(3)
    state = model.state_dict()
    reordered = {name: state[name] for name in reversed(list(state))}
    assert checkpoint.state_hash(state) == checkpoint.state_hash(reordered)


# ---------------------------------------------------------------------------
# pixels
# ---------------------------------------------------------------------------
def gradient_frame() -> np.ndarray:
    frame = np.zeros((pixels.FRAME_HEIGHT, pixels.FRAME_WIDTH, 3), dtype=np.uint8)
    rows = np.arange(pixels.FRAME_HEIGHT)[:, None]
    cols = np.arange(pixels.FRAME_WIDTH)[None, :]
    frame[..., 0] = (rows % 256).astype(np.uint8)
    frame[..., 1] = (cols % 256).astype(np.uint8)
    frame[..., 2] = 40
    return frame


def test_roi_matches_the_spec_constants():
    assert pixels.PLAYFIELD_HEIGHT == int(spec.PLAYFIELD_H) == 448
    assert pixels.PLAYFIELD_WIDTH == int(spec.PLAYFIELD_W) == 384
    view = pixels.crop_playfield(gradient_frame())
    assert view.roi == (int(spec.PLAYFIELD_X), int(spec.PLAYFIELD_Y), 384, 448)
    assert view.pixels.shape == (448, 384, 3)


def test_crop_uses_the_roi_offsets():
    frame = gradient_frame()
    view = pixels.crop_playfield(frame)
    x, y = int(spec.PLAYFIELD_X), int(spec.PLAYFIELD_Y)
    assert view.pixels[0, 0, 0] == frame[y, x, 0]
    assert view.pixels[0, 0, 1] == frame[y, x, 1]


def test_wrong_size_is_refused_rather_than_cropped():
    with pytest.raises(pixels.PixelError, match="client area"):
        pixels.crop_playfield(np.zeros((384, 512, 3), dtype=np.uint8))


def test_black_frame_is_refused():
    with pytest.raises(pixels.PixelError, match="black"):
        pixels.crop_playfield(np.zeros((480, 640, 3), dtype=np.uint8))


def test_uniform_playfield_is_refused_but_inspectable():
    frame = gradient_frame()
    frame[:] = 7
    with pytest.raises(pixels.PixelError, match="single colour"):
        pixels.crop_playfield(frame)
    view = pixels.crop_playfield(frame, allow_uniform=True)
    assert view.uniform is True


def test_actor_input_is_channel_first_float():
    view = pixels.crop_playfield(gradient_frame())
    array = view.as_actor_input()
    assert array.shape == (3, 448, 384)
    assert array.dtype == np.float32
    assert 0.0 <= float(array.min()) and float(array.max()) <= 1.0
    # Channel swap check: the red channel is the row gradient.
    assert array[0, 1, 0] > array[0, 0, 0]


def test_resize_is_explicit_and_shape_preserving():
    view = pixels.crop_playfield(gradient_frame())
    smaller = pixels.resize_bilinear(view.pixels, 112, 96)
    assert smaller.shape == (112, 96, 3)
    assert smaller.dtype == np.uint8


# ---------------------------------------------------------------------------
# fence pixel source
# ---------------------------------------------------------------------------
class FakeSample:
    def __init__(self, *, ticket=9, logic_frame=120, checks=None, pixels="PIX",
                 note=""):
        self.ticket = ticket
        self.telemetry = type("T", (), {"logic_frame": logic_frame})()
        self.checks = checks if checks is not None else {
            name: True for name in provenance.REQUIRED_CHECKS
        }
        self.pixels = pixels
        self.note = note


class FakeSampler:
    def __init__(self, *samples):
        self.samples = list(samples)
        self.calls = 0

    def next(self, timeout):
        self.calls += 1
        return self.samples.pop(0) if self.samples else None


def test_fence_source_marks_pixels_as_proven_only_with_all_checks():
    from touhou_rl.v380.fence import FencePixelSource

    source = FencePixelSource(FakeSampler(FakeSample()))
    observation = source.next_observation()
    assert observation.pixels_same_frame is True
    assert observation.frame == 120
    assert "13/13" in observation.note


def test_fence_source_refuses_a_failed_check():
    from touhou_rl.v380.fence import FencePixelSource

    checks = {name: True for name in provenance.REQUIRED_CHECKS}
    checks["pixels_frozen"] = False
    source = FencePixelSource(FakeSampler(FakeSample(checks=checks)))
    with pytest.raises(pixels.PixelError, match="pixels_frozen"):
        source.next_observation()


def test_fence_source_refuses_an_incomplete_check_list():
    from touhou_rl.v380.fence import FencePixelSource

    checks = {name: True for name in provenance.REQUIRED_CHECKS[:-1]}
    source = FencePixelSource(FakeSampler(FakeSample(checks=checks)))
    with pytest.raises(pixels.PixelError, match="incomplete"):
        source.next_observation()


def test_fence_source_refuses_missing_ticket_or_pixels():
    from touhou_rl.v380.fence import FencePixelSource

    with pytest.raises(pixels.PixelError, match="no ticket"):
        FencePixelSource(FakeSampler(FakeSample(ticket=0))).next_observation()
    with pytest.raises(pixels.PixelError, match="no pixels"):
        FencePixelSource(FakeSampler(FakeSample(pixels=None))).next_observation()


def test_fence_source_reports_a_timeout_instead_of_falling_back():
    from touhou_rl.v380.fence import FencePixelSource

    with pytest.raises(pixels.PixelError, match="no fence sample"):
        FencePixelSource(FakeSampler(), timeout=0.1).next_observation()


def test_exact_frame_record_round_trips_through_validation():
    from touhou_rl.v380.fence import FencePixelSource

    source = FencePixelSource(FakeSampler(FakeSample(ticket=41)))
    observation = source.next_observation()
    record = FencePixelSource.exact_frame(
        observation,
        image_sha256="F" * 64,
        image_path="frames/0000-ticket-000041.png",
        build=dict(GOOD_BUILD),
        environment=dict(GOOD_ENV),
        hold_us=7000,
    )
    assert record.ticket == 41
    assert provenance.problems(record) == []


def test_exact_frame_refuses_an_unproven_observation():
    from touhou_rl.v380.fence import FencePixelSource
    from touhou_rl.v380.live import LiveObservation

    observation = LiveObservation(frame=1, legacy={}, pixels="x", pixels_same_frame=False,
                                  note="no fence")
    with pytest.raises(pixels.PixelError, match="non-proven"):
        FencePixelSource.exact_frame(
            observation,
            image_sha256="F" * 64,
            image_path="x.png",
            build=dict(GOOD_BUILD),
            environment=dict(GOOD_ENV),
        )


def test_observation_without_pixels_is_refused():
    from touhou_rl.v380.live import LiveObservation

    observation = LiveObservation(frame=0, legacy={}, note="legacy only")
    with pytest.raises(pixels.PixelError, match="no pixels"):
        pixels.observation_to_tensor(observation)


def test_unproven_pixels_are_refused_for_supervision_but_allowed_for_inference():
    from touhou_rl.v380.live import LiveObservation

    observation = LiveObservation(
        frame=5,
        legacy={},
        pixels=gradient_frame(),
        pixels_same_frame=False,
        note="window grab outside the fence",
    )
    with pytest.raises(pixels.PixelError, match="not proven"):
        pixels.observation_to_tensor(observation, require_provenance=True)
    tensor = pixels.observation_to_tensor(observation, require_provenance=False)
    assert tensor.shape == (3, 448, 384)


def test_proven_observation_matches_the_direct_crop():
    from touhou_rl.v380.live import LiveObservation

    frame = gradient_frame()
    observation = LiveObservation(
        frame=1, legacy={}, pixels=frame, pixels_same_frame=True
    )
    tensor = pixels.observation_to_tensor(observation)
    expected = pixels.crop_playfield(frame).as_actor_input()
    assert np.array_equal(tensor, expected)
