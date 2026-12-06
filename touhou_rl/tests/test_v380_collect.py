"""Collector tests: proven playfields land on disk with an auditable index.

Uses synthetic 640x480 frames (no game, no fence).  The point is that the same
observation is written once, its SHA matches the file, and the index row carries
the logical frame -- the three things that make a frame usable later.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from touhou_rl import spec
from touhou_rl.v380.collect import FrameWriter
from touhou_rl.v380.live import LiveObservation


def frame(value: int = 40) -> np.ndarray:
    array = np.zeros((480, 640, 3), dtype=np.uint8)
    array[..., 0] = value
    array[100:200, 100:200, 1] = 200  # something non-uniform inside the playfield
    return array


def observation(frame_index: int, *, proven: bool = True) -> LiveObservation:
    return LiveObservation(
        frame=frame_index,
        legacy={},
        pixels=frame(frame_index % 256),
        pixels_same_frame=proven,
        note=f"fence ticket {frame_index}, 13/13 checks",
    )


def test_writer_stores_npz_and_index(tmp_path):
    writer = FrameWriter(tmp_path / "ds")
    row = writer.write(observation(101))
    writer.close()

    assert row["file"].startswith("pixels/frame-00000101.npz")
    assert row["proof"] == "exact"
    assert row["shape"] == [448, 384, 3]
    stored = tmp_path / "ds" / row["file"]
    assert stored.is_file()
    import hashlib

    assert hashlib.sha256(stored.read_bytes()).hexdigest().upper() == row["sha256"]

    saved = np.load(stored)["pixels"]
    assert saved.shape == (448, 384, 3)
    assert saved.dtype == np.uint8

    lines = (tmp_path / "ds" / "frames.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["logicFrame"] == 101


def test_two_observations_produce_two_distinct_files(tmp_path):
    writer = FrameWriter(tmp_path / "ds")
    first = writer.write(observation(1))
    second = writer.write(observation(2))
    writer.close()
    assert first["file"] != second["file"]
    summary = writer.summary()
    assert summary["frames"] == 2
    assert summary["distinctImages"] == 2
    assert summary["storedBytes"] > 0
    assert summary["compressionRatio"] and summary["compressionRatio"] > 1.0


def test_same_frame_written_twice_is_refused(tmp_path):
    writer = FrameWriter(tmp_path / "ds")
    writer.write(observation(7))
    with pytest.raises(FileExistsError):
        writer.write(observation(7))
    writer.close()


def test_unproven_observation_is_marked_unknown_not_exact(tmp_path):
    writer = FrameWriter(tmp_path / "ds")
    row = writer.write(observation(9, proven=False))
    writer.close()
    assert row["proof"] == "unknown"


def test_writer_refuses_an_existing_directory(tmp_path):
    (tmp_path / "ds").mkdir()
    with pytest.raises(FileExistsError):
        FrameWriter(tmp_path / "ds")


def test_metadata_only_mode_writes_no_files(tmp_path):
    writer = FrameWriter(tmp_path / "ds", save_pixels=False)
    row = writer.write(observation(3))
    writer.close()
    assert "file" not in row
    assert not (tmp_path / "ds" / "pixels").exists()
    assert len(row["sha256"]) == 64


def test_writer_crops_to_the_spec_roi(tmp_path):
    writer = FrameWriter(tmp_path / "ds")
    raw = frame(10)
    raw[0:16, :, :] = 255  # outside the playfield (top border)
    observation_row = LiveObservation(
        frame=5, legacy={}, pixels=raw, pixels_same_frame=True, note="fence ticket 5, 13/13"
    )
    row = writer.write(observation_row)
    writer.close()
    saved = np.load(tmp_path / "ds" / row["file"])["pixels"]
    # The bright top border is outside (spec.PLAYFIELD_Y = 16), so it must be gone.
    assert saved.max() < 255
    assert row["shape"] == [448, 384, 3]
