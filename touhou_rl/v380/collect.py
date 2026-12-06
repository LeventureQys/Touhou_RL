"""Persisting proven transitions for v3.8.0.

The collector is the bridge between the fence-stepping environment and a dataset:

* every accepted observation is cropped with :func:`touhou_rl.v380.pixels.crop_playfield`
  and stored as a compressed ``uint8`` ``npz`` under ``pixels/``;
* a ``frames.jsonl`` row ties each file to its logical frame, ticket and SHA-256;
* the same run records :class:`PolicyStep` objects, so the ``RolloutRecorder``
  already holds the transitions the learner will pack.

Sizes are reported rather than assumed: the raw playfield is 448x384x3 bytes, and
the compressed file is what actually lands on disk.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .pixels import crop_playfield


@dataclass
class FrameWriter:
    """Write proven playfields and the index that makes them auditable."""

    out_dir: Path
    save_pixels: bool = True
    rows: list[dict] = field(default_factory=list)
    raw_bytes: int = 0
    stored_bytes: int = 0

    def __post_init__(self) -> None:
        self.out_dir = Path(self.out_dir)
        # A rerun is a new directory, never an overwrite of evidence.
        self.out_dir.mkdir(parents=True, exist_ok=False)
        self.pixels_dir = self.out_dir / "pixels"
        if self.save_pixels:
            self.pixels_dir.mkdir()
        self._index_path = self.out_dir / "frames.jsonl"
        self._index = self._index_path.open("x", encoding="utf-8")

    def write(self, observation: Any) -> dict:
        view = crop_playfield(observation.pixels)
        row = {
            "logicFrame": int(observation.frame),
            "frame": int(observation.frame),
            "proof": "exact" if getattr(observation, "pixels_same_frame", False) else "unknown",
            "note": getattr(observation, "note", ""),
        }
        array = view.pixels
        self.raw_bytes += int(array.nbytes)
        if self.save_pixels:
            name = f"frame-{row['logicFrame']:08d}.npz"
            path = self.pixels_dir / name
            if path.exists():
                raise FileExistsError(f"{path} already written: frames must not collide")
            np.savez_compressed(path, pixels=array)
            digest = hashlib.sha256(path.read_bytes()).hexdigest().upper()
            size = path.stat().st_size
            self.stored_bytes += size
            row.update(
                {
                    "file": f"pixels/{name}",
                    "sha256": digest,
                    "bytes": size,
                    "shape": list(array.shape),
                }
            )
        else:
            row["sha256"] = hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest().upper()
        self.rows.append(row)
        self._index.write(json.dumps(row, sort_keys=True) + "\n")
        self._index.flush()
        return row

    def close(self) -> None:
        if not self._index.closed:
            self._index.close()

    def summary(self) -> dict:
        hashes = [row["sha256"] for row in self.rows if "sha256" in row]
        return {
            "frames": len(self.rows),
            "distinctImages": len(set(hashes)),
            "rawBytes": self.raw_bytes,
            "storedBytes": self.stored_bytes,
            "compressionRatio": (
                round(self.raw_bytes / self.stored_bytes, 2) if self.stored_bytes else None
            ),
        }


__all__ = ["FrameWriter"]
