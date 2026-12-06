"""Strict frame provenance for v3.8.0.

``touhou_rl.frame_proof`` is the historical schema from round26; it is left
untouched.  This module is the stricter one the review asked for (X6):

* the identity fields round26's thaw rule actually requires are all mandatory --
  including the linker-map SHA, the GPU driver, the window mode, the client size
  and the input backend, which the old schema does not demand;
* a record may not claim ``exact`` for a canonical (unmodified) image: there is
  no presentation fence there;
* **repeated images are a diagnostic, never a failure.**  Two different logical
  frames may legitimately render identical pixels (静止, discrete animation, no
  visible change), and identical pixels never proved same-frame either.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping

PROOF_EXACT = "exact"
PROOF_UNKNOWN = "alignment_unknown"

REQUIRED_CHECKS = (
    "hold_stable",
    "player_position",
    "player_velocity",
    "player_state",
    "focus_mode",
    "gameplay_frame",
    "stage_frames",
    "input_mask",
    "active_bullets",
    "bullet_digest",
    "enemy_digest",
    "pixels_frozen",
    "pixels_match_backbuffer",
)

#: Round26 thaw rule v2, field by field.
BUILD_KEYS = ("exeSha256", "textSha256", "addressTableSha256", "mapSha256")
ENVIRONMENT_KEYS = (
    "platform",
    "gpu",
    "driver",
    "python",
    "gitHead",
    "windowMode",
    "clientSize",
    "inputBackend",
)


@dataclass(frozen=True)
class ExactFrame:
    """One captured sample and the evidence that it belongs to ``logic_frame``."""

    proof: str
    logic_frame: int
    ticket: int | None
    checks: Mapping[str, bool]
    image_sha256: str
    image_path: str
    build: Mapping[str, str]
    environment: Mapping[str, object]
    canonical_image: bool = False
    hold_us: int | None = None
    note: str = ""

    def as_dict(self) -> dict:
        return {
            "proof": self.proof,
            "logicFrame": int(self.logic_frame),
            "ticket": None if self.ticket is None else int(self.ticket),
            "checks": dict(self.checks),
            "imageSha256": self.image_sha256,
            "imagePath": self.image_path,
            "build": dict(self.build),
            "environment": dict(self.environment),
            "canonicalImage": bool(self.canonical_image),
            "holdUs": None if self.hold_us is None else int(self.hold_us),
            "note": self.note,
        }


def _is_sha256_upper(value: str) -> bool:
    return len(value) == 64 and all(character in "0123456789ABCDEF" for character in value)


def problems(frame: ExactFrame) -> list[str]:
    """Every reason ``frame`` may not be used as exact geometry supervision."""
    found: list[str] = []
    if frame.proof != PROOF_EXACT:
        found.append(f"proof is {frame.proof!r}")
    if frame.canonical_image:
        found.append(
            "canonical image: there is no presentation fence, so same-frame cannot "
            "be claimed (use the fence variant)"
        )
    if frame.ticket is None or int(frame.ticket) <= 0:
        found.append("missing ticket")
    if int(frame.logic_frame) < 0:
        found.append("invalid logicFrame")
    missing = [name for name in REQUIRED_CHECKS if name not in frame.checks]
    if missing:
        found.append("missing checks: " + ",".join(missing))
    failed = [name for name in REQUIRED_CHECKS if frame.checks.get(name) is not True]
    if failed:
        found.append("failed checks: " + ",".join(failed))
    if not _is_sha256_upper(frame.image_sha256):
        found.append("imageSha256 must be 64 upper-case hex characters")
    if not frame.image_path:
        found.append("missing imagePath")
    for key in BUILD_KEYS:
        if not frame.build.get(key):
            found.append(f"missing build.{key}")
    for key in ENVIRONMENT_KEYS:
        if key not in frame.environment or frame.environment[key] in (None, ""):
            found.append(f"missing environment.{key}")
    return found


def require_exact(frames: Iterable[ExactFrame]) -> None:
    reasons: list[str] = []
    for index, frame in enumerate(frames):
        found = problems(frame)
        if found:
            reasons.append(f"frame {index}: " + "; ".join(found))
    if reasons:
        raise ValueError("dataset is not exact:\n" + "\n".join(reasons))


@dataclass
class DatasetSummary:
    frames: int
    exact_valid: int
    distinct_images: int
    duplicate_images: int
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "frames": self.frames,
            "exactValidFrames": self.exact_valid,
            "distinctImages": self.distinct_images,
            "duplicateImages": self.duplicate_images,
            # Repeated pixels are reported, never turned into a failure (X6).
            "duplicateImagesAreDiagnostic": True,
            "notes": list(self.notes),
        }


def summarize(frames: Iterable[ExactFrame]) -> DatasetSummary:
    frames = list(frames)
    if not frames:
        raise ValueError("empty dataset")
    valid = sum(1 for frame in frames if not problems(frame))
    hashes = [frame.image_sha256 for frame in frames]
    distinct = len(set(hashes))
    duplicates = len(hashes) - distinct
    notes: list[str] = []
    if duplicates:
        notes.append(
            f"{duplicates} repeated image(s): legal for static or discrete-animation "
            "frames; provenance is decided by ticket/hold/checks, not by pixel novelty"
        )
    return DatasetSummary(
        frames=len(frames),
        exact_valid=valid,
        distinct_images=distinct,
        duplicate_images=duplicates,
        notes=notes,
    )
