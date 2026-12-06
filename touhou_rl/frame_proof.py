"""Frame-provenance records for captured samples.

The fence build can prove that a captured image and a state read describe the
same presented frame (``DATA-ACQUISITION.md`` §4.1, round26).  Everything else —
the canonical image, plain GDI capture — cannot, and must stay
``alignment_unknown``.  Downstream code must never have to guess which one it has:

* every captured frame carries a :class:`FrameProofRecord`;
* ``exact`` records are rejected unless all 13 checks passed and the build /
  address-table / environment identity is present;
* a dataset that mixes proof levels is refused outright, because "most frames are
  exact" is not a property anyone can use.

The 13 check names mirror ``touhou_rl.framefence.FenceFrameSampler``; the
canonical list lives here so a rename cannot silently drop a check.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping

PROOF_EXACT = "exact"
PROOF_UNKNOWN = "alignment_unknown"
PROOF_LEVELS = (PROOF_EXACT, PROOF_UNKNOWN)

# v3.7.5 explicit schema for anything this module writes or reads back as an
# exact-capture artifact (``proofs.jsonl`` rows and ``frame-proof.json``).  The
# legacy fence tools wrote a manifest without a version; both are readable, but
# only records validated against this schema may back an ``exact`` claim.
PROOF_SCHEMA = "v375-frame-proof/1"
PROOF_MANIFEST_NAME = "frame-proof.json"
PROOF_ROWS_NAME = "proofs.jsonl"
FRAMES_DIRNAME = "frames"
FAILURE_NAME = "exact-failure.json"
STATUS_COMPLETE = "complete"
STATUS_FAILED = "failed"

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
CHECK_COUNT = len(REQUIRED_CHECKS)

BUILD_IDENTITY_KEYS = ("exeSha256", "textSha256", "addressTableSha256")
ENVIRONMENT_KEYS = ("platform", "gpu", "python", "gitHead")
# The exact (v3.7.5) schema also records the display/window condition: a frame
# captured in a state where the window could not present is not evidence of the
# same pixels the game drew, so an "exact" dataset without it is incomplete.
ENVIRONMENT_KEYS_EXACT = ENVIRONMENT_KEYS + ("display",)

# Pixel-content contract: what ``pixel_sha256`` hashes.  Stated explicitly so a
# PNG-file SHA and a pixel-content SHA can never be confused for one another.
PIXEL_SHAPE = (480, 640, 3)
PIXEL_DTYPE = "uint8"
PIXEL_CHANNEL_ORDER = "RGB"


def pixel_contract() -> dict:
    """Machine-readable description of the array ``pixel_sha256`` hashes."""
    return {
        "shape": list(PIXEL_SHAPE),
        "dtype": PIXEL_DTYPE,
        "channelOrder": PIXEL_CHANNEL_ORDER,
        "byteOrder": "C",
    }


def normalize_sha256(value: object, *, field: str = "sha256") -> str:
    """Lower-case 64-hex normalisation for the v3.7.5 schema.

    The legacy fence tools emitted upper-case digests (``frame_proof.sha256_file``
    and ``frame_fence_capture.py`` do).  Reading normalises explicitly; the old
    evidence files are never rewritten in place.
    """
    text = str(value or "").strip()
    if len(text) != 64 or any(character not in "0123456789abcdefABCDEF" for character in text):
        raise ValueError(f"{field} must be 64 hex characters, got {value!r}")
    return text.lower()


def identity_ref(block: Mapping[str, object]) -> str:
    """Stable reference for a build/environment block (lower-case sha256)."""
    payload = json.dumps(dict(block), sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def pixel_sha256(image) -> str:
    """SHA256 of the raw pixel bytes, with the array shape/dtype made explicit.

    Refuses an array that does not match :func:`pixel_contract`.  This is *not*
    the PNG file hash: re-encoding the same pixels changes the file hash and not
    this one, and the exact schema records both.
    """
    import numpy as np

    array = np.asarray(image)
    if array.shape != PIXEL_SHAPE:
        raise ValueError(f"pixels must have shape {PIXEL_SHAPE}, got {array.shape}")
    if array.dtype != np.uint8:
        raise ValueError(f"pixels must be {PIXEL_DTYPE}, got {array.dtype}")
    if not array.flags["C_CONTIGUOUS"]:
        array = np.ascontiguousarray(array)
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def encode_png_bytes(image, *, compress_level: int = 1) -> bytes:
    """Encode a pixel array as PNG bytes, after checking the pixel contract."""
    from io import BytesIO

    import numpy as np
    from PIL import Image

    pixel_sha256(image)  # rejects a wrongly shaped/dtyped array before any write
    buffer = BytesIO()
    Image.fromarray(np.ascontiguousarray(np.asarray(image))).save(
        buffer, format="PNG", compress_level=int(compress_level)
    )
    return buffer.getvalue()


def decode_png_pixels(path) -> "object":
    """Decode a PNG back to the contracted RGB array (used by deep audit)."""
    import numpy as np
    from PIL import Image

    with Image.open(Path(path)) as handle:
        array = np.asarray(handle.convert(PIXEL_CHANNEL_ORDER), dtype=np.uint8)
    if array.shape != PIXEL_SHAPE:
        raise ValueError(f"{path}: decoded pixels have shape {array.shape}, expected {PIXEL_SHAPE}")
    return np.ascontiguousarray(array)




@dataclass(frozen=True)
class FrameProofRecord:
    """Provenance of one captured frame.

    Fields from ``sample_index`` on were added by v3.7.5 WP1.1; all have
    defaults so records built by the older fence tools still load unchanged.
    ``build``/``environment`` may be left empty when the record references a
    dataset-level identity instead (``build_ref``/``environment_ref``); the
    validator takes the dataset identity as an explicit fallback.
    """

    proof: str
    logic_frame: int
    ticket: int | None = None
    checks: Mapping[str, bool] = field(default_factory=dict)
    image_sha256: str = ""
    image_path: str = ""
    build: Mapping[str, str] = field(default_factory=dict)
    environment: Mapping[str, object] = field(default_factory=dict)
    hold_us: int | None = None
    note: str = ""
    # --- v3.7.5 exact schema -------------------------------------------
    sample_index: int | None = None
    hold_phase: int | None = None
    pixel_sha256: str = ""
    state_summary: Mapping[str, object] = field(default_factory=dict)
    input_readback: int | None = None
    timings_us: Mapping[str, float] = field(default_factory=dict)
    build_ref: str = ""
    environment_ref: str = ""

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
            "holdUs": None if self.hold_us is None else int(self.hold_us),
            "note": self.note,
            "sampleIndex": None if self.sample_index is None else int(self.sample_index),
            "holdPhase": None if self.hold_phase is None else int(self.hold_phase),
            "pixelSha256": self.pixel_sha256,
            "stateSummary": dict(self.state_summary),
            "inputReadback": None if self.input_readback is None else int(self.input_readback),
            "timingsUs": {
                str(key): round(float(value), 1) for key, value in dict(self.timings_us).items()
            },
            "buildRef": self.build_ref,
            "environmentRef": self.environment_ref,
        }


_ROW_FIELDS = frozenset(
    {
        "proof",
        "logicFrame",
        "ticket",
        "checks",
        "imageSha256",
        "imagePath",
        "build",
        "environment",
        "holdUs",
        "note",
        "sampleIndex",
        "holdPhase",
        "pixelSha256",
        "stateSummary",
        "inputReadback",
        "timingsUs",
        "buildRef",
        "environmentRef",
    }
)


def record_from_dict(payload: Mapping[str, object]) -> FrameProofRecord:
    """Read one proof row back, refusing unknown fields.

    An unknown field means the row is from a newer/foreign schema; silently
    ignoring it would let an unreviewed claim ride along inside an exact dataset.
    """
    unknown = sorted(set(payload) - _ROW_FIELDS)
    if unknown:
        raise ValueError(f"unknown frame-proof fields: {unknown}")
    ticket = payload.get("ticket")
    hold_us = payload.get("holdUs")
    sample_index = payload.get("sampleIndex")
    hold_phase = payload.get("holdPhase")
    readback = payload.get("inputReadback")
    return FrameProofRecord(
        proof=str(payload.get("proof", "")),
        logic_frame=int(payload.get("logicFrame", -1)),
        ticket=None if ticket is None else int(ticket),
        checks={str(key): bool(value) for key, value in dict(payload.get("checks") or {}).items()},
        image_sha256=str(payload.get("imageSha256", "")),
        image_path=str(payload.get("imagePath", "")),
        build={str(key): str(value) for key, value in dict(payload.get("build") or {}).items()},
        environment=dict(payload.get("environment") or {}),
        hold_us=None if hold_us is None else int(hold_us),
        note=str(payload.get("note", "")),
        sample_index=None if sample_index is None else int(sample_index),
        hold_phase=None if hold_phase is None else int(hold_phase),
        pixel_sha256=str(payload.get("pixelSha256", "")),
        state_summary=dict(payload.get("stateSummary") or {}),
        input_readback=None if readback is None else int(readback),
        timings_us={
            str(key): float(value) for key, value in dict(payload.get("timingsUs") or {}).items()
        },
        build_ref=str(payload.get("buildRef", "")),
        environment_ref=str(payload.get("environmentRef", "")),
    )



def unknown_record(logic_frame: int, **kwargs) -> FrameProofRecord:
    """A frame the capture path cannot prove; the honest default."""
    return FrameProofRecord(proof=PROOF_UNKNOWN, logic_frame=int(logic_frame), **kwargs)


def missing_or_failed_checks(checks: Mapping[str, bool]) -> tuple[list[str], list[str], list[str]]:
    """``(missing, failed, extra)`` for the 13 canonical checks.

    ``all(checks.values())`` is ``True`` for an *empty* mapping, so every caller
    that makes an exact claim must use this instead of a truthiness shortcut.
    """
    missing = [name for name in REQUIRED_CHECKS if name not in checks]
    failed = [name for name in REQUIRED_CHECKS if checks.get(name) is not True]
    extra = [name for name in checks if name not in REQUIRED_CHECKS]
    return missing, failed, extra


def validate_exact(
    record: FrameProofRecord,
    *,
    build: Mapping[str, str] | None = None,
    environment: Mapping[str, object] | None = None,
    environment_keys: tuple[str, ...] = ENVIRONMENT_KEYS,
) -> list[str]:
    """Reasons why ``record`` cannot be labelled ``exact`` (empty == it can).

    ``build``/``environment`` are dataset-level fallbacks for the v3.7.5 rows
    that reference the manifest identity instead of repeating it per row.
    """
    problems: list[str] = []
    identity = dict(record.build) or dict(build or {})
    fingerprint = dict(record.environment) or dict(environment or {})
    if record.proof != PROOF_EXACT:
        problems.append(f"proof is {record.proof!r}, not {PROOF_EXACT!r}")
    if record.ticket is None or int(record.ticket) <= 0:
        problems.append("missing ticket")
    if not isinstance(record.logic_frame, int) or record.logic_frame < 0:
        problems.append("invalid logicFrame")
    missing, failed, _extra = missing_or_failed_checks(record.checks)
    if missing:
        problems.append(f"missing checks: {','.join(missing)}")
    if failed:
        problems.append(f"failed checks: {','.join(failed)}")
    try:
        normalize_sha256(record.image_sha256, field="imageSha256")
    except ValueError:
        # Accept lower-case (v3.7.5) and upper-case (legacy fence tool) digests.
        problems.append("imageSha256 must be 64 hex characters")
    if not record.image_path:
        problems.append("missing imagePath")
    for key in BUILD_IDENTITY_KEYS:
        if not identity.get(key):
            problems.append(f"missing build.{key}")
    for key in environment_keys:
        if key not in fingerprint or not fingerprint.get(key):
            problems.append(f"missing environment.{key}")
    return problems


def validate_exact_row(
    record: FrameProofRecord,
    *,
    build: Mapping[str, str] | None = None,
    environment: Mapping[str, object] | None = None,
) -> list[str]:
    """Stricter v3.7.5 row validation used by the exact dataset audit.

    Beyond :func:`validate_exact` this requires the per-frame fields the trial
    capture contract names: sample index, hold phase, pixel-content SHA, state
    summary, read-back input, reader timings, and identity references that match
    the dataset-level build/environment blocks.
    """
    problems = validate_exact(
        record, build=build, environment=environment, environment_keys=ENVIRONMENT_KEYS_EXACT
    )
    if record.sample_index is None or int(record.sample_index) < 0:
        problems.append("missing sampleIndex")
    if record.hold_phase is None or int(record.hold_phase) != 1:
        problems.append("holdPhase must be 1 for a frame read inside the hold")
    try:
        normalize_sha256(record.pixel_sha256, field="pixelSha256")
    except ValueError:
        problems.append("pixelSha256 must be 64 hex characters (pixel content, not the PNG file)")
    if not record.state_summary:
        problems.append("missing stateSummary")
    if record.input_readback is None:
        problems.append("missing inputReadback")
    if "total" not in record.timings_us:
        problems.append("missing timingsUs.total")
    if record.hold_us is None or int(record.hold_us) < 0:
        problems.append("missing holdUs")
    if build is not None:
        expected = identity_ref(build)
        if record.build_ref and record.build_ref != expected:
            problems.append("buildRef does not match the dataset build identity")
        elif not record.build_ref and not record.build:
            problems.append("missing buildRef")
    if environment is not None:
        expected = identity_ref(environment)
        if record.environment_ref and record.environment_ref != expected:
            problems.append("environmentRef does not match the dataset environment")
        elif not record.environment_ref and not record.environment:
            problems.append("missing environmentRef")
    return problems


def require_exact(records: Iterable[FrameProofRecord]) -> None:
    """Raise unless every record is a valid ``exact`` record."""
    reasons: list[str] = []
    for index, record in enumerate(records):
        problems = validate_exact(record)
        if problems:
            reasons.append(f"record {index}: {'; '.join(problems)}")
    if reasons:
        raise ValueError("dataset is not exact:\n" + "\n".join(reasons))


def proof_levels(records: Iterable[FrameProofRecord]) -> set[str]:
    return {record.proof for record in records}


def require_homogeneous(records: Iterable[FrameProofRecord]) -> str:
    """Return the single proof level of a dataset, refusing a mixed one."""
    records = list(records)
    levels = proof_levels(records)
    if not records:
        raise ValueError("empty dataset")
    if len(levels) != 1:
        raise ValueError(f"mixed proof levels: {sorted(levels)}")
    level = levels.pop()
    if level not in PROOF_LEVELS:
        raise ValueError(f"unknown proof level {level!r}")
    return level


def summarize(records: Iterable[FrameProofRecord]) -> dict:
    """Manifest-friendly summary; refuses mixed levels like ``require_homogeneous``."""
    records = list(records)
    level = require_homogeneous(records)
    exact_valid = sum(1 for record in records if not validate_exact(record))
    return {
        "frameProof": level,
        "frames": len(records),
        "exactValidFrames": exact_valid,
        "checkNames": list(REQUIRED_CHECKS),
        "checkCount": CHECK_COUNT,
        "imageHashes": len({record.image_sha256 for record in records}),
    }


def environment_fingerprint(extra: Mapping[str, object] | None = None) -> dict:
    """Stable identity of the capture environment.

    Deliberately small: the fields that change *whether* an exact claim holds
    (OS, GPU driver, window mode) rather than everything about the machine.
    """
    import platform
    import sys

    fingerprint: dict[str, object] = {
        "platform": platform.platform(),
        "python": sys.version.split()[0],
        "machine": platform.machine(),
    }
    if extra:
        fingerprint.update(dict(extra))
    return fingerprint


def sha256_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()
