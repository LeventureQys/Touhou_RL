"""Audit an exact-capture dataset before it can back labels, splits or training.

The proof manifest is a *claim*; this module recomputes the claim from the bytes
on disk.  Two modes:

* structural (default) - manifest shape, completion status, proof-row count and
  order, ticket/logic-frame monotonicity, the 13 named checks, the shard
  ``proof_index`` coverage, PNG presence/size, and the proof-row file hash;
* ``deep=True`` - additionally re-hashes every PNG, decodes it and compares the
  pixel-content SHA, and re-verifies the build identity (exe / map / address
  table) against the files it names.

Everything is refused rather than warned: an exact dataset that cannot be
re-verified is indistinguishable from one that was assembled by hand, which is
exactly what the manifest is supposed to rule out.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from . import frame_proof
from .pipeline.manifest import ManifestError


class ExactAuditError(ManifestError):
    """A dataset does not satisfy the exact-capture contract."""


def _resolve_inside(dataset_dir: Path, relative: object) -> Path:
    """Resolve a manifest path, refusing absolute paths and escapes."""
    text = str(relative or "").strip()
    if not text:
        raise ExactAuditError("empty path in the proof manifest")
    candidate = Path(text)
    if candidate.is_absolute():
        raise ExactAuditError(f"proof path must be relative to the dataset root: {text}")
    root = Path(dataset_dir).resolve()
    resolved = (root / candidate).resolve()
    try:
        resolved.relative_to(root)
    except ValueError as exc:
        raise ExactAuditError(f"proof path escapes the dataset root: {text}") from exc
    return resolved


def load_proof_manifest(dataset_dir: Path) -> tuple[dict | None, Path]:
    """Read ``frame-proof.json``; ``(None, path)`` when the dataset has none."""
    path = Path(dataset_dir) / frame_proof.PROOF_MANIFEST_NAME
    if not path.is_file():
        return None, path
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ExactAuditError(f"{path}: unreadable proof manifest ({exc})") from exc
    if payload.get("schema") != frame_proof.PROOF_SCHEMA:
        raise ExactAuditError(
            f"{path}: schema {payload.get('schema')!r} != {frame_proof.PROOF_SCHEMA!r}"
        )
    return payload, path


def _shard_frames(dataset_dir: Path) -> dict[str, int]:
    from .dataset import discover_shards

    frames: dict[str, int] = {}
    for path in discover_shards(Path(dataset_dir)):
        with np.load(path) as data:
            frames[path.name] = int(data["action"].shape[0])
    return frames


def _read_proof_rows(dataset_dir: Path, manifest: dict) -> list[frame_proof.FrameProofRecord]:
    path = _resolve_inside(dataset_dir, frame_proof.PROOF_ROWS_NAME)
    if not path.is_file():
        raise ExactAuditError(f"missing proof rows {path.name}")
    rows: list[frame_proof.FrameProofRecord] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            raise ExactAuditError(f"{path.name}: blank row at line {line_number}")
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ExactAuditError(f"{path.name}: unreadable row {line_number} ({exc})") from exc
        try:
            rows.append(frame_proof.record_from_dict(payload))
        except (TypeError, ValueError) as exc:
            raise ExactAuditError(f"{path.name}: row {line_number} is invalid ({exc})") from exc
    return rows


def _check_build_identity(manifest: dict) -> None:
    """Deep check: the named build files still hash to the recorded identity."""
    from . import exact_capture

    build = dict(manifest.get("build") or {})
    for key in frame_proof.BUILD_IDENTITY_KEYS:
        if not build.get(key):
            raise ExactAuditError(f"proof manifest is missing build.{key}")
    paths = {
        "exe": build.get("exe"),
        "map": build.get("map"),
        "addressTable": build.get("addressTable"),
    }
    missing = [name for name, value in paths.items() if not value]
    if missing:
        raise ExactAuditError(f"proof manifest is missing build paths: {missing}")
    resolved = {name: exact_capture._resolve_repo_path(str(value)) for name, value in paths.items()}
    absent = [f"{name}={path}" for name, path in resolved.items() if not path.is_file()]
    if absent:
        raise ExactAuditError(f"deep audit cannot re-verify the build identity: missing {absent}")
    expected = {
        "exe": build["exeSha256"],
        "map": build["mapSha256"],
        "addressTable": build["addressTableSha256"],
    }
    for name, path in resolved.items():
        actual = exact_capture.sha256_file_lower(path)
        try:
            recorded = frame_proof.normalize_sha256(expected[name], field=name)
        except ValueError as exc:
            raise ExactAuditError(f"proof manifest build.{name}: {exc}") from exc
        if actual != recorded:
            raise ExactAuditError(
                f"deep audit: {name} {path} hashes to {actual}, manifest records {recorded}"
            )
    exe_sha = frame_proof.normalize_sha256(build["exeSha256"], field="exeSha256")
    text_sha = frame_proof.normalize_sha256(build.get("textSha256"), field="textSha256")
    if exe_sha in exact_capture.CANONICAL_EXE_SHA256 or text_sha in exact_capture.CANONICAL_TEXT_SHA256:
        raise ExactAuditError(
            "proof manifest names a canonical image; canonical pixels cannot back an exact claim"
        )
    image = exact_capture.pe_image(resolved["exe"])
    if image["textSha256"] != text_sha:
        raise ExactAuditError(
            f"deep audit: {resolved['exe']} .text hashes to {image['textSha256']}, "
            f"manifest records {text_sha}"
        )
    table = json.loads(resolved["addressTable"].read_text(encoding="utf-8"))
    table_map_sha = frame_proof.normalize_sha256(table.get("mapSha256"), field="mapSha256")
    if table_map_sha != frame_proof.normalize_sha256(build["mapSha256"], field="mapSha256"):
        raise ExactAuditError("address table does not belong to the recorded linker map")


def _audit_exact(
    dataset_dir: Path,
    manifest: dict,
    *,
    deep: bool,
) -> dict:
    if manifest.get("status") != frame_proof.STATUS_COMPLETE:
        raise ExactAuditError(
            f"proof manifest status is {manifest.get('status')!r}, not {frame_proof.STATUS_COMPLETE!r}"
        )
    if manifest.get("invalidExact"):
        raise ExactAuditError("proof manifest is marked invalidExact")
    level = manifest.get("frameProof")
    if level != frame_proof.PROOF_EXACT:
        raise ExactAuditError(f"proof manifest claims {level!r}, expected exact")
    if list(manifest.get("checkNames") or []) != list(frame_proof.REQUIRED_CHECKS):
        raise ExactAuditError("proof manifest checkNames do not match the 13 canonical checks")
    if int(manifest.get("checkCount", 0)) != frame_proof.CHECK_COUNT:
        raise ExactAuditError("proof manifest checkCount is not 13")
    frames = int(manifest.get("frames", 0))
    if frames <= 0:
        raise ExactAuditError("proof manifest describes an empty dataset")
    if int(manifest.get("exactValidFrames", -1)) != frames:
        raise ExactAuditError(
            f"exactValidFrames {manifest.get('exactValidFrames')!r} != frames {frames}"
        )
    if int(manifest.get("discarded", -1)) != 0:
        raise ExactAuditError(f"published exact run recorded discarded={manifest.get('discarded')!r}")
    requested = manifest.get("requestedFrames")
    if requested is not None and int(requested) < frames:
        raise ExactAuditError(f"frames {frames} exceed requestedFrames {requested}")
    # A published success manifest and a failure marker must never coexist.
    failure_path = Path(dataset_dir) / frame_proof.FAILURE_NAME
    if failure_path.exists():
        raise ExactAuditError(f"dataset carries a failure marker {failure_path.name}: invalid_exact")

    build = dict(manifest.get("build") or {})
    environment = dict(manifest.get("environment") or {})
    for key in frame_proof.ENVIRONMENT_KEYS_EXACT:
        if not environment.get(key):
            raise ExactAuditError(f"proof manifest is missing environment.{key}")

    rows = _read_proof_rows(dataset_dir, manifest)
    if len(rows) != frames:
        raise ExactAuditError(f"{len(rows)} proof rows for {frames} frames")
    reasons: list[str] = []
    for position, record in enumerate(rows):
        if record.proof != frame_proof.PROOF_EXACT:
            reasons.append(f"row {position}: proof is {record.proof!r} (mixed proof levels)")
            continue
        problems = frame_proof.validate_exact_row(record, build=build, environment=environment)
        if record.sample_index != position:
            problems.append(f"sampleIndex {record.sample_index!r} != {position}")
        if problems:
            reasons.append(f"row {position}: {'; '.join(problems)}")
            if len(reasons) >= 8:
                break
    if reasons:
        raise ExactAuditError("exact proof rows are invalid:\n" + "\n".join(reasons))
    tickets = [int(record.ticket) for record in rows]
    if any(a >= b for a, b in zip(tickets, tickets[1:])):
        raise ExactAuditError("tickets are not strictly increasing across proof rows")
    logic_frames = [record.logic_frame for record in rows]
    if any(a > b for a, b in zip(logic_frames, logic_frames[1:])):
        raise ExactAuditError("logic frames are not monotonic across proof rows")

    # -- artifacts ------------------------------------------------------
    artifacts = list(manifest.get("artifacts") or [])
    if len(artifacts) != frames:
        raise ExactAuditError(f"manifest lists {len(artifacts)} artifacts for {frames} frames")
    seen_paths: set[str] = set()
    for position, artifact in enumerate(artifacts):
        relative = str(artifact.get("path", ""))
        if relative in seen_paths:
            raise ExactAuditError(f"duplicate artifact path {relative!r}")
        seen_paths.add(relative)
        path = _resolve_inside(dataset_dir, relative)
        if not path.is_file():
            raise ExactAuditError(f"artifact {relative} is missing")
        recorded_bytes = int(artifact.get("bytes", -1))
        if path.stat().st_size != recorded_bytes:
            raise ExactAuditError(f"artifact {relative} size {path.stat().st_size} != {recorded_bytes}")
        recorded_sha = frame_proof.normalize_sha256(artifact.get("sha256"), field="artifactSha256")
        if recorded_sha != frame_proof.normalize_sha256(rows[position].image_sha256, field="imageSha256"):
            raise ExactAuditError(f"artifact {relative} SHA does not match proof row {position}")
        if deep:
            from .exact_capture import sha256_file_lower

            if sha256_file_lower(path) != recorded_sha:
                raise ExactAuditError(f"deep audit: artifact {relative} does not match its SHA")
            try:
                decoded = frame_proof.decode_png_pixels(path)
            except Exception as exc:
                raise ExactAuditError(f"deep audit: artifact {relative} cannot be decoded ({exc})") from exc
            if frame_proof.pixel_sha256(decoded) != frame_proof.normalize_sha256(
                rows[position].pixel_sha256, field="pixelSha256"
            ):
                raise ExactAuditError(f"deep audit: artifact {relative} pixel content changed")
    frames_dir = Path(dataset_dir) / frame_proof.FRAMES_DIRNAME
    on_disk = sorted(entry.name for entry in frames_dir.iterdir() if entry.is_file()) if frames_dir.is_dir() else []
    expected = sorted(Path(path).name for path in seen_paths)
    if on_disk != expected:
        raise ExactAuditError(
            f"{frame_proof.FRAMES_DIRNAME}/ holds {len(on_disk)} files for {len(expected)} artifacts"
        )

    # -- proof row file and shard association ---------------------------
    rows_path = _resolve_inside(dataset_dir, frame_proof.PROOF_ROWS_NAME)
    proof_rows = dict(manifest.get("proofRows") or {})
    if int(proof_rows.get("rows", -1)) != frames:
        raise ExactAuditError(f"proofRows.rows {proof_rows.get('rows')!r} != frames {frames}")
    from .exact_capture import sha256_file_lower

    if sha256_file_lower(rows_path) != frame_proof.normalize_sha256(
        proof_rows.get("sha256"), field="proofRows.sha256"
    ):
        raise ExactAuditError("proof rows file changed since the manifest was published")

    disk_shards = _shard_frames(dataset_dir)
    listed = list(manifest.get("shards") or [])
    if not listed:
        raise ExactAuditError("proof manifest lists no shards")
    listed_names = [str(entry.get("name", "")) for entry in listed]
    extra_shards = sorted(set(disk_shards) - set(listed_names))
    if extra_shards:
        raise ExactAuditError(f"shards on disk are not in the proof manifest: {extra_shards[:3]}")
    combined: list[int] = []
    for entry in listed:
        name = str(entry.get("name", ""))
        path = _resolve_inside(dataset_dir, name)
        if not path.is_file():
            raise ExactAuditError(f"shard {name} is missing")
        if int(entry.get("frames", -1)) != disk_shards.get(name):
            raise ExactAuditError(f"shard {name} frame count changed")
        with np.load(path) as data:
            if "proof_index" not in data.files:
                raise ExactAuditError(f"shard {name} has no explicit proof_index array")
            index = np.asarray(data["proof_index"])
            if index.ndim != 1 or index.shape[0] != int(data["action"].shape[0]):
                raise ExactAuditError(f"shard {name}: proof_index does not match its frames")
            combined.extend(int(value) for value in index)
    if combined != list(range(frames)):
        raise ExactAuditError(
            f"shard proof_index arrays do not cover the {frames} proof rows one-to-one"
        )
    # sidecars must not contradict the dataset-level proof level
    for name in listed_names:
        sidecar = Path(dataset_dir) / f"{name}.json"
        if not sidecar.is_file():
            raise ExactAuditError(f"shard sidecar {sidecar.name} is missing")
        try:
            payload = json.loads(sidecar.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ExactAuditError(f"shard sidecar {sidecar.name} is unreadable ({exc})") from exc
        if payload.get("frameProof") not in (None, frame_proof.PROOF_EXACT):
            raise ExactAuditError(
                f"shard sidecar {sidecar.name} claims {payload.get('frameProof')!r} (mixed proof levels)"
            )

    if deep:
        _check_build_identity(manifest)

    return {
        "schema": frame_proof.PROOF_SCHEMA,
        "frameProof": frame_proof.PROOF_EXACT,
        "status": frame_proof.STATUS_COMPLETE,
        "frames": frames,
        "exactValidFrames": frames,
        "discarded": 0,
        "checkNames": list(frame_proof.REQUIRED_CHECKS),
        "checkCount": frame_proof.CHECK_COUNT,
        "shards": len(listed),
        "artifacts": len(artifacts),
        "trialMode": bool(manifest.get("trialMode")),
        "deep": bool(deep),
    }


def _audit_unknown(dataset_dir: Path, *, require_proof: bool, expect_exact: bool = False) -> dict:
    manifest, path = load_proof_manifest(dataset_dir)
    shards = _shard_frames(dataset_dir)
    total = sum(shards.values())
    if manifest is None:
        if require_proof or expect_exact:
            raise ExactAuditError(
                f"{dataset_dir} has no {frame_proof.PROOF_MANIFEST_NAME}; it cannot be verified as "
                "an exact dataset (legacy captures stay alignment_unknown)"
            )
        if not shards:
            raise ExactAuditError(f"no shards under {dataset_dir}")
        return {
            "frameProof": frame_proof.PROOF_UNKNOWN,
            "source": "absent",
            "frames": total,
            "exactValidFrames": 0,
            "discarded": 0,
            "shards": len(shards),
            "deep": False,
        }
    if manifest.get("status") != frame_proof.STATUS_COMPLETE:
        raise ExactAuditError(f"{path}: status {manifest.get('status')!r} is not complete")
    level = manifest.get("frameProof")
    if level != frame_proof.PROOF_UNKNOWN:
        raise ExactAuditError(f"{path}: claims {level!r}; re-audit it as an exact dataset")
    if expect_exact:
        raise ExactAuditError(
            f"{path}: declares {frame_proof.PROOF_UNKNOWN}; an exact dataset is required here"
        )
    if int(manifest.get("exactValidFrames", 0)) != 0:
        raise ExactAuditError(f"{path}: alignment_unknown dataset claims exact frames")
    if int(manifest.get("frames", -1)) != total:
        raise ExactAuditError(f"{path}: frames {manifest.get('frames')!r} != {total} on disk")
    if (Path(dataset_dir) / frame_proof.FAILURE_NAME).exists():
        raise ExactAuditError(f"{dataset_dir} carries {frame_proof.FAILURE_NAME}: invalid_exact")
    if (Path(dataset_dir) / frame_proof.PROOF_ROWS_NAME).exists():
        raise ExactAuditError(
            f"{dataset_dir / frame_proof.PROOF_ROWS_NAME} exists in an alignment_unknown dataset "
            "(mixed proof levels)"
        )
    return {
        "frameProof": frame_proof.PROOF_UNKNOWN,
        "source": str(manifest.get("source", "")),
        "frames": total,
        "exactValidFrames": 0,
        "discarded": int(manifest.get("discarded", 0) or 0),
        "shards": len(shards),
        "deep": False,
    }


def audit_exact_dataset(
    dataset_dir: Path,
    *,
    deep: bool = False,
    expect_exact: bool | None = None,
    require_proof: bool = False,
) -> dict:
    """Recompute the dataset-level proof claim from disk; raise on any mismatch.

    ``expect_exact=None`` audits whatever level the dataset declares (the
    process stage uses this).  ``True`` additionally refuses a dataset without an
    exact proof manifest; ``False`` refuses an exact one.
    """
    dataset_dir = Path(dataset_dir)
    if not dataset_dir.is_dir():
        raise ExactAuditError(f"no dataset directory at {dataset_dir}")
    manifest, _path = load_proof_manifest(dataset_dir)
    if manifest is not None and manifest.get("frameProof") == frame_proof.PROOF_EXACT:
        if expect_exact is False:
            raise ExactAuditError(f"{dataset_dir} is an exact dataset, not an alignment_unknown one")
        return _audit_exact(dataset_dir, manifest, deep=deep)
    if expect_exact is True:
        return _audit_unknown(dataset_dir, require_proof=True, expect_exact=True)
    return _audit_unknown(dataset_dir, require_proof=require_proof)


def verify_manifest_proof(manifest, dataset_dir: Path) -> None:
    """Hook called by ``DatasetManifest.verify``: the proof must match the manifest."""
    proof = dict(getattr(manifest, "proof", {}) or {})
    if not proof:
        return  # legacy processed manifest: no proof claim to verify
    from .pipeline.manifest import file_digest

    path = Path(dataset_dir) / frame_proof.PROOF_MANIFEST_NAME
    recorded_sha = proof.get("sha256")
    if recorded_sha:
        if not path.is_file():
            raise ExactAuditError(f"processed manifest records a proof manifest that is missing: {path}")
        actual = file_digest(path)
        try:
            expected = frame_proof.normalize_sha256(recorded_sha, field="proof.sha256")
        except ValueError as exc:
            raise ExactAuditError(f"processed manifest proof.sha256 is invalid ({exc})") from exc
        if actual != expected:
            raise ExactAuditError(
                f"{path} changed since the process stage (recorded {expected}, now {actual})"
            )
    level = proof.get("frameProof")
    if level == frame_proof.PROOF_EXACT:
        summary = audit_exact_dataset(dataset_dir, deep=False, expect_exact=True)
        if int(summary["frames"]) != int(manifest.total_frames):
            raise ExactAuditError(
                f"exact proof covers {summary['frames']} frames, manifest says {manifest.total_frames}"
            )
        return
    if level == frame_proof.PROOF_UNKNOWN:
        summary = audit_exact_dataset(
            dataset_dir, deep=False, expect_exact=False, require_proof=False
        )
        if summary.get("frames") is not None and int(summary["frames"]) != int(manifest.total_frames):
            raise ExactAuditError(
                f"proof covers {summary.get('frames')} frames, manifest says {manifest.total_frames}"
            )
        return
    raise ExactAuditError(f"manifest records unknown proof level {level!r}")


__all__ = [
    "ExactAuditError",
    "audit_exact_dataset",
    "load_proof_manifest",
    "verify_manifest_proof",
]
