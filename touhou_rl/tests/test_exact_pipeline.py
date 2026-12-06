"""v3.7.5 WP1 pipeline integration: collect -> process -> inspect -> train gate.

These tests drive the real ``CollectSpec``/``run_process``/``DatasetManifest``/
CLI code over a synthetic exact dataset (fake build identity, fake sampler) and
check the two properties that matter downstream:

* a dataset can only be ``exact`` when the proof re-derives from disk, so no
  hand-written ``passed`` string reaches training;
* a failure - tampered PNG, edited proof row, duplicate index, empty capture,
  mixed proof levels - is refused with a non-zero exit code.
"""

from __future__ import annotations

import inspect
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import exact_fixtures as fx

from touhou_rl import capture_dataset, exact_audit, frame_proof
from touhou_rl.pipeline import cli
from touhou_rl.pipeline.collect import CollectSpec
from touhou_rl.pipeline.manifest import DatasetManifest, ManifestError
from touhou_rl.pipeline.process import ProcessSpec, run_process
from touhou_rl.pipeline.train import TrainSpec, run_train

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _exact_dataset(tmp_path: Path, frames: int = 3, *, trial: bool = True, deep: bool = False):
    samples = [
        fx.make_sample(ticket=11 + index, logic_frame=5000 + index) for index in range(frames)
    ]
    manifest, config, sampler, out_dir, build, identity = fx.run_exact(
        tmp_path, samples, requested_frames=frames, precheck_frames=1, trial=trial
    )
    return out_dir, manifest


def _write_privileged_shard(path: Path, frames: int, seed: int = 0) -> None:
    from touhou_rl import obs

    rng = np.random.default_rng(seed)
    np.savez_compressed(
        path,
        self_feat=rng.random((frames, obs.N_SELF), dtype=np.float32),
        bullets=rng.random((frames, obs.N_BULLETS, obs.N_BULLET_FEATURES), dtype=np.float32).astype(np.float16),
        danger=rng.integers(0, 8, size=(frames, obs.DANGER_ROWS, obs.DANGER_COLS), dtype=np.uint8),
        action=np.zeros((frames, 4), dtype=np.uint8),
        meta=np.zeros((frames, 8), dtype=np.float32),
    )


def _rewrite_rows(out_dir: Path, mutate) -> None:
    path = out_dir / frame_proof.PROOF_ROWS_NAME
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    mutate(rows)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


# ---------------------------------------------------------------------------
# capture_replay switch and the collect stage's "auto" stage spelling
# ---------------------------------------------------------------------------
def test_capture_replay_defaults_to_alignment_unknown(tmp_path):
    signature = inspect.signature(capture_dataset.capture_replay)
    assert signature.parameters["frame_proof"].default == frame_proof.PROOF_UNKNOWN
    assert signature.parameters["frame_proof"].kind is inspect.Parameter.KEYWORD_ONLY
    assert signature.parameters["exact"].default is None


def test_capture_replay_rejects_exact_without_a_config(tmp_path):
    with pytest.raises(ValueError, match="requires exact="):
        capture_dataset.capture_replay(
            Path("r.rpy"), tmp_path / "out", frame_proof=frame_proof.PROOF_EXACT
        )


def test_capture_replay_rejects_an_unknown_proof_level(tmp_path):
    with pytest.raises(ValueError, match="frame_proof must be one of"):
        capture_dataset.capture_replay(
            Path("r.rpy"), tmp_path / "out", frame_proof="probably_exact"
        )


def test_capture_replay_rejects_exact_with_overwrite(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    config = fx.exact_config(tmp_path / "out", build, requested_frames=1)
    with pytest.raises(ValueError, match="new directory"):
        capture_dataset.capture_replay(
            Path("r.rpy"),
            tmp_path / "out",
            frame_proof=frame_proof.PROOF_EXACT,
            exact=config,
            overwrite=True,
        )


def test_capture_replay_rejects_an_ignored_exact_config(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    config = fx.exact_config(tmp_path / "out", build, requested_frames=1)
    with pytest.raises(ValueError, match="only applies to frame_proof"):
        capture_dataset.capture_replay(Path("r.rpy"), tmp_path / "out", exact=config)


def test_resolve_stage_accepts_the_pipeline_and_capture_spellings(tmp_path, monkeypatch):
    monkeypatch.setattr(capture_dataset, "replay_first_stage", lambda replay: 8)
    assert capture_dataset.resolve_stage(None, Path("r.rpy")) == 8
    assert capture_dataset.resolve_stage(-1, Path("r.rpy")) == 8
    assert capture_dataset.resolve_stage(0, Path("r.rpy")) == 0
    assert capture_dataset.resolve_stage(5, Path("r.rpy")) == 5


# ---------------------------------------------------------------------------
# CollectSpec contract: modality/source matrix and no silently ignored options
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    "modality, source, fragment",
    [
        ("vision", "replay", "not supported for source=replay modality=vision"),
        ("vision", "teacher", "not supported for source=teacher modality=vision"),
        ("privileged", "teacher", "not supported for source=teacher modality=privileged"),
    ],
)
def test_collect_spec_refuses_unsupported_exact_combinations(tmp_path, modality, source, fragment):
    spec = CollectSpec(
        modality=modality,
        source=source,
        replay=Path("r.rpy") if source == "replay" else None,
        out_dir=tmp_path / "out",
        frame_proof=frame_proof.PROOF_EXACT,
        exact_config=tmp_path / "exact.json",
        extra={"checkpoint": "x"} if source == "teacher" else {},
    )
    with pytest.raises(ValueError, match=fragment):
        spec.validate()


def test_collect_spec_accepts_replay_privileged_exact(tmp_path):
    spec = CollectSpec(
        modality="privileged",
        source="replay",
        replay=Path("r.rpy"),
        out_dir=tmp_path / "out",
        frame_proof=frame_proof.PROOF_EXACT,
        exact_config=tmp_path / "exact.json",
    )
    spec.validate()


def test_collect_spec_requires_an_exact_config(tmp_path):
    spec = CollectSpec(
        modality="privileged",
        source="replay",
        replay=Path("r.rpy"),
        out_dir=tmp_path / "out",
        frame_proof=frame_proof.PROOF_EXACT,
    )
    with pytest.raises(ValueError, match="requires exact_config"):
        spec.validate()


def test_collect_spec_refuses_a_config_without_exact(tmp_path):
    spec = CollectSpec(
        modality="privileged",
        source="replay",
        replay=Path("r.rpy"),
        out_dir=tmp_path / "out",
        exact_config=tmp_path / "exact.json",
    )
    with pytest.raises(ValueError, match="only applies to frame_proof=exact"):
        spec.validate()


def test_collect_spec_refuses_unknown_frame_proof_values(tmp_path):
    spec = CollectSpec(
        modality="privileged", source="replay", replay=Path("r.rpy"), out_dir=tmp_path / "out",
        frame_proof="exactish",
    )
    with pytest.raises(ValueError, match="frame_proof must be one of"):
        spec.validate()


def test_cli_collect_trial_defaults_to_the_config_and_can_be_overridden():
    parser = cli.build_parser()
    base = ["collect", "--replay", "r.rpy", "--out", "out"]
    assert parser.parse_args(base).trial is None  # exact config decides
    assert parser.parse_args(base + ["--trial"]).trial is True
    assert parser.parse_args(base + ["--no-trial"]).trial is False


def test_collect_report_uses_the_mode_the_exact_run_actually_used(tmp_path):
    from touhou_rl.pipeline.collect import _write_report

    replay = tmp_path / "r.rpy"
    replay.write_bytes(b"report-only replay fixture")
    config_path = tmp_path / "exact.json"
    config_path.write_text('{"trial":true}', encoding="utf-8")
    out = tmp_path / "out"
    out.mkdir()
    (out / "frame-proof.json").write_text('{"trialMode":true}', encoding="utf-8")
    spec = CollectSpec(
        modality="privileged",
        source="replay",
        replay=replay,
        out_dir=out,
        frame_proof=frame_proof.PROOF_EXACT,
        exact_config=config_path,
    )
    payload = _write_report(
        spec, out, {"exact_manifest": {"trialMode": True}}, 0.0
    )
    assert payload["trial"] is True
    assert payload["frame_proof"] == frame_proof.PROOF_EXACT


def test_cli_collect_refuses_vision_exact_with_exit_code_2(tmp_path, capsys):
    code = cli.main(
        [
            "collect", "--modality", "vision", "--source", "replay", "--replay", "r.rpy",
            "--out", str(tmp_path / "out"), "--frame-proof", "exact",
            "--exact-config", str(tmp_path / "exact.json"),
        ]
    )
    assert code == 2
    assert "not supported" in capsys.readouterr().err


# ---------------------------------------------------------------------------
# process: proof before labels
# ---------------------------------------------------------------------------
def test_process_marks_a_legacy_dataset_as_alignment_unknown(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_privileged_shard(raw / "p-00000.npz", 8)
    result = run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))
    manifest = DatasetManifest.load(raw / "manifest.json")
    assert manifest.proof["frameProof"] == frame_proof.PROOF_UNKNOWN
    assert manifest.proof["source"] == "absent"
    assert result["proof"]["frameProof"] == frame_proof.PROOF_UNKNOWN
    manifest.verify(raw)  # an honest "unknown" dataset still verifies structurally


def test_process_requires_proof_when_asked(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    _write_privileged_shard(raw / "p-00000.npz", 8)
    with pytest.raises(ManifestError, match="has no frame-proof.json"):
        run_process(
            ProcessSpec(
                raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False, require_exact=True
            )
        )


def test_process_exact_trial_keeps_teacher_labels_disabled(tmp_path, monkeypatch):
    raw, proof = _exact_dataset(tmp_path, frames=3, trial=True)

    def must_not_run(*_args, **_kwargs):  # pragma: no cover - only on failure
        raise AssertionError("trial capture must not generate teacher labels")

    monkeypatch.setattr("touhou_rl.distill.label_dataset", must_not_run)
    result = run_process(
        ProcessSpec(raw_dir=raw, compute_teacher=True, min_frames=1, verbose=False, require_exact=True)
    )
    manifest = DatasetManifest.load(raw / "manifest.json")
    assert manifest.proof["frameProof"] == frame_proof.PROOF_EXACT
    assert manifest.proof["trialMode"] is True
    assert manifest.proof["audited"]["frameProof"] == frame_proof.PROOF_EXACT
    assert manifest.has_teacher_values is False
    assert manifest.teacher["disabled_reason"] == "trial_capture"
    assert manifest.stats["teacher_labels"] == "disabled_trial_capture"
    assert result["total_frames"] == 3


def test_process_verifies_the_proof_before_touching_labels(tmp_path, monkeypatch):
    raw, _proof = _exact_dataset(tmp_path, frames=3, trial=False)
    _rewrite_rows(raw, lambda rows: rows[0]["checks"].__setitem__("enemy_digest", False))

    def must_not_run(*_args, **_kwargs):  # pragma: no cover - only on failure
        raise AssertionError("labels must not be generated before the proof passes")

    monkeypatch.setattr("touhou_rl.distill.label_dataset", must_not_run)
    with pytest.raises(exact_audit.ExactAuditError, match="exact proof rows are invalid"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=True, min_frames=1, verbose=False))


def test_process_accepts_a_non_trial_exact_dataset_without_teacher_labels_requested(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=False)
    run_process(
        ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False, require_exact=True)
    )
    manifest = DatasetManifest.load(raw / "manifest.json")
    assert manifest.proof["trialMode"] is False
    assert manifest.has_teacher_values is False


def test_process_deep_audit_rejects_a_tampered_png(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    png = sorted((raw / frame_proof.FRAMES_DIRNAME).glob("*.png"))[0]
    data = bytearray(png.read_bytes())
    data[-1] ^= 0xFF  # same size: structural audit cannot see it, deep can
    png.write_bytes(bytes(data))
    with pytest.raises(exact_audit.ExactAuditError, match="deep audit"):
        run_process(
            ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False, deep_proof=True)
        )


def test_process_rejects_a_tampered_proof_row(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    _rewrite_rows(raw, lambda rows: rows[0]["checks"].__setitem__("hold_stable", False))
    with pytest.raises(exact_audit.ExactAuditError, match="hold_stable"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))


def test_process_rejects_duplicate_sample_indices(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    _rewrite_rows(raw, lambda rows: rows[1].__setitem__("sampleIndex", 0))
    with pytest.raises(exact_audit.ExactAuditError, match="sampleIndex"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))


def test_process_rejects_mixed_proof_rows(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    _rewrite_rows(raw, lambda rows: rows[0].__setitem__("proof", frame_proof.PROOF_UNKNOWN))
    with pytest.raises(exact_audit.ExactAuditError, match="mixed proof levels"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))


def test_process_rejects_an_empty_exact_capture(tmp_path):
    raw = tmp_path / "raw"
    raw.mkdir()
    payload = {
        "schema": frame_proof.PROOF_SCHEMA,
        "status": frame_proof.STATUS_COMPLETE,
        "invalidExact": False,
        "frameProof": frame_proof.PROOF_EXACT,
        "frames": 0,
        "exactValidFrames": 0,
        "discarded": 0,
        "checkNames": list(frame_proof.REQUIRED_CHECKS),
        "checkCount": 13,
        "build": {},
        "environment": {},
        "artifacts": [],
    }
    (raw / frame_proof.PROOF_MANIFEST_NAME).write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(exact_audit.ExactAuditError, match="empty dataset"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=0, verbose=False))


def test_process_rejects_a_shard_without_a_proof_index(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    shard = sorted(raw.glob("*.npz"))[0]
    with np.load(shard) as data:
        payload = {key: data[key] for key in data.files}
    payload.pop("proof_index")
    np.savez_compressed(shard, **payload)
    with pytest.raises(exact_audit.ExactAuditError, match="proof_index"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))


def test_unknown_dataset_with_exact_proof_rows_is_rejected(tmp_path):
    from touhou_rl import exact_capture

    raw = tmp_path / "raw"
    raw.mkdir()
    _write_privileged_shard(raw / "p-00000.npz", 3)
    exact_capture.write_unknown_proof(raw, frames=3, source="capture_replay/legacy-gdi")
    (raw / frame_proof.PROOF_ROWS_NAME).write_text(
        json.dumps({"proof": frame_proof.PROOF_EXACT, "logicFrame": 1, "ticket": 1}) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(exact_audit.ExactAuditError, match="mixed proof levels"):
        run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))


# ---------------------------------------------------------------------------
# manifest verification, inspect and the training gate
# ---------------------------------------------------------------------------
def test_manifest_verify_rejects_a_deleted_png(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))
    manifest = DatasetManifest.load(raw / "manifest.json")
    sorted((raw / frame_proof.FRAMES_DIRNAME).glob("*.png"))[0].unlink()
    with pytest.raises(ManifestError):
        manifest.verify(raw)


def test_train_refuses_a_dataset_whose_proof_no_longer_holds(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))
    (raw / frame_proof.PROOF_ROWS_NAME).unlink()
    with pytest.raises(ManifestError, match="proof"):
        run_train(
            TrainSpec(
                manifest=raw / "manifest.json",
                out_dir=tmp_path / "run",
                model="privileged_bc",
                epochs=1,
                batch_size=2,
            )
        )


def test_inspect_raw_reports_the_proof_and_fails_on_tamper(tmp_path, capsys):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    assert cli.main(["inspect", "--raw", str(raw)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is True
    assert payload["proof"]["frameProof"] == frame_proof.PROOF_EXACT
    assert payload["proof"]["frames"] == 2

    png = sorted((raw / frame_proof.FRAMES_DIRNAME).glob("*.png"))[0]
    data = bytearray(png.read_bytes())
    data[-1] ^= 0xFF
    png.write_bytes(bytes(data))
    assert cli.main(["inspect", "--raw", str(raw), "--deep"]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is False
    assert "verification_error" in payload


def test_inspect_manifest_exit_codes(tmp_path, capsys):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    run_process(ProcessSpec(raw_dir=raw, compute_teacher=False, min_frames=1, verbose=False))
    assert cli.main(["inspect", "--manifest", str(raw / "manifest.json")]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is True
    assert payload["proof"]["frameProof"] == frame_proof.PROOF_EXACT

    sorted((raw / frame_proof.FRAMES_DIRNAME).glob("*.png"))[0].unlink()
    assert cli.main(["inspect", "--manifest", str(raw / "manifest.json")]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["verified"] is False


def test_cli_process_exit_code_on_a_failed_audit(tmp_path, capsys):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    _rewrite_rows(raw, lambda rows: rows[0]["checks"].__setitem__("hold_stable", False))
    assert cli.main(["process", "--raw", str(raw), "--min-frames", "1"]) == 2
    assert "ExactAuditError" in capsys.readouterr().err


def test_cli_subprocess_exit_codes(tmp_path):
    raw, _proof = _exact_dataset(tmp_path, frames=2, trial=True)
    good = subprocess.run(
        [sys.executable, "-B", "-m", "touhou_rl.pipeline", "inspect", "--raw", str(raw)],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert good.returncode == 0, good.stderr
    png = sorted((raw / frame_proof.FRAMES_DIRNAME).glob("*.png"))[0]
    data = bytearray(png.read_bytes())
    data[-1] ^= 0xFF
    png.write_bytes(bytes(data))
    bad = subprocess.run(
        [sys.executable, "-B", "-m", "touhou_rl.pipeline", "inspect", "--raw", str(raw), "--deep"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert bad.returncode == 2, (bad.stdout, bad.stderr)


# ---------------------------------------------------------------------------
# ShardWriter / proof-record serialisation
# ---------------------------------------------------------------------------
def test_shard_writer_refuses_to_drop_undeclared_fields(tmp_path):
    from touhou_rl import dataset, obs

    writer = dataset.ShardWriter(
        tmp_path, shard_size=2, tag="t", extra_arrays={"proof_index": "int32"}, strict_meta=True
    )
    observation = obs.empty_observation()
    meta = {"frame": 0, "stage": 0, "score": 0, "graze": 0, "lives": 2, "bombs": 3, "power": 0, "deaths": 0}
    with pytest.raises(KeyError, match="would be dropped"):
        writer.add(observation, (0, 0, 0, 0), {**meta, "proof_inde": 0})
    with pytest.raises(KeyError, match="requires a per-frame value"):
        writer.add(observation, (0, 0, 0, 0), meta)
    writer.add(observation, (0, 0, 0, 0), {**meta, "proof_index": 7})
    writer.close()
    shard = sorted(tmp_path.glob("*.npz"))[0]
    with np.load(shard) as data:
        assert list(data["proof_index"]) == [7]
        assert data["meta"].shape == (1, 8)
    sidecar = json.loads((tmp_path / "t-00000.npz.json").read_text(encoding="utf-8"))
    assert sidecar["extraArrays"] == ["proof_index"]


def test_legacy_shard_writer_shape_is_unchanged(tmp_path):
    from touhou_rl import dataset, obs

    writer = dataset.ShardWriter(tmp_path, shard_size=2, tag="legacy")
    meta = {"frame": 0, "stage": 0, "score": 0, "graze": 0, "lives": 2, "bombs": 3, "power": 0, "deaths": 0}
    writer.add(obs.empty_observation(), (0, 0, 0, 0), meta)
    writer.close()
    with np.load(sorted(tmp_path.glob("*.npz"))[0]) as data:
        assert set(data.files) == set(dataset.SHARD_KEYS)


def test_proof_record_roundtrip_and_unknown_fields():
    record = frame_proof.record_from_dict(
        {
            "proof": frame_proof.PROOF_EXACT,
            "logicFrame": 12,
            "ticket": 3,
            "checks": {name: True for name in frame_proof.REQUIRED_CHECKS},
            "imageSha256": "A" * 64,  # legacy upper-case digest
            "imagePath": "frames/x.png",
            "build": {},
            "environment": {},
            "holdUs": 100,
            "note": "",
            "sampleIndex": 0,
            "holdPhase": 1,
            "pixelSha256": "b" * 64,
            "stateSummary": {"stage": 0},
            "inputReadback": 256,
            "timingsUs": {"total": 12.5},
            "buildRef": "c" * 64,
            "environmentRef": "d" * 64,
        }
    )
    assert frame_proof.record_from_dict(record.as_dict()) == record
    assert record.build_ref == "c" * 64
    with pytest.raises(ValueError, match="unknown frame-proof fields"):
        frame_proof.record_from_dict({"proof": "exact", "passed": "yes"})


def test_shas_are_normalized_and_never_mixed(tmp_path):
    import hashlib

    assert frame_proof.normalize_sha256("A" * 64) == "a" * 64
    with pytest.raises(ValueError):
        frame_proof.normalize_sha256("nope")
    pixels = np.zeros((480, 640, 3), dtype=np.uint8)
    pixel_sha = frame_proof.pixel_sha256(pixels)
    png_path = tmp_path / "one.png"
    png_bytes = frame_proof.encode_png_bytes(pixels)
    png_path.write_bytes(png_bytes)
    assert pixel_sha != hashlib.sha256(png_bytes).hexdigest()
    assert frame_proof.pixel_sha256(frame_proof.decode_png_pixels(png_path)) == pixel_sha
    with pytest.raises(ValueError, match="shape"):
        frame_proof.pixel_sha256(np.zeros((10, 10, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        frame_proof.pixel_sha256(np.zeros((480, 640, 3), dtype=np.float32))
