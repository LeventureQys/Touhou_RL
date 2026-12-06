"""v3.7.5 WP1 exact capture: schema, preflight, same-hold sampling, failed runs.

No game, no fence section, no GPU.  The synthetic PE/map/address table and the
scripted sampler let each failure mode named by the task book be reproduced in
isolation: canonical image, stale table, early-bound addresses, missing map,
pid mismatch, bootstrap timeout, a failed hold, missing checks, a write error,
and an interrupted run.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import pytest

import exact_fixtures as fx

from touhou_rl import exact_capture, frame_proof, framefence, obs


# ---------------------------------------------------------------------------
# Build identity (preflight before any process starts)
# ---------------------------------------------------------------------------
def test_inspect_build_accepts_a_variant_build(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    identity = fx.build_identity(build)
    assert len(identity["exeSha256"]) == 64
    assert identity["exeSha256"] == identity["exeSha256"].lower()
    assert identity["textSha256"] == identity["textSha256"].lower()
    assert identity["addressTableSha256"] == fx.exact_capture.sha256_file_lower(build["table"])
    assert identity["imageBase"] == "0x00400000"
    assert identity["symbolCount"] == len(exact_capture.ADDRESS_SYMBOL_ATTRIBUTES)


def test_inspect_build_refuses_the_canonical_image(tmp_path, monkeypatch):
    build = fx.write_fake_build(tmp_path / "build")
    exe_sha = exact_capture.sha256_file_lower(build["exe"])
    monkeypatch.setattr(
        exact_capture, "CANONICAL_EXE_SHA256", exact_capture.CANONICAL_EXE_SHA256 + (exe_sha,)
    )
    with pytest.raises(exact_capture.ExactPreflightError, match="canonical"):
        fx.build_identity(build)


def test_inspect_build_refuses_a_canonical_text_hash(tmp_path, monkeypatch):
    build = fx.write_fake_build(tmp_path / "build")
    image = exact_capture.pe_image(build["exe"])
    monkeypatch.setattr(
        exact_capture,
        "CANONICAL_TEXT_SHA256",
        exact_capture.CANONICAL_TEXT_SHA256 + (image["textSha256"],),
    )
    with pytest.raises(exact_capture.ExactPreflightError, match="canonical"):
        fx.build_identity(build)


def test_inspect_build_reports_a_missing_map_as_a_dependency_failure(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    build["map"].unlink()
    with pytest.raises(exact_capture.ExactDependencyError) as info:
        fx.build_identity(build)
    assert info.value.exit_code == 3
    assert "missing linker map" in str(info.value)


def test_inspect_build_refuses_a_stale_address_table(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    # A relink changes the map; the table now describes another binary.
    build["map"].write_text(
        build["map"].read_text(encoding="utf-8") + "\n; rebuilt\n", encoding="utf-8"
    )
    with pytest.raises(exact_capture.ExactPreflightError, match="stale"):
        fx.build_identity(build)


def test_inspect_build_refuses_an_image_base_mismatch(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    payload = json.loads(build["table"].read_text(encoding="utf-8"))
    payload["imageBase"] = "0x00500000"
    build["table"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(exact_capture.ExactPreflightError, match="image base mismatch"):
        fx.build_identity(build)


def test_inspect_build_refuses_an_incomplete_symbol_table(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    payload = json.loads(build["table"].read_text(encoding="utf-8"))
    payload["symbols"].pop("g_Player")
    build["table"].write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(exact_capture.ExactPreflightError, match="g_Player"):
        fx.build_identity(build)


def test_inspect_build_refuses_a_non_pe_file(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    build["exe"].write_bytes(b"not a pe file")
    with pytest.raises(exact_capture.ExactPreflightError, match="PE"):
        fx.build_identity(build)


# ---------------------------------------------------------------------------
# Address-source activation (deferred import, verified not assumed)
# ---------------------------------------------------------------------------
def test_activate_address_table_accepts_a_matching_module(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    module = fx.fake_spec_module(build["table"])
    source = exact_capture.activate_address_table(build["table"], module=module)
    assert Path(source["addressFile"]).resolve() == Path(build["table"]).resolve()


def test_activate_address_table_refuses_a_module_imported_without_a_table(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    module = fx.fake_spec_module(build["table"])
    module.ADDRESS_SOURCE = {}
    with pytest.raises(exact_capture.ExactPreflightError, match="fresh process"):
        exact_capture.activate_address_table(build["table"], module=module)


def test_activate_address_table_refuses_a_partially_bound_module(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    module = fx.fake_spec_module(build["table"], break_symbol="g_Player")
    with pytest.raises(exact_capture.ExactPreflightError, match="does not use the configured"):
        exact_capture.activate_address_table(build["table"], module=module)


def test_activate_address_table_refuses_a_different_table(tmp_path):
    first = fx.write_fake_build(tmp_path / "first")
    second = fx.write_fake_build(tmp_path / "second", shift=0x4000)
    module = fx.fake_spec_module(first["table"])
    with pytest.raises(exact_capture.ExactPreflightError):
        exact_capture.activate_address_table(second["table"], module=module)


def test_verify_loaded_address_source_refuses_a_missing_module():
    with pytest.raises(exact_capture.ExactPreflightError, match="not imported"):
        exact_capture.verify_loaded_address_source(module_name="touhou_rl.not_a_module")


def test_verified_source_requires_override_entries(tmp_path, monkeypatch):
    import sys

    build = fx.write_fake_build(tmp_path / "build")
    module = fx.fake_spec_module(build["table"])
    module.ADDRESS_SOURCE = {"addressFile": str(build["table"]), "addressFileSha256": "0" * 64}
    module._ADDR_OVERRIDES = {}
    monkeypatch.setitem(sys.modules, "touhou_rl.spec_probe", module)
    with pytest.raises(exact_capture.ExactPreflightError, match="no override"):
        exact_capture.verify_loaded_address_source(module_name="touhou_rl.spec_probe")


def test_verified_source_refuses_an_env_var_set_after_import(tmp_path, monkeypatch):
    import sys

    build = fx.write_fake_build(tmp_path / "build")
    other = fx.write_fake_build(tmp_path / "other", shift=0x4000)
    module = fx.fake_spec_module(build["table"])
    monkeypatch.setitem(sys.modules, "touhou_rl.spec_probe2", module)
    monkeypatch.setenv(exact_capture.ADDRESS_FILE_ENV, str(other["table"]))
    with pytest.raises(exact_capture.ExactPreflightError, match="has no effect"):
        exact_capture.verify_loaded_address_source(module_name="touhou_rl.spec_probe2")


# ---------------------------------------------------------------------------
# Environment fingerprint
# ---------------------------------------------------------------------------
def test_environment_fingerprint_cannot_be_placeholder(tmp_path):
    repo = tmp_path / "repo"
    (repo / ".git" / "refs" / "heads").mkdir(parents=True)
    (repo / ".git" / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (repo / ".git" / "refs" / "heads" / "main").write_text("f" * 40, encoding="utf-8")
    fingerprint = exact_capture.collect_environment(
        gpu=["Fake Adapter 1.0"], display={"windowMode": "windowed"}, repo=repo
    )
    assert fingerprint["gitHead"] == "f" * 40
    assert fingerprint["gpu"] == ["Fake Adapter 1.0"]
    with pytest.raises(exact_capture.ExactPreflightError, match="incomplete"):
        exact_capture.collect_environment(
            gpu=[], display={"windowMode": "windowed"}, git_head="f" * 40
        )


def test_git_head_is_read_from_packed_refs(tmp_path):
    gitdir = tmp_path / "repo" / ".git"
    gitdir.mkdir(parents=True)
    (gitdir / "HEAD").write_text("ref: refs/heads/main\n", encoding="utf-8")
    (gitdir / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled\n" + "a" * 40 + " refs/heads/main\n", encoding="utf-8"
    )
    assert exact_capture._git_head(tmp_path / "repo") == "a" * 40


# ---------------------------------------------------------------------------
# Configuration loading
# ---------------------------------------------------------------------------
def _config_payload(fake_build: dict, **overrides) -> dict:
    payload = {
        "schema": "v375-exact-capture/1",
        "status": "planned",
        "game_required": True,
        "frame_proof": "exact",
        "canonical_allowed": False,
        "required_checks": 13,
        "build_type": "fence",
        "requested_frames": 3,
        "max_discarded": 0,
        "accept_current": True,
        "trial": True,
        "build": {
            "exe": str(fake_build["exe"]),
            "map": str(fake_build["map"]),
            "address_table": str(fake_build["table"]),
        },
        "preflight": {
            "precheck_frames": 3,
            "fence_open_timeout_s": 20.0,
            "bootstrap_timeout_s": 5.0,
            "sample_timeout_s": 3.0,
        },
        "hold": {"hold_every": 2, "hold_min_us": 0, "hold_max_us": 90_000, "accept_current": True},
    }
    payload.update(overrides)
    return payload


def test_load_exact_config_reads_the_documented_fields(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    path = tmp_path / "exact.json"
    path.write_text(json.dumps(_config_payload(build)), encoding="utf-8")
    config = exact_capture.load_exact_config(path, out_dir=tmp_path / "out", run_id="r1")
    assert config.requested_frames == 3
    assert config.precheck_frames == 3
    assert config.hold_max_us == 90_000
    assert config.accept_current is True
    assert config.trial is True
    config.validate()


def test_collection_provenance_is_locked_before_sampling(tmp_path):
    from touhou_rl.f2_labels import evidence_sha

    build = fx.write_fake_build(tmp_path / "build")
    payload = _config_payload(build, requested_frames=1, notes="配置身份")
    config_path = tmp_path / "exact.json"
    config_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    replay = tmp_path / "replay.rpy"
    replay.write_bytes(b"original replay")
    config = exact_capture.load_exact_config(config_path, out_dir=tmp_path / "dataset", replay=replay)
    expected = dict(config.collection_provenance)
    assert expected["configSha256"] == evidence_sha(payload)
    assert expected["configFileSha256"] == exact_capture.sha256_file_lower(config_path)
    assert expected["replaySha256"] == exact_capture.sha256_file_lower(replay)
    config_path.write_text("{}", encoding="utf-8")
    replay.write_bytes(b"modified replay")
    manifest = exact_capture.run_exact_capture(
        config, fx.ScriptedSampler([fx.make_sample()]),
        identity=fx.build_identity(build), environment=fx.fake_environment(), encoder=fx.encode_sample,
    )
    assert manifest["collectionProvenance"] == expected


def test_load_exact_config_rejects_unknown_keys(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    payload = _config_payload(build)
    payload["frame_prooff"] = "exact"  # typo: must fail, not fall back
    path = tmp_path / "exact.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(exact_capture.ExactPreflightError, match="unknown config keys"):
        exact_capture.load_exact_config(path, out_dir=tmp_path / "out")


@pytest.mark.parametrize(
    "overrides, fragment",
    [
        ({"canonical_allowed": True}, "canonical_allowed"),
        ({"frame_proof": "alignment_unknown"}, "frame_proof"),
        ({"required_checks": 12}, "required_checks"),
        ({"build_type": "bugfix"}, "build_type"),
        ({"max_discarded": 5}, "discard budget"),
        ({"build": {}}, "build is missing"),
    ],
)
def test_load_exact_config_rejects_contract_breaches(tmp_path, overrides, fragment):
    build = fx.write_fake_build(tmp_path / "build")
    path = tmp_path / "exact.json"
    path.write_text(json.dumps(_config_payload(build, **overrides)), encoding="utf-8")
    with pytest.raises(exact_capture.ExactPreflightError, match=fragment):
        exact_capture.load_exact_config(path, out_dir=tmp_path / "out")


# ---------------------------------------------------------------------------
# Same-hold sampling: one snapshot, no retry, no downgrade
# ---------------------------------------------------------------------------
def test_three_snapshots_roundtrip_through_disk(tmp_path):
    samples = [
        fx.make_sample(ticket=ticket, logic_frame=5000 + ticket, pixels=np.full((480, 640, 3), ticket, np.uint8))
        for ticket in (11, 12, 13)
    ]
    manifest, config, sampler, out_dir, build, identity = fx.run_exact(tmp_path, samples)

    assert manifest["status"] == frame_proof.STATUS_COMPLETE
    assert manifest["frameProof"] == frame_proof.PROOF_EXACT
    assert manifest["frames"] == 3
    assert manifest["exactValidFrames"] == 3
    assert manifest["discarded"] == 0
    assert manifest["checkNames"] == list(frame_proof.REQUIRED_CHECKS)
    assert manifest["build"]["exeSha256"] == identity["exeSha256"]
    assert manifest["environment"]["gitHead"] == fx.fake_environment()["gitHead"]
    assert manifest["imageContract"]["shape"] == [480, 640, 3]
    assert sampler.calls == 3 and sampler.fail_fast_calls == 3

    rows = [
        json.loads(line)
        for line in (out_dir / frame_proof.PROOF_ROWS_NAME).read_text(encoding="utf-8").splitlines()
    ]
    assert [row["sampleIndex"] for row in rows] == [0, 1, 2]
    assert [row["ticket"] for row in rows] == [11, 12, 13]
    assert all(row["proof"] == frame_proof.PROOF_EXACT for row in rows)
    assert all(set(row["checks"]) == set(frame_proof.REQUIRED_CHECKS) for row in rows)
    assert rows[0]["buildRef"] == frame_proof.identity_ref(identity)
    assert rows[0]["environmentRef"] == frame_proof.identity_ref(fx.fake_environment())
    # PNG file hash and pixel-content hash are distinct on purpose.
    assert rows[0]["imageSha256"] != rows[0]["pixelSha256"]

    pngs = sorted((out_dir / frame_proof.FRAMES_DIRNAME).glob("*.png"))
    assert len(pngs) == 3
    assert [p.name for p in pngs] == ["000000-ticket-000011.png", "000001-ticket-000012.png", "000002-ticket-000013.png"]
    assert exact_capture.sha256_file_lower(pngs[0]) == rows[0]["imageSha256"]

    with np.load(sorted(out_dir.glob("*.npz"))[0]) as data:
        assert list(data["proof_index"]) == [0, 1, 2]
        assert data["meta"].shape == (3, 8)  # the fixed meta matrix is still there
    sidecar = json.loads(
        (out_dir / "exact-00000.npz.json").read_text(encoding="utf-8")
    )
    assert sidecar["extraArrays"] == ["proof_index"]
    assert sidecar["frameProof"] == frame_proof.PROOF_EXACT
    assert sidecar["proofSidecar"] == frame_proof.PROOF_ROWS_NAME


def test_failed_hold_stops_the_run_and_does_not_pad(tmp_path):
    samples = [fx.make_sample(ticket=11), None, fx.make_sample(ticket=12), fx.make_sample(ticket=13)]
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=4)
    sampler = fx.ScriptedSampler(samples)
    with pytest.raises(exact_capture.ExactCaptureAbort):
        exact_capture.run_exact_capture(
            config,
            sampler,
            identity=fx.build_identity(build),
            environment=fx.fake_environment(),
            encoder=fx.encode_sample,
        )
    failure = json.loads((out_dir / frame_proof.FAILURE_NAME).read_text(encoding="utf-8"))
    assert failure["status"] == frame_proof.STATUS_FAILED
    assert failure["invalidExact"] is True
    assert failure["frames"] == 1
    assert failure["requestedFrames"] == 4
    assert failure["discarded"] >= 1
    assert "scripted hold failure" in failure["reason"]
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()
    assert len(list((out_dir / frame_proof.FRAMES_DIRNAME).glob("*.png"))) == 1
    # Asked exactly twice: the third and fourth good frames must never be used to
    # pad the count after a failure.
    assert sampler.calls == 2


def test_second_hold_failure_never_calls_next_again(tmp_path):
    class Counting(fx.ScriptedSampler):
        def next(self, timeout=2.0, attempts=8, fail_fast=None):
            return super().next(timeout=timeout, attempts=attempts, fail_fast=fail_fast)

    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=4)
    sampler = Counting([fx.make_sample(ticket=11), None, fx.make_sample(ticket=12)])
    with pytest.raises(exact_capture.ExactCaptureAbort):
        exact_capture.run_exact_capture(
            config,
            sampler,
            identity=fx.build_identity(build),
            environment=fx.fake_environment(),
            encoder=fx.encode_sample,
        )
    assert sampler.calls == 2


@pytest.mark.parametrize(
    "checks, fragment",
    [
        ({name: True for name in frame_proof.REQUIRED_CHECKS if name != "enemy_digest"}, "missing check"),
        ({}, "missing check"),
        ({**fx.passing_checks(), "pixels_match_backbuffer": False}, "failed check"),
    ],
)
def test_incomplete_or_failed_checks_are_refused(tmp_path, checks, fragment):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=1)
    sampler = fx.ScriptedSampler([fx.make_sample(checks=checks)])
    with pytest.raises(exact_capture.ExactCaptureAbort, match=fragment):
        exact_capture.run_exact_capture(
            config,
            sampler,
            identity=fx.build_identity(build),
            environment=fx.fake_environment(),
            encoder=fx.encode_sample,
        )
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


def test_duplicate_ticket_is_refused(tmp_path):
    samples = [fx.make_sample(ticket=11), fx.make_sample(ticket=11, logic_frame=5001)]
    with pytest.raises(exact_capture.ExactCaptureAbort, match="not increasing"):
        fx.run_exact(tmp_path, samples)


def test_backwards_logic_frame_is_refused(tmp_path):
    samples = [fx.make_sample(ticket=11, logic_frame=5000), fx.make_sample(ticket=12, logic_frame=4999)]
    with pytest.raises(exact_capture.ExactCaptureAbort, match="backwards"):
        fx.run_exact(tmp_path, samples)


def test_existing_output_directory_is_refused_before_the_sampler_runs(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    out_dir.mkdir()
    (out_dir / "keep.txt").write_text("x", encoding="utf-8")
    config = fx.exact_config(out_dir, build, requested_frames=1)
    sampler = fx.ScriptedSampler([fx.make_sample()])
    with pytest.raises(exact_capture.ExactPreflightError, match="not empty"):
        exact_capture.run_exact_capture(
            config,
            sampler,
            identity=fx.build_identity(build),
            environment=fx.fake_environment(),
            encoder=fx.encode_sample,
        )
    assert sampler.calls == 0


# ---------------------------------------------------------------------------
# Write failures and interruption
# ---------------------------------------------------------------------------
def test_png_encode_failure_keeps_a_failure_report(tmp_path, monkeypatch):
    def boom(_pixels, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(frame_proof, "encode_png_bytes", boom)
    with pytest.raises(exact_capture.ExactCaptureAbort, match="PNG encode failed"):
        fx.run_exact(tmp_path, [fx.make_sample(ticket=11)], requested_frames=1)
    out_dir = tmp_path / "dataset"
    failure = json.loads((out_dir / frame_proof.FAILURE_NAME).read_text(encoding="utf-8"))
    assert failure["invalidExact"] is True
    assert failure["frames"] == 0
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


def test_shard_write_failure_keeps_a_failure_report(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise OSError("no space left on device")

    monkeypatch.setattr("touhou_rl.dataset.np.savez_compressed", boom)
    with pytest.raises(OSError, match="no space left"):
        fx.run_exact(tmp_path, [fx.make_sample(ticket=11)], requested_frames=1, shard_size=1)
    out_dir = tmp_path / "dataset"
    failure = json.loads((out_dir / frame_proof.FAILURE_NAME).read_text(encoding="utf-8"))
    assert failure["invalidExact"] is True
    assert failure["publishedProof"] is False
    assert any("shard close failed" in entry for entry in failure["cleanupErrors"])
    assert (out_dir / frame_proof.FRAMES_DIRNAME / "000000-ticket-000011.png").is_file()
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


def test_keyboard_interrupt_is_recorded_and_cleanup_runs(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=2)
    sampler = fx.ScriptedSampler([fx.make_sample(ticket=11), KeyboardInterrupt()])
    seen: list[str] = []
    with pytest.raises(KeyboardInterrupt):
        exact_capture.run_exact_capture(
            config,
            sampler,
            identity=fx.build_identity(build),
            environment=fx.fake_environment(),
            encoder=fx.encode_sample,
            cleanup=lambda: seen.append("cleaned"),
        )
    assert seen == ["cleaned"]
    failure = json.loads((out_dir / frame_proof.FAILURE_NAME).read_text(encoding="utf-8"))
    assert "KeyboardInterrupt" in failure["reason"]
    assert failure["frames"] == 1


def test_cleanup_error_does_not_mask_the_capture_failure(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=2)

    def failing_cleanup():
        raise RuntimeError("cleanup exploded")

    with pytest.raises(exact_capture.ExactCaptureAbort):
        exact_capture.run_exact_capture(
            config,
            fx.ScriptedSampler([fx.make_sample(ticket=11), None]),
            identity=fx.build_identity(build),
            environment=fx.fake_environment(),
            encoder=fx.encode_sample,
            cleanup=failing_cleanup,
        )
    failure = json.loads((out_dir / frame_proof.FAILURE_NAME).read_text(encoding="utf-8"))
    assert any("cleanup exploded" in entry for entry in failure["cleanupErrors"])


def test_cleanup_error_is_recorded_but_publication_proceeds(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=1)
    manifest = exact_capture.run_exact_capture(
        config,
        fx.ScriptedSampler([fx.make_sample(ticket=11)]),
        identity=fx.build_identity(build),
        environment=fx.fake_environment(),
        encoder=fx.encode_sample,
        cleanup=lambda: ["fence.disable failed: simulated"],
    )
    assert manifest["status"] == frame_proof.STATUS_COMPLETE
    assert manifest["cleanupErrors"] == ["fence.disable failed: simulated"]


def test_partial_assets_are_kept_but_no_success_manifest_is_published(tmp_path):
    with pytest.raises(exact_capture.ExactCaptureAbort):
        fx.run_exact(tmp_path, [fx.make_sample(ticket=11), None], requested_frames=2)
    out_dir = tmp_path / "dataset"
    assert (out_dir / frame_proof.FRAMES_DIRNAME / "000000-ticket-000011.png").is_file()
    assert (out_dir / frame_proof.PROOF_ROWS_NAME).is_file()
    assert (out_dir / frame_proof.FAILURE_NAME).is_file()
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


# ---------------------------------------------------------------------------
# Finalize re-checks what was written
# ---------------------------------------------------------------------------
def test_finalize_refuses_a_tampered_png(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=1)
    writer = exact_capture.ExactFrameWriter(
        config, identity=fx.build_identity(build), environment=fx.fake_environment()
    )
    sample = fx.make_sample(ticket=11)
    observation, action, meta = fx.encode_sample(sample)
    writer.add(sample, observation=observation, action=action, meta=meta)
    png = out_dir / frame_proof.FRAMES_DIRNAME / "000000-ticket-000011.png"
    data = bytearray(png.read_bytes())
    data[-1] ^= 0xFF  # same size, different bytes
    png.write_bytes(bytes(data))
    with pytest.raises(exact_capture.ExactCaptureAbort, match="does not match its recorded SHA"):
        writer.finalize()
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


def test_finalize_rechecks_the_proof_rows_file(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    config = fx.exact_config(out_dir, build, requested_frames=1)
    writer = exact_capture.ExactFrameWriter(
        config, identity=fx.build_identity(build), environment=fx.fake_environment()
    )
    sample = fx.make_sample(ticket=11)
    observation, action, meta = fx.encode_sample(sample)
    writer.add(sample, observation=observation, action=action, meta=meta)
    writer.close()
    rows = out_dir / frame_proof.PROOF_ROWS_NAME
    rows.write_text(
        rows.read_text(encoding="utf-8").replace('"proof": "exact"', '"proof": "x"'), encoding="utf-8"
    )
    with pytest.raises(exact_capture.ExactCaptureAbort):
        writer.finalize()


def test_frozen_logic_clock_is_refused(tmp_path):
    """A stage-load window is same-frame but not gameplay: must not be published."""
    samples = [
        fx.make_sample(ticket=11 + index, logic_frame=0) for index in range(3)
    ]
    with pytest.raises(exact_capture.ExactCaptureAbort, match="never advanced"):
        fx.run_exact(tmp_path, samples)
    out_dir = tmp_path / "dataset"
    failure = json.loads((out_dir / frame_proof.FAILURE_NAME).read_text(encoding="utf-8"))
    assert failure["invalidExact"] is True
    assert "never advanced" in failure["reason"]
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


def test_precheck_is_recorded_for_a_short_trial_run(tmp_path):
    manifest, _config, _sampler, _out, _build, _identity = fx.run_exact(
        tmp_path, [fx.make_sample(ticket=11)], requested_frames=1
    )
    assert manifest["precheck"] == {
        "required": 10,
        "frames": 1,
        "passed": 1,
        "mode": "every_frame_validated",
    }


# ---------------------------------------------------------------------------
# Same-hold audit state is separate from the top-64 student input
# ---------------------------------------------------------------------------
def _audit_sample(count=90):
    from touhou_rl.state import BulletField, GameState

    sample = fx.make_sample(state=GameState(gameplay_frame=5000, active_bullets=count))
    sample.bullets = BulletField(
        raw=np.zeros((count, 4), dtype=np.uint8),
        position=np.arange(count * 2, dtype=np.float32).reshape(count, 2) + 32,
        velocity=np.ones((count, 2), dtype=np.float32),
        state=np.ones(count, dtype=np.uint16),
        disabled=np.zeros(count, dtype=np.int8),
        half_size=np.full((count, 2), 2.5, dtype=np.float32),
    )
    return sample


def test_audit_keeps_all_active_bullets_and_same_hold_binding(tmp_path):
    sample = _audit_sample()
    before = sample.bullets.position.copy()
    manifest, _, _, out_dir, _, _ = fx.run_exact(tmp_path, [sample], requested_frames=1)
    path = out_dir / exact_capture.AUDIT_STATE_NAME
    row = json.loads(path.read_text(encoding="utf-8"))
    proof = json.loads((out_dir / frame_proof.PROOF_ROWS_NAME).read_text(encoding="utf-8"))
    for key in ("sampleIndex", "ticket", "logicFrame", "imagePath", "imageSha256"):
        assert row[key] == proof[key]
    assert row["schema"] == exact_capture.AUDIT_STATE_SCHEMA
    assert row["studentInput"] is False
    assert "not independent visual evidence" in row["source"]
    assert row["bulletsStatus"] == "available" and row["readComplete"] is True
    assert row["activeCount"] == row["poolSlots"] == len(row["bullets"]) == 90
    assert row["bullets"][-1] == {
        "slot": 89, "position": before[89].tolist(), "velocity": [1.0, 1.0],
        "state": 1, "disabled": 0, "half_size": [2.5, 2.5],
    }
    assert "type" not in row["bullets"][0]
    assert row["state"]["player_vx"] == sample.state.player_vx
    assert row["state"]["field_x"] == 32
    np.testing.assert_array_equal(sample.bullets.position, before)
    asset = manifest["auditState"]
    assert asset["rows"] == 1 and asset["bytes"] == path.stat().st_size
    assert asset["sha256"] == exact_capture.sha256_file_lower(path)
    with np.load(next(out_dir.glob("*.npz"))) as shard:
        assert shard["bullets"].shape == (1, 64, 6)
        assert "auditState" not in shard.files
    # Existing audit consumers ignore this optional manifest extension.
    from touhou_rl.exact_audit import audit_exact_dataset
    assert audit_exact_dataset(out_dir, expect_exact=True)["status"] == "complete"


@pytest.mark.parametrize("missing_field", [False, True])
def test_audit_missing_bullet_views_is_unavailable_not_zero(tmp_path, missing_field):
    sample = fx.make_sample()
    if missing_field:
        sample.bullets = None
    _, _, _, out_dir, _, _ = fx.run_exact(tmp_path, [sample], requested_frames=1)
    row = json.loads((out_dir / exact_capture.AUDIT_STATE_NAME).read_text(encoding="utf-8"))
    assert row["bulletsStatus"] == "unavailable"
    assert row["bullets"] is None and row["activeCount"] is None
    assert row["readComplete"] is False and row["unavailableReason"]


def test_audit_empty_field_is_distinct_from_unavailable(tmp_path):
    _, _, _, out_dir, _, _ = fx.run_exact(tmp_path, [_audit_sample(0)], requested_frames=1)
    row = json.loads((out_dir / exact_capture.AUDIT_STATE_NAME).read_text(encoding="utf-8"))
    assert row["bulletsStatus"] == "available"
    assert row["bullets"] == [] and row["activeCount"] == 0 and row["readComplete"] is True


def test_audit_keeps_slots_and_optional_type_without_inactive_entries(tmp_path):
    sample = _audit_sample(5)
    field = sample.bullets
    sample.bullets = fx.SimpleNamespace(
        position=field.position, velocity=field.velocity, state=field.state,
        disabled=field.disabled, half_size=field.half_size,
        active_mask=lambda: np.array([False, True, False, False, True]),
        bullet_type=np.arange(5),
    )
    _, _, _, out_dir, _, _ = fx.run_exact(tmp_path, [sample], requested_frames=1)
    row = json.loads((out_dir / exact_capture.AUDIT_STATE_NAME).read_text(encoding="utf-8"))
    assert row["poolSlots"] == 5 and row["activeCount"] == 2
    assert [bullet["slot"] for bullet in row["bullets"]] == [1, 4]
    assert [bullet["bullet_type"] for bullet in row["bullets"]] == [1, 4]


def test_finalize_refuses_tampered_audit_and_retains_diagnostics(tmp_path):
    build = fx.write_fake_build(tmp_path / "build")
    out_dir = tmp_path / "dataset"
    writer = exact_capture.ExactFrameWriter(
        fx.exact_config(out_dir, build, requested_frames=1),
        identity=fx.build_identity(build), environment=fx.fake_environment(),
    )
    sample = _audit_sample()
    observation, action, meta = fx.encode_sample(sample)
    writer.add(sample, observation=observation, action=action, meta=meta)
    # Copy happened at add(), not later from mutable memory views.
    sample.bullets.position[:] = -99
    writer.close()
    path = out_dir / exact_capture.AUDIT_STATE_NAME
    assert json.loads(path.read_text(encoding="utf-8"))["bullets"][0]["position"] == [32.0, 33.0]
    path.write_text(path.read_text(encoding="utf-8").replace('"slot": 0', '"slot": 9'), encoding="utf-8")
    with pytest.raises(exact_capture.ExactCaptureAbort, match="audit state rows changed"):
        writer.finalize()
    writer.fail("tampered audit")
    assert path.is_file() and (out_dir / frame_proof.FAILURE_NAME).is_file()
    assert not (out_dir / frame_proof.PROOF_MANIFEST_NAME).exists()


# ---------------------------------------------------------------------------
# Fence bring-up (pid + bootstrap timeout)
# ---------------------------------------------------------------------------
def test_fence_pid_mismatch_is_refused():
    assert exact_capture.verify_fence_pid(4242, {"pid": 4242}) == 4242
    with pytest.raises(exact_capture.ExactPreflightError, match="stale fence"):
        exact_capture.verify_fence_pid(4242, {"pid": 1111})
    with pytest.raises(exact_capture.ExactPreflightError, match="PID"):
        exact_capture.verify_fence_pid(0, {"pid": 4242})


class _TicketedFence:
    def __init__(self, tickets):
        self._tickets = list(tickets)
        self.acks: list[int] = []

    @property
    def ticket(self):
        return self._tickets[0] if len(self._tickets) == 1 else self._tickets.pop(0)

    def ack(self, ticket):
        self.acks.append(int(ticket))


class _GatedFence:
    """Mirrors framefence.cpp: no ticket at all until CTL_ENABLE is set."""

    def __init__(self):
        self.configure_calls: list[dict] = []
        self._enabled = False
        self._pixels = False
        self._ticket = 0
        self.hold_phase = 0
        self.acks: list[int] = []

    def configure(self, **kwargs):
        self.configure_calls.append(dict(kwargs))
        if kwargs.get("enable"):
            self._enabled = True
            self._pixels = bool(kwargs.get("pixels"))
        self._ticket = max(self._ticket, 1) if self._enabled else 0

    @property
    def ticket(self):
        if not self._enabled:
            return 0
        self._ticket += 1
        return self._ticket

    def ack(self, ticket):
        self.acks.append(int(ticket))

    def telemetry(self):  # pragma: no cover - not used by these helpers
        raise AssertionError("telemetry is not part of the bring-up helpers")


def test_publication_must_be_enabled_before_waiting_for_a_ticket():
    """Regression: the first real precheck failed because the publisher was never enabled."""
    fence = _GatedFence()
    # Without CTL_ENABLE the ticket stays 0, exactly like the C++ publisher.
    assert fence.ticket == 0
    with pytest.raises(exact_capture.ExactCaptureAbort, match="never published"):
        exact_capture.bootstrap_fence(fence, timeout=0.02)

    # The correct order: enable publication (no hold), then bootstrap.
    exact_capture.enable_fence_publication(fence, hold_max_us=90_000)
    first = fence.configure_calls[-1]
    assert first["enable"] is True and first["pixels"] is False
    assert first["hold_every"] == 0
    ticket = exact_capture.bootstrap_fence(fence, timeout=0.5)
    assert ticket > 0
    assert fence.acks == [ticket]


def test_arm_fence_hold_requests_pixels_and_a_hold():
    fence = _GatedFence()
    exact_capture.arm_fence_hold(
        fence, hold_every=2, hold_min_us=0, hold_max_us=90_000
    )
    call = fence.configure_calls[-1]
    assert call["enable"] is True and call["pixels"] is True
    assert call["hold_every"] == 2 and call["hold_max_us"] == 90_000


def test_wait_for_gameplay_requires_an_advancing_logic_clock(monkeypatch):
    from touhou_rl import spec

    def in_game(frame, replay=True):
        return fx.SimpleNamespace(
            supervisor_state=spec.STATE_GAME_MANAGER, is_replay=replay, gameplay_frame=frame
        )

    states = [
        fx.SimpleNamespace(supervisor_state=spec.STATE_TITLE_SCREEN, is_replay=False, gameplay_frame=0),
        in_game(0),
        in_game(0),  # stage load: presents happen, the clock does not move
        in_game(1),
        in_game(5),
    ]

    class Session:
        def __init__(self):
            self.reads = 0

        def read_state(self, with_bullets=False):
            state = states[min(self.reads, len(states) - 1)]
            self.reads += 1
            return state

    session = Session()
    state = exact_capture.wait_for_gameplay(session, timeout=1.0, poll=0.001)
    assert state.gameplay_frame >= 5
    assert session.reads >= 5

    class FrozenClock:
        def read_state(self, with_bullets=False):
            return in_game(0)

    with pytest.raises(exact_capture.ExactCaptureAbort, match="logic clock never advanced"):
        exact_capture.wait_for_gameplay(FrozenClock(), timeout=0.05, poll=0.001)


def test_bootstrap_acknowledges_a_published_ticket():
    fence = _TicketedFence([5, 6])
    assert exact_capture.bootstrap_fence(fence, timeout=0.5) == 6
    assert fence.acks == [6]


def test_bootstrap_timeout_is_fail_closed():
    fence = _TicketedFence([5])
    with pytest.raises(exact_capture.ExactCaptureAbort, match="never published"):
        exact_capture.bootstrap_fence(fence, timeout=0.05)
    assert fence.acks == []


# ---------------------------------------------------------------------------
# Sampler semantics: strict checks, visible failures, carried bullets
# ---------------------------------------------------------------------------
def test_empty_checks_are_not_ok_enough():
    sample = framefence.FrameSample(ticket=11, checks={})
    assert sample.ok is True  # all() of an empty mapping
    assert sample.strict_ok is False
    assert sample.problems


def test_strict_ok_requires_all_thirteen_checks():
    full = framefence.FrameSample(ticket=11, checks=fx.passing_checks())
    assert full.strict_ok is True
    extra_failed = framefence.FrameSample(
        ticket=11, checks={**fx.passing_checks(), "reader_diagnostic": False}
    )
    assert extra_failed.strict_ok is False


class _StaticFence:
    """A fence whose ticket never changes: the failure the timeout exists for."""

    def __init__(self, ticket=5, hold_phase=1):
        self._ticket = ticket
        self.hold_phase = hold_phase
        self.acks: list[int] = []

    @property
    def ticket(self):
        return self._ticket

    def telemetry(self):  # pragma: no cover - not reached on this path
        raise AssertionError("telemetry must not be read when no hold is published")

    def ack(self, ticket):
        self.acks.append(ticket)


def test_sampler_fail_fast_records_every_failure(tmp_path):
    session = type("Session", (), {"reader": object(), "grab": lambda self: fx.PIXELS})()
    sampler = framefence.FenceFrameSampler(session, _StaticFence(ticket=5), verify_pixels=False)
    sampler.reader = object()
    sampler.digest = type("Digest", (), {"bullet_digest": lambda self, bullets: 0})()
    assert sampler.next(timeout=0.02, attempts=5, fail_fast=True) is None
    assert sampler.attempts == 1
    assert len(sampler.failures) == 1
    assert "no held ticket" in sampler.last_failure


def test_sampler_records_a_telemetry_mismatch():
    class Mismatched(_StaticFence):
        def __init__(self):
            super().__init__(ticket=11, hold_phase=1)
            self._reads = 0

        @property
        def ticket(self):
            self._reads += 1
            return 10 if self._reads == 1 else 11

        def telemetry(self):
            return framefence.FenceTelemetry(ticket=12, hold_phase=1)

    session = type("Session", (), {"reader": object(), "grab": lambda self: fx.PIXELS})()
    sampler = framefence.FenceFrameSampler(session, Mismatched(), verify_pixels=False)
    assert sampler.next(timeout=0.05, attempts=1, fail_fast=True) is None
    assert "telemetry does not belong" in sampler.last_failure


def test_sampler_carries_the_bullet_field_read_inside_the_hold():
    from touhou_rl import spec

    bullets = fx.SimpleNamespace(
        raw=np.zeros((spec.BULLET_COUNT, spec.BULLET_SIZE), dtype=np.uint8)
    )
    digest = framefence.FenceStateDigest(reader=None).bullet_digest(bullets)

    class Advancing:
        def __init__(self):
            self.hold_phase = 1
            self._ticket = 10
            self._reads = 0

        @property
        def ticket(self):
            self._reads += 1
            if self._reads > 2:
                self._ticket = 11
            return self._ticket

        def telemetry(self):
            return framefence.FenceTelemetry(
                ticket=11,
                logic_frame=5000,
                stage_frames=4900,
                input_mask=0x0100,
                active_bullets=7,
                bullet_digest=digest,
                digest_ticket=11,
                hold_phase=1,
                _bits=tuple(
                    struct.unpack("<I", struct.pack("<f", value))[0]
                    for value in (192.5, 384.25, 0.0, 0.0)
                ),
            )

        def ack(self, ticket):
            self._ticket = 12

    state = fx.make_state(5000)
    reader = type(
        "Reader",
        (),
        {
            "read_state": lambda self, with_bullets=True: state,
            "read_bullets": lambda self: bullets,
        },
    )()
    session = type("Session", (), {"reader": reader, "grab": lambda self: fx.PIXELS})()
    sampler = framefence.FenceFrameSampler(
        session, Advancing(), verify_pixels=False, with_enemies=False
    )
    sample = sampler.next(timeout=0.2, attempts=1, fail_fast=True)
    assert sample is not None
    assert sample.bullets is bullets
    assert sample.checks["active_bullets"] is True
    assert sample.checks["player_position"] is True


# ---------------------------------------------------------------------------
# Legacy path marker
# ---------------------------------------------------------------------------
def test_legacy_capture_marker_is_alignment_unknown_and_auditable(tmp_path):
    from touhou_rl import exact_audit

    out_dir = tmp_path / "legacy"
    out_dir.mkdir()
    # one synthetic privileged shard, as the legacy capture writes
    import numpy as np
    from touhou_rl import obs

    np.savez_compressed(
        out_dir / "replay-00000.npz",
        self_feat=np.zeros((3, obs.N_SELF), np.float32),
        bullets=np.zeros((3, obs.N_BULLETS, obs.N_BULLET_FEATURES), np.float16),
        danger=np.zeros((3, obs.DANGER_ROWS, obs.DANGER_COLS), np.uint8),
        action=np.zeros((3, 4), np.uint8),
        meta=np.zeros((3, 8), np.float32),
    )
    payload = exact_capture.write_unknown_proof(
        out_dir, frames=3, source="capture_replay/legacy-gdi"
    )
    assert payload["frameProof"] == frame_proof.PROOF_UNKNOWN
    audit = exact_audit.audit_exact_dataset(out_dir, expect_exact=False)
    assert audit["frameProof"] == frame_proof.PROOF_UNKNOWN
    assert audit["frames"] == 3
    with pytest.raises(exact_audit.ExactAuditError):
        exact_audit.audit_exact_dataset(out_dir, expect_exact=True)
