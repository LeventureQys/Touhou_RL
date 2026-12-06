"""Capture identity regression: fake collection is not a real F2 acceptance."""
import hashlib
import json
from pathlib import Path

from touhou_rl.f2_labels import evidence_sha
from touhou_rl.pipeline.collect import CollectSpec, _write_report


def test_exact_collect_report_binds_supplied_replay_config_and_proof(tmp_path):
    raw = tmp_path / 'raw'
    raw.mkdir()
    replay = tmp_path / 'human.rpy'
    replay.write_bytes(b'fixture, not a real replay')
    config = tmp_path / 'capture.json'
    settings = {'schema': 'v375-exact-capture/1', 'requested_frames': 3}
    config.write_text(json.dumps(settings), encoding='utf-8')
    proof = raw / 'frame-proof.json'
    proof.write_text('{"fixture":true}', encoding='utf-8')
    spec = CollectSpec(modality='privileged', source='replay', out_dir=raw,
                       replay=replay, frame_proof='exact', exact_config=config)
    report = _write_report(spec, raw, {}, 0)
    identity = report['capture_identity']
    assert identity['source'] == 'replay'
    assert identity['replay_sha256'] == hashlib.sha256(replay.read_bytes()).hexdigest()
    assert identity['config_sha256'] == evidence_sha(settings)
    assert identity['collection_config_file_sha256'] == hashlib.sha256(config.read_bytes()).hexdigest()
    assert identity['exact_manifest_sha256'] == hashlib.sha256(proof.read_bytes()).hexdigest()
    assert identity['collection_config'] == settings


def test_legacy_collect_does_not_claim_replay_content_identity(tmp_path):
    spec = CollectSpec(modality='privileged', source='replay', out_dir=tmp_path, replay=Path('unused'))
    report = _write_report(spec, tmp_path, {}, 0)
    assert 'capture_identity' not in report
