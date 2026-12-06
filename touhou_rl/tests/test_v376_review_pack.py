"""Fake-raw unit tests: monkeypatched audit is NOT real exact/F2 evidence."""
import importlib.util
import json
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / 'tools/rl/v376_review_pack.py'
spec = importlib.util.spec_from_file_location('v376_review_pack', SCRIPT)
pack = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pack)


def save(path, value):
    path.write_text(json.dumps(value), encoding='utf-8')


@pytest.fixture
def raw(tmp_path, monkeypatch):
    root = tmp_path / 'raw'
    root.mkdir()
    (root / 'frames').mkdir()
    proofs, teachers = [], []
    for i in range(180):
        frame = 2 * i
        image = root / 'frames' / f'{i}.png'
        # Deliberately not real PNGs; upstream audit is isolated/mocked below.
        image.write_bytes(f'fake image {i}'.encode())
        proofs.append(dict(sampleIndex=i, ticket=i + 10, logicFrame=frame,
                           stateSummary=dict(stage=0, stageFrames=frame),
                           imagePath=f'frames/{i}.png', imageSha256=pack.sha(image)))
        teachers.append(dict(sampleIndex=i, ticket=i + 10, logicFrame=frame,
                             state=dict(player_x=120, player_y=200), bullets=[]))
    for name, rows in [('proofs.jsonl', proofs), ('audit-state.jsonl', teachers)]:
        (root / name).write_text(''.join(json.dumps(r) + '\n' for r in rows), encoding='utf-8')
    save(root / 'frame-proof.json', dict(proofRows=dict(path='proofs.jsonl', sha256=pack.sha(root / 'proofs.jsonl')),
                                        auditState=dict(path='audit-state.jsonl', sha256=pack.sha(root / 'audit-state.jsonl'))))
    calls = []
    def audit(*args, **kwargs):
        calls.append((args, kwargs))
        return dict(test_only_fake_audit=True)
    monkeypatch.setattr(pack.exact_audit, 'audit_exact_dataset', audit)
    return root, calls


def test_causal_pending_pack_no_pixel_claims(raw, tmp_path):
    root, calls = raw
    out = tmp_path / 'out'
    result = pack.generate(root, out, 'source-A')
    assert result['candidates'] == 2
    assert calls[0][1] == dict(deep=True, expect_exact=True, require_proof=True)
    candidates = pack.document(out / 'candidates.json')
    assert [x['sample_indices'][0] for x in candidates['candidates']] == [60, 120]
    assert all(x['status'] == 'not_reviewed' for x in candidates['candidates'])
    template = pack.document(out / 'review-template.json')
    assert template['schema'].endswith('pending/1') and template['frozen'] is False
    assert template['independent_visual_review'] is False
    assert template['source']['capture']['sha256'] == pack.sha(root / 'frame-proof.json')
    assert template['source']['proof']['sha256'] == pack.sha(root / 'proofs.jsonl')
    for event in template['events']:
        assert len(event['rows']) == 48 and event['frozen'] is False
        for row in event['rows']:
            o = row['observation']
            assert row['annotation'] is None
            assert row['status'] == 'context_only'
            assert row['unknown_reason'] == 'requires_visual_review'
            assert o['player_px'] is None and o['bullet_tracks'] == []
            assert [im['frame'] for im in o['images']] == [o['frame'] - 4, o['frame'] - 2, o['frame']]
            assert all(im['uri'].startswith('file:') for im in o['images'])
            assert row['privileged_audit']['student_input'] is False
            assert row['privileged_audit']['teacher_tracks_to_fill'] == []
    assert not list(out.glob('*.png'))
    index = (out / 'index.html').read_text(encoding='utf-8')
    assert 'UNREVIEWED' in index and 'stage 0 / frame 120' in index
    assert root.as_uri() in index
    assets = pack.document(out / 'asset-index.json')
    assert all(len(item['sha256']) == 64 for item in assets['assets'])
    for item in assets['outputs']:
        assert item['sha256'] == pack.sha(out / item['path'])
    assert 'slot:N' in (out / 'README.md').read_text(encoding='utf-8')


def test_structural_explicit_diagnostic(raw, tmp_path):
    root, calls = raw
    pack.generate(root, tmp_path / 'diag', 'src', structural=True)
    assert calls[0][1]['deep'] is False
    assert pack.document(tmp_path / 'diag/review-template.json')['audit_mode'] == 'structural_diagnostic_only'


@pytest.mark.parametrize('target', ['existing', 'raw', 'child', 'ancestor'])
def test_refuse_output_overwrite_or_raw_overlap(raw, tmp_path, target):
    root, calls = raw
    out = {'existing': tmp_path / 'existing', 'raw': root,
           'child': root / 'nested', 'ancestor': tmp_path}[target]
    if target == 'existing':
        out.mkdir()
    with pytest.raises(pack.ReviewPackError):
        pack.generate(root, out, 'src')
    assert calls == []


def test_path_escape_rejected_even_with_mock_audit(raw, tmp_path):
    root, _ = raw
    path = root / 'frame-proof.json'
    manifest = pack.document(path)
    manifest['proofRows']['path'] = '../outside.jsonl'
    save(path, manifest)
    with pytest.raises(pack.ReviewPackError, match='escapes'):
        pack.generate(root, tmp_path / 'out', 'src')
    assert not (tmp_path / 'out').exists()


def test_missing_past_rejects_entire_window(raw, tmp_path):
    root, _ = raw
    path = root / 'proofs.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [r for r in rows if r['sampleIndex'] != 59]
    path.write_text(''.join(json.dumps(r) + '\n' for r in rows))
    manifest = pack.document(root / 'frame-proof.json')
    manifest['proofRows']['sha256'] = pack.sha(path)
    save(root / 'frame-proof.json', manifest)
    result = pack.generate(root, tmp_path / 'out', 'src')
    assert result['candidates'] == 1
    c = pack.document(tmp_path / 'out/candidates.json')
    assert c['candidates'][0]['sample_indices'][0] == 121
    assert sum(x['reason'] == 'missing_exact_past_frame' for x in c['rejected']) == 2


def test_upstream_audit_failure_propagates(raw, tmp_path, monkeypatch):
    root, _ = raw
    def fail(*args, **kwargs):
        raise ValueError('bad exact proof')
    monkeypatch.setattr(pack.exact_audit, 'audit_exact_dataset', fail)
    with pytest.raises(ValueError, match='bad exact proof'):
        pack.generate(root, tmp_path / 'out', 'src')
    assert not (tmp_path / 'out').exists()


def test_teacher_binding_and_png_hash_fail_closed(raw, tmp_path):
    root, _ = raw
    (root / 'frames/60.png').write_bytes(b'tampered')
    with pytest.raises(pack.ReviewPackError, match='PNG SHA'):
        pack.generate(root, tmp_path / 'out', 'src')
    assert not (tmp_path / 'out').exists()


def test_cli_help_and_invalid_parameters(raw, tmp_path):
    root, _ = raw
    with pytest.raises(SystemExit) as exc:
        pack.main(['--help'])
    assert exc.value.code == 0
    assert pack.main(['--raw', str(root), '--out', str(tmp_path / 'out'),
                      '--source-id', 'src', '--stage0', '--window', '47']) == 2
    assert not (tmp_path / 'out').exists()


def test_real_summary_integral_float_counters(raw, tmp_path):
    root, _ = raw
    path = root / 'proofs.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    for row in rows:
        row['stateSummary']['stage'] = float(row['stateSummary']['stage'])
        row['stateSummary']['stageFrames'] = float(row['stateSummary']['stageFrames'])
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    manifest = pack.document(root / 'frame-proof.json')
    manifest['proofRows']['sha256'] = pack.sha(path)
    save(root / 'frame-proof.json', manifest)
    assert pack.generate(root, tmp_path / 'float-out', 'src')['candidates'] == 2
    template = pack.document(tmp_path / 'float-out/review-template.json')
    assert all(type(row['observation']['frame']) is int
               for event in template['events'] for row in event['rows'])
    assert isinstance(json.loads(path.read_text().splitlines()[0])['stateSummary']['stageFrames'], float)


def test_ambiguous_stage_frames_exclude_all_occurrences(raw, tmp_path):
    root, _ = raw
    path = root / 'proofs.jsonl'
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows[70]['stateSummary']['stageFrames'] = rows[69]['stateSummary']['stageFrames']
    path.write_text(''.join(json.dumps(row) + '\n' for row in rows))
    manifest = pack.document(root / 'frame-proof.json')
    manifest['proofRows']['sha256'] = pack.sha(path)
    save(root / 'frame-proof.json', manifest)
    pack.generate(root, tmp_path / 'ambiguous', 'src')
    candidates = pack.document(tmp_path / 'ambiguous/candidates.json')
    assert candidates['excluded_ambiguous_frame_count'] == 1
    assert candidates['excluded_ambiguous_row_count'] == 2
    assert candidates['excluded_ambiguous_frames'] == [dict(stage=0, frame=138, sample_indices=[69, 70])]
    assert candidates['candidates'][0]['sample_indices'][0] == 120
    assert any(item['reason'] == 'ambiguous_stage_frame' for item in candidates['rejected'])
    template = pack.document(tmp_path / 'ambiguous/review-template.json')
    assert all(image['frame'] != 138 for event in template['events'] for row in event['rows']
               for image in row['observation']['images'])


@pytest.mark.parametrize('value', [True, False, float('nan'), float('inf'), -1, 3.5, '4'])
def test_counter_rejects_nonintegral_nonfinite_and_bool(value):
    with pytest.raises(pack.ReviewPackError):
        pack.frame_number(value)
