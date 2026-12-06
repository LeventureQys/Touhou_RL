"""F2 gate dispatch uses content audit, never self-declared passed strings."""
import json
import sys
from types import SimpleNamespace

import pytest

from touhou_rl import tactical_data, tactical_train


F2 = 'v376-f2-bc-events/1'


def manifest(tmp_path, schema=F2):
    path = tmp_path/'manifest.json'
    obj = dict(schema=schema, teacher_gate='passed', pixel_alignment_gate='passed',
               data_audit_gate='passed', input_kind='real_pixels', passed='passed',
               events=[dict(path='event.json', sha256='0'*64)],
               split_groups={s: [s] for s in ('train', 'validation', 'test')})
    path.write_text(json.dumps(obj), encoding='utf-8')
    return path, obj


def install(monkeypatch, audit, view):
    # Isolate dispatch contract from the dataset builder and actual captures.
    monkeypatch.setitem(sys.modules, 'touhou_rl.f2_dataset',
                        SimpleNamespace(audit_dataset=audit, legacy_training_view=view))


@pytest.mark.parametrize('result', [dict(passed=False, errors=['bad bytes']),
                                        dict(passed='passed', errors=[]),
                                        dict(passed=True, errors=['bad bytes']),
                                        dict(passed=True, errors=[], manifest_sha256='wrong')])
def test_f2_fake_passed_rejected_before_training_view(tmp_path, monkeypatch, result):
    path, _ = manifest(tmp_path)
    result.setdefault('manifest_sha256', tactical_data.file_sha(path))
    install(monkeypatch, lambda p: result,
            lambda p: pytest.fail('view must not precede successful audit'))
    with pytest.raises(ValueError, match='F2 content audit'):
        tactical_train.validate_training_gate(path)


def test_f2_audit_precedes_view_and_schema_survives(tmp_path, monkeypatch):
    path, obj = manifest(tmp_path)
    calls = []
    def audit(p):
        calls.append(('audit', p))
        return dict(passed=True, errors=[], manifest_sha256=tactical_data.file_sha(p))
    def view(p):
        calls.append(('view', p))
        return obj
    install(monkeypatch, audit, view)
    result = tactical_train.validate_training_gate(path)
    assert result['schema'] == F2 and result['events'] == obj['events']
    assert calls == [('audit', path), ('view', path)]


def test_audit_manifest_dispatches_to_f2(tmp_path, monkeypatch):
    path, _ = manifest(tmp_path)
    sentinel = dict(passed=False, errors=['real audit rejection'])
    calls = []
    def audit(p):
        calls.append(p)
        return sentinel
    install(monkeypatch, audit, lambda p: pytest.fail('audit must not request view'))
    assert tactical_data.audit_manifest(path) is sentinel
    assert calls == [path]


def test_legacy_api_compatible_but_cli_not_real_ready(tmp_path, capsys):
    path, obj = manifest(tmp_path, 'v373-paired-events/1')
    assert tactical_train.validate_training_gate(path) == obj
    with pytest.raises(SystemExit) as exc:
        tactical_train.main(['check-gate', '--manifest', str(path)])
    assert exc.value.code == 2
    captured = capsys.readouterr()
    assert 'structural research only' in captured.err
    assert 'eligible' not in captured.out


def test_f2_cli_states_bc_not_deployment(tmp_path, monkeypatch, capsys):
    path, obj = manifest(tmp_path)
    install(monkeypatch,
            lambda p: dict(passed=True, errors=[], manifest_sha256=tactical_data.file_sha(p)),
            lambda p: obj)
    tactical_train.main(['check-gate', '--manifest', str(path)])
    assert 'NOT deployment or original G4' in capsys.readouterr().out


def test_f2_view_cannot_downgrade_schema(tmp_path, monkeypatch):
    path, obj = manifest(tmp_path)
    obj['schema'] = 'v373-paired-events/1'
    install(monkeypatch,
            lambda p: dict(passed=True, errors=[], manifest_sha256=tactical_data.file_sha(p)),
            lambda p: obj)
    with pytest.raises(ValueError, match='invalid F2 training view'):
        tactical_train.validate_training_gate(path)


# Existing synthetic fixture exercises the same loop, without real training.
from touhou_rl.tests.test_tactical_sequence_train import (
    synthetic, dump_json, write_index,
    test_unknown_batch_never_steps_or_exports_weights as _unknown_no_step,
    test_test_tensors_not_loaded as _test_not_loaded,
)
from touhou_rl import tactical_sequence_train as seq


def as_f2(f):
    obj = json.loads(f.manifest.read_text())
    obj['schema'] = F2
    dump_json(f.manifest, obj)
    index = json.loads(f.index.read_text())
    index['manifest_sha256'] = seq.file_sha(f.manifest)
    write_index(f.index, index)
    return f


def test_f2_prepare_objective_and_no_test_selection(synthetic, monkeypatch):
    f = as_f2(synthetic)
    _test_not_loaded(f, monkeypatch)
    _, _, provenance = seq.prepare(f.manifest, f.index, f.baseline)
    assert provenance['objective'] == 'f2_behavior_cloning'
    assert provenance['original_G4'] is False
    assert provenance['dataset_schema'] == F2
    assert {'f2_dataset.py', 'f2_labels.py'} <= seq._source_hashes().keys()


def test_f2_unknown_never_steps(synthetic, monkeypatch):
    _unknown_no_step(as_f2(synthetic), monkeypatch)
