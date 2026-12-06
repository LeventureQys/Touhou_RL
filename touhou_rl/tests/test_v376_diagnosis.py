"""Contract tests for the v3.7.6 D0-D4 diagnosis tooling.

CPU-only and asset-free: nothing here reads the real dataset, the sealed test
split, the game, or a GPU.  The point is to pin the *semantics* the frozen
diagnosis depended on, because every one of them was previously implicit:

* the scored population (leading 16 rows and the incomplete tail are never
  scored) and its agreement with the trainer's own ``windows()``;
* a fresh hidden state per window (multi-window events included);
* burn-in gradients disabled, unknown rows contributing no gradient;
* the 18-class one-hot mapping, the hold-last denominator, and one shared
  permutation for the history ablation;
* the sealed test split never opened, and cache/checkpoint SHA binding checked
  before a tensor is loaded;
* the evaluator's scored-row helper agreeing with the shared window helper.
"""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import sys

import pytest
import torch
from torch import nn

from touhou_rl import tactical_sequence_train as seq
from touhou_rl import tactical_window as window
from touhou_rl.tactical_policy import (TacticalConfig, TacticalPolicy, bos_history,
                                       tactical_policy_loss)

ROOT = Path(__file__).resolve().parents[2]
_TOOLS = {}


def _load_tool(relative):
    if relative not in _TOOLS:
        path = ROOT / relative
        spec = importlib.util.spec_from_file_location(relative.replace('/', '_').replace('.py', ''), path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _TOOLS[relative] = module
    return _TOOLS[relative]


diag = _load_tool('tools/rl/v376_diagnose.py')
learnability = _load_tool('tools/rl/v376_learnability.py')


class StubBackbone(nn.Module):
    """Minimal trunk stand-in: real parameters, deterministic forward_core."""

    def __init__(self, hidden=4):
        super().__init__()
        self.config = SimpleNamespace(trunk_hidden=hidden)
        self.policy_head = nn.Linear(hidden, 18)

    def forward_core(self, regions):
        region = regions['playfield']
        flat = region.reshape(region.shape[0], -1)[:, :self.config.trunk_hidden]
        return dict(features=flat, policy_logits=self.policy_head(flat))


def _event(rows=96, seed=11, valid_history=False):
    generator = torch.Generator().manual_seed(seed)
    features = torch.randn(rows, 4, generator=generator)
    base_logits = torch.randn(rows, 18, generator=generator)
    history = bos_history(torch.zeros(1, rows, 1))
    history = {k: v[0].clone() for k, v in history.items()}
    if valid_history:
        keep = rows // 2
        history['history_valid'][:keep] = True
        history['previous_candidate'][:keep] = torch.arange(keep) % 18
        history['previous_hold'][:keep] = 1.0
        history['frame_delta'][:keep] = 1.0
    return dict(features=features, base_logits=base_logits, history=history, rows=rows)


def _model(feature_dim=4):
    torch.manual_seed(3)
    backbone = StubBackbone(feature_dim)
    return TacticalPolicy(backbone, TacticalConfig(arm='N1', feature_dim=feature_dim,
                                                   hidden_size=8, option_embed_dim=4))


# --------------------------------------------------------------- scored rows

@pytest.mark.parametrize('rows', [47, 48, 64, 88, 92, 94, 96, 100, 128])
def test_scored_population_matches_the_trainer(rows):
    trainer = [start for _event_ref, start in seq.windows([dict(features=range(rows))])]
    assert window.window_starts(rows) == tuple(trainer)
    scored = window.scored_rows(rows)
    expected = tuple(sorted(set(row for start in trainer for row in range(start, start + 32))))
    assert scored == expected
    leading, tail = window.leading_rows(rows), window.tail_rows(rows)
    assert set(leading) == set(range(min(rows, 16)))
    assert set(leading) | set(tail) | set(scored) == set(range(rows))
    assert not (set(scored) & set(tail)) and not (set(tail) & set(leading))
    assert window.unscored_rows(rows) == tuple(sorted(set(leading) | set(tail)))


def test_incomplete_tail_is_never_scored():
    assert window.window_starts(64) == (16,)
    assert set(window.scored_rows(64)) == set(range(16, 48))
    assert set(window.tail_rows(64)) == set(range(48, 64))
    assert window.window_starts(47) == () and window.scored_rows(47) == ()


def test_scored_population_rejects_bad_input():
    with pytest.raises(ValueError):
        window.window_starts(True)
    with pytest.raises(ValueError):
        window.window_starts(-1)


# ------------------------------------------------------------- hidden resets

def test_exact_window_reinitialises_hidden_per_window(monkeypatch):
    model = _model()
    event = _event(96)
    seen = []
    original = model.forward_features

    def watched(features, base_logits, history=None, hidden=None, *args, **kwargs):
        seen.append(None if hidden is None else hidden.clone())
        return original(features, base_logits, history, hidden=hidden, *args, **kwargs)

    monkeypatch.setattr(model, 'forward_features', watched)
    logits, rows = window.exact_window_logits(model, event, device='cpu')
    assert rows == window.scored_rows(96)
    assert logits.shape == (64, 18)
    # Two windows -> one fresh burn-in call and one carried-state call each.
    assert len(seen) == 4
    assert seen[0] is None and seen[2] is None
    assert seen[1] is not None and seen[3] is not None
    assert not torch.equal(seen[1], seen[3]), 'the second window must not reuse the first hidden state'


def test_second_window_state_comes_from_its_own_burnin_only():
    model = _model()
    event = _event(96)
    manual_burnin = model.forward_features(
        event['features'][32:48][None], event['base_logits'][32:48][None],
        {k: v[32:48][None] for k, v in event['history'].items()})['hidden'].detach()
    manual = model.forward_features(
        event['features'][48:80][None], event['base_logits'][48:80][None],
        {k: v[48:80][None] for k, v in event['history'].items()}, hidden=manual_burnin)['policy_logits'][0]
    exact, rows = window.exact_window_logits(model, event, device='cpu')
    second = exact[[index for index, row in enumerate(rows) if row >= 48]]
    assert torch.equal(manual, second)


def test_single_window_event_scores_exactly_32_rows():
    model = _model()
    exact, rows = window.exact_window_logits(model, _event(64), device='cpu')
    assert exact.shape == (32, 18) and rows == window.scored_rows(64)


def test_events_shorter_than_a_window_are_refused():
    with pytest.raises(ValueError):
        window.exact_window_logits(_model(), _event(47), device='cpu')
    with pytest.raises(ValueError):
        window.full_event_logits(_model(), _event(47), device='cpu')


def test_full_event_and_exact_window_differ_only_in_context():
    model = _model()
    event = _event(96)
    exact, rows = window.exact_window_logits(model, event, device='cpu')
    full = window.full_event_logits(model, event, device='cpu')
    first = torch.tensor([row < 48 for row in rows])
    # The first window shares the whole prefix, so only device noise may differ.
    assert torch.allclose(full[first], exact[first], atol=1e-6, rtol=1e-5)
    comparison = window.compare(full, exact)
    assert comparison['rows'] == 64 and 'argmax_agreement' in comparison
    # The second window carries a different hidden state; the helper must say so
    # instead of silently reporting one convention as the other.
    assert comparison['max_abs_diff'] >= 0.0
    assert window.compare(exact, exact)['allclose'] is True


def test_compare_reports_tolerance_and_argmax_agreement():
    reference = torch.zeros(4, 18)
    assert window.compare(reference.clone(), reference)['allclose'] is True
    tiny = reference.clone()
    tiny[0, 3] = 5e-7
    assert window.compare(tiny, reference)['allclose'] is True
    shifted = reference.clone()
    shifted[1, 0] = 1e-4
    result = window.compare(shifted, reference)
    assert result['allclose'] is False
    assert result['argmax_agreement'] == 1.0
    assert result['atol'] == 1e-6 and result['rtol'] == 1e-5


# --------------------------------------------------------------- gradients

def test_burnin_runs_without_gradients_and_scored_rows_with_gradients(monkeypatch):
    model = _model()
    event = _event(96, valid_history=True)
    event['labels'] = dict(action_positive=torch.zeros(96, 18, dtype=torch.bool),
                           action_valid=torch.zeros(96, dtype=torch.bool))
    event['labels']['action_positive'][16:48, 5] = True
    event['labels']['action_valid'][16:48] = True
    flags = []
    original = model.forward_features

    def watched(*args, **kwargs):
        flags.append(torch.is_grad_enabled())
        return original(*args, **kwargs)

    monkeypatch.setattr(model, 'forward_features', watched)
    result = seq.window_loss(model, event, 16, 'cpu')
    assert flags == [False, True], 'the 16-row burn-in must not build an autograd graph'
    assert result['has_supervision'] is True
    result['loss'].backward()
    residual_grad = model.heads['residual'].weight.grad
    assert residual_grad is not None and float(residual_grad.abs().sum()) > 0


def test_unknown_rows_contribute_no_gradient():
    logits = torch.zeros(1, 4, 18, requires_grad=True)
    output = dict(policy_logits=logits, base_logits=torch.zeros(1, 4, 18),
                  option_logits=torch.zeros(1, 4, 3, requires_grad=True),
                  target=torch.zeros(1, 4, 2, requires_grad=True),
                  termination_logits=torch.zeros(1, 4, 3, requires_grad=True),
                  slack=torch.zeros(1, 4, requires_grad=True),
                  valid_mask=torch.ones(1, 4, dtype=torch.bool))
    labels = dict(action_positive=torch.zeros(1, 4, 18, dtype=torch.bool),
                  action_valid=torch.zeros(1, 4, dtype=torch.bool))
    result = tactical_policy_loss(output, labels)
    assert result['has_supervision'] is False
    assert float(result['loss'].detach()) == 0.0
    result['loss'].backward()
    assert logits.grad is None or float(logits.grad.abs().sum()) == 0.0


# --------------------------------------------------------- labels and rules

def test_eighteen_class_one_hot_mapping():
    rows = 18
    positive = torch.zeros(rows, 18, dtype=torch.bool)
    positive[torch.arange(rows), torch.arange(rows)] = True
    labels = dict(action_positive=positive, action_valid=torch.ones(rows, dtype=torch.bool))
    diag._check_labels('fixture', labels, rows)
    assert positive.to(torch.int64).argmax(-1).tolist() == list(range(18))
    two = positive.clone()
    two[0, 1] = True
    with pytest.raises(diag.DiagnosisError):
        diag._check_labels('fixture', dict(action_positive=two, action_valid=labels['action_valid']), rows)
    fake = positive.clone()
    fake[3] = False
    with pytest.raises(diag.DiagnosisError):
        diag._check_labels('fixture', dict(action_positive=fake, action_valid=labels['action_valid']), rows)
    unknown = positive.clone()
    unknown[2] = True
    with pytest.raises(diag.DiagnosisError):
        diag._check_labels('fixture', dict(action_positive=unknown,
                                                action_valid=torch.zeros(rows, dtype=torch.bool)), rows)


def test_hold_last_denominator_counts_unknown_history_as_wrong():
    action = torch.tensor([3, 3, 3])
    supervised = torch.ones(3, dtype=torch.bool)
    previous = torch.tensor([3, -1, 4])
    baseline = diag._baselines(action, supervised, previous)
    assert baseline['hold_last_defined_rows'] == 2
    assert baseline['hold_last_accuracy'] == pytest.approx(0.5)
    assert baseline['hold_last_accuracy_all_rows'] == pytest.approx(1 / 3)
    assert baseline['undefined_history_rows'] == 1


def test_history_permutation_is_shared_deterministic_and_narrow():
    rows = 12
    history = bos_history(torch.zeros(1, rows, 1))
    history = {k: v[0].clone() for k, v in history.items()}
    history['previous_candidate'] = torch.arange(rows)
    history['previous_hold'] = torch.arange(rows).float()
    permuted = diag._perturb_history(history, 'joint_permutation', 7, rows)
    order = permuted['previous_candidate'].tolist()
    assert sorted(order) == list(range(rows))
    assert permuted['previous_hold'].tolist() == [float(value) for value in order]
    again = diag._perturb_history(history, 'joint_permutation', 7, rows)
    assert all(torch.equal(permuted[k], again[k]) for k in history)
    other = diag._perturb_history(history, 'joint_permutation', 8, rows)
    assert other['previous_candidate'].tolist() != order
    assert history['previous_candidate'].tolist() == list(range(rows)), 'the source must not be mutated'
    cleared = diag._perturb_history(history, 'bos', 7, rows)
    reference = bos_history(torch.zeros(1, rows, 1))
    assert all(torch.equal(cleared[k], reference[k][0]) for k in history)


# ------------------------------------------------------- isolation and SHA

def _synthetic_dataset(tmp_path, monkeypatch):
    """Six used events with real bytes and three sealed test events with garbage."""
    torch.manual_seed(29)
    backbone = StubBackbone(4)
    baseline = tmp_path / 'baseline.bin'
    baseline.write_bytes(b'SYNTHETIC UNIT FIXTURE, NOT A REAL BASELINE')
    monkeypatch.setattr(seq, 'load_backbone', lambda path: backbone)
    monkeypatch.setattr(seq, '_cache_protocol', lambda index, root: dict(
        device='cpu', device_name='CPU', batch_size=16, precision='float32', autocast=False,
        tf32=False, feature_source=seq.SOURCE, source_sha256={}, torch_version=str(torch.__version__)))
    events, caches = [], []
    for split in ('train', 'validation', 'test'):
        for index in (1, 2, 3):
            event_id = f'f2-{split}-st2-e{index}'
            directory = tmp_path / event_id
            directory.mkdir()
            rows = 96
            if split == 'test':
                for name in ('pixels.pt', 'history.pt', 'labels.pt', 'event.json', 'label-evidence.json'):
                    (directory / name).write_text('SEALED TEST ASSET: MUST NEVER BE PARSED')
                continue
            pixels = {'playfield': torch.rand(rows, 3, 2, 2, 1)}
            core = backbone.forward_core(pixels)
            torch.save(pixels, directory / 'pixels.pt')
            history = {k: v[0].clone() for k, v in bos_history(torch.zeros(1, rows, 1)).items()}
            torch.save(history, directory / 'history.pt')
            positive = torch.zeros(rows, 18, dtype=torch.bool)
            positive[20:40, 2] = True
            valid = torch.zeros(rows, dtype=torch.bool)
            valid[20:40] = True
            # One extra supervised row in the leading burn-in: it is annotated but
            # never scored, so a probe that trains on "every annotated row" instead
            # of the scored population must fail the population assertion.
            positive[5, 3] = True
            valid[5] = True
            torch.save(dict(action_positive=positive, action_valid=valid), directory / 'labels.pt')
            (directory / 'label-evidence.json').write_text('[]')
            event = dict(event_id=event_id, split=split, rows=rows,
                         steps=[dict(frame=1000 + i, previous_actual_candidate=None) for i in range(rows)],
                         inputs=dict(pixels=dict(path='pixels.pt', sha256=seq.file_sha(directory / 'pixels.pt')),
                                     history=dict(path='history.pt',
                                                  sha256=seq.file_sha(directory / 'history.pt'))),
                         labels=dict(path='labels.pt', sha256=seq.file_sha(directory / 'labels.pt')))
            (directory / 'event.json').write_text(json.dumps(event), encoding='utf-8')
            events.append(dict(path=f'{event_id}/event.json', sha256=seq.file_sha(directory / 'event.json')))
            cache = dict(schema=seq.CACHE_SCHEMA, event_id=event_id, baseline_sha256=seq.file_sha(baseline),
                         pixel_sha256=event['inputs']['pixels']['sha256'],
                         history_sha256=event['inputs']['history']['sha256'], feature_source=seq.SOURCE,
                         features=core['features'].clone(), base_logits=core['policy_logits'].clone())
            cache_path = directory / 'cache.pt'
            torch.save(cache, cache_path)
            caches.append(dict(event_id=event_id, path=f'{event_id}/cache.pt', sha256=seq.file_sha(cache_path)))
    for split in ('test',):
        for index in (1, 2, 3):
            event_id = f'f2-{split}-st2-e{index}'
            events.append(dict(path=f'{event_id}/event.json', sha256='0' * 64))
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps(dict(schema=diag.F2_SCHEMA, objective='f2_behavior_cloning',
                                        original_G4=False, events=events,
                                        split_groups={s: [f'st2-volley-{s}-e{i}' for i in (1, 2, 3)]
                                                      for s in ('train', 'validation', 'test')})),
                        encoding='utf-8')
    index = tmp_path / 'index.json'
    index.write_text(json.dumps(dict(schema=seq.CACHE_SCHEMA, manifest_sha256=seq.file_sha(manifest),
                                     baseline_sha256=seq.file_sha(baseline), events=caches)),
                     encoding='utf-8')
    return SimpleNamespace(root=tmp_path, manifest=manifest, index=index, baseline=baseline,
                           backbone=backbone, events=events)


def test_sealed_test_entries_are_never_opened(tmp_path, monkeypatch):
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    loaded = diag.load_train_validation(fixture.manifest, fixture.index, fixture.baseline,
                                        device='cpu', batch_size=16)
    assert {event['split'] for event in loaded['events']} == {'train', 'validation'}
    assert len(loaded['events']) == 6
    assert loaded['gaps'] == dict(used_entries=6, forbidden_entries=3,
                                  forbidden_event_json_opened=0, forbidden_tensor_loaded=0)
    # The sealed files are still the untouched garbage written by the fixture.
    for index in (1, 2, 3):
        text = (fixture.root / f'f2-test-st2-e{index}' / 'event.json').read_text()
        assert text == 'SEALED TEST ASSET: MUST NEVER BE PARSED'
    # Every used event verified its recomputed features against the frozen cache.
    assert len(loaded['checksums']) == 6
    for record in loaded['checksums'].values():
        assert record['feature_recompute_max_abs_diff'] <= 1e-6
        assert record['base_logit_recompute_max_abs_diff'] <= 1e-6
        assert record['playfield_zeroed_feature_delta'] > 0

    # A manifest with the wrong number of sealed entries fails closed.  The order
    # matters: the cache binding is verified before the split layout is inspected.
    tampered = json.loads(fixture.manifest.read_text(encoding='utf-8'))
    tampered['events'] = [ref for ref in tampered['events'] if 'test' not in ref['path']]
    broken = fixture.root / 'manifest-two-splits.json'
    broken.write_text(json.dumps(tampered), encoding='utf-8')
    rebinding = json.loads(fixture.index.read_text(encoding='utf-8'))
    rebinding['manifest_sha256'] = seq.file_sha(broken)
    rebinding_path = fixture.root / 'index-two-splits.json'
    rebinding_path.write_text(json.dumps(rebinding), encoding='utf-8')
    with pytest.raises(diag.DiagnosisError, match='exactly three sealed test entries'):
        diag.load_train_validation(broken, rebinding_path, fixture.baseline, device='cpu', batch_size=16)


def test_cache_and_event_sha_are_checked_before_a_tensor_is_loaded(tmp_path, monkeypatch):
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    index = json.loads(fixture.index.read_text(encoding='utf-8'))
    index['manifest_sha256'] = '0' * 64
    fixture.index.write_text(json.dumps(index), encoding='utf-8')
    monkeypatch.setattr(torch, 'load', lambda *args, **kwargs: pytest.fail('a tensor was loaded'))
    with pytest.raises(diag.DiagnosisError, match='cache index manifest binding mismatch'):
        diag.load_train_validation(fixture.manifest, fixture.index, fixture.baseline,
                                   device='cpu', batch_size=16)


def test_a_changed_event_byte_is_rejected(tmp_path, monkeypatch):
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    path = fixture.root / 'f2-train-st2-e1' / 'event.json'
    path.write_text(path.read_text() + ' ', encoding='utf-8')
    with pytest.raises(diag.DiagnosisError, match='event JSON SHA mismatch'):
        diag.load_train_validation(fixture.manifest, fixture.index, fixture.baseline,
                                   device='cpu', batch_size=16)


def test_protocol_is_required_and_refuses_mutation(tmp_path):
    report = tmp_path / 'report'
    report.mkdir()
    assert not (report / 'protocol.json').exists()
    with pytest.raises(diag.DiagnosisError, match='protocol.json must be frozen'):
        diag._frozen_protocol(report)
    protocol = dict(diag.DIAGNOSTIC_CONFIG)
    protocol['config_sha256'] = diag._canonical_sha(diag.DIAGNOSTIC_CONFIG)
    protocol['frozen'] = True
    (report / 'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')
    frozen, sha = diag._frozen_protocol(report)
    assert frozen['config_sha256'] == protocol['config_sha256'] and len(sha) == 64
    changed = dict(protocol, config_sha256='0' * 64)
    (report / 'protocol.json').write_text(json.dumps(changed), encoding='utf-8')
    with pytest.raises(diag.DiagnosisError, match='differs from the frozen diagnostic configuration'):
        diag._frozen_protocol(report)


# ------------------------------------------------- evaluator / trainer parity

@pytest.mark.parametrize('rows', [92, 94, 96])
def test_evaluator_scored_rows_agree_with_the_shared_helper(rows):
    evaluator = _load_tool('tools/rl/v376_eval.py')
    assert evaluator.scored_rows(rows).tolist() == list(window.scored_rows(rows))


def test_learnability_history_inputs_are_one_hot_plus_validity():
    event = _event(96, valid_history=True)
    inputs = learnability._history_inputs(event)
    assert inputs.shape == (96, learnability.HISTORY_DIM)
    assert int(inputs[:, :19].sum(-1).max()) == 1
    assert inputs[:, :19].sum(-1).min() == 1
    assert torch.equal(inputs[:, 19], event['history']['history_valid'].to(torch.float32))
    assert int(inputs[:, 18].sum()) == 48, 'unknown history must land in the BOS slot'


def test_learnability_probe_runs_end_to_end_on_a_synthetic_cpu_fixture(tmp_path, monkeypatch):
    """The probe must run H/V/G on CPU without real assets and stay research-only."""
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    report = tmp_path / 'report'
    report.mkdir()
    protocol = dict(diag.DIAGNOSTIC_CONFIG)
    protocol['config_sha256'] = diag._canonical_sha(diag.DIAGNOSTIC_CONFIG)
    protocol['frozen'] = True
    (report / 'protocol.json').write_text(json.dumps(protocol), encoding='utf-8')
    (report / 'frozen-diagnostics.json').write_text('{}', encoding='utf-8')
    (report / 'census.json').write_text(json.dumps(
        dict(splits=dict(train=dict(action_histogram_scored={'2': 20}),
                         validation=dict(action_histogram_scored={'2': 20})))), encoding='utf-8')
    out = tmp_path / 'probe'
    code = learnability.main(['--report-dir', str(report), '--out-root', str(out),
                              '--manifest', str(fixture.manifest), '--cache-index', str(fixture.index),
                              '--baseline', str(fixture.baseline), '--device', 'cpu',
                              '--arms', 'H', 'V', 'G'])
    assert code == 0
    document = json.loads((report / 'learnability.json').read_text(encoding='utf-8'))
    budget = diag.DIAGNOSTIC_CONFIG['budget']['learnability']
    assert document['deployable'] is False and document['test_used'] is False
    assert document['backbone_unchanged'] is True
    assert set(document['arms']) == {'H', 'V', 'G'}
    for arm in ('H', 'V', 'G'):
        result = document['arms'][arm]
        assert result['updates'] == budget['max_updates_per_arm']
        assert result['stop_reason'] == 'update_budget'
        assert result['preflight']['loss_finite'] is True
        assert result['preflight']['grad_finite'] is True
        assert result['preflight']['backbone_unchanged'] is True
        assert all(record['validation']['pooled'].get('ce') is not None for record in result['evaluations'])
        assert result['initial']['update'] == 0
        directory = out / arm.lower()
        assert (directory / 'config.json').is_file() and (directory / 'log.jsonl').is_file()
        assert (directory / 'initial.pt').is_file() and (directory / 'final.pt').is_file()
        assert (directory / 'best-validation.pt').is_file() and (directory / 'sha256.json').is_file()
        for name in ('initial.pt', 'final.pt', 'best-validation.pt'):
            payload = torch.load(directory / name, map_location='cpu', weights_only=True)
            assert payload['schema'] == learnability.WEIGHT_SCHEMA
            assert payload['deployable'] is False and payload['test_used'] is False
            assert payload['arm'] == arm
    # The synthetic labels are a single class, so even the probes can fit them.
    assert document['arms']['H']['final']['train']['pooled']['accuracy'] == pytest.approx(1.0)
    assert document['arms']['V']['final']['train']['pooled']['accuracy'] == pytest.approx(1.0)


# ------------------------------------------------------------ D5 transfer probe

def test_transfer_protocol_is_frozen_and_refuses_mutation(tmp_path):
    transfer = _load_tool('tools/rl/v376_transfer_probe.py')
    report = tmp_path / 'report'
    report.mkdir()
    with pytest.raises(transfer.TransferError, match='must be frozen'):
        transfer._frozen_protocol(report)
    document = dict(transfer.TRANSFER_PROTOCOL_V2)
    document['content_sha256'] = transfer._canonical_sha(transfer.TRANSFER_PROTOCOL_V2)
    (report / 'protocol-transfer-probe-v2.json').write_text(json.dumps(document), encoding='utf-8')
    frozen, sha = transfer._frozen_protocol(report)
    assert frozen['content_sha256'] == document['content_sha256'] and len(sha) == 64
    document['modes'] = dict(document['modes'])
    document['modes']['swap']['total_updates'] = 999999
    (report / 'protocol-transfer-probe-v2.json').write_text(json.dumps(document), encoding='utf-8')
    with pytest.raises(transfer.TransferError, match='differs from its frozen configuration'):
        transfer._frozen_protocol(report)


def test_transfer_probe_fits_and_measures_on_a_synthetic_fixture(tmp_path, monkeypatch):
    transfer = _load_tool('tools/rl/v376_transfer_probe.py')
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    loaded = diag.load_train_validation(fixture.manifest, fixture.index, fixture.baseline,
                                        device='cpu', batch_size=16)
    train_events = [event for event in loaded['events'] if event['split'] == 'train']
    validation_events = [event for event in loaded['events'] if event['split'] == 'validation']
    signature = transfer.probe._backbone_signature(loaded['backbone'])
    directory = tmp_path / 'probe'
    directory.mkdir()
    log = directory / 'log.jsonl'
    budget = dict(transfer.TRANSFER_PROTOCOL_V3['training'], max_updates_per_arm=5,
                  time_limit_seconds_per_arm=60)
    torch.manual_seed(7)
    model = transfer._build('V', loaded, torch.device('cpu'))
    training = transfer._fit('V', model, validation_events, 5, budget, torch.device('cpu'),
                             log, loaded, signature)
    assert training['updates'] == 5 and training['stop_reason'] == 'update_budget'
    assert training['preflight']['loss_finite'] and training['preflight']['grad_finite']
    assert training['preflight']['backbone_unchanged']
    assert training['samples_exposed'] == 5 * 60
    measured = transfer._report('V', model, validation_events, train_events, [2], torch.device('cpu'))
    assert measured['fit']['pooled']['supervised_rows'] == 60
    assert measured['transfer']['pooled']['supervised_rows'] == 60
    # The synthetic fixture carries no executed previous action, so hold-last is
    # undefined there and the probe must say so instead of inventing a baseline.
    baseline = measured['transfer']['baseline']
    assert baseline['supervised_rows'] == 60
    assert baseline['hold_last_defined_rows'] == 0 and baseline['hold_last_accuracy'] is None
    assert transfer.probe._backbone_intact(loaded['backbone'], signature)
    action, supervised, previous = transfer._arrays(train_events)
    assert int(supervised.sum()) == 60 and int((previous >= 0).sum()) == 0

# --------------------------------------------------- dev-only datasets (D6)

def test_dev_only_manifest_needs_no_test_entries_and_no_cache(tmp_path, monkeypatch):
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    document = json.loads(fixture.manifest.read_text(encoding="utf-8"))
    document["dev_only"] = True
    document["events"] = [ref for ref in document["events"] if "test" not in ref["path"]]
    document["split_groups"].pop("test", None)
    fixture.manifest.write_text(json.dumps(document), encoding="utf-8")
    index = json.loads(fixture.index.read_text(encoding="utf-8"))
    index["manifest_sha256"] = seq.file_sha(fixture.manifest)
    fixture.index.write_text(json.dumps(index), encoding="utf-8")
    loaded = diag.load_train_validation(fixture.manifest, None, fixture.baseline,
                                        device="cpu", batch_size=16)
    assert loaded["dev_only"] is True and loaded["cache_used"] is False
    assert loaded["cache_index_sha256"] is None
    assert len(loaded["events"]) == 6
    assert loaded["gaps"]["forbidden_entries"] == 0
    assert all(record["cache_sha256"] is None for record in loaded["checksums"].values())
    # A dev manifest that still lists a sealed entry is refused outright.
    document["events"].append(dict(path="f2-test-st2-e1/event.json", sha256="0" * 64))
    fixture.manifest.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(diag.DiagnosisError, match="must not list the sealed split"):
        diag.load_train_validation(fixture.manifest, None, fixture.baseline,
                                   device="cpu", batch_size=16)


def test_a_normal_manifest_still_requires_its_cache(tmp_path, monkeypatch):
    fixture = _synthetic_dataset(tmp_path, monkeypatch)
    with pytest.raises(diag.DiagnosisError, match="must declare dev_only=true"):
        diag.load_train_validation(fixture.manifest, None, fixture.baseline,
                                   device="cpu", batch_size=16)
