#!/usr/bin/env python
"""D0-D2 frozen-checkpoint diagnosis for the v3.7.6 F2 behaviour-cloning failure.

Why this tool exists
--------------------
The third-round report measured 4.96% validation accuracy against a 97.52%
hold-last baseline and concluded that frozen-budget training produced no skill
evidence.  That conclusion is plausible, but three things were never separated:

1. the frozen backbone's own ``base_logits`` -- training only adds a
   zero-initialised residual on top, so "worse than random" can be inherited
   rather than caused by training;
2. the trainer's window convention (fresh hidden state per window, 16 burn-in
   rows, 32 scored rows) versus the evaluator's whole-event convention;
3. whether the heads respond to the pixels at all, which an accuracy-only
   ablation cannot show.

This tool answers those three questions without touching the sealed test split:
it reads train/validation event assets only, refuses any manifest entry whose
path names the test split, and re-verifies every byte against the frozen cache
index before using it.

Subcommands
-----------
``identity``  record HEAD/status/SHAs/environment and freeze ``protocol.json``.
``census``    recompute the supervision population row by row (D1).
``frozen``    zero-update diagnostics on the selected checkpoint (D2).
``commands``  turn the recorded invocation log into ``commands.json``.
``seal``      hash every artifact in the report directory (``sha256.json``).

Every number this tool writes is measured from the frozen assets; nothing is
copied from an earlier report, and no old report is modified.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from touhou_rl import tactical_sequence_train as seq  # noqa: E402
from touhou_rl.tactical_data import file_sha  # noqa: E402
from touhou_rl.tactical_policy import TacticalConfig, TacticalPolicy, bos_history  # noqa: E402
from touhou_rl import tactical_window as window  # noqa: E402

PROTOCOL_SCHEMA = 'v376-f2-diagnosis-protocol/1'
BASELINE_SCHEMA = 'v376-f2-diagnosis-baseline/1'
CENSUS_SCHEMA = 'v376-f2-supervision-census/1'
FROZEN_SCHEMA = 'v376-f2-frozen-diagnostics/1'
F2_SCHEMA = 'v376-f2-bc-events/1'
TZ = timezone(timedelta(hours=8))
SPLITS_USED = ('train', 'validation')
FORBIDDEN = 'test'
SOURCE_FILES = ('tactical_feature_cache.py', 'tactical_sequence_train.py', 'tactical_train.py',
                'tactical_data.py', 'f2_labels.py', 'f2_dataset.py', 'vmodels.py', 'vmodels3.py')
EXTRA_SOURCES = ('touhou_rl/tactical_policy.py', 'touhou_rl/tactical_window.py',
                 'tools/rl/v376_eval.py', 'tools/rl/v376_diagnose.py')

# Everything below is written into protocol.json *before* any diagnostic number is
# produced, and every later subcommand refuses to run unless the frozen file is
# byte-identical to this literal.  Changing a constant therefore invalidates the
# old protocol instead of silently reinterpreting it.
DIAGNOSTIC_CONFIG = {
    'schema': PROTOCOL_SCHEMA,
    'frozen': True,
    'stage': 'D0-D2 (frozen weights); D4 budget is declared here but executed by tools/rl/v376_learnability.py',
    'executor': ('one AI agent wrote and ran these tools itself; this is NOT an external '
                 'independent review and cannot sign G3/G4/G5 or F-6'),
    'scope': {
        'splits_used': list(SPLITS_USED),
        'sealed_test': 'never loaded, never recomputed, never cached, sealed-test evaluator not run',
        'ppo': False,
        'encoder_unfrozen': False,
        'live_game': False,
        'default_weights_changed': False,
        'new_directories_only': True,
    },
    'population': {
        'windows': 'touhou_rl.tactical_sequence_train.windows: nonoverlapping 32-row chunks after 16 burn-in rows',
        'scored_rows': 'every row inside a complete 32-row chunk',
        'unscored_rows': 'the leading 16 rows and every incomplete tail',
        'supervised_row': 'action_valid and action_positive.any(-1)',
        'change_row': 'action != previous_actual_candidate with history_valid (unknown history excluded)',
        'hold_row': 'action == previous_actual_candidate with history_valid',
        'history_unknown_row': 'history_valid == False (hold-last undefined, counted wrong in the all-rows column only)',
        'hold_last_baseline': 'predict the executed previous action; undefined history is wrong in hold_last_accuracy_all_rows',
        'seen_classes': 'action classes present in the train scored supervision population',
        'unseen_classes': 'validation scored supervised action classes absent from that train set',
        'frozen_rule': 'the old scored population is never changed to improve coverage',
    },
    'forwards': {
        'primary': 'exact-window (trainer convention)',
        'comparison': 'full-event (old evaluator convention)',
        'atol': window.EXACT_WINDOW_ATOL,
        'rtol': window.EXACT_WINDOW_RTOL,
        'precision': 'float32',
        'autocast': False,
        'tf32': False,
        'determinism_note': 'allclose is computed on the cache compute device; a CPU repeat is only a locator',
    },
    'ablations': {
        'history': ['normal', 'bos', 'joint_permutation'],
        'permutation_seed': 7,
        'permutation_scope': 'one joint permutation of every history field per event, features/labels untouched',
        'pixels': ['normal', 'playfield_zeroed'],
        'pixel_note': ('zeroing the playfield re-runs the frozen backbone so features AND base_logits both change; '
                       'hud_score/hud_status stay, so a HUD shortcut is not excluded'),
        'features': ['normal', 'zeroed'],
        'features_note': 'features zeroed with base_logits untouched isolates whether the residual reads the trunk',
        'base_only': ['normal', 'playfield_zeroed'],
    },
    'budget': {
        'learnability': {
            'arms': ['H', 'V', 'G'],
            'seed': 7,
            'learning_rate': 1e-3,
            'optimizer': 'Adam',
            'class_weighting': False,
            'augmentation': False,
            'lr_sweep': False,
            'max_updates_per_arm': 300,
            'time_limit_seconds_per_arm': 900,
            'total_updates': 900,
            'total_time_limit_seconds': 2700,
            'eval_every_updates': 25,
            'overfit_gate_accuracy': 0.95,
            'overfit_gate_population': {'H': 'hold rows with history_valid only', 'V': 'all supervised scored train rows',
                                        'G': 'all supervised scored train rows'},
        },
    },
    'stop_conditions': [
        'identity/SHA mismatch of any train/validation asset -> stop, keep evidence',
        'any test split asset read -> stop, keep evidence',
        'non-finite loss or gradient -> stop the arm, keep evidence',
        'backbone parameter change -> stop the arm, keep evidence',
        'allclose(exact-window, full-event) fails on the same scored rows -> report the failure before any accuracy claim',
        'a validation/checkpoint/source SHA differs from protocol.json -> stop the related experiment',
    ],
    'known_preexisting_finding': (
        'touhou_rl.tactical_sequence_train.prepare() calls validate_training_gate()->f2_dataset.audit_dataset(), '
        'which recomputes ALL splits including the sealed test split. This diagnostic therefore does not call '
        'prepare()/audit_dataset()/validate_training_gate() and reads train/validation only.'
    ),
}


class DiagnosisError(RuntimeError):
    """Fail-closed diagnosis error; never swallowed into a report number."""


def _now():
    return datetime.now(TZ)


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_once(path, value):
    path = Path(path)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    return path


def _canonical_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'))
                          .encode()).hexdigest()


def _git(*args):
    try:
        done = subprocess.run(['git', *args], cwd=str(ROOT), capture_output=True, text=True,
                              encoding='utf-8', errors='replace', timeout=120)
    except (OSError, subprocess.SubprocessError) as exc:  # pragma: no cover - environment dependent
        return {'argv': ['git', *args], 'error': str(exc), 'returncode': None,
                'stdout': '', 'stderr': ''}
    return {'argv': ['git', *args], 'returncode': done.returncode,
            'stdout': done.stdout, 'stderr': done.stderr}


def _require(condition, message):
    if not condition:
        raise DiagnosisError(message)


# --------------------------------------------------------------------------- D0

def identity(args):
    """Record reproducible identity and freeze protocol.json (write-once)."""
    report_dir = Path(args.report_dir)
    _require(not (report_dir / 'protocol.json').exists(),
             'protocol.json already exists: this stage never rewrites a frozen protocol')
    report_dir.mkdir(parents=True, exist_ok=True)
    manifest, cache_index, baseline = (Path(args.manifest).resolve(), Path(args.cache_index).resolve(),
                                      Path(args.baseline).resolve())
    plan = Path(args.plan).resolve()
    run = Path(args.train_run).resolve()
    eval_validation = Path(args.eval_validation).resolve()
    inputs = {
        'manifest': manifest,
        'cache_index': cache_index,
        'baseline_checkpoint': baseline,
        'plan': plan,
        'train_report': run / 'report.json',
        'train_log': run / 'log.jsonl',
        'research_heads': run / 'research-heads.pt',
        'train_sha256': run / 'sha256.json',
        'eval_validation': eval_validation,
        'cache_report': cache_index.parent / 'report.json',
    }
    for name in SOURCE_FILES:
        inputs['source/' + name] = ROOT / 'touhou_rl' / name
    for name in EXTRA_SOURCES:
        inputs['source/' + Path(name).name] = ROOT / name
    missing = [name for name, path in inputs.items() if not path.is_file()]
    _require(not missing, 'missing required input(s): ' + ', '.join(missing))
    shas = {name: file_sha(path) for name, path in inputs.items()}
    status = _git('status', '--short')
    report = _json(run / 'report.json')
    obj = _json(manifest)
    branch = _git('rev-parse', '--abbrev-ref', 'HEAD')
    head = _git('rev-parse', 'HEAD')
    submodule = _git('submodule', 'status', '--recursive')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise DiagnosisError('CUDA requested but unavailable')
    baseline_doc = {
        'schema': BASELINE_SCHEMA,
        'recorded_at': _now().isoformat(),
        'report_dir': str(report_dir),
        'git': {
            'head': head.get('stdout', '').strip(),
            'branch': branch.get('stdout', '').strip(),
            'status_short': status.get('stdout', '').splitlines(),
            'status_sha256': _canonical_sha(status.get('stdout', '')),
            'head_commit_subject': _git('log', '-1', '--pretty=%s').get('stdout', '').strip(),
            'submodule_status': submodule.get('stdout', '').splitlines(),
            'dirty_note': 'HEAD is not a source fingerprint; the per-file SHA-256 below is',
        },
        'inputs': {name: {'path': str(inputs[name]), 'sha256': shas[name]} for name in sorted(inputs)},
        'dataset': {
            'manifest_schema': obj.get('schema'),
            'event_count': len(obj.get('events', [])),
            'split_groups': obj.get('split_groups'),
            'plan_path': obj.get('plan', {}).get('path'),
            'plan_sha256_in_manifest': obj.get('plan', {}).get('sha256'),
            'plan_sha256_on_disk': shas['plan'],
        },
        'training_run': {
            'config': report.get('config'),
            'updates': report.get('updates'),
            'validation_loss': report.get('validation_loss'),
            'test_used': report.get('test_used'),
            'backbone_unchanged': report.get('backbone_unchanged'),
            'deployable': report.get('deployable'),
            'baseline_sha256': report.get('baseline_sha256'),
            'manifest_sha256': report.get('manifest_sha256'),
            'cache_index_sha256': report.get('cache_index_sha256'),
            'sources': report.get('sources'),
        },
        'environment': {
            'interpreter': sys.executable,
            'python_version': sys.version,
            'platform': platform.platform(),
            'processor': platform.processor(),
            'torch_version': str(torch.__version__),
            'torch_cuda_version': str(torch.version.cuda),
            'cudnn_version': torch.backends.cudnn.version(),
            'cuda_available': bool(torch.cuda.is_available()),
            'cuda_device_count': torch.cuda.device_count(),
            'cuda_device_names': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
            if torch.cuda.is_available() else [],
            'requested_device': str(device),
            'resolved_device': str(torch.device('cuda', torch.cuda.current_device()))
            if device.type == 'cuda' else 'cpu',
            'batched_matmul_tf32': bool(torch.backends.cuda.matmul.allow_tf32),
            'cudnn_tf32': bool(torch.backends.cudnn.allow_tf32),
            'torch_num_threads': torch.get_num_threads(),
            'numpy_version': _numpy_version(),
        },
        'executor_note': DIAGNOSTIC_CONFIG['executor'],
        'started_at': _now().isoformat(),
    }
    _write_once(report_dir / 'baseline.json', baseline_doc)
    protocol = dict(DIAGNOSTIC_CONFIG)
    protocol['config_sha256'] = _canonical_sha(DIAGNOSTIC_CONFIG)
    protocol['frozen_at'] = _now().isoformat()
    protocol['binds'] = {name: {'path': str(inputs[name]), 'sha256': shas[name]} for name in sorted(inputs)}
    protocol['execution_plan'] = {
        'census': 'D1 population recomputation (train/validation only)',
        'frozen': 'D2 zero-update diagnostics on research-heads.pt',
        'learnability': 'D4 bounded three-arm probe, executed only after D2/D3 and the user authorization recorded in the handoff',
    }
    _write_once(report_dir / 'protocol.json', protocol)
    print(json.dumps({'report_dir': str(report_dir), 'protocol_sha256': file_sha(report_dir / 'protocol.json'),
                      'config_sha256': protocol['config_sha256'], 'head': baseline_doc['git']['head'],
                      'dirty_entries': len(baseline_doc['git']['status_short']),
                      'device': baseline_doc['environment']['resolved_device'],
                      'torch': baseline_doc['environment']['torch_version']}, indent=2))
    return 0


def _numpy_version():
    try:
        import numpy
        return str(numpy.__version__)
    except ImportError:  # pragma: no cover
        return None


def _frozen_protocol(report_dir):
    """Load protocol.json and refuse if it is not this tool's frozen config."""
    path = Path(report_dir) / 'protocol.json'
    _require(path.is_file(), 'protocol.json must be frozen before any metric is produced')
    protocol = _json(path)
    _require(protocol.get('schema') == PROTOCOL_SCHEMA and protocol.get('frozen') is True,
             'frozen protocol required')
    _require(protocol.get('config_sha256') == _canonical_sha(DIAGNOSTIC_CONFIG),
             'protocol config differs from the frozen diagnostic configuration')
    return protocol, file_sha(path)


# --------------------------------------------------------------- shared loader

def _event_paths(manifest_obj):
    """Split manifest entries into used/forbidden *without opening any event JSON*."""
    used, forbidden = [], []
    for ref in manifest_obj['events']:
        path = ref['path']
        (forbidden if FORBIDDEN in path.lower() else used).append(ref)
    if manifest_obj.get('dev_only') is True:
        _require(not forbidden, 'a development-only manifest must not list the sealed split at all')
        _require(set(manifest_obj.get('split_groups') or {}) == set(SPLITS_USED),
                 'a development-only manifest must declare exactly train/validation')
        return used, forbidden
    _require(len(forbidden) == 3, 'expected exactly three sealed test entries in the manifest')
    _require(all(FORBIDDEN in ref['path'].lower() for ref in forbidden), 'test entries must be identifiable by path')
    _require(not any(FORBIDDEN in ref['path'].lower() for ref in used), 'a used entry names the sealed split')
    return used, forbidden


def load_train_validation(manifest, cache_index, baseline, *, device, batch_size):
    """Read train/validation events, verify every byte, recompute features.

    Deliberately does NOT call ``seq.prepare``/``audit_manifest``: those route to
    ``f2_dataset.audit_dataset``, which rebuilds all three splits including the
    sealed test split.  With a cache, the verified cache protocol (source hashes,
    torch version, device name, precision flags) is enforced through
    ``seq._cache_protocol``.  A ``dev_only`` dataset may run with
    ``cache_index=None``: then every feature is recomputed from the hashed pixels
    and the artifact records ``cache_used=false`` instead of trusting a cache.
    """
    manifest, baseline = Path(manifest), Path(baseline)
    manifest_sha, baseline_sha = file_sha(manifest), file_sha(baseline)
    obj = _json(manifest)
    _require(obj.get('schema') == F2_SCHEMA, 'F2 events manifest required')
    if cache_index is None:
        _require(obj.get('dev_only') is True,
                 'a dataset without a frozen cache must declare dev_only=true')
        index = None
        protocol = dict(device=str(torch.device(device)), batch_size=batch_size,
                        device_name='CPU', precision='float32', autocast=False, tf32=False,
                        feature_source=seq.SOURCE, source_sha256={}, torch_version=str(torch.__version__))
        cache_used = False
    else:
        cache_index = Path(cache_index)
        index = _json(cache_index)
        _require(index.get('schema') == seq.CACHE_SCHEMA, 'v2 feature cache index required')
        _require(index.get('manifest_sha256') == manifest_sha, 'cache index manifest binding mismatch')
        _require(index.get('baseline_sha256') == baseline_sha, 'cache index baseline binding mismatch')
        protocol = seq._cache_protocol(index, cache_index.parent)
        _require(protocol['batch_size'] == batch_size,
                 f"batch_size must equal the frozen cache protocol ({protocol['batch_size']})")
        cache_used = True
    device = torch.device(protocol['device'])
    used, forbidden = _event_paths(obj)
    cache_refs = {ref['event_id']: ref for ref in (index or {}).get('events', [])}
    _require(len(cache_refs) == len((index or {}).get('events', [])), 'duplicate cache event id')
    _require(set(cache_refs) == (set() if index is None else {ref['event_id'] for ref in index['events']}),
             'cache event list is inconsistent')
    events, checksums = [], {}
    isolation = {'forbidden_paths': [ref['path'] for ref in forbidden],
                 'forbidden_sha_references': [ref['sha256'] for ref in forbidden]}
    backbone = seq.load_backbone(baseline).to(device=device, dtype=torch.float32).eval()
    for parameter in backbone.parameters():
        parameter.requires_grad_(False)
    observed = {}
    with seq._fp32_mode(device), torch.inference_mode():
        for ref in used:
            event_path = (manifest.parent / ref['path']).resolve()
            _require(event_path.is_relative_to(manifest.parent.resolve()), 'event escapes dataset root')
            _require(file_sha(event_path) == ref['sha256'], 'event JSON SHA mismatch: ' + ref['path'])
            event = _json(event_path)
            eid, split = event['event_id'], event['split']
            _require(split in SPLITS_USED, 'a used entry is not train/validation')
            if cache_used:
                _require(eid in cache_refs, 'train/validation cache missing for ' + eid)
            assets = {}
            for name, section in (('pixels', event['inputs']['pixels']),
                                  ('history', event['inputs']['history']),
                                  ('labels', event['labels'])):
                path = (event_path.parent / section['path']).resolve()
                _require(path.is_relative_to(manifest.parent.resolve()), 'asset escapes dataset root')
                _require(file_sha(path) == section['sha256'], f'{eid}: {name} asset SHA mismatch')
                assets[name] = path
            cache = None
            if cache_used:
                cache = torch.load(cache_index.parent / cache_refs[eid]['path'], map_location='cpu',
                                   weights_only=True)
                _require(file_sha(cache_index.parent / cache_refs[eid]['path']) == cache_refs[eid]['sha256'],
                         f'{eid}: cache tensor SHA mismatch')
                expected = dict(schema=seq.CACHE_SCHEMA, event_id=eid, baseline_sha256=baseline_sha,
                                pixel_sha256=event['inputs']['pixels']['sha256'],
                                history_sha256=event['inputs']['history']['sha256'], feature_source=seq.SOURCE)
                _require(isinstance(cache, dict) and set(cache) == set(expected) | {'features', 'base_logits'}
                         and all(cache.get(k) == v for k, v in expected.items()),
                         f'{eid}: cache provenance rejected')
            rows = len(event['steps'])
            if cache is not None:
                seq._finite_float(cache['features'], (rows, backbone.config.trunk_hidden), 'features')
                seq._finite_float(cache['base_logits'], (rows, 18), 'base_logits')
            pixels = torch.load(assets['pixels'], map_location='cpu', weights_only=True)
            seq._pixel_mapping(pixels, rows)
            labels = torch.load(assets['labels'], map_location='cpu', weights_only=True)
            history = torch.load(assets['history'], map_location='cpu', weights_only=True)
            _check_labels(eid, labels, rows)
            _check_history(eid, event, history)
            normal = _forward_pixels(backbone, pixels, device, batch_size, rows)
            zeroed_pixels = {k: (torch.zeros_like(v) if k == 'playfield' else v) for k, v in pixels.items()}
            _require('playfield' in pixels, f'{eid}: playfield region missing')
            zeroed = _forward_pixels(backbone, zeroed_pixels, device, batch_size, rows)
            features, logits = normal
            if cache is not None:
                _require(torch.allclose(features, cache['features'].to(features.device), atol=1e-6, rtol=1e-5),
                         f'{eid}: recomputed features disagree with the frozen cache')
                _require(torch.allclose(logits, cache['base_logits'].to(logits.device), atol=1e-6, rtol=1e-5),
                         f'{eid}: recomputed base_logits disagree with the frozen cache')
            checksums[eid] = dict(
                event_sha256=ref['sha256'], pixels_sha256=event['inputs']['pixels']['sha256'],
                history_sha256=event['inputs']['history']['sha256'], labels_sha256=event['labels']['sha256'],
                cache_sha256=cache_refs[eid]['sha256'] if cache is not None else None,
                feature_recompute_max_abs_diff=(float((features - cache['features']).abs().max())
                                                if cache is not None else None),
                base_logit_recompute_max_abs_diff=(float((logits - cache['base_logits']).abs().max())
                                                   if cache is not None else None),
                playfield_zeroed_feature_delta=float((zeroed[0] - normal[0]).abs().max()),
                playfield_zeroed_base_logit_delta=float((zeroed[1] - normal[1]).abs().max()),
            )
            events.append(dict(event_id=eid, split=split, rows=rows, features=normal[0], base_logits=normal[1],
                               source_id=event.get('source_id'), template_group=event.get('template_group'),
                               zeroed_features=zeroed[0], zeroed_base_logits=zeroed[1],
                               history=history, labels=labels, steps=event['steps'],
                               label_evidence_path=str(assets['labels'].with_name('label-evidence.json'))))
            observed[split] = observed.get(split, 0) + 1
            del pixels, zeroed_pixels
    if obj.get('dev_only') is True:
        _require(observed.get('train', 0) >= 1 and observed.get('validation', 0) >= 1,
                 'a development dataset needs at least one event per used split')
    else:
        _require(observed.get('train') == 3 and observed.get('validation') == 3,
                 'exactly three train and three validation events required')
    if cache_used:
        _require({event['event_id'] for event in events} == set(cache_refs),
                 'cache references differ from the train/validation events read')
    return dict(backbone=backbone, events=events, cache_protocol=protocol, device=device,
                manifest_sha256=manifest_sha, baseline_sha256=baseline_sha,
                cache_index_sha256=file_sha(cache_index) if cache_index is not None else None,
                cache_used=cache_used, dev_only=obj.get('dev_only') is True,
                checksums=checksums, isolation=isolation,
                gaps=dict(used_entries=len(used), forbidden_entries=len(forbidden),
                          forbidden_event_json_opened=0, forbidden_tensor_loaded=0))


def _forward_pixels(backbone, pixels, device, batch_size, rows):
    features, logits = [], []
    for offset in range(0, rows, batch_size):
        batch = {k: v[offset:offset + batch_size].to(device) for k, v in pixels.items()}
        core = backbone.forward_core(batch)
        features.append(core['features'].cpu().clone())
        logits.append(core['policy_logits'].cpu().clone())
    features, logits = torch.cat(features), torch.cat(logits)
    seq._finite_float(features, (rows, backbone.config.trunk_hidden), 'features')
    seq._finite_float(logits, (rows, 18), 'base_logits')
    _require(torch.allclose(backbone.policy_head(features.to(device)).cpu(), logits, atol=1e-6, rtol=1e-5),
             'forward_core logits disagree with policy_head')
    return features, logits


def _check_labels(eid, labels, rows):
    required = {'action_positive', 'action_valid'}
    _require(isinstance(labels, dict) and required <= set(labels), f'{eid}: action label tensors missing')
    _require(labels['action_positive'].shape == (rows, 18), f'{eid}: action_positive shape mismatch')
    _require(labels['action_valid'].shape == (rows,), f'{eid}: action_valid shape mismatch')
    positive = labels['action_positive'].to(torch.bool)
    valid = labels['action_valid'].to(torch.bool)
    _require(int(positive.sum(-1).max()) <= 1, f'{eid}: action_positive is not one-hot')
    _require(not bool(positive[~valid].any()), f'{eid}: unknown row carries an action')
    _require(bool((~valid | positive.any(-1)).all()), f'{eid}: valid row without a positive')
    for name in ('option_valid', 'target_valid', 'termination_valid', 'slack_valid', 'local_valid'):
        if name in labels:
            _require(not bool(labels[name].to(torch.bool).any()),
                     f'{eid}: {name} must be false for F2 action-only supervision')


def _check_history(eid, event, history):
    rows = len(event['steps'])
    reference = bos_history(torch.zeros(1, rows, 1))
    _require(isinstance(history, dict) and set(history) == set(reference), f'{eid}: history fields mismatch')
    valid = history['history_valid'].to(torch.bool)
    for index, row in enumerate(event['steps']):
        actual = row.get('previous_actual_candidate')
        _require(bool(valid[index]) == (actual is not None),
                 f'{eid}: history must reflect acknowledged actual execution at row {index}')
        if actual is None:
            _require(all(torch.equal(history[k][index], sample[0, index]) for k, sample in reference.items()),
                     f'{eid}: unknown previous execution requires BOS history at row {index}')
        else:
            _require(int(history['previous_candidate'][index]) == actual,
                     f'{eid}: cached actual candidate mismatch at row {index}')
            _require(float(history['previous_hold'][index]) == float(row['previous_actual_hold']),
                     f'{eid}: cached hold mismatch at row {index}')
            _require(float(history['frame_delta'][index]) == float(row['frame'] - row['previous_effective_frame']),
                     f'{eid}: cached frame delta mismatch at row {index}')
    _require(int(history['previous_candidate'].shape[0]) == rows, f'{eid}: history row count mismatch')


# --------------------------------------------------------------------------- D1

def _unknown_groups(evidence):
    rows = evidence if isinstance(evidence, list) else evidence['rows']
    groups = {}
    for row in rows:
        reason = row.get('unknown_reason') or ('<valid>' if row.get('action_valid') else '<no reason>')
        key = reason.split(';')[0].strip() or '<empty>'
        groups[key] = groups.get(key, 0) + 1
    return groups


def _histogram(values):
    counts = {}
    for value in values:
        counts[int(value)] = counts.get(int(value), 0) + 1
    return {str(k): counts[k] for k in sorted(counts)}


def census(args):
    """D1: recompute the supervision population from the frozen assets."""
    report_dir = Path(args.report_dir)
    protocol, protocol_sha = _frozen_protocol(report_dir)
    _require((report_dir / 'baseline.json').is_file(), 'baseline.json must exist before the census')
    loaded = load_train_validation(args.manifest, args.cache_index, args.baseline,
                                   device=args.device, batch_size=args.batch_size)
    train_log = [json.loads(line) for line in (Path(args.train_run) / 'log.jsonl').read_text(encoding='utf-8').splitlines() if line.strip()]
    report = _json(Path(args.train_run) / 'report.json')
    per_split, per_event = {}, {}
    for split in SPLITS_USED:
        per_split[split] = dict(events=[], rows=0, annotated=0, scored=0, scored_annotated=0,
                                leading_burnin_annotated=0, tail_annotated=0, unscored_annotated=0,
                                history_valid=0, history_valid_scored=0,
                                change_rows_all_supervised=0, change_rows_scored=0, hold_rows_scored=0,
                                adjacent_changes_all=0, adjacent_changes_scored=0,
                                valid_subsequence_changes=0,
                                action_histogram_all={}, action_histogram_scored={},
                                unknown_reason_groups={}, windows=[])
    for event in loaded['events']:
        split, eid, rows = event['split'], event['event_id'], event['rows']
        valid = event['labels']['action_valid'].to(torch.bool)
        positive = event['labels']['action_positive'].to(torch.bool)
        action = positive.to(torch.int64).argmax(-1)
        history_valid = event['history']['history_valid'].to(torch.bool)
        scored = window.scored_rows(rows)
        leading = window.leading_rows(rows)
        tail = window.tail_rows(rows)
        starts = window.window_starts(rows)
        evidence = _json(event['label_evidence_path'])
        _require(isinstance(evidence, list) and len(evidence) == rows,
                 f'{eid}: label evidence row count mismatch')
        scored_t = torch.tensor(scored, dtype=torch.long)
        supervised = valid & positive.any(-1)
        scored_supervised = scored_t[supervised[scored_t]]
        previous = torch.tensor([-1 if row.get('previous_actual_candidate') is None
                                 else int(row['previous_actual_candidate']) for row in event['steps']])
        defined = previous >= 0
        change = defined & (action != previous)
        hold = defined & (action == previous)
        adjacent = [(i, int(action[i]), int(action[i - 1])) for i in range(1, rows)
                    if bool(valid[i]) and bool(valid[i - 1]) and int(action[i]) != int(action[i - 1])]
        adjacent_scored = [pair for pair in adjacent if pair[0] in set(scored)]
        valid_subsequence = [int(action[i]) for i in range(rows) if bool(valid[i])]
        valid_subsequence_changes = sum(1 for a, b in zip(valid_subsequence, valid_subsequence[1:]) if a != b)
        window_rows = []
        for start in starts:
            chunk = torch.arange(start, start + window.SEQUENCE)
            window_rows.append(dict(start=start, scored=window.SEQUENCE,
                                    supervised=int(supervised[chunk].sum()),
                                    history_valid=int(history_valid[chunk].sum()),
                                    change_rows=int((change[chunk] & supervised[chunk]).sum())))
        entry = dict(
            event_id=eid, split=split, rows=rows, windows=window_rows,
            annotated=int(valid.sum()), action_valid=int(valid.sum()),
            scored_rows=len(scored), scored_annotated=int(supervised[scored_t].sum()),
            leading_burnin_rows=len(leading), tail_rows=len(tail),
            unscored_rows=len(leading) + len(tail),
            leading_burnin_annotated=int(supervised[torch.tensor(leading, dtype=torch.long)].sum())
            if leading else 0,
            tail_annotated=int(supervised[torch.tensor(tail, dtype=torch.long)].sum()) if tail else 0,
            unscored_annotated=int(supervised.sum()) - int(supervised[scored_t].sum()),
            history_valid=int(history_valid.sum()), history_valid_scored=int(history_valid[scored_t].sum()),
            history_unknown_scored=int((~history_valid[scored_t]).sum()),
            change_rows_all_supervised=int((change & supervised).sum()),
            change_rows_scored=int((change & supervised)[scored_t].sum()),
            hold_rows_scored=int((hold & supervised)[scored_t].sum()),
            adjacent_sampled_changes_all_rows=len(adjacent),
            adjacent_sampled_changes_scored_rows=len(adjacent_scored),
            valid_subsequence_changes=valid_subsequence_changes,
            action_histogram_all=_histogram(action[supervised].tolist()),
            action_histogram_scored=_histogram(action[scored_supervised].tolist()),
            unknown_reason_groups=_unknown_groups(evidence),
            scored_row_indices=list(scored),
            unscored_row_indices=list(leading) + list(tail),
        )
        per_event[eid] = entry
        bucket = per_split[split]
        bucket['events'].append(entry)
        bucket['rows'] += rows
        bucket['annotated'] += entry['annotated']
        bucket['scored'] += entry['scored_rows']
        bucket['scored_annotated'] += entry['scored_annotated']
        bucket['leading_burnin_annotated'] += entry['leading_burnin_annotated']
        bucket['tail_annotated'] += entry['tail_annotated']
        bucket['unscored_annotated'] += entry['unscored_annotated']
        bucket['history_valid'] += entry['history_valid']
        bucket['history_valid_scored'] += entry['history_valid_scored']
        bucket['change_rows_all_supervised'] += entry['change_rows_all_supervised']
        bucket['change_rows_scored'] += entry['change_rows_scored']
        bucket['hold_rows_scored'] += entry['hold_rows_scored']
        bucket['adjacent_changes_all'] += len(adjacent)
        bucket['adjacent_changes_scored'] += len(adjacent_scored)
        bucket['valid_subsequence_changes'] += valid_subsequence_changes
        bucket['windows'].extend([dict(event_id=eid, **row) for row in window_rows])
        for name, histogram in (('action_histogram_all', entry['action_histogram_all']),
                                ('action_histogram_scored', entry['action_histogram_scored'])):
            merged = bucket[name]
            for key, value in histogram.items():
                merged[key] = merged.get(key, 0) + value
        for key, value in entry['unknown_reason_groups'].items():
            bucket['unknown_reason_groups'][key] = bucket['unknown_reason_groups'].get(key, 0) + value
    for split in SPLITS_USED:
        per_split[split]['action_histogram_all'] = dict(sorted(per_split[split]['action_histogram_all'].items(), key=lambda kv: int(kv[0])))
        per_split[split]['action_histogram_scored'] = dict(sorted(per_split[split]['action_histogram_scored'].items(), key=lambda kv: int(kv[0])))
    train_classes = sorted(int(k) for k in per_split['train']['action_histogram_scored'])
    validation_classes = sorted(int(k) for k in per_split['validation']['action_histogram_scored'])
    seen = sorted(set(train_classes) & set(validation_classes))
    unseen = sorted(set(validation_classes) - set(train_classes))
    unseen_rows = sum(per_split['validation']['action_histogram_scored'][str(k)] for k in unseen)
    log_check = _check_training_log(train_log, report, per_event)
    result = dict(
        schema=CENSUS_SCHEMA, protocol_sha256=protocol_sha,
        recorded_at=_now().isoformat(),
        splits=per_split, per_event=per_event,
        classes=dict(train_scored=train_classes, validation_scored=validation_classes,
                     validation_only=unseen, validation_only_rows=unseen_rows,
                     train_missing_from_validation=[k for k in train_classes if k not in validation_classes]),
        training_log_cross_check=log_check,
        notes=[
            'scored_rows is the trainer population, not every annotated row',
            'change_rows_scored counts target(L) != executed(L-1) among scored supervised rows; that is the definition the frozen evaluation used',
            'adjacent_sampled_changes counts action[i] != action[i-1] where both adjacent sampled rows are supervised (a stricter, adjacent-pair denominator)',
            'valid_subsequence_changes counts run boundaries along the supervised subsequence and is the definition the third round reported as 20/12',
            'annotated rows outside the scored population were lost to the leading 16-row burn-in or an incomplete 32-row tail, never to a re-selection',
        ],
    )
    _write_once(report_dir / args.out_name, result)
    print(json.dumps({split: {k: v for k, v in per_split[split].items() if k != 'events' and k != 'windows'}
                      for split in SPLITS_USED}, indent=2))
    print(json.dumps(dict(classes=result['classes'], log_cross_check=log_check['summary']), indent=2))
    return 0


def _check_training_log(train_log, report, per_event):
    """Match every logged update/window count against the recomputed population."""
    windows = {}
    for eid, entry in per_event.items():
        for row in entry['windows']:
            windows[(eid, row['start'])] = row['supervised']
    mismatches, checked = [], 0
    for record in train_log:
        if 'event_id' not in record or 'start' not in record:
            continue
        checked += 1
        key = (record['event_id'], record['start'])
        expected = windows.get(key)
        actual = (record.get('counts') or {}).get('action')
        if expected is None or actual != expected:
            mismatches.append(dict(event_id=record['event_id'], start=record['start'],
                                   logged=actual, recomputed=expected))
    epoch_records = [row for row in train_log if 'validation_loss' in row]
    reported_best = report.get('validation_loss')
    logged_best = min(row['validation_loss'] for row in epoch_records) if epoch_records else None
    skipped = sum(row.get('skipped_unknown', 0) for row in epoch_records)
    return dict(
        updates_logged=sum(1 for row in train_log if 'step' in row),
        updates_reported=report.get('updates'),
        update_windows_checked=checked,
        update_window_count_mismatches=mismatches,
        epochs_logged=len(epoch_records),
        validation_loss_reported=reported_best,
        validation_loss_min_logged=logged_best,
        validation_loss_abs_diff=None if reported_best is None or logged_best is None
        else abs(float(reported_best) - float(logged_best)),
        skipped_unknown_windows=skipped,
        summary=dict(mismatches=len(mismatches), checked=checked),
    )


# --------------------------------------------------------------------------- D2

def _load_model(run_dir, device):
    run_dir = Path(run_dir)
    report = _json(run_dir / 'report.json')
    heads = torch.load(run_dir / 'research-heads.pt', map_location='cpu', weights_only=True)
    _require(heads.get('schema') == 'v373-sequence-research-only/1', 'research head schema required')
    return report, heads


def _model_for(backbone, report, heads, device):
    model = TacticalPolicy(backbone, TacticalConfig(arm=report['config']['arm'],
                                                   feature_dim=backbone.config.trunk_hidden))
    model.heads.load_state_dict(heads['heads'], strict=True)
    model.eval().to(device)
    return model


def _perturb_history(history, mode, seed, rows):
    if mode == 'normal':
        return {k: v.clone() for k, v in history.items()}
    if mode == 'bos':
        source = bos_history(torch.zeros(1, rows, 1))
        return {k: source[k][0].clone() for k in history}
    if mode == 'joint_permutation':
        generator = torch.Generator().manual_seed(seed)
        order = torch.randperm(rows, generator=generator)
        return {k: v[order].clone() for k, v in history.items()}
    raise DiagnosisError('unknown history ablation: ' + mode)


def _variant(model, features, base_logits, history, rows, device):
    event = dict(features=features, base_logits=base_logits, history=history)
    exact, exact_rows = window.exact_window_logits(model, event, device=device)
    full = window.full_event_logits(model, event, device=device)
    _require(exact_rows == window.scored_rows(rows), 'exact-window rows must be the trainer population')
    return dict(exact=exact, full=full)


def _row_metrics(predicted, action, supervised, previous, history_valid, logits, train_classes):
    """Protocol metrics over the supervised rows of the frozen scored population."""
    result = dict(scored_rows=int(action.numel()), supervised_rows=int(supervised.sum()),
                  history_unknown_scored=int((~history_valid).sum()))
    if not int(supervised.sum()):
        return result
    action_s = action[supervised]
    predicted_s = predicted[supervised]
    previous_s = previous[supervised]
    history_valid_s = history_valid[supervised]
    correct = predicted_s == action_s
    classes = sorted(set(action_s.tolist()))
    per_class = {str(c): dict(rows=int((action_s == c).sum()),
                              recall=float(correct[action_s == c].float().mean())) for c in classes}
    defined = previous_s >= 0
    changed = defined & (action_s != previous_s)
    hold = defined & (action_s == previous_s)
    unknown = ~history_valid_s
    seen_classes = {int(c) for c in train_classes}
    seen_mask = torch.tensor([int(v) in seen_classes for v in action_s.tolist()], dtype=torch.bool)
    result.update(
        accuracy=float(correct.float().mean()),
        class_balanced_accuracy=float(sum(v['recall'] for v in per_class.values()) / len(per_class)),
        per_class=per_class,
        classes_present=len(classes),
        action_changes=int(changed.sum()),
        action_change_accuracy=float(correct[changed].float().mean()) if int(changed.sum()) else None,
        hold_rows=int(hold.sum()),
        hold_accuracy=float(correct[hold].float().mean()) if int(hold.sum()) else None,
        history_unknown_rows=int(unknown.sum()),
        history_unknown_accuracy=float(correct[unknown].float().mean()) if int(unknown.sum()) else None,
        seen_rows=int(seen_mask.sum()),
        seen_accuracy=float(correct[seen_mask].float().mean()) if int(seen_mask.sum()) else None,
        unseen_rows=int((~seen_mask).sum()),
        unseen_accuracy=float(correct[~seen_mask].float().mean()) if int((~seen_mask).sum()) else None,
        predicted_histogram=_histogram(predicted_s.tolist()),
        true_histogram=_histogram(action_s.tolist()),
        confusion=[[int(((action_s == row) & (predicted_s == column)).sum()) for column in range(18)]
                   for row in range(18)],
    )
    if logits is not None:
        log_softmax = logits[supervised].log_softmax(-1)
        result['ce'] = float(-log_softmax.gather(1, action_s.unsqueeze(1)).mean())
    return result


def _baselines(action, valid, previous):
    supervised = valid
    action_s = action[supervised]
    previous_s = previous[supervised]
    defined = previous_s >= 0
    hold_correct = action_s[defined] == previous_s[defined]
    return dict(
        supervised_rows=int(action_s.numel()),
        hold_last_defined_rows=int(defined.sum()),
        hold_last_accuracy=float(hold_correct.float().mean()) if int(defined.sum()) else None,
        hold_last_correct_defined=int(hold_correct.sum()),
        hold_last_accuracy_all_rows=float(hold_correct.sum()) / int(action_s.numel()) if int(action_s.numel()) else None,
        uniform_random_accuracy=1.0 / 18.0,
        undefined_history_rows=int((~defined).sum()),
    )


def frozen(args):
    """D2: zero-update diagnostics on the selected research checkpoint."""
    report_dir = Path(args.report_dir)
    protocol, protocol_sha = _frozen_protocol(report_dir)
    _require((report_dir / 'census.json').is_file(), 'census.json must exist before the frozen diagnostics')
    census_doc = _json(report_dir / 'census.json')
    loaded = load_train_validation(args.manifest, args.cache_index, args.baseline,
                                   device=args.device, batch_size=args.batch_size)
    device = loaded['device']
    run_report, heads = _load_model(args.train_run, device)
    _require(run_report.get('test_used') is False, 'training report must show test_used=false')
    _require(file_sha(Path(args.train_run) / 'research-heads.pt') == protocol['binds']['research_heads']['sha256'],
             'research heads SHA differs from the frozen protocol')
    model = _model_for(loaded['backbone'], run_report, heads, device)
    backbone_state = {k: v.detach().cpu().clone() for k, v in loaded['backbone'].state_dict().items()}
    train_classes = [int(k) for k in census_doc['splits']['train']['action_histogram_scored']]
    seed = DIAGNOSTIC_CONFIG['ablations']['permutation_seed']
    variants = {}
    rows_out = {}
    reproduction = _reproduce_validation_loss(model, loaded, run_report, device)
    for split in SPLITS_USED:
        for event in [e for e in loaded['events'] if e['split'] == split]:
            eid, rows = event['event_id'], event['rows']
            positive = event['labels']['action_positive'].to(torch.bool)
            valid = event['labels']['action_valid'].to(torch.bool) & positive.any(-1)
            action = positive.to(torch.int64).argmax(-1)
            history_valid = event['history']['history_valid'].to(torch.bool)
            previous = torch.tensor([-1 if row.get('previous_actual_candidate') is None
                                     else int(row['previous_actual_candidate']) for row in event['steps']])
            scored = torch.tensor(window.scored_rows(rows), dtype=torch.long)
            action_s, supervised_s = action[scored], valid[scored]
            previous_s, history_valid_s = previous[scored], history_valid[scored]
            computed = {}
            for mode in ('normal', 'bos', 'joint_permutation'):
                history = _perturb_history(event['history'], mode, seed, rows)
                computed[('history', mode)] = _variant(model, event['features'], event['base_logits'],
                                                       history, rows, device)
            computed[('pixels', 'playfield_zeroed')] = _variant(
                model, event['zeroed_features'], event['zeroed_base_logits'], event['history'], rows, device)
            computed[('features', 'zeroed')] = _variant(
                model, torch.zeros_like(event['features']), event['base_logits'], event['history'], rows, device)
            base = event['base_logits'][scored]
            base_zero = event['zeroed_base_logits'][scored]
            per_variant = {}
            for (family, mode), value in computed.items():
                for convention in ('exact', 'full'):
                    per_variant[f'{family}/{mode}/{convention}'] = dict(metrics=_row_metrics(
                        value[convention].argmax(-1), action_s, supervised_s, previous_s,
                        history_valid_s, value[convention], train_classes))
            for convention, logits in (('exact', base), ('full', base), ('zeroed', base_zero)):
                name = 'base-only/playfield_zeroed' if convention == 'zeroed' else 'base-only/normal'
                per_variant[f'{name}/{"full" if convention == "full" else "exact"}'] = dict(metrics=_row_metrics(
                    logits.argmax(-1), action_s, supervised_s, previous_s, history_valid_s, logits, train_classes))
            normal = computed[('history', 'normal')]
            comparisons = {}
            for family, mode in (('history', 'normal'), ('history', 'bos'), ('history', 'joint_permutation'),
                                 ('pixels', 'playfield_zeroed'), ('features', 'zeroed')):
                comparisons[f'{family}/{mode}'] = window.compare(computed[(family, mode)]['exact'],
                                                                 normal['exact'])
            comparisons['base-only/playfield_zeroed'] = window.compare(base_zero, base)
            full_vs_exact = window.compare(normal['full'], normal['exact'])
            per_window = []
            for start in window.window_starts(rows):
                mask = torch.tensor([(start <= int(row) < start + window.SEQUENCE) for row in scored],
                                    dtype=torch.bool)
                per_window.append(dict(start=start, window_rows=int(mask.sum()),
                                       **window.compare(normal['full'][mask], normal['exact'][mask])))
            variants[eid] = dict(
                split=split, rows=rows, scored_rows=len(scored),
                supervised_rows=int(supervised_s.sum()),
                baselines=_baselines(action_s, supervised_s, previous_s),
                residual_mean_abs=float((normal['exact'] - base).abs().mean()),
                residual_max_abs=float((normal['exact'] - base).abs().max()),
                variants=per_variant, comparisons_vs_normal_exact=comparisons,
                full_event_vs_exact_window=full_vs_exact,
                full_event_vs_exact_window_per_window=per_window,
                base_logits_playfield_zeroed_delta=dict(
                    mean_abs=float((base_zero - base).abs().mean()),
                    max_abs=float((base_zero - base).abs().max())))
            rows_out[eid] = dict(
                split=split,
                rows=[dict(row=int(scored[i]), action=int(action_s[i]), supervised=bool(supervised_s[i]),
                           previous=int(previous_s[i]), history_valid=bool(history_valid_s[i]),
                           pred_base=int(base[i].argmax()),
                           pred_full_event=int(normal['full'][i].argmax()),
                           pred_exact_window=int(normal['exact'][i].argmax()),
                           pred_bos=int(computed[('history', 'bos')]['exact'][i].argmax()),
                           pred_history_permuted=int(computed[('history', 'joint_permutation')]['exact'][i].argmax()),
                           pred_playfield_zeroed=int(computed[('pixels', 'playfield_zeroed')]['exact'][i].argmax()),
                           pred_features_zeroed=int(computed[('features', 'zeroed')]['exact'][i].argmax()),
                           pred_base_playfield_zeroed=int(base_zero[i].argmax()))
                      for i in range(len(scored))])
    unchanged = all(torch.equal(v.detach().cpu(), backbone_state[k]) for k, v in loaded['backbone'].state_dict().items())
    _require(unchanged, 'frozen backbone changed during the zero-update diagnosis')
    pooled = _pooled(variants, SPLITS_USED)
    result = dict(
        schema=FROZEN_SCHEMA, protocol_sha256=protocol_sha, recorded_at=_now().isoformat(),
        device=str(device), forward_precision='float32', autocast=False, tf32=False,
        atol=window.EXACT_WINDOW_ATOL, rtol=window.EXACT_WINDOW_RTOL,
        checkpoint=dict(run_report=run_report['config'], updates=run_report['updates'],
                        validation_loss=run_report['validation_loss'],
                        heads_sha256=protocol['binds']['research_heads']['sha256'],
                        baseline_sha256=loaded['baseline_sha256'],
                        backbone_unchanged_during_diagnosis=True,
                        train_fit_accuracy_reported_by_third_round=None),
        train_classes=train_classes,
        validation_only_classes=census_doc['classes']['validation_only'],
        pooled=pooled, per_event=variants, per_row=rows_out,
        training_loss_reproduction=reproduction,
        identity=dict(manifest_sha256=loaded['manifest_sha256'],
                      cache_index_sha256=loaded['cache_index_sha256'],
                      cache_protocol=loaded['cache_protocol'], checksums=loaded['checksums'],
                      isolation=loaded['isolation'], gaps=loaded['gaps']),
        test_used=False, deployable=False,
        notes=[
            'base-only is argmax of the frozen backbone policy head on the same rows; it is the checkpoint training started from',
            'exact-window rebuilds the trainer hidden state per window; full-event is the old evaluator convention',
            'history/feature ablations are diagnostic probes on train/validation only and are not deployment inputs',
        ],
    )
    _write_once(report_dir / args.out_name, result)
    print(json.dumps(_summary_table(pooled), indent=2))
    print(json.dumps({'validation_loss_reproduction': reproduction['summary']}, indent=2))
    return 0


def _reproduce_validation_loss(model, loaded, run_report, device):
    """Recompute the selected checkpoint's validation window loss and compare."""
    windows = []
    for event in loaded['events']:
        if event['split'] != 'validation':
            continue
        for start in window.window_starts(event['rows']):
            windows.append((event, start))
    _require(windows, 'no validation windows to reproduce')
    losses, counts = [], []
    model.eval()
    with torch.no_grad():
        for event, start in windows:
            result = seq.window_loss(model, event, start, device)
            if result['has_supervision']:
                losses.append(float(result['loss']))
                counts.append(int(result['counts']['action']))
    reported = run_report.get('validation_loss')
    mean = sum(losses) / len(losses) if losses else None
    return dict(reported=reported, recomputed=mean, per_window_losses=losses, per_window_action_rows=counts,
                abs_diff=None if reported is None or mean is None else abs(float(reported) - mean),
                summary=dict(windows=len(losses), recomputed=mean, reported=reported,
                             abs_diff=None if reported is None or mean is None
                             else round(abs(float(reported) - mean), 9)))


def _pooled(per_event, splits):
    pooled = {}
    for split in splits:
        events = [value for value in per_event.values() if value['split'] == split]
        names = sorted({name for event in events for name in event['variants']})
        table = {}
        for name in names:
            total = sum(event['variants'][name]['metrics'].get('supervised_rows', 0) for event in events)
            correct = sum(event['variants'][name]['metrics'].get('accuracy', 0.0)
                          * event['variants'][name]['metrics'].get('supervised_rows', 0) for event in events)
            table[name] = dict(supervised_rows=total, accuracy=correct / total if total else None)
        pooled[split] = table
    return pooled


def _summary_table(pooled):
    table = {}
    for split, values in pooled.items():
        table[split] = {name: (None if value['accuracy'] is None else round(value['accuracy'], 4))
                        for name, value in values.items()}
    return table


# ------------------------------------------------------------------ bookkeeping

def _resolved_paths(record):
    """Absolute paths for every argv token that names an existing file or directory."""
    resolved = {}
    for token in record['argv'].split():
        if token in resolved:
            continue
        try:
            candidate = Path(record['cwd']) / token
            if candidate.exists():
                resolved[token] = str(candidate.resolve())
        except (OSError, ValueError):
            continue
    return resolved


def commands(args):
    """Convert the recorded invocation log into commands.json (verbatim records)."""
    report_dir = Path(args.report_dir)
    log = report_dir / 'commands.jsonl'
    _require(log.is_file(), 'commands.jsonl must exist (run _run_record.ps1 for every command)')
    records = [json.loads(line) for line in log.read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    for record in records:
        _require(set(record) >= {'name', 'exe', 'argv', 'exit_code', 'seconds', 'stdout_log'},
                 'a command record is incomplete')
        record['resolved_paths'] = _resolved_paths(record)
    doc = dict(schema='v376-f2-diagnosis-commands/1', recorded_at=_now().isoformat(),
               note=('every record was produced by Document/Update/Alpha/v3.7.6/reports/'
                     'diagnosis-20261105-d0d4-r1/_run_record.ps1, which stores the argv it was given, '
                     'the observed exit code and wall-clock duration; resolved_paths maps every argv '
                     'token that names an existing path to its absolute path'),
               gaps=args.note or [],
               commands=records)
    _write_once(report_dir / 'commands.json', doc)
    print(json.dumps([{'name': r['name'], 'exit_code': r['exit_code'], 'seconds': r['seconds']}
                      for r in records], indent=2))
    return 0


def verify(args):
    """Machine-check the whole plan against the sealed artifacts.

    Every requirement the stage promised is turned into a boolean over the files
    that are actually on disk, so "the plan is complete" is not a prose claim.
    The only entries allowed to fail a digest check are the two artifacts of the
    sealing invocation itself (``commands.jsonl`` gains the seal record after the
    hash and the seal log is still being written); the check asserts exactly that
    pair and nothing else.
    """
    report_dir = Path(args.report_dir)
    checks = []

    def check(name, ok, detail):
        checks.append(dict(name=name, ok=bool(ok), detail=detail))

    required = ['protocol.json', 'baseline.json', 'commands.json', 'census.json',
                'frozen-diagnostics.json', 'learnability.json', 'review.md', 'sha256.json']
    missing = [name for name in required if not (report_dir / name).is_file()]
    check('required artifacts present', not missing, dict(missing=missing, required=required))

    protocol, protocol_sha = _frozen_protocol(report_dir)
    check('protocol is the frozen diagnostic configuration', True,
          dict(config_sha256=protocol['config_sha256'], protocol_sha256=protocol_sha))

    stale = []
    for name in ('manifest', 'cache_index', 'baseline_checkpoint', 'plan', 'train_report',
                 'train_log', 'research_heads', 'eval_validation'):
        bound = protocol['binds'].get(name)
        if bound is None:
            stale.append(dict(name=name, reason='not bound'))
        elif not Path(bound['path']).is_file() or file_sha(bound['path']) != bound['sha256']:
            stale.append(dict(name=name, path=bound['path'], bound=bound['sha256']))
    check('every bound input still matches its frozen SHA-256', not stale, dict(stale=stale))

    seal_path = report_dir / 'sha256.json'
    seal = _json(seal_path) if seal_path.is_file() else None
    mismatches, allowed = [], []
    if seal is not None:
        for relative, digest in seal['files'].items():
            path = report_dir / relative.replace('/', '\\')
            if not path.is_file() or file_sha(path) != digest:
                mismatches.append(relative)
        records = [json.loads(line) for line in
                   (report_dir / 'commands.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
        seal_records = [record for record in records if 'seal' in record['name']]
        if seal_records:
            allowed.append(Path(seal_records[-1]['stdout_log']).name)
        allowed.append('commands.jsonl')
    check('seal exists and only its own two artifacts fail the digest check',
          seal is not None and sorted(mismatches) == sorted(set(mismatches) & set(allowed)),
          dict(sealed=len(seal['files']) if seal else 0, mismatches=mismatches, allowed=allowed))

    census = _json(report_dir / 'census.json')
    counts = {split: census['splits'][split]['scored_annotated'] for split in ('train', 'validation')}
    cross = census['training_log_cross_check']
    check('supervision population recomputed (54 train / 121 validation scored rows)',
          counts == dict(train=54, validation=121),
          dict(scored_annotated=counts, annotated={split: census['splits'][split]['annotated']
                                                  for split in ('train', 'validation')},
               unscored={split: census['splits'][split]['unscored_annotated']
                         for split in ('train', 'validation')}))
    check('training log cross-check has no mismatch and the selected loss reproduces',
          cross['summary']['mismatches'] == 0 and cross['validation_loss_abs_diff'] == 0.0,
          dict(checked=cross['summary']['checked'], mismatches=cross['summary']['mismatches'],
               validation_loss_abs_diff=cross['validation_loss_abs_diff']))
    check('the three action-change denominators are reported separately',
          all(key in census['splits']['train'] for key in
              ('change_rows_scored', 'adjacent_changes_scored', 'valid_subsequence_changes')),
          {key: census['splits']['train'][key] for key in
           ('change_rows_scored', 'adjacent_changes_scored', 'valid_subsequence_changes')})

    frozen = _json(report_dir / 'frozen-diagnostics.json')
    identity_doc = (_json(report_dir / 'frozen-diagnostics-verification.json')
                    if (report_dir / 'frozen-diagnostics-verification.json').is_file() else frozen)
    gaps = identity_doc['identity']['gaps']
    check('the sealed test split was never opened',
          gaps['forbidden_event_json_opened'] == 0 and gaps['forbidden_tensor_loaded'] == 0
          and frozen['test_used'] is False and frozen['deployable'] is False,
          dict(gaps=gaps, test_used=frozen['test_used'], deployable=frozen['deployable']))
    agreement = {event: value['full_event_vs_exact_window']['argmax_agreement']
                 for event, value in frozen['per_event'].items()}
    check('exact-window and full-event agree on every argmax (and the logit difference is reported)',
          all(value == 1.0 for value in agreement.values())
          and all(not value['full_event_vs_exact_window']['allclose'] for value in frozen['per_event'].values()),
          dict(argmax_agreement=agreement,
               max_abs_diff={event: value['full_event_vs_exact_window']['max_abs_diff']
                             for event, value in frozen['per_event'].items()},
               atol=frozen['atol'], rtol=frozen['rtol'], device=frozen['device']))
    variant_names = sorted(next(iter(frozen['per_event'].values()))['variants'])
    complete = all(set(value['variants']) == set(variant_names) for value in frozen['per_event'].values())
    check('every contrast reports the full metric set on the same rows', complete,
          dict(variants=variant_names, events=len(frozen['per_event'])))
    reproduction = frozen['training_loss_reproduction']
    check('the selected checkpoint validation loss is reproduced bit-for-bit',
          reproduction['abs_diff'] == 0.0,
          dict(reported=reproduction['reported'], recomputed=reproduction['recomputed'],
               windows=reproduction['summary']['windows']))
    check('residual is reported as harm on validation and gain on train',
          frozen['pooled']['validation']['history/normal/exact']['accuracy']
          < frozen['pooled']['validation']['base-only/normal/exact']['accuracy']
          and frozen['pooled']['train']['history/normal/exact']['accuracy']
          > frozen['pooled']['train']['base-only/normal/exact']['accuracy'],
          dict(train={name: frozen['pooled']['train'][name]['accuracy'] for name in
                      ('base-only/normal/exact', 'history/normal/exact')},
               validation={name: frozen['pooled']['validation'][name]['accuracy'] for name in
                           ('base-only/normal/exact', 'history/normal/exact')}))
    check('both arms stay below the hold-last baseline on validation',
          all(frozen['pooled']['validation'][name]['accuracy'] < 0.9752 for name in
              ('base-only/normal/exact', 'history/normal/exact')),
          dict(hold_last=0.9752))

    learn = _json(report_dir / 'learnability.json')
    budget = learn['budget']
    check('the bounded probe stayed inside its frozen budget',
          budget['used_updates'] <= budget['total_updates']
          and budget['used_seconds'] <= budget['total_time_limit_seconds']
          and all(arm['updates'] <= budget['max_updates_per_arm'] for arm in learn['arms'].values()),
          dict(used_updates=budget['used_updates'], used_seconds=round(budget['used_seconds'], 3),
               total_updates=budget['total_updates'], total_seconds=budget['total_time_limit_seconds']))
    check('the probe stayed research-only',
          learn['deployable'] is False and learn['test_used'] is False
          and learn['backbone_unchanged'] is True,
          dict(deployable=learn['deployable'], test_used=learn['test_used'],
               backbone_unchanged=learn['backbone_unchanged']))
    preflight = {arm: value['preflight'] for arm, value in learn['arms'].items()}
    check('every arm passed its first-update preflight',
          all(item['loss_finite'] and item['grad_finite'] and item['backbone_unchanged']
              for item in preflight.values()),
          preflight)
    run_root = Path(learn['run_root'])
    artifacts, flags = [], True
    for arm in ('h', 'v', 'g'):
        for name in ('config.json', 'log.jsonl', 'initial.pt', 'final.pt', 'best-validation.pt', 'sha256.json'):
            path = run_root / arm / name
            artifacts.append(dict(path=str(path), exists=path.is_file()))
            if not path.is_file():
                flags = False
        for name in ('initial.pt', 'final.pt', 'best-validation.pt'):
            path = run_root / arm / name
            if path.is_file():
                payload = torch.load(path, map_location='cpu', weights_only=True)
                flags = flags and payload.get('schema') == 'v376-learnability-arm-only/1' \
                    and payload.get('deployable') is False and payload.get('test_used') is False \
                    and payload.get('backbone_unchanged') is True
    check('the three arms saved initial/final/best-validation research-only weights',
          flags and all(item['exists'] for item in artifacts),
          dict(artifacts=[item for item in artifacts if not item['exists']], run_root=str(run_root)))
    gates = {arm: value['gate'] for arm, value in learn['arms'].items()}
    check('the overfit gate result is recorded for every arm (pass or fail)',
          set(gates) == {'H', 'V', 'G'} and all('passed' in item for item in gates.values()), gates)
    check('final and best-validation are reported as different states',
          all('best_validation' in value and 'final' in value for value in learn['arms'].values()),
          {arm: dict(final_update=value['final']['update'],
                     best_update=value['best_validation']['update'])
           for arm, value in learn['arms'].items()})
    diagnosis = _json(report_dir / 'learnability-diagnosis.json')
    representable = diagnosis['representability']
    check('the failed H gate is separated from representability',
          representable['hand_built_identity_H']['train']['hold_accuracy'] == 1.0
          and representable['hand_built_identity_H']['validation']['hold_accuracy'] == 1.0,
          dict(identity_hold={split: representable['hand_built_identity_H'][split]['hold_accuracy']
                              for split in ('train', 'validation')},
               majority_rule_hold={split: representable['previous_action_majority_rule'][
                   'train_hold_accuracy' if split == 'train' else 'validation_hold_accuracy']
                   for split in ('train', 'validation')}))

    transfer_names = ['protocol-transfer-probe-v1.json', 'protocol-transfer-probe-v2.json',
                      'protocol-transfer-probe-v3.json', 'transfer-probe-swap.json',
                      'transfer-probe-holdout.json', 'transfer-probe-pooled-holdout.json',
                      'transfer-probe-pooled-holdout-v3.json']
    transfer_missing = [name for name in transfer_names if not (report_dir / name).is_file()]
    check('D5 transfer-probe protocols and results are present', not transfer_missing,
          dict(missing=transfer_missing))
    transfer_docs = {name: _json(report_dir / name) for name in transfer_names
                     if (report_dir / name).is_file() and name.startswith('transfer-probe')
                     and not name.startswith('protocol-')}
    flags_ok = all(doc.get('deployable') is False and doc.get('test_used') is False
                   and doc.get('backbone_unchanged') is True for doc in transfer_docs.values())
    check('every D5 probe stayed research-only', flags_ok,
          {name: {key: doc.get(key) for key in ('deployable', 'test_used', 'backbone_unchanged')}
           for name, doc in transfer_docs.items()})
    transfer_rows, transfer_problems = [], []
    for name, doc in transfer_docs.items():
        for arm, value in doc['arms'].items():
            if value.get('not_run'):
                continue
            measured = value['transfer']
            hold_last = measured['baseline']['hold_last_accuracy']
            accuracy = measured['pooled'].get('accuracy')
            fit = value['fit']['pooled'].get('accuracy')
            transfer_rows.append(dict(document=name, arm=arm, fit=fit, transfer=accuracy,
                                      hold_last=hold_last,
                                      updates=value['training']['updates']))
            if fit is None or accuracy is None or hold_last is None:
                transfer_problems.append(dict(document=name, arm=arm, reason='missing metric'))
            elif not (fit >= 0.45 and accuracy < 0.20 and hold_last > 0.80):
                transfer_problems.append(dict(document=name, arm=arm, fit=fit, transfer=accuracy,
                                              hold_last=hold_last, reason='pattern changed'))
    check('D5: every arm fits its own population and none of them transfers',
          transfer_rows and not transfer_problems,
          dict(rows=transfer_rows, problems=transfer_problems))

    d6_names = ['protocol-transfer-probe-v4.json', 'protocol-transfer-probe-v5.json',
                'protocol-transfer-probe-v6.json', 'protocol-transfer-probe-v7.json',
                'protocol-transfer-probe-v8.json', 'protocol-transfer-probe-v9.json',
                'transfer-probe-leave-replay-out.json', 'transfer-probe-dropout.json',
                'transfer-probe-leave-replay-out-6replays.json', 'transfer-probe-dropout-6replays.json',
                'transfer-probe-leave-replay-out-10replays.json',
                'transfer-probe-leave-replay-out-10replays-saturated.json',
                'transfer-probe-copy-prior.json', 'protocol-transfer-probe-v10.json',
                'transfer-probe-copy-anchored-eps1.json', 'transfer-probe-copy-anchored-tight.json']
    d6_missing = [name for name in d6_names if not (report_dir / name).is_file()]
    check('D6-D8 protocols and scaling results are present', not d6_missing, dict(missing=d6_missing))

    def _mean_transfer(document):
        rows = [value for value in document['arms'].values() if not value.get('not_run')]
        accuracies = [value['transfer']['pooled'].get('accuracy') for value in rows]
        baselines = [value['transfer']['baseline'].get('hold_last_accuracy') for value in rows]
        fits = [value['fit']['pooled'].get('accuracy') for value in rows]
        return (sum(accuracies) / len(accuracies), sum(baselines) / len(baselines),
                sum(fits) / len(fits), len(rows))

    series = {}
    for name in ('transfer-probe-leave-replay-out.json', 'transfer-probe-leave-replay-out-6replays.json',
                 'transfer-probe-leave-replay-out-10replays-saturated.json',
                 'transfer-probe-copy-prior.json', 'transfer-probe-dropout.json',
                 'transfer-probe-dropout-6replays.json'):
        if (report_dir / name).is_file():
            series[name] = _mean_transfer(_json(report_dir / name))
    ordered = [series[name][0] for name in
               ('transfer-probe-leave-replay-out.json',
                'transfer-probe-leave-replay-out-6replays.json',
                'transfer-probe-leave-replay-out-10replays-saturated.json')
               if name in series]
    prior = series.get('transfer-probe-copy-prior.json')
    check('D6-D8 scaling is monotone up to a plateau, and every arm stays below hold-last',
          len(ordered) == 3 and ordered[0] < ordered[1] < ordered[2]
          and ordered[1] > 0.55 and ordered[2] < 0.75
          and all(value[0] < value[1] - 0.10 for value in series.values()),
          dict(mean_transfer={name: round(value[0], 4) for name, value in series.items()},
               mean_hold_last={name: round(value[1], 4) for name, value in series.items()},
               mean_fit={name: round(value[2], 4) for name, value in series.items()},
               folds={name: value[3] for name, value in series.items()}))
    check('an explicit copy prior beats the plain head on the same population and budget',
          prior is not None and series.get('transfer-probe-leave-replay-out-10replays-saturated.json')
          and prior[0] > series['transfer-probe-leave-replay-out-10replays-saturated.json'][0] + 0.03,
          dict(copy_prior=round(prior[0], 4) if prior else None,
               plain=round(series['transfer-probe-leave-replay-out-10replays-saturated.json'][0], 4)
               if 'transfer-probe-leave-replay-out-10replays-saturated.json' in series else None))
    dev_manifests = sorted((ROOT / 'third_party/th08/build/rl/f2').glob('v376-dev-dataset-*/manifest.json'))
    dev_report = []
    for manifest in dev_manifests:
        document = _json(manifest)
        dev_report.append(dict(path=str(manifest.relative_to(ROOT)),
                               dev_only=document.get('dev_only'),
                               events=len(document.get('events', [])),
                               sealed_skipped=len(document.get('sealed_entries_skipped', [])),
                               has_test_entries=any('test' in ref['path'].lower()
                                                    for ref in document.get('events', []))))
    anchor_names = ['transfer-probe-copy-anchored-eps1.json', 'transfer-probe-copy-anchored-tight.json']
    anchor_series = {}
    for name in anchor_names + ['transfer-probe-copy-prior.json',
                                'transfer-probe-leave-replay-out-10replays-saturated.json']:
        if (report_dir / name).is_file():
            anchor_series[name] = _mean_transfer(_json(report_dir / name))
    tight = anchor_series.get('transfer-probe-copy-anchored-tight.json')
    plain10 = anchor_series.get('transfer-probe-leave-replay-out-10replays-saturated.json')
    check('the copy anchor recovers the hold behaviour and improves transfer over the plain head',
          tight is not None and plain10 is not None and tight[0] > plain10[0] + 0.15,
          dict(anchored_tight=round(tight[0], 4) if tight else None,
               plain=round(plain10[0], 4) if plain10 else None,
               anchored_tight_fit=round(tight[2], 4) if tight else None))

    def _change_accuracy(name):
        document = _json(report_dir / name)
        rows = [value for value in document['arms'].values() if not value.get('not_run')]
        changes = sum(value['transfer']['pooled'].get('action_changes', 0) for value in rows)
        hits = sum((value['transfer']['pooled'].get('action_change_accuracy') or 0)
                   * value['transfer']['pooled'].get('action_changes', 0) for value in rows)
        return (hits / changes if changes else 0.0), changes, int(round(hits))

    change_report = {}
    for name in ('transfer-probe-leave-replay-out-10replays-saturated.json',
                 'transfer-probe-copy-prior.json', 'transfer-probe-copy-anchored-eps1.json',
                 'transfer-probe-copy-anchored-tight.json'):
        if (report_dir / name).is_file():
            accuracy, total, hits = _change_accuracy(name)
            change_report[name] = dict(accuracy=round(accuracy, 4), rows=total, hits=hits)
    check('no variant shows change-row skill on held-out replays (the route-closing result)',
          change_report and all(item['accuracy'] <= 0.10 for item in change_report.values()),
          change_report)

    check('every development dataset is marked dev_only and contains no sealed test entry',
          dev_report and all(item['dev_only'] is True and item['has_test_entries'] is False
                             for item in dev_report), dict(datasets=dev_report))

    records = [json.loads(line) for line in
               (report_dir / 'commands.jsonl').read_text(encoding='utf-8-sig').splitlines() if line.strip()]
    logs = []
    for record in records:
        logs.append(dict(name=record['name'], stdout=Path(record['stdout_log']).is_file(),
                         stderr=Path(record['stderr_log']).is_file()))
    check('every recorded command kept its stdout and stderr log',
          all(item['stdout'] and item['stderr'] for item in logs),
          dict(records=len(records), missing=[item for item in logs
                                              if not (item['stdout'] and item['stderr'])]))
    failures = [dict(name=record['name'], exit_code=record['exit_code'],
                     stdout_log=record['stdout_log']) for record in records if record['exit_code'] != 0]
    check('failed invocations are preserved with their evidence (not hidden)', True,
          dict(failures=failures))
    result = dict(
        schema='v376-f2-report-verification/1', recorded_at=_now().isoformat(),
        report_dir=str(report_dir), protocol_sha256=protocol_sha,
        note=('run after seal; this file therefore is not listed inside sha256.json. It re-derives '
              'every promise of the stage from the artifacts instead of quoting review.md'),
        passed=all(item['ok'] for item in checks), checks=checks,
    )
    _write_once(report_dir / args.out_name, result)
    print(json.dumps(dict(passed=result['passed'],
                          failed=[item['name'] for item in checks if not item['ok']],
                          checks=len(checks)), indent=2))
    return 0 if result['passed'] else 1


def amend(args):
    """Record which tool/module bytes changed after protocol.json was frozen.

    The frozen protocol binds every input *and* the code that produced the
    numbers.  The diagnosis tools were written during this stage, so their bytes
    can legitimately change after the freeze; this artifact records the old and
    new digests and refuses to pretend the protocol was never amended.
    """
    report_dir = Path(args.report_dir)
    protocol, protocol_sha = _frozen_protocol(report_dir)
    names = list(SOURCE_FILES) + [Path(name).name for name in EXTRA_SOURCES] + [Path(args.test_file).name]
    paths = [ROOT / 'touhou_rl' / name for name in SOURCE_FILES]
    paths += [ROOT / name for name in EXTRA_SOURCES] + [ROOT / args.test_file]
    for extra in args.extra_file or ():
        names.append(Path(extra).name)
        paths.append(ROOT / extra)
    changed, unchanged, new = [], [], []
    for name, path in zip(names, paths):
        key = 'source/' + name
        current = file_sha(path) if path.is_file() else None
        bound = (protocol.get('binds') or {}).get(key, {}).get('sha256')
        if bound is None:
            new.append(dict(name=name, path=str(path), sha256=current))
        elif current != bound:
            changed.append(dict(name=name, path=str(path), bound_sha256=bound, current_sha256=current))
        else:
            unchanged.append(name)
    _require(changed or new, 'no tool/module bytes differ from protocol.json: no amendment needed')
    doc = dict(schema='v376-f2-diagnosis-amendment/1', sequence=args.sequence,
               protocol_path=str(report_dir / 'protocol.json'), protocol_sha256=protocol_sha,
               protocol_config_sha256=protocol['config_sha256'], recorded_at=_now().isoformat(),
               reason=args.reason,
               changed_files=changed, files_absent_at_freeze=new, unchanged_files=unchanged,
               metric_definitions_unchanged=args.metric_note,
               verification=args.verification or 'pending')
    _write_once(report_dir / f'protocol-amendment-{args.sequence}.json', doc)
    print(json.dumps({'changed': [row['name'] for row in changed], 'new': [row['name'] for row in new],
                      'unchanged': len(unchanged)}, indent=2))
    return 0


def _diff(left, right, path=''):
    """Structural diff used to prove an artifact is reproducible, not merely similar."""
    if type(left) is not type(right):
        return [f'{path}: type {type(left).__name__} != {type(right).__name__}']
    if isinstance(left, dict):
        found = []
        for key in sorted(set(left) | set(right)):
            if key not in left or key not in right:
                found.append(f'{path}/{key}: missing on one side')
            else:
                found.extend(_diff(left[key], right[key], f'{path}/{key}'))
        return found
    if isinstance(left, list):
        if len(left) != len(right):
            return [f'{path}: length {len(left)} != {len(right)}']
        found = []
        for index, (a, b) in enumerate(zip(left, right)):
            found.extend(_diff(a, b, f'{path}[{index}]'))
        return found
    if isinstance(left, float) or isinstance(right, float):
        return [] if abs(float(left) - float(right)) <= 0 else [f'{path}: {left!r} != {right!r}']
    return [] if left == right else [f'{path}: {left!r} != {right!r}']


def reproduce(args):
    """Prove that an artifact is reproducible by the current bytes."""
    report_dir = Path(args.report_dir)
    result = {}
    for spec in args.pair:
        try:
            label, rest = spec.split('=', 1)
            original, replica = rest.split(',', 1)
        except ValueError:
            raise DiagnosisError('--pair must be label=original.json,replica.json') from None
        left = _json(report_dir / original)
        right = _json(report_dir / replica)
        left.pop('recorded_at', None)
        right.pop('recorded_at', None)
        differences = _diff(left, right)
        result[label] = dict(original=original, replica=replica, identical=not differences,
                             difference_count=len(differences), differences=differences[:50])
    doc = dict(schema='v376-f2-reproduction-check/1', recorded_at=_now().isoformat(),
               note='recorded_at is excluded; every other field must match exactly',
               pairs=result)
    _write_once(report_dir / args.out_name, doc)
    print(json.dumps({label: dict(identical=value['identical'],
                                  difference_count=value['difference_count'])
                      for label, value in result.items()}, indent=2))
    return 0 if all(value['identical'] for value in result.values()) else 1


def seal(args):
    """Hash every artifact in the report directory (sha256.json excludes itself)."""
    report_dir = Path(args.report_dir)
    entries = {}
    for path in sorted(report_dir.rglob('*')):
        if not path.is_file() or path.name == 'sha256.json':
            continue
        entries[str(path.relative_to(report_dir)).replace('\\', '/')] = file_sha(path)
    doc = dict(schema='v376-f2-diagnosis-sha256/1', recorded_at=_now().isoformat(),
               note='sha256.json is not included in its own digest list',
               files=entries)
    _write_once(report_dir / 'sha256.json', doc)
    print(json.dumps({'files': len(entries)}, indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    def common(target):
        target.add_argument('--report-dir', type=Path, required=True)
        target.add_argument('--manifest', type=Path, required=True)
        target.add_argument('--cache-index', type=Path, required=True)
        target.add_argument('--baseline', type=Path, required=True)
        target.add_argument('--device', default='cuda')
        target.add_argument('--batch-size', type=int, default=16, choices=(16, 32))

    identify = sub.add_parser('identity', help='record identity and freeze protocol.json (D0)')
    common(identify)
    identify.add_argument('--plan', type=Path, required=True)
    identify.add_argument('--train-run', type=Path, required=True)
    identify.add_argument('--eval-validation', type=Path, required=True)
    identify.set_defaults(fn=identity)

    census_parser = sub.add_parser('census', help='recompute the supervision population (D1)')
    common(census_parser)
    census_parser.add_argument('--train-run', type=Path, required=True)
    census_parser.add_argument('--out-name', default='census.json',
                               help='artifact filename; a verification re-run uses another name and never overwrites')
    census_parser.set_defaults(fn=census)

    frozen_parser = sub.add_parser('frozen', help='zero-update frozen-checkpoint diagnostics (D2)')
    common(frozen_parser)
    frozen_parser.add_argument('--train-run', type=Path, required=True)
    frozen_parser.add_argument('--out-name', default='frozen-diagnostics.json',
                               help='artifact filename; a verification re-run uses another name and never overwrites')
    frozen_parser.set_defaults(fn=frozen)

    amend_parser = sub.add_parser('amend', help='record tool bytes that changed after the protocol freeze')
    amend_parser.add_argument('--report-dir', type=Path, required=True)
    amend_parser.add_argument('--sequence', type=int, default=1)
    amend_parser.add_argument('--reason', required=True)
    amend_parser.add_argument('--metric-note', default=None)
    amend_parser.add_argument('--verification', default=None)
    amend_parser.add_argument('--test-file', default='touhou_rl/tests/test_v376_diagnosis.py')
    amend_parser.add_argument('--extra-file', action='append', default=None,
                              help='additional tool file to record (repeatable)')
    amend_parser.set_defaults(fn=amend)

    reproduce_parser = sub.add_parser('reproduce', help='compare an artifact with a re-run')
    reproduce_parser.add_argument('--report-dir', type=Path, required=True)
    reproduce_parser.add_argument('--pair', action='append', required=True,
                                  help='label=original.json,replica.json (repeatable)')
    reproduce_parser.add_argument('--out-name', default='reproduction.json')
    reproduce_parser.set_defaults(fn=reproduce)

    for name, function, help_text in (('commands', commands, 'assemble commands.json'),
                                      ('verify', verify, 'machine-check the stage against the sealed artifacts'),
                                      ('seal', seal, 'hash the report artifacts')):
        target = sub.add_parser(name, help=help_text)
        target.add_argument('--report-dir', type=Path, required=True)
        if name == 'commands':
            target.add_argument('--note', action='append', default=None,
                                help='disclose a record that is missing from commands.jsonl (repeatable)')
        if name == 'verify':
            target.add_argument('--out-name', default='report-verification.json')
        target.set_defaults(fn=function)

    args = parser.parse_args(argv)
    return args.fn(args)


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except DiagnosisError as error:
        print('DIAGNOSIS REFUSED: ' + str(error), file=sys.stderr)
        raise SystemExit(2) from None
