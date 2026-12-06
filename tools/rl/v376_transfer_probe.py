#!/usr/bin/env python
"""D5 transfer probe: is the D4 failure the training *population* or the frozen *representation*?

The D4 probe showed that the N1 arm fits its 54 scored train rows completely and
collapses on validation, while the history-only arm cannot even reach the
overfit gate inside the frozen budget.  Two cheap explanations remain and D4
cannot separate them:

* the train population is **change-rich** (6 of 54 scored rows are real action
  changes, 11.1%) while validation is **hold-rich** (3 of 121, 2.5%).  A model
  that learns from the train windows therefore learns to move at the wrong rate;
* the frozen trunk simply does not carry the signal, in which case no amount of
  re-weighting the population would help.

This tool answers that with two probes that reuse only train/validation assets:

``swap``     fit on the frozen **validation** events (hold-rich) and transfer to
             the frozen **train** events (change-rich).  V and G are trained; H is
             excluded because its D4 gate result is a budget artifact, not a
             population statement.
``holdout``  leave-one-event-out inside the train replay: fit on two events,
             transfer to the third.  Three folds, 100 updates each, arm G only.

No new data, no new replay, no sealed test, no PPO, no unfrozen encoder.  The
budget and stop conditions are frozen in ``protocol-transfer-probe-v1.json``
before the first optimizer step, exactly like ``protocol.json`` for D0–D4.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import torch

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
for entry in (ROOT, TOOLS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import v376_diagnose as diag  # noqa: E402
import v376_learnability as probe  # noqa: E402
import touhou_rl.tactical_sequence_train as seq  # noqa: E402
from touhou_rl import tactical_window as window  # noqa: E402
from touhou_rl.tactical_policy import TacticalConfig, TacticalPolicy  # noqa: E402

PROTOCOL_SCHEMA = 'v376-f2-transfer-probe-protocol/1'
REPORT_SCHEMA = 'v376-f2-transfer-probe/1'
PROTOCOL_NAME = 'protocol-transfer-probe-v1.json'

TRANSFER_PROTOCOL_V1 = {
    'schema': PROTOCOL_SCHEMA,
    'frozen': True,
    'stage': 'D5 (follow-up to D4); authorised by the user instruction to continue the same route',
    'question': ('decide whether the D4 transfer failure is caused by the training population composition '
                 '(change-rich train, hold-rich validation) or by the frozen representation'),
    'scope': {
        'splits_used': ['train', 'validation'],
        'sealed_test': 'never loaded, never recomputed, never cached',
        'ppo': False, 'encoder_unfrozen': False, 'live_game': False,
        'default_weights_changed': False, 'new_directories_only': True,
    },
    'population': {
        'definition': 'touhou_rl.tactical_sequence_train.windows: 16 burn-in then non-overlapping 32-row scored chunks',
        'supervised_row': 'action_valid and action_positive.any(-1)',
        'hold_row': 'action == previous_actual_candidate',
        'change_row': 'action != previous_actual_candidate',
        'train_scored_supervised_rows': 54,
        'validation_scored_supervised_rows': 121,
        'train_change_share': 6 / 54,
        'validation_change_share': 3 / 121,
    },
    'modes': {
        'swap': dict(fit='validation events (3, hold-rich)', transfer='train events (3, change-rich)',
                     arms=['V', 'G'],
                     budgets=dict(max_updates_per_arm=300, total_updates=600,
                                  time_limit_seconds_per_arm=900, total_time_limit_seconds=1800)),
        'holdout': dict(fit='two of the three train events', transfer='the remaining train event',
                        arms=['G'], folds=3, updates_per_fold=100, total_updates=300,
                        time_limit_seconds_per_fold=600, total_time_limit_seconds=1800),
    },
    'training': {'seed': 7, 'learning_rate': 1e-3, 'optimizer': 'Adam', 'class_weighting': False,
                 'augmentation': False, 'lr_sweep': False, 'eval_every_updates': 25,
                 'precision': 'float32', 'autocast': False, 'tf32': False},
    'metrics': {'headline': 'transfer accuracy on the frozen scored population of the transfer split',
                'always_beside': ['hold-last accuracy on the same rows', 'hold-row accuracy',
                                  'change-row accuracy', 'CE', 'seen/unseen split'],
                'claims': 'no generalisation claim: validation is a development split and the two '
                          'populations are not independent of the same replay'},
    'stop_conditions': [
        'non-finite loss or gradient -> stop the arm, keep the evidence',
        'frozen backbone parameter change -> stop the arm, keep the evidence',
        'any sealed test asset read -> stop everything, keep the evidence',
        'a bound input SHA differs from protocol.json -> stop the related probe',
        'budget reached -> stop, never extend to improve a number',
    ],
}

TRANSFER_PROTOCOL_V2 = dict(TRANSFER_PROTOCOL_V1)
TRANSFER_PROTOCOL_V2['revision'] = 2
TRANSFER_PROTOCOL_V2['modes'] = dict(TRANSFER_PROTOCOL_V1['modes'])
TRANSFER_PROTOCOL_V2['modes']['pooled-holdout'] = dict(
    fit='the other five events of the train+validation pool (two replays)',
    transfer='the held-out train or validation event',
    arms=['G'], folds=6, updates_per_fold=100, total_updates=600,
    time_limit_seconds_per_fold=600, total_time_limit_seconds=1800)
TRANSFER_PROTOCOL_V2['why_v2'] = (
    'v1 measured 0/54 cross-replay transfer (swap) and 0/25 + 0/10 + 0/19 event-holdout transfer, '
    'i.e. the N1 head memorises its fit windows instead of learning to copy.  v2 adds one probe that '
    'keeps the same recipe and budget but fits on five events (both development replays) instead of two, '
    'to decide whether more windows would help before paying for new annotations.')

TRANSFER_PROTOCOL_V3 = dict(TRANSFER_PROTOCOL_V2)
TRANSFER_PROTOCOL_V3['revision'] = 3
TRANSFER_PROTOCOL_V3['modes'] = dict(TRANSFER_PROTOCOL_V2['modes'])
TRANSFER_PROTOCOL_V3['modes']['pooled-holdout'] = dict(
    TRANSFER_PROTOCOL_V2['modes']['pooled-holdout'])
TRANSFER_PROTOCOL_V3['modes']['pooled-holdout'].update(
    updates_per_fold=300, total_updates=1800, time_limit_seconds_per_fold=600,
    total_time_limit_seconds=2700)
TRANSFER_PROTOCOL_V3['why_v3'] = (
    'v2 fitted five events in 100 updates per fold and only reached 0.455-0.764 train accuracy, so its '
    'near-zero transfer is confounded by under-fitting.  v3 keeps the identical population, recipe and '
    'seed and only gives each fold 300 updates (1800 in total) so the fit population is close to '
    'saturated before transfer is measured.  No other parameter changes.')

TRANSFER_PROTOCOL_V4 = dict(TRANSFER_PROTOCOL_V3)
TRANSFER_PROTOCOL_V4['revision'] = 4
TRANSFER_PROTOCOL_V4['dataset'] = ('third_party/th08/build/rl/f2/v376-dev-dataset-20261106-d6: the six frozen '
                                   'train/validation events plus three events from one independent replay '
                                   '(th08_replay/Th8_ud0439.rpy, stage 2, exact). No sealed test entry exists '
                                   'in that manifest and none is read.')
TRANSFER_PROTOCOL_V4['modes'] = dict(TRANSFER_PROTOCOL_V3['modes'])
TRANSFER_PROTOCOL_V4['modes']['leave-replay-out'] = dict(
    fit='every event of the other two replays', transfer='every event of the held-out replay',
    arms=['G'], folds=3, updates_per_fold=400, total_updates=1200,
    time_limit_seconds_per_fold=600, total_time_limit_seconds=2700)
TRANSFER_PROTOCOL_V4['why_v4'] = (
    'v1-v3 used one replay per split, so every probe trained on at most two replays.  D6 captured one new '
    'independent replay and reviewed three new stage-2 windows (68/93, 56/96, 54/96 annotated).  v4 asks the '
    'only question that changed: with two independent replays as training data, does the N1 head transfer to '
    'a third, never-seen replay?  Recipe, seed, learning rate and masking are unchanged.')

TRANSFER_PROTOCOL_V5 = dict(TRANSFER_PROTOCOL_V4)
TRANSFER_PROTOCOL_V5['revision'] = 5
TRANSFER_PROTOCOL_V5['variants'] = {
    'plain': 'N1 exactly as in D4/D5/D6',
    'feature-dropout': ('N1 with elementwise dropout p=0.3 on the frozen trunk features before the GRU, '
                        'applied at train time only, inverted scaling, evaluated with dropout disabled. '
                        'No other change: same seed, learning rate, updates, masking and population.'),
}
TRANSFER_PROTOCOL_V5['why_v5'] = (
    'D6 raised cross-replay transfer from 8.2% to 15.4% by adding one independent replay, still far below '
    'the 84-100% hold-last baseline.  The remaining candidate is that the trunk features offer a memorisation '
    'shortcut the history one-hot cannot compete with.  v5 adds one pre-registered variant (feature dropout, '
    'the standard remedy) on the identical population and budget so the two can be compared directly.')

TRANSFER_PROTOCOL_V6 = dict(TRANSFER_PROTOCOL_V5)
TRANSFER_PROTOCOL_V6['revision'] = 6
TRANSFER_PROTOCOL_V6['dataset'] = (
    'third_party/th08/build/rl/f2/v376-dev-dataset-20261106-d6c: the six frozen r4 train/validation events '
    'plus three windows from each of four new independent replays (Th8_ud0439, Th8_ud2110, Th8_ud3936, '
    'Th8_ud0059; stage 2, exact). 18 events, 631 scored supervised rows, 48 real action changes, six '
    'replays. No sealed test entry exists in that manifest and none is read.')
TRANSFER_PROTOCOL_V6['modes'] = dict(TRANSFER_PROTOCOL_V5['modes'])
TRANSFER_PROTOCOL_V6['modes']['leave-replay-out'] = dict(
    TRANSFER_PROTOCOL_V5['modes']['leave-replay-out'])
TRANSFER_PROTOCOL_V6['modes']['leave-replay-out'].update(
    fit='every event of the other five replays', folds=6, updates_per_fold=400,
    total_updates=2400, total_time_limit_seconds=3600)
TRANSFER_PROTOCOL_V6['why_v6'] = (
    'D6 (two training replays) reached 15.4% transfer and D7 (same data plus feature dropout) 21.8%, '
    'against an 89-98% hold-last baseline.  v6 keeps the identical recipe and budget but gives every fold '
    'five independent training replays instead of two, so the scaling question becomes measurable instead '
    'of anecdotal: 2 -> 5 training replays at a fixed recipe.')

TRANSFER_PROTOCOL_V7 = dict(TRANSFER_PROTOCOL_V6)
TRANSFER_PROTOCOL_V7['revision'] = 7
TRANSFER_PROTOCOL_V7['dataset'] = (
    'third_party/th08/build/rl/f2/v376-dev-dataset-20261106-d6d: the six frozen r4 train/validation events '
    'plus three windows from each of eight new independent replays. 30 events, 986 scored supervised rows, '
    '92 real action changes, ten replays. No sealed test entry exists in that manifest and none is read.')
TRANSFER_PROTOCOL_V7['modes'] = dict(TRANSFER_PROTOCOL_V6['modes'])
TRANSFER_PROTOCOL_V7['modes']['leave-replay-out'] = dict(
    TRANSFER_PROTOCOL_V6['modes']['leave-replay-out'])
TRANSFER_PROTOCOL_V7['modes']['leave-replay-out'].update(
    fit='every event of the other nine replays', folds=10, updates_per_fold=400,
    total_updates=4000, total_time_limit_seconds=5400)
TRANSFER_PROTOCOL_V7['why_v7'] = (
    'v6 measured 58.9% mean transfer when each fold fitted five independent replays (15.4% at two).  v7 '
    'extends the same recipe and per-fold budget to nine training replays so the scaling curve has a third '
    'point and can be extrapolated instead of guessed.')

TRANSFER_PROTOCOL_V8 = dict(TRANSFER_PROTOCOL_V7)
TRANSFER_PROTOCOL_V8['revision'] = 8
TRANSFER_PROTOCOL_V8['modes'] = dict(TRANSFER_PROTOCOL_V7['modes'])
TRANSFER_PROTOCOL_V8['modes']['leave-replay-out'] = dict(
    TRANSFER_PROTOCOL_V7['modes']['leave-replay-out'])
TRANSFER_PROTOCOL_V8['modes']['leave-replay-out'].update(
    updates_per_fold=800, total_updates=8000, total_time_limit_seconds=7200)
TRANSFER_PROTOCOL_V8['why_v8'] = (
    'v7 fitted nine replays with the same 400 updates per fold used for five, so its fit accuracy fell to '
    '0.82-0.87 and its 64.3% transfer is confounded by under-fitting (the same confound v3 removed for the '
    'five-event pool).  v8 keeps everything identical and only doubles the per-fold updates so the nine-replay '
    'fit can saturate before transfer is measured.')

TRANSFER_PROTOCOL_V9 = dict(TRANSFER_PROTOCOL_V8)
TRANSFER_PROTOCOL_V9['revision'] = 9
TRANSFER_PROTOCOL_V9['variants'] = dict(TRANSFER_PROTOCOL_V8['variants'])
TRANSFER_PROTOCOL_V9['variants']['copy-prior'] = (
    'N1 with an explicit, learnable copy prior on top of base+residual: '
    'logits += scale * onehot(previous_candidate) * history_valid, scale initialised to 2.0 and trained '
    'with everything else.  Rationale: 90% of the scored rows repeat the previous action and the D6/D7 '
    'plateau at 64% shows the plain head does not learn that rule; the prior makes copying the default and '
    'leaves learning to the changes.  No other change: same seed, learning rate, updates, masking, population.')
TRANSFER_PROTOCOL_V9['why_v9'] = (
    'v8 saturating nine replays changed transfer by +0.4 pp (64.3 -> 64.7) while fit rose 0.84 -> 0.93, so '
    'data volume alone has plateaued about 25 points below hold-last.  v9 tests the remaining hypothesis: '
    'the architecture makes copying hard to represent from history while visual features make memorisation '
    'easy, so an explicit copy prior should recover the baseline and expose whether anything is left over.')

TRANSFER_PROTOCOL_V10 = dict(TRANSFER_PROTOCOL_V9)
TRANSFER_PROTOCOL_V10['revision'] = 10
TRANSFER_PROTOCOL_V10['variants'] = dict(TRANSFER_PROTOCOL_V9['variants'])
TRANSFER_PROTOCOL_V10['variants']['copy-anchored'] = (
    'logits = 2.0 * onehot(previous_candidate) * history_valid + softplus(raw_eps) * (base + residual). '
    'The anchor is a fixed constant, so overriding a hold requires an evidence margin of 2/eps; eps starts '
    'at 1.0 and is trained with everything else (one extra scalar parameter). Same seed, learning rate, '
    'updates, masking and population as v8.')
TRANSFER_PROTOCOL_V10['variants']['copy-anchored-tight'] = (
    'the same copy anchor with eps starting at 0.25 instead of 1.0 (margin 8 instead of 2). Declared here '
    'before either is run so the two margins are a pre-registered bracket, not a post-hoc search.')
TRANSFER_PROTOCOL_V10['why_v10'] = (
    'v8 stopped at 65.4% and v9 (learnable copy prior, unconstrained residual) at 73.5%, with the '
    'decomposition showing 186 lost holds against 3 won changes.  The remaining candidate is that the '
    'evidence term must be *subordinate* to the copy anchor; v10 tests that with two pre-registered '
    'margins.  Success is defined on the hold/change decomposition, not on fit accuracy.')

PROTOCOL_FILES = {'protocol-transfer-probe-v1.json': TRANSFER_PROTOCOL_V1,
                  'protocol-transfer-probe-v2.json': TRANSFER_PROTOCOL_V2,
                  'protocol-transfer-probe-v3.json': TRANSFER_PROTOCOL_V3,
                  'protocol-transfer-probe-v4.json': TRANSFER_PROTOCOL_V4,
                  'protocol-transfer-probe-v5.json': TRANSFER_PROTOCOL_V5,
                  'protocol-transfer-probe-v6.json': TRANSFER_PROTOCOL_V6,
                  'protocol-transfer-probe-v7.json': TRANSFER_PROTOCOL_V7,
                  'protocol-transfer-probe-v8.json': TRANSFER_PROTOCOL_V8,
                  'protocol-transfer-probe-v9.json': TRANSFER_PROTOCOL_V9,
                  'protocol-transfer-probe-v10.json': TRANSFER_PROTOCOL_V10}


class TransferError(RuntimeError):
    pass


def _require(condition, message):
    if not condition:
        raise TransferError(message)


def _canonical_sha(value):
    return diag._canonical_sha(value)


def _json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def _write_once(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', encoding='utf-8') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
    return path


def _append(path, row):
    with Path(path).open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row) + '\n')


def _frozen_protocol(report_dir):
    for name in ('protocol-transfer-probe-v10.json', 'protocol-transfer-probe-v9.json',
                 'protocol-transfer-probe-v8.json',
                 'protocol-transfer-probe-v7.json',
                 'protocol-transfer-probe-v6.json',
                 'protocol-transfer-probe-v5.json',
                 'protocol-transfer-probe-v4.json',
                 'protocol-transfer-probe-v3.json',
                 'protocol-transfer-probe-v2.json',
                 'protocol-transfer-probe-v1.json'):
        path = Path(report_dir) / name
        if not path.is_file():
            continue
        document = _json(path)
        _require(document.get('schema') == PROTOCOL_SCHEMA and document.get('frozen') is True,
                 'frozen transfer-probe protocol required')
        _require(document.get('content_sha256') == _canonical_sha(PROTOCOL_FILES[name]),
                 f'{name} differs from its frozen configuration')
        return document, diag.file_sha(path)
    raise TransferError(f'{PROTOCOL_NAME} must be frozen before the probe runs')


def init_protocol(args):
    """Write the D5 protocol once, before any optimizer step."""
    report_dir = Path(args.report_dir)
    name = f'protocol-transfer-probe-v{args.protocol_version}.json'
    _require(name in PROTOCOL_FILES, f'unknown protocol version {args.protocol_version}')
    expected = PROTOCOL_FILES[name]
    diagnostic_protocol, diagnostic_sha = diag._frozen_protocol(report_dir)
    document = dict(expected)
    document['content_sha256'] = _canonical_sha(expected)
    document['frozen_at'] = diag._now().isoformat()
    document['depends_on'] = dict(protocol=str(report_dir / 'protocol.json'),
                                 protocol_sha256=diagnostic_sha,
                                 frozen_diagnostics_sha256=diag.file_sha(report_dir / 'frozen-diagnostics.json'),
                                 learnability_sha256=diag.file_sha(report_dir / 'learnability.json'),
                                 diagnostic_config_sha256=diagnostic_protocol['config_sha256'])
    path = _write_once(report_dir / name, document)
    print(json.dumps({'protocol': str(path), 'sha256': diag.file_sha(path),
                      'content_sha256': document['content_sha256']}, indent=2))
    return 0


def _arrays(events):
    action, supervised, previous = [], [], []
    for event in events:
        scored, event_action, event_supervised = probe._scored_arrays(event)
        action.append(event_action)
        supervised.append(event_supervised)
        previous.append(torch.tensor([
            -1 if row.get('previous_actual_candidate') is None
            else int(row['previous_actual_candidate']) for row in event['steps']])[scored])
    return torch.cat(action), torch.cat(supervised), torch.cat(previous)


class FeatureDropout(torch.nn.Module):
    """Train-time dropout on the trunk features; evaluation passes them through.

    A wrapper, not a change to ``TacticalPolicy``: the frozen production policy
    bytes stay identical and only this probe sees the noise.
    """

    def __init__(self, model, probability):
        super().__init__()
        self.model = model
        self.probability = float(probability)

    def forward_features(self, features, base_logits, history=None, hidden=None, **kwargs):
        if self.training and self.probability > 0:
            keep = torch.full_like(features, 1.0 - self.probability)
            features = features * torch.bernoulli(keep) / (1.0 - self.probability)
        return self.model.forward_features(features, base_logits, history, hidden=hidden, **kwargs)

    def train(self, mode=True):
        super().train(mode)
        self.model.train(mode)
        return self

    def eval(self):
        super().eval()
        self.model.eval()
        return self


class CopyPrior(torch.nn.Module):
    """Add a learnable boost to the previous action's logit (and nothing else)."""

    def __init__(self, model, initial_scale=2.0):
        super().__init__()
        self.model = model
        self.scale = torch.nn.Parameter(torch.tensor(float(initial_scale)))

    def forward_features(self, features, base_logits, history=None, hidden=None, **kwargs):
        out = self.model.forward_features(features, base_logits, history, hidden=hidden, **kwargs)
        _require(isinstance(history, dict) and 'previous_candidate' in history,
                 'copy prior needs the executed previous action')
        candidate = history['previous_candidate'].long().clamp(max=17)
        valid = history['history_valid'].to(out['policy_logits'].dtype)
        boost = torch.nn.functional.one_hot(candidate, 18).to(out['policy_logits'].dtype) * valid[..., None]
        boost = boost * self.scale
        out['policy_logits'] = out['policy_logits'] + boost
        out['candidate_logits'] = out['policy_logits']
        out['copy_prior_boost'] = boost
        return out

    def train(self, mode=True):
        super().train(mode)
        self.model.train(mode)
        return self

    def eval(self):
        super().eval()
        self.model.eval()
        return self


ANCHOR_BOOST = 2.0


class CopyAnchored(torch.nn.Module):
    """A fixed copy anchor plus a learnable gain on the evidence term.

    ``logits = boost * onehot(prev) * valid + softplus(raw_eps) * (base + residual)``
    so overriding a hold costs an evidence margin of ``boost / eps``.  The anchor
    is constant; only one extra scalar (``raw_eps``) is trained on top of N1.
    """

    def __init__(self, model, eps_init):
        super().__init__()
        self.model = model
        self.boost = ANCHOR_BOOST
        import math
        self.raw_eps = torch.nn.Parameter(torch.tensor(math.log(math.exp(eps_init) - 1.0)))

    def forward_features(self, features, base_logits, history=None, hidden=None, **kwargs):
        out = self.model.forward_features(features, base_logits, history, hidden=hidden, **kwargs)
        _require(isinstance(history, dict) and 'previous_candidate' in history,
                 'the copy anchor needs the executed previous action')
        candidate = history['previous_candidate'].long().clamp(max=17)
        valid = history['history_valid'].to(out['policy_logits'].dtype)
        anchor = torch.nn.functional.one_hot(candidate, 18).to(out['policy_logits'].dtype) * valid[..., None]
        eps = torch.nn.functional.softplus(self.raw_eps)
        out['policy_logits'] = self.boost * anchor + eps * out['policy_logits']
        out['candidate_logits'] = out['policy_logits']
        out['copy_anchor_eps'] = eps.detach()
        return out

    def train(self, mode=True):
        super().train(mode)
        self.model.train(mode)
        return self

    def eval(self):
        super().eval()
        self.model.eval()
        return self


DROPOUT_P = 0.3


def _build(arm, loaded, device, variant='plain'):
    if arm == 'V':
        model = torch.nn.Linear(loaded['backbone'].config.trunk_hidden, 18).to(device)
    else:
        model = TacticalPolicy(loaded['backbone'],
                               TacticalConfig(arm='N1',
                                              feature_dim=loaded['backbone'].config.trunk_hidden)).to(device)
    if variant == 'feature-dropout':
        _require(arm == 'G', 'feature dropout is only defined for the structured arm')
        model = FeatureDropout(model, DROPOUT_P).to(device)
    elif variant == 'copy-prior':
        _require(arm == 'G', 'the copy prior is only defined for the structured arm')
        model = CopyPrior(model, 2.0).to(device)
    elif variant in ('copy-anchored', 'copy-anchored-tight'):
        _require(arm == 'G', 'the copy anchor is only defined for the structured arm')
        eps_init = 1.0 if variant == 'copy-anchored' else 0.25
        model = CopyAnchored(model, eps_init).to(device)
    return model


def _fit(arm, model, fit_events, updates, budget, device, log_path, loaded, signature):
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=budget['learning_rate'])
    windows = probe._train_windows({'train': fit_events}) if arm == 'G' else []
    if arm == 'G':
        _require(windows, 'no supervised fit window')
    frames, labels = probe._training_population(fit_events, arm, device)
    exposed_total, preflight, started = 0, None, time.perf_counter()
    for step in range(updates):
        if time.perf_counter() - started > budget.get('time_limit_seconds_per_arm', 900):
            return dict(updates=step, stop_reason='time_limit', samples_exposed=exposed_total,
                        preflight=preflight, seconds=time.perf_counter() - started)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if arm in ('H', 'V'):
            loss = probe._masked_ce(model(frames), labels)
            exposed = int(labels[1].sum())
        else:
            event, start, exposed = windows[step % len(windows)]
            result = seq.window_loss(model, event, start, device)
            _require(result['has_supervision'], 'a pre-filtered window lost its supervision')
            loss = result['loss']
        _require(bool(torch.isfinite(loss)), 'non-finite loss: stopping this arm')
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
        if preflight is None:
            _require(bool(torch.isfinite(norm)), 'non-finite gradient norm on the first update')
            gradient_norms = {name: float(p.grad.norm()) for name, p in model.named_parameters()
                              if p.requires_grad and p.grad is not None}
            _require(any(value > 0 for value in gradient_norms.values()), 'no parameter received a gradient')
            preflight = dict(update=1, loss=float(loss.detach()), grad_norm=float(norm),
                             loss_finite=True, grad_finite=True, gradient_norms=gradient_norms,
                             samples_exposed=exposed,
                             backbone_unchanged=probe._backbone_intact(loaded['backbone'], signature))
            _require(preflight['backbone_unchanged'], 'frozen backbone changed on the first update')
            _append(log_path, dict(kind='preflight', **preflight))
        optimizer.step()
        exposed_total += exposed
        _require(probe._backbone_intact(loaded['backbone'], signature),
                 'frozen backbone changed during the arm')
        if (step + 1) % budget['eval_every_updates'] == 0:
            _append(log_path, dict(kind='update', update=step + 1, loss=float(loss.detach()),
                                   grad_norm=float(norm), samples_exposed=exposed,
                                   seconds=time.perf_counter() - started))
    return dict(updates=updates, stop_reason='update_budget', samples_exposed=exposed_total,
                preflight=preflight, seconds=time.perf_counter() - started)


def _report(arm, model, fit_events, transfer_events, train_classes, device):
    model.eval()
    evaluated = probe._evaluate(arm, model, {'train': fit_events, 'validation': transfer_events},
                                train_classes, device)
    action, supervised, previous = _arrays(transfer_events)
    return dict(
        arm=arm,
        fit=dict(population='fit events', **evaluated['train']),
        transfer=dict(population='transfer events', baseline=diag._baselines(action, supervised, previous),
                      **evaluated['validation']),
    )


def _run_mode(args, loaded, device, protocol_doc, protocol_sha):
    mode = args.mode
    spec = protocol_doc['modes'][mode]
    extra = spec.get('budgets') or {}
    meta = {key: value for key, value in spec.items() if key != 'budgets'}
    meta.update(extra)
    budget = dict(protocol_doc['training'], **extra)
    train_events = [e for e in loaded['events'] if e['split'] == 'train']
    validation_events = [e for e in loaded['events'] if e['split'] == 'validation']
    if loaded.get('dev_only'):
        _require(train_events and validation_events, 'a development dataset needs events in both used splits')
    else:
        _require(len(train_events) == 3 and len(validation_events) == 3,
                 'three train and three validation events')
    _action, _supervised, _previous = _arrays(train_events)
    train_classes = sorted({int(value) for value in _action[_supervised].tolist()})
    out_root = Path(args.out_root)
    _require(not out_root.exists(), f'new output directory required: {out_root}')
    out_root.mkdir(parents=True)
    signature = probe._backbone_signature(loaded['backbone'])
    started = time.perf_counter()
    result = dict(schema=REPORT_SCHEMA, mode=mode, variant=args.variant, protocol_sha256=protocol_sha,
                  protocol_path=str(Path(args.report_dir) / PROTOCOL_NAME),
                  recorded_at=diag._now().isoformat(), device=str(device),
                  populations=dict(train_rows=int(_arrays(train_events)[1].sum()),
                                   validation_rows=int(_arrays(validation_events)[1].sum())),
                  arms={}, deployable=False, test_used=False, backbone_unchanged=True,
                  run_root=str(out_root))
    if mode == 'swap':
        used = 0
        for arm in meta['arms']:
            if used >= meta['total_updates']:
                result['arms'][arm] = dict(not_run=True, reason='total update budget exhausted')
                continue
            directory = out_root / f'{arm.lower()}-swap'
            directory.mkdir()
            arm_budget = dict(budget, max_updates_per_arm=meta['max_updates_per_arm'])
            config = dict(schema=REPORT_SCHEMA + '/config', arm=arm, mode='swap', variant=args.variant,
                          frozen=True,
                          frozen_at=diag._now().isoformat(), protocol_sha256=protocol_sha,
                          fit='validation events', transfer='train events',
                          budget=arm_budget,
                          fit_supervised_rows=result['populations']['validation_rows'],
                          transfer_supervised_rows=result['populations']['train_rows'])
            _write_once(directory / 'config.json', config)
            log_path = directory / 'log.jsonl'
            torch.manual_seed(protocol_doc['training']['seed'])
            model = _build(arm, loaded, device, args.variant)
            training = _fit(arm, model, validation_events, meta['max_updates_per_arm'], arm_budget,
                            device, log_path, loaded, signature)
            used += training['updates']
            measured = _report(arm, model, validation_events, train_events, train_classes, device)
            probe._save(directory / 'final.pt', probe._checkpoint(model, arm, config,
                                                                 training['updates'], 'final (last step)'))
            hashes = {p.name: diag.file_sha(p) for p in sorted(directory.iterdir())
                      if p.is_file() and p.name != 'sha256.json'}
            _write_once(directory / 'sha256.json', dict(schema=REPORT_SCHEMA + '/sha256', files=hashes))
            result['arms'][arm] = dict(training=training, **measured,
                                       artifacts=dict(directory=str(directory), sha256=hashes))
    else:
        pool = train_events if mode == 'holdout' else train_events + validation_events
        if mode == 'leave-replay-out':
            groups = {}
            for event in pool:
                groups.setdefault(event.get('source_id') or event['event_id'], []).append(event)
            _require(len(groups) >= 2, 'leave-replay-out needs at least two replays')
            folds_list = [groups[key] for key in sorted(groups)]
        else:
            folds = int(meta.get('folds', 3))
            _require(len(pool) >= folds, 'not enough events for the requested folds')
            folds_list = [[event] for event in pool[:folds]]
        used = 0
        for index, held_out_events in enumerate(folds_list):
            _require(held_out_events, 'a fold must contain at least one event')
            if used >= meta['total_updates']:
                result['arms'][f'fold{index}'] = dict(not_run=True, reason='total update budget exhausted')
                continue
            remaining = [event for event in pool if event not in held_out_events]
            fit_events = remaining
            directory = out_root / f'g-fold{index}'
            directory.mkdir()
            fold_budget = dict(budget, max_updates_per_arm=meta['updates_per_fold'],
                               time_limit_seconds_per_arm=meta['time_limit_seconds_per_fold'])
            config = dict(schema=REPORT_SCHEMA + '/config', arm='G', mode=mode, fold=index,
                          variant=args.variant,
                          frozen=True, frozen_at=diag._now().isoformat(), protocol_sha256=protocol_sha,
                          fit_events=[event['event_id'] for event in fit_events],
                          transfer_events=[event['event_id'] for event in held_out_events],
                          budget=fold_budget)
            _write_once(directory / 'config.json', config)
            log_path = directory / 'log.jsonl'
            torch.manual_seed(protocol_doc['training']['seed'])
            model = _build('G', loaded, device, args.variant)
            training = _fit('G', model, fit_events, meta['updates_per_fold'], fold_budget, device,
                            log_path, loaded, signature)
            used += training['updates']
            measured = _report('G', model, fit_events, held_out_events, train_classes, device)
            probe._save(directory / 'final.pt', probe._checkpoint(model, 'G', config, training['updates'],
                                                                 'final (last step)'))
            hashes = {p.name: diag.file_sha(p) for p in sorted(directory.iterdir())
                      if p.is_file() and p.name != 'sha256.json'}
            _write_once(directory / 'sha256.json', dict(schema=REPORT_SCHEMA + '/sha256', files=hashes))
            result['arms'][f'fold{index}'] = dict(
                training=training,
                held_out_events=[event['event_id'] for event in held_out_events],
                fit_events=[event['event_id'] for event in fit_events], **measured,
                artifacts=dict(directory=str(directory), sha256=hashes))
    result['backbone_unchanged'] = probe._backbone_intact(loaded['backbone'], signature)
    _require(result['backbone_unchanged'], 'frozen backbone changed during the probe')
    pooled = [value for value in result['arms'].values() if not value.get('not_run')]
    result['summary'] = dict(
        updates_used=sum(value['training']['updates'] for value in pooled),
        seconds=time.perf_counter() - started,
        transfer_accuracy={name: value['transfer']['pooled'].get('accuracy') for name, value in result['arms'].items()},
        fit_accuracy={name: value['fit']['pooled'].get('accuracy') for name, value in result['arms'].items()},
        transfer_hold_last={name: (value['transfer']['baseline']['hold_last_accuracy'])
                            for name, value in result['arms'].items()},
    )
    _write_once(Path(args.report_dir) / args.out_name, result)
    print(json.dumps(result['summary'], indent=2))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cache-index', type=Path, default=None,
                        help='omit only for a dev_only dataset; features are then recomputed from pixels')
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--out-root', type=Path, default=None)
    parser.add_argument('--mode', choices=['swap', 'holdout', 'pooled-holdout', 'leave-replay-out'],
                        default=None)
    parser.add_argument('--variant',
                        choices=['plain', 'feature-dropout', 'copy-prior', 'copy-anchored',
                                 'copy-anchored-tight'], default='plain')
    parser.add_argument('--init-protocol', action='store_true', help='write a D5 protocol once and exit')
    parser.add_argument('--protocol-version', type=int, default=10,
                        choices=(1, 2, 3, 4, 5, 6, 7, 8, 9, 10))
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16, choices=(16, 32))
    parser.add_argument('--out-name', default=None)
    args = parser.parse_args(argv)
    try:
        if args.init_protocol:
            return init_protocol(args)
        _require(args.mode is not None, '--mode or --init-protocol required')
        _require(args.out_root is not None, '--out-root required')
        args.out_name = args.out_name or f'transfer-probe-{args.mode}.json'
        protocol_doc, protocol_sha = _frozen_protocol(args.report_dir)
        loaded = diag.load_train_validation(args.manifest, args.cache_index, args.baseline,
                                            device=args.device, batch_size=args.batch_size)
        return _run_mode(args, loaded, loaded['device'], protocol_doc, protocol_sha)
    except TransferError as error:
        print('TRANSFER PROBE REFUSED: ' + str(error), file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
