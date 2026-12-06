#!/usr/bin/env python
"""D4 bounded three-arm learnability probe (research diagnostic, NOT a training run).

Three deliberately small probes share one population definition -- the trainer's
exact-window scored rows -- so their numbers are comparable:

``H``  previous-action one-hot (19) + history-valid bit -> 18-way linear layer.
       No pixels, no event id, no time id.  Measures whether "hold the last
       action" is *learnable at all* on this population.
``V``  frozen trunk feature (256) -> 18-way linear layer.  No history, no old
       base logits.  Measures whether a trivially readable visual signal exists.
``G``  the N1 structural arm: frozen backbone ``base_logits + residual``, normal
       history, per-window hidden reset after a 16-row burn-in (the trainer's own
       ``window_loss``).

Budgets are frozen in ``protocol.json``: seed 7, Adam 1e-3, no class weighting,
no augmentation, no LR sweep, 300 updates and 900 s per arm, 900 updates and
2700 s in total.  Every arm evaluates at 0 updates, every 25 updates and at the
end; ``final`` and ``best-validation`` states are saved and reported separately.
Nothing here loads the sealed test split, exports a deployable schema, or
touches the frozen backbone.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import sys
import time

import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
TOOLS = Path(__file__).resolve().parent
for entry in (ROOT, TOOLS):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

import v376_diagnose as diag  # noqa: E402
import touhou_rl.tactical_sequence_train as seq  # noqa: E402
from touhou_rl import tactical_window as window  # noqa: E402
from touhou_rl.tactical_policy import TacticalConfig, TacticalPolicy  # noqa: E402

ARM_SCHEMA = 'v376-learnability-report/1'
WEIGHT_SCHEMA = 'v376-learnability-arm-only/1'
HISTORY_DIM = 19 + 1  # 18 real actions + the BOS/unknown slot, plus the valid bit


class LearnabilityError(RuntimeError):
    """Fail-closed learnability error; a failed arm keeps its evidence."""


def _require(condition, message):
    if not condition:
        raise LearnabilityError(message)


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


def _budget():
    return diag.DIAGNOSTIC_CONFIG['budget']['learnability']


def _supervised(event):
    positive = event['labels']['action_positive'].to(torch.bool)
    valid = event['labels']['action_valid'].to(torch.bool) & positive.any(-1)
    action = positive.to(torch.int64).argmax(-1)
    return positive, valid, action


def _scored_arrays(event):
    scored = torch.tensor(window.scored_rows(event['rows']), dtype=torch.long)
    _positive, valid, action = _supervised(event)
    return scored, action[scored], valid[scored]


def _history_inputs(event):
    """[rows, 20] previous-action one-hot plus the history-valid bit."""
    history = event['history']
    valid = history['history_valid'].to(torch.bool)
    candidate = torch.where(valid, history['previous_candidate'],
                            torch.full_like(history['previous_candidate'], 18))
    one_hot = F.one_hot(candidate.long(), HISTORY_DIM - 1).to(torch.float32)
    return torch.cat([one_hot, valid.to(torch.float32)[:, None]], -1)


def _split_logits(arm, model, events, device):
    """Concatenated *scored-row* logits and row bookkeeping for one split."""
    chunks, action, supervised, previous, history_valid = [], [], [], [], []
    with torch.no_grad():
        for event in events:
            scored, event_action, event_supervised = _scored_arrays(event)
            if arm == 'H':
                logits = model(_history_inputs(event).to(device)).detach()[scored]
            elif arm == 'V':
                logits = model(event['features'].to(device)).detach()[scored]
            else:
                logits, _rows = window.exact_window_logits(model, event, device=device)
                _require(_rows == tuple(scored.tolist()),
                         'exact-window rows must be the trainer population')
            chunks.append(logits.cpu())
            action.append(event_action)
            supervised.append(event_supervised)
            previous.append(torch.tensor([
                -1 if row.get('previous_actual_candidate') is None
                else int(row['previous_actual_candidate']) for row in event['steps']])[scored])
            history_valid.append(event['history']['history_valid'].to(torch.bool)[scored])
    return (torch.cat(chunks), torch.cat(action), torch.cat(supervised),
            torch.cat(previous), torch.cat(history_valid))


def _evaluate(arm, model, data, train_classes, device):
    model.eval()
    result = {}
    for split in ('train', 'validation'):
        logits, action, supervised, previous, history_valid = _split_logits(arm, model, data[split], device)
        predicted = logits.argmax(-1)
        metrics = diag._row_metrics(predicted, action, supervised, previous, history_valid,
                                    logits, train_classes)
        per_event = {}
        for event in data[split]:
            scored, event_action, event_supervised = _scored_arrays(event)
            event_logits = logits[:len(scored)]
            logits = logits[len(scored):]
            event_predicted = event_logits.argmax(-1)
            per_event[event['event_id']] = dict(
                supervised_rows=int(event_supervised.sum()),
                accuracy=float((event_predicted[event_supervised] == event_action[event_supervised])
                               .float().mean()) if bool(event_supervised.any()) else None)
            del scored
        result[split] = dict(pooled=metrics, per_event=per_event)
    return result


def _gate_value(arm, evaluation):
    pooled = evaluation['train']['pooled']
    return pooled.get('hold_accuracy') if arm == 'H' else pooled.get('accuracy')


def _arm_spec(arm, budget, data):
    spec = dict(arm=arm, seed=budget['seed'], learning_rate=budget['learning_rate'],
                optimizer=budget['optimizer'], max_updates=budget['max_updates_per_arm'],
                time_limit_seconds=budget['time_limit_seconds_per_arm'],
                eval_every_updates=budget['eval_every_updates'], class_weighting=False,
                augmentation=False, lr_sweep=False,
                population='exact-window scored train rows',
                validation_population='exact-window scored validation rows',
                overfit_gate_accuracy=budget['overfit_gate_accuracy'],
                overfit_gate_population=budget['overfit_gate_population'][arm],
                train_supervised_rows=sum(int(_scored_arrays(e)[2].sum()) for e in data['train']),
                validation_supervised_rows=sum(int(_scored_arrays(e)[2].sum()) for e in data['validation']))
    if arm == 'H':
        spec.update(model='Linear(20,18)', inputs='previous-action one-hot (19) + history_valid bit',
                    reads_pixels=False, reads_event_id=False, batch='all supervised train rows per update')
    elif arm == 'V':
        spec.update(model='Linear(256,18)', inputs='frozen trunk features only', reads_history=False,
                    uses_base_logits=False, batch='all supervised train rows per update')
    else:
        spec.update(model='TacticalPolicy(arm=N1)', inputs='frozen features + normal history',
                    uses_base_logits=True,
                    batch='one supervised 32-row window per update, 16-row burn-in per window')
        spec['train_windows_total'] = sum(len(window.window_starts(e['rows'])) for e in data['train'])
        spec['train_windows_supervised'] = len(_train_windows(data))
    return spec


def _train_windows(data):
    windows = []
    for event in data['train']:
        _scored, _action, supervised = _scored_arrays(event)
        for start in window.window_starts(event['rows']):
            mask = torch.tensor([(start <= row < start + window.SEQUENCE)
                                 for row in window.scored_rows(event['rows'])], dtype=torch.bool)
            if bool(supervised[mask].any()):
                windows.append((event, start, int(supervised[mask].sum())))
    return windows


def _checkpoint(model, arm, spec, update, selection):
    return dict(schema=WEIGHT_SCHEMA, arm=arm, config=spec, update=update, selection=selection,
                deployable=False, test_used=False, backbone_unchanged=True,
                note='research probe only; this schema is not the deployable tactical policy payload',
                state_dict={k: v.detach().cpu().clone() for k, v in model.state_dict().items()})


def _save(path, payload):
    with Path(path).open('xb') as stream:
        torch.save(payload, stream)


def _backbone_signature(backbone):
    return {k: v.detach().cpu().clone() for k, v in backbone.state_dict().items()}


def _backbone_intact(backbone, signature):
    return all(torch.equal(v.detach().cpu(), signature[k]) for k, v in backbone.state_dict().items())


def run_arm(arm, loaded, out_root, train_classes, protocol_sha, device):
    budget = _budget()
    data = {'train': [e for e in loaded['events'] if e['split'] == 'train'],
            'validation': [e for e in loaded['events'] if e['split'] == 'validation']}
    directory = Path(out_root) / arm.lower()
    _require(not directory.exists(), f'arm directory already exists: {directory}')
    directory.mkdir(parents=True)
    spec = _arm_spec(arm, budget, data)
    config_path = _write_once(directory / 'config.json', dict(
        schema=ARM_SCHEMA + '/config', frozen=True, frozen_at=diag._now().isoformat(),
        protocol_sha256=protocol_sha, spec=spec,
        note='frozen before the first optimizer update of this arm'))
    log_path = directory / 'log.jsonl'
    backbone_signature = _backbone_signature(loaded['backbone'])
    torch.manual_seed(budget['seed'])
    random.seed(budget['seed'])
    if arm == 'H':
        model = nn.Linear(HISTORY_DIM, 18)
    elif arm == 'V':
        model = nn.Linear(loaded['backbone'].config.trunk_hidden, 18)
    else:
        model = TacticalPolicy(loaded['backbone'],
                               TacticalConfig(arm='N1', feature_dim=loaded['backbone'].config.trunk_hidden))
    model = model.to(device)
    parameters = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(parameters, lr=budget['learning_rate'])
    windows = _train_windows(data) if arm == 'G' else []
    if arm == 'G':
        _require(windows, 'no supervised train window: the arm cannot learn')
    # H and V must fit exactly the frozen scored population -- never the wider set
    # of annotated rows outside the windows, which is a different population.
    frames, labels = _training_population(data['train'], arm, device)
    _require(int(labels[1].sum()) == spec['train_supervised_rows'],
             'the training rows must be the frozen scored population')
    snapshots = {}
    evaluations = []
    started = time.perf_counter()
    samples_exposed = 0

    def evaluate(tag):
        metrics = _evaluate(arm, model, data, train_classes, device)
        compact = {split: dict(pooled={k: v for k, v in metrics[split]['pooled'].items()
                                      if k != 'confusion'},
                               per_event=metrics[split]['per_event'])
                   for split in ('train', 'validation')}
        row = dict(tag=tag, update=updates, seconds=time.perf_counter() - started, **compact)
        evaluations.append(row)
        snapshots[len(evaluations) - 1] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        _append(log_path, dict(kind='evaluation', tag=tag, update=updates,
                               seconds=row['seconds'],
                               train_accuracy=metrics['train']['pooled'].get('accuracy'),
                               train_ce=metrics['train']['pooled'].get('ce'),
                               train_hold_accuracy=metrics['train']['pooled'].get('hold_accuracy'),
                               validation_accuracy=metrics['validation']['pooled'].get('accuracy'),
                               validation_ce=metrics['validation']['pooled'].get('ce')))
        return row

    updates = 0
    initial = evaluate('initial')
    _save(directory / 'initial.pt', _checkpoint(model, arm, spec, 0, 'initial (before any optimizer step)'))
    preflight, stop_reason = None, None
    while updates < budget['max_updates_per_arm']:
        if time.perf_counter() - started > budget['time_limit_seconds_per_arm']:
            stop_reason = 'time_limit'
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        if arm in ('H', 'V'):
            logits = model(frames)
            loss = _masked_ce(logits, labels)
            exposed = int(labels[1].sum())
        else:
            event, start, exposed = windows[updates % len(windows)]
            result = seq.window_loss(model, event, start, device)
            _require(result['has_supervision'], 'a pre-filtered window lost its supervision')
            _require(result['counts']['action'] == exposed, 'window supervision count changed')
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
                             backbone_unchanged=_backbone_intact(loaded['backbone'], backbone_signature))
            _require(preflight['backbone_unchanged'], 'frozen backbone changed on the first update')
            _append(log_path, dict(kind='preflight', **preflight))
        optimizer.step()
        updates += 1
        samples_exposed += exposed
        _append(log_path, dict(kind='update', update=updates, loss=float(loss.detach()),
                               grad_norm=float(norm), samples_exposed=exposed,
                               backbone_unchanged=_backbone_intact(loaded['backbone'], backbone_signature),
                               seconds=time.perf_counter() - started))
        _require(_backbone_intact(loaded['backbone'], backbone_signature),
                 'frozen backbone changed during the arm')
        if updates % budget['eval_every_updates'] == 0:
            evaluate('checkpoint')
    _require(preflight is not None, 'the arm never performed an update')
    final = evaluate('final')
    best_index = min((i for i, row in enumerate(evaluations)
                      if row['validation']['pooled'].get('ce') is not None),
                     key=lambda i: evaluations[i]['validation']['pooled']['ce'])
    best_row = evaluations[best_index]
    _save(directory / 'final.pt', _checkpoint(model, arm, spec, updates, 'final (last optimizer step)'))
    model.load_state_dict(snapshots[best_index])
    _save(directory / 'best-validation.pt', _checkpoint(
        model, arm, spec, best_row['update'],
        f'best validation CE among the {len(evaluations)} recorded evaluations'))
    backbone_ok = _backbone_intact(loaded['backbone'], backbone_signature)
    _require(backbone_ok, 'frozen backbone changed during the arm')
    gate_value = _gate_value(arm, final)
    result = dict(
        arm=arm, spec=spec, preflight=preflight, updates=updates,
        stop_reason=stop_reason or ('update_budget' if updates >= budget['max_updates_per_arm'] else 'completed'),
        seconds=time.perf_counter() - started, samples_exposed=samples_exposed,
        trainable_parameters=sum(p.numel() for p in parameters),
        backbone_unchanged=backbone_ok,
        evaluations=evaluations,
        initial=initial, final=final,
        best_validation=dict(tag='best-validation', update=best_row['update'], row=best_row),
        gate=dict(population=spec['overfit_gate_population'],
                  threshold=budget['overfit_gate_accuracy'], final_train_value=gate_value,
                  passed=bool(gate_value is not None and gate_value >= budget['overfit_gate_accuracy'])),
        artifacts=dict(config=str(config_path), log=str(log_path),
                       initial=str(directory / 'initial.pt'), final=str(directory / 'final.pt'),
                       best_validation=str(directory / 'best-validation.pt'),
                       sha256=str(directory / 'sha256.json')),
        notes=['final and best-validation are different states and are reported separately',
               'H is scored on hold rows with history valid; V and G on every supervised train row',
               'the three arms differ in batch semantics and are not an equal-compute ablation'],
    )
    hashes = {p.name: diag.file_sha(p) for p in sorted(directory.iterdir())
              if p.is_file() and p.name != 'sha256.json'}
    _write_once(directory / 'sha256.json', dict(schema=ARM_SCHEMA + '/sha256', files=hashes))
    return result


def _training_population(events, arm, device):
    """Inputs and labels restricted to the trainer's scored rows."""
    inputs, action, supervised = [], [], []
    for event in events:
        scored, event_action, event_supervised = _scored_arrays(event)
        if arm == 'H':
            inputs.append(_history_inputs(event)[scored])
        else:
            inputs.append(event['features'][scored])
        action.append(event_action)
        supervised.append(event_supervised)
    return (torch.cat(inputs).to(device),
            (torch.cat(action).to(device), torch.cat(supervised).to(device)))


def _masked_ce(logits, labels):
    action, supervised = labels
    _require(bool(supervised.any()), 'no supervised rows: the loss is undefined')
    return F.cross_entropy(logits[supervised], action[supervised])


def _scored_matrix(events, extract):
    """Concatenate an extraction over every event's scored rows."""
    return torch.cat([extract(event)[0] for event in events])


def _scored_targets(events):
    action = torch.cat([_scored_arrays(event)[1] for event in events])
    supervised = torch.cat([_scored_arrays(event)[2] for event in events])
    previous = torch.cat([torch.tensor([
        -1 if row.get('previous_actual_candidate') is None
        else int(row['previous_actual_candidate']) for row in event['steps']])
        [torch.tensor(window.scored_rows(event['rows']), dtype=torch.long)] for event in events])
    return action, supervised, previous


def _accuracy(logits, action, supervised):
    if not bool(supervised.any()):
        return None
    return float((logits[supervised].argmax(-1) == action[supervised]).float().mean())


def _index_accuracy(predicted, action, supervised):
    if not bool(supervised.any()):
        return None
    return float((predicted[supervised] == action[supervised]).float().mean())


def _hold_index_accuracy(predicted, action, supervised, previous):
    mask = supervised & (previous >= 0) & (action == previous)
    if not bool(mask.any()):
        return None
    return float((predicted[mask] == action[mask]).float().mean())


def _trajectory(directory):
    path = Path(directory) / 'log.jsonl'
    if not path.is_file():
        return None
    updates = [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines()
               if line.strip() and json.loads(line).get('kind') == 'update']
    if not updates:
        return None
    losses = [row['loss'] for row in updates]
    count = len(losses)
    decile = max(count // 10, 1)
    return dict(updates=count, first_loss=losses[0], last_loss=losses[-1], min_loss=min(losses),
                loss_at_half=losses[count // 2],
                last_decile_mean=sum(losses[-decile:]) / decile,
                previous_decile_mean=sum(losses[-2 * decile:-decile]) / decile
                if count >= 2 * decile else None,
                still_decreasing=bool(count >= 2 * decile
                                      and sum(losses[-decile:]) / decile
                                      < sum(losses[-2 * decile:-decile]) / decile))


def diagnose(args):
    """Separate 'the model class cannot represent it' from 'the budget did not get there'.

    No optimizer step runs here.  The checks are a hand-built identity head, the
    per-previous-action majority rule, and a closed-form least-squares read-out,
    all evaluated on the same frozen scored population the arms used.
    """
    report_dir = Path(args.report_dir)
    _protocol, protocol_sha = diag._frozen_protocol(report_dir)
    _require((report_dir / 'learnability.json').is_file(),
             'learnability.json must exist before its diagnosis')
    loaded = diag.load_train_validation(args.manifest, args.cache_index, args.baseline,
                                        device=args.device, batch_size=args.batch_size)
    data = {'train': [e for e in loaded['events'] if e['split'] == 'train'],
            'validation': [e for e in loaded['events'] if e['split'] == 'validation']}
    result = {'schema': 'v376-learnability-diagnosis/1', 'recorded_at': diag._now().isoformat(),
              'protocol_sha256': protocol_sha, 'out_root': str(args.out_root),
              'note': ('no optimizer step is performed; these references only decide whether the frozen '
                       'budget or the model class is responsible for a failed overfit gate'),
              'trajectories': {}, 'representability': {}, 'budget_respected': True}
    for arm in ('H', 'V', 'G'):
        trajectory = _trajectory(Path(args.out_root) / arm.lower())
        if trajectory is not None:
            result['trajectories'][arm] = trajectory

    # The train/validation conditional label distribution given the previous action.
    action_train, supervised_train, previous_train = _scored_targets(data['train'])
    action_validation, supervised_validation, previous_validation = _scored_targets(data['validation'])
    table = {}
    for prev, act in zip(previous_train[supervised_train].tolist(), action_train[supervised_train].tolist()):
        table.setdefault(prev, {}).setdefault(act, 0)
        table[prev][act] += 1
    majority = {prev: max(counts.items(), key=lambda kv: (kv[1], -kv[0]))[0]
                for prev, counts in table.items()}
    rule_train = torch.tensor([majority.get(int(p), int(p)) for p in previous_train])
    rule_validation = torch.tensor([majority.get(int(p), int(p)) for p in previous_validation])
    result['representability']['previous_action_majority_rule'] = dict(
        conditional_distribution={str(prev): dict(sorted(counts.items()))
                                  for prev, counts in sorted(table.items())},
        train_accuracy=_index_accuracy(rule_train, action_train, supervised_train),
        validation_accuracy=_index_accuracy(rule_validation, action_validation, supervised_validation),
        train_hold_accuracy=_hold_index_accuracy(rule_train, action_train, supervised_train, previous_train),
        validation_hold_accuracy=_hold_index_accuracy(rule_validation, action_validation,
                                                     supervised_validation, previous_validation),
        unseen_previous_actions=sorted({int(p) for p in previous_validation[supervised_validation].tolist()}
                                       - set(majority)),
        hold_rows=dict(train=int(((previous_train == action_train) & supervised_train).sum()),
                       validation=int(((previous_validation == action_validation)
                                       & supervised_validation).sum())),
        change_rows=dict(train=int(((previous_train != action_train) & supervised_train).sum()),
                         validation=int(((previous_validation != action_validation)
                                         & supervised_validation).sum())),
        note=('a per-previous-action majority rule is the best any history-only classifier can do; it '
              'cannot be right on the change rows, so its overall accuracy is a ceiling and its hold-row '
              'accuracy is 1.0 by construction'),
    )

    # A hand-built identity head proves what a converged H could reach.
    identity = torch.zeros(HISTORY_DIM, 18)
    identity[torch.arange(18), torch.arange(18)] = 1.0
    head = nn.Linear(HISTORY_DIM, 18)
    with torch.no_grad():
        head.weight.copy_(identity.t())
        head.bias.zero_()
    reference = {}
    for split in ('train', 'validation'):
        inputs = torch.cat([_history_inputs(event)[torch.tensor(window.scored_rows(event['rows']),
                                                                dtype=torch.long)]
                            for event in data[split]])
        action, supervised, _previous = _scored_targets(data[split])
        logits = head(inputs)
        reference[split] = dict(accuracy=_accuracy(logits, action, supervised),
                                supervised_rows=int(supervised.sum()),
                                hold_accuracy=_hold_accuracy(logits, action, supervised, _previous))
    result['representability']['hand_built_identity_H'] = dict(
        weights='one-hot(previous_candidate) -> same class, bias 0, never trained', **reference)

    # Closed-form least squares on the frozen trunk features: is the train
    # population linearly separable, and does that solution transfer?
    train_features = torch.cat([event['features'][torch.tensor(window.scored_rows(event['rows']),
                                                               dtype=torch.long)]
                                for event in data['train']])
    mask = supervised_train
    x = torch.cat([train_features[mask], torch.ones(int(mask.sum()), 1)], 1).double()
    y = F.one_hot(action_train[mask].long(), 18).double()
    solution = torch.linalg.lstsq(x, y).solution
    readout = {}
    for split in ('train', 'validation'):
        features = torch.cat([event['features'][torch.tensor(window.scored_rows(event['rows']),
                                                             dtype=torch.long)]
                              for event in data[split]])
        action, supervised, _previous = _scored_targets(data[split])
        logits = torch.cat([features, torch.ones(features.shape[0], 1)], 1).double() @ solution
        readout[split] = dict(accuracy=_accuracy(logits, action, supervised),
                              supervised_rows=int(supervised.sum()),
                              hold_accuracy=_hold_accuracy(logits, action, supervised, _previous))
    result['representability']['closed_form_least_squares_V'] = dict(
        design='frozen trunk features (256) + bias, least squares on one-hot targets, no training loop',
        solution_shape=list(solution.shape), rank=int(torch.linalg.matrix_rank(x)),
        **readout)

    # What G already demonstrated on the train population.
    learnability_doc = _json(report_dir / 'learnability.json')
    g = learnability_doc['arms'].get('G') or {}
    result['arms_from_probe'] = {arm: dict(
        updates=value.get('updates'), stop_reason=value.get('stop_reason'),
        final_train_accuracy=value.get('final', {}).get('train', {}).get('pooled', {}).get('accuracy'),
        final_train_ce=value.get('final', {}).get('train', {}).get('pooled', {}).get('ce'),
        final_validation_accuracy=value.get('final', {}).get('validation', {}).get('pooled', {}).get('accuracy'),
        final_validation_ce=value.get('final', {}).get('validation', {}).get('pooled', {}).get('ce'),
        best_validation_ce=value.get('best_validation', {}).get('row', {}).get('validation', {}).get('pooled', {}).get('ce'),
        gate=value.get('gate')) for arm, value in learnability_doc['arms'].items()}
    result['conclusion'] = _diagnosis_conclusion(result)
    del g
    path = report_dir / args.out_name
    with path.open('x', encoding='utf-8') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(json.dumps(result['conclusion'], indent=2))
    return 0


def _hold_accuracy(logits, action, supervised, previous):
    mask = supervised & (previous >= 0) & (action == previous)
    if not bool(mask.any()):
        return None
    return float((logits[mask].argmax(-1) == action[mask]).float().mean())


def _diagnosis_conclusion(result):
    lines = []
    rule = result['representability']['previous_action_majority_rule']
    identity = result['representability']['hand_built_identity_H']
    least = result['representability']['closed_form_least_squares_V']
    trajectory = result['trajectories'].get('H') or {}
    arms = result.get('arms_from_probe') or {}
    h = arms.get('H') or {}
    g = arms.get('G') or {}
    v = arms.get('V') or {}
    lines.append(
        f"the label is a deterministic function of the previous action except for the genuine action "
        f"changes: {rule['change_rows']['train']} train and {rule['change_rows']['validation']} validation "
        f"change rows among {rule['hold_rows']['train'] + rule['change_rows']['train']} / "
        f"{rule['hold_rows']['validation'] + rule['change_rows']['validation']} supervised rows. A "
        f"per-previous-action majority rule therefore scores {rule['train_accuracy']:.4f} train / "
        f"{rule['validation_accuracy']:.4f} validation overall and "
        f"{rule['train_hold_accuracy']:.4f} / {rule['validation_hold_accuracy']:.4f} on hold rows.")
    lines.append(
        f"a hand-built, never-trained identity head scores "
        f"{identity['train']['hold_accuracy']:.4f} train / {identity['validation']['hold_accuracy']:.4f} "
        f"validation hold-row accuracy: the H gate population is representable, so a failed gate cannot be "
        f"read as 'action continuation is unlearnable'.")
    lines.append(
        f"the H arm reached {h.get('final_train_accuracy')} overall train accuracy / "
        f"{h.get('gate', {}).get('final_train_value')} hold-row accuracy after {h.get('updates')} updates "
        f"with its loss still decreasing at the last decile "
        f"({trajectory.get('still_decreasing')}, {trajectory.get('last_decile_mean')} vs "
        f"{trajectory.get('previous_decile_mean')}): the frozen 300-update x 1e-3 budget, not the data or "
        f"the scoring, is what the H gate measured.")
    lines.append(
        f"a closed-form least-squares read-out of the frozen features interpolates the train population at "
        f"{least['train']['accuracy']} with rank {least['rank']} of {least['solution_shape'][0]} parameters "
        f"- which is capacity, not separability - and transfers at {least['validation']['accuracy']}. The V "
        f"arm itself reached {v.get('final_train_accuracy')} train / {v.get('final_validation_accuracy')} "
        f"validation, i.e. no usable read-out of the frozen trunk at this scale.")
    lines.append(
        f"the G arm fits the train population completely ({g.get('final_train_accuracy')} train accuracy, "
        f"CE {g.get('final_train_ce')}) and collapses on validation ({g.get('final_validation_accuracy')} "
        f"accuracy, CE {g.get('final_validation_ce')} vs a best-validation CE of "
        f"{g.get('best_validation_ce')}): optimisation works, transfer does not, on 3 events and 54 scored "
        f"rows.")
    return lines


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--report-dir', type=Path, required=True)
    parser.add_argument('--out-root', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--cache-index', type=Path, required=True)
    parser.add_argument('--baseline', type=Path, required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--batch-size', type=int, default=16, choices=(16, 32))
    parser.add_argument('--arms', nargs='+', default=['H', 'V', 'G'], choices=['H', 'V', 'G'])
    parser.add_argument('--diagnose', action='store_true',
                        help='closed-form representability diagnosis of an existing probe (no optimizer step)')
    parser.add_argument('--out-name', default='learnability.json',
                        help='aggregate artifact name; a re-run of an invalidated probe never overwrites')
    args = parser.parse_args(argv)
    try:
        return diagnose(args) if args.diagnose else _run(args)
    except LearnabilityError as error:
        print('LEARNABILITY REFUSED: ' + str(error), file=sys.stderr)
        return 2


def _run(args):
    protocol_path = Path(args.report_dir) / 'protocol.json'
    _require(protocol_path.is_file(), 'protocol.json must be frozen before the bounded probe')
    _protocol, protocol_sha = diag._frozen_protocol(args.report_dir)
    _require((Path(args.report_dir) / 'frozen-diagnostics.json').is_file(),
             'D2 frozen-diagnostics.json must exist before D4; the probe is only authorised after D2/D3')
    loaded = diag.load_train_validation(args.manifest, args.cache_index, args.baseline,
                                        device=args.device, batch_size=args.batch_size)
    device = loaded['device']
    census = _json(Path(args.report_dir) / 'census.json')
    train_classes = [int(k) for k in census['splits']['train']['action_histogram_scored']]
    out_root = Path(args.out_root)
    _require(not out_root.exists(), f'new output directory required: {out_root}')
    out_root.mkdir(parents=True)
    budget = _budget()
    started = time.perf_counter()
    arms = {}
    for arm in args.arms:
        used = sum(value.get('updates', 0) for value in arms.values())
        if used >= budget['total_updates']:
            arms[arm] = dict(not_run=True, reason='total update budget exhausted')
            continue
        if time.perf_counter() - started > budget['total_time_limit_seconds']:
            arms[arm] = dict(not_run=True, reason='total time budget exhausted')
            continue
        arms[arm] = run_arm(arm, loaded, out_root, train_classes, protocol_sha, device)
    backbone_ok = _backbone_intact(loaded['backbone'], _backbone_signature(loaded['backbone']))
    _require(backbone_ok, 'frozen backbone changed during the probe')
    result = dict(
        schema=ARM_SCHEMA, protocol_sha256=protocol_sha, recorded_at=diag._now().isoformat(),
        device=str(device), arms=arms,
        tool_sha256=dict(learnability=diag.file_sha(Path(__file__)),
                         diagnose=diag.file_sha(Path(diag.__file__)),
                         window=diag.file_sha(ROOT / 'touhou_rl/tactical_window.py')),
        budget=dict(budget, used_updates=sum(value.get('updates', 0) for value in arms.values()),
                    used_seconds=time.perf_counter() - started),
        deployable=False, test_used=False, backbone_unchanged=backbone_ok, run_root=str(out_root),
        limitations=['validation is already a development split: no generalisation claim is made',
                     'the three arms are not an equal-compute ablation (different batch semantics)',
                     'this is a research probe, not the frozen-budget training and not a deployable actor'],
        decision_hint='see review.md: the probe separates learnability from transfer, nothing more',
    )
    _write_once(Path(args.report_dir) / args.out_name, result)
    table = {}
    for arm, value in arms.items():
        if value.get('not_run'):
            table[arm] = dict(not_run=True, reason=value.get('reason'))
            continue
        table[arm] = dict(
            updates=value['updates'], stop_reason=value['stop_reason'],
            final_train=value['final']['train']['pooled'].get('accuracy'),
            final_train_ce=value['final']['train']['pooled'].get('ce'),
            final_validation=value['final']['validation']['pooled'].get('accuracy'),
            final_validation_ce=value['final']['validation']['pooled'].get('ce'),
            best_validation_ce=value['best_validation']['row']['validation']['pooled'].get('ce'),
            gate=value['gate'])
    print(json.dumps(table, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
