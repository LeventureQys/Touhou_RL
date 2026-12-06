"""Measure both directions at the deployed learner's first training-side proposal."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1508_early_stage_paired_endings import finish, prior_actions
from tools.rl.v1509_early_stage_paired_audit import audit
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1550_stage5_direction_contrasts import ARMS, start
from touhou_rl.training_arena.logic import sha256


def load_case(info, gate):
    source = Path(info['source'])
    assert info['record_sha256'] == sha256(source / 'episode.json')
    assert info['trajectory_sha256'] == sha256(source / 'trajectory.npz')
    row = json.loads((source / 'episode.json').read_text())
    assert row['natural_start'] and row['warm_prefix'] is None and row['recipe'] == asdict(RECIPE)
    assert row['normal_cleared'] == info['normal_cleared'] and row['seed'] == info['seed']
    audit_path = Path('.tmp_v1422_phi_cohort_audit_20261201') / source.name / 'verification.json'
    proof = json.loads(audit_path.read_text())
    assert proof['source_record_sha256'] == info['record_sha256'] and proof['all_actual72_inputs_equal']
    assert proof['native_events_and_terminal_reward_equal']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as d:
        data = {k: d[k] for k in ('features', 'action', 'mask', 'frame', 'stage')}
        assert not d['option'].any() and np.array_equal(data['action'], d['reference_action'])
    origin = info['first_proposal']
    at = origin['source_index']
    assert origin['restorable_macro_origin'] and origin['frame'] == data['frame'][at - 1]
    assert data['stage'][at] == data['stage'][at + 4] == 5 and data['features'][at, 8] > .5
    assert data['action'][at] == origin['baseline_action']
    with torch.inference_mode():
        x = torch.from_numpy(data['features'][at])
        prior = gate.reference(x[:522])[0]
        assert int(prior.argmax()) == origin['baseline_action']
        probabilities, support, action = gate.predict(x, prior)
        assert tuple(ARMS)[int(action) - 1] == origin['direction'] and int(action) > 0
        assert probabilities.tolist() == origin['all_probabilities'] and support.tolist() == origin['support_distances']
    return source, row, data, {**info, 'index': at, 'baseline_action': origin['baseline_action']}


def rollouts(out, cases, gate):
    jobs = []
    for info in cases:
        source, row, data, origin = load_case(info, gate)
        seed_dir = out / f"seed-{row['seed']}"
        seed_dir.mkdir()
        jobs.extend((seed_dir / arm, origin, arm, source, row, data) for arm in ARMS)
    return paired_endings(jobs, gate.reference, start)


def paired_endings(jobs, reference, initialize_slot):
    slots, records = [], []
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            errors = []
            for future in [pool.submit(initialize_slot, job) for job in jobs]:
                try:
                    slots.append(future.result())
                except Exception as e:
                    errors.append(e)
            if errors:
                raise errors[0]
        for a, b in zip(slots[::2], slots[1::2]):
            assert a['origin_state'] == b['origin_state'] and a['origin_status'] == b['origin_status']
        active = slots[:]
        with torch.inference_mode():
            while active:
                continuing = []
                for s in active:
                    status = s['status']
                    if (s['count'] + s['index']) % 32 == 0 and (status['supervisor'] == 9 or status['retry_menu']):
                        records.append(finish(s, s['source'], s['original'], s['index'], 'native_terminal'))
                    else:
                        assert s['env'].frames < 180000, 'frame cap is not a terminal label'
                        continuing.append(s)
                active = continuing
                if not active:
                    break
                refs = prior_actions(reference, np.stack([s['vector'] for s in active]))
                actions = [s['forced'] if s['count'] < 4 else int(prior) for s, prior in zip(active, refs)]
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2) for s, a in zip(active, actions)]
                continuing = []
                for s, a, prior, ticket in zip(active, actions, refs, tickets):
                    state, vector, cooldown, result, status = s['env'].receive_fast_step(ticket)
                    at, before = s['count'], s['state']
                    assert at >= 4 or before['stage'] == 5
                    values = {'features': s['vector'], 'action': a, 'mask': action_mask(a), 'frame': s['env'].frames,
                        'stage': before['stage'], 'reference_action': int(prior), 'forced_steps_before': max(0, 4 - at),
                        'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining']), 'reward': 0.}
                    for name, value in values.items():
                        s['arrays'][name][at] = value
                    s.update(state=state, vector=vector, cooldown=cooldown, status=status, count=at + 1)
                    if status['stage'] != s['visited'][-1]:
                        s['visited'].append(status['stage'])
                        s['events'].append({'event': 'stage_enter', 'frame': s['env'].frames,
                            'state': dict(state), 'native': dict(status)})
                    if result['terminated']:
                        records.append(finish(s, s['source'], s['original'], s['index'], 'engine_exit'))
                    else:
                        continuing.append(s)
                active = continuing
        return records
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


def execute(survey, fit, out):
    identity()
    p = json.loads((survey / 'plan.json').read_text())
    proof = json.loads((survey / 'verification.json').read_text())
    proposals = survey / 'proposed_branches.json'
    selected = fit / 'selected_candidate.json'
    model = json.loads(selected.read_text())['selected']
    checkpoint = fit / model['arm'] / 'policy.ts'
    assert proof['proposed_branches_sha256'] == sha256(proposals)
    assert p['selection_sha256'] == sha256(selected)
    assert p['checkpoint_sha256'] == model['checkpoint_sha256'] == sha256(checkpoint)
    cases = json.loads(proposals.read_text())['rows']
    assert len(cases) == len({r['seed'] for r in cases}) == 16
    direction_plan = json.loads((fit / 'plan.json').read_text())
    excluded = set(p['excluded_all_holdouts'] + direction_plan['gradient_roots'])
    assert all(37000 <= r['seed'] < 37112 and r['seed'] not in excluded for r in cases)
    wins = [r for r in cases if r['normal_cleared']]
    losses = [r for r in cases if not r['normal_cleared']]
    assert len(wins) == len(losses) == 8
    cases = [r for pair in zip(wins, losses) for r in pair]
    gate = torch.jit.load(str(checkpoint)).eval()
    reference = torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(t, gate.reference.state_dict()[k]) for k, t in reference.items())
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    sources = [Path(__file__).relative_to(ROOT).as_posix(), 'tools/rl/v1550_stage5_direction_contrasts.py',
        'tools/rl/v1508_early_stage_paired_endings.py', 'tools/rl/v1509_early_stage_paired_audit.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py']
    closure = {s: sha256(s) for s in sources}
    save_json(out / 'plan.json', {'cases': cases, 'checkpoint_sha256': p['checkpoint_sha256'],
        'survey_proposal_sha256': sha256(proposals), 'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy',
        'binary_sha256': sha256(BINARY), 'training_only_roots': True,
        'procedure': 'both eight-frame directions at same actual first crossing; frozen Phi through native ending'})
    checks, case_metrics = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as auditors:
        for off in range(0, len(cases), 4):
            assert all(sha256(k) == v for k, v in closure.items()) and sha256(checkpoint) == p['checkpoint_sha256']
            group = cases[off:off + 4]
            rows = {(r['seed'], r['arm']): r for r in rollouts(out, group, gate)}
            tasks = []
            for j, info in enumerate(group):
                seed = info['seed']
                for arm in ARMS:
                    r = rows[seed, arm]
                    replay = j == 0 or r['normal_cleared'] != info['normal_cleared']
                    tasks.append((str(out / f'seed-{seed}' / arm), str(out / f'audit-{seed}-{arm}'), replay))
            actual = list(auditors.map(audit, tasks))
            for info, (north, west) in zip(group, zip(actual[::2], actual[1::2])):
                assert north['origin_state'] == west['origin_state'] and north['origin_native'] == west['origin_native']
                assert north['seed'] == west['seed'] == info['seed'] and north['original_clear'] == west['original_clear'] == info['normal_cleared']
                delta = {r['arm']: int(r['normal_cleared']) - int(r['original_clear']) for r in (north, west)}
                chosen = info['first_proposal']['direction']
                case_metrics.append({'seed': info['seed'], 'source_index': info['first_proposal']['source_index'],
                    'frozen_direction': chosen, 'actual_chosen_delta': delta[chosen], 'measured_directions': delta})
            checks.extend(actual)
            save_json(out / 'progress.json', {'native_branches_audited': len(checks),
                'chosen_rescues': sum(r['actual_chosen_delta'] > 0 for r in case_metrics),
                'chosen_regressions': sum(r['actual_chosen_delta'] < 0 for r in case_metrics)})
    identity()
    assert len(checks) == 32 and all(r['all_NN_actions_masks_memory_rewards_equal'] for r in checks)
    assert all(r['native_full576_replayed'] for r in checks if r['normal_cleared'] != r['original_clear'])
    summary = {'new_native_branches': len(checks), 'actual_suffix_controls': sum(r['decisions'] for r in checks),
        'native_replays': sum(r['native_full576_replayed'] for r in checks), 'all_changed_endings_replayed': True,
        'chosen_rescues': [r['seed'] for r in case_metrics if r['actual_chosen_delta'] > 0],
        'chosen_regressions': [r['seed'] for r in case_metrics if r['actual_chosen_delta'] < 0],
        'other_direction_can_rescue': [r['seed'] for r in case_metrics if r['actual_chosen_delta'] <= 0 and max(r['measured_directions'].values()) > 0],
        'plan_sha256': sha256(out / 'plan.json'), 'goal_complete': False}
    save_json(out / 'verification.json', {**summary, 'cases': case_metrics, 'checks': checks})
    print('first-proposal native branches verified', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('survey', 'fit', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    assert not args.out.exists()
    try:
        execute(args.survey, args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
