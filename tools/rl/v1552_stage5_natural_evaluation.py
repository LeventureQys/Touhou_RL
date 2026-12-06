"""Natural Normal evaluation and independent audit for a causal North8/West8 gate."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from dataclasses import asdict
from functools import lru_cache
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
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1254_campaign_fast_rollouts import initialize
from tools.rl.v1508_early_stage_paired_endings import NATURAL, prior_actions
from tools.rl.v1541_west8_trigger_endings import GAME, identity
from tools.rl.v1550_stage5_direction_contrasts import ARMS
from tools.rl.v1551_stage5_direction_learning import UPDATES
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

MOVES = tuple(ARMS.values())
EXTRA = ('reference_action', 'chosen_direction', 'remaining_before')


def finalize(s, checkpoint):
    env = s['env']
    status = s['status']
    assert status['supervisor'] == 9 or status['retry_menu'], 'track only actual native endings'
    won = cleared(status, s['visited'])
    arrays = {k: v[:s['count']] for k, v in s['arrays'].items()}
    arrays['reward'][:] = 0
    arrays['reward'][-1] = float(won)
    env.close()
    folder = s['folder']
    np.savez_compressed(folder / 'trajectory.npz', **arrays)
    result = {'seed': s['seed'], 'natural_start': True, 'continues': False, 'normal_cleared': won,
        'start_stage': 0, 'visited_stages': s['visited'], 'events': s['events'], 'reset_state': s['reset'],
        'reset_hash': s['reset_hash'], 'final_state': s['state'], 'final_native_status': status,
        'audio': env.audio, 'active_direction': s['chosen'], 'checkpoint_sha256': sha256(checkpoint),
        'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'recipe': asdict(RECIPE),
        'trajectory_sha256': sha256(folder / 'trajectory.npz'), 'decisions': s['count'], 'frames': env.frames,
        'decoder': 'once5 PS0: 0 continues Phi, 1 North8, 2 West8; cancel macro on stage exit'}
    save_json(folder / 'episode.json', result)
    print('stage5 cold native ending', s['seed'], won, s['chosen'], flush=True)
    return result


def collect(out, seeds, checkpoint, model):
    slots, results = [], []
    jobs = [(BINARY, GAME, out / f'campaign-{seed}', seed, RECIPE, 180000, seed, CampaignLogicEnv) for seed in seeds]
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(initialize, j) for j in jobs]
            errors = []
            for future in futures:
                try:
                    s = future.result()
                    n = len(s['arrays']['action'])
                    s['arrays'].update({k: np.empty(n, np.int64) for k in EXTRA})
                    s.update(chosen=0, hold=0, held=-1)
                    slots.append(s)
                except Exception as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        active = slots[:]
        with torch.inference_mode():
            while active:
                stepped = []
                for s in active:
                    if s['count'] % 32 == 0 and (s['status']['supervisor'] == 9 or s['status']['retry_menu']):
                        results.append(finalize(s, checkpoint))
                    else:
                        assert s['env'].frames < 180000
                        stepped.append(s)
                active = stepped
                if not active:
                    break
                refs = prior_actions(model.reference, np.stack([s['vector'] for s in active]))
                actions, choices = [], []
                for s, ref in zip(active, refs):
                    if s['state']['stage'] != 5:
                        s['hold'] = 0
                    choice = 0
                    if not s['chosen'] and s['state']['stage'] == 5 and s['state']['player_state'] == 0:
                        x = torch.from_numpy(s['vector'])
                        choice = int(model.predict(x, model.reference(x[:522])[0])[2])
                        if choice:
                            held = (int(ref) // 36 * 9 + MOVES[choice - 1]) * 4 + int(ref) % 4
                            s.update(chosen=choice, hold=4, held=held)
                    actions.append(s['held'] if s['hold'] else int(ref))
                    choices.append(choice)
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2) for s, a in zip(active, actions)]
                following = []
                for s, a, ref, choice, ticket in zip(active, actions, refs, choices, tickets):
                    state, vector, cd, event, status = s['env'].receive_fast_step(ticket)
                    before = s['state']
                    values = {'features': s['vector'], 'action': a, 'frame': s['env'].frames, 'mask': action_mask(a),
                        'stage': before['stage'], 'reference_action': int(ref), 'chosen_direction': choice,
                        'remaining_before': s['hold'], 'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining']),
                        'native_stage_change': int(state['stage'] != before['stage']), 'reward': 0.,
                        'teacher': -1, 'log_prob': 0., 'value': 0., 'stochastic': 0}
                    for k, value in values.items():
                        s['arrays'][k][s['count']] = value
                    s.update(state=state, vector=vector, cooldown=cd, status=status, count=s['count'] + 1, hold=max(0, s['hold'] - 1))
                    if status['stage'] != s['visited'][-1]:
                        s['visited'].append(status['stage'])
                        s['events'].append({'frame': s['env'].frames, 'event': 'stage_enter', 'state': dict(state), 'native': dict(status)})
                    if event['terminated']:
                        results.append(finalize(s, checkpoint))
                    else:
                        following.append(s)
                active = following
        return results
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


@lru_cache(maxsize=1)
def load(checkpoint):
    torch.set_num_threads(1)
    return torch.jit.load(str(checkpoint)).eval()


def audit(job):
    source, out, baseline, checkpoint, replay, *archive = job
    out.mkdir()
    row = json.loads((source / 'episode.json').read_text())
    base = json.loads((baseline / 'episode.json').read_text())
    assert row['natural_start'] and not row['continues'] and row['start_stage'] == 0
    assert row['checkpoint_sha256'] == sha256(checkpoint) and row['reference_sha256'] == sha256(REFERENCE)
    assert row['binary_sha256'] == sha256(BINARY) and row['recipe'] == base['recipe'] == asdict(RECIPE)
    compare_width = 576
    if archive:
        assert len(archive) == 1
        proof = archive[0]
        assert proof['seed'] == row['seed'] == base['seed'] and proof['record_sha256'] == sha256(baseline / 'episode.json')
        assert proof['reward_recomputed'] and proof['native_flags_valid'] and proof['normal_cleared'] == base['normal_cleared']
        assert base['checkpoint_sha256'] == sha256(REFERENCE) and base['warm_prefix'] is None and base['start_stage'] == 0
        assert base['observation_features'] == 522 and base['decision_frames'] == 2
        compare_width = 522
    else:
        assert base['binary_sha256'] == row['binary_sha256']
    assert row['reset_state'] == base['reset_state'] and row['reset_hash'] == base['reset_hash']
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert all(all(c[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for c in row['audio'])
    assert row['trajectory_sha256'] == sha256(source / 'trajectory.npz')
    assert base['trajectory_sha256'] == sha256(baseline / 'trajectory.npz')
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        d = {k: z[k] for k in z.files}
    x = d['features']
    model = load(checkpoint)
    with torch.inference_mode():
        refs = np.concatenate([prior_actions(model.reference, chunk) for chunk in np.array_split(x, (len(x) + 255) // 256)])
        candidate_indices = np.flatnonzero((d['stage'] == 5) & (x[:, 8] > .5))
        action, direction, hold = refs.copy(), np.zeros(len(x), np.int64), np.zeros(len(x), np.int64)
        chosen_at = None
        for i in candidate_indices:
            values = torch.from_numpy(x[i])
            choose = int(model.predict(values, model.reference(values[:522])[0])[2])
            if choose:
                direction[i] = choose
                chosen_at = int(i)
                old = int(refs[i])
                moved = (old // 36 * 9 + MOVES[choose - 1]) * 4 + old % 4
                for j in range(i, min(i + 4, len(x))):
                    if d['stage'][j] != 5:
                        break
                    action[j] = moved
                    hold[j] = 4 - (j - i)
                break
    assert np.array_equal(d['reference_action'], refs) and np.array_equal(d['action'], action)
    assert np.array_equal(d['chosen_direction'], direction) and np.array_equal(d['remaining_before'], hold)
    assert np.array_equal(d['mask'], [action_mask(int(a)) for a in action])
    assert np.array_equal(d['action'][d['stage'] != 5], refs[d['stage'] != 5])
    assert len(x) == row['decisions'] and row['active_direction'] == int(direction.max())
    assert np.array_equal(d['frame'], np.arange(1, len(x) + 1) * 2) and d['frame'][-1] == row['frames']
    final = row['final_state']
    died = np.maximum(0., np.r_[x[1:, 5] * 4, final['deaths']] - x[:, 5] * 4)
    spent = np.maximum(0., x[:, 3] * 8 - np.r_[x[1:, 3] * 8, final['bombs_remaining']])
    assert np.allclose(d['native_deaths_delta'], died, rtol=0, atol=1e-6)
    assert np.allclose(d['native_bombs_spent'], spent, rtol=0, atol=1e-6)
    rewards = np.zeros(len(x), np.float32)
    rewards[-1] = row['normal_cleared']
    assert np.array_equal(rewards, d['reward'])
    with np.load(baseline / 'trajectory.npz', allow_pickle=False) as z:
        old = z['action']
        baseline_features = z['features']
        assert baseline_features.ndim == 2 and baseline_features.shape[1] == compare_width
        n = min(len(action), len(old))
        diff = np.flatnonzero(action[:n] != old[:n])
        first = int(diff[0]) if len(diff) else None
        if first is None:
            assert np.array_equal(action, old) and np.array_equal(x[:, :compare_width], baseline_features)
            assert final == base['final_state'] and row['final_native_status'] == base['final_native_status']
        else:
            assert np.array_equal(x[:first + 1, :compare_width], baseline_features[:first + 1])
    result = {'seed': row['seed'], 'candidate_clear': row['normal_cleared'], 'Phi_clear': base['normal_cleared'],
        'source': str(source), 'episode_sha256': sha256(source / 'episode.json'),
        'baseline_episode_sha256': sha256(baseline / 'episode.json'), 'controls': len(x), 'active_direction': row['active_direction'],
        'trigger_index': chosen_at, 'first_physical_divergence': first, 'all_controls_decoder_resources_outcomes_equal': True,
        'all_other_stages_frozen_Phi': True, 'native_full576_replay': False,
        'audited_baseline_observation_width': compare_width}
    if replay:
        with CampaignLogicEnv(BINARY, GAME, out / 'engine') as env:
            assert env.reset(row['seed']) == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
            state, vector, _ = env.observe(2, 0, RECIPE)
            cd = 0
            for i in range(len(x)):
                assert np.array_equal(vector, x[i]), i
                state, vector, cd, _, status = env.fast_step(int(action[i]), int(d['mask'][i]), cd, RECIPE, 2)
            assert state == final and status == row['final_native_status']
            env.close()
            result.update(native_full576_replay=True, audio=env.audio)
    save_json(out / 'verification.json', result)
    return result


def verify(fit, arm):
    p = json.loads((fit / 'plan.json').read_text())
    proof = json.loads((fit / 'verification.json').read_text())
    assert proof['plan_sha256'] == sha256(fit / 'plan.json')
    directory = fit / arm
    spec = json.loads((directory / 'verification.json').read_text())
    checkpoint = directory / 'policy.ts'
    assert spec['checkpoint_sha256'] == sha256(checkpoint) and spec['training_state_sha256'] == sha256(directory / 'last.pt')
    saved = torch.load(directory / 'last.pt', weights_only=False, map_location='cpu')
    steps = [int(v['step']) for v in saved['optimizer_state']['state'].values()]
    assert steps == [UPDATES] * 4
    model = load(checkpoint)
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in saved['model_state'].items())
    reference = load(REFERENCE)
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in reference.state_dict().items())
    with np.load(fit / 'measured_pairs.npz', allow_pickle=False) as z:
        assert sha256(fit / 'measured_pairs.npz') == proof['data_sha256']
        assert z['seed'].tolist() == p['gradient_roots']
        assert not set(z['seed']) & set(p['selection_roots_never_gradient'] + p['fresh_validation_roots'])
        x, y = torch.from_numpy(z['features']), torch.from_numpy(z['delta'])
    with torch.inference_mode():
        prior = torch.stack([reference(t[:522])[0] for t in x])
        encoded = model.context(x, prior)
        assert torch.equal(encoded.mean(0), model.mean) and torch.equal(encoded.std(0).clamp_min(.05), model.scale)
        z = model.normalized(x, prior)
        for idx in range(2):
            assert torch.equal(z[y[:, idx] == 1], model.positive_support[idx, model.valid_support[idx]])
    return model, checkpoint, p


def main(fit, arm, out):
    identity()
    model, checkpoint, p = verify(fit, arm)
    roots = p['selection_roots_never_gradient']
    closure = {n: sha256(n) for n in ('tools/rl/v1551_stage5_direction_learning.py', 'tools/rl/v1552_stage5_natural_evaluation.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')}
    checkpoint_sha = sha256(checkpoint)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    (out / 'audit').mkdir()
    save_json(out / 'plan.json', {'roots': roots, 'arm': arm, 'checkpoint_sha256': checkpoint_sha,
        'training_proof_sha256': sha256(fit / arm / 'verification.json'), 'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy'})
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for off in range(0, len(roots), 8):
            assert sha256(checkpoint) == checkpoint_sha and all(sha256(k) == v for k, v in closure.items())
            seeds = roots[off:off + 8]
            records = {r['seed']: r for r in collect(out / 'campaigns', seeds, checkpoint, model)}
            jobs = []
            for s in seeds:
                baseline = NATURAL / f'campaign-{s}'
                proof = json.loads((Path('.tmp_v1422_phi_cohort_audit_20261201') / baseline.name / 'verification.json').read_text())
                assert proof['all_actual72_inputs_equal'] and sha256(baseline / 'episode.json') == proof['source_record_sha256']
                replay = s == roots[0] or records[s]['normal_cleared'] != proof['normal_cleared']
                jobs.append((out / 'campaigns' / f'campaign-{s}', out / 'audit' / f'campaign-{s}', baseline, checkpoint, replay))
            checks.extend(pool.map(audit, jobs))
            save_json(out / 'progress.json', {'audited': len(checks), 'candidate': sum(x['candidate_clear'] for x in checks),
                'Phi': sum(x['Phi_clear'] for x in checks)})
    identity()
    assert [c['seed'] for c in checks] == roots and all(c['all_controls_decoder_resources_outcomes_equal'] for c in checks)
    assert checks[0]['native_full576_replay'] and all(c['native_full576_replay'] for c in checks if c['candidate_clear'] != c['Phi_clear'])
    result = {'actual_cold_games': len(checks), 'candidate_clears': sum(x['candidate_clear'] for x in checks),
        'Phi_clears': sum(x['Phi_clear'] for x in checks), 'rescues': [x['seed'] for x in checks if x['candidate_clear'] and not x['Phi_clear']],
        'regressions': [x['seed'] for x in checks if x['Phi_clear'] and not x['candidate_clear']], 'checkpoint_sha256': checkpoint_sha,
        'actual_controls': sum(x['controls'] for x in checks), 'actual_interventions': sum(bool(x['active_direction']) for x in checks),
        'native_cold_replays': sum(x['native_full576_replay'] for x in checks), 'all_controls_audited': True, 'all_changed_endings_replayed': True}
    save_json(out / 'verification.json', {**result, 'audits': checks, 'goal_complete': False})
    print('stage5 natural selection', arm, result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--arm', choices=('terminal', 'bounded'), required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args.fit, args.arm, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
