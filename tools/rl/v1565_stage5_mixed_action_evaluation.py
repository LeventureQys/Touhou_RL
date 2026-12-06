"""Evaluate the four-action stage-five decoder from natural starts."""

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
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v1254_campaign_fast_rollouts import initialize
from tools.rl.v1508_early_stage_paired_endings import NATURAL, prior_actions
from tools.rl.v1541_west8_trigger_endings import GAME, identity
from tools.rl.v1552_stage5_natural_evaluation import load
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256

NAMES = ('Phi', 'north8', 'west8', 'hold8', 'bomb8')


def physical_choice(choice, ref, obs=None):
    if choice == 3:
        return ref
    if choice == 4:
        return ref | 1
    if choice == 5:
        assert obs is not None
        first = ref // 36 * 9
        risk = obs[339:393].reshape(18, 3)[first:first + 9].copy()
        score = risk[:, 0] * 16 - RECIPE.aim * risk[:, 1] * 448 - .12 * risk[:, 2]
        score[ref // 4 - first] = -np.inf
        return (first + int(score.argmax())) * 4 + ref % 4
    assert choice in (1, 2)
    return (ref // 36 * 9 + (1 if choice == 1 else 7)) * 4 + ref % 4


def finish(slot, checkpoint, option_names=NAMES):
    state = slot['state']
    native = slot['status']
    assert native['supervisor'] == 9 or native['retry_menu']
    won = cleared(native, slot['visited'])
    arrays = {k: v[:slot['count']] for k, v in slot['arrays'].items()}
    arrays['reward'][:] = 0
    arrays['reward'][-1] = float(won)
    env = slot['env']
    env.close()
    folder = slot['folder']
    np.savez_compressed(folder / 'trajectory.npz', **arrays)
    row = {'seed': slot['seed'], 'normal_cleared': won, 'natural_start': True, 'continues': False,
        'start_stage': 0, 'reset_state': slot['reset'], 'reset_hash': slot['reset_hash'], 'visited_stages': slot['visited'],
        'events': slot['events'], 'final_state': state, 'final_native_status': native, 'audio': env.audio,
        'active_option': slot['chosen'], 'checkpoint_sha256': sha256(checkpoint), 'reference_sha256': sha256(REFERENCE),
        'binary_sha256': sha256(BINARY), 'recipe': asdict(RECIPE), 'trajectory_sha256': sha256(folder / 'trajectory.npz'),
        'decisions': slot['count'], 'frames': env.frames, 'decoder': 'one stage5 PS0 eight-frame macro, else dynamic Phi',
        'action_names': option_names, 'native_decision_frames': 2}
    save_json(folder / 'episode.json', row)
    print('stage5 mixed native ending', slot['seed'], won, option_names[slot['chosen']], flush=True)
    return row


def collect(out, seeds, checkpoint, model, option_names=NAMES, initial_stage5_steps=0):
    slots, raw = [], []
    jobs = [(BINARY, GAME, out / f'campaign-{seed}', seed, RECIPE, 180000, seed, CampaignLogicEnv) for seed in seeds]
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            errors = []
            for f in [pool.submit(initialize, j) for j in jobs]:
                try:
                    s = f.result()
                    capacity = len(s['arrays']['action'])
                    s['arrays'].update({k: np.empty(capacity, np.int64) for k in ('reference_action', 'option_choice', 'remaining_before')})
                    s.update(chosen=0, held=-1, hold=0, previous=2, stage5_steps=0)
                    slots.append(s)
                except Exception as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        active = slots[:]
        with torch.inference_mode():
            while active:
                pending = []
                for s in active:
                    native = s['status']
                    if s['count'] % 32 == 0 and (native['supervisor'] == 9 or native['retry_menu']):
                        raw.append(finish(s, checkpoint, option_names))
                    else:
                        assert s['env'].frames < 180000
                        pending.append(s)
                active = pending
                if not active:
                    break
                refs = prior_actions(model.reference, np.stack([s['vector'] for s in active]))
                actions, options = [], []
                for s, ref in zip(active, refs):
                    option = 0
                    if s['state']['stage'] != 5:
                        s['hold'] = 0
                    elif not s['chosen'] and s['state']['player_state'] == 0 and s['stage5_steps'] >= initial_stage5_steps:
                        vector = torch.from_numpy(s['vector'])
                        logits = model.reference(vector[:522])[0]
                        option = int(model.decide(vector, logits, torch.tensor(s['previous']))[2])
                        if option:
                            assert 0 < option < len(option_names)
                            s.update(chosen=option, hold=4, held=physical_choice(option, int(ref), s['vector']))
                    options.append(option)
                    actions.append(s['held'] if s['hold'] else int(ref))
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2) for s, a in zip(active, actions)]
                following = []
                for s, ref, a, option, ticket in zip(active, refs, actions, options, tickets):
                    state, vector, cd, event, native = s['env'].receive_fast_step(ticket)
                    before = s['state']
                    data = {'features': s['vector'], 'mask': action_mask(a), 'action': a, 'stage': before['stage'],
                        'frame': s['env'].frames, 'reference_action': int(ref), 'option_choice': option,
                        'remaining_before': s['hold'], 'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining']),
                        'native_stage_change': int(state['stage'] != before['stage']), 'reward': 0., 'teacher': -1,
                        'log_prob': 0., 'value': 0., 'stochastic': 0}
                    for k, v in data.items():
                        s['arrays'][k][s['count']] = v
                    s.update(state=state, vector=vector, cooldown=cd, status=native, count=s['count'] + 1,
                        previous=a, hold=max(0, s['hold'] - 1), stage5_steps=s['stage5_steps'] + int(before['stage'] == 5))
                    if native['stage'] != s['visited'][-1]:
                        s['visited'].append(native['stage'])
                        s['events'].append({'event': 'stage_enter', 'frame': s['env'].frames, 'state': dict(state), 'native': dict(native)})
                    if event['terminated']:
                        raw.append(finish(s, checkpoint, option_names))
                    else:
                        following.append(s)
                active = following
        return raw
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


def audit(job, option_names=NAMES, initial_stage5_steps=0, hold_requires_bomb=True):
    source, out, baseline, checkpoint, replay, *archives = job
    row = json.loads((source / 'episode.json').read_text())
    phi = json.loads((baseline / 'episode.json').read_text())
    assert row['checkpoint_sha256'] == sha256(checkpoint) and row['reference_sha256'] == sha256(REFERENCE)
    assert row['binary_sha256'] == sha256(BINARY)
    width = 576
    if archives:
        archive, = archives
        assert archive['seed'] == row['seed'] == phi['seed'] and archive['record_sha256'] == sha256(baseline / 'episode.json')
        assert archive['reward_recomputed'] and archive['native_flags_valid'] and archive['normal_cleared'] == phi['normal_cleared']
        assert phi['checkpoint_sha256'] == sha256(REFERENCE) and phi['warm_prefix'] is None and phi['start_stage'] == 0
        assert phi['observation_features'] == 522 and phi['decision_frames'] == 2
        width = 522
    else:
        assert phi['binary_sha256'] == sha256(BINARY)
    assert row['recipe'] == phi['recipe'] == asdict(RECIPE)
    assert row['natural_start'] and row['start_stage'] == 0 and not row['continues']
    assert tuple(row['action_names']) == option_names
    assert row['reset_state'] == phi['reset_state'] and row['reset_hash'] == phi['reset_hash']
    assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert all(all(f[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for f in row['audio'])
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    assert sha256(baseline / 'trajectory.npz') == phi['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
        x, d = z['features'], {k: z[k] for k in z.files if k != 'features'}
    model = load(checkpoint)
    with torch.inference_mode():
        ref = np.concatenate([prior_actions(model.reference, v) for v in np.array_split(x, (len(x) + 255) // 256)])
        act, option, hold = ref.copy(), np.zeros(len(x), dtype=np.int64), np.zeros(len(x), dtype=np.int64)
        chosen_at = None
        stage5 = np.flatnonzero(d['stage'] == 5)[initial_stage5_steps:]
        for i in stage5[x[stage5, 8] > .5]:
            obs = torch.from_numpy(x[i])
            previous = int(ref[i - 1]) if i else 2
            picked = int(model.decide(obs, model.reference(obs[:522])[0], torch.tensor(previous))[2])
            if not picked:
                continue
            assert 0 < picked < len(option_names)
            chosen_at = int(i)
            option[i] = picked
            original = int(ref[i])
            if picked in (3, 4):
                if hold_requires_bomb:
                    assert model.include_static
                if picked == 4 or hold_requires_bomb:
                    assert x[i, 3] > 0 and x[i, 393] == 0 and original % 2 == previous % 2 == 0
                forced = original | int(picked == 4)
            elif picked == 5:
                risk = x[i, 339:393].reshape(18, 3)
                utility = risk[:, 0] * 16 - RECIPE.aim * risk[:, 1] * 448 - .12 * risk[:, 2]
                first = original // 36 * 9
                alternatives = (m for m in range(first, first + 9) if m != original // 4)
                best = max(alternatives, key=lambda m: float(utility[m]))
                forced = best * 4 + original % 4
            else:
                offset = 1 if picked == 1 else 7
                forced = (original // 36 * 9 + offset) * 4 + (original & 3)
            for j in range(i, min(i + 4, len(x))):
                if d['stage'][j] != 5:
                    break
                act[j], hold[j] = forced, 4 - (j - i)
            break
    assert np.array_equal(ref, d['reference_action']) and np.array_equal(act, d['action'])
    assert np.array_equal(option, d['option_choice']) and np.array_equal(hold, d['remaining_before'])
    assert np.array_equal(d['mask'], [action_mask(int(a)) for a in act])
    assert np.array_equal(act[d['stage'] != 5], ref[d['stage'] != 5])
    assert row['active_option'] == int(option.max()) and len(x) == row['decisions']
    assert np.array_equal(d['frame'], 2 * np.arange(1, len(x) + 1)) and row['frames'] == int(d['frame'][-1])
    final = row['final_state']
    deaths = np.maximum(0., np.r_[x[1:, 5] * 4, final['deaths']] - x[:, 5] * 4)
    bombs = np.maximum(0., x[:, 3] * 8 - np.r_[x[1:, 3] * 8, final['bombs_remaining']])
    rewards = np.zeros(len(x), np.float32)
    rewards[-1] = row['normal_cleared']
    assert np.allclose(deaths, d['native_deaths_delta'], rtol=0, atol=1e-6)
    assert np.allclose(bombs, d['native_bombs_spent'], rtol=0, atol=1e-6) and np.array_equal(rewards, d['reward'])
    with np.load(baseline / 'trajectory.npz', allow_pickle=False) as z:
        original, original_features = z['action'], z['features']
        assert original_features.shape == (len(original), width)
        n = min(len(act), len(original))
        differing = np.flatnonzero(act[:n] != original[:n])
        first = int(differing[0]) if len(differing) else None
        if first is None:
            assert np.array_equal(act, original) and np.array_equal(x[:, :width], original_features)
            assert final == phi['final_state'] and row['final_native_status'] == phi['final_native_status']
        else:
            assert np.array_equal(x[:first + 1, :width], original_features[:first + 1])
    out.mkdir()
    result = {'seed': row['seed'], 'candidate_clear': row['normal_cleared'], 'Phi_clear': phi['normal_cleared'],
        'source': str(source), 'episode_sha256': sha256(source / 'episode.json'), 'controls': len(x),
        'active_option': row['active_option'], 'first_divergence': first, 'trigger_index': chosen_at,
        'all_actions_masks_resources_and_endings_audited': True, 'all_other_stages_Frozen_Phi': True, 'native_replayed': False,
        'audited_baseline_observation_width': width}
    if replay:
        with CampaignLogicEnv(BINARY, GAME, out / 'engine') as env:
            assert env.reset(row['seed']) == row['reset_state'] and env.reset_reply['hash'] == row['reset_hash']
            state, vector, _ = env.observe(2, 0, RECIPE)
            cooldown = 0
            for i in range(len(x)):
                assert np.array_equal(vector, x[i]), i
                state, vector, cooldown, _, native = env.fast_step(int(act[i]), int(d['mask'][i]), cooldown, RECIPE, 2)
            assert state == final and native == row['final_native_status']
            env.close()
            result.update(native_replayed=True, replay_audio=env.audio)
    save_json(out / 'verification.json', result)
    return result


def main(fit, arm, out):
    identity()
    train = json.loads((fit / 'verification.json').read_text())
    plan = json.loads((fit / 'plan.json').read_text())
    assert train['plan_sha256'] == sha256(fit / 'plan.json')
    assert train['number_outcomes_used'] > 0
    assert train['number_outcomes_used'] + train['unknown_outcomes_excluded'] == 4 * len(plan['training_origin_seeds'])
    peers = {mode: fit / mode / 'policy.ts' for mode in ('mixed', 'motion_mask')}
    checkpoint = peers[arm]
    models = {mode: torch.jit.load(str(file)).eval() for mode, file in peers.items()}
    for mode, file in peers.items():
        assert sha256(file) == train['measured_origin_diagnostics'][mode]['checkpoint_sha256']
        assert models[mode].include_static == (mode == 'mixed')
    expected = models['motion_mask'].state_dict()
    assert all(torch.equal(v, models['mixed'].state_dict()[k]) for k, v in expected.items())
    orig = torch.jit.load(str(REFERENCE)).eval()
    assert all(torch.equal(v, models[arm].reference.state_dict()[k]) for k, v in orig.state_dict().items())
    frozen = sha256(checkpoint)
    seeds = plan['selection_roots_never_gradient']
    assert len(seeds) == len(set(seeds)) == 14 and set(seeds).isdisjoint(plan['training_roots'])
    out.mkdir(exist_ok=False)
    (out / 'audit').mkdir()
    shutil.copy2(__file__, out / Path(__file__).name)
    trainer = ('tools/rl/v1569_stage5_coverage_refit.py' if 'initial_training_state_sha256' in plan
        else 'tools/rl/v1564_stage5_mixed_action_learning.py')
    assert sha256(trainer) == plan['source_sha256']
    paths = (Path(__file__).relative_to(ROOT).as_posix(), trainer,
        'tools/rl/v1254_campaign_fast_rollouts.py', 'tools/rl/v1508_early_stage_paired_endings.py',
        'touhou_rl/training_arena/logic.py', 'touhou_rl/training_arena/campaign_logic.py')
    closure = {path: sha256(path) for path in paths}
    save_json(out / 'plan.json', {'seeds': seeds, 'mode': arm, 'checkpoint_sha256': frozen,
        'training_proof_sha256': sha256(fit / 'verification.json'), 'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy',
        'shared_export_tensor_identity_verified': True, 'never_gradients': True})
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as auditors:
        for off in range(0, len(seeds), 8):
            assert sha256(checkpoint) == frozen and all(sha256(p) == digest for p, digest in closure.items())
            group = seeds[off:off + 8]
            result = {r['seed']: r for r in collect(out / 'campaigns', group, checkpoint, models[arm])}
            jobs = []
            for seed in group:
                folder = NATURAL / f'campaign-{seed}'
                proof = json.loads((Path('.tmp_v1422_phi_cohort_audit_20261201') / folder.name / 'verification.json').read_text())
                assert proof['source_record_sha256'] == sha256(folder / 'episode.json') and proof['all_actual72_inputs_equal']
                replay = seed == seeds[0] or result[seed]['normal_cleared'] != proof['normal_cleared']
                jobs.append((out / 'campaigns' / folder.name, out / 'audit' / folder.name, folder, checkpoint, replay))
            checks.extend(auditors.map(audit, jobs))
            save_json(out / 'progress.json', {'audited': len(checks), 'candidate': sum(r['candidate_clear'] for r in checks),
                'Phi': sum(r['Phi_clear'] for r in checks)})
    identity()
    assert [r['seed'] for r in checks] == seeds and checks[0]['native_replayed']
    assert all(r['native_replayed'] for r in checks if r['candidate_clear'] != r['Phi_clear'])
    report = {'candidate_clears': sum(r['candidate_clear'] for r in checks), 'Phi_clears': sum(r['Phi_clear'] for r in checks),
        'actual_natural_games': len(checks), 'rescues': [r['seed'] for r in checks if r['candidate_clear'] and not r['Phi_clear']],
        'regressions': [r['seed'] for r in checks if r['Phi_clear'] and not r['candidate_clear']],
        'interventions_by_action': {name: sum(r['active_option'] == i for r in checks) for i, name in enumerate(NAMES)},
        'actual_controls': sum(r['controls'] for r in checks), 'native_replays': sum(r['native_replayed'] for r in checks),
        'checkpoint_sha256': frozen, 'all_actual_controls_audited': True, 'all_changed_endings_replayed': True}
    save_json(out / 'verification.json', {**report, 'audits': checks, 'goal_complete': False})
    print('stage5 mixed full natural panel', arm, report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--arm', choices=('mixed', 'motion_mask'), required=True)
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
