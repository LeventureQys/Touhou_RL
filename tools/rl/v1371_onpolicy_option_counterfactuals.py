"""Real37-way eight-frame probes at sampled learner decision boundaries.

All options commit8f using the deployed scope-exit cancellation rule, then
continue with the current frozen student. This replaces the old held32/Phi96
proxy with actual executed8f/learner96 counterfactual training labels.
"""
import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY as ACTOR_BINARY, RECIPE
from tools.rl.v1103_fork_teacher import BINARY as FORK_BINARY
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v906_logic_rescue import AttachedBranches
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.fork_logic import ForkPhaseEnv
from touhou_rl.training_arena.logic import sha256


class ForkCampaignEnv(ForkPhaseEnv):
    observation_size = 576
    encoder_label = CampaignLogicEnv.encoder_label

    def augment(self, state, short, previous, cooldown, recipe, reply):
        if not risk_active(state):
            return np.r_[short, np.zeros(54, np.float32)]
        other, long, checked = ForkPhaseEnv.observe(self, previous, cooldown, replace(recipe, horizon=32), 3)
        assert other == state and checked['hash'] == reply['hash'] and int(checked['advanced']) == 0
        assert np.array_equal(short[:339], long[:339]) and np.array_equal(short[393:], long[393:])
        return np.r_[short, long[339:393]].astype(np.float32)

    def observe(self, previous, cooldown, recipe, mode=3):
        state, short, reply = ForkPhaseEnv.observe(self, previous, cooldown, recipe, mode)
        return state, self.augment(state, short, previous, cooldown, recipe, reply), reply

    def submit_fast_step(self, action, mask, cooldown, recipe, frames=2, mode=3):
        self.last_action, self.last_recipe = action, recipe
        return ForkPhaseEnv.submit_fast_step(self, action, mask, cooldown, recipe, frames, mode)

    def receive_fast_step(self, ticket):
        state, short, cooldown, info, native = ForkPhaseEnv.receive_fast_step(self, ticket)
        vector = np.r_[short, np.zeros(54, np.float32)] if info['terminated'] else self.augment(state, short, self.last_action, cooldown, self.last_recipe, info['reply'])
        return state, vector, cooldown, info, native


def select_indices(row, d, limit):
    x = d['features']
    after_dying = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
    bombs_after = np.r_[x[1:, 3] * 8, row['final_state']['bombs_remaining']]
    fatal = (((x[:, 8] > .5) | (x[:, 11] > .5)) & after_dying & (bombs_after == 0)) | (d['native_deaths_delta'] > 0)
    eligible = np.flatnonzero(d['option_decision'].astype(bool))
    chosen = set()
    for event in np.flatnonzero(fatal):
        before = eligible[(eligible <= event) & (eligible >= max(2, event - 16))]
        if len(before):
            chosen.update(before[np.linspace(0, len(before) - 1, min(4, len(before))).astype(int)].tolist())
    critical = sorted(chosen)
    if len(critical) > max(1, limit * 3 // 4):
        critical = [critical[i] for i in np.linspace(0, len(critical) - 1, max(1, limit * 3 // 4)).astype(int)]
    # Keep ordinary states too, including trajectories that won. Every chosen
    # state retains all37 outcomes, even when none is safe.
    ordinary = eligible[np.linspace(0, len(eligible) - 1, min(limit, len(eligible))).astype(int)]
    selected = set(critical)
    for i in ordinary:
        if len(selected) >= limit:
            break
        selected.add(int(i))
    return sorted(selected)


def probe_group(parent, template, output, choices, previous, cooldown, model, initial_vector, horizon):
    rows = []
    with ExitStack() as stack:
        for choice in choices:
            env = stack.enter_context(ForkCampaignEnv(parent, template, output / f'option-{choice:02d}'))
            state, vector, _ = env.observe(previous, cooldown, RECIPE)
            assert np.array_equal(vector, initial_vector)
            rows.append({'env': env, 'option_id': choice, 'state': state, 'vector': vector, 'cooldown': cooldown,
                'initial_deaths': state['deaths'], 'initial_bombs': state['bombs_remaining'], 'fatal_at': horizon + 1,
                'remaining': 0, 'option': 0, 'held': -1, 'features': [], 'actions': [], 'deaths_after': [],
                'bombs_after': [], 'status': env.status(), 'done': False, 'cost': 0., 'audio': env.audio})
        with torch.inference_mode():
            for step in range(horizon):
                active = [row for row in rows if not row['done']]
                if not active:
                    break
                tickets = []
                for row in active:
                    vector = torch.from_numpy(row['vector'])
                    prior = model.reference(vector[:522])[0]
                    reference_action = int(prior.argmax())
                    eligible = risk_active(row['state'])
                    if not eligible:
                        row.update(remaining=0, option=0, held=-1)
                    if eligible and row['remaining'] == 0:
                        option = row['option_id'] if step == 0 else int(model.option_logits(vector, prior)[0].argmax())
                        shoot = reference_action // 2 % 2
                        row.update(option=option, remaining=4, held=-1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2)
                    action = reference_action if row['option'] == 0 else row['held']
                    row['actions'].append(action)
                    row['features'].append(row['vector'].copy())
                    if step < 4:
                        row['cost'] -= float(prior.log_softmax(-1)[action])
                    tickets.append(row['env'].submit_fast_step(action, action_mask(action), row['cooldown'], RECIPE, 2))
                for row, ticket in zip(active, tickets):
                    before = row['state']
                    state, vector, cd, info, status = row['env'].receive_fast_step(ticket)
                    fatal = (before['player_state'] in (0, 3) and state['player_state'] == 2 and state['bombs_remaining'] <= 0) or state['deaths'] > row['initial_deaths']
                    if fatal:
                        row['fatal_at'] = min(row['fatal_at'], step)
                    row['deaths_after'].append(state['deaths'])
                    row['bombs_after'].append(state['bombs_remaining'])
                    row.update(state=state, vector=vector, cooldown=cd, status=status, remaining=max(0, row['remaining'] - 1),
                        done=info['terminated'] or status['supervisor'] == 9 or bool(status['retry_menu']))
        for row in rows:
            won = cleared(row['status'], [0, 1, 2, 4, 5, 7])
            row['score'] = [-int(won), row['state']['deaths'] - row['initial_deaths'], int(row['fatal_at'] <= horizon),
                -row['fatal_at'], max(0, row['initial_bombs'] - row['state']['bombs_remaining']), row['cost']]
            row['env'].close()
            row['audio'] = row['env'].audio
            row.pop('env')
    return rows


def independent_case(source_row, arrays, index, case, output):
    with CampaignLogicEnv(ACTOR_BINARY, '/root/v400-data/game', output) as env:
        state, vector, previous, cd = restore(env, source_row, arrays, index)
        for step, action in enumerate(case['actions']):
            assert np.array_equal(vector, case['features'][step]), (index, case['option_id'], step, 'independent576')
            state, vector, cd, info, status = env.fast_step(action, action_mask(action), cd, RECIPE, 2)
            assert state['deaths'] == case['deaths_after'][step] and state['bombs_remaining'] == case['bombs_after'][step]
        differences = {key: [case['state'][key], value] for key, value in state.items() if value != case['state'][key]}
        assert set(differences).issubset({'stage_generation'}), differences
        assert status == case['status']
        env.close()
        return {'option': case['option_id'], 'decisions': len(case['actions']), 'all576_equal': True, 'native_final_equal': True,
            'capture_origin_differences': differences, 'audio': env.audio}


def collect_query(source, row, arrays, index, model, output, horizon):
    output.mkdir(exist_ok=False)
    with CampaignLogicEnv(FORK_BINARY, '/root/v400-data/game', output / 'parent') as parent:
        state, vector, previous, cooldown = restore(parent, row, arrays, index)
        assert risk_active(state) and bool(arrays['option_decision'][index])
        engine = AttachedBranches(parent)
        frozen_hash, frozen_state = engine.hash(), parent.state()
        debug = parent.client.debug()
        assert debug['threads'] == '1' and debug['subthread'] == debug['setupState'] == '0', debug
        template = engine.park()
        results = []
        for begin in range(0, 37, 6):
            results.extend(probe_group(parent, template, output / f'group-{begin:02d}', list(range(begin, min(37, begin + 6))),
                previous, cooldown, model, vector, horizon))
            assert engine.hash() == frozen_hash and parent.state() == frozen_state
        assert len(results) == 37 and [r['option_id'] for r in results] == list(range(37))
        selected = int(arrays['option'][index])
        actual = results[selected]
        boundaries = np.flatnonzero(arrays['option_decision'][index + 1:]) + index + 1
        original_commit = min(4, int(boundaries[0] - index) if len(boundaries) else 4, len(actual['actions']))
        for step in range(original_commit):
            assert actual['actions'][step] == int(arrays['action'][index + step]), (index, step, 'original option control')
            assert np.array_equal(actual['features'][step], arrays['features'][index + step]), (index, step, 'original option input576')
        # Two independently reset ordinary actors replay the actual chosen
        # inputs, covering both the dynamic baseline and a distinct movement.
        checked = [0, selected if selected != 0 else 36]
        independent = [independent_case(row, arrays, index, results[choice], output / f'independent-{choice:02d}') for choice in checked]
        assert engine.hash() == frozen_hash and parent.state() == frozen_state
        parent.close()
        features = np.zeros((37, horizon, 576), np.float32)
        actions = np.full((37, horizon), -1, np.int16)
        lengths = np.array([len(r['actions']) for r in results], np.int64)
        scores = np.asarray([r['score'] for r in results], np.float64)
        for i, result in enumerate(results):
            features[i, :lengths[i]] = result['features']
            actions[i, :lengths[i]] = result['actions']
        np.savez_compressed(output / 'trace.npz', features=features, action=actions, lengths=lengths,
            native_scores=scores, initial_features=vector)
        record = {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
            'source_trajectory_sha256': row['trajectory_sha256'], 'seed': row['seed'], 'source_index': index,
            'original576_equal': True, 'original_selected_option': selected, 'original_commit_decisions_equal': original_commit,
            'origin_frame': int(arrays['frame'][index - 1]), 'trace_sha256': sha256(output / 'trace.npz'),
            'parent_hash_unchanged': True, 'independent_cases': independent, 'parent_audio': parent.audio,
            'cases': [{'option': r['option_id'], 'score': r['score'], 'decisions': len(r['actions']),
                'final_state': r['state'], 'native': r['status'], 'audio': r['audio']} for r in results],
            'scope': 'actual8f same decoder cancellation, then current greedy student until96f; training counterfactuals, not completeNormal capability'}
        save_json(output / 'verification.json', record)
        return vector, scores, record


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    (args.out / 'queries').mkdir()
    torch.set_num_threads(1)
    model = torch.jit.load(str(args.checkpoint)).eval()
    assert model.input_features == 576 and model.option_count == 37
    assert 1 <= args.queries_per_seed <= 16 and args.horizon == 48
    assert all(36740 <= seed <= 36803 for seed in args.seeds)
    save_json(args.out / 'plan.json', {'sources': str(args.source), 'seeds': args.seeds,
        'continuation_checkpoint': str(args.checkpoint), 'continuation_checkpoint_sha256': sha256(args.checkpoint),
        'fork_binary_sha256': sha256(FORK_BINARY), 'actor_binary_sha256': sha256(ACTOR_BINARY),
        'queries_per_seed': args.queries_per_seed, 'options': 37, 'actual_commitment_frames': 8, 'future_frames': 96,
        'independent_actor_replays_per_query': 2, 'selection': 'actual option boundaries preceding fatal events plus ordinary states; include success and failure roots; no validation/dev/final seeds',
        'goal_complete': False})
    xs, scores, records = [], [], []
    for seed in args.seeds:
        source = args.source / f'campaign-{seed}'
        row = json.loads((source / 'episode.json').read_text())
        assert row['seed'] == seed and row['natural_start'] and row['warm_prefix'] is None
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
            arrays = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision', 'native_deaths_delta')}
        indices = select_indices(row, arrays, args.queries_per_seed)
        for index in indices:
            folder = args.out / 'queries' / f'seed-{seed}-row-{index}'
            x, score, record = collect_query(source, row, arrays, index, model, folder, args.horizon)
            xs.append(x)
            scores.append(score)
            records.append({**record, 'verification': str(folder / 'verification.json'), 'verification_sha256': sha256(folder / 'verification.json')})
            save_json(args.out / 'progress.json', {'queries': len(xs), 'native_outcomes': len(xs) * 37})
            print('actual8f option query', seed, index, 'complete', len(xs), 'states', flush=True)
    np.savez_compressed(args.out / 'counterfactuals.npz', features=np.stack(xs), native_scores=np.stack(scores))
    save_json(args.out / 'manifest.json', {'rows': len(xs), 'option_outcomes': len(xs) * 37,
        'features': 576, 'counterfactuals_sha256': sha256(args.out / 'counterfactuals.npz'),
        'continuation_checkpoint_sha256': sha256(args.checkpoint), 'source_roots': args.seeds, 'queries': records,
        'original576_all_equal': True, 'parent_hashes_all_unchanged': True, 'two_independent_current576_replays_per_query': True,
        'scope': 'real onpolicy8f/learner96 action-option training data; no fullNormal counterfactual or final capability claim', 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'source', 'checkpoint'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    p.add_argument('--queries-per-seed', type=int, default=8)
    p.add_argument('--horizon', type=int, default=48)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
