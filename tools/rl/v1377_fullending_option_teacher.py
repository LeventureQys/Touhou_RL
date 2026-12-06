"""Full native ending counterfactuals for37 initial temporal options on real training prefixes."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1254_campaign_fast_rollouts import KEYS
from tools.rl.v1095_private_fork_probe import restore
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared, summary, STAGE_NAMES
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.logic import sha256

EXTRA = ('option', 'remaining_before', 'option_decision', 'reference_action')


def finish(slot, end, checkpoint, mode, temperature):
    env = slot['env']
    success = cleared(slot['status'], slot['visited'])
    if success:
        end = 'normal_clear'
    arrays = {key: value[:slot['count']] for key, value in slot['arrays'].items()}
    arrays['reward'][:] = 0.
    arrays['reward'][-1] = float(success)
    env.close()
    folder = slot['folder']
    np.savez_compressed(folder / 'trajectory.npz', **arrays)
    record = {'seed': slot['seed'], 'mode': mode, 'end': end, 'normal_cleared': success,
        'visited_stages': slot['visited'], 'visited_stage_names': [STAGE_NAMES[i] for i in slot['visited']],
        'frames': env.frames, 'decisions': slot['count'], 'deaths': slot['state']['deaths'],
        'lives': slot['state']['lives_remaining'], 'bombs': slot['state']['bombs_remaining'],
        'reset_state': slot['reset'], 'reset_hash': slot['reset_hash'], 'final_state': slot['state'],
        'final_native_status': slot['status'], 'events': slot['events'], 'audio': env.audio,
        'checkpoint_sha256': sha256(checkpoint), 'reference_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
        'trajectory_sha256': sha256(folder / 'trajectory.npz'), 'recipe': asdict(RECIPE),
        'observation_encoder': env.encoder_label, 'observation_features': 576, 'physical_actions': 72,
        'policy_options': 37, 'commitment_frames': 8, 'decision_frames': 2,
        'decoder': '0=dynamicPhi each2f;1+move*2+bomb=fixedinput8f withPhiShootAtStart;cancel on original scope exit',
        'natural_start': False, 'warm_prefix': slot['warm_prefix'], 'start_stage': slot['start_stage'], 'continues': False,
        'forced_option': slot['forced_option'], 'full_ending_teacher': True,
        'reward_version': 'terminal_fullNormal_1_else0', 'return': float(success), 'bootstrap': 0.,
        'sampling_temperature': temperature, 'sampling_rng_seed': slot['rng_seed'],
        'sampling_algorithm': 'CPU1 single-query option logits; multinomial per episode only at unlocked option boundaries',
        'stochastic_decisions': int(arrays['stochastic'].sum()), 'seconds': time.perf_counter() - slot['started']}
    save_json(folder / 'episode.json', record)
    print('option campaign end', slot['seed'], end, 'frames', env.frames, 'deaths', record['deaths'], flush=True)
    return record


def batch_campaigns(out, seeds, checkpoint, source, source_row, source_arrays, source_index, choices, mode='counterfactual_teacher', temperature=1., cap=180000, start_stages=(7,), *, allow_off_boundary_origin=False):
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    assert model.input_features == 576 and model.option_count == 37 and model.commitment_steps == 4
    assert model.uses_custom_lasers and model.motion_delay_frames == 1
    assert sha256(REFERENCE) == 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
    expected = torch.jit.load(str(REFERENCE)).state_dict()
    assert expected.keys() == model.reference.state_dict().keys()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in expected.items())
    jobs = [(BINARY, '/root/v400-data/game', Path(out) / f'option-{choice:02d}' / f'campaign-{seed}', seed, RECIPE, cap, 134800 + seed, CampaignLogicEnv, source, source_row, source_arrays, source_index, choice, start_stages, allow_off_boundary_origin) for seed, choice in zip(seeds, choices)]
    slots, records = [], []
    try:
        with ThreadPoolExecutor(max_workers=len(jobs)) as pool:
            futures = [pool.submit(initialize, job) for job in jobs]
            errors = []
            for future in futures:
                try:
                    slot = future.result()
                    n = len(slot['arrays']['action'])
                    slot['arrays'].update({key: np.empty(n, np.int64) for key in EXTRA})
                    slot.update(remaining=0, option=0, held_action=-1)
                    slots.append(slot)
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        active = list(slots)
        with torch.inference_mode():
            while active:
                continuing = []
                for slot in active:
                    status = slot['status']
                    if (slot['count'] + slot['warm_prefix']['source_decisions']) % 32 == 0 and (status['supervisor'] == 9 or status['retry_menu']):
                        records.append(finish(slot, 'game_over' if status['retry_menu'] else 'ending_without_verified_clear', checkpoint, mode, temperature))
                    elif slot['env'].frames >= cap:
                        records.append(finish(slot, 'frame_cap', checkpoint, mode, temperature))
                    else:
                        continuing.append(slot)
                active = continuing
                if not active:
                    break
                vectors = torch.from_numpy(np.stack([slot['vector'] for slot in active]))
                prior = model.reference(vectors[:, :522])[0]
                top = prior.topk(2, dim=-1).values
                for i in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                    prior[i] = model.reference(vectors[i, :522])[0]
                actions, options, decisions, before_counts, logps, values, stochastic = [], [], [], [], [], [], []
                for i, slot in enumerate(active):
                    reference_action = int(prior[i].argmax())
                    eligible = risk_active(slot['state'])
                    if not eligible:
                        slot.update(remaining=0, option=0, held_action=-1)
                    choose = eligible and slot['remaining'] == 0
                    logp, value, sampled = 0., 0., False
                    if choose:
                        # Single-query shape fixes both option scores and RNG
                        # semantics, independently of other instances finishing.
                        single_prior = model.reference(vectors[i, :522])[0]
                        logits, estimate = model.option_logits(vectors[i], single_prior)
                        option = slot['forced_option'] if slot['count'] == 0 else int(logits.argmax())
                        value = float(estimate)
                        sampled = mode == 'sample'
                        if sampled:
                            scaled = logits / temperature
                            option = int(torch.multinomial(scaled.softmax(-1), 1, generator=slot['generator']))
                            logp = float(scaled.log_softmax(-1)[option])
                        shoot = (int(single_prior.argmax()) // 2) % 2
                        slot.update(option=option, remaining=4, held_action=-1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2)
                    action = reference_action if slot['option'] == 0 else slot['held_action']
                    actions.append(action)
                    options.append(slot['option'])
                    decisions.append(choose)
                    before_counts.append(slot['remaining'])
                    logps.append(logp)
                    values.append(value)
                    stochastic.append(sampled)
                tickets = [slot['env'].submit_fast_step(action, action_mask(action), slot['cooldown'], RECIPE, min(2, cap - slot['env'].frames)) for slot, action in zip(active, actions)]
                continuing = []
                for i, (slot, action, ticket) in enumerate(zip(active, actions, tickets)):
                    env = slot['env']
                    before = slot['state']
                    vector = slot['vector']
                    state, following, cooldown, info, status = env.receive_fast_step(ticket)
                    died = max(0., state['deaths'] - before['deaths'])
                    spent = max(0., before['bombs_remaining'] - state['bombs_remaining'])
                    changed = int(state['stage'] != before['stage'])
                    data = {'features': vector, 'action': action, 'teacher': -1, 'log_prob': logps[i], 'value': values[i], 'reward': 0.,
                        'mask': action_mask(action), 'frame': env.frames, 'stage': int(before['stage']), 'stochastic': stochastic[i],
                        'native_deaths_delta': died, 'native_bombs_spent': spent, 'native_stage_change': changed,
                        'option': options[i], 'remaining_before': before_counts[i], 'option_decision': decisions[i], 'reference_action': int(prior[i].argmax())}
                    at = slot['count']
                    for key, value in data.items():
                        slot['arrays'][key][at] = value
                    slot.update(count=at + 1, state=state, vector=following, cooldown=cooldown, status=status, remaining=max(0, slot['remaining'] - 1))
                    if status['stage'] != slot['visited'][-1]:
                        slot['visited'].append(status['stage'])
                        slot['events'].append({'frame': env.frames, 'event': 'stage_enter', 'state': dict(state), 'native': dict(status)})
                        save_json(slot['folder'] / 'progress.json', {'frame': env.frames, 'visited': slot['visited']})
                    if info['terminated']:
                        records.append(finish(slot, 'game_over' if status['retry_menu'] else 'engine_exit', checkpoint, mode, temperature))
                    else:
                        continuing.append(slot)
                active = continuing
        return sorted(records, key=lambda row: seeds.index(row['seed']))
    finally:
        for slot in slots:
            if slot['env'].client is not None:
                slot['env'].close()



def initialize(job):
    binary, game, folder, seed, recipe, cap, rng_seed, env_class, source, source_row, d, index, option, start_stages, allow_off_boundary = job
    env = env_class(binary, game, folder)
    try:
        state, vector, previous, cooldown = restore(env, source_row, d, index)
        start_stage = state['stage']
        assert start_stage in start_stages and risk_active(state)
        original_boundary = bool(d['option_decision'][index])
        assert original_boundary or allow_off_boundary
        status = env.status()
        assert not status['practice'] and not status['retries'] and not status['cleared']
        events = [event for event in source_row['events'] if event['frame'] <= env.frames]
        visited = [0] + [event['state']['stage'] for event in events if event['event'] == 'stage_enter']
        route = [0, 1, 2, 4, 5, 7]
        assert visited == route[:route.index(start_stage) + 1]
        n = (cap - env.frames + 1) // 2
        storage = {key: np.empty((n, 576) if key == 'features' else n,
            dtype=np.float32 if key in ('features', 'log_prob', 'value', 'reward', 'native_deaths_delta', 'native_bombs_spent') else np.int64) for key in KEYS}
        prefix = {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
            'source_trajectory_sha256': source_row['trajectory_sha256'], 'source_checkpoint_sha256': source_row['checkpoint_sha256'],
            'source_decisions': index, 'frames': env.frames, 'original576_equal': True,
            'kind': 'actual natural prefix replay, initial option intervention, then frozen greedy student to real ending'}
        if not original_boundary:
            prefix['off_boundary_origin'] = True
        return dict(env=env, folder=Path(folder), seed=seed, state=state, vector=vector, status=status,
            reset=source_row['reset_state'], reset_hash=source_row['reset_hash'], cooldown=cooldown,
            visited=visited, count=0, arrays=storage, events=events, warm_prefix=prefix, start_stage=start_stage,
            forced_option=option, generator=torch.Generator().manual_seed(rng_seed), rng_seed=rng_seed,
            started=time.perf_counter())
    except BaseException:
        env.close()
        raise


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    source = args.source
    row = json.loads((source / 'episode.json').read_text())
    assert 36740 <= row['seed'] < 38000 and row['natural_start'] and row['warm_prefix'] is None
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        d = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision', 'native_deaths_delta')}
    if args.index is None:
        x = d['features']
        dying = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
        hit = (((x[:, 8] > .5) | (x[:, 11] > .5)) & dying) | (d['native_deaths_delta'] > 0)
        events = np.flatnonzero(hit & (d['stage'] == 7))
        assert len(events), 'actual6B failure/hit required for targeted fullending pilot'
        eligible = np.flatnonzero(d['option_decision'].astype(bool) & (d['stage'] == 7) & (x[:, 3] == 0) & (np.arange(len(x)) <= events[-1] - args.lead))
        assert len(eligible)
        index = int(eligible[-1])
    else:
        index = args.index
    assert d['option_decision'][index] and d['stage'][index] == 7
    save_json(args.out / 'plan.json', {'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
        'source_trajectory_sha256': row['trajectory_sha256'], 'source_index': index, 'origin_frame': int(d['frame'][index - 1]),
        'seed': row['seed'], 'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
        'choices': args.choices, 'forced_commitment_frames': 8, 'native_batch': args.batch,
        'continuation': 'same frozen greedy37-option student until real native Ending or gameover; no local96 proxy',
        'prefix': 'actual recorded natural initial resources and every past input; no state/resource writes',
        'scope': 'privileged fullending counterfactual training labels; not independent fullNormal seed success rate', 'goal_complete': False})
    records = []
    for begin in range(0, len(args.choices), args.batch):
        current = args.choices[begin:begin + args.batch]
        records.extend(batch_campaigns(args.out, [row['seed']] * len(current), args.checkpoint, source, row, d, index, current))
        save_json(args.out / 'progress.json', {'completed_options': len(records), 'normal_ending_options': sum(record['normal_cleared'] for record in records)})
    assert len(records) == len(args.choices) and {r['forced_option'] for r in records} == set(args.choices)
    assert all(r['end'] != 'frame_cap' for r in records), 'unfinished branch must not become a fullending label'
    records.sort(key=lambda r: r['forced_option'])
    np.savez_compressed(args.out / 'labels.npz', features=d['features'][index], option=np.array([r['forced_option'] for r in records]),
        normal_clear=np.array([r['normal_cleared'] for r in records], np.float32))
    save_json(args.out / 'results.json', {'episodes': records, 'full_ending_trials': len(records),
        'winning_options': [r['forced_option'] for r in records if r['normal_cleared']],
        'labels_sha256': sha256(args.out / 'labels.npz'), 'scope': 'actual fullremainingNormal fates for37 options from one genuine learner state; not37 fresh seeds or final61/64', 'goal_complete': False})
    print('real fullending temporal counterfactual complete', len(records), 'winning options', [r['forced_option'] for r in records if r['normal_cleared']], flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'checkpoint', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--index', type=int)
    p.add_argument('--lead', type=int, default=4)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--choices', type=int, nargs='+', default=list(range(37)))
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
