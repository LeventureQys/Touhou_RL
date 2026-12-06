"""Native37-option campaigns with the original32-step terminal polling cadence."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1254_campaign_fast_rollouts import initialize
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
        'natural_start': True, 'warm_prefix': None, 'start_stage': 0, 'continues': False,
        'reward_version': 'terminal_fullNormal_1_else0', 'return': float(success), 'bootstrap': 0.,
        'sampling_temperature': temperature, 'sampling_rng_seed': slot['rng_seed'],
        'sampling_algorithm': 'CPU1 single-query option logits; multinomial per episode only at unlocked option boundaries',
        'stochastic_decisions': int(arrays['stochastic'].sum()), 'seconds': time.perf_counter() - slot['started']}
    if slot.get('late_defer_frames', 8) != 8:
        record['late_defer_frames'] = slot['late_defer_frames']
    if slot.get('fixed_current_frames', 8) != 8:
        record['fixed_current_frames'] = slot['fixed_current_frames']
        record['decoder'] += '; 6B fixed current Phi action holds up to32f'
    if slot.get('stage5_state3_ages'):
        record['stage5_state3_ages'] = list(slot['stage5_state3_ages'])
        limit = slot['state3_max_commits']
        record['decoder'] += f'; stage5 state3 zero Bomb uses first observed occurrence of each clock, up to {limit} fixed moves'
        if limit != 1:
            record['state3_max_commits'] = limit
    if slot.get('state3_history_steps'):
        record['state3_history_steps'] = slot['state3_history_steps']
    if slot.get('uses_state3_followup'):
        record['uses_state3_followup'] = True
    save_json(folder / 'episode.json', record)
    print('option campaign end', slot['seed'], end, 'frames', env.frames, 'deaths', record['deaths'], flush=True)
    return record


def batch_campaigns(out, seeds, checkpoint, mode='student', temperature=1., cap=180000, *, late_defer_frames=8, fixed_current_frames=8):
    assert late_defer_frames in (2, 8) and fixed_current_frames in (8,32)
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    assert model.input_features == 576 and model.option_count == 37 and model.commitment_steps == 4
    assert model.uses_custom_lasers and model.motion_delay_frames == 1
    state3_ages = tuple(getattr(model,'stage5_state3_ages',[]))
    state3_max_commits = int(getattr(model,'state3_max_commits',1))
    history_steps = int(getattr(model,'state3_history_steps',0))
    uses_state3_followup = bool(getattr(model,'uses_state3_followup',False))
    assert history_steps>=0 and (not history_steps or state3_ages)
    assert state3_max_commits in (1,2) and (state3_max_commits==1 or len(state3_ages)>=state3_max_commits)
    assert not uses_state3_followup or (history_steps and state3_max_commits == 2)
    if state3_ages:
        assert tuple(sorted(set(state3_ages))) == state3_ages and state3_ages[0] >= 0
        assert mode == 'student'
    assert sha256(REFERENCE) == 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
    expected = torch.jit.load(str(REFERENCE)).state_dict()
    assert expected.keys() == model.reference.state_dict().keys()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in expected.items())
    jobs = [(BINARY, '/root/v400-data/game', Path(out) / f'campaign-{seed}', seed, RECIPE, cap, 134800 + seed, CampaignLogicEnv) for seed in seeds]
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
                    slot.update(remaining=0, option=0, held_action=-1, late_defer_frames=late_defer_frames,
                                fixed_current_frames=fixed_current_frames)
                    if state3_ages:
                        slot['arrays']['state3_age'] = np.empty(n,np.int64)
                        slot.update(stage5_state3_ages=state3_ages,state3_age=-1,state3_seen=set(),
                                    state3_commits=0,state3_max_commits=state3_max_commits,state3_holding=False)
                    if history_steps:
                        slot['arrays']['stage5_elapsed_decisions'] = np.empty(n,np.int64)
                        slot.update(state3_history_steps=history_steps,stage5_entry_index=-1,stage5_elapsed_decisions=-1,
                                    uses_state3_followup=uses_state3_followup)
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
                    if slot['count'] % 32 == 0 and (status['supervisor'] == 9 or status['retry_menu']):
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
                    if history_steps:
                        if slot['state']['stage']==5:
                            if slot['stage5_entry_index']<0:
                                slot['stage5_entry_index'] = slot['count']
                            slot['stage5_elapsed_decisions'] = slot['count']-slot['stage5_entry_index']
                        else:
                            slot.update(stage5_entry_index=-1,stage5_elapsed_decisions=-1)
                    query_state3 = False
                    if state3_ages:
                        state = slot['state']
                        scope = state['stage']==5 and state['player_state']==3 and state['bombs_remaining']==0
                        if scope:
                            slot['state3_age'] += 1
                            age = slot['state3_age']
                            if not slot['state3_holding']:
                                slot['remaining'] = 0
                            query_state3 = (age in state3_ages and age not in slot['state3_seen']
                                            and slot['state3_commits']<state3_max_commits)
                            eligible = query_state3 or slot['state3_holding']
                        else:
                            slot['state3_age'] = -1
                            if slot['state3_holding']:
                                slot.update(remaining=0,option=0,held_action=-1,state3_holding=False)
                    if not eligible:
                        slot.update(remaining=0, option=0, held_action=-1)
                    choose = eligible and slot['remaining'] == 0
                    logp, value, sampled = 0., 0., False
                    if choose:
                        # Single-query shape fixes both option scores and RNG
                        # semantics, independently of other instances finishing.
                        single_prior = model.reference(vectors[i, :522])[0]
                        if query_state3:
                            slot['state3_seen'].add(age)
                            if history_steps:
                                elapsed = slot['stage5_elapsed_decisions']
                                lag = slot['count']-min(history_steps,elapsed)
                                previous = vectors[i] if lag==slot['count'] else torch.from_numpy(slot['arrays']['features'][lag])
                                if uses_state3_followup and slot['state3_commits']:
                                    logits, estimate = model.state3_followup_logits(vectors[i],single_prior,age,elapsed,previous)
                                else:
                                    logits, estimate = model.state3_context_logits(vectors[i],single_prior,age,elapsed,previous)
                            else:
                                logits, estimate = model.state3_logits(vectors[i],single_prior,age)
                        else:
                            logits, estimate = model.option_logits(vectors[i], single_prior)
                        option = int(logits.argmax())
                        value = float(estimate)
                        sampled = mode == 'sample'
                        if sampled:
                            scaled = logits / temperature
                            option = int(torch.multinomial(scaled.softmax(-1), 1, generator=slot['generator']))
                            logp = float(scaled.log_softmax(-1)[option])
                        shoot = (int(single_prior.argmax()) // 2) % 2
                        held = -1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2
                        hold = 4
                        if query_state3:
                            assert option==0 or option%2==1
                            slot['state3_holding'] = option>0
                            slot['state3_commits'] += int(option>0)
                            hold = 4 if option else 1
                        if slot['state']['stage'] == 7:
                            if option == 0:
                                hold = late_defer_frames // 2
                            elif option % 2 and held == reference_action:
                                hold = fixed_current_frames // 2
                        slot.update(option=option, remaining=hold, held_action=held)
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
                    if state3_ages:
                        data['state3_age'] = slot['state3_age']
                    if history_steps:
                        data['stage5_elapsed_decisions'] = slot['stage5_elapsed_decisions']
                    at = slot['count']
                    for key, value in data.items():
                        slot['arrays'][key][at] = value
                    slot.update(count=at + 1, state=state, vector=following, cooldown=cooldown, status=status, remaining=max(0, slot['remaining'] - 1))
                    if state3_ages and slot['remaining']==0:
                        slot['state3_holding'] = False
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


def main(args):
    late_defer_frames = getattr(args, 'late_defer_frames', 8)
    fixed_current_frames = getattr(args, 'fixed_current_frames', 8)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
        'binary_sha256': sha256(BINARY), 'seeds': args.seeds, 'mode': args.mode, 'batch': args.batch,
        'cap': args.cap, 'native_step_frames': 2, 'commitment_frames': 8, 'late_defer_frames': late_defer_frames,
        'fixed_current_frames': fixed_current_frames,
        'natural_start': True, 'continues': False,
        'purpose': args.purpose, 'source_sha256': sha256(__file__), 'goal_complete': False})
    records = []
    for begin in range(0, len(args.seeds), args.batch):
        records.extend(batch_campaigns(args.out, args.seeds[begin:begin + args.batch], args.checkpoint, args.mode,
                                       args.temperature, args.cap, late_defer_frames=late_defer_frames,
                                       fixed_current_frames=fixed_current_frames))
        save_json(args.out / 'progress.json', {'summary': summary(records)})
    save_json(args.out / 'results.json', {'episodes': records, 'summary': summary(records), 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--mode', choices=('student', 'sample'), default='student')
    p.add_argument('--temperature', type=float, default=1.)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--cap', type=int, default=180000)
    p.add_argument('--late-defer-frames', type=int, choices=(2, 8), default=8)
    p.add_argument('--fixed-current-frames', type=int, choices=(8, 32), default=8)
    p.add_argument('--purpose', default='training benchmark; not final acceptance')
    args = p.parse_args()
    os.environ['SDL_AUDIODRIVER']='dummy'
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
