"""Independent action-RNG replicas with unchanged native game seeds and grouped96f decoder."""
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
from tools.rl.v1254_campaign_fast_rollouts import initialize
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared, summary, STAGE_NAMES
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv, risk_active
from touhou_rl.training_arena.logic import sha256

EXTRA = ('option', 'remaining_before', 'fixed_remaining_before', 'option_decision', 'reference_action')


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
        'policy_options': 37, 'greedy_rule': 'Phi_vs_sum36_then_direction_mode', 'decision_temperature': .2, 'commitment_frames': 96, 'constant_frames': 32, 'backup_frames': 64, 'baseline_frames': 2, 'decision_frames': 2,
        'decoder': '0=dynamicPhi2f; nonzero=constant32 then dynamicPhi64; scope exit cancels constant input, remaining backup continues until96f',
        'natural_start': True, 'warm_prefix': None, 'start_stage': 0, 'continues': False,
        'reward_version': 'terminal_fullNormal_1_else0', 'return': float(success), 'bootstrap': 0.,
        'sampling_temperature': temperature, 'sampling_rng_seed': slot['rng_seed'],
        'sampling_algorithm': 'CPU1 single-query option logits; multinomial per episode only at unlocked option boundaries',
        'stochastic_decisions': int(arrays['stochastic'].sum()), 'seconds': time.perf_counter() - slot['started']}
    save_json(folder / 'episode.json', record)
    print('option campaign end', slot['seed'], end, 'frames', env.frames, 'deaths', record['deaths'], flush=True)
    return record


def batch_campaigns(out, seeds, checkpoint, mode='student', temperature=.2, cap=180000, policy_rng_base=134800):
    assert mode in ('student', 'sample')
    assert temperature in (.2, .25) if mode == 'sample' else temperature == .2
    # Only stochastic training may explore more; deterministic evaluation is
    # always the same frozen0.2 Phi-vs-sum36 decision rule.
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint), map_location='cpu').eval()
    assert model.input_features == 576 and model.option_count == 37 and model.commitment_steps == 16 and model.baseline_steps == 1
    assert model.uses_custom_lasers and model.motion_delay_frames == 1
    assert sha256(REFERENCE) == 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
    expected = torch.jit.load(str(REFERENCE)).state_dict()
    assert expected.keys() == model.reference.state_dict().keys()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in expected.items())
    jobs = [(BINARY, '/root/v400-data/game', Path(out) / f'campaign-{seed}', seed, RECIPE, cap, policy_rng_base + seed, CampaignLogicEnv) for seed in seeds]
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
                    slot.update(remaining=0, option=0, held_action=-1, fixed_remaining=0)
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
                actions, options, decisions, before_counts, fixed_counts, logps, values, stochastic = [], [], [], [], [], [], [], []
                for i, slot in enumerate(active):
                    reference_action = int(prior[i].argmax())
                    eligible = risk_active(slot['state'])
                    if not eligible:
                        slot.update(fixed_remaining=0, held_action=-1)
                    if slot['remaining'] == 0:
                        slot.update(option=0, fixed_remaining=0, held_action=-1)
                    choose = eligible and slot['remaining'] == 0
                    logp, value, sampled = 0., 0., False
                    if choose:
                        # Single-query shape fixes both option scores and RNG
                        # semantics, independently of other instances finishing.
                        single_prior = model.reference(vectors[i, :522])[0]
                        logits, estimate = model.option_logits(vectors[i], single_prior)
                        option = int(logits.argmax())
                        if mode == 'student':
                            scaled_group = logits / .2
                            option = int(logits[1:].argmax()) + 1 if torch.logsumexp(scaled_group[1:], 0) > scaled_group[0] else 0
                        value = float(estimate)
                        sampled = mode == 'sample'
                        if sampled:
                            scaled = logits / temperature
                            option = int(torch.multinomial(scaled.softmax(-1), 1, generator=slot['generator']))
                            logp = float(scaled.log_softmax(-1)[option])
                        shoot = (int(single_prior.argmax()) // 2) % 2
                        slot.update(option=option, remaining=model.baseline_steps if option == 0 else 48, fixed_remaining=0 if option == 0 else model.commitment_steps, held_action=-1 if option == 0 else ((option - 1) // 2) * 4 + shoot * 2 + (option - 1) % 2)
                    action = reference_action if slot['fixed_remaining'] == 0 else slot['held_action']
                    actions.append(action)
                    options.append(slot['option'])
                    decisions.append(choose)
                    before_counts.append(slot['remaining'])
                    fixed_counts.append(slot['fixed_remaining'])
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
                        'option': options[i], 'remaining_before': before_counts[i], 'fixed_remaining_before': fixed_counts[i], 'option_decision': decisions[i], 'reference_action': int(prior[i].argmax())}
                    at = slot['count']
                    for key, value in data.items():
                        slot['arrays'][key][at] = value
                    slot.update(count=at + 1, state=state, vector=following, cooldown=cooldown, status=status, remaining=max(0, slot['remaining'] - 1), fixed_remaining=max(0, slot['fixed_remaining'] - 1))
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
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': sha256(args.checkpoint),
        'binary_sha256': sha256(BINARY), 'seeds': args.seeds, 'mode': args.mode, 'batch': args.batch,
        'cap': args.cap, 'native_step_frames': 2, 'greedy_rule': 'Phi_vs_sum36_then_direction_mode', 'decision_temperature': .2, 'sampling_temperature': args.temperature, 'commitment_frames': 96, 'constant_frames': 32, 'backup_frames': 64, 'baseline_frames': 2, 'natural_start': True, 'continues': False,
        'purpose': args.purpose, 'policy_rng_base': args.policy_rng_base, 'source_sha256': sha256(__file__), 'goal_complete': False})
    records = []
    for begin in range(0, len(args.seeds), args.batch):
        records.extend(batch_campaigns(args.out, args.seeds[begin:begin + args.batch], args.checkpoint, args.mode, args.temperature, args.cap, args.policy_rng_base))
        save_json(args.out / 'progress.json', {'summary': summary(records)})
    save_json(args.out / 'results.json', {'episodes': records, 'summary': summary(records), 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--seeds', nargs='+', type=int, required=True)
    p.add_argument('--mode', choices=('student', 'sample'), default='student')
    p.add_argument('--temperature', type=float, default=.2)
    p.add_argument('--policy-rng-base', type=int, default=134800)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--cap', type=int, default=180000)
    p.add_argument('--purpose', default='training benchmark; not final acceptance')
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
