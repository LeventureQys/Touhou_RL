"""Extend one4B West8 correction across fixed fit roots and three intervention lead times."""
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
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256
from touhou_rl.v400.teacher.motion import MOVES

NATURAL = Path('.tmp_v1414_phi_training_cohort_20261201/natural')
FIT_SEEDS = (37000, 37001, 37002, 37003, 37004, 37005, 37009, 37023)
ARM_NAMES = ('Phi', 'west8')
FLOATS = ('features', 'native_deaths_delta', 'native_bombs_spent', 'reward')
KEYS = FLOATS + ('action', 'mask', 'frame', 'stage', 'reference_action', 'forced_steps_before')


def prior_actions(model, features):
    logits = model(torch.from_numpy(features[:, :522]))[0]
    top = logits.topk(2, -1).values
    for j in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
        logits[j] = model(torch.from_numpy(features[j, :522]))[0]
    return logits.argmax(-1).numpy()


def restore(env, row, d, index):
    """Prime the actual target-stage reader origin; no writes to game state."""
    assert env.reset(row['seed']) == row['reset_state']
    assert env.reset_reply['hash'] == row['reset_hash']
    stage = int(d['stage'][index])
    entry = int(np.flatnonzero(d['stage'] == stage)[0])
    assert stage in (4, 5) and 2 <= entry < index - 1
    env.sequence(np.repeat(d['mask'][:entry - 1], 2).astype(np.uint16))
    cooldown = round(float(d['features'][entry - 1, 393]) * 32)
    env.observe(int(d['action'][entry - 2]), cooldown, RECIPE)
    state, vector, cooldown, _, status = env.fast_step(int(d['action'][entry - 1]), int(d['mask'][entry - 1]), cooldown, RECIPE, 2)
    event = next(e for e in row['events'] if e['event'] == 'stage_enter' and e['state']['stage'] == stage)
    assert state == event['state'] and status == event['native'] and env.frames == event['frame']
    assert np.array_equal(vector, d['features'][entry])
    masks = np.repeat(d['mask'][entry:index], 2).astype(np.uint16)
    env.sequence(masks[:-2])
    cooldown = round(float(d['features'][index - 1, 393]) * 32)
    env.observe(int(d['action'][index - 2]), cooldown, RECIPE)
    state, vector, cooldown, _, status = env.fast_step(int(d['action'][index - 1]), int(d['mask'][index - 1]), cooldown, RECIPE, 2)
    assert env.frames == int(d['frame'][index - 1]) and np.array_equal(vector, d['features'][index])
    assert cooldown == round(float(d['features'][index, 393]) * 32)
    return state, vector, cooldown, status


def initialize(job):
    folder, row, d, index, arm, forced = job
    env = CampaignLogicEnv(BINARY, '/root/v400-data/game', folder)
    try:
        state, vector, cd, status = restore(env, row, d, index)
        assert status['practice'] == status['retries'] == 0
        count = (180000 - env.frames + 1) // 2
        arrays = {k: np.empty((count, 576) if k == 'features' else count,
            np.float32 if k in FLOATS else np.int64) for k in KEYS}
        events = [e for e in row['events'] if e['frame'] <= env.frames]
        visited = [0] + [e['state']['stage'] for e in events if e['event'] == 'stage_enter']
        return {'folder': folder, 'env': env, 'state': state, 'vector': vector, 'cooldown': cd,
            'status': status, 'origin_state': dict(state), 'origin_status': dict(status),
            'arrays': arrays, 'count': 0, 'arm': arm, 'forced': forced,
            'events': events, 'visited': visited, 'started': time.perf_counter()}
    except BaseException:
        env.close()
        raise


def finish(slot, source, row, index, reason):
    env = slot['env']
    won = cleared(slot['status'], slot['visited'])
    arrays = {k: v[:slot['count']] for k, v in slot['arrays'].items()}
    arrays['reward'][:] = 0
    arrays['reward'][-1] = float(won)
    env.close()
    np.savez_compressed(slot['folder'] / 'trajectory.npz', **arrays)
    record = {'seed': row['seed'], 'arm': slot['arm'], 'forced_action': slot['forced'],
        'initial_forced_frames': 0 if slot['forced'] is None else 8,
        'normal_cleared': won, 'end': 'normal_clear' if won else reason,
        'source': str(source), 'source_record_sha256': sha256(source / 'episode.json'),
        'source_trajectory_sha256': row['trajectory_sha256'], 'source_index': index,
        'origin_frame': int(row['events'][0]['frame']) + index * 2,
        'origin_state': slot['origin_state'], 'origin_native': slot['origin_status'],
        'reset_state': row['reset_state'], 'reset_hash': row['reset_hash'],
        'final_state': slot['state'], 'final_native_status': slot['status'],
        'visited_stages': slot['visited'], 'events': slot['events'],
        'frames': env.frames, 'decisions': slot['count'], 'audio': env.audio,
        'checkpoint_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
        'recipe': asdict(RECIPE), 'natural_start': False, 'source_natural_start': True,
        'continues': False, 'observation_features': 576, 'decision_frames': 2,
        'trajectory_sha256': sha256(slot['folder'] / 'trajectory.npz'),
        'continuation': 'identical frozen e11Phi current-state NN after at most8 initial physical-input frames',
        'sixB_control': 'frozen e11Phi throughout; no additional intervention',
        'seconds': time.perf_counter() - slot['started'], 'goal_complete': False}
    save_json(slot['folder'] / 'episode.json', record)
    print('paired ending', row['seed'], slot['origin_state']['stage'], slot['arm'], won, flush=True)
    return record


def run_state(out, source, row, d, index, model):
    out.mkdir()
    original = int(d['action'][index])
    focus, switches = original // 36, original % 4
    forced = [None, (focus * 9 + MOVES.index((-1, 0))) * 4 + switches]
    save_json(out / 'plan.json', {'seed': row['seed'], 'stage': int(d['stage'][index]), 'source': str(source),
        'source_index': index, 'source_record_sha256': sha256(source / 'episode.json'),
        'source_trajectory_sha256': row['trajectory_sha256'], 'original_clear': row['normal_cleared'],
        'arms': dict(zip(ARM_NAMES, forced)), 'forced_frames': 8, 'hold_focus_shoot_bomb_at_original_first_action': True,
        'selection': 'first actual alive-to-hit transition minus predeclared4/8/16 two-frame decisions',
        'readout': 'actual6B entry resources and eventual fullNormal native ending; all outcomes retained'})
    slots = []
    try:
        jobs = [(out / arm, row, d, index, arm, action) for arm, action in zip(ARM_NAMES, forced)]
        with ThreadPoolExecutor(max_workers=2) as pool:
            errors = []
            for future in [pool.submit(initialize, j) for j in jobs]:
                try:
                    slots.append(future.result())
                except BaseException as error:
                    errors.append(error)
            if errors:
                raise errors[0]
        assert len(slots) == 2
        assert all(s['origin_state'] == slots[0]['origin_state'] and s['origin_status'] == slots[0]['origin_status'] for s in slots)
        records, active = [], list(slots)
        with torch.inference_mode():
            while active:
                continuing = []
                for s in active:
                    status = s['status']
                    if (s['count'] + index) % 32 == 0 and (status['supervisor'] == 9 or status['retry_menu']):
                        records.append(finish(s, source, row, index, 'game_over' if status['retry_menu'] else 'ending_without_verified_clear'))
                    elif s['env'].frames >= 180000:
                        raise RuntimeError('frame cap: no full-ending label may be invented')
                    else:
                        continuing.append(s)
                active = continuing
                if not active:
                    break
                vectors = np.stack([s['vector'] for s in active])
                references = prior_actions(model, vectors)
                actions = [int(s['forced']) if s['forced'] is not None and s['count'] < 4 else int(a) for s, a in zip(active, references)]
                tickets = [s['env'].submit_fast_step(a, action_mask(a), s['cooldown'], RECIPE, 2) for s, a in zip(active, actions)]
                following_slots = []
                for s, a, ref, ticket in zip(active, actions, references, tickets):
                    state, vector, cd, info, status = s['env'].receive_fast_step(ticket)
                    at, before = s['count'], s['state']
                    values = {'features': s['vector'], 'action': a, 'mask': action_mask(a), 'frame': s['env'].frames,
                        'stage': int(before['stage']), 'reference_action': int(ref),
                        'forced_steps_before': max(0, 4 - at) if s['forced'] is not None else 0,
                        'native_deaths_delta': max(0., state['deaths'] - before['deaths']),
                        'native_bombs_spent': max(0., before['bombs_remaining'] - state['bombs_remaining']), 'reward': 0.}
                    for k, value in values.items():
                        s['arrays'][k][at] = value
                    if s['arm'] == 'Phi':
                        j = index + at
                        assert np.array_equal(s['vector'], d['features'][j]), (j, 'original baseline576')
                        assert a == d['action'][j] and values['mask'] == d['mask'][j] and values['frame'] == d['frame'][j]
                    s.update(state=state, vector=vector, cooldown=cd, status=status, count=at + 1)
                    if status['stage'] != s['visited'][-1]:
                        s['visited'].append(status['stage'])
                        s['events'].append({'event': 'stage_enter', 'frame': s['env'].frames, 'state': dict(state), 'native': dict(status)})
                    if info['terminated']:
                        records.append(finish(s, source, row, index, 'engine_exit'))
                    else:
                        following_slots.append(s)
                active = following_slots
        baseline = next(s for s in slots if s['arm'] == 'Phi')
        assert baseline['count'] + index == len(d['action'])
        assert baseline['state'] == row['final_state'] and baseline['status'] == row['final_native_status']
        save_json(out / 'results.json', {'episodes': records, 'all_arms_same_origin_state_and_status': True,
            'original_baseline_all576_actions_frames_and_full_final_exact': True,
            'normal_clears': {x['arm']: x['normal_cleared'] for x in records}, 'goal_complete': False})
        return {'source': str(out), 'seed': row['seed'], 'stage': int(d['stage'][index]),
            'results_sha256': sha256(out / 'results.json'), 'original_clear': row['normal_cleared'],
            'arms': {x['arm']: x['normal_cleared'] for x in records}}
    finally:
        for s in slots:
            if s['env'].client is not None:
                s['env'].close()


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    prior_proof = Path('.tmp_v1509_early_stage_paired_audit_20261202/verification.json')
    prior = json.loads(prior_proof.read_text())
    assert prior['all48_actual_NN_inputs_memory_resources_endings_audited']
    selected = [x for x in prior['arms'] if x['origin_stage'] == 4 and x['arm'] == 'west8']
    assert len(selected) == 4 and all(x['normal_cleared'] for x in selected)
    assert sha256(REFERENCE) == 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
    model = torch.jit.load(str(REFERENCE)).eval()
    sources = ('tools/rl/v1510_west8_timing_endings.py', 'touhou_rl/training_arena/campaign_logic.py',
        'touhou_rl/training_arena/logic.py', 'tools/rl/v1058_terminal_branch_teacher.py')
    closure = {k: sha256(Path(k)) for k in sources}
    plan = {'fit_seeds': list(FIT_SEEDS), 'stage': 4, 'arms': list(ARM_NAMES), 'lead_decisions': [4, 8, 16],
        'frozen_before_new_fates': True, 'states_planned': 24, 'paired_outcomes_planned': 48,
        'new_fullending_branches_planned': 40, 'reused_prior_branches': 8,
        'original_fail_roots': [37000, 37001, 37009, 37023], 'original_win_roots': [37002, 37003, 37004, 37005],
        'prospective_gradient_roots': [37000, 37001, 37002, 37003, 37004, 37009],
        'prospective_training_selection_roots_never_gradient': [37005, 37023],
        'heldout_validation_roots_never_gradient': list(range(37112, 37128)),
        'forced_frames': 8, 'single_change': '4B west8 only, preserve focus/shoot/bomb at original first action; then e11Phi to actual ending',
        'source_sha256': closure, 'prior_pilot_audit_sha256': sha256(prior_proof),
        'checkpoint_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
        'no_internal_dev_final_gradient': True, 'new_gradient_updates': 0, 'new_final_allocation': False, 'goal_complete': False}
    save_json(args.out / 'plan.json', plan)
    entries = []
    for seed in FIT_SEEDS:
        source = NATURAL / f'campaign-{seed}'
        row = json.loads((source / 'episode.json').read_text())
        assert row['natural_start'] and row['warm_prefix'] is None and row['recipe'] == asdict(RECIPE)
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
            d = {k: z[k].copy() for k in ('features', 'action', 'mask', 'frame', 'stage')}
        x = d['features']
        hit = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2] & ((x[:, 8] > .5) | (x[:, 11] > .5))
        for lead in (4, 8, 16):
            assert all(sha256(Path(k)) == h for k, h in closure.items())
            index = int(np.flatnonzero(hit & (d['stage'] == 4))[0]) - lead
            assert d['stage'][index] == 4 and (x[index, 8] > .5 or x[index, 11] > .5)
            if seed in (37000, 37001, 37002, 37003) and lead == 8:
                old = Path(f'.tmp_v1508_early_stage_paired_endings_20261202/seed-{seed}-stage-4')
                old_plan = json.loads((old / 'plan.json').read_text())
                assert old_plan['source_index'] == index and old_plan['source_trajectory_sha256'] == row['trajectory_sha256']
                states = json.loads((old / 'results.json').read_text())
                entry = {'source': str(old), 'seed': seed, 'stage': 4, 'results_sha256': sha256(old / 'results.json'),
                    'original_clear': row['normal_cleared'], 'arms': {k: v for k, v in states['normal_clears'].items() if k in ARM_NAMES},
                    'reused_actual_prior_pair': True}
            else:
                entry = run_state(args.out / f'seed-{seed}-lead-{lead}', source, row, d, index, model)
                entry['reused_actual_prior_pair'] = False
            entry['lead_decisions'] = lead
            entry['source_index'] = index
            entries.append(entry)
            save_json(args.out / 'progress.json', {'completed_states': len(entries), 'entries': entries,
                'new_fullending_branches': sum(not e['reused_actual_prior_pair'] for e in entries) * 2})
    save_json(args.out / 'manifest.json', {'plan': plan, 'states': entries, 'actual_pairs': len(entries),
        'new_fullending_branches': sum(not e['reused_actual_prior_pair'] for e in entries) * 2,
        'all_failures_and_unchanged_kept': True, 'independent_audit_pending': True, 'goal_complete': False})
    print('west8 timing contrasts complete', len(entries), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
