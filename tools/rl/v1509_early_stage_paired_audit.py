"""Audit all recorded one-shot4B/5 interventions and two native suffixes per state."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import json
import multiprocessing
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
from tools.rl.v1508_early_stage_paired_endings import forced_schedule, restore
from tools.rl.v904_logic_learning import action_mask, save_json
from tools.rl.v912_normal_campaign import cleared
from touhou_rl.training_arena.campaign_logic import CampaignLogicEnv
from touhou_rl.training_arena.logic import sha256


@lru_cache(maxsize=1)
def source_arrays(source):
    with np.load(Path(source) / 'trajectory.npz', allow_pickle=False) as z:
        return {key: z[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage')}


@lru_cache(maxsize=1)
def reference():
    torch.set_num_threads(1)
    return torch.jit.load(str(REFERENCE)).eval()


def audit(job):
    folder, out, replay = Path(job[0]), Path(job[1]), job[2]
    out.mkdir()
    row = json.loads((folder / 'episode.json').read_text())
    assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
    assert row['checkpoint_sha256'] == sha256(REFERENCE) and row['binary_sha256'] == sha256(BINARY)
    assert row['recipe'] == asdict(RECIPE) and not row['natural_start'] and row['source_natural_start']
    assert not row['continues'] and row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
    assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
    assert all(all(cfg[k] == 0 for k in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for cfg in row['audio'])
    source = Path(row['source'])
    original = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'episode.json') == row['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == row['source_trajectory_sha256'] == original['trajectory_sha256']
    d = source_arrays(str(source))
    index = row['source_index']
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
        actual = {k: z[k].copy() for k in z.files}
    x, n = actual['features'], len(actual['features'])
    assert np.array_equal(x[0], d['features'][index])
    assert row['origin_frame'] == int(d['frame'][index - 1]) == row['origin_state']['frame']
    assert np.all(np.diff(np.r_[row['origin_frame'], actual['frame']]) == 2)
    assert row['frames'] == int(actual['frame'][-1]) and row['decisions'] == n
    model = reference()
    parts = []
    with torch.inference_mode():
        for begin in range(0, n, 256):
            xx = torch.from_numpy(x[begin:begin + 256, :522])
            logits = model(xx)[0]
            top = logits.topk(2, -1).values
            for j in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                logits[j] = model(xx[j])[0]
            parts.append(logits.argmax(-1).numpy())
    priors = np.concatenate(parts)
    assert np.array_equal(priors, actual['reference_action'])
    actions = priors.copy()
    memory = np.zeros(n, np.int64)
    schedule = forced_schedule(row.get('forced_segments', row['forced_action']))
    if schedule:
        assert row['initial_forced_frames'] == 2 * len(schedule)
        count = min(n, len(schedule))
        actions[:count] = schedule[:count]
        memory[:count] = np.arange(len(schedule), len(schedule) - count, -1)
    else:
        assert row['arm'] == 'Phi' and row['initial_forced_frames'] == 0
    assert np.array_equal(actions, actual['action']) and np.array_equal(memory, actual['forced_steps_before'])
    assert np.array_equal(np.array([action_mask(a) for a in actions]), actual['mask'])
    final = row['final_state']
    died = np.maximum(0., np.r_[x[1:, 5] * 4, final['deaths']] - x[:, 5] * 4)
    spent = np.maximum(0., x[:, 3] * 8 - np.r_[x[1:, 3] * 8, final['bombs_remaining']])
    assert np.allclose(actual['native_deaths_delta'], died, rtol=0, atol=1e-6)
    assert np.allclose(actual['native_bombs_spent'], spent, rtol=0, atol=1e-6)
    rewards = np.zeros(n, np.float32)
    rewards[-1] = float(row['normal_cleared'])
    assert np.array_equal(rewards, actual['reward'])
    baseline_exact = False
    if row['arm'] == 'Phi':
        for key in ('features', 'action', 'mask', 'frame', 'stage'):
            assert np.array_equal(actual[key], d[key][index:]), key
        assert final == original['final_state'] and row['final_native_status'] == original['final_native_status']
        baseline_exact = True
    entry6 = next((e for e in row['events'] if e['event'] == 'stage_enter' and e['state']['stage'] == 7), None)
    result = {'source': str(folder), 'episode_sha256': sha256(folder / 'episode.json'),
        'seed': row['seed'], 'origin_stage': row['origin_state']['stage'], 'arm': row['arm'],
        'normal_cleared': row['normal_cleared'], 'original_clear': original['normal_cleared'],
        'decisions': n, 'physical_changes_vs_current_Phi': int(np.count_nonzero(actions != priors)),
        'origin_state': row['origin_state'], 'origin_native': row['origin_native'],
        'all_NN_actions_masks_memory_rewards_equal': True, 'baseline_exact_source_suffix': baseline_exact,
        'entry6B': {k: entry6['state'][k] for k in ('frame', 'lives_remaining', 'bombs_remaining', 'deaths')} if entry6 else None,
        'native_full576_replayed': False, 'goal_complete': False}
    if replay:
        with CampaignLogicEnv(BINARY, '/root/v400-data/game', out / 'engine') as env:
            state, vector, cd, status = restore(env, original, d, index)
            assert state == row['origin_state'] and status == row['origin_native']
            for i in range(n):
                assert np.array_equal(vector, x[i]), (i, 'actual576 native suffix replay')
                state, vector, cd, _, status = env.fast_step(int(actions[i]), int(actual['mask'][i]), cd, RECIPE, 2)
            assert state == final and status == row['final_native_status']
            env.close()
            result.update(native_full576_replayed=True, full_final_state_status_equal=True, replay_audio=env.audio)
    save_json(out / 'verification.json', result)
    print('paired independent audit', row['seed'], row['origin_state']['stage'], row['arm'], row['normal_cleared'], flush=True)
    return result


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'source': str(args.source), 'all48_actual_inputs_required': True,
        'full576_replays_per_state': 2, 'replay_selection': 'baseline plus first changed ending if any, otherwise north8',
        'all_outcomes_retained': True, 'new_gradient_updates': 0, 'new_final_allocation': False})
    all_checks, state_rows = [], []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed in (37000, 37001, 37002, 37003):
            for stage in (4, 5):
                source = args.source / f'seed-{seed}-stage-{stage}'
                deadline = time.monotonic() + 1800
                while not (source / 'results.json').exists():
                    if (args.source / 'execution_failure.json').exists():
                        raise RuntimeError((args.source / 'execution_failure.json').read_text())
                    if time.monotonic() > deadline:
                        raise TimeoutError('actual paired fullEnding state required')
                    time.sleep(5)
                results = json.loads((source / 'results.json').read_text())
                rows = results['episodes']
                assert len(rows) == 6 and results['all_six_same_origin_state_and_status']
                assert results['original_baseline_all576_actions_frames_and_full_final_exact']
                baseline = next(r for r in rows if r['arm'] == 'Phi')
                intervention = next((r['arm'] for r in rows if r['normal_cleared'] != baseline['normal_cleared']), 'north8')
                state_out = args.out / f'seed-{seed}-stage-{stage}'
                state_out.mkdir()
                jobs = [(str(source / row['arm']), str(state_out / row['arm']), row['arm'] in ('Phi', intervention)) for row in rows]
                checks = list(pool.map(audit, jobs))
                assert all(x['origin_state'] == checks[0]['origin_state'] and x['origin_native'] == checks[0]['origin_native'] for x in checks)
                assert sum(x['native_full576_replayed'] for x in checks) == 2
                state_rows.append({'seed': seed, 'stage': stage, 'baseline_clear': baseline['normal_cleared'],
                    'rescues': [x['arm'] for x in checks if x['normal_cleared'] and not x['original_clear']],
                    'regressions': [x['arm'] for x in checks if x['original_clear'] and not x['normal_cleared']],
                    'replayed_arms': ['Phi', intervention]})
                all_checks.extend(checks)
                save_json(args.out / 'progress.json', {'states_audited': len(state_rows), 'actual_suffix_controls': sum(x['decisions'] for x in all_checks)})
    assert len(all_checks) == 48
    save_json(args.out / 'verification.json', {'source': str(args.source), 'states': state_rows, 'arms': all_checks,
        'all48_actual_NN_inputs_memory_resources_endings_audited': True,
        'all8_states_strict_same_origin': True, 'all8_baseline_original_full_suffix_and_final_exact': True,
        'actual_suffix_controls_checked': sum(x['decisions'] for x in all_checks),
        'full576_native_replays': sum(x['native_full576_replayed'] for x in all_checks),
        'state_level_rescue_arms': sum(len(x['rescues']) for x in state_rows),
        'state_level_regression_arms': sum(len(x['regressions']) for x in state_rows),
        'different_seed_roots': 4, 'teacher_results_are_not_frozen_student_capability': True,
        'new_gradient_updates': 0, 'new_final_allocation': False, 'goal_complete': False})
    print('all early-stage paired fullendings audited', len(all_checks), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
