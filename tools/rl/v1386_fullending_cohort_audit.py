"""Audit all37 full-ending labels and reproduce a genuine greedy failure."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1378_fullending_teacher_audit import audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def check(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    deadline = time.monotonic() + 14400
    save_json(args.out / 'waiting_plan.json', {'source': str(args.source), 'scope': 'all37 fullending native fates/actions/decoder;two full current576 replays; greedy same-policy source baseline exact when applicable'})
    while not (args.source / 'results.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('fullending teacher failed')
        if time.monotonic() > deadline:
            raise TimeoutError('actual complete37 fullending fates required')
        time.sleep(10)
    results = json.loads((args.source / 'results.json').read_text())
    plan = json.loads((args.source / 'plan.json').read_text())
    assert plan['choices'] == list(range(37)) and results['full_ending_trials'] == 37
    checkpoint = Path(plan['checkpoint'])
    assert sha256(checkpoint) == plan['checkpoint_sha256']
    source = Path(plan['source'])
    source_row = json.loads((source / 'episode.json').read_text())
    assert sha256(source / 'episode.json') == plan['source_record_sha256']
    assert sha256(source / 'trajectory.npz') == plan['source_trajectory_sha256']
    index = plan['source_index']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        source_data = {k: data[k].copy() for k in data.files}
    torch.set_num_threads(1)
    model = torch.jit.load(str(checkpoint)).eval()
    with torch.inference_mode():
        greedy = int(model(torch.from_numpy(source_data['features'][index]))[0].argmax())
    winning = results['winning_options']
    replay_options = {greedy}
    replay_options.add(next((choice for choice in winning if choice != greedy), (greedy + 1) % 37))
    (args.out / 'options').mkdir()
    jobs = [(str(args.source / f'option-{choice:02d}' / f"campaign-{plan['seed']}"), str(checkpoint),
        str(args.out / 'options' / f'option-{choice:02d}'), choice in replay_options) for choice in range(37)]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        audited = list(pool.map(check, jobs))
    exact = None
    if source_row['mode'] == 'student' and source_row['checkpoint_sha256'] == plan['checkpoint_sha256']:
        assert greedy == int(source_data['option'][index])
        baseline_folder = args.source / f'option-{greedy:02d}' / f"campaign-{plan['seed']}"
        baseline = json.loads((baseline_folder / 'episode.json').read_text())
        with np.load(baseline_folder / 'trajectory.npz', allow_pickle=False) as data:
            keys = ('features', 'action', 'mask', 'frame', 'stage', 'native_deaths_delta', 'native_bombs_spent', 'native_stage_change', 'reward')
            for key in keys:
                assert np.array_equal(data[key], source_data[key][index:]), (key, 'real original greedy suffix')
        assert baseline['normal_cleared'] == source_row['normal_cleared']
        assert baseline['final_native_status'] == source_row['final_native_status']
        differences = {key: [source_row['final_state'][key], value] for key, value in baseline['final_state'].items() if value != source_row['final_state'][key]}
        assert set(differences).issubset({'stage_generation'}), differences
        exact = {'source_original_option': greedy, 'all_original_greedy_suffix_inputs_features_events_rewards_equal': True,
            'source_normal_cleared': source_row['normal_cleared'], 'observer_origin_differences': differences,
            'actual_corrective_winning_options': winning if not source_row['normal_cleared'] else []}
    with np.load(args.source / 'labels.npz', allow_pickle=False) as data:
        assert np.array_equal(data['option'], np.arange(37))
        assert np.array_equal(data['features'], source_data['features'][index])
        assert np.array_equal(data['normal_clear'], np.array([row['normal_cleared'] for row in audited], np.float32))
    assert sha256(args.source / 'labels.npz') == results['labels_sha256']
    save_json(args.out / 'verification.json', {'source': str(args.source), 'checkpoint_sha256': plan['checkpoint_sha256'],
        'all37_fullending_cases_audited': True, 'actual_suffix_controls_checked': sum(row['decisions'] for row in audited),
        'current_greedy_option': greedy, 'winning_options': winning, 'full576_replay_options': sorted(replay_options),
        'same_greedy_source_suffix': exact, 'episodes': audited, 'labels_sha256': results['labels_sha256'],
        'scope': 'real conditional fullNormal ending1/else0 teacher values for37 options at one training state; not37 independent seeds or final acceptance', 'goal_complete': False})
    print('all37 fullending values audited', len(winning), 'winning; original greedy exact', exact is not None, flush=True)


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
