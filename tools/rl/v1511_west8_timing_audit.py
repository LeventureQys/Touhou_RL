"""Audit measured timing contrasts and materialize actual full-ending difference labels."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1509_early_stage_paired_audit import audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    deadline = time.monotonic() + 1800
    while not (args.source / 'plan.json').exists():
        if time.monotonic() > deadline:
            raise TimeoutError('actual source plan missing')
        time.sleep(5)
    plan = json.loads((args.source / 'plan.json').read_text())
    save_json(args.out / 'plan.json', {'source': str(args.source), 'source_plan_sha256': sha256(args.source / 'plan.json'),
        'readout': 'actual observed West8 fullNormal minus actual observed Phi fullNormal; all neutral/harm outcomes kept',
        'training_roots': plan['prospective_gradient_roots'], 'selection_roots': plan['prospective_training_selection_roots_never_gradient'],
        'full576_replay_pairs': 'lead4 both arms for each of8 roots', 'no_unobserved_action_labels': True})
    checks, points, features = [], [], []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        for seed in plan['fit_seeds']:
            for lead in plan['lead_decisions']:
                reused = seed in (37000, 37001, 37002, 37003) and lead == 8
                source = Path(f'.tmp_v1508_early_stage_paired_endings_20261202/seed-{seed}-stage-4') if reused else args.source / f'seed-{seed}-lead-{lead}'
                deadline = time.monotonic() + 1800
                while not (source / 'results.json').exists():
                    if (args.source / 'execution_failure.json').exists():
                        raise RuntimeError((args.source / 'execution_failure.json').read_text())
                    if time.monotonic() > deadline:
                        raise TimeoutError(f'actual fullending pair missing {seed}/{lead}')
                    time.sleep(5)
                row = json.loads((source / 'results.json').read_text())
                records = [x for x in row['episodes'] if x['arm'] in ('Phi', 'west8')]
                assert len(records) == 2
                out = args.out / f'seed-{seed}-lead-{lead}'
                out.mkdir()
                jobs = [(str(source / x['arm']), str(out / x['arm']), lead == 4) for x in records]
                pair = list(pool.map(audit, jobs))
                a, b = [next(x for x in pair if x['arm'] == arm) for arm in ('Phi', 'west8')]
                assert a['origin_state'] == b['origin_state'] and a['origin_native'] == b['origin_native']
                assert a['baseline_exact_source_suffix']
                baseline = next(x for x in records if x['arm'] == 'Phi')
                with np.load(source / 'Phi/trajectory.npz', allow_pickle=False) as d:
                    features.append(d['features'][0].copy())
                points.append({'seed': seed, 'lead_decisions': lead, 'source': str(source),
                    'baseline_return': int(a['normal_cleared']), 'west_return': int(b['normal_cleared']),
                    'delta': int(b['normal_cleared']) - int(a['normal_cleared']), 'source_index': baseline['source_index'],
                    'original_episode': baseline['source'], 'reused_prior_pair': reused,
                    'baseline_episode_sha256': a['episode_sha256'], 'west_episode_sha256': b['episode_sha256'],
                    'baseline_entry6B': a['entry6B'], 'west_entry6B': b['entry6B']})
                checks.extend(pair)
                save_json(args.out / 'progress.json', {'actual_pairs_audited': len(points),
                    'suffix_controls': sum(x['decisions'] for x in checks)})
    assert len(points) == 24 and len(checks) == 48
    np.savez_compressed(args.out / 'measured_pairs.npz', features=np.stack(features),
        delta=np.array([x['delta'] for x in points], np.int64), seed=np.array([x['seed'] for x in points]),
        lead=np.array([x['lead_decisions'] for x in points]),
        baseline_return=np.array([x['baseline_return'] for x in points]),
        west_return=np.array([x['west_return'] for x in points]))
    save_json(args.out / 'verification.json', {'points': points, 'audits': checks,
        'all24_actual_pairs_and48_fullending_cases_audited': True,
        'actual_suffix_controls': sum(x['decisions'] for x in checks),
        'full576_native_replays': sum(x['native_full576_replayed'] for x in checks),
        'delta_counts': {str(k): sum(x['delta'] == k for x in points) for k in (-1, 0, 1)},
        'pairs_npz_sha256': sha256(args.out / 'measured_pairs.npz'), 'training_roots': plan['prospective_gradient_roots'],
        'selection_roots_never_gradient': plan['prospective_training_selection_roots_never_gradient'],
        'new_native_branches': 40, 'reused_old_native_branches': 8, 'new_gradient_updates': 0,
        'not_student_capability': True, 'new_final_allocation': False, 'goal_complete': False})
    print('measured West8 pairs audited', len(points), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
