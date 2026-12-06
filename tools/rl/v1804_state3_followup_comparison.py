"""Attribute campaign outcome changes to the first and second stage-five moves."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from touhou_rl.training_arena.logic import sha256


def load_rows(paths, arm):
    rows = {}
    checkpoints = set()
    for folder in paths:
        plan, report = (read(folder / f'{name}.json') for name in ('plan', 'verification'))
        assert plan['training_only'] and report['training_only'] and plan['arm'] == arm
        assert [r['seed'] for r in report['rows']] == plan['seeds']
        assert report['actual_native_full_replays'] == len(plan['seeds'])
        checkpoints.add(plan['checkpoint_sha256'])
        for row in report['rows']:
            seed = row['seed']
            assert seed not in rows and row['native_replayed'] and row['policy'] == arm
            source = Path(row['source'])
            assert source == folder / arm / f'campaign-{seed}'
            assert sha256(source / 'episode.json') == row['episode_sha256']
            assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
            proof = folder / 'audit' / f'{arm}-{seed}' / 'verification.json'
            assert sha256(proof) == row['proof_sha256']
            verified = read(proof)
            assert verified['all_replayed576_equal'] and verified['native_final_equal']
            episode = read(source / 'episode.json')
            assert episode['checkpoint_sha256'] == plan['checkpoint_sha256']
            assert episode['normal_cleared'] == row['normal_cleared'] == verified['normal_cleared']
            assert episode['trajectory_sha256'] == row['trajectory_sha256']
            rows[seed] = row
    assert len(checkpoints) == 1
    return rows, checkpoints.pop()


def compare_path(first, candidate):
    first_path = Path(first['source']) / 'trajectory.npz'
    candidate_path = Path(candidate['source']) / 'trajectory.npz'
    with np.load(first_path, allow_pickle=False) as a, np.load(candidate_path, allow_pickle=False) as b:
        starts_a = np.flatnonzero(a['option_decision'] & (a['option'] > 0))
        starts_b = np.flatnonzero(b['option_decision'] & (b['option'] > 0))
        assert len(starts_a) <= 1 and len(starts_b) <= 2
        assert np.array_equal(starts_a, starts_b[:1])
        assert np.array_equal(a['option'][starts_a], b['option'][starts_b[:1]])
        assert len(starts_a) == first['option_starts'] and len(starts_b) == candidate['option_starts']
        if len(starts_b) == 2:
            cut = int(starts_b[1])
            assert len(a['action']) > cut
            assert np.array_equal(a['features'][:cut + 1], b['features'][:cut + 1])
            second = int(b['option'][cut])
        else:
            cut = len(b['action'])
            assert len(a['action']) == cut and np.array_equal(a['features'], b['features'])
            assert first['native_final_status'] == candidate['native_final_status']
            second = None
        for field in ('action', 'mask', 'stage', 'frame'):
            assert np.array_equal(a[field][:cut], b[field][:cut])
        return cut, second


def summarize(rows, reference):
    return {'clears': sum(r['candidate_clear'] for r in rows),
            'rescues': [r['seed'] for r in rows if not r[reference] and r['candidate_clear']],
            'regressions': [r['seed'] for r in rows if r[reference] and not r['candidate_clear']]}


def main(args):
    panel = registry()
    cohort = read(args.cohort / 'verification.json')
    assert cohort['training_only'] and cohort['all_actions_are_frozen_reference']
    cohort_sha = sha256(args.cohort / 'verification.json')
    assert read(args.first / 'plan.json')['cohort_proof_sha256'] == cohort_sha
    first, first_hash = load_rows([args.first], 'first_move')
    baseline = {}
    for row in cohort['rows']:
        if row['seed'] in first:
            assert sha256(Path(row['source']) / 'episode.json') == row['record_sha256']
            baseline[row['seed']] = row['normal_cleared']
    assert set(baseline) == set(first)
    models = {'outcomes': args.outcomes}
    if args.relative:
        models['relative'] = args.relative
    result = {}
    for label, folders in models.items():
        assert all(read(p / 'plan.json')['cohort_proof_sha256'] == cohort_sha for p in folders)
        candidate, checkpoint = load_rows(folders, 'followup')
        assert set(candidate) == set(first)
        comparisons = []
        for seed in sorted(candidate):
            a, b = first[seed], candidate[seed]
            cut, second = compare_path(a, b)
            comparisons.append({'seed': seed, 'verified_equal_prefix_controls': cut, 'second_option': second,
                                'first_move_clear': a['normal_cleared'], 'candidate_clear': b['normal_cleared'],
                                'Phi_clear': baseline[seed], 'first_move_entry_6B': a['6B_entry_lives_Bomb'],
                                'candidate_entry_6B': b['6B_entry_lives_Bomb']})
        result[label] = {'checkpoint_sha256': checkpoint, 'vs_Phi': summarize(comparisons, 'Phi_clear'),
                         'vs_first_move': summarize(comparisons, 'first_move_clear'), 'rows': comparisons}
    assert registry() == panel
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    reports = [args.cohort, args.first, *(path for paths in models.values() for path in paths)]
    save_json(args.out / 'verification.json', {'training_only': True, 'natural_starts': len(first),
              'Phi_clears': sum(baseline.values()), 'first_move_clears': sum(r['normal_cleared'] for r in first.values()),
              'first_move_checkpoint_sha256': first_hash, 'registered_final_panels': panel, 'comparisons': result,
              'source_proofs': {str(p): sha256(p / 'verification.json') for p in reports}})
    print({name: {k: v for k, v in item.items() if k != 'rows'} for name, item in result.items()}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cohort', type=Path, required=True)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--relative', type=Path, nargs='+')
    parser.add_argument('--outcomes', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
