"""Collect more audited early-repair student trajectories on known training roots."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll, verify
from touhou_rl.training_arena.logic import sha256

WINS = (37703, 37714, 37721, 37729)
LOSSES = (37707, 37711, 37716, 37730)


def main(args):
    identity()
    fit = read(args.fit / 'verification.json')
    fit_plan = read(args.fit / 'plan.json')
    prior = read(args.first / 'plan.json')
    old_plan = read(args.cohort / 'plan.json')
    cohort_evidence = args.cohort / 'verification.json'
    baseline = read(cohort_evidence)
    seeds = sorted(WINS + LOSSES)
    checkpoint = args.fit / 'terminal.ts'
    model_sha = sha256(checkpoint)
    assert old_plan['disjoint_from_development_validation_and_final'] and baseline['training_only']
    assert baseline['actual_audited_games'] == 32 and fit['training_only'] and fit['frozen_Phi']
    assert model_sha == fit['models']['terminal']['checkpoint_sha256'] == prior['checkpoint_sha256']
    assert set(seeds).isdisjoint(fit_plan['protected_never_gradient'] + prior['seeds'])
    assert all(37700 <= seed <= 37731 for seed in seeds)
    selected = {row['seed']: row for row in baseline['rows'] if row['seed'] in seeds}
    assert set(selected) == set(seeds) and {s for s, row in selected.items() if row['normal_cleared']} == set(WINS)
    for row in selected.values():
        assert row['all_physical_actions_equal_reference']
        assert sha256(Path(row['source']) / 'episode.json') == row['record_sha256']
    args.out.mkdir(exist_ok=False)
    (args.out / 'audit').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_only': True, 'seeds': seeds, 'original_wins': WINS, 'original_losses': LOSSES,
        'model_fixed_before_training_side_selection': True, 'prior_collection_plan_sha256': sha256(args.first / 'plan.json'),
        'cohort_proof_sha256': sha256(cohort_evidence), 'checkpoint_sha256': model_sha, 'Phi_sha256': sha256(REFERENCE),
        'native_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy', 'source_sha256': sha256(__file__),
        'scope': 'additional natural training trajectories for same-state continuations, four original winners and four original losers'})
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as audits:
        for i in (0, 4):
            batch = seeds[i:i + 4]
            assert sha256(checkpoint) == model_sha
            roll(args.out / 'student', batch, checkpoint)
            jobs = [audits.submit(verify, args.out, 'student', seed, checkpoint, True) for seed in batch]
            for completed in jobs:
                row = completed.result()
                seed = row['seed']
                source = args.out / 'student' / f'campaign-{seed}'
                episode = read(source / 'episode.json')
                path = source / 'trajectory.npz'
                assert sha256(path) == episode['trajectory_sha256'] and episode['checkpoint_sha256'] == model_sha
                with np.load(path, allow_pickle=False) as data:
                    indices = np.flatnonzero(data['option_decision'].astype(bool) & (data['option'] > 0))
                    starts = [{'index': int(j), 'stage': int(data['stage'][j]), 'option': int(data['option'][j])} for j in indices]
                assert len(starts) == row['option_starts']
                rows.append({**row, 'source': str(source), 'actual_intervention_indices': starts,
                    'source_record_sha256': sha256(source / 'episode.json'), 'trajectory_sha256': episode['trajectory_sha256'],
                    'Phi_clear': selected[seed]['normal_cleared']})
            save_json(args.out / 'progress.json', {'audited_games': len(rows),
                'student_clears': sum(row['normal_cleared'] for row in rows)})
    assert len(rows) == len(seeds) and all(row['native_replayed'] for row in rows)
    result = {'training_only': True, 'actual_roots': len(rows), 'native_full_replays': len(rows),
        'student_clears': sum(row['normal_cleared'] for row in rows), 'Phi_clears': len(WINS),
        'actual_controls': sum(row['decisions'] for row in rows),
        'actual_interventions': sum(row['option_starts'] for row in rows),
        'rescues': [row['seed'] for row in rows if row['normal_cleared'] and not row['Phi_clear']],
        'regressions': [row['seed'] for row in rows if row['Phi_clear'] and not row['normal_cleared']], 'gradient_updates': 0}
    save_json(args.out / 'verification.json', {**result, 'rows': rows})
    print('expanded training trajectories', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('fit', 'first', 'cohort', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
