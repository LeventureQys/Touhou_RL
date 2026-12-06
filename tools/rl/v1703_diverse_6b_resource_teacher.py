"""Collect matched 6B teacher repairs from distinct natural resource states."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl import v1693_low_stock_teacher_takeover as takeover
from touhou_rl.training_arena.logic import sha256


def main(args):
    identity()
    assert sha256(takeover.teacher.BINARY) == takeover.FORK_SHA
    source_proof = args.cohort / 'verification.json'
    cohort = read(source_proof)
    allocation = read(args.cohort / 'plan.json')
    fit = read(args.fit / 'plan.json')
    assert allocation['training_only'] and allocation['disjoint_from_development_validation_and_final']
    assert cohort['training_only'] and cohort['all_reached_6B'] and cohort['all_actions_are_frozen_reference']
    assert cohort['actual_audited_games'] == 16 and cohort['complete_normal_clears'] == 10
    assert allocation['seeds'] == list(range(38900, 38916))
    assert set(allocation['seeds']).isdisjoint(set(fit['fitted_roots']) | set(fit['protected_never_gradient']))
    entries = {}
    for row in sorted(cohort['rows'], key=lambda r: r['seed']):
        assert row['seed'] in allocation['seeds']
        if not row['normal_cleared']:
            entries.setdefault(tuple(row['entry_lives_Bomb']), row)
    expected = {(2,2): 38906, (2,1): 38907, (1,2): 38911, (2,3): 38912}
    assert {state: row['seed'] for state, row in entries.items()} == expected
    cases = {}
    for state, row in entries.items():
        path = Path(row['source'])
        assert sha256(path / 'episode.json') == row['record_sha256']
        assert sha256(path / 'trajectory.npz') == row['trajectory_sha256']
        cases[row['seed']] = (path, state)

    out = args.out
    out.mkdir(exist_ok=False)
    implementations = [Path(__file__), Path(takeover.__file__), Path(takeover.teacher.__file__)]
    for path in implementations:
        shutil.copy2(path, out / path.name)
    save_json(out / 'plan.json', {'training_only': True, 'seeds': sorted(cases), 'stage': 7,
              'allocation_sha256': sha256(args.cohort/'plan.json'), 'cohort_proof_sha256': sha256(source_proof),
              'fit_plan_sha256': sha256(args.fit/'plan.json'), 'source_sha256': {p.relative_to(ROOT).as_posix(): sha256(p) for p in implementations},
              'binary_sha256': sha256(BINARY), 'fork_binary_sha256': takeover.FORK_SHA, 'Phi_sha256': sha256(REFERENCE),
              'SDL_AUDIODRIVER': 'dummy', 'rule': 'lowest seed for each observed resource pair among actual training losses',
              '6B_entry_lives_Bomb': {str(seed): resources for seed, (_, resources) in cases.items()}})
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = {pool.submit(takeover.run, 7, path, out / f'seed-{seed}', seed=seed): seed for seed, (path, _) in cases.items()}
        for task in as_completed(tasks):
            row = task.result()
            seed = tasks[task]
            assert row['seed'] == seed and row['6B_entry_lives_Bomb'] == list(cases[seed][1])
            rows.append(row)
            save_json(out / 'progress.json', {'audited_training_roots': len(rows), 'teacher_clears': sum(r['native_clear'] for r in rows)})
    result = {'training_only': True, 'gradient_updates': 0, 'actual_roots': len(rows),
              'actual_teacher_clears': sum(r['native_clear'] for r in rows), 'complete_teacher_frames': sum(r['actual_frames'] for r in rows),
              'private_audio_configs_muted': sum(r['private_audio_configs_muted'] for r in rows), 'rows': sorted(rows, key=lambda r: r['seed'])}
    save_json(out / 'verification.json', result)
    print('distinct 6B resource training teacher outcomes', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort','fit','out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
