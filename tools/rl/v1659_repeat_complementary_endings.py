"""Measure the untouched student branch origins through the native ending."""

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
from tools.rl.v1655_repeated_student_fullending_pairs import paired
from touhou_rl.training_arena.logic import sha256


def main(args):
    identity()
    checkpoint = args.fit / 'terminal.ts'
    model_sha = sha256(checkpoint)
    student_plan = read(args.student / 'plan.json')
    short_path = args.short / 'verification.json'
    short = read(short_path)
    first_plan = read(args.first / 'plan.json')
    first = read(args.first / 'verification.json')
    student_path = args.student / 'verification.json'
    student = read(student_path)
    assert all(x['training_only'] for x in (student_plan, first_plan, first, short, student))
    assert short['original_96_all_equal'] and short['actual_states'] == 8
    assert first['exact_unchanged_full_suffixes'] == first['actual_origins'] == 4
    assert first_plan['paired_short_proof_sha256'] == sha256(short_path)
    assert first_plan['student_proof_sha256'] == sha256(student_path)
    assert model_sha == student_plan['checkpoint_sha256'] == first_plan['checkpoint_sha256']
    assert set(student_plan['seeds']).isdisjoint(read(args.fit / 'plan.json')['protected_never_gradient'])
    used = {(row['seed'], row['branch_index']) for row in first['rows']}
    assert used == {tuple(x) for x in first_plan['queries']}
    remainder = [row for row in short['rows'] if (row['seed'], row['source_index']) not in used]
    students = {row['seed']: row for row in student['rows']}
    assert len(remainder) == 4 and {r['seed'] for r in remainder} == set(students)
    args.out.mkdir(exist_ok=False)
    paths = (Path(__file__), ROOT / 'tools/rl/v1655_repeated_student_fullending_pairs.py',
             ROOT / 'tools/rl/v1377_fullending_option_teacher.py', ROOT / 'tools/rl/v1378_fullending_teacher_audit.py')
    for path in paths:
        shutil.copy2(path, args.out / path.name)
    save_json(args.out / 'plan.json', {
        'training_only': True, 'SDL_AUDIODRIVER': 'dummy', 'checkpoint_sha256': model_sha,
        'Phi_sha256': sha256(REFERENCE), 'ordinary_sha256': sha256(BINARY),
        'sources': {str(p.relative_to(ROOT)): sha256(p) for p in paths},
        'student_proof_sha256': sha256(student_path), 'short_proof_sha256': sha256(short_path),
        'first_endings_proof_sha256': sha256(args.first / 'verification.json'),
        'queries': [[row['seed'], row['source_index']] for row in remainder],
        'scope': 'all four complementary origins, with current, defer, and best alternative through audited native ending',
    })
    results = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
        jobs = [pool.submit(paired, row, students[row['seed']], checkpoint, args.out) for row in remainder]
        for completed in as_completed(jobs):
            results.append(completed.result())
            save_json(args.out / 'progress.json', {'audited_origins': len(results),
                'audited_endings': sum(len(row['arms']) for row in results)})
    results.sort(key=lambda row: row['seed'])
    arms = [arm for row in results for arm in row['arms']]
    summary = {'training_only': True, 'actual_origins': len(results), 'actual_replayed_ending_arms': len(arms),
        'actual_controls': sum(arm['controls'] for arm in arms),
        'exact_unchanged_full_suffixes': sum(arm['exact_source_suffix'] for arm in arms),
        'alternative_win_changes': sum(arm['normal_cleared'] != row['source_student_clear']
                                       for row in results for arm in row['arms']), 'gradient_updates': 0}
    assert summary['exact_unchanged_full_suffixes'] == len(remainder)
    save_json(args.out / 'verification.json', {**summary, 'rows': results})
    print('complementary native endings', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'student', 'short', 'first', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    opts = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not opts.out.exists()
    try:
        main(opts)
    except Exception as error:
        if opts.out.is_dir():
            save_json(opts.out / 'execution_failure.json', {'error': repr(error)})
        raise
