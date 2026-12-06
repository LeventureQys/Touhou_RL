"""Collect independent 6B repair examples on the remaining natural training losses."""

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

SEEDS = (38603, 38607)


def main(args):
    identity()
    assert sha256(takeover.teacher.BINARY) == takeover.FORK_SHA
    allocation = read(args.cohort / 'plan.json')
    cohort = read(args.cohort / 'verification.json')
    student = read(args.student / 'verification.json')
    repairs = read(args.repair / 'verification.json')
    assert all(record['training_only'] for record in (allocation, cohort, student, repairs))
    assert repairs['actual_arms'] == repairs['teacher_clears'] == 2
    assert set(SEEDS).issubset(allocation['seeds'])
    assert set(SEEDS).isdisjoint(read(args.fit / 'plan.json')['protected_never_gradient'])
    assert {r['seed'] for r in student['rows'] if not r['native_clear']} == set(SEEDS) | {takeover.SEED}
    sources = {}
    for seed in SEEDS:
        base = next(r for r in cohort['rows'] if r['seed'] == seed)
        row = next(r for r in student['rows'] if r['seed'] == seed)
        assert row['exact_unforced_natural_replay'] and not row['Phi_cleared']
        assert base['entry_lives_Bomb'][0] == 2 and not base['normal_cleared']
        src = Path(row['source'])
        assert sha256(src / 'episode.json') == row['source_record_sha256']
        assert sha256(src / 'trajectory.npz') == row['trajectory_sha256']
        sources[seed] = (src, base['entry_lives_Bomb'])

    out = args.out
    out.mkdir(exist_ok=False)
    files = (Path(__file__), Path(takeover.__file__), Path(takeover.teacher.__file__))
    for file in files:
        shutil.copy2(file, out / file.name)
    save_json(out / 'plan.json', {'training_only': True, 'seeds': SEEDS, 'takeover_stage': 7,
              'sources': {s: {'source': str(p), 'episode_sha256': sha256(p / 'episode.json'), '6B_entry_lives_Bomb': entry}
                          for s, (p, entry) in sources.items()},
              'preceding_teacher_proof_sha256': sha256(args.repair / 'verification.json'),
              'fork_sha256': takeover.FORK_SHA, 'ordinary_sha256': sha256(BINARY), 'Phi_sha256': sha256(REFERENCE),
              'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in files}, 'SDL_AUDIODRIVER': 'dummy'})
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        tasks = {pool.submit(takeover.run, 7, src, out / f'seed-{seed}', seed=seed): seed for seed, (src, _) in sources.items()}
        for done in as_completed(tasks):
            seed = tasks[done]
            row = done.result()
            assert row['seed'] == seed and row['6B_entry_lives_Bomb'] == sources[seed][1]
            rows.append(row)
            save_json(out / 'progress.json', {'audited_roots': len(rows)})
    result = {'training_only': True, 'gradient_updates': 0, 'actual_roots': len(rows),
              'actual_teacher_clears': sum(r['native_clear'] for r in rows), 'rows': sorted(rows, key=lambda r: r['seed']),
              'private_audio_configs_muted': sum(r['private_audio_configs_muted'] for r in rows)}
    save_json(out / 'verification.json', result)
    print('new 6B matched teacher examples', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'student', 'repair', 'fit', 'out'):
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
