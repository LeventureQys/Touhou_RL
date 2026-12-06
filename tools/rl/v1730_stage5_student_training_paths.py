"""Collect audited student visits for stage-five teacher and Phi training roots."""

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
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1729_stage5_handoff_formal import verify
from touhou_rl.training_arena.logic import sha256


def departure(reference, candidate, candidate_record, start):
    assert sha256(candidate/'trajectory.npz') == candidate_record['trajectory_sha256']
    with np.load(candidate/'trajectory.npz', allow_pickle=False) as source:
        m = min(len(reference['action']),len(source['action']))
        change = np.flatnonzero(reference['action'][start:m] != source['action'][start:m])
        if not len(change):
            return None
        i = start + int(change[0])
        assert np.array_equal(reference['features'][i,:522],source['features'][i,:522])
        assert np.array_equal(reference['frame'][:i],source['frame'][:i]) and source['stage'][i] == 5
        return {'source_index': i, 'observed_frame': int(reference['frame'][i-1]),
                'Phi_action': int(reference['action'][i]), 'action': int(source['action'][i])}


def compare(out, seed, policy, phi, teacher_root, teacher_row):
    result = verify(out, seed, policy, phi)
    teacher = teacher_root/f'seed-{seed}'
    teacher_episode = read(teacher/'episode.json')
    assert sha256(teacher/'episode.json') == teacher_row['episode_sha256']
    assert sha256(teacher/'independent-audit/verification.json') == teacher_row['replay_sha256']
    student = Path(result['source'])
    with np.load(Path(phi['source'])/'trajectory.npz', allow_pickle=False) as old:
        first_student = departure(old, student, read(student/'episode.json'), result['exact_Phi_controls_before_stage5'])
        first_teacher = departure(old, teacher, teacher_episode, result['exact_Phi_controls_before_stage5'])
    return {**result, 'teacher_clear': teacher_row['native_clear'], 'teacher_stage5_corrections': teacher_row['teacher_corrections'],
            'first_student_control_change': first_student, 'first_teacher_control_change': first_teacher}


def main(args):
    identity()
    plan = read(args.fit/'plan.json')
    fit = read(args.fit/'verification.json')
    cohort = read(args.cohort/'verification.json')
    assert cohort['training_only'] and cohort['all_actions_are_frozen_reference']
    assert fit['training_only'] and fit['frozen_Phi'] and plan['Phi_sha256'] == sha256(REFERENCE)
    initial_registry = registry()
    assert initial_registry == plan['registered_final_panels']
    checkpoint = args.fit/'handoff.ts'
    assert sha256(checkpoint) == fit['models']['handoff']['checkpoint_sha256']
    teachers = {}
    for root in args.teachers:
        native = read(root/'verification.json')
        spec = read(root/'plan.json')
        assert native['training_only'] and spec['training_only'] and spec['search_stage'] == 5
        assert spec['Phi_sha256'] == sha256(REFERENCE) and native['actual_roots'] == len(spec['seeds'])
        for row in native['rows']:
            s = row['seed']
            assert s in spec['seeds'] and s not in teachers and row['all_6B_actions_recomputed_as_unmodified_Phi']
            teachers[s] = (root,row)
    seeds = sorted(teachers)
    assert seeds == list(range(38906,38913)) and set(seeds).isdisjoint(plan['protected_never_gradient'])
    phi = {r['seed']:r for r in cohort['rows'] if r['seed'] in seeds}
    assert set(phi) == set(seeds)
    out = args.out
    out.mkdir(exist_ok=False)
    (out/'audit').mkdir()
    shutil.copy2(__file__, out/Path(__file__).name)
    save_json(out/'plan.json', {
        'training_only': True, 'seeds': seeds, 'SDL_AUDIODRIVER': 'dummy', 'checkpoint_sha256': sha256(checkpoint),
        'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'source_sha256': sha256(__file__),
        'cohort_sha256': sha256(args.cohort/'verification.json'),
        'teacher_proofs': {str(p):sha256(p/'verification.json') for p in args.teachers},
        'scope': 'collect deterministic actual student visits; treatment selection derivatives are training only',
    })
    rows = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for offset in range(0,len(seeds),4):
            batch = seeds[offset:offset+4]
            episodes = roll(out/'campaigns',batch,checkpoint)
            assert [e['seed'] for e in episodes] == batch
            tasks = [pool.submit(compare,out,s,checkpoint,phi[s],*teachers[s]) for s in batch]
            rows.extend(f.result() for f in tasks)
            save_json(out/'progress.json', {'actual_audited_games': len(rows)})
    assert registry() == initial_registry and [r['seed'] for r in rows] == seeds
    result = {'training_only': True, 'gradient_updates': 0, 'actual_native_full_replays': len(rows),
              'actual_controls': sum(r['native_controls'] for r in rows),
              'Phi_clears': sum(r['Phi_clear'] for r in rows), 'student_clears': sum(r['normal_cleared'] for r in rows),
              'teacher_clears': sum(r['teacher_clear'] for r in rows), 'private_audio_configs_muted': 2*len(rows)}
    save_json(out/'verification.json', {**result, 'rows': rows})
    print('stage-five student training visits', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit','cohort','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--teachers', type=Path, nargs=2, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out/'execution_failure.json', {'error': repr(error)})
        raise
