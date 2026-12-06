"""Measure a second live-clock movement on already verified divergent training paths."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1736_stage5_state3_endings import origin
from tools.rl.v1741_stage5_state3_capture import find_age
from tools.rl.v1754_state3_movement_sweep import checked
from tools.rl.v1761_state3_relative_resources_fit import full_movement_hold
from touhou_rl.training_arena.logic import sha256

FIRST_PATHS = ((38610, 85, 'move-08'), (39602, 85, 'move-08'), (39615, 105, 'move-08'))
EXPANDED_PATHS = ((38610, 85, 'move-16'), (39602, 85, 'move-11'), (39607, 105, 'move-02'),
                  (39609, 105, 'move-08'), (39610, 85, 'move-01'), (39612, 85, 'move-03'),
                  (39614, 85, 'move-08'), (39615, 105, 'move-02'))
ALIGNED_PATHS = ((39610, 85, 'move-08'), (39612, 85, 'move-08'))


def verified_path(source, old_row, arm):
    folder = Path(arm['source'])
    record = read(folder / 'episode.json')
    audit = read(folder.parent / f'audit-{arm["arm"]}' / 'verification.json')
    first_index = record['source_index']
    assert sha256(folder / 'episode.json') == arm['episode_sha256'] == audit['episode_sha256']
    assert audit['native_full576_replayed'] and audit['all_NN_actions_masks_memory_rewards_equal']
    assert record['seed'] == old_row['seed'] and first_index == old_row['source_index']
    assert record['normal_cleared'] == arm['normal_cleared'] == audit['normal_cleared']
    assert not record['continues'] and record['initial_forced_frames'] == 8
    assert record['binary_sha256'] == sha256(BINARY) and record['checkpoint_sha256'] == sha256(REFERENCE)
    original = Path(record['source'])
    initial = read(original / 'episode.json')
    assert initial['natural_start'] and not initial['continues']
    assert sha256(original / 'episode.json') == record['source_record_sha256']
    assert sha256(original / 'trajectory.npz') == record['source_trajectory_sha256'] == initial['trajectory_sha256']
    assert sha256(folder / 'trajectory.npz') == record['trajectory_sha256']
    cut = source_arrays(str(original))
    continuation = source_arrays(str(folder))
    first = {key: np.concatenate((cut[key][:first_index], continuation[key]), axis=0) for key in cut}
    assert np.all(np.diff(np.r_[0, first['frame']]) == 2)
    assert np.array_equal(cut['features'][first_index], continuation['features'][0])
    source.mkdir()
    np.savez_compressed(source / 'trajectory.npz', **first)
    record.update(trajectory_sha256=sha256(source / 'trajectory.npz'), natural_start=True,
                  decisions=len(first['action']), original_first_intervention=str(folder),
                  original_first_intervention_sha256=sha256(folder / 'episode.json'),
                  original_first_independent_audit_sha256=sha256(folder.parent / f'audit-{arm["arm"]}' / 'verification.json'),
                  trajectory_provenance='natural frozen Phi prefix, first measured fixed movement, then frozen Phi')
    save_json(source / 'episode.json', record)
    return record, first_index


def main(args):
    identity()
    panel = registry()
    plan, proof = (read(args.sweep / f'{n}.json') for n in ('plan', 'verification'))
    assert plan['training_only'] and proof['training_only'] and plan['registered_final_panels'] == panel
    paths = ALIGNED_PATHS if args.aligned else EXPANDED_PATHS if args.expanded else FIRST_PATHS
    assert set(s for s, _, _ in paths).isdisjoint(plan['protected_never_gradient'])
    rows = {(r['seed'], r['age_decisions']): r for r in proof['rows']}
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_only': True, 'first_paths': paths,
              'second_movements': 'hold current, move-08, top three geometry moves' if args.expanded else 'all 18',
              'source_sweep_sha256': sha256(args.sweep / 'verification.json'), 'registered_final_panels': panel,
              'SDL_AUDIODRIVER': 'dummy', 'binary_sha256': sha256(BINARY), 'Phi_sha256': sha256(REFERENCE),
              'chronology': 'first only later configured clock on actually changed earlier path, with full eight-frame hold'})
    results = []
    skipped = []
    with ProcessPoolExecutor(max_workers=5, mp_context=multiprocessing.get_context('spawn')) as checks:
        jobs = []
        for seed, age, name in paths:
            row = rows[seed, age]
            arm = next(a for a in row['arms'] if a['arm'] == name)
            source = args.out / f'seed-{seed}-first-path'
            record, first = verified_path(source, row, arm)
            path = {'source': str(source), 'trajectory_sha256': record['trajectory_sha256']}
            passed = [(later, *find_age(path, later)) for later in (105, 115) if later > age]
            selected = next(((later, index) for later, index, remaining in passed
                             if index is not None and index >= first + 4 and remaining >= 4), None)
            if selected is None:
                skipped.append({'seed': seed, 'first_index': first, 'observed_later_clocks': passed})
                continue
            later, index = selected
            data, same_index, _ = origin(source, later)
            assert same_index == index
            control = int(data['action'][index])
            assert control % 2 == 0
            if args.expanded:
                safest = np.argsort(-data['features'][index, 339:393:3], kind='stable')[:3]
                moves = sorted(set([8, control//4, *map(int, safest)]))
            else:
                moves = range(18)
            arms = {'Phi': None, **{f'move-{j:02d}': j * 4 + control % 4 for j in moves}}
            destination = args.out / f'seed-{seed}-second-age-{later}'
            run_state(destination, source, record, data, index, reference(), arms=arms,
                      selection='earliest usable later configured state-3 clock after a verified first movement')
            pending = [checks.submit(checked, (destination, arm)) for arm in arms]
            jobs.append((seed, age, later, first, index, record['normal_cleared'], pending))
            save_json(args.out / 'progress.json', {'generated_second_origins': len(jobs), 'skipped': skipped})
        for seed, age, later, first, index, preclear, group in jobs:
            audited = [future.result() for future in as_completed(group)]
            assert next(a for a in audited if a['arm'] == 'Phi')['normal_cleared'] == preclear
            for a in audited:
                a['full_hold_in_deployable_scope'] = a['arm'] == 'Phi' or bool(full_movement_hold(a))
            results.append({'seed': seed, 'first_age': age, 'second_age': later, 'first_index': first, 'first_path_clear': preclear,
                            'second_index': index, 'arms': sorted(audited, key=lambda a: a['arm'])})
    assert registry() == panel and len(results) + len(skipped) == len(paths)
    all_arms = [a for row in results for a in row['arms']]
    rescues = [(row['seed'], a['arm']) for row in results for a in row['arms'] if not row['first_path_clear']
               and a['normal_cleared'] and a['full_hold_in_deployable_scope']]
    regressions = [(row['seed'], a['arm']) for row in results for a in row['arms'] if row['first_path_clear']
                   and not a['normal_cleared'] and a['full_hold_in_deployable_scope']]
    proof = {'training_only': True, 'gradient_updates': 0, 'actual_second_origins': len(results),
              'actual_native_replays': len(all_arms), 'actual_controls': sum(a['decisions'] for a in all_arms),
              'private_audio_configs_muted': 2 * len(all_arms), 'rescued_actions': len(rescues),
              'rescued_origins': len(set(s for s, _ in rescues)), 'regressed_actions': len(regressions),
              'skipped': skipped, 'rows': results}
    save_json(args.out / 'verification.json', proof)
    print({key: value for key, value in proof.items() if key != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sweep', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--expanded', action='store_true')
    mode.add_argument('--aligned', action='store_true')
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
