"""Check which native teacher repairs the current student clock can express."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1697_expanded_final_stage_teacher_fit import NEW_TEACHER_ROOTS
from touhou_rl.training_arena.logic import sha256


def scheduled_decisions(stage, features):
    mobile = features[:, 8] > .5
    last = (stage == 7) & ((features[:, 11] > .5) | mobile)
    early = np.isin(stage, [4, 5]) & mobile
    eligible = (features[:, 3] == 0) & (last | early)
    boundary = np.zeros(len(stage), bool)
    remaining = 0
    for i, active in enumerate(eligible):
        if active:
            if remaining == 0:
                boundary[i] = True
                remaining = 4
            remaining -= 1
        else:
            remaining = 0
    return eligible, boundary


def check_case(seed, teacher, proof, phi_record):
    reference = Path(phi_record['source'])
    ending = read(teacher / 'episode.json')
    assert ending['normal_cleared'] and ending['seed'] == seed
    assert sha256(teacher / 'episode.json') == proof['episode_sha256']
    assert sha256(teacher / 'independent-audit' / 'verification.json') == proof['replay_sha256']
    assert sha256(teacher / 'trajectory.npz') == ending['trajectory_sha256']
    assert sha256(reference / 'trajectory.npz') == phi_record['trajectory_sha256']
    with np.load(teacher / 'trajectory.npz', allow_pickle=False) as teacher_data, np.load(reference / 'trajectory.npz', allow_pickle=False) as phi_data:
        _, original_schedule = scheduled_decisions(phi_data['stage'], phi_data['features'])
        assert np.array_equal(original_schedule, phi_data['option_decision']), seed
        length = min(len(teacher_data['mask']), len(phi_data['mask']))
        first = int(np.flatnonzero(teacher_data['mask'][:length] != phi_data['mask'][:length])[0])
        assert teacher_data['stage'][first] == 7 and teacher_data['teacher_corrected'][first]
        assert np.array_equal(teacher_data['features'][:first+1], phi_data['features'][:first+1, :522])
        assert np.array_equal(teacher_data['frame'][:first], phi_data['frame'][:first])

        arrival = np.r_[0, teacher_data['frame'][:-1]]
        eligible, hypothetical_clock = scheduled_decisions(teacher_data['stage'], teacher_data['features'])
        assert np.array_equal(hypothetical_clock[:first+1], original_schedule[:first+1])
        actual_queries = [q for q in read(teacher / 'queries.json')['queries'] if q['repaired']]
        actual_frames = np.array([q['origin_frame'] for q in actual_queries])
        origins = np.searchsorted(arrival, actual_frames)
        assert np.array_equal(arrival[origins], actual_frames)
        assert teacher_data['teacher_corrected'][origins].all() and len(origins) == ending['corrections']
        repair = int(np.searchsorted(origins, first, side='right') - 1)
        start = int(origins[repair])
        assert start <= first < start + actual_queries[repair]['committed_decisions']
        on_boundary = eligible[origins] & hypothetical_clock[origins]
        later = np.flatnonzero(hypothetical_clock[first+1:])
        next_delta = int(arrival[first+1+later[0]] - arrival[first]) if len(later) else None
        return {'seed': seed, 'phi_native_clear': phi_record['normal_cleared'], 'teacher_native_clear': True,
                'audited_Phi_clock_controls': len(original_schedule), 'first_repair_index': first, 'first_repair_frame': int(arrival[first]),
                'first_repair_same_observation': True, 'eligible_at_first': bool(eligible[first]),
                'first_repair_on_student_boundary': bool(original_schedule[first]), 'frames_until_next_observed_boundary': next_delta,
                'first_teacher_commit_index': int(origins[0]), 'first_teacher_commit_frame': int(actual_frames[0]),
                'first_physical_difference_commit_index': start, 'first_physical_difference_commit_frame': int(arrival[start]),
                'first_physical_difference_commit_on_student_boundary': bool(original_schedule[start]),
                'first_physical_difference_commit_matches_Phi_at_start': bool(teacher_data['action'][start] == phi_data['action'][start]),
                'actual_repair_origins': len(origins), 'eligible_origins': int(eligible[origins].sum()),
                'on_boundary_on_recorded_teacher_path': int(on_boundary.sum())}


def main(args):
    source = read(args.cohort / 'verification.json')
    pilot = read(args.pilot / 'verification.json')
    expanded = read(args.expanded / 'verification.json')
    assert all(p['training_only'] for p in (source, pilot, expanded))
    assert expanded['actual_teacher_clears'] == expanded['actual_roots'] == 2
    origins = {row['seed']: row for row in source['rows']}
    cases = {row['seed']: (args.expanded / f"seed-{row['seed']}", row) for row in expanded['rows']}
    cases[38605] = (args.pilot / 'takeover-7', next(r for r in pilot['rows'] if r['takeover_stage'] == 7))
    assert set(cases) == set(NEW_TEACHER_ROOTS)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_only': True, 'input_proofs': {str(p): sha256(p) for p in (
              args.cohort / 'verification.json', args.pilot / 'verification.json', args.expanded / 'verification.json')},
              'source_sha256': sha256(__file__), 'scope': 'first physical control difference and its preceding committed choice, on observed trajectories'})
    result = [check_case(seed, *cases[seed], origins[seed]) for seed in sorted(cases)]
    save_json(args.out / 'verification.json', {'training_only': True, 'actual_roots': len(result), 'gradient_updates': 0,
              'first_repairs_missed_by_current_clock': sum(not row['first_repair_on_student_boundary'] for row in result),
              'total_actual_repairs': sum(row['actual_repair_origins'] for row in result),
              'observed_teacher_repairs_on_current_boundaries': sum(row['on_boundary_on_recorded_teacher_path'] for row in result),
              'rows': result})
    for row in result:
        print(row, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cohort', 'pilot', 'expanded', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
