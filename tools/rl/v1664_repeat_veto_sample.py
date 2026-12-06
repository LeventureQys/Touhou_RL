"""Sample real interventions followed by early deaths and matched quiet intervals."""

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
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1591_stage5_action_hit_probe import FORK_BINARY, FORK_SHA
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1654_repeated_policy_onpolicy_branches import CHOICES, HORIZON, probe
from tools.rl.v1655_repeated_student_fullending_pairs import paired
from touhou_rl.training_arena.logic import sha256


def select(entry):
    source = Path(entry['source']) / 'trajectory.npz'
    assert sha256(source) == entry['trajectory_sha256']
    with np.load(source, allow_pickle=False) as data:
        stage, option, start, deaths = (data[k] for k in ('stage', 'option', 'option_decision', 'native_deaths_delta'))
    candidates = np.flatnonzero(start.astype(bool) & np.isin(stage, (4, 5)))
    candidates = candidates[candidates + HORIZON < len(stage)]
    candidates = candidates[stage[candidates] == stage[candidates + HORIZON]]
    assert len(candidates)
    cumulative = np.r_[0., np.cumsum(deaths)]
    near = cumulative[candidates + HORIZON] > cumulative[candidates]
    touched = option[candidates] > 0
    severe = candidates[near & touched]
    quiet = candidates[~near & touched]
    if len(severe):
        failure = int(severe[-1])
        earlier = quiet[(quiet < failure) & (stage[quiet] == stage[failure])]
        if not len(earlier):
            earlier = quiet
        if len(earlier):
            return [(failure, 'actual_intervention_then_native_death'),
                    (int(earlier[-1]), 'actual_intervention_without_near_native_death')]
        return [(failure, 'actual_intervention_then_native_death')]
    if len(quiet):
        return [(int(quiet[-1]), 'actual_intervention_without_near_native_death')]
    target = candidates[near]
    index = int(target[-1] if len(target) else candidates[len(candidates) // 2])
    return [(index, 'actual_defer_at_a_legal_boundary')]


def main(args):
    identity()
    assert sha256(FORK_BINARY) == FORK_SHA
    training = read(args.student / 'verification.json')
    plan = read(args.student / 'plan.json')
    checkpoint = args.fit / 'terminal.ts'
    fixed = sha256(checkpoint)
    assert training['training_only'] and plan['training_only']
    assert training['actual_roots'] == training['native_full_replays'] == 8
    assert fixed == plan['checkpoint_sha256']
    assert set(plan['seeds']).isdisjoint(read(args.fit / 'plan.json')['protected_never_gradient'])
    records = {row['seed']: row for row in training['rows']}
    selected = [(entry, index, reason) for entry in records.values() for index, reason in select(entry)]
    assert set(records) == set(plan['seeds']) and 8 <= len(selected) <= 16
    for seed, record in records.items():
        audit = args.student / 'audit' / f'student-{seed}' / 'verification.json'
        assert sha256(audit) == record['proof_sha256'] and read(audit)['all_replayed576_equal']
    args.out.mkdir(exist_ok=False)
    short_root, ending_root = args.out / 'short', args.out / 'endings'
    short_root.mkdir()
    ending_root.mkdir()
    paths = [Path(__file__), ROOT / 'tools/rl/v1654_repeated_policy_onpolicy_branches.py',
             ROOT / 'tools/rl/v1655_repeated_student_fullending_pairs.py']
    for path in paths:
        shutil.copy2(path, args.out / path.name)
    save_json(args.out / 'plan.json', {'training_only': True, 'gradient_updates': 0, 'checkpoint_sha256': fixed,
        'student_evidence_sha256': sha256(args.student / 'verification.json'), 'fork_sha256': FORK_SHA,
        'SDL_AUDIODRIVER': 'dummy', 'sources': {str(p.relative_to(ROOT)): sha256(p) for p in paths},
        'queries': [[r['seed'], i, reason] for r, i, reason in selected],
        'scope': 'sampling uses recorded deaths only to choose training origins; real branches run the same frozen online model'})
    short, endings = [], []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as forks:
        requests = [forks.submit(probe, (r, i, checkpoint, fixed, short_root / f"seed-{r['seed']}-index-{i}"))
                    for r, i, _ in selected]
        for completed in as_completed(requests):
            short.append(completed.result())
            save_json(args.out / 'progress.json', {'short_origins': len(short), 'audited_endings': 0})
    # For each seed, measure the one prioritized origin already listed in the plan.
    by_query = {(row['seed'], row['source_index']): row for row in short}
    by_seed = {}
    for entry, index, _ in selected:
        by_seed.setdefault(entry['seed'], by_query[entry['seed'], index])
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as review:
        requests = [review.submit(paired, case, records[seed], checkpoint, ending_root) for seed, case in by_seed.items()]
        for completed in as_completed(requests):
            endings.append(completed.result())
            save_json(args.out / 'progress.json', {'short_origins': len(short), 'audited_endings': sum(len(r['arms']) for r in endings)})
    assert len(short) == len(selected) and len(endings) == len(records)
    result = {'training_only': True, 'gradient_updates': 0, 'native_short_origins': len(short),
        'native_short_branches': len(short) * len(CHOICES), 'native_short_replays': sum(len(r['audits']) for r in short),
        'actual_replayed_ending_arms': sum(len(r['arms']) for r in endings), 'actual_origins': len(endings),
        'exact_unchanged_full_suffixes': sum(arm['exact_source_suffix'] for r in endings for arm in r['arms']),
        'different_endings': sum(arm['normal_cleared'] != r['source_student_clear'] for r in endings for arm in r['arms'])}
    assert result['exact_unchanged_full_suffixes'] == result['actual_origins']
    save_json(args.out / 'verification.json', {
        **result, 'short_rows': sorted(short, key=lambda row: (row['seed'], row['source_index'])),
        'ending_rows': sorted(endings, key=lambda row: row['seed']),
    })
    print('expanded veto evidence', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'student', 'out'):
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
