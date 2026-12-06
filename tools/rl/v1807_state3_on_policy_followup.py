"""Collect second-move labels from audited natural starts of the fixed first policy."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1508_early_stage_paired_endings import run_state
from tools.rl.v1509_early_stage_paired_audit import reference, source_arrays
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1754_state3_movement_sweep import checked
from tools.rl.v1761_state3_relative_resources_fit import full_movement_hold
from tools.rl.v1804_state3_followup_comparison import load_rows
from touhou_rl.training_arena.logic import sha256
from touhou_rl.training_arena.stability import (
    FOLLOWUP_SCREEN_SEEDS, NATURAL_LATE_TRAINING, REPLICATION_FOLLOWUP_TRAINING, WIDE_FOLLOWUP_TRAINING,
)

ALREADY_MEASURED = {39602, 39610, 39612}
COHORTS = {38602: range(38602, 38611), 38900: range(38900, 38916), 39600: range(39600, 39616),
           WIDE_FOLLOWUP_TRAINING[0]: WIDE_FOLLOWUP_TRAINING,
           REPLICATION_FOLLOWUP_TRAINING[0]: REPLICATION_FOLLOWUP_TRAINING}


def second_clock(scope, first, first_age, later_only=False):
    cuts = np.flatnonzero(scope & ~np.r_[False, scope[:-1]])
    candidates = []
    for age in (105, 115):
        if age <= first_age:
            continue
        for start in cuts:
            index = int(start + age)
            if index >= len(scope) or not scope[start:index + 1].all():
                continue
            if index >= first + 4:
                candidates.append((index, age))
            break
    position = int(later_only)
    if len(candidates) <= position:
        return None
    index, age = sorted(candidates)[position]
    if index + 4 <= len(scope) and scope[index:index + 4].all():
        return age, index
    return None


def choose_moves(data, index, age, models):
    features = data['features']
    start = int(np.flatnonzero(data['stage'] == 5)[0])
    now = torch.from_numpy(features[index])
    current = int(data['action'][index])
    assert current % 2 == 0
    with torch.inference_mode():
        logits = reference()(now[:522])[0]
        assert int(logits.argmax()) == current
        choices = []
        for model in models:
            past = torch.from_numpy(features[max(start, index - model.state3_history_steps)])
            choices.append(int(model.state3_followup_logits(now, logits, age, index - start, past)[0].argmax()))
    assert all(option == 0 or option % 2 == 1 for option in choices)
    safest = np.argsort(-features[index, 339:393:3], kind='stable')[:2]
    moves = sorted({8, current // 4, *map(int, safest), *((option - 1) // 2 for option in choices if option)})
    return {'Phi': None, **{f'move-{j:02d}': j * 4 + current % 4 for j in moves}}, choices


def generate(target, source, index, arms):
    run_state(target, source, read(source / 'episode.json'), source_arrays(str(source)), index, reference(), arms=arms,
              selection='measured decision clock on the actual frozen first-policy path')


def main(args):
    identity()
    panel = registry()
    rows, first_hash = load_rows([args.first], 'first_move')
    if args.measured_first_seeds:
        expected = set(args.measured_first_seeds)
        training_seeds = set(NATURAL_LATE_TRAINING).union(*COHORTS.values())
        assert len(expected) == len(args.measured_first_seeds) and expected.issubset(training_seeds)
    else:
        expected = set(COHORTS[args.cohort_start])
    assert expected.isdisjoint(FOLLOWUP_SCREEN_SEEDS)
    assert set(rows) == expected
    excluded = set() if args.second_opportunity else expected & ALREADY_MEASURED
    selected = sorted(expected - excluded)
    torch.set_num_threads(1)
    models, proofs = [], {}
    for fit in args.fits:
        plan = read(fit / 'plan.json')
        report = read(fit / 'verification.json')
        assert plan['training_only'] and report['training_only'] and plan['registered_final_panels'] == panel
        assert set(selected).isdisjoint(plan['protected_never_gradient'])
        artifact = fit / 'followup.ts'
        assert sha256(artifact) == report['models']['followup']['checkpoint_sha256']
        models.append(torch.jit.load(str(artifact)).eval())
        assert models[-1].state3_max_commits == 2 and models[-1].uses_state3_followup
        proofs[str(fit)] = sha256(fit / 'verification.json')
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_only': True, 'selected_seeds': selected,
              'excluded_already_measured': sorted(excluded), 'registered_final_panels': panel,
              'later_opportunity_after_declining_the_first': args.second_opportunity,
              'source_first_policy_sha256': first_hash, 'first_proof_sha256': sha256(args.first / 'verification.json'),
              'candidate_proofs': proofs, 'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY),
              'SDL_AUDIODRIVER': 'dummy', 'arms': 'candidate picks, two geometric moves, original hold, move 08, and defer'})
    tasks, skipped, result = [], [], []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=ctx) as rollouts, ProcessPoolExecutor(max_workers=5, mp_context=ctx) as checks:
        pending = {}
        for seed in selected:
            row = rows[seed]
            source = Path(row['source'])
            with np.load(source / 'trajectory.npz', allow_pickle=False) as q:
                events = np.flatnonzero(q['option_decision'] & (q['option'] > 0))
                if not len(events):
                    skipped.append({'seed': seed, 'reason': 'no first move observed'})
                    continue
                assert len(events) == 1 and q['option'][events[0]] == 17
                first = int(events[0])
                first_age = int(q['state3_age'][first])
                # Native representation used by the existing independent origin finder.
                x = q['features']
                scope = (q['stage'] == 5) & (x[:, 11] > .5) & (x[:, 8] < .5) & (x[:, 3] == 0)
                actual = second_clock(scope, first, first_age, args.second_opportunity)
                if actual is not None:
                    assert q['state3_age'][actual[1]] == actual[0]
            if actual is None:
                skipped.append({'seed': seed, 'reason': 'no requested full hold in live scope'})
                continue
            age, index = actual
            data = source_arrays(str(source))
            arms, choices = choose_moves(data, index, age, models)
            target = args.out / f'seed-{seed}-second-age-{age}'
            info = {'seed': seed, 'first_age': first_age, 'second_age': age, 'first_index': first,
                    'second_index': index, 'first_path_clear': row['normal_cleared'], 'candidate_selections': choices}
            pending[rollouts.submit(generate, target, source, index, arms)] = (info, target, arms)
        for completed in as_completed(pending):
            completed.result()
            info, target, arms = pending[completed]
            tasks.append((info, [checks.submit(checked, (target, arm)) for arm in arms]))
            save_json(args.out / 'progress.json', {'generated_second_origins': len(tasks), 'skipped': skipped})
        for row, jobs in tasks:
            arms = sorted((job.result() for job in as_completed(jobs)), key=lambda item: item['arm'])
            assert next(a for a in arms if a['arm'] == 'Phi')['normal_cleared'] == row['first_path_clear']
            for item in arms:
                item['full_hold_in_deployable_scope'] = item['arm'] == 'Phi' or bool(full_movement_hold(item))
            result.append({**row, 'arms': arms})
    assert registry() == panel and len(result) + len(skipped) == len(selected)
    all_arms = [a for row in result for a in row['arms']]
    valid = [(row, a) for row in result for a in row['arms'] if a['full_hold_in_deployable_scope']]
    rescues = [(row['seed'], a['arm']) for row, a in valid if not row['first_path_clear'] and a['normal_cleared']]
    regressions = [(row['seed'], a['arm']) for row, a in valid if row['first_path_clear'] and not a['normal_cleared']]
    result.sort(key=lambda row: row['seed'])
    report = {'training_only': True, 'actual_second_origins': len(result), 'actual_native_replays': len(all_arms),
              'actual_controls': sum(a['decisions'] for a in all_arms), 'rescued_actions': len(rescues),
              'rescued_origins': len(set(s for s, _ in rescues)), 'regressed_actions': len(regressions),
              'private_audio_configs_muted': 2 * len(all_arms), 'skipped': skipped, 'rows': result}
    save_json(args.out / 'verification.json', report)
    print({k: v for k, v in report.items() if k != 'rows'}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--first', type=Path, required=True)
    parser.add_argument('--fits', type=Path, nargs='+', required=True)
    cohort = parser.add_mutually_exclusive_group()
    cohort.add_argument('--cohort-start', type=int, choices=sorted(COHORTS), default=39600)
    cohort.add_argument('--expanded-cohort', dest='cohort_start', action='store_const', const=38900)
    cohort.add_argument('--measured-first-seeds', nargs='+', type=int)
    parser.add_argument('--second-opportunity', action='store_true')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
