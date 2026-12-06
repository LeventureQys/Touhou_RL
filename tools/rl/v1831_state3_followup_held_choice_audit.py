"""Measure previously unseen leave-one-seed-group follow-up choices on native paths."""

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
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1738_stage5_state3_targets import outcome
from tools.rl.v1743_stage5_state3_fit import evaluate
from tools.rl.v1754_state3_movement_sweep import checked
from tools.rl.v1755_state3_context_fit import HISTORY
from tools.rl.v1761_state3_relative_resources_fit import full_movement_hold
from tools.rl.v1790_state3_followup_fit import collect
from tools.rl.v1807_state3_on_policy_followup import generate
from touhou_rl.training_arena.logic import sha256


def main(args):
    identity()
    torch.set_num_threads(1)
    panel = registry()
    plan = read(args.fit / 'plan.json')
    proof = read(args.fit / 'verification.json')
    assert plan['training_only'] and proof['training_only'] and proof['actual_gradient_updates'] > 0
    assert plan['registered_final_panels'] == proof['registered_final_panels'] == panel
    roots = sorted(seed for fold in plan['whole_seed_folds'] for seed in fold)
    assert roots == plan['fitted_roots'] and len(roots) == len(set(roots))
    paths = args.paired
    assert {str(p): sha256(p / 'verification.json') for p in paths} == plan['paired_proofs']

    # The score rows predate this audit. Reconstruct them in the original input order.
    origins = {}
    data = collect(paths, plan, panel, origins, history_steps=plan.get('state3_history_steps', HISTORY))
    if plan.get('enabled_state3_clocks') == [85, 115]:
        selected = data['age_decisions'] == 115
        data = {name: values[selected] for name, values in data.items()}
        origins = {key: value for key, value in origins.items() if key[2] == 115}
    assert len(origins) == len(data['seed'])
    table = args.fit / 'training_targets.npz'
    assert sha256(table) == proof['training_targets_sha256']
    with np.load(table, allow_pickle=False) as frozen:
        assert set(frozen.files) == set(data)
        for name, values in data.items():
            np.testing.assert_array_equal(frozen[name], values)
    scoring = proof['models']['followup']
    score_file = args.fit / 'followup_out_of_fold.npy'
    assert sha256(score_file) == scoring['out_of_fold_scores_sha256']
    assert sha256(args.fit / 'followup.ts') == scoring['checkpoint_sha256']
    scores = np.load(score_file, allow_pickle=False)
    actual = data['outcomes'].copy()
    prior = data['prior'].argmax(-1)
    calibration = scoring['changed_path_calibration']
    margin = calibration['margin']
    assert evaluate(scores, actual, margin) == calibration
    deployed = scores.copy()
    deployed[:, 1:] -= margin
    options = deployed.argmax(-1)
    unknown = np.flatnonzero(actual[np.arange(len(options)), options] < 0)
    assert len(unknown) == calibration['unmeasured'] > 0
    sources = list(origins.values())

    args.out.mkdir(exist_ok=False)
    for src in (Path(__file__), ROOT / 'tools/rl/v1790_state3_followup_fit.py', ROOT / 'tools/rl/v1807_state3_on_policy_followup.py'):
        shutil.copy2(src, args.out / src.name)
    save_json(args.out / 'plan.json', {
        'training_only': True, 'registered_final_panels': panel, 'fitted_roots': roots,
        'fit_proof_sha256': sha256(args.fit / 'verification.json'), 'paired_proofs': plan['paired_proofs'],
        'checkpoint_sha256': scoring['checkpoint_sha256'], 'out_of_fold_scores_sha256': sha256(score_file),
        'Phi_sha256': sha256(REFERENCE), 'binary_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy',
        'choices': [{'origin_row': int(j), 'seed': int(data['seed'][j]), 'option': int(options[j])} for j in unknown],
    })
    rows = []
    context = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as rollouts, ProcessPoolExecutor(max_workers=4, mp_context=context) as audits:
        pending = {}
        for j in map(int, unknown):
            source, first_index, first_age = sources[j]
            seed, index, age = (int(data[name][j]) for name in ('seed', 'index', 'age_decisions'))
            assert seed in roots and options[j] % 2 == 1 and index >= first_index + 4
            move = int((options[j] - 1) // 2)
            arm = f'move-{move:02d}'
            destination = args.out / f'row-{j}-seed-{seed}-age-{age}'
            job = rollouts.submit(generate, destination, source, index, {'Phi': None, arm: move * 4 + int(prior[j]) % 4})
            pending[job] = (j, seed, index, age, first_index, first_age, destination, arm)
        checks = []
        for job in as_completed(pending):
            job.result()
            j, seed, index, age, first_index, first_age, destination, arm = pending[job]
            proofs = [audits.submit(checked, (destination, name)) for name in ('Phi', arm)]
            checks.append((j, seed, index, age, first_index, first_age, proofs))
        for j, seed, index, age, first_index, first_age, proofs in checks:
            baseline, branch = [job.result() for job in proofs]
            baseline['full_hold_in_deployable_scope'] = True
            branch['full_hold_in_deployable_scope'] = bool(full_movement_hold(branch))
            option, clear, _ = outcome(baseline, seed, index, int(prior[j]))
            assert option == 0 and clear == actual[j, 0]
            option, clear, _ = outcome(branch, seed, index, int(prior[j]))
            assert option == options[j]
            if branch['full_hold_in_deployable_scope']:
                actual[j, option] = int(clear)
            rows.append({'origin_row': j, 'seed': seed, 'first_index': first_index, 'first_age': first_age,
                         'second_index': index, 'second_age': age, 'first_path_clear': bool(actual[j, 0]),
                         'held_choice': option, 'arms': [baseline, branch]})
    assert registry() == panel
    after = evaluate(scores, actual, margin)
    report = {'training_only': True, 'actual_native_replays': 2 * len(rows),
              'actual_controls': sum(arm['decisions'] for row in rows for arm in row['arms']),
              'private_audio_configs_muted': 4 * len(rows), 'before': calibration, 'after': after}
    save_json(args.out / 'verification.json', {**report, 'rows': sorted(rows, key=lambda row: row['origin_row'])})
    print('measured held follow-up', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--paired', type=Path, nargs='+', required=True)
    parser.add_argument('--out', type=Path, required=True)
    options = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not options.out.exists()
    try:
        main(options)
    except Exception as error:
        if options.out.is_dir():
            save_json(options.out / 'execution_failure.json', {'error': repr(error)})
        raise
