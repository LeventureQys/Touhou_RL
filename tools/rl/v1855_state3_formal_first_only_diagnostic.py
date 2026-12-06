"""Attribute formal outcome changes to the first or second intervention without fitting."""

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
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1562_stage5_formal_development import BASELINE, PROTOCOL
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import roll
from tools.rl.v1724_stage5_handoff_screen import registry
from tools.rl.v1729_stage5_handoff_formal import verify
from tools.rl.v1804_state3_followup_comparison import compare_path
from touhou_rl.training_arena.logic import sha256


def first_commit(row):
    source = Path(row['source'])
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        starts = np.flatnonzero(data['option_decision'] & (data['option'] > 0))
        return (int(starts[0]), int(data['option'][starts[0]])) if len(starts) else None


def main(args):
    identity()
    panel = registry()
    formal_plan = read(args.formal / 'plan.json')
    formal_report = read(args.formal / 'verification.json')
    formal_rows = {row['seed']: row for row in formal_report['rows']}
    assert set(formal_rows) == set(read(PROTOCOL)['development_roots'])
    assert len(formal_rows) == formal_report['actual_native_full_replays'] == 32
    assert formal_plan['chosen_arm'] == 'followup' and formal_plan['registered_final_panels'] == panel
    assert formal_plan['checkpoint_sha256'] == formal_report['checkpoint_sha256']
    baseline = {row['seed']: row for row in read(BASELINE)['episodes']}
    selected = sorted(seed for seed, row in formal_rows.items() if row['normal_cleared'] != row['Phi_clear'])
    assert selected and set(selected) == set(formal_report['rescues'] + formal_report['regressions'])
    checkpoint = args.first / 'first_move.ts'
    checkpoint_sha = sha256(checkpoint)
    first = read(args.first / 'verification.json')
    assert first['frozen_Phi'] and checkpoint_sha == first['models']['first_move']['checkpoint_sha256']
    for seed in selected:
        row = formal_rows[seed]
        assert row['complete_independent_native_replay'] and row['Phi_clear'] == baseline[seed]['normal_cleared']
        assert sha256(args.formal / 'audit' / f'campaign-{seed}' / 'verification.json') == row['audit_sha256']
    args.out.mkdir(exist_ok=False)
    (args.out / 'audit').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'diagnostic_only': True, 'never_gradient': True, 'selected_development_seeds': selected,
              'formal_proof_sha256': sha256(args.formal / 'verification.json'), 'first_only_sha256': checkpoint_sha,
              'registered_final_panels': panel, 'SDL_AUDIODRIVER': 'dummy'})
    context = multiprocessing.get_context('spawn')
    rows = []
    with ProcessPoolExecutor(max_workers=2, mp_context=context) as players, ProcessPoolExecutor(max_workers=4, mp_context=context) as audit_pool:
        for i in range(0, len(selected), 8):
            batch = selected[i:i + 8]
            games = [players.submit(roll, args.out / 'campaigns', batch[j:j+4], checkpoint) for j in range(0, len(batch), 4)]
            assert [row['seed'] for job in games for row in job.result()] == batch
            jobs = [audit_pool.submit(verify, args.out, seed, checkpoint, baseline[seed]) for seed in batch]
            for job in jobs:
                control = job.result()
                seed = control['seed']
                candidate = formal_rows[seed]
                share_first = first_commit(control) == first_commit(candidate)
                first_cleared = control['normal_cleared']
                same_controls, second = None, None
                if share_first:
                    a = {**control, 'option_starts': control['stage5_option_starts']}
                    b = {**candidate, 'option_starts': candidate['stage5_option_starts']}
                    same_controls, second = compare_path(a, b)
                rows.append({'seed': seed, 'Phi_clear': candidate['Phi_clear'], 'first_only_clear': first_cleared,
                             'full_candidate_clear': candidate['normal_cleared'], 'same_first_commit': share_first,
                             'verified_same_prefix_controls': same_controls, 'second_option': second, 'control': control})
    assert registry() == panel
    report = {'diagnostic_only': True, 'never_gradient': True, 'full_independent_native_replays': len(rows),
              'second_action_changed_outcome': [r['seed'] for r in rows if r['same_first_commit'] and r['first_only_clear'] != r['full_candidate_clear']],
              'different_first_commit': [r['seed'] for r in rows if not r['same_first_commit']],
              'actual_controls': sum(r['control']['native_controls'] for r in rows)}
    save_json(args.out / 'verification.json', {**report, 'rows': rows})
    print('formal attribution only', report, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('formal', 'first', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    main(parser.parse_args())
