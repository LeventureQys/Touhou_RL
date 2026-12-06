"""Compare the two refits with their parent and Phi on fresh training-side starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI, roll, verify
from touhou_rl.training_arena.logic import sha256

SEEDS = tuple(range(37900, 37908))


def main(args):
    identity()
    parent_path = args.parent / 'terminal.ts'
    plan = read(args.refit / 'plan.json')
    proof = read(args.refit / 'verification.json')
    prior_check = read(args.parent / 'verification.json')
    assert plan['training_only'] and proof['frozen_Phi'] and proof['actual_gradient_updates'] == 1600
    assert sha256(parent_path) == plan['parent_sha256'] == prior_check['models']['terminal']['checkpoint_sha256']
    excluded = set(plan['fitted_seeds']) | set(plan['protected_never_gradient'])
    excluded.update(read(PROTOCOL)['development_roots'])
    registry = {path.name: sha256(path) for path in REGISTRY.glob('panel-*.json')}
    for name in registry:
        excluded.update(read(REGISTRY / name)['seeds'])
    assert set(SEEDS).isdisjoint(excluded)
    paths = {'Phi': PHI, 'parent': parent_path, 'balanced': args.refit / 'balanced.ts',
             'onpolicy_return': args.refit / 'onpolicy_return.ts'}
    hashes = {key: sha256(file) for key, file in paths.items()}
    assert all(hashes[key] == model['checkpoint_sha256'] for key, model in proof['models'].items())
    args.out.mkdir(exist_ok=False)
    (args.out / 'audit').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_side_selection_only': True, 'seeds': SEEDS,
        'always_exclude_from_gradients': True, 'reservation_valid_if_interrupted': True,
        'no_threshold_tuning_on_these_games': True, 'no_final_acceptance': True,
        'checkpoint_sha256': hashes, 'refit_proof_sha256': sha256(args.refit / 'verification.json'),
        'Phi_sha256': sha256(REFERENCE), 'simulator_sha256': sha256(BINARY), 'SDL_AUDIODRIVER': 'dummy',
        'final_registry': registry, 'minimum_positive_screen': 'at least two net extra clears versus both parent and Phi, zero lost Phi wins',
        'source_sha256': {name: sha256(ROOT / name) for name in (
            'tools/rl/v1662_repeat_refit_training_gate.py', 'tools/rl/v1652_repeated_early_option_cold_audit.py',
            'tools/rl/v1352_temporal_option_campaigns.py', 'tools/rl/v1349_temporal_option_audit.py')}})
    results = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=3, mp_context=ctx) as runners, ProcessPoolExecutor(max_workers=4, mp_context=ctx) as auditors:
        for start in (0, 4):
            batch = SEEDS[start:start + 4]
            assert all(sha256(path) == hashes[key] for key, path in paths.items())
            tasks = {key: runners.submit(roll, args.out / key, batch, path) for key, path in paths.items()}
            endings = {key: {row['seed']: row['normal_cleared'] for row in task.result()} for key, task in tasks.items()}
            assert all(set(outcomes) == set(batch) for outcomes in endings.values())
            checks = []
            for seed in batch:
                changed = len({outcomes[seed] for outcomes in endings.values()}) > 1
                for key, path in paths.items():
                    checks.append(auditors.submit(verify, args.out, key, seed, path, changed or seed == SEEDS[0]))
            results.extend(task.result() for task in checks)
            save_json(args.out / 'progress.json', {'audited_games': len(results),
                'clears': {key: sum(r['normal_cleared'] for r in results if r['policy'] == key) for key in paths}})
    assert len(results) == len(SEEDS) * len(paths) and all(row['6B_changed_controls'] == 0 for row in results)
    assert registry == {path.name: sha256(path) for path in REGISTRY.glob('panel-*.json')}
    wins = {key: {row['seed'] for row in results if row['policy'] == key and row['normal_cleared']} for key in paths}
    by_model = {key: {'clears': len(value), 'rescued_vs_Phi': sorted(value - wins['Phi']),
        'lost_vs_Phi': sorted(wins['Phi'] - value), 'rescued_vs_parent': sorted(value - wins['parent']),
        'lost_vs_parent': sorted(wins['parent'] - value), 'actual_intervention_starts': sum(
            row['option_starts'] for row in results if row['policy'] == key)} for key, value in wins.items()}
    pass_screen = [key for key in ('balanced', 'onpolicy_return') if wins['Phi'].issubset(wins[key])
                   and len(wins[key]) >= max(len(wins['Phi']), len(wins['parent'])) + 2]
    summary = {'training_side_selection_only': True, 'actual_audited_games': len(results),
        'actual_controls': sum(row['decisions'] for row in results),
        'full_native_replays': sum(row['native_replayed'] for row in results),
        'models': by_model, 'predeclared_positive_training_screen': pass_screen, 'gradient_updates': 0,
        'no_final_acceptance': True, 'registry_unchanged': True}
    save_json(args.out / 'verification.json', {**summary, 'rows': results})
    print('fresh training-side gate', summary, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'refit', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
