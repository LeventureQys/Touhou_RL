"""Test frozen vetoes, the proposer, and Phi on unseen training-side starts."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v431_audio_cfg_audit import decode
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import BINARY, REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import read
from tools.rl.v1652_repeated_early_option_cold_audit import PHI, roll, verify
from tools.rl.v1660_repeat_audio_registry_audit import FIELDS
from tools.rl.v1666_repeat_resource_gate_fit import SCREEN
from touhou_rl.training_arena.logic import sha256

TRANSFER_SCREEN = tuple(range(38300, 38308))


def main(args):
    identity()
    fit = read(args.fit / 'plan.json')
    proof = read(args.fit / 'verification.json')
    if args.transfer:
        seeds = TRANSFER_SCREEN
        fitted = fit['fitted_roots']
        assert proof['legacy_measured_arms'] > 0 and proof['actual_gradient_updates'] == 6000
    else:
        seeds = SCREEN
        fitted = fit['fitted_seeds']
        assert fit['training_screen_seeds'] == list(seeds)
        assert set(seeds).issubset(fit['protected_never_gradient']) and proof['actual_gradient_updates'] == 9000
    assert proof['training_only'] and proof['frozen_Phi'] and set(seeds).isdisjoint(fitted)
    policies = {'Phi': PHI, 'parent': args.parent / 'terminal.ts',
                'ending': args.fit / 'ending.ts', 'resource': args.fit / 'resource.ts'}
    checkpoint = {key: sha256(file) for key, file in policies.items()}
    assert checkpoint['parent'] == fit['parent_sha256']
    assert all(checkpoint[key] == model['checkpoint_sha256'] for key, model in proof['models'].items())
    registry = {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    assert set(seeds).isdisjoint(s for p in REGISTRY.glob('panel-*.json') for s in read(p)['seeds'])
    args.out.mkdir(exist_ok=False)
    (args.out / 'audit').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_side_selection_only': True, 'seeds': seeds,
        'permanently_exclude_from_gradients': True, 'reserve_even_if_interrupted': True, 'checkpoint_sha256': checkpoint,
        'fit_proof_sha256': sha256(args.fit / 'verification.json'), 'no_final_acceptance': True, 'registered_final_panels': registry,
        'minimum_positive_screen': 'two net extra clears over Phi and zero lost Phi wins', 'no_threshold_tuning': True,
        'SDL_AUDIODRIVER': 'dummy', 'Phi_sha256': sha256(REFERENCE), 'simulator_sha256': sha256(BINARY),
        'source_sha256': {str(p.relative_to(ROOT)): sha256(p) for p in (Path(__file__),
            ROOT/'tools/rl/v1652_repeated_early_option_cold_audit.py', ROOT/'tools/rl/v1352_temporal_option_campaigns.py',
            ROOT/'tools/rl/v1349_temporal_option_audit.py')}})
    rows = []
    ctx = multiprocessing.get_context('spawn')
    with ProcessPoolExecutor(max_workers=4, mp_context=ctx) as runner, ProcessPoolExecutor(max_workers=4, mp_context=ctx) as audit:
        for start in (0, 4):
            batch = seeds[start:start+4]
            assert all(sha256(file) == checkpoint[key] for key, file in policies.items())
            running = {key: runner.submit(roll, args.out/key, batch, file) for key, file in policies.items()}
            ends = {key: {row['seed']: row['normal_cleared'] for row in task.result()} for key, task in running.items()}
            assert all(set(ends[key]) == set(batch) for key in policies)
            tasks = [audit.submit(verify, args.out, key, seed, file,
                                  seed == seeds[0] or len({end[seed] for end in ends.values()}) > 1)
                     for seed in batch for key, file in policies.items()]
            rows.extend(task.result() for task in tasks)
            save_json(args.out / 'progress.json', {'audited_games': len(rows), 'clears': {
                key: sum(row['normal_cleared'] for row in rows if row['policy'] == key) for key in policies}})
    assert len(rows) == len(seeds) * len(policies) and all(row['6B_changed_controls'] == 0 for row in rows)
    wins = {key: {row['seed'] for row in rows if row['policy'] == key and row['normal_cleared']} for key in policies}
    by_model = {key: {'clears': len(won), 'rescued_vs_Phi': sorted(won - wins['Phi']), 'lost_vs_Phi': sorted(wins['Phi'] - won),
        'starts': sum(row['option_starts'] for row in rows if row['policy'] == key)} for key, won in wins.items()}
    selected = [key for key in ('ending', 'resource') if wins['Phi'].issubset(wins[key]) and len(wins[key] - wins['Phi']) >= 2]
    files = list(args.out.glob('*/campaign-*/game/th08.cfg')) + list(args.out.glob('audit/*/engine/game/th08.cfg'))
    n_native = sum(row['native_replayed'] for row in rows)
    assert len(files) == len(rows) + n_native
    for p in files:
        audio = decode(p)
        assert all(audio.get(k) == 0 for k in FIELDS), str(p)
    assert registry == {p.name: sha256(p) for p in REGISTRY.glob('panel-*.json')}
    result = {'training_side_selection_only': True, 'audited_games': len(rows), 'complete_native_replays': n_native,
        'all_actual_controls': sum(row['decisions'] for row in rows), 'private_audio_configs_muted': len(files), 'models': by_model,
        'positive_screen': selected, 'gradient_updates': 0, 'no_final_acceptance': True, 'registry_unchanged': True}
    save_json(args.out / 'verification.json', {**result, 'rows': rows})
    print('resource gate native screen', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('parent', 'fit', 'out'):
        parser.add_argument('--' + key, type=Path, required=True)
    parser.add_argument('--transfer', action='store_true')
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
