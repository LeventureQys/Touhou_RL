"""Test the resource-supervised gate with the original natural selection panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1534_diverse_gate_selection as driver
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1542_west8_expanded_fit import UPDATES
from tools.rl.v1543_west8_expanded_selection import verify_training
from touhou_rl.training_arena.logic import sha256


def verify(fit, trained, data):
    control, _ = verify_training(fit, 'winning_bound')
    proof = json.loads((trained / 'verification.json').read_text())
    assert sha256(trained / 'policy.ts') == proof['checkpoint_sha256']
    assert sha256(trained / 'last.pt') == proof['training_state_sha256']
    assert sha256(data / 'measured_pairs_with_resources.npz') == proof['source_dataset_sha256']
    model = torch.jit.load(str(trained / 'policy.ts')).eval()
    saved = torch.load(trained / 'last.pt', map_location='cpu', weights_only=False)
    steps = [int(v['step']) for v in saved['optimizer_state']['state'].values()]
    assert steps == [UPDATES] * 6
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in saved['model_state'].items())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in control.state_dict().items() if not k.startswith('head.'))
    protocol = json.loads((fit / 'protocol.json').read_text())
    with np.load(data / 'measured_pairs_with_resources.npz', allow_pickle=False) as z:
        use = z['resource_gradient_allowed']
        assert int(use.sum()) == proof['resource_gradient_rows']
        assert not set(z['seed'][use]) & set(protocol['selection_roots_never_gradient'] + protocol['fresh_validation_roots'])
        assert np.isfinite(z['entry6B_resource_delta'][use]).all()
    return model, proof['checkpoint_sha256'], steps


def main(fit, trained, data, out):
    identity()
    model, checkpoint, steps = verify(fit, trained, data)
    driver.CHECKPOINT = trained / 'policy.ts'
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    p = json.loads((fit / 'protocol.json').read_text())
    roots = p['selection_roots_never_gradient']
    closure = {name: sha256(name) for name in ('tools/rl/v1546_west8_resource_aux.py',
        'tools/rl/v1547_west8_resource_selection.py', 'tools/rl/v1534_diverse_gate_selection.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')}
    save_json(out / 'plan.json', {'roots': roots, 'checkpoint_sha256': checkpoint, 'Adam_steps': steps,
        'source_sha256': closure, 'training_proof_sha256': sha256(trained / 'verification.json'),
        'evaluation': 'same natural 14 seeds; inspected in original matching trial, never gradient or fresh validation',
        'SDL_AUDIODRIVER': 'dummy', 'new_final_allocation': False})
    (out / 'audit').mkdir()
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for begin in range(0, len(roots), 8):
            assert sha256(driver.CHECKPOINT) == checkpoint
            assert all(sha256(k) == h for k, h in closure.items())
            seeds = roots[begin:begin + 8]
            driver.collect(out / 'campaigns', seeds, model)
            jobs = [(str(out / 'campaigns' / f'campaign-{s}'), str(out / 'audit' / f'campaign-{s}'), s == roots[0],
                str(driver.CHECKPOINT)) for s in seeds]
            checks.extend(pool.map(driver.audit, jobs))
            save_json(out / 'progress.json', {'games_audited': len(checks), 'candidate_clears': sum(x['candidate_clear'] for x in checks),
                'Phi_clears': sum(x['Phi_clear'] for x in checks)})
    identity()
    assert len(checks) == len(roots) and all(x['actual_actions_memory_rewards_checked'] for x in checks)
    assert sum(x['native_full576_replay'] for x in checks) == 1
    stats = {'checkpoint_sha256': checkpoint, 'candidate_clears': sum(x['candidate_clear'] for x in checks),
        'Phi_clears': sum(x['Phi_clear'] for x in checks), 'actual_cold_games': len(checks),
        'rescues': [x['seed'] for x in checks if x['candidate_clear'] and not x['Phi_clear']],
        'regressions': [x['seed'] for x in checks if x['Phi_clear'] and not x['candidate_clear']],
        'actual_interventions': sum(x['actual_interventions'] for x in checks), 'actual_controls': sum(x['controls'] for x in checks),
        'all_actual_controls_audited': True, 'one_complete_cold_native576_replay': True, 'new_final_allocation': False}
    save_json(out / 'verification.json', {**stats, 'audits': checks, 'goal_complete': False})
    print('resource-supervised natural panel', stats, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'trained', 'data', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    assert not args.out.exists()
    try:
        main(args.fit, args.trained, args.data, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
