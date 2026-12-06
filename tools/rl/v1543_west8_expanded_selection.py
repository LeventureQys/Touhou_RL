"""Compare the frozen matched West8 candidates in full natural Normal games."""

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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1542_west8_expanded_fit import UPDATES
from touhou_rl.training_arena.logic import sha256

ARMS = ('measured', 'winning_bound')


def verify_training(fit, arm):
    out = fit / arm
    proof = json.loads((out / 'verification.json').read_text())
    aggregate = json.loads((fit / 'verification.json').read_text())
    plan = json.loads((fit / 'protocol.json').read_text())
    assert aggregate['protocol_sha256'] == sha256(fit / 'protocol.json')
    assert aggregate['data_sha256'] == proof['data_sha256'] == sha256(fit / 'measured_pairs.npz')
    assert aggregate['anchor_sha256'] == sha256(fit / 'winning_anchors.npz')
    assert proof['checkpoint_sha256'] == sha256(out / 'policy.ts')
    assert proof['training_state_sha256'] == sha256(out / 'last.pt')
    loaded = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    steps = [int(s['step']) for s in loaded['optimizer_state']['state'].values()]
    assert steps == [UPDATES] * 4
    model = torch.jit.load(str(out / 'policy.ts')).eval()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in loaded['model_state'].items())
    reference = torch.jit.load(str(REFERENCE)).eval()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in reference.state_dict().items())
    with np.load(fit / 'measured_pairs.npz', allow_pickle=False) as z:
        features, labels, train = torch.from_numpy(z['features']), z['delta'], z['gradient_allowed']
        assert set(z['seed'][train]).isdisjoint(plan['selection_roots_never_gradient'])
        assert np.array_equal(train, np.isin(z['seed'], plan['measured_gradient_allowed_roots']))
    with np.load(fit / 'winning_anchors.npz', allow_pickle=False) as z:
        assert set(z['seed']) == set(plan['anchor_roots'])
        assert set(z['seed']).isdisjoint(plan['selection_roots_never_gradient'])
    with torch.inference_mode():
        logits = torch.stack([reference(x[:522])[0] for x in features])
        encoded = model.context(features, logits)
        assert torch.equal(encoded[train].mean(0), model.mean)
        assert torch.equal(encoded[train].std(0).clamp_min(.05), model.scale)
        assert torch.equal(model.normalized(features, logits)[train & (labels == 1)], model.centres)
    return model, {'checkpoint_sha256': proof['checkpoint_sha256'], 'Adam_steps': steps,
        'all_export_and_frozen_reference_tensors_equal': True, 'gradient_normalization_and_support_reconstructed': True,
        'no_selection_root_in_measured_or_anchor_gradients': True, 'training_proof_sha256': sha256(out / 'verification.json')}


def panel(fit, arm, out):
    identity()
    model, verified = verify_training(fit, arm)
    plan = json.loads((fit / 'protocol.json').read_text())
    roots = plan['selection_roots_never_gradient']
    assert len(roots) == len(set(roots)) and not set(roots) & set(plan['measured_gradient_allowed_roots'] + plan['anchor_roots'])
    driver.CHECKPOINT = fit / arm / 'policy.ts'
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    source_files = [Path(x) for x in ('tools/rl/v1534_diverse_gate_selection.py', 'tools/rl/v1533_diverse_gate.py',
        'tools/rl/v1542_west8_expanded_fit.py', 'tools/rl/v1543_west8_expanded_selection.py',
        'touhou_rl/training_arena/campaign_logic.py', 'touhou_rl/training_arena/logic.py')]
    closure = {str(p): sha256(p) for p in source_files}
    save_json(out / 'plan.json', {'arm': arm, 'roots': roots, 'training': str(fit / arm),
        'training_audit': verified, 'source_sha256': closure, 'SDL_AUDIODRIVER': 'dummy'})
    (out / 'audit').mkdir()
    checks = []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
        for begin in range(0, len(roots), 8):
            seeds = roots[begin:begin + 8]
            assert all(sha256(k) == v for k, v in closure.items())
            assert sha256(driver.CHECKPOINT) == verified['checkpoint_sha256']
            driver.collect(out / 'campaigns', seeds, model)
            jobs = [(str(out / 'campaigns' / f'campaign-{s}'), str(out / 'audit' / f'campaign-{s}'), s == roots[0],
                str(driver.CHECKPOINT)) for s in seeds]
            checks.extend(pool.map(driver.audit, jobs))
            save_json(out / 'progress.json', {'audited_episodes': len(checks), 'candidate_clears': sum(c['candidate_clear'] for c in checks),
                'Phi_clears': sum(c['Phi_clear'] for c in checks)})
    identity()
    assert [c['seed'] for c in checks] == roots and all(c['actual_actions_memory_rewards_checked'] for c in checks)
    assert sum(c['native_full576_replay'] for c in checks) == 1
    stats = {'arm': arm, 'checkpoint_sha256': verified['checkpoint_sha256'], 'actual_cold_games': len(checks),
        'candidate_clears': sum(c['candidate_clear'] for c in checks), 'Phi_clears': sum(c['Phi_clear'] for c in checks),
        'rescued_roots': [c['seed'] for c in checks if c['candidate_clear'] and not c['Phi_clear']],
        'regressed_roots': [c['seed'] for c in checks if c['Phi_clear'] and not c['candidate_clear']],
        'actual_interventions': sum(c['actual_interventions'] for c in checks), 'actual_controls': sum(c['controls'] for c in checks),
        'all_actual_controls_audited': True, 'one_complete_cold_native576_replay': True}
    save_json(out / 'verification.json', {**stats, 'audits': checks, 'goal_complete': False})
    print('closed normal panel', stats, flush=True)


def select(fit):
    results = []
    for arm in ARMS:
        file = fit / f'{arm}-selection' / 'verification.json'
        proof = json.loads(file.read_text())
        assert proof['arm'] == arm and proof['all_actual_controls_audited']
        assert proof['one_complete_cold_native576_replay']
        assert proof['checkpoint_sha256'] == sha256(fit / arm / 'policy.ts')
        results.append({**proof, 'panel_proof_sha256': sha256(file)})
    winner = max(results, key=lambda r: (r['candidate_clears'] - r['Phi_clears'], -len(r['regressed_roots']), -r['actual_interventions']))
    p = json.loads((fit / 'protocol.json').read_text())
    assert all([x['seed'] for x in r['audits']] == p['selection_roots_never_gradient'] for r in results)
    proceed = winner['candidate_clears'] > winner['Phi_clears'] and not winner['regressed_roots']
    save_json(fit / 'selected_candidate.json', {'arm': winner['arm'], 'checkpoint_sha256': winner['checkpoint_sha256'],
        'proceed_fresh_validation': proceed, 'proceed_development': False, 'results': [
            {k: v for k, v in item.items() if k != 'audits'} for item in results], 'goal_complete': False})
    print('selection', winner['arm'], winner['candidate_clears'], '/', winner['actual_cold_games'],
        'Phi', winner['Phi_clears'], 'ready for fresh validation', proceed, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--arm', choices=ARMS)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    if args.arm is None:
        select(args.fit)
    else:
        assert args.out is not None and not args.out.exists()
        try:
            panel(args.fit, args.arm, args.out)
        except Exception as error:
            if args.out.is_dir():
                save_json(args.out / 'execution_failure.json', {'error': repr(error)})
            raise
