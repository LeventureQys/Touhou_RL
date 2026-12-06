"""Evaluate only the frozen selected West8 candidate on the untouched validation cohort."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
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
from tools.rl import v1534_diverse_gate_selection as student
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1453_group_macro_campaigns import batch_campaigns
from tools.rl.v1454_group_macro_audit import audit as audit_phi
from tools.rl.v1470_group_macro_acceptance import required_sources
from tools.rl.v1526_once_correction_acceptance import audit as audit_student
from tools.rl.v1539_retention_new_validation import PHI, PROTOCOL
from tools.rl.v1541_west8_trigger_endings import identity
from tools.rl.v1543_west8_expanded_selection import verify_training
from touhou_rl.training_arena.logic import sha256


def audit(job):
    kind, source, out, replay, checkpoint = job
    if kind == 'candidate':
        return audit_student((str(source), str(out), replay, str(checkpoint)))
    return audit_phi(source, PHI, out, replay=replay)


def compare(candidate_path, phi_path, r, b):
    assert r['seed'] == b['seed'] and r['reset_state'] == b['reset_state'] and r['reset_hash'] == b['reset_hash']
    assert r['binary_sha256'] == b['binary_sha256'] and r['recipe'] == b['recipe']
    with np.load(candidate_path / 'trajectory.npz', allow_pickle=False) as ca, np.load(phi_path / 'trajectory.npz', allow_pickle=False) as ph:
        a, p = ca['action'], ph['action']
        n = min(len(a), len(p))
        different = np.flatnonzero(a[:n] != p[:n])
        index = int(different[0]) if len(different) else None
        if index is None:
            assert np.array_equal(a, p) and np.array_equal(ca['features'], ph['features'])
            assert r['final_state'] == b['final_state'] and r['final_native_status'] == b['final_native_status']
        else:
            assert np.array_equal(ca['features'][:index + 1], ph['features'][:index + 1])
    return {'seed': r['seed'], 'candidate_clear': r['normal_cleared'], 'Phi_clear': b['normal_cleared'],
        'interventions': r['actual_interventions'], 'first_physical_divergence': index,
        'exact_original_prefix': True, 'candidate_record_sha256': sha256(candidate_path / 'episode.json'),
        'Phi_record_sha256': sha256(phi_path / 'episode.json')}


def main(fit, out):
    selection_file = fit / 'selected_candidate.json'
    selected = json.loads(selection_file.read_text())
    if not selected['proceed_fresh_validation']:
        print('unqualified selection: no validation run or seed claim created', flush=True)
        return 2
    identity()
    model, training = verify_training(fit, selected['arm'])
    checkpoint = fit / selected['arm'] / 'policy.ts'
    assert training['checkpoint_sha256'] == selected['checkpoint_sha256']
    p = json.loads((fit / 'protocol.json').read_text())
    old = json.loads((PROTOCOL / 'protocol.json').read_text())
    roots = p['fresh_validation_roots']
    assert roots == list(range(37200, 37232)) == old['new_validation_roots_never_gradient_or_model_selection']
    assert set(roots).isdisjoint(p['selection_roots_never_gradient'] + p['measured_gradient_allowed_roots'] + p['anchor_roots'])
    actual_phi = torch.jit.load(str(PHI)).eval()
    ref = torch.jit.load(str(REFERENCE)).eval()
    assert not actual_phi.enabled and all(torch.equal(v, actual_phi.reference.state_dict()[k]) for k, v in ref.state_dict().items())
    student.CHECKPOINT = checkpoint
    additional = [f'tools/rl/{name}.py' for name in ('v1526_once_correction_acceptance', 'v1534_diverse_gate_selection',
        'v1541_west8_trigger_endings', 'v1542_west8_expanded_fit', 'v1543_west8_expanded_selection', 'v1544_west8_expanded_validation')]
    closure = {f: sha256(f) for f in sorted(set(required_sources() + additional))}
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    before = {f.name: sha256(f) for f in registry.iterdir() if f.is_file()}
    assert not (PROTOCOL / 'new_validation_claim.json').exists()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    freeze = {'roots': roots, 'checkpoint_sha256': training['checkpoint_sha256'], 'comparison_sha256': sha256(PHI),
        'selection_sha256': sha256(selection_file), 'source_sha256': closure, 'training': training,
        'natural_starts': True, 'SDL_AUDIODRIVER': 'dummy', 'frozen_before_first_validation_episode': True}
    save_json(out / 'plan.json', freeze)
    with (PROTOCOL / 'new_validation_claim.json').open('x') as ticket:
        json.dump({'freeze_sha256': sha256(out / 'plan.json'), 'out': str(out),
            'roots': roots, 'checkpoint_sha256': training['checkpoint_sha256'], 'all_reserved_even_if_interrupted': True}, ticket, indent=2)
    (out / 'audit').mkdir()
    pairs, checked = [], []
    with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as auditors:
        for offset in range(0, len(roots), 8):
            assert sha256(checkpoint) == training['checkpoint_sha256'] and sha256(PHI) == freeze['comparison_sha256']
            assert all(sha256(f) == h for f, h in closure.items())
            seeds = roots[offset:offset + 8]
            with ThreadPoolExecutor(max_workers=2) as pool:
                candidate = pool.submit(student.collect, out / 'candidate', seeds, model)
                phi = pool.submit(batch_campaigns, out / 'Phi', seeds, PHI, 'student', .2)
                candidate_rows = {r['seed']: r for r in candidate.result()}
                phi_rows = {r['seed']: r for r in phi.result()}
            jobs = []
            for seed in seeds:
                a = out / 'candidate' / f'campaign-{seed}'
                b = out / 'Phi' / f'campaign-{seed}'
                pairs.append(compare(a, b, candidate_rows[seed], phi_rows[seed]))
                jobs.extend((('candidate', a, out / 'audit' / f'candidate-{seed}', seed == roots[0], checkpoint),
                    ('Phi', b, out / 'audit' / f'Phi-{seed}', seed == roots[0], PHI)))
            checked.extend(auditors.map(audit, jobs))
            save_json(out / 'progress.json', {'pairs': len(pairs), 'audited_episodes': len(checked),
                'candidate_clears': sum(x['candidate_clear'] for x in pairs), 'Phi_clears': sum(x['Phi_clear'] for x in pairs)})
    identity()
    assert sha256(checkpoint) == training['checkpoint_sha256']
    assert len(pairs) == len(roots) and len(checked) == len(roots) * 2
    for actual, base in zip(checked[::2], checked[1::2]):
        assert actual['actual_actions_memory_rewards_checked'] and actual['all_other_stages_and6B_frozen_Phi']
        assert base['all_actual72_inputs_equal'] and base['all_option_memory_equal'] and base['native_events_and_terminal_reward_equal']
    assert checked[0]['native_full576_replay'] and checked[0]['native_full_final_equal']
    assert checked[1]['all_replayed576_equal'] and checked[1]['native_final_equal']
    assert {f.name: sha256(f) for f in registry.iterdir() if f.is_file()} == before
    result = {'candidate_clears': sum(x['candidate_clear'] for x in pairs), 'Phi_clears': sum(x['Phi_clear'] for x in pairs),
        'rescued_roots': [x['seed'] for x in pairs if x['candidate_clear'] and not x['Phi_clear']],
        'regressed_roots': [x['seed'] for x in pairs if x['Phi_clear'] and not x['candidate_clear']],
        'checkpoint_sha256': training['checkpoint_sha256'], 'all64_actual_controls_audited': True,
        'two_native_replays': True, 'final_registry_unchanged': True, 'pairs': pairs, 'audits': checked, 'goal_complete': False}
    save_json(out / 'verification.json', result)
    print('fresh validation full endings', result['candidate_clears'], result['Phi_clears'], flush=True)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    assert not args.out.exists()
    try:
        status = main(args.fit, args.out)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
    raise SystemExit(status)
