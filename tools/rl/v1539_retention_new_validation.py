"""Freeze on training-side selection, then evaluate a new32-paired native validation group."""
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
from tools.rl import v1538_retention_gate_selection as student
from tools.rl.v1453_group_macro_campaigns import batch_campaigns as collect_phi
from tools.rl.v1454_group_macro_audit import audit as audit_phi
from tools.rl.v1526_once_correction_acceptance import audit as audit_student
from tools.rl.v1470_group_macro_acceptance import required_sources
from tools.rl.v1058_terminal_branch_teacher import BINARY, RECIPE, REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

PHI = Path('.tmp_v1445_soft_risk_actor_initial_20261201/disabled.ts')
PROTOCOL = Path('.tmp_v1530_diverse_refinement_protocol_20261202')


def check(job):
    kind, source, checkpoint, out, replay = job
    if kind == 'student':
        return audit_student((source, out, replay, checkpoint))
    return audit_phi(Path(source), Path(checkpoint), Path(out), replay=replay)


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    torch.set_num_threads(1)
    chosen_path = PROTOCOL / 'retention_selected_candidate.json'
    chosen = json.loads(chosen_path.read_text())
    assert chosen['proceed_new_validation']
    assert Path(chosen['selected']['training']).resolve() == args.training.resolve()
    student.TRAINING = args.training
    student.CHECKPOINT = args.training / 'policy.ts'
    train_proof = student.verify_training()
    identity = sha256(student.CHECKPOINT)
    assert identity == chosen['selected']['checkpoint_sha256']
    p = json.loads((PROTOCOL / 'protocol.json').read_text())
    roots = p['new_validation_roots_never_gradient_or_model_selection']
    assert roots == list(range(37200, 37232))
    assert not set(roots) & set(p['cohort_roots'] + p['old_gradient_roots'] + p['old_selection_roots_never_gradient'])
    model = torch.jit.load(str(student.CHECKPOINT)).eval()
    base = torch.jit.load(str(PHI)).eval()
    original = torch.jit.load(str(REFERENCE)).eval()
    assert not base.enabled
    assert all(torch.equal(v, base.reference.state_dict()[k]) for k, v in original.state_dict().items())
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in original.state_dict().items())
    source_names = sorted(set(required_sources() + ['tools/rl/v1539_retention_new_validation.py',
        'tools/rl/v1538_retention_gate_selection.py', 'tools/rl/v1533_diverse_gate.py', 'tools/rl/v1537_retention_constrained_gate.py', 'tools/rl/v1536_winning_context_probe.py',
        'tools/rl/v1526_once_correction_acceptance.py', 'tools/rl/v1525_actual_trigger_development.py',
        'tools/rl/v1523_actual_trigger_gate.py', 'tools/rl/v1513_west8_local_gate.py',
        'tools/rl/v1508_early_stage_paired_endings.py']))
    closure = {name: sha256(Path(name)) for name in source_names}
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    before_registry = {q.name: sha256(q) for q in registry.iterdir() if q.is_file()}
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'roots': roots, 'training': str(args.training), 'checkpoint_sha256': identity,
        'Phi_disabled_sha256': sha256(PHI), 'Phi_original_sha256': sha256(REFERENCE),
        'selection_sha256': sha256(chosen_path), 'source_sha256': closure,
        'frozen_before_any_validation_outcomes': True, 'same_seed_assets_reset_recipe': True,
        'training_independent_verification': train_proof, 'never_gradient_or_candidate_choice_on_this_group': True,
        'not_a_final_acceptance_group': True, 'new_final_allocation': False})
    with (PROTOCOL / 'new_validation_claim.json').open('x') as claim:
        claim.write(json.dumps({'roots': roots, 'checkpoint_sha256': identity, 'all_reserved_even_if_unrun': True, 'not_final_acceptance': True}))
    (args.out / 'audit').mkdir()
    records, checks, pairs = [], [], []
    for begin in range(0, 32, 8):
        assert sha256(student.CHECKPOINT) == identity
        assert all(sha256(Path(k)) == h for k, h in closure.items())
        seeds = roots[begin:begin + 8]
        with ThreadPoolExecutor(max_workers=2) as pool:
            actual = pool.submit(student.collect, args.out / 'student', seeds, model)
            baseline = pool.submit(collect_phi, args.out / 'Phi', seeds, PHI, 'student', .2)
            current, old = actual.result(), baseline.result()
        records.extend(current)
        old_by_seed = {row['seed']: row for row in old}
        jobs = []
        for row in current:
            seed = row['seed']
            prior = old_by_seed[seed]
            assert row['reset_hash'] == prior['reset_hash'] and row['reset_state'] == prior['reset_state']
            assert row['binary_sha256'] == prior['binary_sha256'] and row['recipe'] == prior['recipe']
            if row['normal_cleared']:
                assert row['final_native_status']['cleared'] == 1 and row['final_native_status']['supervisor'] == 9
            a = args.out / 'student' / f'campaign-{seed}'
            b = args.out / 'Phi' / f'campaign-{seed}'
            with np.load(a / 'trajectory.npz', allow_pickle=False) as za, np.load(b / 'trajectory.npz', allow_pickle=False) as zb:
                aa, bb = za['action'].copy(), zb['action'].copy()
                n = min(len(aa), len(bb))
                different = np.flatnonzero(aa[:n] != bb[:n])
                if len(different):
                    first = int(different[0])
                    assert np.array_equal(za['features'][:first + 1], zb['features'][:first + 1])
                else:
                    first = None
                    assert np.array_equal(aa, bb) and np.array_equal(za['features'], zb['features'])
                    assert row['final_state'] == prior['final_state'] and row['final_native_status'] == prior['final_native_status']
            pairs.append({'seed': seed, 'candidate_clear': row['normal_cleared'], 'Phi_clear': prior['normal_cleared'],
                'interventions': row['actual_interventions'], 'first_physical_difference': first,
                'original_prefix_observations_exact': True, 'candidate_episode_sha256': sha256(a / 'episode.json'),
                'Phi_episode_sha256': sha256(b / 'episode.json')})
            jobs += [('student', str(a), str(student.CHECKPOINT), str(args.out / 'audit' / f'student-{seed}'), seed == roots[0]),
                ('Phi', str(b), str(PHI), str(args.out / 'audit' / f'Phi-{seed}'), seed == roots[0])]
        with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
            checks.extend(pool.map(check, jobs))
        save_json(args.out / 'progress.json', {'paired_games': len(pairs),
            'candidate_clears': sum(x['candidate_clear'] for x in pairs), 'Phi_clears': sum(x['Phi_clear'] for x in pairs)})
    assert len(pairs) == 32 and len(checks) == 64
    assert {q.name: sha256(q) for q in registry.iterdir() if q.is_file()} == before_registry
    assert sha256(student.CHECKPOINT) == identity and all(sha256(Path(k)) == h for k, h in closure.items())
    result = {'checkpoint_sha256': identity, 'actual_new_validation_pairs': 32,
        'candidate_clears': sum(x['candidate_clear'] for x in pairs), 'Phi_clears': sum(x['Phi_clear'] for x in pairs),
        'rescued_roots': [x['seed'] for x in pairs if x['candidate_clear'] and not x['Phi_clear']],
        'regressed_roots': [x['seed'] for x in pairs if x['Phi_clear'] and not x['candidate_clear']],
        'actual_interventions': sum(x['interventions'] for x in pairs), 'pairs': pairs, 'audits': checks,
        'all64_actual_actions_memory_resources_endings_audited': True, 'two_full576_native_replays': True,
        'selected_before_new_validation': True, 'no_validation_gradients': True,
        'final_registry_unchanged': True, 'new_final_allocation': False, 'goal_complete': False}
    save_json(args.out / 'verification.json', result)
    print('frozen new validation32', result['candidate_clears'], result['Phi_clears'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--training', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
