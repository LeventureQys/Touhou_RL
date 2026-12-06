"""Finish the review's fixed 16-seed comparison without replacing paused evidence."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.logic import sha256

CHECKPOINT = Path('.tmp_v1500_factorized_group_training_20261201/policy.ts')
OLD = Path('.tmp_v1504_factorized_state_resume_20261201/round-00/internal-validation/campaigns')
NEW = Path('.tmp_v1506_review_candidate_completion_20261202/remaining-eight')
PHI = Path('.tmp_v1358_option_paired_validation_20261201')


def check(job):
    return audit(Path(job[0]), CHECKPOINT, Path(job[1]), replay=job[2])


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    training_proof = Path('.tmp_v1504_factorized_state_resume_20261201/round-00/update-audit/verification.json')
    proof = json.loads(training_proof.read_text())
    identity = sha256(CHECKPOINT)
    assert identity == proof['checkpoint_sha256'] == '15780fcbf1c4b2341e53f77c8eb2e7197ece099234541d0440be915688e7f74a'
    assert proof['actual_actor_updates'] == 3208 and proof['actual_critic_warm_updates'] == 500
    for key in ('frozen_reference_equal', 'frozen_risk_predictor_equal', 'export_all_tensors_equal', 'all_exact_CPU1_current_encodings_equal'):
        assert proof[key], key
    original_plan = json.loads(Path('.tmp_v1504_factorized_state_resume_20261201/plan.json').read_text())
    closure = original_plan['runtime_source_sha256'] | {str(Path(__file__).relative_to(ROOT)): sha256(__file__)}
    assert all(sha256(Path(k)) == v for k, v in closure.items())
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    frozen_registry = {p.name: sha256(p) for p in registry.iterdir() if p.is_file()}
    roots = list(range(36676, 36692))
    save_json(args.out / 'plan.json', {'checkpoint_sha256': identity, 'roots': roots,
        'reuse_old_completed_roots': roots[:8], 'new_cold_roots': roots[8:], 'preserve_old_evidence': True,
        'training_audit_sha256': sha256(training_proof), 'source_sha256': closure,
        'all_actual_actions_audited': True, 'one_full576_native_replay_required': True,
        'SDL_AUDIODRIVER': 'dummy', 'purpose': 'review step1; internal16 only, no final allocation',
        'new_gradient_updates': 0, 'final_registry_sha256': frozen_registry})
    deadline = time.monotonic() + 1800
    while not (NEW / 'results.json').is_file():
        if (NEW / 'execution_failure.json').exists():
            raise RuntimeError((NEW / 'execution_failure.json').read_text())
        if time.monotonic() > deadline:
            raise TimeoutError('remaining actual cold8 required before auditing complete16')
        time.sleep(5)
    records, comparisons, jobs = [], [], []
    for seed in roots:
        source = (OLD if seed < 36684 else NEW) / f'campaign-{seed}'
        row = json.loads((source / 'episode.json').read_text())
        assert row['seed'] == seed and row['checkpoint_sha256'] == identity
        assert row['natural_start'] and row['warm_prefix'] is None and not row['continues']
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        if seed < 36684:
            saved = json.loads(Path('.tmp_v1505_user_pause_20261201_200340/progress_snapshot.json').read_text())
            prior = next(x for x in saved['factorized']['internal_completed_episodes'] if x['seed'] == seed)
            assert sha256(source / 'episode.json') == prior['sha256']
        baseline_source = PHI / 'Phi/campaigns' / f'campaign-{seed}'
        baseline = json.loads((baseline_source / 'episode.json').read_text())
        baseline_proof_path = PHI / 'audit' / f'Phi-{seed}' / 'verification.json'
        baseline_proof = json.loads(baseline_proof_path.read_text())
        assert baseline_proof['source_record_sha256'] == sha256(baseline_source / 'episode.json')
        assert baseline_proof['checkpoint_sha256'] == baseline['checkpoint_sha256']
        assert baseline_proof['all_actual72_inputs_equal'] and baseline_proof['all_option_memory_equal']
        assert baseline_proof['native_events_and_terminal_reward_equal']
        assert sha256(baseline_source / 'trajectory.npz') == baseline['trajectory_sha256']
        assert baseline['reference_sha256'] == 'e11c5a460a4261e0997f602e51a7ec4491529dd74f8eca1761865ce91e9c3d67'
        assert baseline['reset_hash'] == row['reset_hash'] and baseline['reset_state'] == row['reset_state']
        assert baseline['binary_sha256'] == row['binary_sha256'] and baseline['recipe'] == row['recipe']
        with np.load(baseline_source / 'trajectory.npz', allow_pickle=False) as data:
            assert not data['option'].any() and np.array_equal(data['action'], data['reference_action'])
        comparisons.append({'seed': seed, 'Phi_clear': baseline['normal_cleared'],
            'candidate_clear': row['normal_cleared'], 'baseline_proof': str(baseline_proof_path),
            'baseline_proof_sha256': sha256(baseline_proof_path), 'same_reset_assets_and_recipe': True})
        records.append(row)
        jobs.append((str(source), str(args.out / 'audit' / f'campaign-{seed}'), seed == roots[0]))
    (args.out / 'audit').mkdir()
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(check, jobs))
    rescue = [x['seed'] for x in comparisons if x['candidate_clear'] and not x['Phi_clear']]
    regress = [x['seed'] for x in comparisons if x['Phi_clear'] and not x['candidate_clear']]
    assert len(checks) == 16 and all(sha256(Path(k)) == v for k, v in closure.items())
    assert {p.name: sha256(p) for p in registry.iterdir() if p.is_file()} == frozen_registry
    result = {'checkpoint_sha256': identity, 'summary': summary(records),
        'Phi_clears': sum(x['Phi_clear'] for x in comparisons), 'paired_rescues': rescue,
        'paired_regressions': regress, 'net_wins': len(rescue) - len(regress),
        'comparisons': comparisons, 'audits': checks,
        'actual_physical_controls': sum(x['decisions'] for x in checks),
        'all16_actual_actions_memory_native_endings_audited': True,
        'one_full576_native_replay': checks[0]['all_replayed576_equal'] and checks[0]['native_final_equal'],
        'remaining_three_training_cohorts_started': False, 'final_registry_unchanged': True,
        'new_gradient_updates': 0, 'new_final_allocation': False, 'goal_complete': False,
        'recommendation': 'deprioritize remaining three factorized batches; proceed to4B/5 one-shot paired fullending experiments'
            if len(rescue) <= len(regress) else 'small internal gain; keep evidence, investigate4B/5 paired effects before more budget'}
    save_json(args.out / 'verification.json', result)
    print('review candidate complete16', json.dumps({k: v for k, v in result.items() if k not in ('audits', 'comparisons')}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
