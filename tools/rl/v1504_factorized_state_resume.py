"""Resume real factorized rounds after correcting disabled-Phi baseline identity, without recollection or retraining."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1464_soft_actor_longrun import run
from tools.rl.v1470_group_macro_acceptance import freeze_config
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

INITIAL = Path('.tmp_v1498_factorized_state_actor_initial_20261201')
FIRST_COLLECTION = Path('.tmp_v1499_factorized_group_round0_20261201')
FIRST_TRAINING = Path('.tmp_v1500_factorized_group_training_20261201')


def wait_for(path, failures):
    deadline = time.monotonic() + 21600
    while not path.exists():
        if any(p.exists() for p in failures):
            raise RuntimeError('actual first live prerequisite failed; preserve it and inspect its evidence')
        if time.monotonic() > deadline:
            raise TimeoutError('observe the same real prerequisite; no automatic restart on observation timeout')
        time.sleep(5)


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    proto = json.loads((INITIAL / 'verification.json').read_text())
    assert proto['initial_greedy_original_Phi_for_all_actual_inputs'] and proto['gate_upper_bound_at_initialization'] == -.1
    reference = json.loads(Path('.tmp_v1414_phi_training_cohort_20261201/natural/results.json').read_text())
    fit = [r for r in reference['episodes'] if 37000 <= r['seed'] < 37112]
    wins = sorted(r['seed'] for r in fit if r['normal_cleared'])
    losses = sorted(r['seed'] for r in fit if not r['normal_cleared'])
    cohorts = [sorted(wins[4*i:4*i+4] + losses[4*i:4*i+4]) for i in range(4)]
    assert cohorts[0] == [37000, 37001, 37002, 37003, 37004, 37005, 37009, 37023]
    assert len(set(sum(cohorts, []))) == 32 and all(len(c) == 8 for c in cohorts)
    sources = ('tools/rl/v1498_factorized_state_actor.py', 'tools/rl/v1499_factorized_group_collection.py',
        'tools/rl/v1500_factorized_group_ppo.py', 'tools/rl/v1501_factorized_group_audit.py',
        'tools/rl/v1504_factorized_state_resume.py', 'tools/rl/v1482_group_rollout_campaigns.py',
        'tools/rl/v1453_group_macro_campaigns.py', 'tools/rl/v1454_group_macro_audit.py',
        'tools/rl/v1463_onpolicy_actor_panel.py', 'touhou_rl/training_arena/logic.py',
        'touhou_rl/training_arena/campaign_logic.py')
    closure = {p: sha256(Path(p)) for p in sources}
    save_json(args.out / 'plan.json', {'initial_sha256': proto['checkpoint_sha256'], 'cohorts': cohorts,
        'rounds': 4, 'native_fit_roots_each': 8, 'independent_action_RNGs_each_root': 4,
        'actual_trajectories_planned': 128, 'sampling_temperature': .2, 'deterministic_temperature': .2,
        'initial_greedy': 'exact originalPhi; factorized state gate initialized<=-.1',
        'training_baseline': 'actual separately audited originalPhi complete0/1 for same native seed',
        'first_collection_already_running': str(FIRST_COLLECTION), 'first_training_already_running': str(FIRST_TRAINING),
        'learner': 'continue each latest independently audited update; retain best frozen candidate separately',
        'qualification': 'actual complete cold32>=30, then frozen fresh64>=61 each32>=30, all controls and2 draw traces',
        'runtime_source_sha256': closure, 'new_final_allocation_at_start': False, 'goal_complete': False})
    old_baseline = Path('.tmp_v1502_factorized_state_longrun_20261201/initial-greedy-audit/verification.json')
    initial_check = json.loads(old_baseline.read_text())
    assert initial_check['checkpoint_sha256'] == proto['checkpoint_sha256']
    assert initial_check['original_Phi_complete_trace_equal'] and initial_check['all_replayed576_equal']
    save_json(args.out / 'reused_initial_greedy_proof.json', {'source': str(old_baseline), 'source_sha256': sha256(old_baseline),
        'same_checkpoint_bytes': True, 'actual_original_controls_checked': initial_check['decisions'],
        'meaning': 'reuse actual already-completed greedyPhi trace and576 replay, not another run',
        'original_failed_audit_preserved': '.tmp_v1502_factorized_state_longrun_20261201/round-00/update-audit.log',
        'Phi_wrapper_equivalence_proof_sha256': sha256(Path('.tmp_v1503_phi_wrapper_identity_20261201/verification.json')),
        'no_resampling_no_retraining_first_round': True, 'goal_complete': False})
    learner, learner_proof = INITIAL / 'initial.ts', INITIAL / 'verification.json'
    records = []; cumulative = 0; best = None
    for i, seeds in enumerate(cohorts):
        assert all(sha256(Path(p)) == h for p, h in closure.items())
        folder = args.out / f'round-{i:02d}'; folder.mkdir()
        before = sha256(learner)
        if i == 0:
            collection, training = FIRST_COLLECTION, FIRST_TRAINING
            wait_for(training / 'verification.json', [collection / 'execution_failure.json', training / 'execution_failure.json'])
        else:
            collection, training = folder / 'collection', folder / 'training'
            save_json(args.out / 'progress.json', {'round': i, 'phase': 'fresh_native_group_sampling', 'audited_rounds': len(records)})
            run(folder, 'collection', ['tools/rl/v1499_factorized_group_collection.py', '--out', str(collection),
                '--checkpoint', str(learner), '--required-proof', str(learner_proof), '--seeds'] + list(map(str, seeds)) + ['--rng-offset', str(i * 1000000)])
            run(folder, 'training', ['tools/rl/v1500_factorized_group_ppo.py', '--out', str(training), '--source', str(collection),
                '--checkpoint', str(learner), '--seeds'] + list(map(str, seeds)))
        checked = folder / 'update-audit'
        run(folder, 'update-audit', ['tools/rl/v1501_factorized_group_audit.py', '--source', str(training),
            '--initial', str(learner), '--out', str(checked)])
        proof = json.loads((checked / 'verification.json').read_text())
        updates = proof['actual_actor_updates']; cumulative += updates
        record = {'round': i, 'fit_seeds': seeds, 'actual_new_trajectories': 32, 'learner_before_sha256': before,
            'learner_after_sha256': proof['checkpoint_sha256'], 'actual_actor_updates': updates,
            'update_audit': str(checked / 'verification.json'), 'update_audit_sha256': sha256(checked / 'verification.json')}
        if updates:
            learner, learner_proof = training / 'policy.ts', checked / 'verification.json'
            internal = folder / 'internal-validation'
            run(folder, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(learner),
                '--required-proof', str(learner_proof), '--out', str(internal), '--purpose', 'internal_validation', '--batch', '8'])
            internal_proof = json.loads((internal / 'verification.json').read_text())
            record['internal'] = internal_proof['summary']
            score = (record['internal']['normal_clears'], -record['internal']['deaths'])
            if best is None or score > best['score']:
                best = {'score': score, 'checkpoint': str(learner), 'checkpoint_sha256': sha256(learner), 'update_proof': str(learner_proof)}
        else:
            assert proof['unchanged_checkpoint_bytes'] and sha256(training / 'policy.ts') == before
        records.append(record); save_json(folder / 'round.json', record)
        save_json(args.out / 'progress.json', {'round': i, 'phase': 'updated_and_audited', 'audited_rounds': len(records),
            'actual_actor_updates_total': cumulative, 'learner': str(learner), 'learner_sha256': sha256(learner), 'best': best})
    result = {'rounds': records, 'actual_training_trajectories': 128, 'actual_distinct_native_fit_roots': 32,
        'actual_actor_updates': cumulative, 'best_internal': best, 'final_allocated': False, 'goal_complete': False}
    if best is not None:
        development = args.out / 'development'
        save_json(args.out / 'frozen_development_selection.json', best)
        run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', best['checkpoint'],
            '--required-proof', best['update_proof'], '--out', str(development), '--purpose', 'development', '--batch', '8'])
        dev = json.loads((development / 'verification.json').read_text())
        result.update(development=dev['summary'], qualification_ready=dev['qualification_ready'])
        if dev['qualification_ready']:
            assert dev['summary']['normal_clears'] >= 30
            config = args.out / 'frozen_final_config.json'
            game = Path('/root/v400-data/game'); reference = Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')
            freeze_config(Path(best['checkpoint']), game, reference, config)
            run(args.out, 'final-acceptance', ['tools/rl/v1470_group_macro_acceptance.py', '--config', str(config),
                '--game', str(game), '--reference', str(reference), '--development-audit', str(development),
                '--registry', '.tmp_v955_acceptance_registry_20261130', '--out', str(args.out / 'final'), '--batch', '8'])
            final = json.loads((args.out / 'final/results.json').read_text())
            result.update(final_allocated=(args.out / 'final/plan.json').exists(), final_passed=final['passed'],
                final_result=str(args.out / 'final/results.json'), root_completion_audit_required=True)
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    save_json(args.out / 'results.json', result)
    print('factorized state policy longrun finished; original final goal still requires complete evidence', json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
