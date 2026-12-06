"""Audit raw-state learning, verify the Phi fallback, and test full native campaigns."""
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

TRAINING = Path('.tmp_v1493_raw_group_advantage_training_20261201')
INITIAL = Path('.tmp_v1492_raw_state_actor_initial_20261201')


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    sources = ('tools/rl/v1492_raw_state_actor.py', 'tools/rl/v1493_raw_group_advantage_ppo.py',
        'tools/rl/v1494_raw_group_advantage_audit.py', 'tools/rl/v1495_raw_actor_training_completion.py',
        'tools/rl/v1463_onpolicy_actor_panel.py', 'tools/rl/v1453_group_macro_campaigns.py', 'tools/rl/v1454_group_macro_audit.py')
    closure = {p: sha256(Path(p)) for p in sources}
    prototype = json.loads((INITIAL / 'verification.json').read_text())
    assert prototype['initial_eager_jit_and_original_policy_logits_all_exact'] and prototype['actual_fit_inputs_checked'] == 241348
    save_json(args.out / 'plan.json', {'training': str(TRAINING), 'initial': str(INITIAL / 'initial.ts'),
        'initial_sha256': sha256(INITIAL / 'initial.ts'), 'behavior_base_sha256': prototype['behavior_base_sha256'],
        'actual_new_training_games': 0, 'reused_actual_paired_trajectories': 32, 'distinct_fit_seeds': 4,
        'trainable_actor_parameters': prototype['trainable_actor_parameters'], 'previous_actor_parameters': 4993,
        'baseline_gate': 'new disabled raw wrapper complete64,128 Phi controls and complete576 replay must match',
        'evaluation': 'full internal16; if strictly more than matched baseline11 then actual complete32 development; original30/32 and fresh64 gates unchanged',
        'runtime_source_sha256': closure, 'goal_complete': False})
    baseline = args.out / 'disabled-reference'
    run(args.out, 'disabled-reference', ['tools/rl/v1482_group_rollout_campaigns.py', '--out', str(baseline),
        '--checkpoint', str(INITIAL / 'disabled.ts'), '--seeds', '36402', '--mode', 'student', '--temperature', '.2', '--batch', '1'])
    original = '.tmp_v1057_diverse_prefix_collection_20261130/reference/campaign-36402'
    run(args.out, 'disabled-audit', ['tools/rl/v1454_group_macro_audit.py', '--source', str(baseline / 'campaign-36402'),
        '--checkpoint', str(INITIAL / 'disabled.ts'), '--out', str(args.out / 'disabled-audit'), '--reference-source', original, '--replay'])
    deadline = time.monotonic() + 21600
    while not (TRAINING / 'verification.json').exists():
        if (TRAINING / 'execution_failure.json').exists():
            raise RuntimeError('actual raw-state actor training failed; preserve its evidence')
        if time.monotonic() > deadline:
            raise TimeoutError('observe the same raw-state actor trainer before proceeding')
        time.sleep(5)
    checked = args.out / 'update-audit'
    run(args.out, 'update-audit', ['tools/rl/v1494_raw_group_advantage_audit.py', '--source', str(TRAINING),
        '--initial', str(INITIAL / 'initial.ts'), '--out', str(checked)])
    proof = json.loads((checked / 'verification.json').read_text())
    assert proof['frozen_behavior_base_all_tensors_equal'] and proof['all_source_inputs_and_group_baselines_reconstructed']
    internal = args.out / 'internal-validation'
    run(args.out, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(TRAINING / 'policy.ts'),
        '--required-proof', str(checked / 'verification.json'), '--out', str(internal), '--purpose', 'internal_validation', '--batch', '8'])
    result = json.loads((internal / 'verification.json').read_text())
    record = {'checkpoint_sha256': proof['checkpoint_sha256'], 'actual_actor_updates': proof['actual_actor_updates'],
        'actual_new_training_games': 0, 'training_trajectories_reused': 32, 'distinct_native_fit_seeds': 4,
        'internal': result['summary'], 'baseline_internal_clears': 11, 'new_final_allocation': False, 'goal_complete': False}
    if result['summary']['normal_clears'] > 11:
        development = args.out / 'development'
        run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(TRAINING / 'policy.ts'),
            '--required-proof', str(checked / 'verification.json'), '--out', str(development), '--purpose', 'development', '--batch', '8'])
        dev = json.loads((development / 'verification.json').read_text())
        record.update(development=dev['summary'], qualification_ready=dev['qualification_ready'])
        if dev['qualification_ready']:
            assert dev['summary']['normal_clears'] >= 30
            game = Path('/root/v400-data/game'); reference = Path('.tmp_v920_campaign_runtime_20261130/draw_reference/th08-sim')
            config = args.out / 'frozen_final_config.json'
            freeze_config(TRAINING / 'policy.ts', game, reference, config)
            run(args.out, 'final-acceptance', ['tools/rl/v1470_group_macro_acceptance.py', '--config', str(config),
                '--game', str(game), '--reference', str(reference), '--development-audit', str(development),
                '--registry', '.tmp_v955_acceptance_registry_20261130', '--out', str(args.out / 'final'), '--batch', '8'])
            final = json.loads((args.out / 'final/results.json').read_text())
            record.update(final_passed=final['passed'], final_result=str(args.out / 'final/results.json'), root_completion_audit_required=True)
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    save_json(args.out / 'results.json', record)
    print('raw state actor real training/audits/native evaluation complete', json.dumps(record), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
