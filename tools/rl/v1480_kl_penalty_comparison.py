"""Finish a live KL-objective update, audit it, and evaluate full native campaigns."""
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
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

TRAINING = Path('.tmp_v1478_kl_penalty_actor_training_20261201')
INITIAL = Path('.tmp_v1460_soft_actor_round2_training_20261201/policy.ts')
CONTROL = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/internal-validation/verification.json')
SEEDS = [37011, 37012, 37013, 37014, 37029, 37031, 37035, 37037]


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    source = ('tools/rl/v1478_kl_penalty_actor_ppo.py', 'tools/rl/v1479_kl_penalty_actor_audit.py',
              'tools/rl/v1480_kl_penalty_comparison.py', 'tools/rl/v1463_onpolicy_actor_panel.py',
              'tools/rl/v1453_group_macro_campaigns.py', 'tools/rl/v1454_group_macro_audit.py',
              'tools/rl/v1445_soft_risk_actor.py')
    closure = {p: sha256(Path(p)) for p in source}
    control = json.loads(CONTROL.read_text())
    assert control['all_actual_inputs_memory_native_rewards_audited'] and control['one_full576_native_replay']
    save_json(args.out / 'plan.json', {'training': str(TRAINING), 'initial_sha256': sha256(INITIAL),
        'actual_new_native_training_games': 0, 'actual_fit_seeds': SEEDS,
        'control_proof_sha256': sha256(CONTROL), 'control_full_internal': control['summary'],
        'changed': 'clip objective to fixed beta1 KL penalty; next-beta recommendation only, no within-batch adaptive claim',
        'unchanged': 'real eight games, initial weights, random seed, advantage R-Phi, lr3e-4, eight epochs,batch256,warm500, decoder,temp.2, original1e-4 probability gate',
        'primary_algorithm_reference': 'https://arxiv.org/abs/1707.06347 sections3-4; penalty was worse in its benchmark, no claim it is better here',
        'runtime_source_sha256': closure, 'no_final_allocation': True, 'goal_complete': False})
    deadline = time.monotonic() + 7200
    while not (TRAINING / 'verification.json').exists():
        if (TRAINING / 'execution_failure.json').exists():
            raise RuntimeError('actual live KL training failed; inspect preserved source, never restart on observation timeout')
        if time.monotonic() > deadline:
            raise TimeoutError('observe the same actual training process before continuing')
        time.sleep(5)
    trained = json.loads((TRAINING / 'verification.json').read_text())
    assert trained['actor_objective'] == 'unclipped_ratio_plus_KL_penalty'
    assert trained['initial_checkpoint_sha256'] == sha256(INITIAL)
    checked = args.out / 'update-audit'
    run(args.out, 'update-audit', ['tools/rl/v1479_kl_penalty_actor_audit.py', '--source', str(TRAINING),
        '--initial', str(INITIAL), '--out', str(checked), '--seeds'] + list(map(str, SEEDS)))
    proof = json.loads((checked / 'verification.json').read_text())
    assert proof['categorical_KL_recomputed'] and proof['original_behavior_probability_threshold_unchanged'] == 1e-4
    internal = args.out / 'internal-validation'
    run(args.out, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(TRAINING / 'policy.ts'),
        '--required-proof', str(checked / 'verification.json'), '--out', str(internal), '--purpose', 'internal_validation', '--batch', '8'])
    result = json.loads((internal / 'verification.json').read_text())
    summary = {'control': control['summary'], 'KL_penalty': result['summary'],
        'checkpoint_sha256': proof['checkpoint_sha256'], 'actual_actor_updates': proof['actual_actor_updates'],
        'actual_new_native_training_games': 0, 'actual_full_active_KL': proof['all_actual_active_distribution_KL'],
        'next_batch_beta_recommendation': trained['next_batch_beta'], 'no_final_allocation': True, 'goal_complete': False}
    if result['summary']['normal_clears'] >= 15:
        development = args.out / 'development'
        run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(TRAINING / 'policy.ts'),
            '--required-proof', str(checked / 'verification.json'), '--out', str(development), '--purpose', 'development', '--batch', '8'])
        dev = json.loads((development / 'verification.json').read_text())
        summary.update(development=dev['summary'], qualification_ready=dev['qualification_ready'])
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    save_json(args.out / 'results.json', summary)
    print('real KL-objective controlled comparison finished', json.dumps(summary), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
