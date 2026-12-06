"""Run real paired-trajectory baseline training through independent native qualification."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1464_soft_actor_longrun import run
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

COLLECTION = Path('.tmp_v1483_group_return_collection_20261201')
INITIAL = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/training/policy.ts')
SEEDS = [37000, 37001, 37003, 37016]


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    sources = ('tools/rl/v1482_group_rollout_campaigns.py', 'tools/rl/v1483_group_return_collection.py',
        'tools/rl/v1484_group_advantage_ppo.py', 'tools/rl/v1485_group_advantage_audit.py',
        'tools/rl/v1486_group_return_training_loop.py', 'tools/rl/v1463_onpolicy_actor_panel.py',
        'tools/rl/v1453_group_macro_campaigns.py', 'tools/rl/v1454_group_macro_audit.py', 'tools/rl/v1445_soft_risk_actor.py')
    closure = {p: sha256(Path(p)) for p in sources}
    control = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/internal-validation/verification.json')
    save_json(args.out / 'plan.json', {'collection': str(COLLECTION), 'initial': str(INITIAL),
        'initial_sha256': sha256(INITIAL), 'control_proof_sha256': sha256(control),
        'actual_native_fit_seeds': SEEDS, 'replicas_each': 8, 'actual_training_games_planned': 32,
        'baseline': 'actual fullNormal return minus mean of other seven same-seed returns; raw no normalization',
        'optimizer': 'PPO clip.2,lr3e-4,eight epochs,batch256,500 value warm; frozen original Phi and risk proposals',
        'sampling_temperature': .2, 'deterministic_temperature': .2, 'native_step': 2, 'macro': 'fixed32 thenPhi64',
        'runtime_source_sha256': closure, 'primary_baseline_reference': 'https://arxiv.org/html/2402.14740v2#S2.SS3',
        'meaning': 'PPO with leave-one-out baseline; not a claim of reproducing full RLOO algorithm or transferring LLM benchmark results',
        'no_validation_development_final_gradients': True, 'no_final_allocation': True, 'goal_complete': False})
    training, checked = args.out / 'training', args.out / 'update-audit'
    run(args.out, 'training', ['tools/rl/v1484_group_advantage_ppo.py', '--out', str(training), '--source', str(COLLECTION),
        '--checkpoint', str(INITIAL), '--seeds'] + list(map(str, SEEDS)))
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    run(args.out, 'update-audit', ['tools/rl/v1485_group_advantage_audit.py', '--source', str(training),
        '--initial', str(INITIAL), '--out', str(checked)])
    proof = json.loads((checked / 'verification.json').read_text())
    result = {'actual_actor_updates': proof['actual_actor_updates'], 'actual_distinct_native_fit_seeds': 4,
              'actual_training_trajectories': 32, 'groups': proof['groups'], 'checkpoint_sha256': proof['checkpoint_sha256'],
              'no_final_allocation': True, 'goal_complete': False}
    if proof['actual_actor_updates']:
        assert proof['all_actual_other7_baselines_exclude_own_return'] and proof['all_source_inputs_and_group_baselines_reconstructed']
        internal = args.out / 'internal-validation'
        run(args.out, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(training / 'policy.ts'),
            '--required-proof', str(checked / 'verification.json'), '--out', str(internal), '--purpose', 'internal_validation', '--batch', '8'])
        observed = json.loads((internal / 'verification.json').read_text()); result['internal'] = observed['summary']
        if observed['summary']['normal_clears'] >= 15:
            development = args.out / 'development'
            run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(training / 'policy.ts'),
                '--required-proof', str(checked / 'verification.json'), '--out', str(development), '--purpose', 'development', '--batch', '8'])
            dev = json.loads((development / 'verification.json').read_text())
            result.update(development=dev['summary'], qualification_ready=dev['qualification_ready'])
    else:
        assert proof['unchanged_checkpoint_bytes'] and sha256(training / 'policy.ts') == sha256(INITIAL)
        result['no_update_reason'] = 'no within-seed return variation in32 real trajectories; keep real evidence, collect a new informative group'
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    save_json(args.out / 'results.json', result)
    print('real paired-return training and frozen native evaluation finished', json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
