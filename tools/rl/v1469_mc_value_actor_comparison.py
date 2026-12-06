"""Same real eight games and initial weights: change only the actor advantage baseline."""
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

OLD = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01')
INITIAL = Path('.tmp_v1460_soft_actor_round2_training_20261201/policy.ts')


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    manifest = json.loads((OLD / 'training/manifest.json').read_text())
    seeds = [item['seed'] for item in manifest['sources']]
    assert len(seeds) == 8 and manifest['checkpoint_sha256'] == sha256(INITIAL)
    control = json.loads((OLD / 'internal-validation/verification.json').read_text())
    assert control['all_actual_inputs_memory_native_rewards_audited'] and control['one_full576_native_replay']
    sources = ['tools/rl/v1445_soft_risk_actor.py', 'tools/rl/v1453_group_macro_campaigns.py',
               'tools/rl/v1454_group_macro_audit.py', 'tools/rl/v1463_onpolicy_actor_panel.py',
               'tools/rl/v1467_mc_value_actor_ppo.py', 'tools/rl/v1468_mc_value_actor_audit.py',
               'tools/rl/v1469_mc_value_actor_comparison.py']
    closure = {p: sha256(Path(p)) for p in sources}
    save_json(args.out / 'plan.json', {'gradient_seeds': seeds, 'initial_checkpoint_sha256': sha256(INITIAL),
        'reused_real_samples': str(OLD / 'sampling'), 'actual_new_sampled_games': 0,
        'control': str(OLD / 'internal-validation/verification.json'), 'control_sha256': sha256(OLD / 'internal-validation/verification.json'),
        'control_checkpoint_sha256': control['checkpoint_sha256'], 'control_summary': control['summary'],
        'only_change': 'advantage baseline: observed Phi seed outcome to actual recorded pre-sampling critic value',
        'same': 'actual trajectories, initial actor/critic, seed1461, reward fullNormal1/else0, gamma/lambda1, clip.2, lr3e-4, eight epochs, batch256, warm500,96f decoder,temp.2',
        'runtime_source_sha256': closure, 'no_final_allocation': True, 'goal_complete': False})
    training = args.out / 'training'
    checked = args.out / 'update-audit'
    run(args.out, 'training', ['tools/rl/v1467_mc_value_actor_ppo.py', '--out', str(training), '--source', str(OLD / 'sampling'),
                             '--checkpoint', str(INITIAL), '--seeds'] + list(map(str, seeds)))
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    run(args.out, 'update-audit', ['tools/rl/v1468_mc_value_actor_audit.py', '--source', str(training), '--initial', str(INITIAL),
                                 '--out', str(checked), '--seeds'] + list(map(str, seeds)))
    proof = json.loads((checked / 'verification.json').read_text())
    assert proof['recorded_presampling_values_exact'] and proof['actual_new_sampled_games'] == 0
    panel = args.out / 'internal-validation'
    run(args.out, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(training / 'policy.ts'),
                                        '--required-proof', str(checked / 'verification.json'), '--out', str(panel),
                                        '--purpose', 'internal_validation', '--batch', '8'])
    result = json.loads((panel / 'verification.json').read_text())
    record = {'control': control['summary'], 'MC_value_baseline': result['summary'],
              'actual_actor_updates': proof['actual_actor_updates'], 'actual_new_sampled_games': 0,
              'checkpoint_sha256': proof['checkpoint_sha256'], 'control_sha256': control['checkpoint_sha256'],
              'no_final_allocation': True, 'goal_complete': False}
    if result['summary']['normal_clears'] >= 15:
        development = args.out / 'development'
        run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(training / 'policy.ts'),
                                     '--required-proof', str(checked / 'verification.json'), '--out', str(development),
                                     '--purpose', 'development', '--batch', '8'])
        dev = json.loads((development / 'verification.json').read_text())
        record['development'] = dev['summary']; record['qualification_ready'] = dev['qualification_ready']
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    save_json(args.out / 'results.json', record)
    print('controlled MC-value baseline comparison finished', json.dumps(record), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
