"""Matched real sampling-temperature pilot followed by terminal-return MC-value PPO."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1464_soft_actor_longrun import run
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

CONTROL = Path('.tmp_v1464_soft_actor_longrun_20261201/round-02')
INITIAL = Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/training/policy.ts')
DISABLED = Path('.tmp_v1445_soft_risk_actor_initial_20261201/disabled.ts')


def check(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def main(args):
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    source = json.loads((CONTROL / 'sampling/results.json').read_text())
    seeds = [item['seed'] for item in source['episodes']]
    assert seeds == [37015, 37016, 37017, 37018, 37041, 37043, 37045, 37047]
    identity = sha256(INITIAL)
    assert all(r['checkpoint_sha256'] == identity and r['sampling_temperature'] == .2 for r in source['episodes'])
    control_proof = json.loads((CONTROL / 'update-audit/verification.json').read_text())
    assert control_proof['real_full_campaigns'] == 8 and control_proof['all_exact_option_RNG_draws_audited'] > 0
    sources = ['tools/rl/v1472_exploration_macro_campaigns.py', 'tools/rl/v1474_exploration_temperature_pilot.py',
               'tools/rl/v1453_group_macro_campaigns.py', 'tools/rl/v1454_group_macro_audit.py',
               'tools/rl/v1467_mc_value_actor_ppo.py', 'tools/rl/v1468_mc_value_actor_audit.py',
               'tools/rl/v1463_onpolicy_actor_panel.py', 'tools/rl/v1445_soft_risk_actor.py']
    closure = {p: sha256(Path(p)) for p in sources}
    save_json(args.out / 'plan.json', {'seeds': seeds, 'checkpoint_sha256': identity,
        'control_sampling_temperature': .2, 'new_sampling_temperature': .25, 'deterministic_temperature': .2,
        'control_source': str(CONTROL / 'sampling'), 'control_results_sha256': sha256(CONTROL / 'sampling/results.json'),
        'control_update_audit_sha256': sha256(CONTROL / 'update-audit/verification.json'),
        'same_reset_rng_recipe_binary_decoder': True, 'new_actual_sampled_fit_games_planned': 8,
        'first': 'disabled actor real full-game sampled0.25 vs complete Phi and independent native576 replay',
        'then': 'eight actual fit games at0.25, all actions/RNG audited; MC-value update only if real returns include success and failure; frozen internal16',
        'runtime_source_sha256': closure, 'no_final_allocation': True, 'goal_complete': False})
    baseline = args.out / 'disabled-reference'
    run(args.out, 'disabled-reference', ['tools/rl/v1472_exploration_macro_campaigns.py', '--out', str(baseline),
        '--checkpoint', str(DISABLED), '--seeds', '36402', '--mode', 'sample', '--temperature', '.25', '--batch', '1'])
    original = json.loads(Path('.tmp_v1454_group_disabled_audit_20261201/verification.json').read_text())['original_source']
    run(args.out, 'disabled-audit', ['tools/rl/v1454_group_macro_audit.py', '--source', str(baseline / 'campaign-36402'),
        '--checkpoint', str(DISABLED), '--out', str(args.out / 'disabled-audit'), '--reference-source', original, '--replay'])
    sampling = args.out / 'sampling'
    run(args.out, 'sampling', ['tools/rl/v1472_exploration_macro_campaigns.py', '--out', str(sampling), '--checkpoint', str(INITIAL),
        '--seeds'] + list(map(str, seeds)) + ['--mode', 'sample', '--temperature', '.25', '--batch', '8',
        '--purpose', 'matched actual fit roots; more exploration, no final claim'])
    sampled = json.loads((sampling / 'results.json').read_text())
    for old, new in zip(source['episodes'], sampled['episodes']):
        assert old['seed'] == new['seed'] and old['reset_state'] == new['reset_state'] and old['reset_hash'] == new['reset_hash']
        assert old['binary_sha256'] == new['binary_sha256'] and old['recipe'] == new['recipe']
        assert old['sampling_rng_seed'] == new['sampling_rng_seed'] and old['checkpoint_sha256'] == new['checkpoint_sha256']
    (args.out / 'sample-audit').mkdir()
    jobs = [(str(sampling / f'campaign-{s}'), str(INITIAL), str(args.out / 'sample-audit' / f'campaign-{s}'), s == seeds[0]) for s in seeds]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checked = list(pool.map(check, jobs))
    save_json(args.out / 'sample-audit/verification.json', {'checkpoint_sha256': identity, 'episodes': checked,
        'all_physical_decisions': sum(x['decisions'] for x in checked),
        'all_RNG_draws': sum(x['exact_sampling_draws'] for x in checked), 'one_full576_native_replay': True})
    comparison = {'sampled_temperature_point2': source['summary'], 'sampled_temperature_point25': sampled['summary'],
        'per_seed': [{'seed': a['seed'], 'control_cleared': a['normal_cleared'], 'exploration_cleared': b['normal_cleared']}
                     for a, b in zip(source['episodes'], sampled['episodes'])],
        'meaning': 'matched stochastic training outcomes, not frozen policy capability', 'goal_complete': False}
    save_json(args.out / 'sampling_comparison.json', comparison)
    if len({row['normal_cleared'] for row in sampled['episodes']}) < 2:
        save_json(args.out / 'results.json', {**comparison, 'actual_actor_updates': 0,
            'reason': 'no actual full-return diversity; keep real data and do not claim an informative update'})
        return
    training, updated = args.out / 'training', args.out / 'update-audit'
    run(args.out, 'training', ['tools/rl/v1467_mc_value_actor_ppo.py', '--out', str(training), '--source', str(sampling),
        '--checkpoint', str(INITIAL), '--seeds'] + list(map(str, seeds)))
    run(args.out, 'update-audit', ['tools/rl/v1468_mc_value_actor_audit.py', '--source', str(training), '--initial', str(INITIAL),
        '--out', str(updated), '--seeds'] + list(map(str, seeds)))
    proof = json.loads((updated / 'verification.json').read_text())
    assert proof['recorded_presampling_values_exact'] and proof['actual_actor_updates'] > 0
    internal = args.out / 'internal-validation'
    run(args.out, 'internal-validation', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(training / 'policy.ts'),
        '--required-proof', str(updated / 'verification.json'), '--out', str(internal), '--purpose', 'internal_validation', '--batch', '8'])
    result = json.loads((internal / 'verification.json').read_text())
    comparison['frozen_internal'] = result['summary']; comparison['actual_actor_updates'] = proof['actual_actor_updates']
    if result['summary']['normal_clears'] >= 15:
        development = args.out / 'development'
        run(args.out, 'development', ['tools/rl/v1463_onpolicy_actor_panel.py', '--checkpoint', str(training / 'policy.ts'),
            '--required-proof', str(updated / 'verification.json'), '--out', str(development), '--purpose', 'development', '--batch', '8'])
        dev = json.loads((development / 'verification.json').read_text())
        comparison.update(development=dev['summary'], qualification_ready=dev['qualification_ready'])
    assert all(sha256(Path(p)) == h for p, h in closure.items())
    save_json(args.out / 'results.json', comparison)
    print('matched exploration and full-return update completed', json.dumps(comparison), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.exists():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
