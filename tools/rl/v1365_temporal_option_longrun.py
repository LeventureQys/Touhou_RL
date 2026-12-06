"""Iterate real on-policy Normal collection, PPO, audit and full validation.

This bounded experiment is a work package, not a replacement completion goal.
Final61/64 qualification remains external and uses the shared seed registry.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def run(output, name, arguments):
    log = output / (name + '.log')
    command = [sys.executable, '-u'] + arguments
    with log.open('w') as stream:
        process = subprocess.Popen(command, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT)
        save_json(output / (name + '_process.json'), {'pid': process.pid, 'command': command, 'started': time.time(), 'log': str(log)})
        status = process.wait()
    save_json(output / (name + '_exit.json'), {'returncode': status, 'log_sha256': sha256(log)})
    if status:
        raise RuntimeError(f'{name} exited{status}; preserve original scene and inspect{log}')


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    initial = Path('.tmp_v1347_temporal_option_training_20261201/policy.ts')
    verified = json.loads(Path('.tmp_v1354_temporal_option_validation_20261201/verification.json').read_text())
    assert verified['checkpoint_sha256'] == sha256(initial) and verified['summary']['normal_clears'] == 12
    best = initial
    best_score = (12, -85.)
    development = set(json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots'])
    reserved = set()
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    for path in registry.glob('panel-*.json'):
        panel = json.loads(path.read_text())
        for key in ('seeds', 'roots'):
            reserved.update(panel.get(key, []))
        for batch in panel.get('batches', []):
            reserved.update(batch.get('seeds', []) if isinstance(batch, dict) else batch)
    allocated = list(range(36740, 36740 + args.rounds * 8))
    assert args.rounds == 8 and not set(allocated) & (development | reserved | set(range(36668, 36692)))
    assert max(allocated) < 38000
    frozen_sources = ('tools/rl/v1346_temporal_option_policy.py', 'tools/rl/v1352_temporal_option_campaigns.py',
        'tools/rl/v1349_temporal_option_audit.py', 'tools/rl/v1362_temporal_option_panel.py',
        'tools/rl/v1363_continuing_option_ppo.py', 'tools/rl/v1364_continuing_option_ppo_audit.py', 'tools/rl/v1365_temporal_option_longrun.py')
    closure = {name: sha256(Path(name)) for name in frozen_sources}
    save_json(args.out / 'plan.json', {'initial_checkpoint': str(initial), 'initial_checkpoint_sha256': sha256(initial),
        'rounds': args.rounds, 'allocated_gradient_roots': allocated, 'per_round': '8new real onpolicy full campaigns; audit all controls/RNG; actual PPO; independent Adam/export audit;16 full internal validation and action audit',
        'sampling_temperature': .08, 'native_batch': 8, 'PPO_reward': 'terminal fullNormal1/else0, gamma/lambda1',
        'model_selection': 'maximize internal16 clears then minimize counted deaths; retain all rejected models and scenes; internal16/dev/final never gradients',
        'native_preflight': 'private60-bytecfg four audio fields0 plus dummy; verified inside LogicEnv before/after every native process',
        'runtime_source_sha256': closure, 'final_registry': str(registry), 'reserved_final_seeds': sorted(reserved),
        'formal_qualification': 'only after actual dev32 >=30 plus all action/memory/native audit; final same frozen policy fresh2x32 >=61 each>=30 plus2 full draw traces',
        'old_WP05': 'paused untouched', 'work_package_complete_is_not_goal_complete': True, 'goal_complete': False})
    reports = []
    for number in range(args.rounds):
        assert all(sha256(Path(name)) == digest for name, digest in closure.items())
        folder = args.out / f'round-{number:02d}'
        folder.mkdir(exist_ok=False)
        roots = list(range(36740 + 8 * number, 36748 + 8 * number))
        samples, training, update, evaluation = [folder / name for name in ('samples', 'training', 'update_audit', 'internal16')]
        root_args = [str(seed) for seed in roots]
        save_json(args.out / 'progress.json', {'round': number, 'phase': 'native_sampling', 'best_checkpoint': str(best), 'best_internal16': best_score[0], 'goal_complete': False})
        run(folder, 'sampling', ['tools/rl/v1352_temporal_option_campaigns.py', '--out', str(samples), '--checkpoint', str(best), '--seeds'] + root_args + ['--batch', '8', '--mode', 'sample', '--temperature', '.08', '--purpose', 'new training-only onpolicy temporal-option cohort'])
        run(folder, 'training', ['tools/rl/v1363_continuing_option_ppo.py', '--out', str(training), '--source', str(samples), '--checkpoint', str(best), '--seeds'] + root_args)
        if (training / 'no_outcome_diversity.json').exists():
            reports.append({'round': number, 'gradient_roots': roots, 'actual_updates': 0, 'reason': 'actual terminal returns lack diversity; all native controls still audited'})
            save_json(args.out / 'completed_rounds.json', {'rounds': reports, 'goal_complete': False})
            continue
        candidate = training / 'policy.ts'
        run(folder, 'update_audit', ['tools/rl/v1364_continuing_option_ppo_audit.py', '--source', str(training), '--initial', str(best), '--out', str(update), '--seeds'] + root_args)
        run(folder, 'internal16', ['tools/rl/v1362_temporal_option_panel.py', '--checkpoint', str(candidate), '--required-proof', str(update / 'verification.json'), '--out', str(evaluation), '--purpose', 'internal_validation', '--batch', '8'])
        result = json.loads((evaluation / 'verification.json').read_text())
        score = (result['summary']['normal_clears'], -result['summary']['deaths'])
        adopted = score > best_score
        if adopted:
            best, best_score = candidate, score
        reports.append({'round': number, 'gradient_roots': roots, 'checkpoint': str(candidate), 'checkpoint_sha256': sha256(candidate),
            'internal16': result['summary'], 'adopted_for_next_sampling': adopted, 'retained_for_final_comparison': False,
            'actual_updates': json.loads((update / 'verification.json').read_text())['actual_actor_updates']})
        save_json(args.out / 'completed_rounds.json', {'rounds': reports, 'best_checkpoint': str(best), 'best_internal16': best_score[0], 'goal_complete': False})
        if best_score[0] >= 15 and adopted:
            dev = folder / 'development32'
            run(folder, 'development32', ['tools/rl/v1362_temporal_option_panel.py', '--checkpoint', str(best), '--required-proof', str(update / 'verification.json'), '--out', str(dev), '--purpose', 'development', '--batch', '8'])
            qualification = json.loads((dev / 'verification.json').read_text())
            if qualification['qualification_ready']:
                save_json(args.out / 'qualification_ready.json', {'checkpoint': str(best), 'checkpoint_sha256': sha256(best), 'development_proof': str(dev / 'verification.json'),
                    'final_allocated': False, 'goal_complete': False, 'next': 'freeze final37-option backend/source closure, allocate truly fresh shared-registry64 and run original final/draw gates'})
                return
    save_json(args.out / 'results.json', {'completed_rounds': reports, 'best_checkpoint': str(best), 'best_internal16': best_score[0],
        'work_package_complete': True, 'goal_complete': False, 'next': 'review actual full-campaign learning curve and failures, then continue toward dev30/32 and final61/64; do not declare overall complete'})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--rounds', type=int, default=8)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
