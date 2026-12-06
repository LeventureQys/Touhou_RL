"""Compare actual Phi-equivalent initial control and Phi-aligned fullreturn learning."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json


def run(out, tag, purpose='internal_validation'):
    checkpoint = Path('.tmp_v1399_phi_fullreturn_training_20261201') / ('initial.ts' if tag == 'initial' else 'policy.ts')
    proof = Path('.tmp_v1401_phi_fullreturn_audit_20261201') / tag / 'verification.json'
    name = tag if purpose == 'internal_validation' else tag + '_development32'
    command = [sys.executable, '-u', 'tools/rl/v1402_phi_fullreturn_panel.py', '--checkpoint', str(checkpoint),
        '--required-proof', str(proof), '--out', str(out / name), '--purpose', purpose, '--batch', '8']
    with (out / (name + '.log')).open('w') as log:
        p = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(out / (name + '_process.json'), {'pid': p.pid, 'command': command})
        status = p.wait()
    save_json(out / (name + '_exit.json'), {'returncode': status})
    if status:
        raise RuntimeError(f'fullreturn {name} failed; inspect preserved log')
    return tag, json.loads((out / name / 'verification.json').read_text())


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    proof = Path('.tmp_v1401_phi_fullreturn_audit_20261201/verification.json')
    source = Path('.tmp_v1399_phi_fullreturn_training_20261201')
    deadline = time.monotonic() + 14400
    save_json(args.out / 'waiting_plan.json', {'required': str(proof), 'arms': ['initial', 'trained'],
        'scope': 'same Phi-before6B scope in both, then frozen prior or learned fullEnding values; full internal16 and all-controls audit; no final allocation'})
    while not proof.exists():
        if (source / 'execution_failure.json').exists() or (source / 'unqualified_teacher_fit.json').exists() or (source / 'no_corrective_teacher_state.json').exists():
            raise RuntimeError('actual fullreturn checkpoint unavailable')
        if time.monotonic() > deadline:
            raise TimeoutError('actual independent fullreturn update audit required')
        time.sleep(10)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = dict(pool.map(lambda tag: run(args.out, tag), ('initial', 'trained')))
    save_json(args.out / 'internal_comparison.json', {'arms': {tag: row['summary'] for tag, row in results.items()},
        'actual_controls_checked': sum(row['actual_physical_decisions'] for row in results.values()), 'goal_complete': False})
    best = max(results, key=lambda tag: (results[tag]['summary']['normal_clears'], -results[tag]['summary']['deaths']))
    if best == 'trained' and results['trained']['summary']['normal_clears'] > results['initial']['summary']['normal_clears']:
        _, development = run(args.out, best, 'development')
        save_json(args.out / 'development_decision.json', {'tag': best, 'summary': development['summary'],
            'qualification_ready': development['qualification_ready'], 'final_allocated': False, 'goal_complete': False})
    save_json(args.out / 'results.json', {'arms': {tag: row['summary'] for tag, row in results.items()},
        'best_internal': best, 'final_allocated': False, 'goal_complete': False,
        'scope': 'actual complete internal16 scores; teacher training-state selections are not substituted for real episodes'})
    print('actual fullEnding value comparison complete', {tag: row['summary'] for tag, row in results.items()}, flush=True)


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
