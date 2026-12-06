"""Validate broad risk weights with the fully matched fixed32/Phi64 macro."""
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

TRAINING = Path('.tmp_v1425_expanded_lastlife_training_20261201')
AUDIT = Path('.tmp_v1426_expanded_risk_audit_20261201')
BASELINE = Path('.tmp_v1436_macro_baseline_audit_20261201')
INITIAL_MACRO = Path('.tmp_v1438_calibrated_backup_macro_validation_20261201')


def run(out, tag, command):
    with (out / (tag + '.log')).open('w') as log:
        process = subprocess.Popen([sys.executable, '-u'] + command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(out / (tag + '_process.json'), {'pid': process.pid, 'command': [sys.executable, '-u'] + command})
        status = process.wait()
    save_json(out / (tag + '_exit.json'), {'returncode': status})
    if status:
        raise RuntimeError(f'{tag} failed; inspect preserved actual log')


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'waiting_plan.json', {'training': str(TRAINING), 'independent_audit': str(AUDIT),
        'baseline_audit': str(BASELINE), 'internal_roots': list(range(36676, 36692)),
        'development_only_if': 'trained clears>=15/16 and strictly more than matched initial; actual32 >=30 still mandatory',
        'no_final_allocation': True, 'goal_complete': False})
    deadline = time.monotonic() + 18000
    while not all((p / 'verification.json').exists() for p in (TRAINING, AUDIT, BASELINE, INITIAL_MACRO)):
        for p in (TRAINING, AUDIT, BASELINE, INITIAL_MACRO):
            if (p / 'execution_failure.json').exists():
                raise RuntimeError(f'actual prerequisite failed: {p}')
        if time.monotonic() > deadline:
            raise TimeoutError('actual training and full baseline proof required')
        time.sleep(10)
    proof = json.loads((AUDIT / 'verification.json').read_text())
    assert proof['actual_new_Adam_updates'] == 6000 and proof['all_selected_and_last_Adam_counters_equal']
    previous = Path('.tmp_v1438_calibrated_backup_macro_validation_20261201/verification.json')
    reference = json.loads(previous.read_text())
    assert reference['checkpoint_sha256'] == proof['initial_checkpoint_sha256'] == sha256(TRAINING / 'initial.ts')
    assert reference['all_actual_inputs_memory_native_rewards_audited'] and reference['one_full576_native_replay']
    assert reference['purpose'] == 'internal_validation' and reference['summary']['campaigns'] == 16
    save_json(args.out / 'reused_initial_proof.json', {'source': str(previous), 'source_sha256': sha256(previous),
        'same_serialized_checkpoint_sha256': proof['initial_checkpoint_sha256'], 'records': reference,
        'meaning': 'same checkpoint bytes, same decoder/root set; reuse actual all-control/native replay evidence, not a new run'})
    records = {'initial': reference}
    folder = args.out / 'trained'
    run(args.out, 'trained', ['tools/rl/v1438_backup_macro_panel.py', '--checkpoint', str(TRAINING / 'policy.ts'),
        '--required-proof', str(AUDIT / 'verification.json'), '--out', str(folder),
        '--purpose', 'internal_validation', '--batch', '8'])
    record = json.loads((folder / 'verification.json').read_text())
    assert record['all_actual_inputs_memory_native_rewards_audited'] and record['one_full576_native_replay']
    records['trained'] = record
    adopted = records['trained']['summary']['normal_clears'] > records['initial']['summary']['normal_clears']
    save_json(args.out / 'internal_comparison.json', {'arms': {tag: row['summary'] for tag, row in records.items()},
        'new_actual_controls_checked': records['trained']['actual_physical_decisions'], 'reused_actual_initial_controls_checked': records['initial']['actual_physical_decisions'],
        'improves_matched_initial': adopted, 'goal_complete': False})
    development = None
    if adopted and records['trained']['summary']['normal_clears'] >= 15:
        folder = args.out / 'development'
        run(args.out, 'development', ['tools/rl/v1438_backup_macro_panel.py', '--checkpoint', str(TRAINING / 'policy.ts'),
            '--required-proof', str(AUDIT / 'verification.json'), '--out', str(folder), '--purpose', 'development', '--batch', '8'])
        development = json.loads((folder / 'verification.json').read_text())
    save_json(args.out / 'results.json', {'arms': {tag: row['summary'] for tag, row in records.items()},
        'development': development['summary'] if development else None,
        'qualification_ready': bool(development and development['qualification_ready']),
        'final_allocated': False, 'goal_complete': False})
    print('expanded fixed32/Phi64 actual comparison complete', {tag: row['summary']['normal_clears'] for tag, row in records.items()}, flush=True)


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
