"""Compare pre/post-RL hierarchical policies; preserve original Normal gates."""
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

INITIAL = Path('.tmp_v1445_soft_risk_actor_initial_20261201/initial.ts')
TRAINED = Path('.tmp_v1451_soft_actor_ppo_continuation_20261201/policy.ts')
AUDIT = Path('.tmp_v1452_soft_actor_continuation_audit_20261201')
BASELINE = Path('.tmp_v1454_group_disabled_audit_20261201')


def run(out, tag, command):
    with (out / (tag + '.log')).open('w') as log:
        p = subprocess.Popen([sys.executable, '-u'] + command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        save_json(out / (tag + '_process.json'), {'pid': p.pid, 'command': [sys.executable, '-u'] + command})
        code = p.wait()
    save_json(out / (tag + '_exit.json'), {'returncode': code})
    if code:
        raise RuntimeError(f'{tag} failed; preserve and inspect actual log')


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'waiting_plan.json', {'initial': str(INITIAL), 'trained': str(TRAINED),
        'temperature': .2, 'gate': 'Phi vs sum36 then conditional direction mode',
        'internal_roots': list(range(36676, 36692)), 'development_only_if': 'internal >=15; actual development32 >=30 still mandatory',
        'no_final_allocation': True, 'goal_complete': False})
    deadline = time.monotonic() + 7200
    while not all((p / 'verification.json').exists() for p in (AUDIT, BASELINE)):
        if time.monotonic() > deadline:
            raise TimeoutError('actual independent actor and baseline proof required')
        time.sleep(5)
    records = {}
    for tag, checkpoint in (('initial', INITIAL), ('trained', TRAINED)):
        run(args.out, tag, ['tools/rl/v1455_group_macro_panel.py', '--checkpoint', str(checkpoint),
            '--required-proof', str(AUDIT / 'verification.json'), '--out', str(args.out / tag),
            '--purpose', 'internal_validation', '--batch', '8'])
        records[tag] = json.loads((args.out / tag / 'verification.json').read_text())
    development = {}
    for tag in sorted(records, key=lambda t: records[t]['summary']['normal_clears'], reverse=True):
        if records[tag]['summary']['normal_clears'] < 15:
            continue
        checkpoint = INITIAL if tag == 'initial' else TRAINED
        run(args.out, tag + '_development', ['tools/rl/v1455_group_macro_panel.py', '--checkpoint', str(checkpoint),
            '--required-proof', str(AUDIT / 'verification.json'), '--out', str(args.out / (tag + '_development')),
            '--purpose', 'development', '--batch', '8'])
        development[tag] = json.loads((args.out / (tag + '_development') / 'verification.json').read_text())
        if development[tag]['qualification_ready']:
            break
    save_json(args.out / 'results.json', {'arms': {tag: r['summary'] for tag, r in records.items()},
        'development': {tag: r['summary'] for tag, r in development.items()},
        'qualification_ready': any(r['qualification_ready'] for r in development.values()),
        'final_allocated': False, 'goal_complete': False})
    print('hierarchical pre/post actor comparison complete', {tag: r['summary']['normal_clears'] for tag, r in records.items()}, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
