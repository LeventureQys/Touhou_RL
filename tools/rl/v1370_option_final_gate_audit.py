"""Reject an actual internal16 panel without consuming any final seed."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    registry = Path('.tmp_v955_acceptance_registry_20261130')
    before = {p.name: sha256(p) for p in registry.glob('panel-*.json')}
    config = json.loads(args.config.read_text())
    checkpoint = Path(config['checkpoint'])
    identity = sha256(checkpoint)
    target = args.out / 'must_not_be_created'
    command = [sys.executable, '-u', 'tools/rl/v1368_temporal_option_acceptance.py', '--config', str(args.config),
        '--game', '/root/v400-data/game', '--reference', config['draw_reference'],
        '--development-audit', '.tmp_v1365_temporal_option_longrun_20261201/round-00/internal16', '--out', str(target)]
    completed = subprocess.run(command, cwd=ROOT, capture_output=True, text=True, timeout=120)
    after = {p.name: sha256(p) for p in registry.glob('panel-*.json')}
    assert completed.returncode == 2, (completed.returncode, completed.stdout, completed.stderr)
    assert before == after and not target.exists() and sha256(checkpoint) == identity
    save_json(args.out / 'verification.json', {'command': command, 'native_exit_code': completed.returncode,
        'stdout': completed.stdout, 'stderr': completed.stderr, 'actual_input': 'real complete internal16 14/16 proof, never formal32 development',
        'registry_before': before, 'registry_after': after, 'no_final_seed_allocated': True,
        'output_run_not_created': True, 'checkpoint_unchanged': True, 'goal_complete': False,
        'scope': 'negative qualification gate only; no claim of actual positive final acceptance'})
    print('actual internal16 rejected; native exit2, registry unchanged, no final seed or run created', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
