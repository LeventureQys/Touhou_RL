"""Collect actual current-student failures on training roots, then audit full inputs."""
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

OUT = Path('.tmp_v1222_student_dagger_collection_20261130')

def collect(seed):
    folder = OUT / f'campaign-{seed}'
    command = [sys.executable, '-u', 'tools/rl/v1217_current_student_dagger.py',
               '--seed', str(seed), '--out', str(folder)]
    with (OUT / f'campaign-{seed}.log').open('w') as log:
        result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    record = {'seed': seed, 'source': str(folder), 'collector_exit_code': result.returncode}
    if result.returncode == 0:
        episode = json.loads((folder / 'episode.json').read_text())
        record['normal_cleared'] = episode['normal_cleared']
        record['source_record_sha256'] = sha256(folder / 'episode.json')
        if episode['normal_cleared']:
            proof = OUT / f'proof-{seed}'
            with (OUT / f'proof-{seed}.log').open('w') as log:
                check = subprocess.run([sys.executable, '-u', 'tools/rl/v1119_mpc_full_hashes.py',
                    '--source', str(folder), '--out', str(proof)], stdout=log, stderr=subprocess.STDOUT)
            record['proof_exit_code'] = check.returncode
            if check.returncode == 0:
                record['proof'] = str(proof)
                record['verification_sha256'] = sha256(proof / 'verification.json')
    return record

def main():
    OUT.mkdir(exist_ok=False)
    reference = json.loads(Path('.tmp_v1089_diverse_training_reference_20261130/manifest.json').read_text())
    current = json.loads(Path('.tmp_v1210_fullscope_terminal_training_20261130/candidate-0/results.json').read_text())
    rows = {r['seed']: r for r in current['episodes']}
    lost = [r['seed'] for r in reference['reference_episodes']
            if r['normal_cleared'] and not rows[r['seed']]['normal_cleared'] and r['seed'] != 36507]
    seeds = lost[:3]
    assert seeds == [36510, 36514, 36525] and all(s < 38000 for s in seeds)
    save_json(OUT / 'plan.json', {'seeds': seeds, 'selection': 'first three actual lost training wins, excluding existing36507',
        'source_checkpoint': '.tmp_v1210_fullscope_terminal_training_20261130/candidate-0/policy.ts',
        'audio': 'collector private60byte muted cfg, SDL_AUDIODRIVER=dummy, explicit checks; fork isolation unchanged',
        'scope': 'future-query teacher data on training roots only; not frozen NN capability or final acceptance'})
    records = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        for future in as_completed([pool.submit(collect, s) for s in seeds]):
            records.append(future.result())
            save_json(OUT / 'progress.json', {'records': records})
            print('current student DAgger result', records[-1], flush=True)
    save_json(OUT / 'manifest.json', {'records': records, 'scope': 'real collection and independent physics proof outcomes; failures retained'})
    assert all(r['collector_exit_code'] == 0 for r in records)

if __name__ == '__main__':
    main()
