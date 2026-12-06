"""Continue the fixed64 natural teacher roots without modifying paused evidence."""
from concurrent.futures import ThreadPoolExecutor, wait, FIRST_COMPLETED
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl import v1268_full_normal_teacher_expansion as collector
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    original = Path('.tmp_v1268_full_normal_teacher_expansion_20261130')
    frozen_progress = original / 'progress.json'
    records = json.loads(frozen_progress.read_text())['records']
    protocol = json.loads((original / 'learning_protocol.json').read_text())
    all_seeds = list(range(36628, 36692))
    assert len(records) == len({r['seed'] for r in records}) == 16
    assert {r['seed'] for r in records} == set(range(36628, 36644))
    for r in records:
        assert r['verified_normal_clear']
        source, proof = Path(r['selected_source']), Path(r['selected_proof'])
        attempt = next(a for a in r['attempts'] if a.get('proof_exit_code') == 0)
        assert sha256(source / 'episode.json') == attempt['source_record_sha256']
        assert sha256(source / 'trajectory.npz') == attempt['trajectory_sha256']
        assert sha256(proof / 'verification.json') == attempt['verification_sha256']
        row = json.loads((source / 'episode.json').read_text())
        check = json.loads((proof / 'verification.json').read_text())
        assert row['normal_cleared'] and row['reset_state']['stage'] == 0
        assert check['all_per_frame_hashes_equal'] and check['per_frame_mismatches'] == 0
    seeds = [s for s in all_seeds if s not in {r['seed'] for r in records}]
    dev = json.loads(Path('configs/normal/stability_expanded_protocol.json').read_text())['development_roots']
    assert not set(seeds) & set(dev) and max(seeds) < 38000
    assert protocol['gradient_training_roots'] == list(range(36628, 36676))
    assert protocol['training_side_validation_roots'] == list(range(36676, 36692))
    shutil.copy2(__file__, args.out / Path(__file__).name)
    shutil.copy2(original / 'learning_protocol.json', args.out / 'learning_protocol.json')
    save_json(args.out / 'plan.json', {
        'resumed_by_explicit_user_goal_activation': True, 'training_roots': all_seeds,
        'reused_completed_records': len(records), 'remaining_roots': seeds, 'workers': 4,
        'frozen_original_progress_sha256': sha256(frozen_progress),
        'learning_protocol_sha256': sha256(original / 'learning_protocol.json'),
        'learning_protocol_chronology': str(original / 'learning_protocol_chronology.json'),
        'teacher_source_sha256': sha256(ROOT / 'tools/rl/v1194_reactive_full_teacher.py'),
        'teacher_binary_sha256': sha256(collector.BINARY),
        'audio': 'private60-byte cfg four fields0; SDL_AUDIODRIVER=dummy; inspect parent/forks/proofs; native Ready/loader guards unchanged',
        'scope': 'reuse16 verified full natural paths; rerun interrupted/unstarted48 roots in new paths; preserve every old attempt; hold final16 labels out of gradients',
    })
    save_json(args.out / 'progress.json', {'records': records, 'completed': 16, 'total': 64,
                                         'verified_teacher_clears': 16, 'reused_completed_records': 16})
    collector.OUT = args.out
    collector.STOP.clear()
    os.environ['SDL_AUDIODRIVER'] = 'dummy'
    remaining = iter(seeds)
    pool = ThreadPoolExecutor(max_workers=4)
    pending = {}
    try:
        for _ in range(4):
            seed = next(remaining)
            pending[pool.submit(collector.one, seed)] = seed
        while pending:
            done, _ = wait(pending, timeout=10, return_when=FIRST_COMPLETED)
            for future in done:
                seed = pending.pop(future)
                try:
                    record = future.result()
                except Exception as error:
                    record = {'seed': seed, 'execution_error': repr(error), 'verified_normal_clear': False}
                records.append(record)
                save_json(args.out / 'progress.json', {'records': records, 'completed': len(records), 'total': 64,
                    'verified_teacher_clears': sum(r.get('verified_normal_clear', False) for r in records),
                    'reused_completed_records': 16})
                print('resumed fixed teacher panel', seed, record.get('verified_normal_clear'), len(records), '/64', flush=True)
                if not collector.STOP.is_set():
                    seed = next(remaining, None)
                    if seed is not None:
                        pending[pool.submit(collector.one, seed)] = seed
        save_json(args.out / 'manifest.json', {'records': records, 'training_roots': all_seeds,
            'completed': len(records), 'verified_teacher_clears': sum(r.get('verified_normal_clear', False) for r in records),
            'reused_completed_records': 16, 'scope': 'actual fixed64 teacher panel,16 old plus48 resumed, not a frozen NN acceptance score'})
    except KeyboardInterrupt:
        collector.STOP.set()
        with collector.LOCK:
            for proc in collector.CHILDREN.values():
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGINT)
        raise
    finally:
        collector.STOP.set()
        pool.shutdown(wait=True, cancel_futures=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
