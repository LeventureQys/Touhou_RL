"""Evaluate the frozen option policy on16 untouched internal validation roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1352_temporal_option_campaigns import batch_campaigns
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import summary
from touhou_rl.training_arena.logic import sha256


def check(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]), replay=job[3])


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    identity = sha256(args.checkpoint)
    baseline = Path('.tmp_v1353_option_baseline_complete_audit_20261201/verification.json')
    deadline = time.monotonic() + 1800
    save_json(args.out / 'waiting_plan.json', {'required_baseline_proof': str(baseline), 'checkpoint_sha256': identity,
        'roots': list(range(36676, 36692)), 'purpose': 'internal validation only; no gradients, development or final allocation'})
    while not baseline.exists():
        if time.monotonic() > deadline:
            raise TimeoutError('complete baseline option parity required')
        time.sleep(5)
    proof = json.loads(baseline.read_text())
    assert proof['original_Phi_complete_trace_equal'] and proof['all_replayed576_equal'] and proof['normal_cleared']
    update = json.loads(Path('.tmp_v1351_option_update_audit_20261201/verification.json').read_text())
    assert update['checkpoint_sha256'] == identity and update['frozen_reference_equal']
    save_json(args.out / 'plan.json', {'checkpoint': str(args.checkpoint), 'checkpoint_sha256': identity,
        'seeds': list(range(36676, 36692)), 'natural_start': True, 'continues': False,
        'baseline_complete_proof_sha256': sha256(baseline), 'update_proof_sha256': sha256(Path('.tmp_v1351_option_update_audit_20261201/verification.json')),
        'qualification_threshold_unchanged': 'cold dev30/32; fresh final61/64 and each30/32; final2 full draw reference traces',
        'final_allocated': False, 'goal_complete': False})
    rows = []
    roots = list(range(36676, 36692))
    for begin in (0, 8):
        assert sha256(args.checkpoint) == identity
        rows.extend(batch_campaigns(args.out / 'campaigns', roots[begin:begin + 8], args.checkpoint))
        save_json(args.out / 'progress.json', {'summary': summary(rows), 'completed': len(rows)})
    save_json(args.out / 'native_results.json', {'episodes': rows, 'summary': summary(rows)})
    jobs = [(str(args.out / 'campaigns' / f'campaign-{seed}'), str(args.checkpoint), str(args.out / 'audit' / f'campaign-{seed}'), seed == roots[0]) for seed in roots]
    (args.out / 'audit').mkdir()
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(check, jobs))
    assert len(rows) == len(checks) == 16 and sha256(args.checkpoint) == identity
    save_json(args.out / 'verification.json', {'checkpoint_sha256': identity, 'summary': summary(rows),
        'episodes': checks, 'actual_physical_decisions': sum(r['decisions'] for r in checks),
        'option_boundaries': sum(r['option_boundaries'] for r in checks), 'all_actions_memory_native_rewards_audited': True,
        'one_full_current576_native_replay': True, 'final_allocated': False, 'goal_complete': False})
    print('option frozen internal16 validation', summary(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
