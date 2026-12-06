"""Audit each immutable natural training episode while collection continues."""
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
from tools.rl.v1407_lastlife_plan_audit import audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

COHORT = Path('.tmp_v1414_phi_training_cohort_20261201')
CHECKPOINT = Path('.tmp_v1405_lastlife_plan_policy_20261201/disabled.ts')


def check(job):
    seed, out = job
    return audit(COHORT / 'natural' / f'campaign-{seed}', CHECKPOINT,
        out / f'campaign-{seed}', replay=seed in (37000, 37002))


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    cohort = json.loads((COHORT / 'cohort.json').read_text())
    assert cohort['split_defined_before_any_episode']
    assert cohort['fit_roots'] == list(range(37000, 37112)) and cohort['heldout_training_roots'] == list(range(37112, 37128))
    roots = cohort['fit_roots'] + cohort['heldout_training_roots']
    identity = sha256(CHECKPOINT); cohort_hash = sha256(COHORT / 'cohort.json')
    save_json(args.out / 'plan.json', {'cohort_sha256': cohort_hash, 'checkpoint_sha256': identity,
        'training_roots': roots, 'workers': 2, 'full576_native_replay_roots': [37000, 37002],
        'scope': 'all actual control/Phi/memory/native-ending training data audit; not final acceptance', 'goal_complete': False})
    submitted, checked, futures = set(), {}, {}
    deadline = time.monotonic() + 10800
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        while len(checked) < len(roots):
            assert sha256(CHECKPOINT) == identity and sha256(COHORT / 'cohort.json') == cohort_hash
            for seed in roots:
                if seed not in submitted and (COHORT / 'natural' / f'campaign-{seed}' / 'episode.json').exists():
                    futures[pool.submit(check, (seed, args.out))] = seed
                    submitted.add(seed)
            for future in list(futures):
                if future.done():
                    seed = futures.pop(future)
                    checked[seed] = future.result()
                    save_json(args.out / 'progress.json', {'submitted': len(submitted), 'audited': len(checked),
                        'actual_controls_checked': sum(r['decisions'] for r in checked.values())})
            if (COHORT / 'natural' / 'execution_failure.json').exists():
                raise RuntimeError('actual cohort collection failed; retain completed per-episode audits')
            if time.monotonic() > deadline:
                raise TimeoutError('full actual128 cohort audit required')
            if len(checked) < len(roots):
                time.sleep(3)
    assert not futures and set(checked) == set(roots)
    source = json.loads((COHORT / 'natural' / 'results.json').read_text())
    assert len(source['episodes']) == 128
    save_json(args.out / 'verification.json', {'cohort_sha256': cohort_hash, 'checkpoint_sha256': identity,
        'episodes': [checked[seed] for seed in roots], 'summary': source['summary'],
        'actual_controls_checked': sum(r['decisions'] for r in checked.values()),
        'all_actual_controls_memory_native_rewards_equal': True, 'two_full576_native_replays': True,
        'fit_roots': cohort['fit_roots'], 'heldout_training_roots': cohort['heldout_training_roots'],
        'not_development_or_final_acceptance': True, 'goal_complete': False})
    print('new actualPhi128 training cohort fully audited', source['summary'], flush=True)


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
