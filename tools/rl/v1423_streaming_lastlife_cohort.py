"""Collect last-life native alternatives only from independently audited new roots."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1412_lastlife_counterfactuals import collect_query, select_indices
from tools.rl.v1411_lastlife_risk_diagnostic import scope
from tools.rl.v1422_phi_cohort_audit import COHORT, CHECKPOINT
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

AUDITS = Path('.tmp_v1422_phi_cohort_audit_20261201')
PHI = Path('.tmp_v1347_temporal_option_training_20261201/baseline.ts')


def collect(job):
    seed, count, out = job
    torch.set_num_threads(1)
    source = COHORT / 'natural' / f'campaign-{seed}'
    audit_path = AUDITS / f'campaign-{seed}' / 'verification.json'
    audit = json.loads(audit_path.read_text())
    assert audit['source_record_sha256'] == sha256(source / 'episode.json')
    assert audit['all_actual72_inputs_equal'] and audit['all_option_memory_equal'] and audit['native_events_and_terminal_reward_equal']
    row = json.loads((source / 'episode.json').read_text())
    assert row['checkpoint_sha256'] == sha256(CHECKPOINT)
    assert row['natural_start'] and row['warm_prefix'] is None and row['mode'] == 'student'
    assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(source / 'trajectory.npz', allow_pickle=False) as data:
        arrays = {key: data[key].copy() for key in ('features', 'action', 'mask', 'frame', 'stage', 'option', 'option_decision', 'native_deaths_delta')}
    eligible = int(scope(arrays['features']).sum())
    result = {'seed': seed, 'source': str(source), 'source_audit_sha256': sha256(audit_path),
        'split': 'fit' if seed < 37112 else 'heldout_training_roots', 'eligible_states': eligible, 'queries': []}
    if not eligible:
        return result
    model = torch.jit.load(str(PHI)).eval()
    assert not model.learned_enabled
    for index in select_indices(row, arrays, count):
        folder = out / 'queries' / f'seed-{seed}-row-{index}'
        x, scores, record = collect_query(source, row, arrays, index, model, folder, 48)
        assert scope(x[None])[0]
        record.update(split=result['split'], source_control_audit_sha256=sha256(audit_path),
            verification=str(folder / 'verification.json'), verification_sha256=sha256(folder / 'verification.json'))
        result['queries'].append({'features': x, 'scores': scores, 'record': record})
        print('new-cohort lastlife real37 query', seed, index, len(result['queries']), flush=True)
    return result


def main(args):
    assert 2 <= args.queries_per_seed <= 16 and 1 <= args.workers <= 2
    args.out.mkdir(exist_ok=False); (args.out / 'queries').mkdir(); (args.out / 'sources').mkdir()
    shutil.copy2(__file__, args.out / Path(__file__).name)
    cohort = json.loads((COHORT / 'cohort.json').read_text())
    assert cohort['split_defined_before_any_episode']
    fit, holdout = cohort['fit_roots'], cohort['heldout_training_roots']
    roots = fit + holdout
    assert fit == list(range(37000, 37112)) and holdout == list(range(37112, 37128))
    cohort_hash = sha256(COHORT / 'cohort.json')
    paths = ('tools/rl/v1423_streaming_lastlife_cohort.py', 'tools/rl/v1412_lastlife_counterfactuals.py',
        'tools/rl/v1371_onpolicy_option_counterfactuals.py', 'tools/rl/v1095_private_fork_probe.py',
        'tools/rl/v1411_lastlife_risk_diagnostic.py', 'touhou_rl/training_arena/campaign_logic.py',
        'touhou_rl/training_arena/fork_logic.py', 'touhou_rl/training_arena/logic.py')
    closure = {p: sha256(Path(p)) for p in paths}
    save_json(args.out / 'plan.json', {'cohort_sha256': cohort_hash, 'fit_roots': fit, 'heldout_training_roots': holdout,
        'queries_per_seed': args.queries_per_seed, 'workers': args.workers, 'runtime_source_sha256': closure,
        'only_after_all_control_source_audit': True, 'all37_retained': True, 'scope': 'lastlife6B zeroBomb mobile',
        'native_step_frames': 2, 'commitment_frames': 32, 'horizon_frames': 96,
        'include_natural_wins_and_losses': True, 'internal16_development_final_used': False, 'goal_complete': False})
    deadline = time.monotonic() + 21600
    submitted, done, futures, rows = set(), {}, {}, []
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        while len(done) < len(roots):
            assert sha256(COHORT / 'cohort.json') == cohort_hash
            assert all(sha256(Path(p)) == h for p, h in closure.items())
            for seed in roots:
                if seed not in submitted and (AUDITS / f'campaign-{seed}' / 'verification.json').exists():
                    futures[pool.submit(collect, (seed, args.queries_per_seed, args.out))] = seed
                    submitted.add(seed)
            for future in list(futures):
                if future.done():
                    seed = futures.pop(future); result = future.result()
                    rows.extend(result.pop('queries')); done[seed] = result
                    save_json(args.out / 'sources' / f'seed-{seed}.json', result)
                    save_json(args.out / 'progress.json', {'audited_sources_processed': len(done), 'states': len(rows),
                        'native_outcomes': len(rows) * 37, 'sources_with_lastlife': sum(r['eligible_states'] > 0 for r in done.values())})
            for path in (COHORT / 'natural' / 'execution_failure.json', AUDITS / 'execution_failure.json'):
                if path.exists():
                    raise RuntimeError(f'actual source prerequisite failed: {path}')
            if time.monotonic() > deadline:
                raise TimeoutError('actual128 audited sources and last-life branches required')
            if len(done) < len(roots):
                time.sleep(3)
    assert set(done) == set(roots) and not futures and rows
    rows.sort(key=lambda r: (r['record']['seed'], r['record']['source_index']))
    np.savez_compressed(args.out / 'counterfactuals.npz', features=np.stack([r['features'] for r in rows]),
        native_scores=np.stack([r['scores'] for r in rows]), roots=np.array([r['record']['seed'] for r in rows]))
    save_json(args.out / 'manifest.json', {'rows': len(rows), 'option_outcomes': len(rows) * 37,
        'counterfactuals_sha256': sha256(args.out / 'counterfactuals.npz'), 'features': 576,
        'fit_roots': fit, 'heldout_roots': holdout, 'queries': [r['record'] for r in rows],
        'source_cohort_sha256': cohort_hash, 'source_scan': [done[seed] for seed in roots],
        'all_actual_source_controls_audited_before_query': True, 'original576_all_equal': True,
        'original_dynamicPhi_full96_prefix_equal': True, 'parent_hashes_all_unchanged': True,
        'two_independent_current576_replays_per_query': True, 'runtime_source_closure_unchanged': True,
        'internal16_development_final_used': False, 'goal_complete': False})
    print('expanded lastlife cohort real native labels complete', len(rows), 'states', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--queries-per-seed', type=int, default=8); p.add_argument('--workers', type=int, default=2)
    args = p.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
