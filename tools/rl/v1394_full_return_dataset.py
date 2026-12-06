"""FullNormal MonteCarlo labels with the dedicated option-auditor output interface."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

PRIOR = Path('.tmp_v1365_temporal_option_longrun_20261201/round-00/training/policy.ts')
NATURAL = Path('.tmp_v1384_greedy_training_failures_20261201')
TEACHERS = [(Path('.tmp_v1383_fullending_all37_20261201'), Path('.tmp_v1387_sampled_fullending_audit_20261201')),
            (Path('.tmp_v1385_greedy_fullending_seed36745_20261201'), Path('.tmp_v1386_greedy_fullending_audit_20261201'))]


def check(job):
    return audit(Path(job[0]), PRIOR, Path(job[1]))


def selected_rows(folder, row):
    assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
    with np.load(folder / 'trajectory.npz', allow_pickle=False) as d:
        selected = d['option_decision'].astype(bool) & (d['stage'] == 7)
        x, action = d['features'][selected].copy(), d['option'][selected].copy()
    assert np.all(x[:, 3] == 0)
    return x, action, np.full(len(action), float(row['normal_cleared']), np.float32)


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'waiting_plan.json', {'natural': str(NATURAL), 'teachers': [str(t[0]) for t in TEACHERS],
        'target': 'actual completeNormal terminal1/else0 for observed actions only; all37 teacher labels directly measured', 'goal_complete': False})
    deadline = time.monotonic() + 14400
    required = [NATURAL / 'results.json'] + [proof / 'verification.json' for _, proof in TEACHERS]
    while not all(path.exists() for path in required):
        if time.monotonic() > deadline:
            raise TimeoutError('real completed natural and all37 audited teacher fates required')
        time.sleep(10)
    original = json.loads((NATURAL / 'results.json').read_text())
    rows = sorted(original['episodes'], key=lambda r: r['seed'])
    assert [r['seed'] for r in rows] == list(range(36740, 36756))
    assert all(r['checkpoint_sha256'] == sha256(PRIOR) and r['mode'] == 'student' and r['end'] != 'frame_cap' for r in rows)
    (args.out / "natural_actions").mkdir()
    jobs = [(str(NATURAL / f"campaign-{r['seed']}"), str(args.out / "natural_actions" / f"campaign-{r['seed']}")) for r in rows]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(check, jobs))
    save_json(args.out / 'natural_audit.json', {'checkpoint_sha256': sha256(PRIOR), 'episodes': checks,
        'actual_controls': sum(r['decisions'] for r in checks)})
    xs, options, returns, seeds, groups, records = [], [], [], [], [], []
    def append(folder, row, group):
        x, option, value = selected_rows(folder, row)
        xs.append(x);options.append(option);returns.append(value)
        seeds.append(np.full(len(x), row['seed'], np.int64));groups.append(np.full(len(x), group, np.int64))
        records.append({'group': group, 'source': str(folder), 'seed': row['seed'], 'normal_cleared': row['normal_cleared'],
            'eligible_rows': len(x), 'episode_sha256': sha256(folder / 'episode.json'), 'trajectory_sha256': row['trajectory_sha256'],
            'meaning': 'actual chosen option fullending return; no outcome label for untested alternative options'})
    for i, row in enumerate(rows):
        append(NATURAL / f"campaign-{row['seed']}", row, i)
    tx, ty, teacher_records = [], [], []
    group = len(rows)
    for folder, proof_folder in TEACHERS:
        proof = json.loads((proof_folder / 'verification.json').read_text())
        assert proof['all37_fullending_cases_audited'] and proof['checkpoint_sha256'] == sha256(PRIOR)
        result = json.loads((folder / 'results.json').read_text())
        assert sha256(folder / 'labels.npz') == proof['labels_sha256'] == result['labels_sha256']
        with np.load(folder / 'labels.npz', allow_pickle=False) as d:
            assert np.array_equal(d['option'], np.arange(37))
            tx.append(d['features'].copy());ty.append(d['normal_clear'].copy())
        for row in result['episodes']:
            suffix = folder / f"option-{row['forced_option']:02d}" / f"campaign-{row['seed']}"
            assert row['end'] != 'frame_cap' and row['checkpoint_sha256'] == sha256(PRIOR)
            append(suffix, row, group)
            group += 1
        teacher_records.append({'source': str(folder), 'audit_sha256': sha256(proof_folder / 'verification.json'),
            'source_results_sha256': sha256(folder / 'results.json'), 'winning_options': result['winning_options'],
            'baseline_greedy_suffix': proof['same_greedy_source_suffix']})
    x, action, value, seed, group = [np.concatenate(v) for v in (xs, options, returns, seeds, groups)]
    assert not set(seed) & set(range(36676, 36692)) and np.all((seed >= 36740) & (seed < 38000))
    np.savez_compressed(args.out / 'montecarlo.npz', features=x, option=action, normal_return=value, seed=seed, group=group)
    np.savez_compressed(args.out / 'fullending_counterfactuals.npz', features=np.stack(tx), normal_return=np.stack(ty))
    save_json(args.out / 'manifest.json', {'prior_checkpoint': str(PRIOR), 'prior_checkpoint_sha256': sha256(PRIOR),
        'montecarlo_sha256': sha256(args.out / 'montecarlo.npz'), 'counterfactuals_sha256': sha256(args.out / 'fullending_counterfactuals.npz'),
        'observed_action_rows': len(x), 'dense_teacher_states': len(tx), 'dense_actual_option_labels': len(tx) * 37,
        'sources': records, 'teacher_sources': teacher_records, 'natural_controls_audited': sum(r['decisions'] for r in checks),
        'gradient_natural_roots': list(range(36740, 36752)), 'heldout_natural_roots': list(range(36752, 36756)),
        'actual_heldout_roots_with_6B_rows': sorted(set(seed[seed >= 36752].tolist())),
        'scope': 'true fullending MonteCarlo for actual selected options, including real teacher successor paths; unobserved alternatives remain unlabeled; no internal16/dev/final gradients', 'goal_complete': False})
    print('actual fullreturn dataset complete', len(x), 'observed actions;', len(tx) * 37, 'complete alternative labels', flush=True)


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
