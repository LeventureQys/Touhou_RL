"""Add uncovered training worlds to the measured four-action targets."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1563_stage5_mixed_action_targets import ARMS
from touhou_rl.training_arena.logic import sha256


def main(base, coverage, out):
    base_proof = json.loads((base / 'verification.json').read_text())
    coverage_proof = json.loads((coverage / 'verification.json').read_text())
    root_plan = json.loads((coverage / 'plan.json').read_text())
    assert base_proof['action_order'] == list(ARMS)
    base_file = base / 'masked_action_targets.npz'
    assert base_proof['data_sha256'] == sha256(base_file)
    assert coverage_proof['all_changed_endings_replayed'] and coverage_proof['new_gradient_steps'] == 0
    exclusions = set(base_proof['excluded_all_heldout_roots'])
    with np.load(base_file, allow_pickle=False) as z:
        xs, labels, roots = list(z['features']), list(z['clear_delta']), z['seed'].tolist()
        assert np.array_equal(z['measured_mask'], np.isfinite(z['clear_delta']))
    assert len(xs) == len(roots) == 56
    previous_roots = set(roots)
    origin_records = []
    measured_new = 0
    for case in root_plan['cases']:
        seed = case['seed']
        assert 37000 <= seed < 37112 and seed not in exclusions and case['first_proposal'] is None
        audits = [r for r in coverage_proof['checks'] if r['seed'] == seed]
        point = case['uncovered_origin']
        options = ARMS if point['proper_static_scope'] else ARMS[:2]
        assert len(audits) == len(options) and {r['arm'] for r in audits} == set(options)
        first, shared_state = None, None
        update = np.full(len(ARMS), np.nan, np.float32)
        for r in audits:
            assert r['all_NN_actions_masks_memory_rewards_equal'] and r['original_clear'] == case['Phi_clear']
            folder = Path(r['source'])
            assert sha256(folder / 'episode.json') == r['episode_sha256']
            ep = json.loads((folder / 'episode.json').read_text())
            assert ep['source_index'] == point['index'] and ep['origin_frame'] == point['native_frame']
            assert ep['origin_native']['stage'] == ep['origin_state']['stage'] == 5
            assert sha256(folder / 'trajectory.npz') == ep['trajectory_sha256']
            state = (ep['origin_state'], ep['origin_native'])
            assert shared_state is None or shared_state == state
            shared_state = state
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as z:
                obs = z['features'][0].copy()
            assert first is None or np.array_equal(first, obs)
            first = obs
            update[ARMS.index(r['arm'])] = int(r['normal_cleared']) - int(r['original_clear'])
            measured_new += 1
        assert first is not None
        xs.append(first)
        labels.append(update)
        roots.append(seed)
        origin_records.append({'seed': seed, 'index': point['index'], 'frame': point['native_frame'],
            'measured_arms': list(options), 'actual_delta': [int(v) if np.isfinite(v) else None for v in update],
            'source_episode_sha256': {r['arm']: r['episode_sha256'] for r in audits}})
    assert measured_new == coverage_proof['actual_native_branches']
    assert set(roots).isdisjoint(exclusions)
    data = np.stack(labels).astype(np.float32)
    mask = np.isfinite(data)
    assert int(mask.sum()) == 112 + measured_new and np.isin(data[mask], [-1, 0, 1]).all()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    result_file = out / 'masked_action_targets.npz'
    np.savez_compressed(result_file, features=np.stack(xs), clear_delta=data, measured_mask=mask, seed=np.array(roots))
    stats = {'data_sha256': sha256(result_file), 'base_data_sha256': sha256(base_file),
        'coverage_proof_sha256': sha256(coverage / 'verification.json'), 'origins': len(xs), 'unique_roots': len(set(roots)),
        'added_new_seed_roots': len(set(roots) - previous_roots), 'new_observed_action_outcomes': measured_new,
        'action_order': ARMS, 'total_observed_actions': int(mask.sum()), 'unmeasured_kept_masked': int((~mask).sum()),
        'excluded_all_heldout_roots': sorted(exclusions), 'training_only': True, 'new_coverage_origins': origin_records,
        'new_updates': 0, 'goal_complete': False}
    save_json(out / 'verification.json', stats)
    print('stage5 coverage targets', {k: v for k, v in stats.items() if k not in ('new_coverage_origins', 'excluded_all_heldout_roots')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('base', 'coverage', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    main(args.base, args.coverage, args.out)
