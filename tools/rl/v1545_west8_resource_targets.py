"""Attach observed paired 6B entry resource targets to the expanded West8 data."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1542_west8_expanded_fit import OLD
from touhou_rl.training_arena.logic import sha256


def main(fit, branches, out):
    proof = json.loads((fit / 'verification.json').read_text())
    pairs_path = fit / 'measured_pairs.npz'
    assert sha256(pairs_path) == proof['data_sha256']
    old_proof = json.loads((OLD / 'verification.json').read_text())
    old_path = OLD / 'measured_pairs.npz'
    assert sha256(old_path) == old_proof['pairs_npz_sha256']
    attribution_path = branches / 'resource_attribution.json'
    attribution = json.loads(attribution_path.read_text())
    assert attribution['proof_sha256'] == proof['branch_proof_sha256'] == sha256(branches / 'verification.json')
    with np.load(pairs_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}
    with np.load(old_path, allow_pickle=False) as z:
        offset = len(z['seed'])
        for name in ('seed', 'features', 'delta', 'gradient_allowed'):
            assert np.array_equal(data[name][:offset], z[name])
        old_delta = z['actual_entry6B_resource_delta']
        old_mask = z['resource_targets_observed']
    new_by_seed = {r['seed']: r for r in attribution['branches']}
    roots = data['seed'][offset:]
    assert set(roots) == set(new_by_seed) and len(roots) == len(new_by_seed)
    applicable = np.array([new_by_seed[s]['entry_stage6B_resource_delta'] is not None for s in roots], dtype=bool)
    delta = np.array([new_by_seed[s]['entry_stage6B_resource_delta'] if mask else [np.nan] * 3
        for s, mask in zip(roots, applicable)], dtype=np.float32)
    assert [new_by_seed[s]['delta'] for s in roots] == data['delta'][offset:].tolist()
    delta = np.concatenate((old_delta, delta))
    mask = np.concatenate((old_mask, applicable))
    assert np.isfinite(delta[mask]).all() and np.isnan(delta[~mask]).all()
    train_mask = data['gradient_allowed'] & mask
    assert train_mask.sum() > 0
    p = json.loads((fit / 'protocol.json').read_text())
    assert not set(data['seed'][train_mask]) & set(p['selection_roots_never_gradient'] + p['fresh_validation_roots'])
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    dataset = out / 'measured_pairs_with_resources.npz'
    np.savez_compressed(dataset, **data, entry6B_resource_delta=delta, resource_targets_observed=mask,
        resource_gradient_allowed=train_mask)
    groups = {}
    for value in (-1, 0, 1):
        sample = delta[train_mask & (data['delta'] == value)]
        groups[str(value)] = {'rows': len(sample), 'mean_lives_bombs_deaths': sample.mean(0).tolist() if len(sample) else None,
            'life_gain': int((sample[:, 0] > 0).sum()), 'life_loss': int((sample[:, 0] < 0).sum())}
    save_json(out / 'verification.json', {'source_pairs_sha256': sha256(pairs_path), 'old_resource_pairs_sha256': sha256(old_path),
        'attribution_sha256': sha256(attribution_path), 'dataset_sha256': sha256(dataset), 'measure_order': ['lives', 'Bomb', 'deaths'],
        'measured_pairs': int(len(mask)), 'paired_resource_observations': int(mask.sum()),
        'resource_gradient_rows': int(train_mask.sum()), 'resource_gradient_worlds': len(set(data['seed'][train_mask])),
        'gradient_groups_by_full_ending_delta': groups, 'source_full_ending_labels_preserved': True,
        'selection_and_validation_excluded_from_gradients': True, 'new_gradient_updates': 0})
    print('verified resource gradient rows', int(train_mask.sum()), 'worlds', len(set(data['seed'][train_mask])), groups, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--branches', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.fit, args.branches, args.out)
