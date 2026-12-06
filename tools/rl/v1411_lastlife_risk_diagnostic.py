"""Diagnose frozen risk probabilities using training roots and actual Phi futures."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def scope(x):
    return (x[:, 167] > .5) & (x[:, 2] <= 0) & (x[:, 3] == 0) & ((x[:, 8] > .5) | (x[:, 11] > .5))


def stats(heads, truth=None):
    p = 1. / (1. + np.exp(-np.clip(heads[..., 2], -80, 80)))
    gain = p.max(-1) - p[:, 0]
    result = {'states': len(p), 'Phi_p96_quantiles': np.quantile(p[:, 0], [0, .1, .5, .9, 1]).tolist(),
        'gain_quantiles': np.quantile(gain, [0, .1, .5, .9, 1]).tolist(),
        'Phi_below_half': int((p[:, 0] < .5).sum()), 'gain_over_point1': int((gain > .1).sum()),
        'both_conditions': int(((p[:, 0] < .5) & (gain > .1)).sum())}
    if truth is not None:
        fail = truth == 0
        result.update(actual_Phi_unsafe96=int(fail.sum()), actual_Phi_safe96=int((truth == 1).sum()),
            actual_unsafe_Phi_p96_quantiles=np.quantile(p[fail, 0], [0, .1, .5, .9, 1]).tolist() if fail.any() else [],
            actual_unsafe_both_conditions=int((fail & (p[:, 0] < .5) & (gain > .1)).sum()),
            actual_safe_both_conditions=int(((truth == 1) & (p[:, 0] < .5) & (gain > .1)).sum()))
    return result


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    predictor_path = Path('.tmp_v1347_temporal_option_training_20261201/policy.ts')
    model = torch.jit.load(str(predictor_path)).eval()
    source = Path('.tmp_v1395_phi_training_reference_20261201')
    reports, all_x, all_prior, all_heads, all_truth, all_roots, all_indices = [], [], [], [], [], [], []
    with torch.inference_mode():
        for seed in range(36740, 36756):
            folder = source / f'campaign-{seed}'
            row = json.loads((folder / 'episode.json').read_text())
            assert row['natural_start'] and row['mode'] == 'student' and row['warm_prefix'] is None
            assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
                x, actions, native_deaths = data['features'].copy(), data['action'].copy(), data['native_deaths_delta'].copy()
            indices = np.flatnonzero(scope(x))
            if not len(indices):
                reports.append({'seed': seed, 'states': 0})
                continue
            xx = x[indices]
            pp = canonical_prior(model.reference, xx)
            assert np.array_equal(pp.argmax(-1), actions[indices])
            # Single-query layout exactly matches deployment. This diagnostic
            # never changes a threshold or fits any of these futures.
            heads = np.stack([model.predict_heads(torch.from_numpy(a), torch.from_numpy(b))[0].numpy() for a, b in zip(xx, pp)])
            dying_after = np.r_[x[1:, 10] > .5, row['final_state']['player_state'] == 2]
            bombs_after = np.r_[x[1:, 3] * 8, row['final_state']['bombs_remaining']]
            fatal = ((((x[:, 8] > .5) | (x[:, 11] > .5)) & dying_after & (bombs_after == 0)) | (native_deaths > 0))
            truth = np.full(len(indices), -1, np.int8)
            for j, at in enumerate(indices):
                end = min(len(x), int(at) + 48)
                if fatal[at:end].any():
                    truth[j] = 0
                elif end == at + 48 or row['normal_cleared']:
                    truth[j] = 1
            reports.append({'seed': seed, 'split': 'fit' if seed < 36752 else 'heldout_training_roots',
                'episode_sha256': sha256(folder / 'episode.json'), **stats(heads, truth)})
            all_x.append(xx); all_prior.append(pp); all_heads.append(heads); all_truth.append(truth)
            all_roots.append(np.full(len(indices), seed)); all_indices.append(indices)
    x, pp, h, y, seeds, indices = [np.concatenate(a) for a in (all_x, all_prior, all_heads, all_truth, all_roots, all_indices)]
    np.savez_compressed(args.out / 'predictions.npz', features=x, prior=pp, heads=h, actual_Phi_safe96=y, roots=seeds, source_indices=indices)
    old = Path('.tmp_v1342_counterfactual_dataset_20261201')
    meta = json.loads((old / 'manifest.json').read_text())
    assert sha256(old / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(old / 'counterfactuals.npz', allow_pickle=False) as d:
        ox, op, scores = d['features'].copy(), d['frozen_reference_logits'].copy(), d['native_scores'].copy()
    os = np.array([q['seed'] for q in meta['queries']])
    selected = np.flatnonzero(scope(ox))
    with torch.inference_mode():
        oh = np.stack([model.predict_heads(torch.from_numpy(ox[i]), torch.from_numpy(op[i]))[0].numpy() for i in selected]) if len(selected) else None
    old_reports = []
    if oh is not None:
        for label, keep in [('fit', os[selected] < 36668), ('heldout_training_roots', os[selected] >= 36668)]:
            if keep.any():
                target = ((scores[selected, 0, 1] == 0) & (scores[selected, 0, 2] == 0)).astype(np.int8)
                old_reports.append({'split': label, **stats(oh[keep], target[keep])})
    result = {'predictor_sha256': sha256(predictor_path), 'natural_sources': reports,
        'natural_fit': stats(h[seeds < 36752], y[seeds < 36752]),
        'natural_heldout_training': stats(h[seeds >= 36752], y[seeds >= 36752]) if (seeds >= 36752).any() else None,
        'old_counterfactual_lastlife_states': len(selected), 'old_counterfactual_splits': old_reports,
        'predictions_sha256': sha256(args.out / 'predictions.npz'), 'actual_new_gradient_updates': 0,
        'internal16_development_final_used': False, 'goal_complete': False}
    save_json(args.out / 'verification.json', result)
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
