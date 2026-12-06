"""Test whether actual positive contexts conflict with preserving audited gradient-side Phi wins."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    torch.set_num_threads(1)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    protocol = json.loads(Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json').read_text())
    grad_roots = sorted(protocol['old_gradient_roots'] + protocol['new_gradient_allowed_roots'])
    models = {v: torch.jit.load(f'.tmp_v1530_diverse_refinement_protocol_20261202/{v}/policy.ts').eval()
        for v in ('masked128', 'phase128')}
    dataset = Path('.tmp_v1532_diverse_measured_pairs_20261202')
    with np.load(dataset / 'measured_pairs.npz', allow_pickle=False) as z:
        points = torch.from_numpy(z['features'].copy())
        positive = np.flatnonzero(z['gradient_allowed'] & (z['delta'] == 1))
        point_seeds = z['seed'].copy()
    point_tables, stats = {}, {}
    with torch.inference_mode():
        for mode, model in models.items():
            actual_priors = torch.stack([model.reference(x[:522])[0] for x in points])
            x = model.normalized(points, actual_priors).numpy()
            table = {}
            for i in positive:
                table.setdefault(x[i].tobytes(), []).append(int(i))
            point_tables[mode] = table
            stats[mode] = {'eligible_winning_states': 0, 'potential_trigger_states': 0,
                'winning_worlds_with_potential_trigger': [], 'positive_collisions': {str(int(i)): [] for i in positive}}
    supported, supported_seeds, supported_indices, sources = [], [], [], []
    for seed in grad_roots:
        source = Path(f'.tmp_v1414_phi_training_cohort_20261201/natural/campaign-{seed}')
        row = json.loads((source / 'episode.json').read_text())
        if not row['normal_cleared']:
            continue
        assert row['final_native_status']['cleared'] == 1 and row['final_native_status']['supervisor'] == 9
        audit_path = Path(f'.tmp_v1422_phi_cohort_audit_20261201/campaign-{seed}/verification.json')
        proof = json.loads(audit_path.read_text())
        assert proof['source_record_sha256'] == sha256(source / 'episode.json') and proof['all_actual72_inputs_equal']
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
            x = z['features'].copy()
            actions = z['action'].copy()
            assert not z['option'].any() and np.array_equal(actions, z['reference_action'])
        indices = np.flatnonzero((x[:, 164] > .5) & (x[:, 8] > .5))
        sources.append({'seed': seed, 'source': str(source), 'episode_sha256': sha256(source / 'episode.json'),
            'audited_Phi_win': True, 'eligible_states': len(indices)})
        first = {v: None for v in models}
        with torch.inference_mode():
            for begin in range(0, len(indices), 512):
                ix = indices[begin:begin + 512]
                features = torch.from_numpy(x[ix])
                # The context uses only the reference argmax; use the already
                # independently audited actual Phi action, not invented logits.
                argmax_only = torch.nn.functional.one_hot(torch.from_numpy(actions[ix]).long(), 72).float()
                if begin == 0:
                    prior = torch.stack([models['phase128'].reference(t[:522])[0] for t in features[:8]])
                    assert torch.equal(models['phase128'].context(features[:8], prior),
                        models['phase128'].context(features[:8], argmax_only[:8]))
                for mode, model in models.items():
                    normalized = model.normalized(features, argmax_only)
                    probabilities = model.head(normalized).softmax(-1)
                    distances = ((normalized[:, None] - model.centres) ** 2).mean(-1).amin(-1)
                    triggers = (probabilities[:, 2] >= .8) & (probabilities[:, 0] <= .05) & (distances <= .05)
                    stats[mode]['eligible_winning_states'] += len(ix)
                    stats[mode]['potential_trigger_states'] += int(triggers.sum())
                    if first[mode] is None and triggers.any():
                        first[mode] = int(ix[int(torch.nonzero(triggers)[0])])
                    for t, values in enumerate(normalized.numpy()):
                        matches = point_tables[mode].get(values.tobytes(), [])
                        for i in matches:
                            if seed not in stats[mode]['positive_collisions'][str(i)]:
                                stats[mode]['positive_collisions'][str(i)].append(seed)
                    if mode == 'phase128':
                        near = distances <= .0501
                        supported.append(normalized[near].numpy().copy())
                        supported_seeds.append(np.full(int(near.sum()), seed, np.int64))
                        supported_indices.append(ix[near.numpy()].copy())
        for mode in models:
            if first[mode] is not None:
                stats[mode]['winning_worlds_with_potential_trigger'].append({'seed': seed,
                    'first_potential_trigger_index': first[mode], 'frame': first[mode] * 2})
    phase = models['phase128']
    arrays = {'normalized_context': np.concatenate(supported), 'seed': np.concatenate(supported_seeds),
        'source_index': np.concatenate(supported_indices)}
    np.savez_compressed(args.out / 'phase_winning_support.npz', **arrays)
    save_json(args.out / 'verification.json', {'sources': sources, 'winning_gradient_worlds': len(sources),
        'models': stats, 'positive_points': [{'row': int(i), 'seed': int(point_seeds[i])} for i in positive],
        'phase_supported_retention_rows': len(arrays['seed']), 'phase_cache_sha256': sha256(args.out / 'phase_winning_support.npz'),
        'phase_source_checkpoint': '.tmp_v1530_diverse_refinement_protocol_20261202/phase128/policy.ts',
        'phase_source_checkpoint_sha256': sha256(Path('.tmp_v1530_diverse_refinement_protocol_20261202/phase128/policy.ts')),
        'mean': phase.mean.tolist(), 'scale': phase.scale.tolist(),
        'preference_only': 'retain actually winning Phi behavior; unqueried West8 outcomes are not labeled harmful or neutral',
        'potential_counts_are_not_actual_new_rollouts': True, 'selection_validation_dev_roots_not_used': True,
        'new_engine_rollouts': 0, 'new_gradient_updates': 0, 'new_final_allocation': False})
    print('winning-context feasibility', json.dumps({k: {'potential': v['potential_trigger_states'],
        'worlds': len(v['winning_worlds_with_potential_trigger']),
        'positive_points_with_identical_winning_context': sum(bool(x) for x in v['positive_collisions'].values())}
        for k, v in stats.items()}), 'supported phase rows', len(arrays['seed']), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
