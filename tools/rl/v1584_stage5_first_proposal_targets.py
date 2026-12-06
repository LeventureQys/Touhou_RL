"""Add independently audited first-proposal outcomes to the terminal-return data."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import BINARY, REFERENCE
from tools.rl.v1575_stage5_terminal_policy_fit import ARMS
from touhou_rl.training_arena.logic import sha256


def read(path):
    return json.loads(path.read_text())


def append_measured(fit, branch, out):
    plan, trained = (read(fit / name) for name in ('plan.json', 'verification.json'))
    archive = fit / 'measured_terminal_returns.npz'
    assert sha256(archive) == plan['dataset_sha256'] and sha256(fit / 'plan.json') == trained['plan_sha256']
    assert tuple(plan['action_order']) == ARMS and plan['Phi_sha256'] == sha256(REFERENCE)
    protocol, proof = (read(branch / name) for name in ('plan.json', 'verification.json'))
    assert protocol['candidate_sha256'] == trained['checkpoint_sha256'] == sha256(fit / 'policy.ts')
    assert protocol['Phi_sha256'] == plan['Phi_sha256'] and protocol['binary_sha256'] == sha256(BINARY)
    assert all(sha256(path) == digest for path, digest in protocol['source_sha256'].items())
    assert proof['training_only'] and proof['actual_suffixes'] == len(proof['audits']) == 24
    with np.load(archive, allow_pickle=False) as data:
        vectors, labels, roots = list(data['features']), list(data['delta']), data['seed'].tolist()
        assert np.array_equal(data['measured_mask'], np.isfinite(data['delta']))
    assert roots == plan['training_origin_seeds'] and len(vectors) == trained['observed_Phi_anchors']
    old_origins = plan['new_origins']
    first_new = len(roots) - len(old_origins)
    places = {(row['seed'], row['frame']): i for i, row in enumerate(old_origins, first_new)}
    assert len(places) == len(old_origins)
    prior_count = int(np.isfinite(labels).sum())
    assert prior_count == trained['observed_actions']
    sources, overlap = [], 0
    for case in protocol['cases']:
        seed = case['seed']
        assert 37400 <= seed < 37432 and seed not in plan['heldout_roots']
        proposal = case['first_proposal']
        frame, index = proposal['frame'], proposal['source_index']
        paired = [r for r in proof['audits'] if r['seed'] == seed]
        assert len(paired) == 2 and any(r['arm'] == proposal['arm'] for r in paired)
        vector, measured = None, {}
        for r in paired:
            assert r['all_NN_actions_masks_memory_rewards_equal'] and r['original_clear'] == case['normal_cleared']
            file = Path(r['source']) / 'episode.json'
            assert sha256(file) == r['episode_sha256'] and r['origin_state']['frame'] == frame
            ep = read(file)
            assert ep['source_index'] == index and ep['source_record_sha256'] == case['record_sha256']
            assert ep['source_trajectory_sha256'] == case['trajectory_sha256'] and ep['normal_cleared'] == r['normal_cleared']
            assert ep['origin_state'] == r['origin_state'] and ep['origin_native'] == r['origin_native']
            if r['arm'] == proposal['arm']:
                assert ep['forced_action'] == proposal['action'] and r['native_full576_replayed']
            elif r['original_clear'] != r['normal_cleared']:
                assert r['native_full576_replayed']
            trajectory = file.with_name('trajectory.npz')
            assert sha256(trajectory) == ep['trajectory_sha256']
            with np.load(trajectory, allow_pickle=False) as data:
                obs = data['features'][0].copy()
                assert np.all(data['action'][:4] == ep['forced_action'])
            assert vector is None or np.array_equal(vector, obs)
            vector = obs
            measured[r['arm']] = (int(r['normal_cleared']) - int(r['original_clear']), r['episode_sha256'])
        assert vector is not None and len(measured) == 2
        if (seed, frame) in places:
            j = places[seed, frame]
            assert np.array_equal(vector, vectors[j])
        else:
            j = len(vectors)
            places[seed, frame] = j
            vectors.append(vector)
            labels.append(np.full(len(ARMS)-1, np.nan, np.float32))
            roots.append(seed)
        for arm, (delta, _) in measured.items():
            i = ARMS.index(arm) - 1
            if np.isfinite(labels[j][i]):
                assert delta == labels[j][i]
                overlap += 1
            labels[j][i] = delta
        sources.append({'seed': seed, 'first_proposal': proposal, 'row': j, 'verified_arms': measured})
    heldout = set(plan['heldout_roots']) | set(plan['selection_roots_never_gradient'])
    assert set(roots).isdisjoint(heldout)
    target = np.stack(labels)
    observed = np.isfinite(target)
    assert int(observed.sum()) == prior_count + proof['actual_suffixes'] - overlap
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    merged = out / 'measured_terminal_returns.npz'
    np.savez_compressed(merged, features=np.stack(vectors), delta=target, measured_mask=observed, seed=np.array(roots))
    result = {'origins': len(target), 'unique_roots': len(set(roots)), 'known_actions': int(observed.sum()),
        'unknown_actions': int((~observed).sum()), 'overlap_known_arms': overlap, 'added_measured_actions': int(observed.sum()) - prior_count,
        'training_only': True, 'new_gradient_updates': 0, 'action_order': ARMS, 'heldout_roots': sorted(heldout),
        'added_proposals': sources, 'source_dataset_sha256': sha256(archive), 'data_sha256': sha256(merged),
        'first_proposal_proof_sha256': sha256(branch / 'verification.json')}
    save_json(out / 'verification.json', result)
    print('first-proposal actions merged', {k: v for k, v in result.items() if k not in ('added_proposals', 'heldout_roots')})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'branch', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    append_measured(args.fit, args.branch, args.out)
