"""Export stage-five outcomes while preserving the measured-action masks."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

ARMS = ('north8', 'west8', 'hold8', 'bomb8')


def merge(fit, first, second, timing, out):
    train_plan = json.loads((fit / 'plan.json').read_text())
    train_proof = json.loads((fit / 'verification.json').read_text())
    assert train_proof['plan_sha256'] == sha256(fit / 'plan.json')
    protected = set(train_plan['selection_roots_never_gradient'] + train_plan['fresh_validation_roots'])
    protected.update(json.loads((timing / 'plan.json').read_text())['timing_only_holdout_roots'])
    motion_path = fit / 'measured_pairs.npz'
    assert train_proof['data_sha256'] == sha256(motion_path)
    with np.load(motion_path, allow_pickle=False) as z:
        assert z['seed'].tolist() == train_plan['gradient_roots']
        features = list(z['features'])
        delta = [list(row.astype(np.float32)) + [np.nan, np.nan] for row in z['delta']]
        seeds = z['seed'].tolist()
    assert len(seeds) == 40
    motion_origins = len(seeds)
    exact_pairs, panel_ids, bomb_cases = [], set(), set()
    for branch in (first, second):
        summary = json.loads((branch / 'verification.json').read_text())
        plan = json.loads((branch / 'plan.json').read_text())
        panel_ids.add(plan.get('pilot_panel', 0))
        assert summary['actual_branches'] == 16 and summary['observed_additional_bomb_spend'] == 8
        assert len(summary['effects']) == len(plan['cases']) == 8
        assert plan['candidate_proof_sha256'] == json.loads((first / 'plan.json').read_text())['candidate_proof_sha256']
        audited = {(r['seed'], r['arm']): r for r in summary['checks']}
        for case in plan['cases']:
            seed = case['seed']
            assert seed not in bomb_cases
            bomb_cases.add(seed)
            vectors, labels = [], []
            frozen_state = None
            for arm in ('hold8', 'bomb8'):
                record = audited[seed, arm]
                path = Path(record['source'])
                assert record['all_NN_actions_masks_memory_rewards_equal']
                assert record['episode_sha256'] == sha256(path / 'episode.json')
                ep = json.loads((path / 'episode.json').read_text())
                assert ep['source_index'] == case['source_index'] and ep['origin_frame'] == case['native_frame']
                assert ep['forced_action'] == case['arms'][arm] and ep['initial_forced_frames'] == 8
                assert ep['final_native_status']['practice'] == ep['final_native_status']['retries'] == 0
                assert sha256(path / 'trajectory.npz') == ep['trajectory_sha256']
                state = (ep['origin_state'], ep['origin_native'])
                assert frozen_state is None or frozen_state == state
                frozen_state = state
                with np.load(path / 'trajectory.npz', allow_pickle=False) as z:
                    vectors.append(z['features'][0].copy())
                labels.append(int(record['normal_cleared']) - int(case['Phi_clear']))
            assert np.array_equal(*vectors)
            assert vectors[0][165] > .5 and vectors[0][8] > .5 and vectors[0][3] > 0
            effect = next(e for e in summary['effects'] if e['seed'] == seed)
            assert effect['bomb_minus_hold'] == labels[1] - labels[0]
            features.append(vectors[0])
            delta.append([np.nan, np.nan, *labels])
            seeds.append(seed)
            exact_pairs.append({'seed': seed, 'source_index': case['source_index'], 'source': str(branch),
                'reference_action': case['reference_action'], 'matched_bomb_effect': effect['bomb_minus_hold'],
                'diff_vs_dynamic_phi': labels, 'proof_sha256': sha256(branch / 'verification.json')})
    assert panel_ids == {0, 1} and len(bomb_cases) == 16
    assert len(features) == len(delta) == len(seeds) == 56
    assert set(seeds).isdisjoint(protected) and all(37000 <= s < 37112 for s in seeds)
    y = np.asarray(delta, np.float32)
    tested = np.isfinite(y)
    assert np.all(tested.sum(1) == 2) and np.isin(y[tested], [-1, 0, 1]).all()
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    result_file = out / 'masked_action_targets.npz'
    np.savez_compressed(result_file, features=np.stack(features), clear_delta=y, measured_mask=tested, seed=np.array(seeds))
    totals = {name: {str(v): int(np.sum(y[:, pos] == v)) for v in (-1, 0, 1)} for pos, name in enumerate(ARMS)}
    proof = {'data_sha256': sha256(result_file), 'motion_proof_sha256': sha256(fit / 'verification.json'),
        'motion_origins': motion_origins, 'matched_bomb_origins': len(exact_pairs), 'unique_seed_roots': len(set(seeds)),
        'actual_measured_direction_or_switch_outcomes': int(tested.sum()), 'unknown_labels_kept_as_nan': int((~tested).sum()),
        'action_order': ARMS, 'excluded_all_heldout_roots': sorted(protected), 'counts': totals, 'bomb_pairs': exact_pairs,
        'new_training_updates': 0, 'no_unmeasured_outcome_filled': True, 'goal_complete': False}
    save_json(out / 'verification.json', proof)
    print('stage5 measured-action dataset', {k: v for k, v in proof.items() if k not in ('bomb_pairs', 'excluded_all_heldout_roots')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('fit', 'first', 'second', 'timing', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    merge(args.fit, args.first, args.second, args.timing, args.out)
