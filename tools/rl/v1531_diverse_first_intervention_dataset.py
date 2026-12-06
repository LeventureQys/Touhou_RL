"""Actual first-gate training contrasts, keeping selection/dev/holdout out of gradients."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    protocol = json.loads(Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json').read_text())
    grad = set(protocol['new_gradient_allowed_roots'])
    selection = set(protocol['new_selection_roots_never_gradient'])
    save_json(args.out / 'plan.json', {'source': str(args.source), 'gradient_roots': sorted(grad),
        'selection_roots_still_never_gradient': sorted(selection),
        'samples': 'only actual single intervention trigger in a completed audited natural campaign',
        'labels': 'measured treatment fullNormal minus audited same-prefix Phi fullNormal',
        'no_development_or_holdout_labels_loaded': True, 'new_gradient_updates': 0})
    deadline = time.monotonic() + 1800
    while not (args.source / 'verification.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError((args.source / 'execution_failure.json').read_text())
        if time.monotonic() > deadline:
            raise TimeoutError('actual natural training-side cases must complete audit')
        time.sleep(5)
    proof = json.loads((args.source / 'verification.json').read_text())
    assert proof['purpose'] == 'training_diagnostic' and proof['actual_cold_games'] == 24
    assert proof['all_actual_controls_audited'] and proof['one_complete_cold_native576_replay']
    assert {a['seed'] for a in proof['audits']} == grad | selection
    points, features, no_intervention = [], [], []
    for check in proof['audits']:
        assert check['actual_actions_memory_rewards_checked'] and check['all_other_stages_and6B_frozen_Phi']
        source = Path(check['source'])
        row = json.loads((source / 'episode.json').read_text())
        assert sha256(source / 'episode.json') == check['episode_sha256']
        assert sha256(source / 'trajectory.npz') == row['trajectory_sha256']
        if not row['actual_interventions']:
            no_intervention.append(row['seed'])
            continue
        with np.load(source / 'trajectory.npz', allow_pickle=False) as z:
            trigger = np.flatnonzero(z['trigger'])
            assert len(trigger) == 1
            index = int(trigger[0])
            vector = z['features'][index].copy()
            frame = int(z['frame'][index]) - 2
        original = Path(f'.tmp_v1414_phi_training_cohort_20261201/natural/campaign-{row["seed"]}')
        baseline = json.loads((original / 'episode.json').read_text())
        assert sha256(original / 'trajectory.npz') == baseline['trajectory_sha256']
        with np.load(original / 'trajectory.npz', allow_pickle=False) as z:
            assert np.array_equal(vector, z['features'][index])
        features.append(vector)
        points.append({'seed': row['seed'], 'source': str(source), 'source_episode_sha256': check['episode_sha256'],
            'baseline_source': str(original), 'baseline_episode_sha256': sha256(original / 'episode.json'),
            'trigger_index': index, 'trigger_frame': frame, 'actual_fullNormal': row['normal_cleared'],
            'baseline_fullNormal': baseline['normal_cleared'],
            'delta': int(row['normal_cleared']) - int(baseline['normal_cleared']),
            'gradient_allowed': row['seed'] in grad, 'first_physical_divergence': check['first_physical_divergence'],
            'same_natural_input_prefix': True, 'one_West8_then_same_frozenPhi': True})
    np.savez_compressed(args.out / 'actual_trigger_pairs.npz',
        features=np.stack(features) if features else np.empty((0, 576), np.float32),
        delta=np.array([p['delta'] for p in points], np.int64), seed=np.array([p['seed'] for p in points]),
        gradient_allowed=np.array([p['gradient_allowed'] for p in points], bool))
    save_json(args.out / 'manifest.json', {'source': str(args.source), 'source_verification_sha256': sha256(args.source / 'verification.json'),
        'points': points, 'no_intervention_roots_no_sample_fabricated': no_intervention,
        'actual_cases': 24, 'actual_trigger_points': len(points),
        'gradient_points': sum(p['gradient_allowed'] for p in points),
        'selection_points_no_gradient': sum(not p['gradient_allowed'] for p in points),
        'delta_counts': {str(k): sum(p['delta'] == k for p in points) for k in (-1, 0, 1)},
        'npz_sha256': sha256(args.out / 'actual_trigger_pairs.npz'),
        'all_positive_neutral_harm_kept': True, 'no_development_or_holdout_label_used': True,
        'new_gradient_updates': 0, 'new_final_allocation': False, 'goal_complete': False})
    print('actual current-policy trigger contrasts saved', len(points), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
