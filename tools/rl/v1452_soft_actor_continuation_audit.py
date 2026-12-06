"""Audit cumulative Adam continuation and its reused fullEnding experience."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1447_soft_actor_ppo_audit import main as audit_ppo
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def same(a, b):
    if torch.is_tensor(a):
        return torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def main(args):
    previous = Path('.tmp_v1446_soft_actor_terminal_ppo_20261201')
    proof = json.loads((args.source / 'verification.json').read_text())
    assert proof['actual_actor_updates'] == proof['selected_actor_updates']
    assert proof['last_checkpoint_sha256'] == proof['selected_checkpoint_sha256']
    assert proof['starting_actor_updates'] == 832 and proof['new_full_campaigns'] == 0
    assert proof['actual_additional_actor_updates'] == proof['actual_actor_updates'] - 832 > 0
    original = torch.load(previous / 'last.pt', map_location='cpu', weights_only=False)
    starting = torch.load(args.source / 'selected-start.pt', map_location='cpu', weights_only=False)
    assert same(original, starting), 'weights and every Adam moment must continue exactly'
    meta = json.loads((args.source / 'manifest.json').read_text())
    assert sha256(previous / 'behavior.npz') == meta['source_behavior_sha256']
    with np.load(previous / 'behavior.npz', allow_pickle=False) as old, np.load(args.source / 'behavior.npz', allow_pickle=False) as data:
        assert all(np.array_equal(old[k], data[k]) for k in old.files)
        seeds, labels = data['seed'].copy(), data['Phi_reference_return'].copy()
    for reference in meta['reference_sources']:
        seed = reference['seed']
        assert 37000 <= seed < 37112
        folder = Path('.tmp_v1414_phi_training_cohort_20261201/natural') / f'campaign-{seed}'
        row = json.loads((folder / 'episode.json').read_text())
        sampled = json.loads((Path('.tmp_v1444_soft_actor_exploration_20261201') / f'campaign-{seed}' / 'episode.json').read_text())
        assert row['reset_hash'] == sampled['reset_hash'] and row['reset_state'] == sampled['reset_state']
        assert row['binary_sha256'] == sampled['binary_sha256'] and row['recipe'] == sampled['recipe']
        assert sha256(folder / 'episode.json') == reference['episode_sha256']
        assert np.all(labels[seeds == seed] == float(row['normal_cleared']))
    reused = args.source / 'behavior_audit'
    reused.mkdir(exist_ok=False)
    shutil.copyfile(previous / 'behavior_audit/verification.json', reused / 'verification.json')
    audit_ppo(args)
    save_json(args.out / 'continuation_verification.json', {'starting_all_weights_and_Adam_moments_equal': True,
        'source_behavior_sha256': meta['source_behavior_sha256'], 'same_original_RNG_and_physical_evidence_reused': True,
        'starting_actor_updates': 832, 'cumulative_actor_updates': proof['actual_actor_updates'],
        'additional_actor_updates': proof['actual_additional_actor_updates'], 'new_native_games': 0,
        'all_observed_Phi_return_baselines_equal': True, 'baseline_reset_recipe_binary_equal': True, 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'initial', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    main(p.parse_args())
