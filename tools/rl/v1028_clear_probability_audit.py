"""Check a real native clear-probability update and its immutable on-policy data."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v1025_clear_probability_policy import ClearProbabilityPolicy
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / 'runner_source.py')
    plan = json.loads((args.source / 'plan.json').read_text())
    update = json.loads((args.source / 'update.json').read_text())
    assert plan['reward_objective'] == update['update']['reward_objective'] == 'full_clear_probability'
    assert plan['gamma'] == plan['gae_lambda'] == 1.
    assert plan['terminal_reward'] == {'native_full_normal_clear': 1., 'otherwise': 0.}
    snapshot = torch.load(args.source / 'optimizer.pt', map_location='cpu', weights_only=True)
    assert snapshot['plan_sha256'] == sha256(args.source / 'plan.json')
    parent = Path(plan['parent'])
    assert sha256(parent / 'policy.ts') == plan['parent_checkpoint_sha256']
    assert sha256(parent / 'optimizer.pt') == plan['parent_optimizer_sha256']
    old = torch.load(parent / 'optimizer.pt', map_location='cpu', weights_only=True)
    initial = torch.jit.load(str(args.source / 'initial.ts')).eval()
    checkpoint = args.source / 'policy.ts'
    assert sha256(checkpoint) == update['checkpoint_sha256']
    model = torch.jit.load(str(checkpoint)).eval()
    assert model.probability_value and initial.probability_value
    assert all(torch.equal(model.state_dict()[key], value) for key, value in snapshot['model'].items())
    changed = []
    for key, value in old['model'].items():
        if key.startswith('base.'):
            assert torch.equal(value, snapshot['model'][key])
        if key.startswith(('context.', 'adjustment.')):
            assert torch.equal(value, initial.state_dict()[key])
            if not torch.equal(value, snapshot['model'][key]):
                changed.append(key)
    assert changed
    steps = []
    for group in snapshot['optimizer']['param_groups']:
        steps.append(sorted({int(snapshot['optimizer']['state'][index]['step']) for index in group['params']
                             if index in snapshot['optimizer']['state']}))
    assert steps[0] == [8925] and steps[1] == [5943], steps
    torch.set_num_threads(1)
    observations = 0
    probabilities = []
    episodes = []
    for item in plan['data']:
        folder = Path(item['folder'])
        row = json.loads((folder / 'episode.json').read_text())
        assert row['checkpoint_sha256'] == plan['parent_checkpoint_sha256']
        assert sha256(folder / 'trajectory.npz') == item['trajectory_sha256'] == row['trajectory_sha256']
        assert row['end'] != 'frame_cap' and row['warm_prefix'] is None and row['bootstrap'] == 0.
        assert row['mode'] == 'sample' and row['sample_from_stage'] == 3 and row['sampling_temperature'] == .1
        assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        assert all(all(cfg[key] == 0 for key in ('musicMode', 'playSounds', 'musicVolume', 'sfxVolume')) for cfg in row['audio'])
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            features = data['features'].copy()
        observations += len(features)
        # Actual states from every completed trajectory, including its last decision.
        selected = features[np.unique(np.r_[np.arange(0, len(features), 32), len(features) - 1])]
        with torch.no_grad():
            x = torch.from_numpy(selected).float()
            initial_values = initial.estimate_value(x)
            assert torch.all(initial_values == .5)
            values = model.estimate_value(x)
            assert torch.isfinite(values).all() and torch.all((values >= 0) & (values <= 1))
            probabilities.extend(values.tolist())
        episodes.append({'seed': row['seed'], 'normal_cleared': row['normal_cleared'],
                         'terminal_target': int(row['normal_cleared']), 'decisions': len(features),
                         'record_sha256': sha256(folder / 'episode.json'), 'source': str(folder)})
    assert observations == plan['initial_actor_exact_on_actual_rows'] == update['update']['native_decisions']
    result = {'checkpoint_sha256': sha256(checkpoint), 'plan_sha256': sha256(args.source / 'plan.json'),
              'actual_source_decisions': observations, 'completed_episodes': episodes,
              'successful_training_episodes': sum(r['normal_cleared'] for r in episodes),
              'optimizer_actor_steps': steps[0], 'optimizer_critic_steps': steps[1],
              'changed_actor_tensors': changed, 'frozen_base_equal': True, 'export_equals_optimizer': True,
              'probability_states_checked': len(probabilities), 'probability_min': min(probabilities),
              'probability_max': max(probabilities),
              'scope': 'real update and terminal targets; sampled bounded value audit; does not establish policy improvement or final success'}
    save_json(args.out / 'verification.json', result)
    print('clear probability update verified', observations, 'decisions', len(probabilities), 'values', steps, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
