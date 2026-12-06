"""Verify paired native trajectories agree until the first changed physical input."""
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


def main(args):
    control = Path('.tmp_v1464_soft_actor_longrun_20261201/round-02/sampling')
    variant = args.pilot / 'sampling'
    old, new = [json.loads((p / 'results.json').read_text()) for p in (control, variant)]
    proof = json.loads((args.pilot / 'sample-audit/verification.json').read_text())
    assert len(proof['episodes']) == len(old['episodes']) == len(new['episodes']) == 8
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    checked = []
    for a, b in zip(old['episodes'], new['episodes']):
        assert a['seed'] == b['seed'] and 37000 <= a['seed'] < 37112
        assert a['checkpoint_sha256'] == b['checkpoint_sha256'] == proof['checkpoint_sha256']
        assert a['reset_state'] == b['reset_state'] and a['reset_hash'] == b['reset_hash']
        assert a['sampling_rng_seed'] == b['sampling_rng_seed']
        assert a['sampling_temperature'] == .2 and b['sampling_temperature'] == .25
        pair = []
        for base, row in ((control, a), (variant, b)):
            folder = base / f"campaign-{row['seed']}"
            assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
            with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
                pair.append({k: data[k].copy() for k in ('features', 'action', 'frame', 'mask', 'option', 'option_decision')})
        x, y = pair; n = min(len(x['action']), len(y['action']))
        difference = np.flatnonzero(x['action'][:n] != y['action'][:n])
        first = int(difference[0]) if len(difference) else n
        assert np.array_equal(x['features'][:min(first + 1, n)], y['features'][:min(first + 1, n)])
        assert np.array_equal(x['frame'][:n], y['frame'][:n])
        assert np.array_equal(x['mask'][:first], y['mask'][:first])
        if first == n:
            assert len(x['action']) == len(y['action']) and a['final_state'] == b['final_state']
            assert a['final_native_status'] == b['final_native_status']
        checked.append({'seed': a['seed'], 'first_changed_physical_control_row': first if first < n else None,
            'all_current576_equal_through_first_changed_input': True, 'equal_physical_prefix_controls': first,
            'control_return': int(a['normal_cleared']), 'exploration_return': int(b['normal_cleared']),
            'source_trajectory_sha256': a['trajectory_sha256'], 'variant_trajectory_sha256': b['trajectory_sha256'],
            'control_interventions': int(((x['option'] > 0) & x['option_decision'].astype(bool)).sum()),
            'exploration_interventions': int(((y['option'] > 0) & y['option_decision'].astype(bool)).sum())})
    save_json(args.out / 'verification.json', {'paired_actual_fit_games': 8, 'cases': checked,
        'new_native_games': 0, 'gradient_updates': 0, 'scope': 'exact paired current-state equality until each first changed actual input; not a frozen-policy score',
        'goal_complete': False})
    print('paired temperature prefixes checked', json.dumps(checked), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
