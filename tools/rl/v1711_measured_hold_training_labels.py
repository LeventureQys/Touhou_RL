"""Join eight-frame native hold outcomes to causal state inputs for the next fit."""

import argparse
from pathlib import Path
import shutil
import sys

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1636_early_terminal_credit_fit import read
from touhou_rl.training_arena.logic import sha256


def main(args):
    observed = read(args.duration/'verification.json')
    raw = read(args.examples/'verification.json')
    protected = set(read(args.fit/'plan.json')['protected_never_gradient'])
    label_path = args.examples/'local_actions.npz'
    assert observed['training_only'] and raw['training_only'] and sha256(label_path) == raw['data_sha256']
    assert raw['data_sha256'] == read(args.duration/'plan.json')['source_label_sha256']
    assert observed['actual_origins'] == 81 and observed['independent_native_replays'] == 21
    assert set(raw['seeds']).isdisjoint(protected)

    with np.load(label_path, allow_pickle=False) as inputs:
        data = {key: inputs[key] for key in ('features','seed','source_index','teacher_selected_action','native_first_fatal_step','physical_action')}
    lookup = {(int(s), int(i)): n for n,(s,i) in enumerate(zip(data['seed'], data['source_index']))}
    assert len(lookup) == len(data['seed'])
    rows = []
    for record in observed['rows']:
        seed, index = record['seed'], record['source_index']
        j = lookup[seed,index]
        path = args.duration/f'seed-{seed}'/f'index-{index}'/'native_paths.npz'
        assert sha256(path) == record['path_sha256'] and data['features'][j,3] == 0
        action = data['teacher_selected_action'][j]
        assert action >= 0 and action % 2 == 0
        slot = np.flatnonzero(data['physical_action'][j] == action)
        assert len(slot) == 1
        dynamic = record['defer_first_fatal_decision']
        fixed8 = record['hold8_first_fatal_decision']
        fixed32 = record['hold32_first_fatal_decision']
        assert dynamic == data['native_first_fatal_step'][j,0] and fixed32 == data['native_first_fatal_step'][j,slot[0]]
        with np.load(path, allow_pickle=False) as actual:
            assert np.array_equal(actual['features'], data['features'][j,:522])
            assert actual['hold8'][0] == actual['defer'][0] == action
        rows.append((j, dynamic, fixed8, fixed32))

    merged = np.asarray(rows, dtype=np.int64)
    positions = merged[:,0]
    assert len(set(positions)) == len(positions) == 81
    preference = np.sign((merged[:,2] >= 16).astype(np.int8) - (merged[:,1] >= 16).astype(np.int8))
    seeds = data['seed'][positions]
    assert set(seeds) == set(raw['seeds']) and set(seeds).isdisjoint(protected)
    assert int((preference > 0).sum()) == observed['hold8_short_rescues']
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out/Path(__file__).name)
    file = args.out/'hold_safety_targets.npz'
    np.savez_compressed(file, features=data['features'][positions], seed=seeds, source_index=data['source_index'][positions],
        fixed_option=1+2*(data['teacher_selected_action'][positions]//4), defer_fatal_decision=merged[:,1],
        hold8_fatal_decision=merged[:,2], hold32_fatal_decision=merged[:,3], preference32f=preference)
    save_json(args.out/'plan.json', {'training_only': True, 'source_sha256': sha256(__file__), 'raw_sha256': raw['data_sha256'],
              'duration_proof_sha256': sha256(args.duration/'verification.json'), 'fit_protection_sha256': sha256(args.fit/'plan.json'),
              'seeds': sorted(set(seeds.tolist())), 'features_scope': 'current state only',
              'label_scope': 'holding for 8 frames versus recalculating every step; outcome measured through first 32 frames'})
    result = {'training_only': True, 'gradient_updates': 0, 'actual_rows': len(seeds), 'positive_pairs': int((preference>0).sum()),
              'neutral_pairs': int((preference==0).sum()), 'negative_pairs': int((preference<0).sum()),
              'positive_pairs_by_seed': {str(seed):int(((seeds==seed)&(preference>0)).sum()) for seed in sorted(set(seeds.tolist()))},
              'data_sha256': sha256(file)}
    save_json(args.out/'verification.json', result)
    print('measured hold training labels', result, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('duration','examples','fit','out'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    main(args)
