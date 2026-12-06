"""Validate fixed32/Phi64 plan semantics against every actual stored native branch."""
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
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    meta = json.loads((args.data / 'manifest.json').read_text())
    assert meta['option_outcomes'] == meta['rows'] * 37
    reference = torch.jit.load(str(REFERENCE)).eval()
    count = plans = zero_cancellations = 0
    for query in meta['queries']:
        path = Path(query['verification'])
        assert sha256(path) == query['verification_sha256']
        proof = json.loads(path.read_text())
        assert proof['parent_hash_unchanged'] and len(proof['independent_cases']) == 2
        assert all(r['all576_equal'] and r['native_final_equal'] for r in proof['independent_cases'])
        assert sha256(path.parent / 'trace.npz') == proof['trace_sha256']
        with np.load(path.parent / 'trace.npz', allow_pickle=False) as data:
            x, actions, lengths = [data[k].copy() for k in ('features', 'action', 'lengths')]
        for choice in range(37):
            xx = x[choice, :lengths[choice]]
            prior = canonical_prior(reference, xx).argmax(-1)
            early = ((xx[:, 164] > .5) | (xx[:, 165] > .5)) & (xx[:, 8] > .5)
            late = (xx[:, 167] > .5) & ((xx[:, 8] > .5) | (xx[:, 11] > .5))
            eligible = (xx[:, 3] == 0) & (early | late)
            macro, fixed = (48, 16) if choice else (1, 0)
            held = ((choice - 1) // 2) * 4 + (prior[0] // 2 % 2) * 2 + (choice - 1) % 2 if choice else -1
            for i in range(len(xx)):
                if not eligible[i] and fixed:
                    fixed, held = 0, -1; zero_cancellations += 1
                expected = int(held) if fixed else int(prior[i])
                assert expected == actions[choice, i], (query['seed'], choice, i)
                fixed = max(0, fixed - 1); macro = max(0, macro - 1)
                if choice:
                    assert macro == 48 - i - 1, 'nonzero plan does not reselect within its trained96f suffix'
                else:
                    # Teacher option0 is the observed Phi backup, forced at
                    # each2f step here; this is a decoder test, not NN choice.
                    macro = 1
            count += len(xx); plans += 1
    save_json(args.out / 'verification.json', {'dataset_manifest_sha256': sha256(args.data / 'manifest.json'),
        'reference_sha256': sha256(REFERENCE), 'actual_native_plans': plans, 'actual_native_controls': count,
        'constant_frames': 32, 'backup_frames': 64, 'nonzero_macro_frames': 96, 'baseline_frames': 2,
        'fixed_scope_exit_cancellations': zero_cancellations, 'all_actual_physical_inputs_equal': True,
        'two_existing_independent_ordinary_replays_per_query_checked': True,
        'actual_new_gradient_updates': 0, 'goal_complete': False,
        'scope': 'forced plans on all stored native37 traces; validates action semantics, not learned selection or fullNormal improvement'})
    print('actual native fixed32/Phi64 macro alignment', plans, count, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
