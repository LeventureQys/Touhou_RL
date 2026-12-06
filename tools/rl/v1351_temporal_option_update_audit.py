"""Reopen actual optimizer/export and score chosen options against raw probes."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1346_temporal_option_policy import TemporalOptionPolicy
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    proof = json.loads((args.source / 'verification.json').read_text())
    plan = json.loads((args.source / 'plan.json').read_text())
    assert proof['checkpoint_sha256'] == sha256(args.source / 'policy.ts')
    assert sha256(args.source / f"selected-{proof['selected_updates']}.pt") == proof['selected_checkpoint_sha256']
    selected = torch.load(args.source / f"selected-{proof['selected_updates']}.pt", weights_only=False, map_location='cpu')
    last = torch.load(args.source / 'last.pt', weights_only=False, map_location='cpu')
    assert selected['step'] == proof['selected_updates'] and last['step'] == proof['actual_updates'] == 6000
    assert {int(v['step']) for v in selected['optimizer']['state'].values()} == {selected['step']}
    assert {int(v['step']) for v in last['optimizer']['state'].values()} == {6000}
    torch.manual_seed(1347)
    eager = TemporalOptionPolicy(REFERENCE).eval()
    changed = sum(not torch.equal(value, selected['model'][key]) for key, value in eager.state_dict().items() if not key.startswith('reference.'))
    assert changed > 0
    eager.load_state_dict(selected['model'])
    exported = torch.jit.load(str(args.source / 'policy.ts')).eval()
    assert all(torch.equal(value, exported.state_dict()[key]) for key, value in eager.state_dict().items())
    reference = torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(value, selected['model']['reference.' + key]) and torch.equal(value, last['model']['reference.' + key]) for key, value in reference.items())
    dataset = Path('.tmp_v1342_counterfactual_dataset_20261201')
    meta = json.loads((dataset / 'manifest.json').read_text())
    assert sha256(dataset / 'manifest.json') == plan['dataset_manifest_sha256']
    assert sha256(dataset / 'counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(dataset / 'counterfactuals.npz', allow_pickle=False) as data:
        x, prior, scores = [data[key].copy() for key in ('features', 'frozen_reference_logits', 'native_scores')]
    choice, max_error, scalar_checked = [], 0., 0
    with torch.inference_mode():
        for begin in range(0, len(x), 128):
            xx = torch.from_numpy(x[begin:begin + 128])
            pp = torch.from_numpy(prior[begin:begin + 128])
            a = eager.option_logits(xx, pp)[0]
            b = exported.option_logits(xx, pp)[0]
            assert torch.equal(a, b)
            choice.extend(b.argmax(-1).tolist())
        for i in np.linspace(0, len(x) - 1, 128).astype(int):
            xx = torch.from_numpy(x[i])
            a = eager(xx)[0]
            b = exported(xx)[0]
            assert a.shape == b.shape == (37,) and torch.equal(a, b)
            scalar_checked += 1
    choice = np.array(choice)
    fatal = -scores[:, :, 3]
    safe = np.stack((fatal >= 4, fatal >= 16, (scores[:, :, 1] == 0) & (scores[:, :, 2] == 0)), -1)
    roots = np.array([q['seed'] for q in meta['queries']])
    statistics = {}
    for name, mask in [('fit40', roots < 36668), ('heldout8', roots >= 36668)]:
        indices = np.flatnonzero(mask)
        actual = safe[indices, choice[indices]]
        baseline = safe[indices, 0]
        statistics[name] = {'states': len(indices), 'chosen_safe_8_32_96': actual.sum(0).tolist(),
            'baseline_safe_8_32_96': baseline.sum(0).tolist(), 'any_option_safe_8_32_96': safe[indices].any(1).sum(0).tolist(),
            'improved8': int((actual[:, 0] & ~baseline[:, 0]).sum()), 'regressed8': int((~actual[:, 0] & baseline[:, 0]).sum()),
            'dynamicPhi_choices': int((choice[indices] == 0).sum())}
    minimum = min(row['heldout_BCE'] for row in proof['history'])
    assert minimum == selected['heldout_BCE'] == proof['heldout_BCE']
    assert not set(plan['fit_roots']) & set(plan['within_training_holdout_roots'])
    assert set(plan['excluded_internal_validation_roots']) == set(range(36676, 36692))
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.source / 'policy.ts'),
        'actual_last_Adam_updates': 6000, 'selected_Adam_updates': selected['step'], 'changed_nonreference_tensors': changed,
        'frozen_reference_equal': True, 'selected_export_all_tensors_equal': True, 'python_jit_actual_inputs': len(x),
        'scalar_input_shapes_checked': scalar_checked, 'python_jit_max_output_error': max_error,
        'raw_probe_selection_statistics': statistics,
        'scope': 'independent saved optimizer/export/frozen reference plus observed option prefix outcomes; held32/Phi96 auxiliary outcomes are not executed8f rollout performance or Normal acceptance',
        'goal_complete': False})
    print('option optimizer independent audit', json.dumps(statistics), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
