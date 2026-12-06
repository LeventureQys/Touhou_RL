"""Seed-exact independent optimizer, native-data and export checks for both arms."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1346_temporal_option_policy import TemporalOptionPolicy
from tools.rl.v1373_telegraph_option_policy import TelegraphOptionPolicy
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1374_causal_option_training import INITIAL, OLD
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    deadline = time.monotonic() + 14400
    while not (args.source / 'manifest.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('actual paired training failed')
        if time.monotonic() > deadline:
            raise TimeoutError('actual paired optimizer and exports required')
        time.sleep(10)
    plan = json.loads((args.source / 'plan.json').read_text())
    assert set(plan['excluded_internal16']) == set(range(36676, 36692))
    assert not set(plan['fit_old_roots']) & set(plan['heldout_old_roots'])
    assert all(36740 <= seed < 38000 for seed in plan['new_fit_roots'])
    current = json.loads((args.current / 'manifest.json').read_text())
    assert sha256(args.current / 'manifest.json') == plan['new_manifest_sha256']
    assert sha256(args.current / 'counterfactuals.npz') == current['counterfactuals_sha256']
    for query in current['queries']:
        p = Path(query['verification'])
        assert sha256(p) == query['verification_sha256']
        record = json.loads(p.read_text())
        assert record['original576_equal'] and record['parent_hash_unchanged']
        assert [case['option'] for case in record['cases']] == list(range(37))
        assert len(record['independent_cases']) == 2 and all(case['all576_equal'] and case['native_final_equal'] for case in record['independent_cases'])
    with np.load(OLD / 'counterfactuals.npz', allow_pickle=False) as data:
        x, prior = data['features'].copy(), data['frozen_reference_logits'].copy()
    with np.load(args.current / 'counterfactuals.npz', allow_pickle=False) as data:
        nx = data['features'].copy()
    original = torch.jit.load(str(REFERENCE)).eval()
    inputs = np.concatenate((x, nx))
    priors = np.concatenate((prior, canonical_prior(original, nx)))
    results = {}
    for tag in ('geometry', 'telegraph'):
        folder = args.source / tag
        proof = json.loads((folder / 'verification.json').read_text())
        assert sha256(folder / 'policy.ts') == proof['checkpoint_sha256']
        selected_step = proof['selected_new_Adam_updates']
        selected_path = folder / f'selected-{selected_step}.pt'
        assert sha256(selected_path) == proof['selected_checkpoint_sha256']
        selected = torch.load(selected_path, weights_only=False, map_location='cpu')
        last = torch.load(folder / 'last.pt', weights_only=False, map_location='cpu')
        assert selected['actual_new_Adam_steps'] == selected_step
        assert last['actual_new_Adam_steps'] == proof['actual_new_Adam_updates'] == 6000
        assert {int(v['step']) for v in selected['optimizer']['state'].values()} == {selected_step}
        assert {int(v['step']) for v in last['optimizer']['state'].values()} == {6000}
        torch.manual_seed(1374)  # Reconstruct the same newly initialized phase branch.
        if tag == 'telegraph':
            eager = TelegraphOptionPolicy(REFERENCE, INITIAL).eval()
        else:
            eager = TemporalOptionPolicy(REFERENCE).eval()
            eager.load_state_dict(torch.jit.load(str(INITIAL)).state_dict())
        start = torch.jit.load(str(folder / 'initial.ts')).eval()
        assert all(torch.equal(v, start.state_dict()[k]) for k, v in eager.state_dict().items())
        if tag == 'telegraph':
            assert torch.equal(eager.context.fusion.weight[:, :64], torch.eye(64))
            assert not eager.context.fusion.weight[:, 64:].any() and not eager.context.fusion.bias.any()
        eager.load_state_dict(selected['model'])
        exported = torch.jit.load(str(folder / 'policy.ts')).eval()
        assert all(torch.equal(v, exported.state_dict()[k]) for k, v in eager.state_dict().items())
        reference_state = original.state_dict()
        assert all(torch.equal(v, selected['model']['reference.' + k]) and torch.equal(v, last['model']['reference.' + k]) for k, v in reference_state.items())
        scalar_count = 0
        with torch.inference_mode():
            for begin in range(0, len(inputs), 128):
                xx = torch.from_numpy(inputs[begin:begin + 128])
                pp = torch.from_numpy(priors[begin:begin + 128])
                assert torch.equal(eager.option_logits(xx, pp)[0], exported.option_logits(xx, pp)[0])
            for index in np.linspace(0, len(inputs) - 1, 128).astype(int):
                xx = torch.from_numpy(inputs[index])
                assert torch.equal(eager(xx)[0], exported(xx)[0])
                scalar_count += 1
        assert proof['heldout8_first8_BCE'] == min(row['heldout8_first8_BCE'] for row in proof['history'])
        result = {'checkpoint_sha256': proof['checkpoint_sha256'], 'tag': tag,
            'actual_new_Adam_updates': 6000, 'selected_new_Adam_updates': selected_step,
            'selected_all_Adam_counters_equal': True, 'last_all_Adam_counters_equal': True,
            'frozen_reference_equal': True, 'export_all_tensors_equal': True,
            'python_jit_actual_inputs_equal': len(inputs), 'scalar_actual_inputs_equal': scalar_count,
            'all_current_native_data_verifications_checked': len(current['queries']),
            'no_validation16_development_final_gradients': True,
            'goal_complete': False, 'scope': 'independent actual training and source native label audit; not a new fullNormal performance result'}
        (args.out / tag).mkdir()
        save_json(args.out / tag / 'verification.json', result)
        results[tag] = result
        print('paired causal training independently audited', tag, selected_step, len(inputs), flush=True)
    save_json(args.out / 'verification.json', {'arms': results, 'goal_complete': False})


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'current', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    main(p.parse_args())
