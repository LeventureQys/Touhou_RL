"""Independently verify Phi-aligned fullreturn values, true win anchors and all-zero teacher states."""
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
from tools.rl.v1389_full_return_option_policy import FullReturnOptionPolicy
from tools.rl.v1399_phi_fullreturn_training import BASIS
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    deadline = time.monotonic() + 14400
    while not (args.source / 'verification.json').exists():
        if (args.source / 'execution_failure.json').exists() or (args.source / 'unqualified_teacher_fit.json').exists() or (args.source / 'no_corrective_teacher_state.json').exists():
            raise RuntimeError('fullreturn source has no qualified saved candidate')
        if time.monotonic() > deadline:
            raise TimeoutError('actual fullreturn optimizer/export required')
        time.sleep(10)
    proof = json.loads((args.source / 'verification.json').read_text())
    plan = json.loads((args.source / 'plan.json').read_text())
    meta = json.loads((args.data / 'manifest.json').read_text())
    assert sha256(args.data / 'manifest.json') == plan['dataset_manifest_sha256']
    assert sha256(args.source / 'policy.ts') == proof['checkpoint_sha256']
    selected_step = proof['selected_new_Adam_updates']
    selected_path = args.source / f'selected-{selected_step}.pt'
    assert sha256(selected_path) == proof['selected_checkpoint_sha256']
    assert sha256(args.source / 'last.pt') == proof['last_checkpoint_sha256']
    selected = torch.load(selected_path, map_location='cpu', weights_only=False)
    last = torch.load(args.source / 'last.pt', map_location='cpu', weights_only=False)
    assert selected['actual_new_Adam_updates'] == selected_step
    assert last['actual_new_Adam_updates'] == proof['actual_new_Adam_updates'] == 4000
    assert {int(v['step']) for v in selected['optimizer']['state'].values()} == {selected_step}
    assert {int(v['step']) for v in last['optimizer']['state'].values()} == {4000}
    assert sha256(args.data / 'montecarlo.npz') == meta['montecarlo_sha256']
    assert sha256(args.data / 'fullending_counterfactuals.npz') == meta['counterfactuals_sha256']
    with np.load(args.data / 'montecarlo.npz', allow_pickle=False) as d:
        x, seed = d['features'].copy(), d['seed'].copy()
    with np.load(args.data / 'fullending_counterfactuals.npz', allow_pickle=False) as d:
        tx, ty = d['features'].copy(), d['normal_return'].copy()
    rescuable = ty.any(axis=1)
    assert rescuable.any()
    assert all(36400 <= root < 38000 for root in set(seed)) and not set(seed) & set(range(36676, 36692))
    assert set(plan['heldout_roots']) == set(range(36752, 36756))
    assert not set(plan['fit_roots']) & set(plan['heldout_roots'])
    acceptable = [r for r in proof['history'] if r['teacher_conditional_winning_choices'] == r['rescuable_teacher_states']]
    assert proof['heldout_root_BCE'] == min(r['heldout_root_BCE'] for r in acceptable)
    with np.load(args.data / 'montecarlo.npz', allow_pickle=False) as raw:
        groups, actions, actual_returns = raw['group'].copy(), raw['option'].copy(), raw['normal_return'].copy()
    anchor_rows = 0
    for record in meta['sources']:
        if record.get('kind') != 'actual_Phi_complete_win_option0':
            continue
        source = Path(record['source'])
        row = json.loads((source / 'episode.json').read_text())
        assert sha256(source / 'episode.json') == record['episode_sha256']
        assert row['normal_cleared'] and row['checkpoint_sha256'] == sha256(REFERENCE)
        assert sha256(Path(record['cache'])) == record['cache_sha256']
        with np.load(record['cache'], allow_pickle=False) as cached:
            expected = cached['features'][record['selected_cache_rows']]
        mask = groups == record['group']
        assert np.array_equal(x[mask], expected) and np.all(actions[mask] == 0) and np.all(actual_returns[mask] == 1)
        anchor_rows += int(mask.sum())
    assert anchor_rows == meta['known_Phi_fullwin_anchor_rows']
    torch.set_num_threads(1)
    torch.manual_seed(1390)
    prior_path = Path(plan['prior_checkpoint'])
    assert sha256(prior_path) == plan['prior_checkpoint_sha256']
    assert sha256(BASIS) == plan['basis_sha256']
    eager = FullReturnOptionPolicy(REFERENCE, BASIS, prior_path, margin=.1).eval()
    initial = torch.jit.load(str(args.source / 'initial.ts')).eval()
    assert all(torch.equal(v, initial.state_dict()[k]) for k, v in eager.state_dict().items())
    frozen_names = [k for k in eager.state_dict() if k.startswith(('reference.', 'prior_policy.'))]
    assert all(torch.equal(eager.state_dict()[k], selected['model'][k]) and torch.equal(eager.state_dict()[k], last['model'][k]) for k in frozen_names)
    eager.load_state_dict(selected['model'])
    exported = torch.jit.load(str(args.source / 'policy.ts')).eval()
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in eager.state_dict().items())
    values = np.concatenate((x, tx))
    priors = canonical_prior(eager.reference, values)
    with torch.inference_mode():
        for begin in range(0, len(values), 256):
            xx, pp = torch.from_numpy(values[begin:begin + 256]), torch.from_numpy(priors[begin:begin + 256])
            assert torch.equal(eager.option_logits(xx, pp)[0], exported.option_logits(xx, pp)[0])
        for index in np.linspace(0, len(values) - 1, 128).astype(int):
            assert torch.equal(eager(torch.from_numpy(values[index]))[0], exported(torch.from_numpy(values[index]))[0])
        choices = exported(torch.from_numpy(tx))[0].argmax(-1).numpy()
        assert np.all(ty[np.arange(len(tx)), choices][rescuable] == 1.)
    (args.out / 'initial').mkdir()
    save_json(args.out / 'initial/verification.json', {'checkpoint_sha256': sha256(args.source / 'initial.ts'),
        'actual_new_Adam_updates': 0, 'prior_and_reference_equal': True, 'prior_kind': 'originalPhi-only option0',
        'scope': 'explicit Phi-before6B plus frozen prior-in6B initial scope control; not an updated policy score', 'goal_complete': False})
    (args.out / 'trained').mkdir()
    result = {'checkpoint_sha256': proof['checkpoint_sha256'], 'actual_new_Adam_updates': 4000, 'selected_new_Adam_updates': selected_step,
        'all_Adam_counters_equal': True, 'frozen_reference_and_prior_equal': True, 'export_all_tensors_equal': True,
        'python_jit_actual_inputs_equal': len(values), 'scalar_actual_inputs_equal': 128,
        'actual_teacher_conditional_winning_options': choices.tolist(), 'rescuable_teacher_states': int(rescuable.sum()), 'all_tested_teacher_states': len(tx),
        'no_internal16_development_final_gradients': True, 'goal_complete': False,
        'scope': 'real fullending MonteCarlo/Q labels and actual optimizer/export; selected teacher options have winning frozen-prior continuations, new closed-loop fullNormal still unmeasured'}
    save_json(args.out / 'trained/verification.json', result)
    save_json(args.out / 'verification.json', result)
    print('actual fullreturn value independent audit passed', selected_step, len(values), 'teacher options', choices.tolist(), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'data', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    main(p.parse_args())
