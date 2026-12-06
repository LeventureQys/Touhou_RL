"""Independently verify retained terminal PPO and every retained actual NN action."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SEED = Path('.tmp_v1305_selected_preservation_gate_20261201/policy.ts')
REPLAY = Path('.tmp_v1327_winning_retention_data_20261201')
GROUP = Path('.tmp_v1326_preserved_binary_cohort_audit_20261201')


def audit_saved(source, out):
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    torch.set_num_threads(1)
    plan = json.loads((source / 'plan.json').read_text())
    update = json.loads((source / 'update.json').read_text())
    saved = torch.load(source / 'optimizer.pt', map_location='cpu', weights_only=False)
    assert saved['plan_sha256'] == sha256(source / 'plan.json')
    assert saved['steps'] == update['metrics']['optimizer_steps'] > 0
    states = saved['optimizer']['state']
    assert len(states) == 18 and {int(v['step']) for v in states.values()} == {saved['steps']}
    assert all(torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in states.values())
    initial = torch.jit.load(str(source / 'initial.ts')).eval()
    jit = torch.jit.load(str(source / 'policy.ts')).eval()
    assert sha256(source / 'initial.ts') == plan['initial_checkpoint_sha256']
    assert sha256(source / 'policy.ts') == update['checkpoint_sha256']
    assert jit.state_dict().keys() == saved['model'].keys()
    assert all(torch.equal(value, saved['model'][name]) for name, value in jit.state_dict().items())
    assert all(torch.equal(value, initial.state_dict()[name]) for name, value in jit.state_dict().items()
               if name.startswith(('base.', 'inner.')))
    changed = [name for name, value in jit.state_dict().items() if not torch.equal(value, initial.state_dict()[name])]
    assert any(name.startswith(('context.', 'classifier.')) for name in changed)
    assert any(name.startswith('critic.') for name in changed)
    assert sha256(GROUP / 'verification.json') == plan['source_cohort_audit_sha256']
    group = json.loads((GROUP / 'verification.json').read_text())
    gpu = json.loads((source / 'onpolicy_gpu_verification.json').read_text())
    assert gpu['checkpoint_sha256'] == group['checkpoint_sha256'] == plan['initial_checkpoint_sha256']
    assert group['maximum_log_probability_error'] < 1e-4 and gpu['maximum_cuda_log_probability_error'] < 1e-4
    assert gpu['all_checked_before_update'] and len(group['episodes']) == 16
    assert gpu['actual_native_decisions'] == group['decisions'] == update['metrics']['native_decisions']
    assert gpu['actual_stochastic_probabilities_checked'] == group['sampling_draws']
    for row in plan['source_records']:
        assert sha256(Path(row['source']) / 'episode.json') == row['record_sha256']
    meta = json.loads((REPLAY / 'manifest.json').read_text())
    assert sha256(REPLAY / 'manifest.json') == plan['retention_manifest_sha256']
    assert sha256(REPLAY / 'retention.npz') == meta['retention_sha256']
    with np.load(REPLAY / 'retention.npz', allow_pickle=False) as data:
        x, y = data['features'].copy(), data['intervene'].copy()
        prior = data['frozen_prior_logits'].argmax(-1)
        proposed = data['frozen_proposed_relative'].argmax(-1)
    expected = np.where(y > .5, proposed, prior)
    actor = SparseBinaryCampaignPolicy(SEED, binary_temperature=1.).eval()
    actor.load_state_dict(saved['model'])
    indices = np.unique(np.r_[np.flatnonzero(y > .5), np.linspace(0, len(x) - 1, 4096).astype(int)])
    differences, maximum, greedy_changes = 0, 0., 0
    with torch.inference_mode():
        for values in torch.from_numpy(x[indices]).split(256):
            a, av = actor(values)
            b, bv = jit(values)
            old, _ = initial(values)
            assert torch.equal(a, b) and torch.equal(av, bv)
            assert bool(((bv >= 0) & (bv <= 1)).all())
            differences += int((a.argmax(-1) != b.argmax(-1)).sum())
            greedy_changes += int((b.argmax(-1) != old.argmax(-1)).sum())
            maximum = max(maximum, float((a - b).abs().max()))
    retention_errors = 0
    wrong = []
    with torch.inference_mode():
        for begin in range(0, len(x), 512):
            values = torch.from_numpy(x[begin:begin + 512])
            logits = jit(values)[0]
            top = logits.topk(2, dim=-1).values
            for i in torch.nonzero(top[:, 0] - top[:, 1] < 1e-4).flatten().tolist():
                logits[i] = jit(values[i])[0]
            actual = logits.argmax(-1).numpy()
            bad = np.flatnonzero(actual != expected[begin:begin + 512])
            retention_errors += len(bad)
            wrong.extend((begin + bad).tolist())
    save_json(out / 'verification.json', {
        'actual_optimizer_steps': saved['steps'], 'optimizer_parameter_states': len(states),
        'all_adam_step_counters_equal': True, 'all_frozen_expert_tensors_equal': True,
        'all_exported_tensors_equal': True, 'changed_parameter_tensors': changed,
        'checkpoint_sha256': sha256(source / 'policy.ts'), 'source_optimizer_sha256': sha256(source / 'optimizer.pt'),
        'real_python_export_input_rows': len(indices), 'python_jit_action_mismatches': differences,
        'maximum_logit_difference': maximum, 'greedy_changes_on_retention_subset': greedy_changes,
        'all_retention_actual_inputs_checked': len(x), 'retained_action_mismatches': retention_errors,
        'retention_mismatch_rows': wrong, 'onpolicy_native_decisions_audited': group['decisions'],
        'onpolicy_sampling_draws_recomputed': group['sampling_draws'],
        'scope': 'independent saved Adam/frozen expert/export and all actual retention actions with unchanged CPU1 semantics; native fullgame qualification remains separate',
    })
    print('retained PPO independently audited', saved['steps'], 'steps;', len(x),
          'actual retention inputs;', retention_errors, 'action mismatches', flush=True)
    return retention_errors == 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    sys.exit(0 if audit_saved(args.source, args.out) else 2)
