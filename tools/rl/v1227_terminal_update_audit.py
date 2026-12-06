"""Independently audit actual terminal-body/gate updates and real-input exports."""
import argparse
import json
from pathlib import Path
import sys
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v1206_fullscope_terminal_body import FullScopeTerminalBody
from tools.rl.v1224_centered_terminal_body import CenteredTerminalBody
from tools.rl.v1209_fullscope_terminal_policy import FullScopeTerminalPolicy
from tools.rl.v1238_wide_terminal_policy import WideTerminalPolicy
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    plan = json.loads((args.source / 'plan.json').read_text())
    update = json.loads((args.source / 'update.json').read_text())
    saved = torch.load(args.source / 'optimizer.pt', map_location='cpu', weights_only=False)
    assert saved['plan_sha256'] == sha256(args.source / 'plan.json')
    assert saved['steps'] == plan['optimizer_steps'] == update['optimizer_steps']
    states = saved['optimizer']['state']
    counters = [int(v['step']) for v in states.values()]
    assert states and set(counters) == {saved['steps']}
    assert all(torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all() for v in states.values())
    assert any(torch.count_nonzero(v['exp_avg']) for v in states.values())
    original = torch.jit.load(str(REFERENCE)).eval()
    if args.kind in ('gate', 'wide'):
        assert plan['body_sha256'] == sha256(args.prior)
        cls = WideTerminalPolicy if args.kind == 'wide' else FullScopeTerminalPolicy
        actor = cls(args.prior, sha256(args.prior)).eval()
        prior = torch.jit.load(str(args.prior)).eval()
        assert all(torch.equal(v, saved['model']['inner.' + k]) for k, v in prior.state_dict().items())
    else:
        assert plan['source_body_sha256'] == sha256(args.prior)
        cls = CenteredTerminalBody if args.kind == 'centered' else FullScopeTerminalBody
        actor = cls(args.prior).eval()
    actor.load_state_dict(saved['model'])
    assert actor.base.state_dict().keys() == original.state_dict().keys()
    assert all(torch.equal(v, actor.base.state_dict()[k]) for k, v in original.state_dict().items())
    jit = torch.jit.load(str(args.source / 'raw_policy.ts')).eval()
    assert jit.state_dict().keys() == saved['model'].keys()
    assert all(torch.equal(v, saved['model'][k]) for k, v in jit.state_dict().items())
    initial = torch.jit.load(str(args.source / 'initial.ts')).eval()
    changed = [k for k, v in jit.state_dict().items() if not torch.equal(v, initial.state_dict()[k])]
    assert changed and all(not k.startswith(('base.', 'inner.')) for k in changed)
    meta = json.loads((args.data / 'manifest.json').read_text())
    assert plan['data_manifest_sha256'] == sha256(args.data / 'manifest.json')
    name = 'gate.npz' if args.kind in ('gate', 'wide') else 'teacher_actions.npz'
    key = 'gate_sha256' if args.kind in ('gate', 'wide') else 'teacher_actions_sha256'
    assert sha256(args.data / name) == meta[key]
    with np.load(args.data / name, allow_pickle=False) as data:
        features = data['features'].copy()
        flags = data['intervene'] > .5 if args.kind in ('gate', 'wide') else data['changed'].copy()
    indices = np.unique(np.r_[np.flatnonzero(flags), np.linspace(0, len(features)-1, min(4096, len(features))).astype(int)])
    x = torch.from_numpy(features[indices, :int(jit.input_features)])
    mismatches = 0
    maximum = 0.
    with torch.no_grad():
        for values in x.split(64):
            py, pyv = actor(values)
            ts, tsv = jit(values)
            assert torch.allclose(py, ts, atol=1e-5) and torch.allclose(pyv, tsv, atol=1e-5)
            mismatches += int((py.argmax(-1) != ts.argmax(-1)).sum())
            maximum = max(maximum, float((py-ts).abs().max()))
    assert mismatches == 0
    save_json(args.out / 'verification.json', {'source': str(args.source), 'kind': args.kind,
        'source_plan_sha256': sha256(args.source / 'plan.json'), 'data_manifest_sha256': sha256(args.data / 'manifest.json'),
        'optimizer_sha256': sha256(args.source / 'optimizer.pt'), 'checkpoint_sha256': sha256(args.source / 'raw_policy.ts'),
        'actual_optimizer_steps': saved['steps'], 'optimizer_parameter_states': len(states),
        'all_adam_step_counters_equal': True, 'all_frozen_reference_tensors_equal': True,
        'all_exported_tensors_equal': True, 'frozen_action_body_all_equal': args.kind in ('gate', 'wide'),
        'changed_parameter_tensors': changed, 'actual_feature_rows': len(x), 'python_jit_action_mismatches': mismatches,
        'maximum_logit_difference': maximum,
        'scope': 'actual optimizer, identity and current-input export checks; not independent held-out or native full-campaign capability'})
    print('terminal update audit passed', args.kind, saved['steps'], len(x), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--prior', type=Path, required=True)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--kind', choices=('body', 'centered', 'gate', 'wide'), required=True)
    main(parser.parse_args())
