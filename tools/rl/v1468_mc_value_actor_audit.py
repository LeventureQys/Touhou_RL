"""Independently audit actual MC-value actor updates and recorded pre-sampling values."""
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
from tools.rl.v1445_soft_risk_actor import SoftRiskActor, RISK
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    deadline = time.monotonic() + 7200
    while not (args.source / 'verification.json').exists():
        if (args.source / 'no_outcome_diversity.json').exists():
            zero = json.loads((args.source / 'no_outcome_diversity.json').read_text())
            assert zero['actual_updates'] == 0
            save_json(args.out / 'no_update.json', {'actual_actor_updates': 0, 'source': str(args.source), 'reason': zero['reason'], 'goal_complete': False})
            return
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('PPO source failed; no checkpoint substitute')
        if time.monotonic() > deadline:
            raise TimeoutError('actual optimizer/export required')
        time.sleep(5)
    proof = json.loads((args.source / 'verification.json').read_text())
    assert sha256(args.source / 'policy.ts') == proof['checkpoint_sha256']
    if proof['actual_actor_updates'] == 0:
        assert proof['checkpoint_sha256'] == sha256(args.initial) and not proof['optimizer_created']
        manifest = json.loads((args.source / 'manifest.json').read_text())
        assert sha256(args.source / 'behavior.npz') == manifest['behavior_sha256']
        with np.load(args.source / 'behavior.npz', allow_pickle=False) as data:
            active = data['encoded_active'].astype(bool)
            assert np.array_equal(data['terminal_return'][active], data['value'][active])
        behavior_checks = json.loads((args.source / 'behavior_audit/verification.json').read_text())
        save_json(args.out / 'verification.json', {'checkpoint_sha256': proof['checkpoint_sha256'], 'actual_actor_updates': 0, 'actual_critic_warm_updates': 0,
            'all_actual_physical_decisions_audited': behavior_checks['all_actual_physical_decisions'],
            'all_exact_option_RNG_draws_audited': behavior_checks['all_exact_RNG_draws'],
            'unchanged_checkpoint_bytes': True, 'no_actor_improvement_signal_on_actual_batch': True,
            'advantage_baseline': 'recorded pre-sampling value; terminal return minus value', 'goal_complete': False})
        return
    assert proof['advantage_baseline'] == 'recorded pre-sampling value; terminal return minus value' and proof['advantage_uses_preupdate_values']
    assert proof['PPO_clip'] == .2 and proof['gamma'] == proof['lambda'] == 1.
    assert not proof['Phi_root_constant_baseline'] and proof['reused_real_batch_no_new_games']
    assert sha256(args.source / 'last.pt') == proof['last_checkpoint_sha256']
    checkpoint = torch.load(args.source / 'last.pt', map_location='cpu', weights_only=False)
    steps = checkpoint['actual_actor_updates']
    counters = sorted({int(v['step']) for v in checkpoint['optimizer']['state'].values()})
    warm = sorted({int(v['step']) for v in checkpoint['critic_warm_optimizer']['state'].values()})
    assert counters == [steps] and warm == [500] and steps == proof['actual_actor_updates'] > 0
    manifest = json.loads((args.source / 'manifest.json').read_text())
    assert sha256(args.source / 'behavior.npz') == manifest['behavior_sha256']
    assert [s['seed'] for s in manifest['sources']] == sorted(args.seeds)
    behavior_checks = json.loads((args.source / 'behavior_audit/verification.json').read_text())
    assert len(behavior_checks['episodes']) == 8
    with np.load(args.source / 'behavior.npz', allow_pickle=False) as data:
        values, prior = data['features'].copy(), data['prior'].copy()
        action, old, returns, seeds = [data[k].copy() for k in ('option', 'log_prob', 'terminal_return', 'seed')]
    assert len(values) == manifest['option_decisions'] == behavior_checks['all_exact_RNG_draws']
    for s in manifest['sources']:
        assert np.all(returns[seeds == s['seed']] == float(s['normal_cleared']))
    assert set(np.unique(returns)).issubset({0., 1.})
    torch.set_num_threads(1)
    model = SoftRiskActor(RISK).eval()
    model.load_state_dict(checkpoint['model'])
    exported = torch.jit.load(str(args.source / 'policy.ts')).eval()
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in model.state_dict().items())
    initial = torch.jit.load(str(args.initial)).eval()
    assert sha256(args.initial) == proof['initial_checkpoint_sha256']
    reference = torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(v, checkpoint['model']['reference.' + k]) for k, v in reference.items())
    assert all(torch.equal(v, checkpoint['model'][k]) for k, v in initial.state_dict().items()
        if not k.startswith(('actor.', 'critic.')) and k not in ('risk_gain', 'phi_adjustment'))
    with np.load(args.source / 'behavior.npz', allow_pickle=False) as data:
        cached = {k: data[k].copy() for k in ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')}
    with torch.inference_mode():
        for i in range(len(values)):
            encoded = initial.encode(torch.from_numpy(values[i]), torch.from_numpy(prior[i]))
            for name, actual in zip(('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active'), encoded):
                assert np.array_equal(cached[name][i], actual.numpy()), (i, name, 'frozen CPU1 encoding')
    assert int(cached['encoded_active'].sum()) == manifest['actual_actor_training_decisions']
    assert all(37000 <= seed < 37112 for seed in args.seeds)
    with np.load(args.source / 'behavior.npz', allow_pickle=False) as data:
        root_values = data['Phi_reference_return'].copy()
    for item in manifest['Phi_reference_sources']:
        phi = Path('.tmp_v1414_phi_training_cohort_20261201/natural') / f"campaign-{item['seed']}"
        row = json.loads((phi / 'episode.json').read_text())
        assert sha256(phi / 'episode.json') == item['episode_sha256']
        assert np.all(root_values[seeds == item['seed']] == float(row['normal_cleared']))
    with np.load(args.source / 'behavior.npz', allow_pickle=False) as data:
        recorded_values = data['value'].copy()
    value_error = 0.
    with torch.inference_mode():
        for i in range(len(values)):
            _, actual_value = initial.from_encoded(*[torch.as_tensor(cached[k][i]) for k in ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')])
            value_error = max(value_error, abs(float(actual_value) - float(recorded_values[i])))
    assert value_error == 0., ('recorded pre-sampling value identity', value_error)
    assert np.any((returns - recorded_values)[cached['encoded_active']] != 0)

    error, changed = 0., 0
    with torch.inference_mode():
        for begin in range(0, len(values), 256):
            xx = torch.from_numpy(values[begin:begin + 256])
            pp = torch.from_numpy(prior[begin:begin + 256])
            a = model.option_logits(xx, pp)[0]
            b = exported.option_logits(xx, pp)[0]
            assert torch.equal(a, b)
            old_logits = initial.from_encoded(*[torch.from_numpy(cached[k][begin:begin + 256]) for k in ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')])[0]
            logp = (old_logits / manifest['sampling_temperature']).log_softmax(-1).gather(1, torch.from_numpy(action[begin:begin + 256])[:, None]).flatten()
            error = max(error, float((logp - torch.from_numpy(old[begin:begin + 256])).abs().max()))
            changed += int((old_logits.argmax(-1) != b.argmax(-1)).sum())
    assert error < 1e-4
    save_json(args.out / 'verification.json', {'checkpoint_sha256': proof['checkpoint_sha256'], 'actual_actor_updates': steps,
        'actual_critic_warm_updates': 500, 'all_Adam_counters': counters, 'critic_warm_Adam_counters': warm,
        'real_sampled_option_inputs': len(values), 'real_full_campaigns': 8, 'sampled_fullNormal_clears': int(sum(s['normal_cleared'] for s in manifest['sources'])),
        'all_actual_physical_decisions_audited': behavior_checks['all_actual_physical_decisions'],
        'all_exact_option_RNG_draws_audited': behavior_checks['all_exact_RNG_draws'],
        'initial_CPU1_logp_max_error': error, 'frozen_reference_equal': True, 'frozen_risk_predictor_equal': True, 'all_exact_CPU1_current_encodings_equal': True, 'actual_actor_training_decisions': int(cached['encoded_active'].sum()), 'frozen_risk_sha256': sha256(RISK), 'export_all_tensors_equal': True,
        'python_jit_actual_inputs_equal': len(values), 'changed_greedy_options_on_behavior': changed,
        'terminal_returns_reconstructed': True, 'recorded_presampling_values_exact': True, 'recorded_value_max_error': value_error, 'advantage_baseline': proof['advantage_baseline'], 'actual_new_sampled_games': 0, 'reused_real_batch_no_new_games': True, 'trainer_source_sha256': sha256(Path('tools/rl/v1467_mc_value_actor_ppo.py')), 'scope': 'actual MC-value-baseline PPO, original pre-sampling critic values independently exact, reused games; frozen full-game capability still needs native evaluation',
        'goal_complete': False})
    print('independent fresh-cohort fullNormal PPO audit passed', steps, len(values), 'greedy changes', changed, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'initial', 'out'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    main(p.parse_args())
