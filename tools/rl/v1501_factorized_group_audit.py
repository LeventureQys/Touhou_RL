"""Audit factorized state policy, fresh actual inputs and observed originalPhi return baselines."""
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
from tools.rl.v1445_soft_risk_actor import RISK
from tools.rl.v1498_factorized_state_actor import FactorizedStateActor, BASE
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v912_normal_campaign import cleared
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    deadline = time.monotonic() + 21600
    while not (args.source / 'verification.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('grouped trainer failed; no replacement checkpoint')
        if time.monotonic() > deadline:
            raise TimeoutError('observe the same actual grouped trainer before proceeding')
        time.sleep(5)
    proof = json.loads((args.source / 'verification.json').read_text())
    meta = json.loads((args.source / 'manifest.json').read_text())
    collection_path = Path(meta['group_collection'])
    assert sha256(collection_path / 'manifest.json') == meta['group_collection_manifest_sha256']
    collection = json.loads((collection_path / 'manifest.json').read_text())
    assert collection['actual_games'] == 32 and collection['all_complete_actual_source_controls_audited']
    assert collection['one_full576_native_replay'] and collection['no_validation_development_final_gradients']
    assert sha256(args.source / 'behavior.npz') == meta['behavior_sha256']
    assert len(meta['sources']) == len(collection['episodes']) == len(collection['proofs']) == 32
    assert collection['checkpoint_sha256'] == meta['checkpoint_sha256'] == sha256(args.initial)
    with np.load(args.source / 'behavior.npz', allow_pickle=False) as f:
        data = {k: f[k].copy() for k in f.files}
    assert len(data['features']) == meta['option_decisions'] == collection['actual_policy_RNG_draws']
    assert len(np.unique(data['seed'])) == 8 and all(37000 <= s < 37112 for s in np.unique(data['seed']))
    assert set(np.unique(data['episode_id'])) == set(range(32))
    originals = []
    for item, origin, checked in zip(meta['sources'], collection['episodes'], collection['proofs']):
        folder = Path(item['source']); row = json.loads((folder / 'episode.json').read_text())
        assert sha256(folder / 'episode.json') == item['episode_sha256'] == origin['episode_sha256'] == checked['source_record_sha256']
        assert sha256(folder / 'trajectory.npz') == item['trajectory_sha256'] == row['trajectory_sha256']
        assert checked['all_actual72_inputs_equal'] and checked['all_option_memory_equal'] and checked['native_events_and_terminal_reward_equal']
        assert row['normal_cleared'] == cleared(row['final_native_status'], row['visited_stages'])
        assert row['final_native_status']['practice'] == row['final_native_status']['retries'] == 0
        assert row['checkpoint_sha256'] == sha256(args.initial) and row['mode'] == 'sample'
        assert row['natural_start'] and row['start_stage'] == 0 and row['warm_prefix'] is None and not row['continues']
        assert row['reset_state']['lives_remaining'] == 2 and row['reset_state']['bombs_remaining'] == 3
        assert row['reset_state']['difficulty'] == 1 and row['reset_state']['deaths'] == 0
        select = data['episode_id'] == item['episode_id']
        assert select.sum() == item['option_decisions']
        assert np.all(data['seed'][select] == row['seed']) and np.all(data['replica'][select] == item['replica'])
        assert np.all(data['terminal_return'][select] == float(row['normal_cleared']))
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as actual:
            mask = actual['stochastic'].astype(bool)
            assert np.array_equal(mask, actual['option_decision'].astype(bool))
            for key in ('features', 'option', 'log_prob', 'value'):
                assert np.array_equal(data[key][select], actual[key][mask]), (item['episode_id'], key)
        originals.append({**row, 'episode_id': item['episode_id'], 'replica': item['replica']})
    groups = []
    for seed in sorted(set(r['seed'] for r in originals)):
        rows = [r for r in originals if r['seed'] == seed]
        assert len(rows) == len({r['sampling_rng_seed'] for r in rows}) == 4
        assert {r['replica'] for r in rows} == set(range(4))
        phi_meta = next(item for item in collection['Phi_reference_sources'] if item['seed'] == seed)
        phi_folder = Path(phi_meta['source']); phi = json.loads((phi_folder / 'episode.json').read_text())
        assert sha256(phi_folder / 'episode.json') == phi_meta['episode_sha256']
        phi_proof_path = Path('.tmp_v1422_phi_cohort_audit_20261201') / f'campaign-{seed}' / 'verification.json'
        assert sha256(phi_proof_path) == phi_meta['audit_sha256']
        phi_proof = json.loads(phi_proof_path.read_text())
        assert phi_proof['source_record_sha256'] == phi_meta['episode_sha256']
        assert phi_proof['all_actual72_inputs_equal'] and phi_proof['native_events_and_terminal_reward_equal']
        phi_wrapper = Path('.tmp_v1405_lastlife_plan_policy_20261201/disabled.ts')
        assert phi['checkpoint_sha256'] == phi_proof['checkpoint_sha256'] == sha256(phi_wrapper)
        assert phi['reference_sha256'] == sha256(REFERENCE)
        wrapper = torch.jit.load(str(phi_wrapper)).eval()
        original_phi = torch.jit.load(str(REFERENCE)).eval()
        assert not wrapper.enabled
        assert all(torch.equal(v, wrapper.reference.state_dict()[k]) for k, v in original_phi.state_dict().items())
        with np.load(phi_folder / 'trajectory.npz', allow_pickle=False) as source_phi:
            assert not source_phi['option'].any()
            assert np.array_equal(source_phi['action'], source_phi['reference_action'])
        for row in rows:
            assert row['reset_hash'] == phi['reset_hash'] and row['reset_state'] == phi['reset_state']
            assert row['binary_sha256'] == phi['binary_sha256'] and row['recipe'] == phi['recipe']
            select = data['episode_id'] == row['episode_id']
            baseline = np.float32(phi['normal_cleared'])
            advantage = np.float32(float(row['normal_cleared']) - baseline)
            assert np.all(data['group_baseline'][select] == baseline)
            assert np.all(data['group_advantage'][select] == advantage)
        groups.append({'seed': seed, 'clears': sum(r['normal_cleared'] for r in rows), 'replicas': 4, 'Phi_return': int(phi['normal_cleared'])})
    active = data['encoded_active'].astype(bool)
    assert int(active.sum()) == meta['actual_actor_training_decisions']
    if proof['actual_actor_updates'] == 0:
        assert not proof['optimizer_created'] and np.all(data['group_advantage'][active] == 0)
        assert sha256(args.source / 'policy.ts') == sha256(args.initial)
        save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.initial), 'actual_actor_updates': 0,
            'actual_critic_warm_updates': 0, 'groups': groups, 'all_source_inputs_and_group_baselines_reconstructed': True,
            'unchanged_checkpoint_bytes': True, 'actual_full_training_trajectories': 32, 'actual_distinct_native_fit_seeds': 8,
            'scope': 'all actual returns equal originalPhi baseline;0 updates', 'goal_complete': False})
        return
    assert proof['actor_advantage_baseline'] == 'observed originalPhi return for same native seed' and not proof['advantage_normalized']
    assert proof['PPO_clip'] == .2 and proof['gamma'] == proof['lambda'] == 1.
    assert sha256(args.source / 'last.pt') == proof['last_checkpoint_sha256']
    checkpoint = torch.load(args.source / 'last.pt', map_location='cpu', weights_only=False)
    steps = checkpoint['actual_actor_updates']; counters = sorted({int(v['step']) for v in checkpoint['optimizer']['state'].values()})
    warm = sorted({int(v['step']) for v in checkpoint['critic_warm_optimizer']['state'].values()})
    assert counters == [steps] and steps == proof['actual_actor_updates'] > 0 and warm == [500]
    torch.set_num_threads(1)
    model = FactorizedStateActor(BASE).eval(); model.load_state_dict(checkpoint['model'])
    exported = torch.jit.load(str(args.source / 'policy.ts')).eval(); initial = torch.jit.load(str(args.initial)).eval()
    assert sha256(args.source / 'policy.ts') == proof['checkpoint_sha256']
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in model.state_dict().items())
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial.state_dict().items()
               if not k.startswith(('actor.', 'critic.residual.')))
    reference = torch.jit.load(str(REFERENCE)).state_dict()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in reference.items())
    keys = ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')
    maximum = 0.; n = len(data['features'])
    with torch.inference_mode():
        for i in range(n):
            actual_prior = initial.reference(torch.from_numpy(data['features'][i, :522]))[0]
            assert np.array_equal(actual_prior.numpy(), data['prior'][i])
            encoded = initial.encode(torch.from_numpy(data['features'][i]), torch.from_numpy(data['prior'][i]))
            assert all(np.array_equal(data[k][i], value.numpy()) for k, value in zip(keys, encoded))
            if i % 32768 == 0:
                save_json(args.out / 'progress.json', {'actual_CPU1_encodings_checked': i, 'total': n})
        for begin in range(0, n, 256):
            xx, pp = torch.from_numpy(data['features'][begin:begin + 256]), torch.from_numpy(data['prior'][begin:begin + 256])
            assert torch.equal(model.option_logits(xx, pp)[0], exported.option_logits(xx, pp)[0])
            old_logits = initial.from_encoded(*[torch.from_numpy(data[k][begin:begin + 256]) for k in keys])[0]
            logp = (old_logits / .2).log_softmax(-1).gather(1, torch.from_numpy(data['option'][begin:begin + 256]).long()[:, None]).flatten()
            maximum = max(maximum, float((logp - torch.from_numpy(data['log_prob'][begin:begin + 256])).abs().max()))
    assert maximum < 1e-4
    save_json(args.out / 'verification.json', {'checkpoint_sha256': proof['checkpoint_sha256'], 'actual_actor_updates': steps,
        'actual_critic_warm_updates': 500, 'all_Adam_counters': counters, 'critic_warm_Adam_counters': warm,
        'actual_full_training_trajectories': 32, 'actual_distinct_native_fit_seeds': 8, 'groups': groups,
        'all_source_inputs_and_group_baselines_reconstructed': True, 'all_actual_Phi_baselines_reconstructed': True,
        'actual_physical_source_controls_audited': collection['actual_physical_controls'],
        'actual_RNG_draws_audited': collection['actual_policy_RNG_draws'], 'real_sampled_option_inputs': n,
        'initial_CPU1_logp_max_error': maximum, 'original_behavior_probability_threshold_unchanged': 1e-4,
        'frozen_reference_equal': True, 'frozen_risk_predictor_equal': True, 'export_all_tensors_equal': True,
        'all_exact_CPU1_current_encodings_equal': True, 'python_jit_actual_inputs_equal': n,
        'actor_advantage_baseline': proof['actor_advantage_baseline'], 'advantage_normalized': False,
        'trainer_source_sha256': sha256(Path('tools/rl/v1500_factorized_group_ppo.py')), 'policy_architecture': 'explicit_raw_gate1_direction36', 'frozen_behavior_base_all_tensors_equal': True,
        'scope': 'actual factorized policy PPO,32 fresh trajectories at8 fit seeds; actual originalPhi baselines, raw inputs, original1e-4 probability gate and all frozen base tensors independently reconstructed; frozen capability unproven',
        'goal_complete': False})
    print('grouped full-return baseline and actual PPO independently audited', steps, n, flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('source', 'initial', 'out'): p.add_argument('--' + key, type=Path, required=True)
    main(p.parse_args())
