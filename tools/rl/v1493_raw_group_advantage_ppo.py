"""Train a raw576 residual actor on exact behavior-equivalent real paired trajectories."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1445_soft_risk_actor import RISK
from tools.rl.v1492_raw_state_actor import RawStateActor, BASE as BEHAVIOR_BASE
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    torch.manual_seed(1461)
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = sha256(args.checkpoint)
    save_json(args.out / 'waiting_plan.json', {'collection': str(args.source), 'checkpoint_sha256': identity,
        'fit_seeds': sorted(args.seeds), 'expected_games': 32, 'replicas_per_seed': 8,
        'advantage': 'actual episode return minus mean of other seven same-native-seed returns; no advantage normalization',
        'no_validation_development_final_gradients': True, 'goal_complete': False})
    deadline = time.monotonic() + 21600
    while not (args.source / 'manifest.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('actual grouped native collection failed; preserve its evidence')
        if time.monotonic() > deadline:
            raise TimeoutError('observe the same group collection; never restart solely on observation timeout')
        time.sleep(5)
    collection = json.loads((args.source / 'manifest.json').read_text())
    rows = collection['episodes']
    prototype_path = args.checkpoint.parent / 'verification.json'
    prototype = json.loads(prototype_path.read_text())
    assert prototype['checkpoint_sha256'] == identity and prototype['initial_eager_jit_and_original_policy_logits_all_exact']
    assert prototype['actual_fit_inputs_checked'] == collection['actual_policy_RNG_draws']
    assert len(rows) == 32 and collection['checkpoint_sha256'] == prototype['behavior_base_sha256'] == sha256(BEHAVIOR_BASE)
    assert sorted(set(row['seed'] for row in rows)) == sorted(args.seeds)
    assert collection['all_complete_actual_source_controls_audited'] and collection['one_full576_native_replay']
    assert collection['no_validation_development_final_gradients']
    temperature = collection['sampling_temperature']
    assert temperature == .2
    (args.out / 'behavior_audit').mkdir()
    checks = collection['proofs']
    assert len(checks) == 32
    save_json(args.out / 'behavior_audit/verification.json', {'checkpoint_sha256': identity, 'episodes': checks,
        'all_actual_physical_decisions': collection['actual_physical_controls'],
        'all_exact_RNG_draws': collection['actual_policy_RNG_draws'],
        'reused_independent_collection_audits': True, 'collection_manifest_sha256': sha256(args.source / 'manifest.json')})
    model = RawStateActor(BEHAVIOR_BASE).eval()
    exported = torch.jit.load(str(args.checkpoint)).eval()
    model.load_state_dict(exported.state_dict())
    parts, provenance = [], []
    for episode_id, row in enumerate(rows):
        folder = Path(row['source'])
        assert sha256(folder / 'episode.json') == row['episode_sha256']
        assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            mask = data['stochastic'].astype(bool)
            assert np.array_equal(mask, data['option_decision'].astype(bool))
            part = {key: data[key][mask].copy() for key in ('features', 'option', 'log_prob', 'value')}
        count = len(part['option'])
        for key, value, dtype in [('terminal_return', float(row['normal_cleared']), np.float32),
                ('group_baseline', row['leave_one_out_baseline'], np.float32),
                ('group_advantage', row['terminal_advantage'], np.float32),
                ('seed', row['seed'], np.int64), ('replica', row['replica'], np.int64), ('episode_id', episode_id, np.int64)]:
            part[key] = np.full(count, value, dtype)
        parts.append(part)
        provenance.append({'episode_id': episode_id, 'seed': row['seed'], 'replica': row['replica'],
            'source': str(folder), 'normal_cleared': row['normal_cleared'], 'option_decisions': count,
            'episode_sha256': row['episode_sha256'], 'trajectory_sha256': row['trajectory_sha256']})
    behavior = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    # Actual behavior used CPU1 scalar queries at every unlocked boundary.
    # Cache that exact frozen current-state NN arithmetic, not native futures.
    prior = []
    with torch.inference_mode():
        for values in torch.from_numpy(behavior['features']):
            prior.append(model.reference(values[:522])[0].numpy().copy())
    behavior['prior'] = np.stack(prior)
    encoded = []
    with torch.inference_mode():
        for values, p in zip(behavior['features'], behavior['prior']):
            encoded.append(tuple(v.numpy().copy() for v in model.encode(torch.from_numpy(values), torch.from_numpy(p))))
    for i, name in enumerate(('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')):
        behavior[name] = np.stack([row[i] for row in encoded])
    fit_indices = np.flatnonzero(behavior['encoded_active'])
    assert len(fit_indices), 'no actual6B zeroBomb decision to train'
    np.savez_compressed(args.out / 'behavior.npz', **behavior)
    save_json(args.out / 'manifest.json', {'checkpoint_sha256': identity, 'behavior_checkpoint_sha256': sha256(BEHAVIOR_BASE), 'initial_equivalence_proof_sha256': sha256(prototype_path), 'behavior_sha256': sha256(args.out / 'behavior.npz'),
        'source_results_sha256': sha256(args.source / 'manifest.json'), 'sources': provenance, 'sampling_temperature': temperature,
        'physical_decisions': sum(r['decisions'] for r in checks), 'option_decisions': len(prior), 'group_collection': str(args.source), 'group_collection_manifest_sha256': sha256(args.source / 'manifest.json'), 'groups': collection['groups'], 'actual_actor_training_decisions': len(fit_indices), 'encoding': 'exact frozen CPU1 current-state features, no native futures',
        'label_scope': 'real natural fullNormal terminal1/else0; only actual sampled option boundaries, no locked rows as extra decisions',
        'validation_development_final_excluded': True, 'goal_complete': False})
    if not np.any(behavior['group_advantage'][fit_indices] != 0):
        shutil.copyfile(args.checkpoint, args.out / 'policy.ts')
        save_json(args.out / 'verification.json', {'checkpoint_sha256': identity, 'initial_checkpoint_sha256': identity,
            'actual_actor_updates': 0, 'actual_value_warm_updates': 0, 'optimizer_created': False,
            'reason': 'all same-seed groups have identical observed returns; leave-one-out advantages are zero',
            'actual_sampled_option_decisions': len(prior), 'actual_actor_training_decisions': len(fit_indices),
            'actual_full_campaigns': len(rows), 'sampled_fullNormal_successes': sum(r['normal_cleared'] for r in rows),
            'goal_complete': False})
        return
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.cuda().train()
    x, p, actions, old, old_value, returns = [torch.from_numpy(behavior[key]).cuda() for key in ('features', 'prior', 'option', 'log_prob', 'value', 'terminal_return')]
    EC, EL, EU, EA = [torch.from_numpy(behavior[k]).cuda() for k in ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')]
    fit_index = torch.from_numpy(fit_indices).cuda()
    with torch.no_grad():
        before = torch.cat([model.from_encoded(EC[j:j + 256], EL[j:j + 256], EU[j:j + 256], EA[j:j + 256])[0] for j in range(0, len(x), 256)]) / temperature
        difference = (before.log_softmax(-1).gather(1, actions[:, None]).flatten() - old).abs()
        maximum = float(difference.max())
        assert maximum < 1e-4, ('unchanged preSGD probability threshold', maximum)
        old_probability = before.softmax(-1).detach()
    save_json(args.out / 'preupdate_probability_verification.json', {'all_sampled_boundaries': len(x), 'maximum_logp_error': maximum,
        'unchanged_threshold': 1e-4, 'optimizer_created': False, 'actual_actor_updates': 0})
    # Warm only the value head. Actor context is detached here, so the behavior
    # probabilities above remain valid until PPO actually begins.
    critic_optimizer = torch.optim.Adam([p for p in model.critic.parameters() if p.requires_grad], lr=3e-4)
    for _ in range(500):
        index = fit_index[torch.randint(len(fit_index), (256,), device=x.device)]
        with torch.no_grad():
            context = EC[index]
        value = model.critic(context).squeeze(-1).sigmoid()
        loss = F.mse_loss(value, returns[index])
        critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        critic_optimizer.step()
    optimizer = torch.optim.Adam([{'params': [p for p in model.actor.parameters() if p.requires_grad], 'lr': 3e-4},
                                  {'params': [p for p in model.critic.parameters() if p.requires_grad], 'lr': 3e-4}])
    advantage = torch.from_numpy(behavior['group_advantage']).cuda()
    # Raw leave-one-out terminal advantages remain bounded in[-1,1].
    # Do not normalize by this batch's own outcomes.
    log = []
    updates = 0
    for epoch in range(8):
        for index in fit_index[torch.randperm(len(fit_index), device=x.device)].split(256):
            logits, values = model.from_encoded(EC[index], EL[index], EU[index], EA[index])
            logp = (logits / temperature).log_softmax(-1).gather(1, actions[index, None]).flatten()
            ratio = (logp - old[index]).exp()
            actor = -torch.minimum(ratio * advantage[index], ratio.clamp(.8, 1.2) * advantage[index]).mean()
            critic = F.mse_loss(values, returns[index])
            probability = (logits / temperature).softmax(-1)
            entropy = -(probability * (logits / temperature).log_softmax(-1)).sum(-1).mean()
            loss = actor + .5 * critic - .001 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], .5)
            optimizer.step()
            updates += 1
        with torch.no_grad():
            current = torch.cat([model.from_encoded(EC[j:j + 256], EL[j:j + 256], EU[j:j + 256], EA[j:j + 256])[0] for j in range(0, len(x), 256)]) / temperature
            kl = float(F.kl_div(current[fit_index].log_softmax(-1), old_probability[fit_index], reduction='batchmean'))
        row = {'epoch': epoch + 1, 'actor_updates': updates, 'actor_loss': float(actor.detach()), 'value_loss': float(critic.detach()),
            'behavior_KL': kl}
        log.append(row)
        save_json(args.out / 'progress.json', row)
        print('option terminal PPO', json.dumps(row), flush=True)
        if kl > .02:
            break
    model.cpu().eval()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items() if not k.startswith(('actor.', 'critic.residual.')))
    changed = sum(not torch.equal(v, model.state_dict()[k]) for k, v in initial.items() if not k.startswith('reference.'))
    assert updates > 0 and changed > 0
    torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict(), 'critic_warm_optimizer': critic_optimizer.state_dict(),
                'actual_actor_updates': updates, 'actual_value_warm_updates': 500}, args.out / 'last.pt')
    scripted = torch.jit.script(model)
    scripted.save(str(args.out / 'policy.ts'))
    count, mismatch, output_error = 0, 0, 0.
    with torch.inference_mode():
        for j in range(0, len(behavior['features']), 256):
            xx = torch.from_numpy(behavior['features'][j:j + 256])
            pp = torch.from_numpy(behavior['prior'][j:j + 256])
            a = model.option_logits(xx, pp)[0]
            b = scripted.option_logits(xx, pp)[0]
            assert torch.equal(a, b)
            old_logits = exported.option_logits(xx, pp)[0]
            mismatch += int((old_logits.argmax(-1) != b.argmax(-1)).sum())
            count += len(xx)
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'), 'last_checkpoint_sha256': sha256(args.out / 'last.pt'),
        'initial_checkpoint_sha256': identity, 'actual_actor_updates': updates, 'actual_value_warm_updates': 500,
        'actual_sampled_option_decisions': len(behavior['option']), 'actual_full_campaigns': len(rows),
        'sampled_fullNormal_successes': sum(row['normal_cleared'] for row in rows),
        'preSGD_maximum_logp_error': maximum, 'preSGD_threshold_unchanged': 1e-4,
        'frozen_reference_equal': True, 'frozen_risk_predictor_equal': True, 'frozen_risk_sha256': sha256(RISK), 'actual_actor_training_decisions': len(fit_indices), 'python_jit_actual_inputs_equal': count, 'changed_greedy_options_on_behavior': mismatch,
        'gamma': 1., 'lambda': 1., 'reward': 'fullNaturalNormal1/else0', 'PPO_clip': .2, 'Phi_root_constant_baseline': False, 'policy_architecture': 'raw576_residual_over_frozen_behavior_base', 'frozen_behavior_base_all_tensors_equal': True, 'behavior_base_sha256': sha256(BEHAVIOR_BASE), 'initial_logits_equivalence_proof_sha256': sha256(prototype_path), 'trainable_actor_parameters': sum(p.numel() for p in model.actor.parameters() if p.requires_grad), 'actor_advantage_baseline': 'mean of other seven same-seed complete returns', 'advantage_normalized': False, 'distinct_native_fit_seeds': len(args.seeds), 'actual_replicas_per_seed': 8, 'new_Adam_for_new_onpolicy_batch': True, 'history': log,
        'scope': 'raw576 trainable policy residual; real paired-return PPO on32 existing trajectories at4 fit seeds; initial behavior equivalence and original1e-4 gate preserved', 'goal_complete': False})
    print('actual raw-state grouped-return PPO update complete', updates, sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'source', 'checkpoint'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    args = p.parse_args()
    assert sorted(args.seeds) == [37000, 37001, 37003, 37016]
    assert all(37000 <= seed < 37112 for seed in args.seeds)
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
