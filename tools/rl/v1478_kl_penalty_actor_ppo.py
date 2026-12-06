"""Controlled fixed-beta KL-penalty actor objective on the same actual on-policy batch."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1445_soft_risk_actor import SoftRiskActor, RISK
from tools.rl.v1454_group_macro_audit import audit
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def audit_one(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]))


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    torch.manual_seed(1461)
    torch.backends.cuda.matmul.allow_tf32 = False
    identity = sha256(args.checkpoint)
    save_json(args.out / 'waiting_plan.json', {'source': str(args.source), 'checkpoint_sha256': identity,
        'gradient_roots': sorted(args.seeds), 'objective': 'fullNaturalNormal1/else0, gamma/lambda1; only unlocked37-option boundaries',
        'required_before_optimizer': 'complete8 native trajectories, independent all-actions/RNG/terminal audit, original1e-4 probability check',
        'goal_complete': False})
    deadline = time.monotonic() + 7200
    while not (args.source / 'results.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError('native training sample controller failed')
        if time.monotonic() > deadline:
            raise TimeoutError('complete real samples required; no resampling on observation timeout')
        time.sleep(10)
    source = json.loads((args.source / 'results.json').read_text())
    rows = sorted(source['episodes'], key=lambda row: row['seed'])
    assert [row['seed'] for row in rows] == sorted(args.seeds)
    assert all(row['checkpoint_sha256'] == identity and row['mode'] == 'sample' and row['end'] != 'frame_cap' and row['bootstrap'] == 0 for row in rows)
    temperature = rows[0]['sampling_temperature']
    assert all(row['sampling_temperature'] == temperature for row in rows)
    (args.out / 'behavior_audit').mkdir()
    jobs = [(str(args.source / f"campaign-{row['seed']}"), str(args.checkpoint), str(args.out / 'behavior_audit' / f"campaign-{row['seed']}")) for row in rows]
    with ProcessPoolExecutor(max_workers=2, mp_context=multiprocessing.get_context('spawn')) as pool:
        checks = list(pool.map(audit_one, jobs))
    save_json(args.out / 'behavior_audit/verification.json', {'checkpoint_sha256': identity, 'episodes': checks,
        'all_actual_physical_decisions': sum(r['decisions'] for r in checks), 'all_exact_RNG_draws': sum(r['exact_sampling_draws'] for r in checks)})
    model = SoftRiskActor(RISK).eval()
    exported = torch.jit.load(str(args.checkpoint)).eval()
    model.load_state_dict(exported.state_dict())
    parts, provenance = [], []
    for row in rows:
        folder = args.source / f"campaign-{row['seed']}"
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            mask = data['stochastic'].astype(bool)
            assert np.array_equal(mask, data['option_decision'].astype(bool))
            part = {key: data[key][mask].copy() for key in ('features', 'option', 'log_prob', 'value')}
        part['terminal_return'] = np.full(len(part['option']), float(row['normal_cleared']), np.float32)
        part['seed'] = np.full(len(part['option']), row['seed'], np.int64)
        parts.append(part)
        provenance.append({'seed': row['seed'], 'normal_cleared': row['normal_cleared'], 'option_decisions': len(part['option']),
            'episode_sha256': sha256(folder / 'episode.json'), 'trajectory_sha256': row['trajectory_sha256']})
    behavior = {key: np.concatenate([part[key] for part in parts]) for key in parts[0]}
    # Actual behavior used CPU1 scalar queries at every unlocked boundary.
    # Cache that exact frozen current-state NN arithmetic, not native futures.
    prior = []
    with torch.inference_mode():
        for values in torch.from_numpy(behavior['features']):
            prior.append(model.reference(values[:522])[0].numpy().copy())
    Phi_reference_return = np.empty(len(behavior['seed']), np.float32)
    Phi_sources = []
    for seed in sorted(set(behavior['seed'].tolist())):
        phi_folder = Path('.tmp_v1414_phi_training_cohort_20261201/natural') / f'campaign-{seed}'
        phi = json.loads((phi_folder / 'episode.json').read_text())
        proof_path = Path('.tmp_v1422_phi_cohort_audit_20261201') / f'campaign-{seed}' / 'verification.json'
        proof = json.loads(proof_path.read_text())
        sampled = next(r for r in rows if r['seed'] == seed)
        assert proof['source_record_sha256'] == sha256(phi_folder / 'episode.json')
        assert proof['all_actual72_inputs_equal'] and proof['native_events_and_terminal_reward_equal']
        assert phi['reset_hash'] == sampled['reset_hash'] and phi['reset_state'] == sampled['reset_state']
        assert phi['binary_sha256'] == sampled['binary_sha256'] and phi['recipe'] == sampled['recipe']
        Phi_reference_return[behavior['seed'] == seed] = float(phi['normal_cleared'])
        Phi_sources.append({'seed': seed, 'Phi_terminal_return': int(phi['normal_cleared']),
            'episode_sha256': sha256(phi_folder / 'episode.json'), 'audit_sha256': sha256(proof_path)})
    behavior['Phi_reference_return'] = Phi_reference_return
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
    save_json(args.out / 'manifest.json', {'checkpoint_sha256': identity, 'behavior_sha256': sha256(args.out / 'behavior.npz'),
        'source_results_sha256': sha256(args.source / 'results.json'), 'sources': provenance, 'sampling_temperature': temperature,
        'physical_decisions': sum(r['decisions'] for r in checks), 'option_decisions': len(prior), 'Phi_reference_sources': Phi_sources, 'actual_actor_training_decisions': len(fit_indices), 'encoding': 'exact frozen CPU1 current-state features, no native futures',
        'label_scope': 'real natural fullNormal terminal1/else0; only actual sampled option boundaries, no locked rows as extra decisions',
        'validation_development_final_excluded': True, 'goal_complete': False})
    if not np.any((behavior['terminal_return'] - behavior['Phi_reference_return'])[fit_indices] != 0):
        shutil.copyfile(args.checkpoint, args.out / 'policy.ts')
        save_json(args.out / 'verification.json', {'checkpoint_sha256': identity, 'initial_checkpoint_sha256': identity,
            'actual_actor_updates': 0, 'actual_value_warm_updates': 0, 'optimizer_created': False,
            'reason': 'all actual sampled outcomes equal corresponding observedPhi outcomes; collect next fresh fit cohort',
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
    critic_optimizer = torch.optim.Adam(model.critic.parameters(), lr=3e-4)
    for _ in range(500):
        index = fit_index[torch.randint(len(fit_index), (256,), device=x.device)]
        with torch.no_grad():
            context = EC[index]
        value = model.critic(context).squeeze(-1).sigmoid()
        loss = F.mse_loss(value, returns[index])
        critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        critic_optimizer.step()
    optimizer = torch.optim.Adam([{'params': list(model.actor.parameters()) + [model.risk_gain, model.phi_adjustment], 'lr': 3e-4},
                                  {'params': list(model.critic.parameters()), 'lr': 3e-4}])
    Phi_returns = torch.from_numpy(behavior['Phi_reference_return']).cuda()
    advantage = returns - Phi_returns
    advantage = advantage / advantage[fit_index].std().clamp_min(1e-6)
    log = []
    updates = 0
    beta = 1.
    for epoch in range(8):
        for index in fit_index[torch.randperm(len(fit_index), device=x.device)].split(256):
            logits, values = model.from_encoded(EC[index], EL[index], EU[index], EA[index])
            logp = (logits / temperature).log_softmax(-1).gather(1, actions[index, None]).flatten()
            ratio = (logp - old[index]).exp()
            actor = -(ratio * advantage[index]).mean()
            penalty = F.kl_div((logits / temperature).log_softmax(-1), old_probability[index], reduction="batchmean")
            critic = F.mse_loss(values, returns[index])
            probability = (logits / temperature).softmax(-1)
            entropy = -(probability * (logits / temperature).log_softmax(-1)).sum(-1).mean()
            loss = actor + beta * penalty + .5 * critic - .001 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], .5)
            optimizer.step()
            updates += 1
        with torch.no_grad():
            current = torch.cat([model.from_encoded(EC[j:j + 256], EL[j:j + 256], EU[j:j + 256], EA[j:j + 256])[0] for j in range(0, len(x), 256)]) / temperature
            kl = float(F.kl_div(current[fit_index].log_softmax(-1), old_probability[fit_index], reduction='batchmean'))
        row = {'epoch': epoch + 1, 'actor_updates': updates, 'actor_loss': float(actor.detach()), 'value_loss': float(critic.detach()),
            'behavior_KL': kl, 'KL_penalty_beta': beta, 'KL_penalty': float(penalty.detach())}
        log.append(row)
        save_json(args.out / 'progress.json', row)
        print('option terminal PPO', json.dumps(row), flush=True)
        if kl > .02:
            break
    model.cpu().eval()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items() if not k.startswith(('actor.', 'critic.')) and k not in ('risk_gain', 'phi_adjustment'))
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
        'gamma': 1., 'lambda': 1., 'reward': 'fullNaturalNormal1/else0', 'PPO_clip': None, 'actor_objective': 'unclipped_ratio_plus_KL_penalty', 'KL_penalty_beta': beta, 'KL_target_for_next_batch': .01, 'next_batch_beta': beta / 2 if kl < .01 / 1.5 else beta * 2 if kl > .01 * 1.5 else beta, 'fixed_beta_within_this_batch': True, 'Phi_root_constant_baseline': True, 'new_Adam_for_new_onpolicy_batch': True, 'history': log,
        'scope': 'same real batch/initial weights/seed/lr/eight epochs/warm500; objective changed from clipping to fixedBeta1 KL penalty; no newly sampled games or frozen score', 'goal_complete': False})
    print('actual fixed-beta KL objective update complete', updates, sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'source', 'checkpoint'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    args = p.parse_args()
    assert len(args.seeds) == len(set(args.seeds)) == 8
    assert all(37000 <= seed < 37112 for seed in args.seeds)
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
