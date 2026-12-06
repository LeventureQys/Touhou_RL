"""Continuing real fullNormal PPO on explicit training-only option cohorts."""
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
from tools.rl.v1346_temporal_option_policy import TemporalOptionPolicy
from tools.rl.v1349_temporal_option_audit import audit
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def audit_one(job):
    return audit(Path(job[0]), Path(job[1]), Path(job[2]))


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    torch.manual_seed(1356)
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
    if len({row['normal_cleared'] for row in rows}) < 2:
        save_json(args.out / 'no_outcome_diversity.json', {'actual_updates': 0, 'reason': 'all native terminal returns equal', 'goal_complete': False})
        return
    model = TemporalOptionPolicy(REFERENCE).eval()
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
    behavior['prior'] = np.stack(prior)
    np.savez_compressed(args.out / 'behavior.npz', **behavior)
    save_json(args.out / 'manifest.json', {'checkpoint_sha256': identity, 'behavior_sha256': sha256(args.out / 'behavior.npz'),
        'source_results_sha256': sha256(args.source / 'results.json'), 'sources': provenance, 'sampling_temperature': temperature,
        'physical_decisions': sum(r['decisions'] for r in checks), 'option_decisions': len(prior),
        'label_scope': 'real natural fullNormal terminal1/else0; only actual sampled option boundaries, no locked rows as extra decisions',
        'validation_development_final_excluded': True, 'goal_complete': False})
    initial = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.cuda().train()
    x, p, actions, old, old_value, returns = [torch.from_numpy(behavior[key]).cuda() for key in ('features', 'prior', 'option', 'log_prob', 'value', 'terminal_return')]
    with torch.no_grad():
        before = torch.cat([model.option_logits(x[j:j + 256], p[j:j + 256])[0] for j in range(0, len(x), 256)]) / temperature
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
        index = torch.randint(len(x), (256,), device=x.device)
        with torch.no_grad():
            context = model.context(x[index].index_select(-1, model.context_indices).clamp(-16., 16.))
        value = model.critic(context).squeeze(-1).sigmoid()
        loss = F.mse_loss(value, returns[index])
        critic_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        critic_optimizer.step()
    dataset = Path('.tmp_v1342_counterfactual_dataset_20261201')
    metadata = json.loads((dataset / 'manifest.json').read_text())
    assert sha256(dataset / 'counterfactuals.npz') == metadata['counterfactuals_sha256']
    fit = np.array([q['seed'] < 36668 for q in metadata['queries']])
    with np.load(dataset / 'counterfactuals.npz', allow_pickle=False) as data:
        cx, cp, score = [data[key][fit].copy() for key in ('features', 'frozen_reference_logits', 'native_scores')]
    fatal = -score[..., 3]
    labels = np.stack((fatal >= 4, fatal >= 16, (score[..., 1] == 0) & (score[..., 2] == 0)), -1).astype(np.float32)
    cx, cp, cy = [torch.from_numpy(v).cuda() for v in (cx, cp, labels)]
    optimizer = torch.optim.Adam([{'params': list(model.context.parameters()) + list(model.scorer.parameters()), 'lr': 1e-5},
                                  {'params': list(model.critic.parameters()), 'lr': 3e-4}])
    advantage = returns - old_value
    advantage = (advantage - advantage.mean()) / advantage.std().clamp_min(1e-6)
    log = []
    updates = 0
    for epoch in range(8):
        for index in torch.randperm(len(x), device=x.device).split(256):
            logits, values = model.option_logits(x[index], p[index])
            logp = (logits / temperature).log_softmax(-1).gather(1, actions[index, None]).flatten()
            ratio = (logp - old[index]).exp()
            actor = -torch.minimum(ratio * advantage[index], ratio.clamp(.9, 1.1) * advantage[index]).mean()
            critic = F.mse_loss(values, returns[index])
            ci = torch.randint(len(cx), (128,), device=x.device)
            heads, _ = model.predict_heads(cx[ci], cp[ci])
            survival = F.binary_cross_entropy_with_logits(heads[..., :3], cy[ci])
            probability = (logits / temperature).softmax(-1)
            entropy = -(probability * (logits / temperature).log_softmax(-1)).sum(-1).mean()
            loss = actor + .5 * critic + .1 * survival - .001 * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([v for v in model.parameters() if v.requires_grad], .5)
            optimizer.step()
            updates += 1
        with torch.no_grad():
            current = torch.cat([model.option_logits(x[j:j + 256], p[j:j + 256])[0] for j in range(0, len(x), 256)]) / temperature
            kl = float(F.kl_div(current.log_softmax(-1), old_probability, reduction='batchmean'))
        row = {'epoch': epoch + 1, 'actor_updates': updates, 'actor_loss': float(actor.detach()), 'value_loss': float(critic.detach()),
            'survival_loss': float(survival.detach()), 'behavior_KL': kl}
        log.append(row)
        save_json(args.out / 'progress.json', row)
        print('option terminal PPO', json.dumps(row), flush=True)
        if kl > .02:
            break
    model.cpu().eval()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in initial.items() if k.startswith('reference.'))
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
        'frozen_reference_equal': True, 'python_jit_actual_inputs_equal': count, 'changed_greedy_options_on_behavior': mismatch,
        'gamma': 1., 'lambda': 1., 'reward': 'fullNaturalNormal1/else0', 'history': log,
        'scope': 'actual PPO updates, no new frozen fullNormal score yet; not development or final acceptance', 'goal_complete': False})
    print('actual temporal option PPO complete', updates, sha256(args.out / 'policy.ts'), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('out', 'source', 'checkpoint'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', required=True)
    args = p.parse_args()
    assert len(args.seeds) == len(set(args.seeds)) == 8
    assert all(36740 <= seed < 38000 for seed in args.seeds)
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
