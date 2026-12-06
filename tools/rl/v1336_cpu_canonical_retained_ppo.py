"""Retained real PPO with canonical CPU frozen expert near ties and CUDA heads."""
import argparse
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch.distributions import Categorical
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy
from tools.rl.v1335_cpu_canonical_binary import CPUCanonicalTrainingPolicy
from tools.rl.v1328_bounded_frozen_evaluation import evaluate
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCE = Path('.tmp_v1325_preserved_binary_sampling_20261201')
GROUP = Path('.tmp_v1326_preserved_binary_cohort_audit_20261201')
REPLAY = Path('.tmp_v1327_winning_retention_data_20261201')
SEED = Path('.tmp_v1305_selected_preservation_gate_20261201/policy.ts')


def main(args):
    args.out.mkdir(exist_ok=False)
    for path in (Path(__file__), ROOT / 'tools/rl/v1320_sparse_binary_policy.py',
                 ROOT / 'tools/rl/v1332_retained_ppo_update_audit.py', ROOT / 'tools/rl/v1335_cpu_canonical_binary.py'):
        shutil.copy2(path, args.out / path.name)
    torch.set_num_threads(1)
    torch.manual_seed(1331)
    torch.backends.cuda.matmul.allow_tf32 = False
    save_json(args.out / 'waiting_plan.json', {
        'source': str(SOURCE), 'exact_group_audit': str(GROUP), 'retention': str(REPLAY),
        'reward_objective': 'full_clear_probability', 'actor_lr': .000001, 'critic_lr': .0003,
        'retention_signed_margin': .25, 'scope': 'waiting is not SGD; require complete real16 source audit and current-student complete-win retention before updating',
    })
    deadline = time.monotonic() + 21600
    while not (GROUP / 'verification.json').exists() or not (REPLAY / 'manifest.json').exists():
        for folder in (SOURCE, REPLAY):
            if (folder / 'execution_failure.json').exists():
                raise RuntimeError(f'required actual input failed: {folder}')
        if time.monotonic() > deadline:
            raise TimeoutError('complete exact source behavior audit and actual winning retention required')
        time.sleep(10)
    while True:
        available = int(next(line.split()[1] for line in Path('/proc/meminfo').read_text().splitlines()
                             if line.startswith('MemAvailable:'))) * 1024
        if available >= 8 * 1024 ** 3:
            break
        if time.monotonic() > deadline:
            raise TimeoutError('8GiB host memory required before full on-policy materialization')
        time.sleep(10)
    source_plan = json.loads((SOURCE / 'plan.json').read_text())
    grouped = json.loads((GROUP / 'verification.json').read_text())
    retained = json.loads((REPLAY / 'manifest.json').read_text())
    initial_path = SOURCE / 'initial.ts'
    identity = sha256(initial_path)
    assert identity == source_plan['initial_checkpoint_sha256'] == grouped['checkpoint_sha256'] == retained['initial_checkpoint_sha256']
    assert source_plan['training_roots'] == list(range(36716, 36732))
    assert grouped['maximum_log_probability_error'] < 1e-4
    assert retained['seed_checkpoint_sha256'] == sha256(SEED)
    assert sha256(REPLAY / 'retention.npz') == retained['retention_sha256']
    actor = CPUCanonicalTrainingPolicy(SEED, binary_temperature=1.).eval()
    initial = torch.jit.load(str(initial_path)).eval()
    actor.load_state_dict(initial.state_dict())
    actor.configure_cpu_experts(initial_path)
    assert actor.state_dict().keys() == initial.state_dict().keys()
    before = {name: value.detach().clone() for name, value in actor.state_dict().items()}
    shutil.copy2(initial_path, args.out / 'initial.ts')
    records, collected, targets = [], {key: [] for key in ('features', 'action', 'log_prob', 'value', 'stochastic')}, []
    checked_rows = {row['seed']: row for row in grouped['episodes']}
    for seed in source_plan['training_roots']:
        folder = SOURCE / 'sample' / f'campaign-{seed}'
        row = json.loads((folder / 'episode.json').read_text())
        assert sha256(folder / 'episode.json') == checked_rows[seed]['record_sha256']
        assert sha256(folder / 'trajectory.npz') == row['trajectory_sha256']
        assert row['end'] != 'frame_cap' and row['bootstrap'] == 0. and row['checkpoint_sha256'] == identity
        with np.load(folder / 'trajectory.npz', allow_pickle=False) as data:
            for name in collected:
                collected[name].append(data[name].copy())
        targets.append(np.full(row['decisions'], float(row['normal_cleared']), np.float32))
        records.append({'seed': seed, 'source': str(folder), 'record_sha256': sha256(folder / 'episode.json')})
    arrays = {name: np.concatenate(parts) for name, parts in collected.items()}
    del collected
    target_cpu = np.concatenate(targets)
    actor.cuda()
    batch = {name: torch.from_numpy(values).cuda() for name, values in arrays.items()}
    del arrays
    x, actions, old, mask = batch['features'], batch['action'].long(), batch['log_prob'], batch['stochastic'].bool()
    target = torch.from_numpy(target_cpu).cuda()
    advantage = target - batch['value']
    advantage = (advantage - advantage[mask].mean()) / advantage[mask].std().clamp_min(1e-6)
    prior_parts, maximum, sampled = [], 0., 0
    with torch.no_grad():
        for begin in range(0, len(x), 512):
            logits, value = actor(x[begin:begin + 512])
            active = mask[begin:begin + 512]
            logp = logits.log_softmax(-1).gather(-1, actions[begin:begin + 512, None]).squeeze(-1)
            assert float((value - batch['value'][begin:begin + 512]).abs().max()) < 1e-5
            if bool(active.any()):
                maximum = max(maximum, float((logp[active] - old[begin:begin + 512][active]).abs().max()))
                sampled += int(active.sum())
            prior_parts.append(logits.softmax(-1))
    save_json(args.out / 'onpolicy_gpu_verification.json', {
        'checkpoint_sha256': identity, 'actual_native_decisions': len(x),
        'actual_stochastic_probabilities_checked': sampled, 'maximum_cuda_log_probability_error': maximum,
        'all_checked_before_update': True, 'source_cohort_audit_sha256': sha256(GROUP / 'verification.json'),
        'scope': 'actual CUDA trainable heads with CPU canonical frozen expert near ties; unchanged original1e-4 probability gate before any SGD',
    })
    assert maximum < 1e-4, maximum
    prior = torch.cat(prior_parts)
    del prior_parts
    with np.load(REPLAY / 'retention.npz', allow_pickle=False) as data:
        rx = torch.from_numpy(data['features'].copy()).cuda()
        ry = torch.from_numpy(data['intervene'].copy()).cuda()
        rp = torch.from_numpy(data['frozen_prior_logits'].copy()).cuda()
        rr = torch.from_numpy(data['frozen_proposed_relative'].copy()).cuda()
    pos, neg = torch.nonzero(ry > .5).flatten(), torch.nonzero(ry < .5).flatten()
    cutoff, margin = float(actor.gate_cutoff), .25
    def replay_scores():
        with torch.no_grad():
            return torch.cat([actor.classifier(torch.cat((actor.context(rx[i:i + 1024], rp[i:i + 1024]), rr[i:i + 1024]), -1)).squeeze(-1)
                              for i in range(0, len(rx), 1024)])
    def retention_record(score):
        return {'positive_false_negatives': int((score[pos] <= cutoff).sum()),
                'negative_false_positives': int((score[neg] > cutoff).sum()),
                'minimum_positive_margin': float(score[pos].min() - cutoff),
                'minimum_negative_margin': float(cutoff - score[neg].max())}
    score = replay_scores()
    hard_pos = pos[score[pos].topk(min(128, len(pos)), largest=False).indices]
    hard_neg = neg[score[neg].topk(min(512, len(neg))).indices]
    save_json(args.out / 'plan.json', {
        'initial_checkpoint_sha256': identity, 'seed_checkpoint_sha256': sha256(SEED),
        'source_cohort_audit_sha256': sha256(GROUP / 'verification.json'),
        'retention_manifest_sha256': sha256(REPLAY / 'manifest.json'),
        'frozen_cpu_canonicalization_source_sha256': sha256(ROOT / 'tools/rl/v1335_cpu_canonical_binary.py'),
        'training_executor': 'original CPU frozen expert arithmetic at near ties, CUDA trainable gate/value; original Sparse1320 CPU export unchanged',
        'source_records': records, 'reward_objective': 'full_clear_probability', 'gamma': 1., 'gae_lambda': 1.,
        'optimizer_restart': True, 'actor_lr': .000001, 'critic_lr': .0003,
        'retention_weight': 1., 'signed_retention_margin': margin, 'baseline_retention': retention_record(score),
        'anchor_reference': 'cached initial frozen probability on all actual current source inputs',
        'scope': 'new16 actual on-policy full Normal outcomes plus explicitly audited training-only teacher/current-win retention; no heldout gradients',
    })
    optimizer = torch.optim.AdamW([
        {'params': list(actor.context.parameters()) + list(actor.classifier.parameters()), 'lr': .000001},
        {'params': list(actor.value_context.parameters()) + list(actor.critic.parameters()), 'lr': .0003},
    ], weight_decay=.001)
    stats, steps = [], 0
    for epoch in range(3):
        for cpu_indices in torch.randperm(len(x)).split(512):
            index = cpu_indices.cuda()
            logits, values = actor(x[index])
            distribution = Categorical(logits=logits)
            active = mask[index]
            if bool(active.any()):
                ratio = (distribution.log_prob(actions[index])[active] - old[index][active]).exp()
                policy = -torch.minimum(ratio * advantage[index][active], ratio.clamp(.9, 1.1) * advantage[index][active]).mean()
                anchor = F.kl_div(logits[active].log_softmax(-1), prior[index][active], reduction='batchmean')
                entropy = distribution.entropy()[active].mean()
            else:
                policy = logits.sum() * 0
                anchor, entropy = policy, policy
            pi = torch.cat((pos[torch.randint(len(pos), (64,), device='cuda')], hard_pos[:16],
                            hard_pos[torch.randint(len(hard_pos), (64,), device='cuda')]))
            ni = torch.cat((neg[torch.randint(len(neg), (64,), device='cuda')], hard_neg[:16],
                            hard_neg[torch.randint(len(hard_neg), (256,), device='cuda')]))
            ri = torch.cat((pi, ni))
            score = actor.classifier(torch.cat((actor.context(rx[ri], rp[ri]), rr[ri]), -1)).squeeze(-1)
            positive_hinge = F.relu(margin - (score[:len(pi)] - cutoff))
            negative_hinge = F.relu(margin + score[len(pi):] - cutoff)
            retention = positive_hinge.mean() + negative_hinge.mean() + .5 * torch.cat((positive_hinge, negative_hinge)).amax()
            value_loss = F.smooth_l1_loss(values, target[index])
            loss = policy + .5 * value_loss + .03 * anchor - .001 * entropy + retention
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_([p for p in actor.parameters() if p.requires_grad], .5)
            optimizer.step()
            steps += 1
            stats.append((float(policy.detach()), float(value_loss.detach()), float(anchor.detach()), float(retention.detach())))
            if steps % 256 == 0:
                checked = replay_scores()
                hard_pos = pos[checked[pos].topk(min(128, len(pos)), largest=False).indices]
                hard_neg = neg[checked[neg].topk(min(512, len(neg))).indices]
                save_json(args.out / 'progress.json', {'actual_optimizer_steps': steps, 'epoch': epoch, **retention_record(checked)})
                print('real retained terminal PPO', steps, retention_record(checked), flush=True)
            if steps % 1024 == 0:
                torch.save({'model': {k: v.detach().cpu().clone() for k, v in actor.state_dict().items()},
                    'optimizer': optimizer.state_dict(), 'steps': steps, 'scope': 'partial real SGD snapshot; not final export/evaluation'},
                    args.out / f'checkpoint-step-{steps}.pt')
    final_retention = retention_record(replay_scores())
    weights = {name: value.detach().cpu().clone() for name, value in actor.state_dict().items()}
    assert all(torch.equal(value, before[name]) for name, value in weights.items() if name.startswith(('base.', 'inner.')))
    assert {int(state['step']) for state in optimizer.state_dict()['state'].values()} == {steps}
    torch.save({'model': weights, 'optimizer': optimizer.state_dict(), 'steps': steps,
                'plan_sha256': sha256(args.out / 'plan.json')}, args.out / 'optimizer.pt')
    cpu = SparseBinaryCampaignPolicy(SEED, binary_temperature=1.).eval()
    cpu.load_state_dict(weights)
    checkpoint = args.out / 'policy.ts'
    torch.jit.script(cpu).save(str(checkpoint))
    means = np.mean(stats, axis=0)
    save_json(args.out / 'update.json', {'checkpoint_sha256': sha256(checkpoint),
        'metrics': {'optimizer_steps': steps, 'native_decisions': len(x), 'stochastic_on_policy_decisions': sampled,
                    'policy_loss': float(means[0]), 'critic_loss': float(means[1]), 'anchor_kl': float(means[2]),
                    'retention_loss': float(means[3]), 'reward_objective': 'full_clear_probability',
                    'optimization_device': 'cuda:0', 'gamma': 1., 'gae_lambda': 1.},
        'all_frozen_expert_tensors_equal': True, 'final_cached_retention': final_retention, 'goal_complete': False})
    del actor, optimizer, batch, x, rx, rp, rr, ry, prior, values, logits, loss, score, checked
    torch.cuda.empty_cache()
    from tools.rl.v1332_retained_ppo_update_audit import audit_saved
    valid = audit_saved(args.out, args.out / 'update-audit')
    if not valid:
        save_json(args.out / 'retention_rejected.json', {'native_started': False, 'goal_complete': False})
        return 2
    evaluate(checkpoint, args.out / 'evaluation', 15)
    return 0


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    try:
        sys.exit(main(args))
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
