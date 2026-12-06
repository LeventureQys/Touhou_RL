"""Measure actual on-policy actor credit without changing any policy or optimizer."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1445_soft_risk_actor import SoftRiskActor, RISK
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SOURCES = [
    (Path('.tmp_v1446_soft_actor_terminal_ppo_20261201'), None),
    (Path('.tmp_v1460_soft_actor_round2_training_20261201'), Path('.tmp_v1462_soft_actor_round2_audit_20261201/verification.json')),
    (Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/training'), Path('.tmp_v1464_soft_actor_longrun_20261201/round-01/update-audit/verification.json')),
]


def group(logits):
    z = logits / .2
    return torch.where(torch.logsumexp(z[:, 1:], -1) > z[:, 0], z[:, 1:].argmax(-1) + 1, 0)


def inspect(source, proof_path, candidate):
    manifest = json.loads((source / 'manifest.json').read_text())
    assert sha256(source / 'behavior.npz') == manifest['behavior_sha256']
    if proof_path is None:
        proof_path = Path('.tmp_v1447_soft_actor_ppo_audit_20261201/verification.json')
    proof = json.loads(proof_path.read_text())
    assert proof['checkpoint_sha256'] == sha256(source / 'policy.ts')
    # Locate the actual behavior checkpoint by immutable identity, never by a
    # sampled return, development result, or candidate performance.
    possible = [Path('.tmp_v1445_soft_risk_actor_initial_20261201/initial.ts'),
                Path('.tmp_v1451_soft_actor_ppo_continuation_20261201/policy.ts'),
                Path('.tmp_v1460_soft_actor_round2_training_20261201/policy.ts')]
    checkpoint = next(p for p in possible if sha256(p) == manifest['checkpoint_sha256'])
    model = SoftRiskActor(RISK).eval()
    model.load_state_dict(torch.jit.load(str(checkpoint)).state_dict())
    names = ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active',
             'option', 'log_prob', 'value', 'terminal_return', 'seed')
    with np.load(source / 'behavior.npz', allow_pickle=False) as f:
        d = {k: f[k].copy() for k in names}
        if 'Phi_reference_return' in f:
            phi = f['Phi_reference_return'].copy()
        else:
            phi = np.empty(len(d['seed']), np.float32)
            for seed in np.unique(d['seed']):
                record = json.loads((Path('.tmp_v1414_phi_training_cohort_20261201/natural') / f'campaign-{seed}' / 'episode.json').read_text())
                assert record['seed'] == seed and 37000 <= seed < 37112
                phi[d['seed'] == seed] = float(record['normal_cleared'])
    active = np.flatnonzero(d['encoded_active'])
    assert len(active) and all(37000 <= s < 37112 for s in np.unique(d['seed']))
    root_adv = d['terminal_return'] - phi
    mc_adv = d['terminal_return'] - d['value']
    old_logits, new_logits = [], []
    with torch.inference_mode():
        for begin in range(0, len(active), 256):
            ids = active[begin:begin + 256]
            values = [torch.from_numpy(d[k][ids]) for k in names[:4]]
            old_logits.append(model.from_encoded(*values)[0])
            new_logits.append(candidate.from_encoded(*values)[0])
    a, b = torch.cat(old_logits), torch.cat(new_logits)
    actions = torch.from_numpy(d['option'][active]).long()
    error = float(((a / .2).log_softmax(-1).gather(1, actions[:, None]).flatten() - torch.from_numpy(d['log_prob'][active])).abs().max())
    assert error < 1e-4
    # Compare gradients on exactly the same actual sampled rows. This creates
    # no optimizer, performs no update, and cannot yield a capability claim.
    parameters = [p for n, p in model.named_parameters() if n.startswith('actor.') or n in ('risk_gain', 'phi_adjustment')]
    gradients = []
    losses = []
    for advantage in (root_adv, mc_adv):
        model.zero_grad(set_to_none=True)
        scale = max(float(advantage[active].std(ddof=1)), 1e-6)
        objective = 0.
        for begin in range(0, len(active), 256):
            ids = active[begin:begin + 256]
            logits = model.from_encoded(*[torch.from_numpy(d[k][ids]) for k in names[:4]])[0]
            logp = (logits / .2).log_softmax(-1).gather(1, torch.from_numpy(d['option'][ids]).long()[:, None]).flatten()
            loss = -(logp * torch.from_numpy(advantage[ids] / scale)).sum() / len(active)
            loss.backward(); objective += float(loss.detach())
        gradients.append(torch.cat([p.grad.flatten().clone() if p.grad is not None else torch.zeros_like(p).flatten() for p in parameters]))
        losses.append(objective)
    per_root = []
    for seed in np.unique(d['seed']):
        ids = active[d['seed'][active] == seed]
        per_root.append({'seed': int(seed), 'actual_active_decisions': len(ids),
                         'sampled_return': float(d['terminal_return'][ids[0]]) if len(ids) else None,
                         'Phi_return': float(phi[ids[0]]) if len(ids) else None,
                         'zero_root_advantage_decisions': int((root_adv[ids] == 0).sum())})
    prob = (a / .2).softmax(-1)[:, 0]
    margin = (a / .2)[:, 0] - torch.logsumexp((a / .2)[:, 1:], -1)
    return {'source': str(source), 'source_manifest_sha256': sha256(source / 'manifest.json'),
            'independent_update_audit_sha256': sha256(proof_path), 'behavior_checkpoint_sha256': sha256(checkpoint),
            'actual_active_decisions': len(active), 'zero_root_advantage_decisions': int((root_adv[active] == 0).sum()),
            'zero_MC_oldvalue_advantage_decisions': int((mc_adv[active] == 0).sum()),
            'root_advantage_gradient_norm': float(gradients[0].norm()), 'MC_oldvalue_gradient_norm': float(gradients[1].norm()),
            'gradient_cosine': float(torch.nn.functional.cosine_similarity(gradients[0], gradients[1], dim=0)),
            'oldvalue_MSE': float(np.mean((d['value'][active] - d['terminal_return'][active]) ** 2)),
            'Phi_probability_quantiles': torch.quantile(prob, torch.tensor([0., .1, .5, .9, 1.])).tolist(),
            'group_margin_abs_below_point1': int((margin.abs() < .1).sum()),
            'behavior_vs_current_group_changes': int((group(a) != group(b)).sum()),
            'maximum_behavior_logp_error': error, 'root_details': per_root,
            'actual_gradient_updates': 0, 'optimizer_created': False, 'new_native_samples': 0}


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    candidate = torch.jit.load(str(args.candidate)).eval()
    rows = [inspect(p, proof, candidate) for p, proof in SOURCES]
    save_json(args.out / 'verification.json', {'candidate_sha256': sha256(args.candidate), 'batches': rows,
        'fit_roots_only': True, 'actual_gradient_updates': 0, 'optimizer_created': False,
        'meaning': 'actual sampled credit and gradients diagnostic; no capability or new-training claim', 'goal_complete': False})
    print(json.dumps(rows), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    main(parser.parse_args())
