"""Measure clipped policy-gradient saturation on actual audited on-policy decisions."""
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


def inspect(folder):
    source = folder / 'training'
    manifest = json.loads((source / 'manifest.json').read_text())
    proof = json.loads((folder / 'update-audit/verification.json').read_text())
    assert sha256(source / 'policy.ts') == proof['checkpoint_sha256']
    assert sha256(source / 'behavior.npz') == manifest['behavior_sha256']
    assert all(37000 <= row['seed'] < 37112 for row in manifest['sources'])
    model = SoftRiskActor(RISK).eval()
    model.load_state_dict(torch.jit.load(str(source / 'policy.ts')).state_dict())
    keys = ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active', 'option', 'log_prob', 'terminal_return', 'Phi_reference_return')
    with np.load(source / 'behavior.npz', allow_pickle=False) as data:
        d = {key: data[key].copy() for key in keys}
    ids = np.flatnonzero(d['encoded_active'])
    adv = d['terminal_return'] - d['Phi_reference_return']
    adv /= max(float(adv[ids].std(ddof=1)), 1e-6)
    ratio_parts = []
    with torch.inference_mode():
        for begin in range(0, len(ids), 256):
            ix = ids[begin:begin + 256]
            logits = model.from_encoded(*[torch.from_numpy(d[key][ix]) for key in keys[:4]])[0]
            logp = (logits / manifest['sampling_temperature']).log_softmax(-1).gather(1, torch.from_numpy(d['option'][ix]).long()[:, None]).flatten()
            ratio_parts.append((logp - torch.from_numpy(d['log_prob'][ix])).exp().numpy())
    ratio = np.concatenate(ratio_parts); a = adv[ids]; option = d['option'][ids]
    saturated = ((a > 0) & (ratio > 1.2)) | ((a < 0) & (ratio < .8))
    groups = []
    for positive in (False, True):
        for correction in (False, True):
            select = ((a > 0) if positive else (a < 0)) & ((option > 0) if correction else (option == 0))
            groups.append({'positive_advantage': positive, 'corrective_option': correction, 'actual_rows': int(select.sum()),
                'clipped_reward_gradient_rows': int(saturated[select].sum()),
                'ratio_quantiles': np.quantile(ratio[select], [0., .1, .5, .9, 1.]).tolist() if select.any() else []})
    params = [p for n, p in model.named_parameters() if n.startswith('actor.') or n in ('risk_gain', 'phi_adjustment')]
    gradients = []
    for clipped in (True, False):
        model.zero_grad(set_to_none=True)
        for begin in range(0, len(ids), 256):
            ix = ids[begin:begin + 256]
            logits = model.from_encoded(*[torch.from_numpy(d[key][ix]) for key in keys[:4]])[0]
            logp = (logits / manifest['sampling_temperature']).log_softmax(-1).gather(1, torch.from_numpy(d['option'][ix]).long()[:, None]).flatten()
            rr = (logp - torch.from_numpy(d['log_prob'][ix])).exp()
            advantage = torch.from_numpy(adv[ix])
            objective = torch.minimum(rr * advantage, rr.clamp(.8, 1.2) * advantage) if clipped else rr * advantage
            (-objective.sum() / len(ids)).backward()
        gradients.append(torch.cat([p.grad.flatten() if p.grad is not None else torch.zeros_like(p).flatten() for p in params]).clone())
    return {'folder': str(folder), 'checkpoint_sha256': proof['checkpoint_sha256'], 'independent_audit_sha256': sha256(folder / 'update-audit/verification.json'),
        'actual_active_rows': len(ids), 'groups': groups, 'clipped_gradient_norm': float(gradients[0].norm()),
        'unclipped_gradient_norm': float(gradients[1].norm()), 'gradient_cosine': float(torch.nn.functional.cosine_similarity(gradients[0], gradients[1], dim=0)),
        'actual_gradient_updates': 0, 'optimizer_created': False, 'new_native_games': 0}


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    base = Path('.tmp_v1464_soft_actor_longrun_20261201')
    rows = [inspect(base / name) for name in ('round-01', 'round-03')]
    save_json(args.out / 'verification.json', {'batches': rows, 'goal_complete': False,
        'meaning': 'measured policy-gradient saturation, no changed policy or capability evidence'})
    print(json.dumps(rows), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
