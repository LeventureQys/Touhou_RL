"""Measure common score shifts and state-dependent relative action signals on real fit data."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1492_raw_state_actor import RawStateActor, BASE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

TRAINING = Path('.tmp_v1493_raw_group_advantage_training_20261201')
AUDIT = Path('.tmp_v1495_raw_actor_training_completion_20261201/update-audit/verification.json')


def group(logits):
    z = logits / .2
    return torch.where(torch.logsumexp(z[:, 1:], -1) > z[:, 0], z[:, 1:].argmax(-1) + 1, 0)


def main(args):
    args.out.mkdir(exist_ok=False); shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1); torch.backends.cuda.matmul.allow_tf32 = False
    audit = json.loads(AUDIT.read_text()); meta = json.loads((TRAINING / 'manifest.json').read_text())
    assert sha256(TRAINING / 'policy.ts') == audit['checkpoint_sha256']
    assert sha256(TRAINING / 'behavior.npz') == meta['behavior_sha256']
    with np.load(TRAINING / 'behavior.npz', allow_pickle=False) as f:
        keys = ('encoded_context', 'encoded_local', 'encoded_utility', 'encoded_active')
        data = {k: f[k].copy() for k in keys}
        seeds = f['seed'].copy()
    assert set(np.unique(seeds)) == {37000, 37001, 37003, 37016}
    ids = np.flatnonzero(data['encoded_active'])
    model = RawStateActor(BASE).eval()
    model.load_state_dict(torch.jit.load(str(TRAINING / 'policy.ts')).state_dict())
    model.cuda()
    common, relative, centered, selected = [], [], [], []
    changed_gate = changed_option = 0
    with torch.inference_mode():
        for start in range(0, len(ids), 256):
            ix = ids[start:start + 256]
            c, local, utility, active = [torch.from_numpy(data[k][ix]).cuda() for k in keys]
            raw = c[:, 66:].unsqueeze(1).expand(-1, 37, -1)
            residual = model.actor(torch.cat((raw, local), -1)).squeeze(-1)
            base = model.base.from_encoded(c[:, :66], local, utility, active)[0]
            new = base + residual
            common.append(residual.mean(-1).cpu())
            relative.append((residual[:, 0] - residual[:, 1:].mean(-1)).cpu())
            centered.append(residual.std(-1).cpu())
            changed_option += int((group(base) != group(new)).sum())
            changed_gate += int(((group(base) > 0) != (group(new) > 0)).sum())
    common = torch.cat(common); relative = torch.cat(relative); centered = torch.cat(centered)
    # Differentiate the NEW residual only. Shared changes to all37 scores are
    # mathematically irrelevant to softmax and to the grouped decision rule.
    chosen = ids[np.linspace(0, len(ids) - 1, 64).astype(np.int64)]
    raw = torch.from_numpy(data['encoded_context'][chosen, 66:]).cuda().requires_grad_()
    local = torch.from_numpy(data['encoded_local'][chosen]).cuda()
    residual = model.actor(torch.cat((raw[:, None, :].expand(-1, 37, -1), local), -1)).squeeze(-1)
    common_grad = torch.autograd.grad(residual.mean(-1).sum(), raw, retain_graph=True)[0]
    gate_grad = torch.autograd.grad((residual[:, 0] - residual[:, 1:].mean(-1)).sum(), raw)[0]
    record = {'checkpoint_sha256': audit['checkpoint_sha256'], 'actual_active_fit_inputs': len(ids),
        'common_score_shift_RMS': float(common.square().mean().sqrt()),
        'Phi_minus_mean_correction_residual_RMS': float(relative.square().mean().sqrt()),
        'mean_within_state_option_residual_std': float(centered.mean()),
        'grouped_option_changes_from_frozen_base': changed_option, 'group_gate_changes_from_frozen_base': changed_gate,
        'common_state_gradient_norm_mean_64_actual_inputs': float(common_grad.norm(dim=-1).mean()),
        'relative_gate_state_gradient_norm_mean_64_actual_inputs': float(gate_grad.norm(dim=-1).mean()),
        'last_common_bias': float(model.actor[-1].bias.detach()),
        'actual_gradient_updates': 0, 'new_native_games': 0, 'optimizer_created': False,
        'meaning': 'actual raw actor score and gradient diagnostic, not proof of the only failure cause or a new policy score',
        'goal_complete': False}
    save_json(args.out / 'verification.json', record)
    print(json.dumps(record), flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__); p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
