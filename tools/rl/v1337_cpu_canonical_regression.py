"""Reproduce the real support failure and verify frozen CPU canonical training."""
import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy
from tools.rl.v1335_cpu_canonical_binary import CPUCanonicalTrainingPolicy
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


def main(args):
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    source = Path('.tmp_v1325_preserved_binary_sampling_20261201')
    seed = Path('.tmp_v1305_selected_preservation_gate_20261201/policy.ts')
    initial = torch.jit.load(str(source / 'initial.ts')).eval()
    old = SparseBinaryCampaignPolicy(seed, binary_temperature=1.).eval()
    fixed = CPUCanonicalTrainingPolicy(seed, binary_temperature=1.).eval()
    old.load_state_dict(initial.state_dict())
    fixed.load_state_dict(initial.state_dict())
    fixed.configure_cpu_experts(source / 'initial.ts')
    assert fixed.state_dict().keys() == initial.state_dict().keys()
    old.cuda()
    fixed.cuda()
    path = source / 'sample/campaign-36720/trajectory.npz'
    row = json.loads(path.with_name('episode.json').read_text())
    assert sha256(path) == row['trajectory_sha256']
    with np.load(path, allow_pickle=False) as data:
        x = torch.from_numpy(data['features'][49152:49664].copy()).cuda()
        recorded = int(data['action'][49198])
    with torch.inference_mode():
        a = old(x)[0][46].log_softmax(-1)[recorded]
        b = fixed(x)[0][46].log_softmax(-1)[recorded]
        c = initial(x[46].cpu())[0].log_softmax(-1)[recorded]
    assert float(a) < -1e8 and abs(float(b) - float(c)) < 1e-6
    replay = Path('.tmp_v1327_winning_retention_data_20261201')
    meta = json.loads((replay / 'manifest.json').read_text())
    assert sha256(replay / 'retention.npz') == meta['retention_sha256']
    with np.load(replay / 'retention.npz', allow_pickle=False) as data:
        positive = np.flatnonzero(data['intervene'] > .5)[:64]
        inputs = torch.from_numpy(data['features'][positive].copy()).cuda()
        actions = torch.from_numpy(data['frozen_proposed_relative'][positive].argmax(-1)).cuda()
    values = torch.cat((x[46:47], inputs))
    selected = torch.cat((torch.tensor([recorded], device='cuda'), actions))
    fixed.zero_grad(set_to_none=True)
    logits, value = fixed(values)
    loss = -logits.log_softmax(-1).gather(-1, selected[:, None]).mean() + value.mean()
    loss.backward()
    gradients = {name: float(p.grad.norm()) for name, p in fixed.named_parameters() if p.grad is not None}
    assert sum(v for k, v in gradients.items() if k.startswith(('context.', 'classifier.'))) > 0
    assert sum(v for k, v in gradients.items() if k.startswith('critic.')) > 0
    assert all(p.grad is None for p in fixed.inner.parameters())
    assert all(p.device.type == 'cpu' and p.grad is None for p in fixed._canonical_cpu_experts.parameters())
    assert all(torch.equal(v.cpu(), initial.state_dict()[k]) for k, v in fixed.state_dict().items())
    save_json(args.out / 'verification.json', {
        'initial_checkpoint_sha256': sha256(source / 'initial.ts'), 'source_record_sha256': sha256(path.with_name('episode.json')),
        'old_cuda_action_log_probability': float(a), 'fixed_cuda_action_log_probability': float(b),
        'original_cpu_action_log_probability': float(c), 'backward_real_rows': len(values),
        'gradient_norms': gradients, 'frozen_experts_without_gradients': True,
        'canonical_experts_remained_cpu': True, 'all_parameters_unchanged': True,
        'actual_optimizer_steps': 0,
        'scope': 'actual recorded36720/49198 support failure plus real positive retention states; restores CPU frozen support and verifies backward, no SGD or final ability claim',
    })
    print('real CPU canonical boundary regression passed, gradients valid, no optimizer steps', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
