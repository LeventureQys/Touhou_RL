"""Compare actual forward/backward arithmetic and CUDA latency before adoption."""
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
from tools.rl.v1315_trainable_binary_policy import TrainableBinaryCampaignPolicy
from tools.rl.v1320_sparse_binary_policy import SparseBinaryCampaignPolicy
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256

SEED = Path('.tmp_v1293_incremental_campaign_gate_20261201/candidate-1/policy.ts')
CHECKPOINT = Path('.tmp_v1316_trainable_binary_ppo_20261201/policy.ts')
SOURCE = Path('.tmp_v1301_binary_campaign_ppo_20261201/sample/campaign-36702')


def measured(model, inputs, iterations=12):
    with torch.no_grad():
        for _ in range(2):
            model(inputs)
        torch.cuda.synchronize()
        started = time.perf_counter()
        for _ in range(iterations):
            model(inputs)
        torch.cuda.synchronize()
    return (time.perf_counter() - started) / iterations


def main(args):
    args.out.mkdir(exist_ok=False)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    for path in (Path(__file__), ROOT / 'tools/rl/v1320_sparse_binary_policy.py'):
        shutil.copy2(path, args.out / path.name)
    record = json.loads((SOURCE / 'episode.json').read_text())
    assert sha256(SOURCE / 'trajectory.npz') == record['trajectory_sha256']
    saved = torch.jit.load(str(CHECKPOINT)).eval()
    old = TrainableBinaryCampaignPolicy(SEED).eval()
    new = SparseBinaryCampaignPolicy(SEED).eval()
    old.load_state_dict(saved.state_dict())
    new.load_state_dict(saved.state_dict())
    with np.load(SOURCE / 'trajectory.npz', allow_pickle=False) as data:
        source_x = data['features']
        indices = np.unique(np.r_[np.linspace(0, len(source_x) - 1, 16384).astype(int),
                                  np.linspace(0, len(source_x) - 1, 8192).astype(int)])
        x = torch.from_numpy(source_x[indices].copy())
        actions = torch.from_numpy(data['action'][indices].copy()).long()
    del source_x
    scripted = torch.jit.script(new)
    scripted.save(str(args.out / 'equivalent_policy.ts'))
    tested = 0
    with torch.no_grad():
        for values in x.split(256):
            a, av = old(values)
            b, bv = new(values)
            c, cv = scripted(values)
            assert torch.equal(a, b) and torch.equal(av, bv)
            assert torch.equal(a, c) and torch.equal(av, cv)
            tested += len(values)
    old.cuda()
    new.cuda()
    maximum = 0.0
    boundary_batch = None
    active_inputs, active_actions = [], []
    boundary_count = 0
    with torch.no_grad():
        for begin in range(0, len(x), 512):
            values = x[begin:begin + 512].cuda()
            a, av = old(values)
            b, bv = new(values)
            assert torch.equal(a, b) and torch.equal(av, bv)
            maximum = max(maximum, float((a - b).abs().max()))
            prior, proposed, relative, score = old.components(values)
            pa, pb = prior.topk(2, dim=-1).values, proposed.topk(2, dim=-1).values
            boundary = ((pa[:, 0] - pa[:, 1] < 1e-4)
                        | (pb[:, 0] - pb[:, 1] < 1e-4)
                        | ((score.sigmoid() - old.seed_threshold).abs() < 1e-4))
            boundary_count += int(boundary.sum())
            if boundary_batch is None and bool(boundary.any()):
                boundary_batch = values[boundary][:1].clone()
            active = old.inner.active(values) & (prior.argmax(-1) != proposed.argmax(-1))
            if bool(active.any()):
                active_inputs.append(values[active][:64].clone())
                active_actions.append(actions[begin:begin + 512][active.cpu()][:64].cuda())
    save_json(args.out / 'forward_checks.json', {
        'actual_rows': tested, 'boundary_rows': boundary_count,
        'actual_active_choice_rows': sum(len(v) for v in active_inputs),
        'cpu_jit_cuda_forward_equal': True,
        'scope': 'forward checks only; backward and timing not yet validated',
    })
    assert boundary_batch is not None and active_inputs
    actual_x = torch.cat(active_inputs)[:64]
    actual_actions = torch.cat(active_actions)[:64]
    mixed = torch.cat((boundary_batch, actual_x), dim=0)
    selected = torch.cat((torch.zeros(1, dtype=torch.long, device='cuda'), actual_actions))
    gradients = []
    for model in (old, new):
        model.zero_grad(set_to_none=True)
        logits, value = model(mixed)
        loss = -logits.log_softmax(-1).gather(-1, selected[:, None]).mean() + value.square().mean()
        loss.backward()
        result = {name: p.grad.detach().clone() for name, p in model.named_parameters() if p.grad is not None}
        assert any(name.startswith(('context.', 'classifier.')) and bool(g.abs().sum() > 0) for name, g in result.items())
        assert any(name.startswith('critic.') and bool(g.abs().sum() > 0) for name, g in result.items())
        assert all(p.grad is None for p in model.inner.parameters())
        gradients.append(result)
    assert gradients[0].keys() == gradients[1].keys()
    maximum_gradient_difference = max(float((value - gradients[1][name]).abs().max()) for name, value in gradients[0].items())
    assert maximum_gradient_difference == 0.0
    benchmark_x = x[-512:].cuda()
    old_seconds = measured(old, benchmark_x)
    new_seconds = measured(new, benchmark_x)
    assert all(torch.equal(p.cpu(), saved.state_dict()[name]) for name, p in new.state_dict().items())
    save_json(args.out / 'verification.json', {
        'checkpoint_sha256': sha256(CHECKPOINT), 'source_record_sha256': sha256(SOURCE / 'episode.json'),
        'source_trajectory_sha256': record['trajectory_sha256'], 'cpu_actual_rows': tested,
        'cuda_actual_rows': len(x), 'canonical_boundary_rows': boundary_count,
        'python_jit_output_bitwise_equal': True, 'cuda_output_bitwise_equal': True,
        'maximum_cuda_logit_difference': maximum,
        'backward_actual_rows': len(mixed), 'maximum_gradient_difference': maximum_gradient_difference,
        'frozen_expert_gradients_absent': True, 'all_parameter_tensors_unchanged': True,
        'cuda512_old_seconds': old_seconds, 'cuda512_sparse_seconds': new_seconds,
        'measured_forward_speedup': old_seconds / new_seconds,
        'scope': 'actual existing native training observations; forward/backward numerical and latency verification only, no new SGD or native ability score; no running source or checkpoint modified',
    })
    print('sparse binary arithmetic audited', tested, 'rows; speedup', old_seconds / new_seconds, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    main(parser.parse_args())
