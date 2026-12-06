"""Train the same deployable West8 gate with observed 6B resource supervision."""

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v904_logic_learning import save_json
from tools.rl.v1533_diverse_gate import WestGate
from tools.rl.v1542_west8_expanded_fit import UPDATES
from touhou_rl.training_arena.logic import sha256


def main(fit, resource, out):
    torch.manual_seed(1542)
    torch.set_num_threads(1)
    p = json.loads((fit / 'protocol.json').read_text())
    fit_proof = json.loads((fit / 'verification.json').read_text())
    targets = json.loads((resource / 'verification.json').read_text())
    path = resource / 'measured_pairs_with_resources.npz'
    anchors_path = fit / 'winning_anchors.npz'
    assert targets['dataset_sha256'] == sha256(path)
    assert targets['source_pairs_sha256'] == fit_proof['data_sha256'] == sha256(fit / 'measured_pairs.npz')
    assert fit_proof['anchor_sha256'] == sha256(anchors_path)
    with np.load(path, allow_pickle=False) as z:
        x = torch.from_numpy(z['features'])
        delta = torch.from_numpy(z['delta'] + 1)
        train = torch.from_numpy(z['gradient_allowed'])
        avail = torch.from_numpy(z['resource_gradient_allowed'])
        r_seed = z['seed']
        y = torch.from_numpy(z['entry6B_resource_delta'])[avail] / torch.tensor([2., 3., 2.])
    with np.load(anchors_path, allow_pickle=False) as a:
        anchors, anchor_roots = torch.from_numpy(a['context']), set(a['seed'])
    protected = set(p['selection_roots_never_gradient'] + p['fresh_validation_roots'])
    assert not (set(r_seed[train.numpy()]) | set(r_seed[avail.numpy()]) | anchor_roots) & protected
    assert (train | ~avail).all() and torch.isfinite(y).all()
    gate = WestGate(use_phase=True).eval()
    with torch.no_grad():
        prior = torch.stack([gate.reference(t[:522])[0] for t in x])
        raw = gate.context(x, prior)
        gate.mean.copy_(raw[train].mean(0))
        gate.scale.copy_(raw[train].std(0).clamp_min(.05))
        encoded = gate.normalized(x, prior)
        gate.centres = encoded[train & (delta == 2)].clone()
    compare = torch.jit.load(str(fit / 'winning_bound' / 'policy.ts')).eval()
    fixed = {k: v.clone() for k, v in gate.state_dict().items() if not k.startswith('head.')}
    assert all(torch.equal(v, compare.state_dict()[k]) for k, v in fixed.items())
    resource_head = nn.Linear(16, 3)
    generator = torch.Generator().manual_seed(1543)
    # Identical Adam setup and sampling schedule to the matched bound arm.
    optimizer = torch.optim.Adam(list(gate.head.parameters()) + list(resource_head.parameters()), lr=.001, weight_decay=.001)
    out.mkdir(exist_ok=False)
    shutil.copy2(__file__, out / Path(__file__).name)
    save_json(out / 'plan.json', {'fit_protocol_sha256': sha256(fit / 'protocol.json'), 'resource_data_sha256': sha256(path),
        'normal_outcome_labels': int(train.sum()), 'observed_aux_labels': int(avail.sum()), 'new_updates_planned': UPDATES,
        'architecture': 'same 211→16→3 gate; training-only 16→3 shared-hidden resource head',
        'loss': 'terminal delta CE + 5 × winning-prefix upper bound + Huber on actual paired lives, Bomb, deaths differences',
        'scales': [2., 3., 2.], 'seed': 1542, 'no_resource_features_at_inference': True,
        'selection_roots_never_gradient': p['selection_roots_never_gradient'],
        'fresh_validation_roots': p['fresh_validation_roots']})
    weights = torch.tensor([4., 1., 1.])
    history = []
    for step in range(1, UPDATES + 1):
        optimizer.zero_grad(set_to_none=True)
        terminal = nn.functional.cross_entropy(gate.head(encoded[train]), delta[train], weight=weights)
        batch = anchors[torch.randint(len(anchors), (256,), generator=generator)]
        logits = gate.head(batch)
        bound = (torch.logsumexp(logits, -1) - torch.logsumexp(logits[:, :2], -1)).mean()
        hidden = gate.head[1](gate.head[0](encoded[avail]))
        predicted = resource_head(hidden)
        auxiliary = nn.functional.smooth_l1_loss(predicted, y, beta=.5)
        (terminal + 5. * bound + auxiliary).backward()
        optimizer.step()
        if step % 500 == 0:
            history.append({'step': step, 'terminal_cross_entropy': float(terminal.detach()),
                'winning_prefix_loss': float(bound.detach()), 'resource_observed_huber': float(auxiliary.detach())})
    torch.jit.script(gate.eval()).save(str(out / 'policy.ts'))
    torch.save({'model_state': gate.state_dict(), 'auxiliary_head': resource_head.state_dict(),
        'optimizer_state': optimizer.state_dict()}, out / 'last.pt')
    exported = torch.jit.load(str(out / 'policy.ts')).eval()
    restored = torch.load(out / 'last.pt', map_location='cpu', weights_only=False)
    counts = [int(v['step']) for v in restored['optimizer_state']['state'].values()]
    assert counts == [UPDATES] * 6
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in restored['model_state'].items())
    assert all(torch.equal(v, exported.state_dict()[k]) for k, v in fixed.items())
    with torch.inference_mode():
        for row in x:
            assert all(torch.equal(a, b) for a, b in zip(gate(row), exported(row)))
        occurs = train & (delta == 2) & exported.predict(x, prior)[2]
        positive = len(set(r_seed[occurs.numpy()]))
        final_estimates = resource_head(gate.head[1](gate.head[0](encoded[avail])))
        mae = ((final_estimates - y).abs().mean(0) * torch.tensor([2., 3., 2.])).tolist()
    save_json(out / 'verification.json', {'checkpoint_sha256': sha256(out / 'policy.ts'),
        'training_state_sha256': sha256(out / 'last.pt'), 'actual_supervised_updates': UPDATES,
        'actual_new_PPO_updates': 0, 'all_Adam_steps': counts, 'frozen_non_head_tensors_and_export_verified': True,
        'live_input_eager_script_agreement': len(x), 'resource_gradient_rows': int(avail.sum()),
        'actual_positive_gradient_worlds_triggered': positive, 'resource_train_MAE_in_original_units': mae,
        'source_dataset_sha256': sha256(path), 'history': history, 'goal_complete': False})
    print('resource-auxiliary trained', positive, 'positive worlds trigger; resource error', mae, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--fit', type=Path, required=True)
    parser.add_argument('--resource', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    main(args.fit, args.resource, args.out)
