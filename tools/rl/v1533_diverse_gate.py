"""One measured4B West8 correction: small current-geometry gate, frozen Phi elsewhere."""
import argparse
import copy
import json
from pathlib import Path
import shutil
import sys
import time

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from tools.rl.v1058_terminal_branch_teacher import REFERENCE
from tools.rl.v904_logic_learning import save_json
from touhou_rl.training_arena.logic import sha256


class WestGate(nn.Module):
    use_phase: bool

    def __init__(self, use_phase=True):
        super().__init__()
        self.use_phase = use_phase
        self.reference = torch.jit.load(str(REFERENCE)).eval()
        for p in self.reference.parameters():
            p.requires_grad_(False)
        self.register_buffer('indices', torch.tensor([0, 1, 2, 3, 4, 5, 8, 11, 13, 14, 15] + list(range(339, 393)) + list(range(394, 522))))
        self.register_buffer('mean', torch.zeros(211))
        self.register_buffer('scale', torch.ones(211))
        self.register_buffer('centres', torch.zeros(1, 211))
        self.head = nn.Sequential(nn.Linear(211, 16), nn.Tanh(), nn.Linear(16, 3))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    @torch.jit.export
    def context(self, features, prior):
        move = prior.argmax(-1) // 4
        onehot = torch.nn.functional.one_hot(move, 18).to(features.dtype)
        selected = features.index_select(-1, self.indices).clamp(-8., 8.)
        if not self.use_phase:
            selected = torch.cat((selected[..., :65], torch.zeros_like(selected[..., 65:])), -1)
        return torch.cat((selected, onehot), -1)

    @torch.jit.export
    def normalized(self, features, prior):
        return ((self.context(features, prior) - self.mean) / self.scale).clamp(-8., 8.)

    @torch.jit.export
    def predict(self, features, prior):
        x = self.normalized(features, prior)
        probabilities = self.head(x).softmax(-1)
        distance = ((x.unsqueeze(-2) - self.centres) ** 2).mean(-1).amin(-1)
        # Fixed before gradient fitting and holdout evaluation; no heldout threshold tuning.
        eligible = (features[..., 164] > .5) & (features[..., 8] > .5)
        trigger = eligible & (probabilities[..., 2] >= .8) & (probabilities[..., 0] <= .05) & (distance <= .05)
        return probabilities, distance, trigger

    def forward(self, features):
        prior, _ = self.reference(features[..., :522])
        return self.predict(features, prior)


def main(args):
    torch.set_num_threads(1)
    torch.manual_seed(1512)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    protocol = json.loads(Path('.tmp_v1530_diverse_refinement_protocol_20261202/protocol.json').read_text())
    grad_seeds = sorted(protocol['old_gradient_roots'] + protocol['new_gradient_allowed_roots'])
    select_seeds = sorted(protocol['old_selection_roots_never_gradient'] + protocol['new_selection_roots_never_gradient'])
    save_json(args.out / 'plan.json', {'source': str(args.source), 'mask_phase': args.mask_phase, 'matched_seed': 1512, 'gradient_roots': grad_seeds,
        'selection_roots_never_gradient': select_seeds, 'validation_never_gradient': list(range(37112, 37128)),
        'network': '211 common/H16/phase128/Phi-move inputs ->16tanh ->3 actual difference classes',
        'classes': ['harm:-1', 'unchanged:0', 'rescue:+1'], 'class_weights': [4., 1., 1.],
        'positive_support_centres': 'only actual positive gradient points, with gradient-only mean/std floor.05',
        'scope': 'at most once per campaign in4B PS0, fixed West8; current Phi focus/shoot/Bomb; then frozen e11Phi',
        'fixed_gate': {'P_rescue_min': .8, 'P_harm_max': .05, 'normalized_mean_square_support_radius': .05},
        'updates_planned': 2000, 'optimizer': 'Adam lr.001 weight_decay.001 CPU1 full measured-gradient batch',
        'selection_rule': 'fixed final2000, no heldout/selection model or threshold tuning',
        'source_sha256': sha256(__file__), 'new_final_allocation': False})
    deadline = time.monotonic() + 3600
    while not (args.source / 'verification.json').exists():
        if (args.source / 'execution_failure.json').exists():
            raise RuntimeError((args.source / 'execution_failure.json').read_text())
        if time.monotonic() > deadline:
            raise TimeoutError('all measured pairs must be audited before gradients')
        time.sleep(5)
    proof = json.loads((args.source / 'verification.json').read_text())
    assert proof['all_rows_measured_original_and_actual_trigger_pairs']
    assert sha256(args.source / 'measured_pairs.npz') == proof['pairs_npz_sha256']
    with np.load(args.source / 'measured_pairs.npz', allow_pickle=False) as z:
        features = torch.from_numpy(z['features'].copy())
        labels = torch.from_numpy(z['delta'].copy() + 1).long()
        seeds = z['seed'].copy()
    train = torch.from_numpy(np.isin(seeds, grad_seeds))
    select = torch.from_numpy(np.isin(seeds, select_seeds))
    assert train.sum() > 0 and select.sum() > 0 and not (train & select).any() and (train | select).all()
    assert set(seeds).issubset(set(grad_seeds + select_seeds))
    model = WestGate(use_phase=not args.mask_phase).eval()
    before = copy.deepcopy(model.reference.state_dict())
    with torch.no_grad():
        logits = torch.cat([model.reference(x[:522])[0].unsqueeze(0) for x in features])
        raw = model.context(features, logits)
        assert not model.predict(features, logits)[2].any()
        model.mean.copy_(raw[train].mean(0))
        model.scale.copy_(raw[train].std(0).clamp_min(.05))
        normal = model.normalized(features, logits)
        positive = train & (labels == 2)
        assert positive.any(), 'no measured positive gradient contrast: do not train a fabricated rescue'
        model.centres = normal[positive].clone()
        encoded = normal.clone()
    model.head.train()
    optimizer = torch.optim.Adam(model.head.parameters(), lr=.001, weight_decay=.001)
    weights = torch.tensor([4., 1., 1.])
    history = []
    for update in range(1, 2001):
        optimizer.zero_grad(set_to_none=True)
        loss = nn.functional.cross_entropy(model.head(encoded[train]), labels[train], weight=weights)
        loss.backward()
        optimizer.step()
        if update % 250 == 0:
            history.append({'step': update, 'actual_CE': float(loss.detach())})
    model.eval()
    assert all(torch.equal(v, model.reference.state_dict()[k]) for k, v in before.items())
    export = torch.jit.script(model)
    with torch.no_grad():
        for x in features:
            for a, b in zip(model(x), export(x)):
                assert torch.equal(a, b)
        prediction = model.head(encoded).argmax(-1)
        train_correct = int((prediction[train] == labels[train]).sum())
        select_correct = int((prediction[select] == labels[select]).sum())
    export.save(str(args.out / 'policy.ts'))
    torch.save({'model_state': model.state_dict(), 'optimizer_state': optimizer.state_dict(),
        'actual_supervised_updates': 2000, 'gradient_seeds': grad_seeds, 'source_npz_sha256': proof['pairs_npz_sha256']}, args.out / 'last.pt')
    reopened = torch.load(args.out / 'last.pt', map_location='cpu', weights_only=False)
    counters = [int(v['step']) for v in reopened['optimizer_state']['state'].values()]
    assert counters and all(x == 2000 for x in counters)
    loaded = torch.jit.load(str(args.out / 'policy.ts')).eval()
    assert all(torch.equal(v, loaded.state_dict()[k]) for k, v in model.state_dict().items())
    save_json(args.out / 'verification.json', {'checkpoint_sha256': sha256(args.out / 'policy.ts'),
        'training_state_sha256': sha256(args.out / 'last.pt'), 'actual_supervised_updates': 2000,
        'actual_new_PPO_updates': 0, 'mask_phase': args.mask_phase, 'matched_seed': 1512, 'all_Adam_steps': counters, 'reference_frozen_all_tensors': True,
        'export_all_tensors_equal': True, 'actual_source_inputs_python_JIT_equal': len(features),
        'gradient_roots': grad_seeds, 'selection_roots_never_gradient': select_seeds,
        'train_points': int(train.sum()), 'train_classification_correct': train_correct,
        'actual_gradient_worlds': len(set(seeds[train.numpy()])),
        'selection_points': int(select.sum()), 'selection_classification_correct': select_correct,
        'gradient_class_counts': {str(k - 1): int((labels[train] == k).sum()) for k in range(3)},
        'support_centres': len(model.centres), 'history': history, 'source_proof_sha256': sha256(args.source / 'verification.json'),
        'source_npz_sha256': proof['pairs_npz_sha256'], 'source_sha256': sha256(__file__),
        'frozen_full_campaign_capability_unproven': True, 'new_final_allocation': False, 'goal_complete': False})
    print('diverse-world gate training complete', train_correct, '/', int(train.sum()), select_correct, '/', int(select.sum()), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--mask-phase', action='store_true')
    args = parser.parse_args()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error), 'goal_complete': False})
        raise
