"""Fit matched ending and entry-resource predictions for a conservative online veto."""

import argparse
from collections import Counter
from pathlib import Path
import shutil
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from tools.rl.v904_logic_learning import save_json
from tools.rl.v1347_temporal_option_training import canonical_prior
from tools.rl.v1541_west8_trigger_endings import REFERENCE, identity
from tools.rl.v1562_stage5_formal_development import PROTOCOL, REGISTRY
from tools.rl.v1636_early_terminal_credit_fit import TerminalReturnGate, read
from tools.rl.v1651_repeated_early_option_fit import anchors, checked_export
from touhou_rl.training_arena.logic import sha256

STEPS = 900
SCREEN = tuple(range(38200, 38208))


class PairedOutcome(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry = TerminalReturnGate(False)
        self.geometry.requires_grad_(False)
        self.register_buffer('center', torch.zeros(28))
        self.register_buffer('scale', torch.ones(28))
        self.net = nn.Sequential(nn.Linear(28, 12), nn.Tanh(), nn.Linear(12, 3))

    def forward(self, x, prior, physical):
        relative = self.geometry.context(x, prior, physical)
        with_defer = self.geometry.context(x, prior, prior)
        u = self.net(((relative - self.center) / self.scale).clamp(-4., 4.))
        baseline = self.net(((with_defer - self.center) / self.scale).clamp(-4., 4.))
        return torch.tanh(u - baseline)


class ResourceVetoPolicy(nn.Module):
    def __init__(self, parent_path, outcome, threshold):
        super().__init__()
        self.input_features = 576
        self.option_count = 37
        self.commitment_steps = 4
        self.uses_custom_lasers = True
        self.motion_delay_frames = 1
        self.veto_margin = float(threshold)
        parent = torch.jit.load(str(parent_path), map_location='cpu').eval()
        self.reference = parent.reference
        self.proposer = parent.head
        self.requires_grad_(False)
        self.outcome = outcome
        self.register_buffer('moves', torch.arange(18))

    @torch.jit.export
    def allowed(self, x):
        return ((x[..., 164] > .5) | (x[..., 165] > .5)) & (x[..., 8] > .5) & (x[..., 3] == 0)

    @torch.jit.export
    def proposal(self, x, prior):
        chosen = prior.argmax(-1)
        moves = self.moves * 4 + ((chosen // 2) % 2).unsqueeze(-1) * 2
        raw, gate = self.proposer(x, prior)
        margin = (raw.gather(-1, moves) + gate.unsqueeze(-1) - .75).masked_fill(moves == chosen.unsqueeze(-1), -1.e4)
        score, move = margin.max(-1)
        physical = moves.gather(-1, move.unsqueeze(-1)).squeeze(-1)
        proposal = torch.where((score > 0.) & self.allowed(x), move * 2 + 1, torch.zeros_like(move))
        return chosen, physical, proposal

    @torch.jit.export
    def option_logits(self, x, prior):
        base = torch.zeros_like(prior[..., :1])
        default = torch.cat((base, torch.full_like(prior[..., 1:37], -1.e4)), -1)
        if not bool(self.allowed(x).any()):
            return default, base.squeeze(-1)
        chosen, physical, proposal = self.proposal(x, prior)
        advantage = self.outcome(x, chosen, physical)[..., 0] - self.veto_margin
        accept = (proposal > 0) & (advantage > 0.)
        score = torch.where(accept, advantage, torch.full_like(advantage, -1.e4))
        # Use an unselectable slot for defer rows so option zero remains zero.
        slot = torch.where(accept, proposal, torch.full_like(proposal, 2))
        return default.scatter(-1, slot.unsqueeze(-1), score.unsqueeze(-1)), base.squeeze(-1)

    def forward(self, x):
        prior = self.reference(x[..., :522])[0]
        return self.option_logits(x, prior)


def measured(folder, phi, protected):
    file = folder / 'ending_targets.npz'
    plan = read(folder / 'plan.json')
    proof = read(folder / 'verification.json')
    assert plan['training_only'] and proof['training_only'] and sha256(file) == proof['dataset_sha256']
    with np.load(file, allow_pickle=False) as bundle:
        data = {key: bundle[key] for key in bundle.files}
    assert set(data['seed']).isdisjoint(protected) and data['features'].shape == (39, 576)
    prior = canonical_prior(phi, data['features']).argmax(-1)
    zero = {(int(s), int(i)): j for j, (s, i, o) in enumerate(zip(data['seed'], data['decision'], data['option'])) if o == 0}
    assert len(zero) == 16
    reference = np.asarray([zero[int(s), int(i)] for s, i in zip(data['seed'], data['decision'])])
    assert np.array_equal(data['features'], data['features'][reference])
    physical = ((data['option'] - 1) // 2) * 4 + ((prior // 2) % 2) * 2
    use = (data['option'] > 0) & (data['option'] % 2 == 1) & (physical != prior)
    after = data['normal_cleared'].astype(np.float32)
    reach = data['reached_6B'] & data['reached_6B'][reference]
    assert reach.all()
    resources = [data['entry_lives'], data['entry_bombs']]
    targets = np.stack([after - after[reference], *((value - value[reference]) / 3. for value in resources)], axis=-1)
    targets = targets.clip(-1., 1.).astype(np.float32)
    return {key: val[use] for key, val in {'x': data['features'], 'prior': prior, 'physical': physical,
        'root': data['seed'], 'index': data['decision'], 'option': data['option'], 'target': targets}.items()}, sha256(file)


def fit_net(data, use, auxiliary):
    torch.manual_seed(1666)
    net = PairedOutcome().eval()
    x, base, alt, y = [torch.from_numpy(data[key][use]) for key in ('x', 'prior', 'physical', 'target')]
    count = Counter(data['root'][use].tolist())
    weight = torch.tensor([1. / count[root] for root in data['root'][use].tolist()])
    with torch.no_grad():
        observed = torch.cat((net.geometry.context(x, base, alt), net.geometry.context(x, base, base)))
        net.center.copy_(observed.mean(0))
        net.scale.copy_(observed.std(0).clamp_min(.08))
    optimizer = torch.optim.AdamW(net.net.parameters(), lr=.003, weight_decay=.08)
    for _ in range(STEPS):
        delta = net(x, base, alt)
        end = F.smooth_l1_loss(delta[:, 0], y[:, 0], reduction='none', beta=.40)
        weighted = end * torch.where(y[:, 0] < 0, 1.6, 1.)
        if auxiliary:
            resources = F.smooth_l1_loss(delta[:, 1:], y[:, 1:], reduction='none', beta=.35)
            weighted += .55 * resources[:, 0] + .25 * resources[:, 1]
        loss = (weighted * weight).sum() / weight.sum()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    assert all(int(v['step']) == STEPS for v in optimizer.state.values())
    return net


def metrics(net, data, index):
    with torch.inference_mode():
        actual = net(*(torch.from_numpy(data[k][index]) for k in ('x', 'prior', 'physical'))).numpy()
    return actual


def main(args):
    identity()
    torch.set_num_threads(1)
    parent_path = args.parent / 'terminal.ts'
    parent_proof = read(args.parent / 'verification.json')
    plan = read(args.parent / 'plan.json')
    parent_sha = sha256(parent_path)
    assert parent_proof['frozen_Phi'] and parent_sha == parent_proof['models']['terminal']['checkpoint_sha256']
    assert parent_sha == read(args.labels / 'plan.json')['parent_sha256']
    registry = {path.name: sha256(path) for path in REGISTRY.glob('panel-*.json')}
    protected = set(read(args.labels / 'plan.json')['excluded_roots']) | set(SCREEN) | set(read(PROTOCOL)['development_roots'])
    protected.update(seed for name in registry for seed in read(REGISTRY / name)['seeds'])
    assert protected.isdisjoint(plan['fitted_seeds'])
    phi = torch.jit.load(str(REFERENCE)).eval()
    data, checksum = measured(args.labels, phi, protected)
    files, roots, _, anchor_proof = anchors(args.cohorts, protected)
    x, predicted = torch.from_numpy(files), torch.from_numpy(canonical_prior(phi, files))
    hold = [np.isin(data['root'], sorted(set(data['root']))[fold::4]) for fold in range(4)]
    assert np.all(sum(hold) == 1) and all(test.any() for test in hold)
    global_use = np.ones(len(data['root']), dtype=bool)
    fit_roots = set(data['root']) | set(roots) | set(plan['fitted_seeds'])
    assert protected.isdisjoint(fit_roots)
    args.out.mkdir(exist_ok=False)
    shutil.copy2(__file__, args.out / Path(__file__).name)
    save_json(args.out / 'plan.json', {'training_only': True, 'protected_never_gradient': sorted(protected),
        'fitted_seeds': sorted(map(int, fit_roots)), 'training_screen_seeds': SCREEN, 'parent_sha256': parent_sha,
        'Phi_sha256': sha256(REFERENCE), 'labels_sha256': checksum, 'winner_anchor_proofs': anchor_proof,
        'whole_seed_folds': [sorted(set(map(int, data['root'][test]))) for test in hold],
        'updates_per_fit': STEPS, 'anchor_calibration': '0.97 quantile on winner-anchor parent proposals, minimum .04; use the floor for zero proposals',
        'deployed_score': 'predicted terminal difference; separate resource outputs provide auxiliary supervision only',
        'source_sha256': sha256(__file__)})
    results = {}
    for name, auxiliary in (('ending', False), ('resource', True)):
        held = np.zeros_like(data['target'])
        for test in hold:
            net = fit_net(data, ~test, auxiliary)
            held[test] = metrics(net, data, test)
        net = fit_net(data, global_use, auxiliary)
        policy = ResourceVetoPolicy(parent_path, net, 0.).eval()
        with torch.inference_mode():
            base, physical, chosen = policy.proposal(x, predicted)
            parent = torch.jit.load(str(parent_path)).eval()
            assert torch.equal(chosen, parent.option_logits(x, predicted)[0].argmax(-1))
            score = net(x, base, physical)[:, 0][chosen > 0].numpy()
        policy.veto_margin = float(max(.04, np.quantile(score, .97))) if len(score) else .04
        export = checked_export(policy, args.out, name, files, predicted.numpy())
        with torch.inference_mode():
            accepted = int((policy.option_logits(x, predicted)[0].argmax(-1) > 0).sum())
        targets = data['target']
        changed = targets[:, 0] != 0.
        results[name] = {'checkpoint_sha256': sha256(export), 'actual_updates': STEPS * 5,
            'native_option_rows': len(targets), 'changed_native_labels': int(changed.sum()),
            'root_held_end_sign_matches': int((np.sign(held[changed, 0]) == np.sign(targets[changed, 0])).sum()),
            'root_held_mean_absolute_error': np.abs(held - targets).mean(0).tolist(),
            'root_held_predictions': [{'seed': int(s), 'index': int(i), 'option': int(o), 'target': y.tolist(), 'prediction': p.tolist()}
                                     for s, i, o, y, p in zip(data['root'], data['index'], data['option'], targets, held)],
            'parent_candidates_on_winner_anchors': len(score), 'candidate_kept_on_winner_anchors': accepted,
            'veto_margin': policy.veto_margin}
        print(name, {k: v for k, v in results[name].items() if k != 'root_held_predictions'}, flush=True)
    assert registry == {path.name: sha256(path) for path in REGISTRY.glob('panel-*.json')}
    save_json(args.out / 'verification.json', {'training_only': True, 'frozen_Phi': True, 'models': results,
        'actual_gradient_updates': sum(v['actual_updates'] for v in results.values()), 'parent_proposal_exact': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('parent', 'labels', 'out'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--cohorts', nargs=2, type=Path, required=True)
    args = parser.parse_args()
    assert not args.out.exists()
    try:
        main(args)
    except Exception as error:
        if args.out.is_dir():
            save_json(args.out / 'execution_failure.json', {'error': repr(error)})
        raise
